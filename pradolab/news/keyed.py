"""Adapters that need credentials. Built and unit-tested with fakes, NOT live-tested (no credentials yet).

- X API v2 filtered stream: bearer token in X_BEARER_TOKEN (environment or .env). Needs a paid X API tier with
  filtered-stream access. X is never scraped.
- Telegram MTProto through Telethon: TG_API_ID / TG_API_HASH from my.telegram.org, plus a one-time login the user
  runs (`python -m pradolab.news telegram-login`), which stores a session file under <root>/news/.
"""
import asyncio
import json
import os

import aiohttp

from .adapters import Backoff, HttpError, Source, SourceDisabled, _retry_after, iso_ms
from .config import MissingSecret
from .model import RawItem, now_ms

X_API = "https://api.x.com/2"


def rule_changes(existing: list[dict], wanted: list[str], tag: str) -> tuple[list[str], list[str]]:
    """(rule values to add, rule ids to delete). Only rules carrying our tag are ever deleted."""
    ours = {r["value"]: r["id"] for r in existing if r.get("tag") == tag}
    return [v for v in wanted if v not in ours], [i for v, i in ours.items() if v not in wanted]


def parse_x(msg: dict, source_id: str) -> RawItem | None:
    d = msg.get("data")
    if not d or "id" not in d:
        return None
    users = {u["id"]: u for u in (msg.get("includes") or {}).get("users", [])}
    user = users.get(d.get("author_id"), {})
    handle = user.get("username", "i")
    text = d.get("text", "")
    return RawItem(source_id=source_id, source_type="x", native_id=d["id"], title=" ".join(text.split())[:200],
                   text=text, url=f"https://x.com/{handle}/status/{d['id']}", author=handle, lang=d.get("lang", ""),
                   published_at=iso_ms(d.get("created_at")),
                   raw={"data": d, "rules": [r.get("tag") for r in msg.get("matching_rules", [])]})


class XStream(Source):
    """Filtered stream. Config `rules` are X rule strings ("from:federalreserve", "(FOMC OR Powell) lang:en");
    rules tagged pradolab:<id> are synced at start (added / removed to match the config)."""
    type = "x"

    def _auth(self) -> dict:
        try:
            return {"Authorization": "Bearer " + self.secrets.get(self.cfg.get("token_env", "X_BEARER_TOKEN"))}
        except MissingSecret as e:
            raise SourceDisabled(f"missing credential {e.args[0]}") from None

    async def _json(self, method: str, path: str, auth: dict, body=None) -> dict:
        async with self.http.session.request(method, X_API + path, headers=auth, json=body,
                                             timeout=aiohttp.ClientTimeout(total=30)) as r:
            if r.status >= 400:
                raise HttpError(r.status, "api.x.com", _retry_after(r.headers.get("Retry-After")))
            return await r.json()

    async def sync_rules(self, auth: dict) -> None:
        tag = f"pradolab:{self.id}"
        existing = (await self._json("GET", "/tweets/search/stream/rules", auth)).get("data", [])
        add, delete = rule_changes(existing, self.cfg["rules"], tag)
        if delete:
            await self._json("POST", "/tweets/search/stream/rules", auth, {"delete": {"ids": delete}})
        if add:
            await self._json("POST", "/tweets/search/stream/rules", auth,
                             {"add": [{"value": v, "tag": tag} for v in add]})

    async def items(self):
        auth = self._auth()
        backoff = Backoff(base=5, cap=320)  # X's guidance for HTTP errors; 429 waits at least a minute
        params = {"tweet.fields": "created_at,lang,author_id", "expansions": "author_id", "user.fields": "username"}
        synced = False
        while True:
            try:
                if not synced:
                    await self.sync_rules(auth)
                    synced = True
                async with self.http.session.get(X_API + "/tweets/search/stream", headers=auth, params=params,
                                                 timeout=aiohttp.ClientTimeout(total=None, sock_read=40)) as r:
                    if r.status >= 400:
                        raise HttpError(r.status, "api.x.com", _retry_after(r.headers.get("Retry-After")))
                    self.health.ok()
                    backoff.reset()
                    async for line in r.content:  # one JSON object per line, blank keep-alives every ~20 s
                        self.health.last_ok = now_ms()
                        if line.strip() and (it := parse_x(json.loads(line), self.id)):
                            yield it
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self.error(e)
                if isinstance(e, HttpError) and e.status in (401, 403):
                    raise SourceDisabled(f"X API refused the token ({e.status}); check the tier and token") from None
                ra = getattr(e, "retry_after", None)
                if isinstance(e, HttpError) and e.status == 429:
                    ra = max(ra or 0, 60.0)
                await asyncio.sleep(backoff.next(ra))


def tg_item(source_id: str, channel: str, msg_id: int, text: str, date_ms: int | None) -> RawItem:
    from .adapters import first_line
    post = f"{channel}/{msg_id}"
    return RawItem(source_id=source_id, source_type="telegram_mtproto", native_id=post, title=first_line(text),
                   text=text, url=f"https://t.me/{post}", author=channel, published_at=date_ms,
                   raw={"post": post})  # same id and URL as telegram_web, so both dedupe against each other


class _Telethon:
    """The few Telethon calls we use, behind the interface the tests fake."""

    def __init__(self, session: str, api_id: int, api_hash: str):
        from telethon import TelegramClient
        self.client = TelegramClient(session, api_id, api_hash)

    async def connect(self):
        await self.client.connect()

    async def is_user_authorized(self) -> bool:
        return await self.client.is_user_authorized()

    def on_new_message(self, channels: list[str], callback):
        from telethon import events

        async def handler(event):
            chat = await event.get_chat()
            callback(getattr(chat, "username", None) or str(event.chat_id), event.message.id,
                     event.message.message or "", int(event.message.date.timestamp() * 1000))
        self.client.add_event_handler(handler, events.NewMessage(chats=channels))

    async def disconnect(self):
        await self.client.disconnect()


class TelegramMTProto(Source):
    """Channels (public or ones the logged-in account joined) pushed in real time over MTProto."""
    type = "telegram_mtproto"
    client_factory = None  # tests put a fake here

    async def items(self):
        factory = self.client_factory
        if factory is None:
            try:
                import telethon  # noqa: F401
            except ImportError:
                raise SourceDisabled("telethon is not installed (pip install telethon)") from None
            factory = _Telethon
        try:
            api_id, api_hash = int(self.secrets.get("TG_API_ID")), self.secrets.get("TG_API_HASH")
        except MissingSecret as e:
            raise SourceDisabled(f"missing credential {e.args[0]}") from None
        session = os.path.join(self.cfg.get("_dir", "."), self.cfg.get("session", "telethon"))
        client = factory(session, api_id, api_hash)
        await client.connect()
        if not await client.is_user_authorized():
            await client.disconnect()
            raise SourceDisabled("not logged in: run python -m pradolab.news telegram-login --root <root>")
        q: asyncio.Queue = asyncio.Queue(maxsize=10000)
        client.on_new_message(self.cfg["channels"],
                              lambda ch, mid, text, ms: text and q.put_nowait(tg_item(self.id, ch, mid, text, ms)))
        self.health.ok()
        try:
            while True:
                it = await q.get()
                self.health.last_ok = now_ms()
                yield it
        finally:
            await client.disconnect()


async def telegram_login(root: str, session: str = "telethon") -> None:
    """Interactive one-time login (phone number, code, 2FA password typed by the user in this terminal)."""
    from telethon import TelegramClient

    from .config import Secrets
    from .store import news_dir
    s = Secrets()
    client = TelegramClient(os.path.join(news_dir(root), session), int(s.get("TG_API_ID")), s.get("TG_API_HASH"))
    await client.start()
    me = await client.get_me()
    print(f"logged in as {getattr(me, 'username', None) or me.id}; session saved under {news_dir(root)}")
    await client.disconnect()
