"""python -m pradolab.news serve   --root E:\\tgdata [--config news_sources.toml] [--port 8070] [--log-file PATH]
python -m pradolab.news sources  [--config ...] [--test SOURCE_ID] [--root E:\\tgdata]
python -m pradolab.news tail     [--port 8070] [--topic T] [--symbol S] [--source ID] [--q WORDS]
python -m pradolab.news search   WORDS --root E:\\tgdata [--topic T] [--symbol S] [--source ID] [--limit 20]
python -m pradolab.news telegram-login --root E:\\tgdata      (one-time, only for telegram_mtproto sources)
"""
import argparse
import asyncio
import json
import logging
import os
import sys
import time
from logging.handlers import RotatingFileHandler

from . import config


def _fmt(it: dict) -> str:
    t = time.strftime("%H:%M:%S", time.localtime(it["received_at"] / 1000))
    lat = f"{(it['received_at'] - it['published_at']) / 1000:.0f}s" if it.get("published_at") else "n/a"
    s = it.get("sentiment") or {}
    extra = " ".join([*(f"#{x}" for x in it["topics"]), *(f"${x}" for x in it["symbols"])])
    return f"{t} [{it['source_id']}] {it['title']}  ({lat}, {s.get('label')} {s.get('score')}) {extra}".rstrip()


def cmd_sources(args) -> int:
    cfg = config.load(args.config)
    for s in cfg.get("source", []):
        what = s.get("url") or s.get("channel") or s.get("query") or ", ".join(
            s.get("handles") or s.get("keywords") or s.get("channels") or s.get("rules") or [])
        print(f"{'on ' if s.get('enabled', True) else 'off'} {s['id']:<24} {s['type']:<16} {what}")
    print(f"config OK: {len(cfg.get('source', []))} sources, {len(cfg.get('topics', {}))} topics")
    if args.test:
        return asyncio.run(_test_source(cfg, args.test, args.root))
    return 0


async def _test_source(cfg: dict, sid: str, root) -> int:
    """Fetch one source once (streams: until 5 items or 30 s) and print normalized, enriched items. Stores nothing."""
    import aiohttp

    from . import adapters
    from .service import Pipeline
    from .store import Store
    s = next((x for x in cfg.get("source", []) if x["id"] == sid), None)
    if s is None:
        print(f"no source {sid!r}", file=sys.stderr)
        return 2
    pipe = Pipeline(cfg, Store(":memory:"), root=root, universe=None if root else [])
    ua = cfg.get("service", {}).get("user_agent", "news-reader/0.1")
    async with aiohttp.ClientSession(headers={"User-Agent": ua},
                                     connector=aiohttp.TCPConnector(ssl=adapters.ssl_context())) as session:
        http = adapters.Http(session, 0)
        src = adapters.registry()[s["type"]](dict(s, _dir="."), http, config.Secrets())
        got = []
        try:
            if isinstance(src, adapters.PollSource):
                got = await src.poll_once()
            else:
                async def take():
                    async for x in src.items():
                        got.append(x)
                        if len(got) >= 5:
                            return
                try:
                    await asyncio.wait_for(take(), 30)
                except TimeoutError:
                    pass
        except adapters.SourceDisabled as e:
            print(f"{sid}: disabled: {e}")
            return 1
        n_events = 0
        for x in got:
            if isinstance(x, adapters.Event):
                n_events += 1
                continue
            it = await pipe.ingest(x)
            if it:
                print(_fmt(it.to_dict()))
        h = src.health
        print(f"{sid}: {h.status}, {len(got) - n_events} items, {n_events} events, {pipe.dups} dups"
              + (f", error: {h.last_error}" if h.last_error else ""))
        return 0 if h.status == "ok" else 1


def cmd_tail(args) -> int:
    import aiohttp

    async def run():
        q = {k: v for k, v in (("topic", args.topic), ("symbol", args.symbol), ("source", args.source),
                               ("q", args.q)) if v}
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_read=60)) as s:
            async with s.get(f"http://127.0.0.1:{args.port}/api/news/stream", params=q) as r:
                async for line in r.content:
                    if line.startswith(b"data: "):
                        print(_fmt(json.loads(line[6:])), flush=True)
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass
    return 0


def cmd_search(args) -> int:
    from .store import Store
    path = os.path.join(args.root, "news", "news.db")
    if not os.path.exists(path):
        print(f"no database at {path}", file=sys.stderr)
        return 2
    store = Store(path, readonly=True)
    for it in reversed(store.query(q=" ".join(args.words) or None, topic=args.topic, symbol=args.symbol,
                                   source=args.source, limit=args.limit)):
        print(_fmt(it))
        print(f"    {it['url']}")
    return 0


def cmd_serve(args) -> int:
    from .service import Service
    cfg = config.load(args.config)
    svc = Service(cfg, args.root, env_file=args.env_file)
    try:
        asyncio.run(svc.run(port=args.port))
    except KeyboardInterrupt:
        pass
    except Exception:
        logging.exception("the news service stopped")  # under pythonw nothing else would say so
        return 1
    return 0


def cmd_login(args) -> int:
    from .keyed import telegram_login
    asyncio.run(telegram_login(args.root))
    return 0


def main():
    p = argparse.ArgumentParser(prog="pradolab.news", description="Real-time news and sentiment service.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("serve", help="run the service (sources, store, API, page)")
    sp.add_argument("--root", required=True, help="data root; the service writes only <root>/news/")
    sp.add_argument("--config", default=None, help=f"default: {config.DEFAULT_CONFIG}")
    sp.add_argument("--port", type=int, default=8070)
    sp.add_argument("--env-file", default=".env", help="credentials for key-based sources (read only when needed)")
    sp.add_argument("--log-file", help="log here, rotated (needed under pythonw)")
    sp.set_defaults(func=cmd_serve)
    so = sub.add_parser("sources", help="validate the config; --test ID fetches one source once")
    so.add_argument("--config", default=None)
    so.add_argument("--test", metavar="SOURCE_ID")
    so.add_argument("--root", help="data root, for symbol linking against the recorded universe")
    so.set_defaults(func=cmd_sources)
    ta = sub.add_parser("tail", help="follow the live stream of a running service")
    se = sub.add_parser("search", help="full-text search of stored items")
    se.add_argument("words", nargs="*")
    se.add_argument("--root", required=True)
    se.add_argument("--limit", type=int, default=20)
    for x in (ta, se):
        x.add_argument("--topic")
        x.add_argument("--symbol")
        x.add_argument("--source")
    ta.add_argument("--q", help="words that must all appear")
    ta.add_argument("--port", type=int, default=8070)
    ta.set_defaults(func=cmd_tail)
    se.set_defaults(func=cmd_search)
    tl = sub.add_parser("telegram-login", help="one-time interactive Telegram login for telegram_mtproto sources")
    tl.add_argument("--root", required=True)
    tl.set_defaults(func=cmd_login)
    args = p.parse_args()
    path = getattr(args, "log_file", None)
    files = [RotatingFileHandler(path, maxBytes=5_000_000, backupCount=3, encoding="utf-8")] if path else None
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", handlers=files)
    try:
        sys.exit(args.func(args))
    except config.ConfigError as e:
        print(e, file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
