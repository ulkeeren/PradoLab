"""SQLite (WAL) under <root>/news/news.db: items with FTS5 search, source health, calendar events.
Plus the append-only daily raw archive <root>/news/raw/raw-YYYY-MM-DD.jsonl.gz for reprocessing.

One writer (the service, on its event loop); `search` and other readers can open the same file at the same time.
"""
import gzip
import json
import os
import sqlite3
import time
from dataclasses import asdict

from .model import Event, Item, RawItem

SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    seq INTEGER PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    dedup_key TEXT NOT NULL UNIQUE,
    source_id TEXT NOT NULL, source_type TEXT NOT NULL,
    url TEXT, title TEXT, text TEXT, author TEXT, lang TEXT,
    published_at INTEGER, received_at INTEGER NOT NULL,
    symbols TEXT NOT NULL DEFAULT '[]', topics TEXT NOT NULL DEFAULT '[]',
    sentiment_score REAL, sentiment_label TEXT, sentiment_model TEXT,
    first_seen_source TEXT, also_seen_in TEXT NOT NULL DEFAULT '[]',
    raw TEXT, backfill INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS items_received ON items(received_at);
CREATE INDEX IF NOT EXISTS items_source ON items(source_id, received_at);
CREATE VIRTUAL TABLE IF NOT EXISTS items_fts USING fts5(
    title, text, content='items', content_rowid='seq', tokenize='unicode61 remove_diacritics 2');
CREATE TRIGGER IF NOT EXISTS items_ai AFTER INSERT ON items BEGIN
    INSERT INTO items_fts(rowid, title, text) VALUES (new.seq, new.title, new.text);
END;
CREATE TRIGGER IF NOT EXISTS items_ad AFTER DELETE ON items BEGIN
    INSERT INTO items_fts(items_fts, rowid, title, text) VALUES ('delete', old.seq, old.title, old.text);
END;
CREATE TRIGGER IF NOT EXISTS items_au AFTER UPDATE OF title, text ON items BEGIN
    INSERT INTO items_fts(items_fts, rowid, title, text) VALUES ('delete', old.seq, old.title, old.text);
    INSERT INTO items_fts(rowid, title, text) VALUES (new.seq, new.title, new.text);
END;
CREATE TABLE IF NOT EXISTS sources (
    id TEXT PRIMARY KEY, type TEXT, status TEXT, last_ok INTEGER, last_error TEXT, last_error_at INTEGER,
    errors INTEGER, items INTEGER, dups INTEGER, updated_at INTEGER, newest_at INTEGER, stale INTEGER
);
CREATE TABLE IF NOT EXISTS events (
    id TEXT PRIMARY KEY, source_id TEXT, ts INTEGER NOT NULL, title TEXT, country TEXT, impact TEXT,
    forecast TEXT, previous TEXT, actual TEXT, url TEXT, updated_at INTEGER
);
CREATE INDEX IF NOT EXISTS events_ts ON events(ts);
"""

_COLS = ("id", "dedup_key", "source_id", "source_type", "url", "title", "text", "author", "lang", "published_at",
         "received_at", "symbols", "topics", "sentiment_score", "sentiment_label", "sentiment_model",
         "first_seen_source", "also_seen_in", "raw", "backfill")


def news_dir(root) -> str:
    d = os.path.join(root, "news")
    os.makedirs(d, exist_ok=True)
    return d


class Store:
    def __init__(self, path, readonly: bool = False):
        if readonly:
            self.db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        else:
            self.db = sqlite3.connect(path)
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=NORMAL")  # WAL + NORMAL: a power cut loses at most the last commits
            self.db.executescript(SCHEMA)
            have = {r[1] for r in self.db.execute("PRAGMA table_info(sources)")}
            for col in ("newest_at", "stale"):  # databases created before these columns existed
                if col not in have:
                    self.db.execute(f"ALTER TABLE sources ADD COLUMN {col} INTEGER")
        self.db.row_factory = sqlite3.Row

    def close(self):
        self.db.close()

    # items -------------------------------------------------------------------------------------------------------
    def insert(self, item: Item) -> int | None:
        """Row number of the new item, or None when its dedup_key (same URL / same source post) is already stored."""
        d = item.to_dict()
        s = d.pop("sentiment") or {}
        row = dict(d, sentiment_score=s.get("score"), sentiment_label=s.get("label"), sentiment_model=s.get("model"),
                   symbols=json.dumps(d["symbols"]), topics=json.dumps(d["topics"]),
                   also_seen_in=json.dumps(d["also_seen_in"]), raw=json.dumps(d["raw"], ensure_ascii=False,
                                                                                 default=str),
                   backfill=int(d["backfill"]))
        try:
            with self.db:
                cur = self.db.execute(f"INSERT INTO items ({','.join(_COLS)}) VALUES ({','.join('?' * len(_COLS))})",
                                      [row[c] for c in _COLS])
        except sqlite3.IntegrityError:
            return None
        item.seq = cur.lastrowid
        return cur.lastrowid

    def id_for_dedup_key(self, key: str) -> str | None:
        r = self.db.execute("SELECT id FROM items WHERE dedup_key = ?", (key,)).fetchone()
        return r[0] if r else None

    def add_seen(self, item_id: str, source_id: str, at: int) -> None:
        """Record that another source carried the same story (first one keeps its time and place)."""
        r = self.db.execute("SELECT first_seen_source, also_seen_in FROM items WHERE id = ?", (item_id,)).fetchone()
        if not r:
            return
        seen = json.loads(r["also_seen_in"])
        if source_id == r["first_seen_source"] or any(s["source"] == source_id for s in seen):
            return
        seen.append({"source": source_id, "at": at})
        with self.db:
            self.db.execute("UPDATE items SET also_seen_in = ? WHERE id = ?", (json.dumps(seen), item_id))

    def source_of(self, item_id: str) -> str | None:
        r = self.db.execute("SELECT source_id FROM items WHERE id = ?", (item_id,)).fetchone()
        return r[0] if r else None

    def take_over(self, item_id: str, item: Item) -> None:
        """A more trusted copy replaces the content (title, text, author, sentiment, links) of a stored story;
        id, received_at, first_seen_source and also_seen_in stay."""
        s = item.sentiment or {}
        with self.db:
            self.db.execute(
                "UPDATE items SET source_id=?, source_type=?, url=COALESCE(NULLIF(?, ''), url), title=?, text=?, "
                "author=?, lang=?, published_at=?, symbols=?, topics=?, sentiment_score=?, sentiment_label=?, "
                "sentiment_model=?, raw=? WHERE id=?",
                (item.source_id, item.source_type, item.url, item.title, item.text, item.author, item.lang,
                 item.published_at, json.dumps(item.symbols), json.dumps(item.topics), s.get("score"),
                 s.get("label"), s.get("model"), json.dumps(item.raw, ensure_ascii=False, default=str), item_id))

    def query(self, since=None, until=None, topic=None, symbol=None, source=None, q=None, limit=100,
              after_seq=None) -> list[dict]:
        """Newest first (oldest first when after_seq is given, for stream replay)."""
        q = (q or "").strip() or None  # a blank FTS query is a syntax error; it means "no text filter"
        where, args = [], []
        if since is not None:
            where.append("received_at >= ?"); args.append(int(since))
        if until is not None:
            where.append("received_at < ?"); args.append(int(until))
        if after_seq is not None:
            where.append("seq > ?"); args.append(int(after_seq))
        if topic:
            where.append("EXISTS (SELECT 1 FROM json_each(items.topics) WHERE value = ?)"); args.append(topic)
        if symbol:
            where.append("EXISTS (SELECT 1 FROM json_each(items.symbols) WHERE value = ?)"); args.append(symbol.upper())
        if source:
            where.append("(source_id = ? OR EXISTS (SELECT 1 FROM json_each(items.also_seen_in) "
                         "WHERE json_extract(value, '$.source') = ?))"); args += [source, source]
        order = "ASC" if after_seq is not None else "DESC"
        sql_tail = f" ORDER BY seq {order} LIMIT ?"
        if q:
            sql = ("SELECT * FROM items WHERE seq IN (SELECT rowid FROM items_fts WHERE items_fts MATCH ?)"
                   + "".join(f" AND {w}" for w in where) + sql_tail)
            try:
                rows = self.db.execute(sql, [q, *args, int(limit)]).fetchall()
            except sqlite3.OperationalError:  # FTS syntax error in user input: search the words literally
                literal = " ".join('"' + w.replace('"', '""') + '"' for w in q.split())
                rows = self.db.execute(sql, [literal, *args, int(limit)]).fetchall()
        else:
            sql = "SELECT * FROM items" + (" WHERE " + " AND ".join(where) if where else "") + sql_tail
            rows = self.db.execute(sql, [*args, int(limit)]).fetchall()
        return [row_to_dict(r) for r in rows]

    def recent(self, since_ms: int) -> list[sqlite3.Row]:
        """(id, source_id, title, text, received_at) of recent items, oldest first: rebuilds the dedup window."""
        return self.db.execute("SELECT id, source_id, title, text, received_at FROM items WHERE received_at >= ? "
                               "ORDER BY seq",
                               (since_ms,)).fetchall()

    def source_stats(self, since_ms: int) -> dict:
        """Per source: items stored since `since_ms` and the latencies (ms) of its live (non-backfill) items."""
        out: dict = {}
        for r in self.db.execute("SELECT source_id, received_at - published_at AS lat, backfill FROM items "
                                 "WHERE received_at >= ?", (since_ms,)):
            s = out.setdefault(r["source_id"], {"items": 0, "latencies": []})
            s["items"] += 1
            if not r["backfill"] and r["lat"] is not None:
                s["latencies"].append(r["lat"])
        return out

    # health and events -------------------------------------------------------------------------------------------
    def save_health(self, rows: list[dict]) -> None:
        now = int(time.time() * 1000)
        with self.db:
            self.db.executemany(
                "INSERT OR REPLACE INTO sources (id, type, status, last_ok, last_error, last_error_at, errors, items,"
                " dups, updated_at, newest_at, stale) VALUES (:id, :type, :status, :last_ok, :last_error,"
                " :last_error_at, :errors, :items, :dups, :updated_at, :newest_at, :stale)",
                [{"newest_at": None, **r, "stale": int(bool(r.get("stale"))), "updated_at": now} for r in rows])

    def upsert_event(self, e: Event) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO events (id, source_id, ts, title, country, impact, forecast, previous, actual, url,"
                " updated_at) VALUES (:id, :source_id, :ts, :title, :country, :impact, :forecast, :previous, :actual,"
                " :url, :updated_at) ON CONFLICT(id) DO UPDATE SET ts=excluded.ts, title=excluded.title,"
                " impact=excluded.impact, forecast=excluded.forecast, previous=excluded.previous,"
                " actual=excluded.actual, url=excluded.url, updated_at=excluded.updated_at",
                dict(asdict(e), updated_at=int(time.time() * 1000)))

    def events(self, frm: int, to: int, limit: int = 500) -> list[dict]:
        return [dict(r) for r in self.db.execute(
            "SELECT * FROM events WHERE ts >= ? AND ts < ? ORDER BY ts LIMIT ?", (int(frm), int(to), int(limit)))]


def row_to_dict(r: sqlite3.Row) -> dict:
    d = dict(r)
    for k in ("symbols", "topics", "also_seen_in", "raw"):
        d[k] = json.loads(d[k]) if d[k] else ([] if k != "raw" else {})
    d["sentiment"] = {"score": d.pop("sentiment_score"), "label": d.pop("sentiment_label"),
                      "model": d.pop("sentiment_model")}
    d["backfill"] = bool(d["backfill"])
    return d


class Archive:
    """Every raw item as received (duplicates included), one gzip member per day per flush: a crash can lose only
    the unflushed buffer (the items themselves are already in SQLite), never corrupt what was written.
    A failed write (file locked, disk gone) keeps that day's lines for the next flush; days already written are
    not written twice. While writes keep failing, the buffer holds at most `max_lines` (oldest dropped first)."""

    def __init__(self, directory, max_lines: int = 200_000):
        self.dir, self.max_lines = directory, max_lines
        os.makedirs(directory, exist_ok=True)
        self.buf: dict[str, list[str]] = {}
        self.size = 0
        self.dropped = 0

    def add(self, r: RawItem) -> None:
        day = time.strftime("%Y-%m-%d", time.gmtime(r.received_at / 1000))
        self.buf.setdefault(day, []).append(json.dumps(asdict(r), ensure_ascii=False, default=str))
        self.size += 1
        while self.size > self.max_lines:
            oldest = min(self.buf)
            self.buf[oldest].pop(0)
            if not self.buf[oldest]:
                del self.buf[oldest]
            self.size -= 1
            self.dropped += 1

    def flush(self) -> int:
        n = 0
        for day in sorted(self.buf):
            lines = self.buf[day]
            os.makedirs(self.dir, exist_ok=True)
            with open(os.path.join(self.dir, f"raw-{day}.jsonl.gz"), "ab") as f:
                f.write(gzip.compress(("\n".join(lines) + "\n").encode("utf-8")))
                f.flush()
                os.fsync(f.fileno())
            del self.buf[day]
            self.size -= len(lines)
            n += len(lines)
        return n
