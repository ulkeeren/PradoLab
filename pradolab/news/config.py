"""news_sources.toml: load with stdlib tomllib and validate everything before the service starts.

Secrets never live in the config: a value like "${X_BEARER_TOKEN}" is filled in at runtime from the environment
or from `.env`, which is read only when an enabled source needs a variable (`Secrets`).
"""
import os
import re
import tomllib
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "news_sources.toml"

# type -> (required keys, minimum poll interval in seconds or None for streams)
TYPES = {
    "rss": (("url",), 10),
    "telegram_web": (("channel",), 10),
    "bluesky": ((), None),
    "gdelt": (("query",), 60),
    "html": (("url", "item"), 30),
    "calendar": (("url", "format"), 60),
    "json_api": (("url", "items_path"), 10),
    "x": (("rules",), None),
    "telegram_mtproto": (("channels",), None),
}
CALENDAR_FORMATS = ("ff_json", "fomc_html", "tcmb_ppk_html")
# Who wins when sources carry the same story: a copy from a higher rank takes over title, text, author and sentiment.
# Per source `trust = 0..100` overrides these defaults (official feeds get 90 in news_sources.toml).
DEFAULT_TRUST = {"calendar": 80, "rss": 60, "html": 60, "json_api": 50, "gdelt": 40, "telegram_web": 40,
                 "telegram_mtproto": 40, "x": 30, "bluesky": 20}


def trust_rank(source: dict) -> int:
    return int(source.get("trust", DEFAULT_TRUST.get(source.get("type"), 0)))


# A source whose newest item is older than this is flagged stale in health (a dead feed still answers 200).
# Per source `max_age = "12h"` overrides; calendars are exempt (they announce the future, not news).
DEFAULT_MAX_AGE = {"rss": "7d", "html": "3d", "json_api": "2d", "gdelt": "1d", "telegram_web": "2d",
                   "telegram_mtproto": "2d", "x": "1d", "bluesky": "1d"}
_DURATION = re.compile(r"^(\d+(?:\.\d+)?)([smhd])$")
_UNIT = {"s": 1, "m": 60, "h": 3600, "d": 86400}


def parse_duration(v) -> float:
    """'45s', '90m', '6h', '3d' -> seconds."""
    m = _DURATION.match(v.strip()) if isinstance(v, str) else None
    if not m:
        raise ValueError(f"expected a duration like '90m', '6h' or '3d', got {v!r}")
    return float(m.group(1)) * _UNIT[m.group(2)]


def max_age_s(source: dict) -> float | None:
    if source.get("type") == "calendar":
        return None
    v = source.get("max_age", DEFAULT_MAX_AGE.get(source.get("type")))
    return parse_duration(v) if v else None
_ID = re.compile(r"^[a-z0-9][a-z0-9_\-]{0,63}$")


class ConfigError(ValueError):
    pass


def load(path=None) -> dict:
    """Parsed and validated config; raises ConfigError listing every problem at once."""
    path = Path(path or DEFAULT_CONFIG)
    try:
        with open(path, "rb") as f:
            cfg = tomllib.load(f)
    except FileNotFoundError:
        raise ConfigError(f"config not found: {path}") from None
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from None
    validate(cfg)
    return cfg


def validate(cfg: dict) -> None:
    errors = []
    seen = set()
    sources = cfg.get("source", [])
    if not isinstance(sources, list):
        errors.append("[[source]] must be an array of tables")
        sources = []
    for i, s in enumerate(sources):
        where = f"source[{i}] {s.get('id', '?')!r}"
        sid = s.get("id")
        if not isinstance(sid, str) or not _ID.match(sid):
            errors.append(f"{where}: id must be lower-case letters, digits, _ or -")
        elif sid in seen:
            errors.append(f"{where}: duplicate id")
        seen.add(sid)
        t = s.get("type")
        if t not in TYPES:
            errors.append(f"{where}: unknown type {t!r} (one of {', '.join(TYPES)})")
            continue
        required, min_interval = TYPES[t]
        for key in required:
            if not s.get(key):
                errors.append(f"{where}: missing {key!r}")
        if "interval" in s:
            iv = s["interval"]
            if min_interval is None:
                errors.append(f"{where}: {t} is a stream, it takes no interval")
            elif not isinstance(iv, (int, float)) or iv < min_interval:
                errors.append(f"{where}: interval must be a number >= {min_interval} s")
        if not isinstance(s.get("enabled", True), bool):
            errors.append(f"{where}: enabled must be true or false")
        if "trust" in s and not (isinstance(s["trust"], int) and 0 <= s["trust"] <= 100):
            errors.append(f"{where}: trust must be an integer 0..100")
        if "tz" in s and not (isinstance(s["tz"], (int, float)) and -12 <= s["tz"] <= 14):
            errors.append(f"{where}: tz must be hours east of UTC (-12..14)")
        if "timeout" in s and not (isinstance(s["timeout"], (int, float)) and 1 <= s["timeout"] <= 120):
            errors.append(f"{where}: timeout must be 1..120 seconds")
        if "max_age" in s:
            try:
                parse_duration(s["max_age"])
            except ValueError as e:
                errors.append(f"{where}: max_age: {e}")
        if t == "calendar" and s.get("format") not in CALENDAR_FORMATS:
            errors.append(f"{where}: format must be one of {CALENDAR_FORMATS}")
        if t == "bluesky" and not (s.get("dids") or s.get("handles") or s.get("keywords")):
            errors.append(f"{where}: needs dids, handles and/or keywords (the unfiltered firehose is not allowed)")
        if t == "html" and "link" in s and not isinstance(s["link"], str):
            errors.append(f"{where}: link must be a CSS selector string")
        for key in ("keywords", "dids", "handles", "rules", "channels"):
            if key in s and not (isinstance(s[key], list) and all(isinstance(x, str) for x in s[key])):
                errors.append(f"{where}: {key} must be a list of strings")
    for name, rule in cfg.get("topics", {}).items():
        if not isinstance(rule, dict) or not (rule.get("keywords") or rule.get("regex")):
            errors.append(f"topic {name!r}: needs keywords and/or regex")
            continue
        for rx in rule.get("regex", []):
            try:
                re.compile(rx)
            except re.error as e:
                errors.append(f"topic {name!r}: bad regex {rx!r}: {e}")
    mb = cfg.get("service", {}).get("max_response_mb", 10)
    if not (isinstance(mb, (int, float)) and 0 < mb <= 200):
        errors.append("[service] max_response_mb must be a number in (0, 200]")
    aliases = cfg.get("symbols", {}).get("aliases", {})
    if not all(isinstance(v, str) for v in aliases.values()):
        errors.append("[symbols.aliases] values must be tickers (strings)")
    if cfg.get("sentiment", {}).get("scorer", "lexicon") not in ("lexicon", "finbert"):
        errors.append("[sentiment] scorer must be 'lexicon' or 'finbert'")
    if errors:
        raise ConfigError("invalid news config:\n  " + "\n  ".join(errors))


class MissingSecret(KeyError):
    pass


class Secrets:
    """${NAME} lookup: the environment first, then `.env` (KEY=VALUE lines) in the working directory or the nearest one above it
    (a worktree lies inside the main folder, where the file is), read lazily and never logged."""
    _VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

    def __init__(self, env_file=".env"):
        self.env_file = env_file
        self._dotenv: dict | None = None
        self.used: set[str] = set()  # values handed out, so error messages can be redacted

    def get(self, name: str) -> str:
        v = os.environ.get(name)
        if v is None:
            if self._dotenv is None:
                self._dotenv = _read_dotenv(self.env_file)
            v = self._dotenv.get(name)
        if not v:
            raise MissingSecret(name)
        self.used.add(v)
        return v

    def fill(self, s: str) -> str:
        return self._VAR.sub(lambda m: self.get(m.group(1)), s)

    def redact(self, msg: str) -> str:
        for v in self.used:
            msg = msg.replace(v, "***")
        return msg


def _read_dotenv(path) -> dict:
    out = {}
    if not os.path.isabs(path):
        here = Path.cwd()
        path = next((d / path for d in (here, *here.parents) if (d / path).is_file()), path)
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    out[k.strip().removeprefix("export ").strip()] = v.strip().strip("\"'")
    except FileNotFoundError:
        pass
    return out
