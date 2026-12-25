"""Daily series from outside the exchange, dated by the day they describe: money in the system, the macro background and
public attention (TG-65).

`update(root)` downloads, `load(root)` reads ROOT/outside/<name>.json (each {series: {"YYYY-MM-DD": value}}) and the
release calendar; `aligned` puts a series on the panel's rows with its delay. A missing file is a missing key, never an
error.

| key | series | source and terms | known from |
|---|---|---|---|
| `stablecoins` | dollars of stablecoins outstanding | DefiLlama, free API without a key | day D + 2 |
| `tvl` | total value locked on a coin's chain, USD | DefiLlama | D + 2 |
| `macro` | `us2y`, `us10y`, `real10y`: par yields of Treasuries, the last inflation-protected | U.S. Treasury | D + 2 |
| | `fedfunds`: effective federal funds rate | Federal Reserve Bank of New York | D + 2 |
| | `dollar`: nominal broad dollar index | Federal Reserve Board, release H.10 | D + 8 |
| `views` | page views of a coin's Wikipedia article | Wikimedia REST API, CC0 | D + 2 |
| `releases` | [(UTC ms, kind)] of FOMC, CPI, payrolls | our calendar, `pradolab/macro` | the date only, in advance |

- DefiLlama's terms (defillama.com/terms, read 2026-12-23) allow personal, non-commercial use of the public API and
  forbid republishing the data: keep it out of the repository and off any page.
- Terms of the `macro` sources, read on 2026-12-25. Federal Reserve Board (federalreserve.gov/disclaimer.htm): public
  domain, cite the Board. New York Fed (newyorkfed.org/privacy/termsofuse): may be read by programs, stored and used,
  with "(c) Federal Reserve Bank of New York. Content from the New York Fed subject to the Terms of Use at
  newyorkfed.org."
  Treasury (home.treasury.gov): publishes these XML files for programs and states no condition on their use.
- The yields and the fed funds rate are the ones of the Board's release H.15, taken where H.15 takes them: the Board
  closes its own download pages between March and July 2027 and sends programs to FRED, whose terms forbid storing the
  data, building software on it and machine learning. For the same reason there is no VIX or Nasdaq (they belong to Cboe
  and Nasdaq) and no oil price (eia.gov answers programs without a key with 403) any more.
- Not point in time. DefiLlama revises its history (a protocol added today gets its past filled in), so `stablecoins`
  and `tvl` say what is known today about day D. Yields and page views are final; the dollar index is revised a little.
- `CHAINS` and `ARTICLES` were chosen in December 2026: a coin that nobody remembers has no article here. An article
  that was renamed keeps its readers: the views of all its titles are added up.
- Our calendar holds the date a release came out. One that was moved (the shutdown of autumn 2025) is known here
  earlier than it was in the world. shortcut: store the schedule as announced if a release date ever earns money.
"""
import gzip
import json
import os
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from urllib.parse import quote

import numpy as np

from ..macro import store
from .panel import DAY_MS

UA = "PradoLab-research/0.1"
GAP_S = 3.0  # Wikimedia answers 429 to a faster client
FIRST = "2019-06-01"
NAMES = ("stablecoins", "tvl", "macro", "views")
NEWS = ("FOMC", "CPI", "NFP")
MACRO = ("us2y", "us10y", "real10y", "fedfunds", "dollar")
TREASURY = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/pages/xml"
            "?data=daily_treasury_{}yield_curve&field_tdr_date_value={}")  # one file a year
H10 = "https://www.federalreserve.gov/releases/h10/summary/jrxwtfb_nb.htm"  # all days since 2006
EFFR = "https://markets.newyorkfed.org/api/rates/unsecured/effr/search.json?startDate={}&endDate={}&type=rate"
DEFAULT_LAG = 2  # days from the date of a value to the midnight it may be used
LAG = {"dollar": 8}  # published weekly
MAX_AGE = 14  # days a last value is carried: a long weekend, not a series that ended

# DefiLlama's chain -> the coins it belongs to (ids as in the sector map), layer 1 and 2 only.
CHAINS = {
    "Ethereum": ["ETH"], "Solana": ["SOL"], "Tron": ["TRX"], "BSC": ["BNB"], "Arbitrum": ["ARB"],
    "Avalanche": ["AVAX"], "Polygon": ["MATIC", "POL"], "OP Mainnet": ["OP"], "Sui": ["SUI"], "Aptos": ["APT"],
    "Near": ["NEAR"], "Cardano": ["ADA"], "Algorand": ["ALGO"], "Fantom": ["FTM"], "Sonic": ["S"], "TON": ["TON"],
    "Sei": ["SEI"], "Hedera": ["HBAR"], "MultiversX": ["EGLD"], "Kava": ["KAVA"], "Celo": ["CELO"],
    "Harmony": ["ONE"], "Vaulta": ["EOS", "A"], "Tezos": ["XTZ"], "Waves": ["WAVES"], "Conflux": ["CFX"],
    "Flow": ["FLOW"], "Starknet": ["STRK"], "ZKsync Era": ["ZK"], "Manta": ["MANTA"], "Metis": ["METIS"],
    "Stacks": ["STX"], "Stellar": ["XLM"], "XRPL": ["XRP"], "ICP": ["ICP"], "Berachain": ["BERA"],
    "Hyperliquid L1": ["HYPE"], "Injective": ["INJ"], "THORChain": ["RUNE"], "Monad": ["MON"], "Plasma": ["XPL"],
    "Movement": ["MOVE"], "Terra Classic": ["LUNA", "1000LUNC"], "Terra2": ["LUNA2"], "NEO": ["NEO"],
    "Ontology": ["ONT"], "Zilliqa": ["ZIL"], "Icon": ["ICX"], "Kaia": ["KLAY", "KAIA"], "Astar": ["ASTR"]}

# Coin, or the word for the whole market -> every title its English article has had.
ARTICLES = {
    "Cryptocurrency": ["Cryptocurrency"], "BTC": ["Bitcoin"], "ETH": ["Ethereum"], "LTC": ["Litecoin"],
    "DOGE": ["Dogecoin"], "XRP": ["XRP_Ledger", "Ripple_(payment_protocol)"],
    "ADA": ["Cardano_(blockchain_platform)", "Cardano_(cryptocurrency_platform)"],
    "SOL": ["Solana_(blockchain_platform)", "Solana_(blockchain)"],
    "DOT": ["Polkadot_(blockchain_platform)", "Polkadot_(cryptocurrency)"],
    "AVAX": ["Avalanche_(blockchain_platform)"],
    "TRX": ["Tron_(blockchain)", "Tron_(cryptocurrency)", "TRON_(cryptocurrency)"],
    "LINK": ["Chainlink_(blockchain_oracle)", "Chainlink_(blockchain)"], "MATIC": ["Polygon_(blockchain)"],
    "POL": ["Polygon_(blockchain)"], "1000SHIB": ["Shiba_Inu_(cryptocurrency)"], "BCH": ["Bitcoin_Cash"],
    "XLM": ["Stellar_(payment_network)"], "XMR": ["Monero", "Monero_(cryptocurrency)"], "ZEC": ["Zcash"],
    "DASH": ["Dash_(cryptocurrency)"], "EOS": ["EOS.IO"], "XTZ": ["Tezos"], "ALGO": ["Algorand"],
    "ETC": ["Ethereum_Classic"], "FIL": ["Filecoin"], "NEO": ["NEO_(cryptocurrency)"], "IOTA": ["IOTA_(technology)"],
    "LUNA": ["Terra_(blockchain)"], "LUNA2": ["Terra_(blockchain)"], "1000LUNC": ["Terra_(blockchain)"],
    "TON": ["The_Open_Network"], "HBAR": ["Hashgraph"], "BNB": ["Binance"], "FTT": ["FTX", "FTX_(company)"],
    "UNI": ["Uniswap"], "WLD": ["World_(blockchain)", "Worldcoin"], "TRUMP": ["$Trump"], "MELANIA": ["$Melania"],
    "AXS": ["Axie_Infinity"], "MANA": ["Decentraland"], "APE": ["Bored_Ape"], "WLFI": ["World_Liberty_Financial"],
    "PUMP": ["Pump.fun"]}


def get(url: str, parse=json.loads, retries: int = 4):
    """The parsed answer, None for a page that does not exist. One request per GAP_S; waits as told on 429."""
    for attempt in range(retries):
        time.sleep(GAP_S)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "gzip"})
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read()
            return parse(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code != 429 and e.code < 500 or attempt == retries - 1:
                raise
            time.sleep(float(e.headers.get("Retry-After") or 30 * 2 ** attempt))
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def _date(seconds) -> str:
    return datetime.fromtimestamp(int(seconds), timezone.utc).strftime("%Y-%m-%d")


def treasury(xml: str, field: str) -> dict[str, float]:
    """{date: yield} of one maturity ("BC_2YEAR") from a yearly file of the Treasury."""
    out = {}
    for entry in xml.split("</entry>"):
        day, value = (re.search(rf"<d:{f}\b[^>]*>([^<]+)", entry) for f in ("NEW_DATE", field))
        if day and value:
            out[day[1][:10]] = float(value[1])
    return out


def h10(html: str) -> dict[str, float]:
    """{date: value} of an H.10 history page; its holidays ("ND") are left out."""
    return {datetime.strptime(d, "%d-%b-%y").strftime("%Y-%m-%d"): float(v)
            for d, v in re.findall(r"<th[^>]*>\s*(\d+-[A-Z]{3}-\d\d)\s*</th>\s*<td[^>]*>\s*([\d.]+)\s*</td>", html)}


def _macro(last: str, get) -> dict[str, dict[str, float]]:
    out = {s: {} for s in MACRO}
    for year in range(int(FIRST[:4]), int(last[:4]) + 1):
        for curve, fields in (("", {"us2y": "BC_2YEAR", "us10y": "BC_10YEAR"}), ("real_", {"real10y": "TC_10YEAR"})):
            xml = get(TREASURY.format(curve, year), bytes.decode)
            for s, field in fields.items():
                out[s] |= treasury(xml, field)
    out["fedfunds"] = {r["effectiveDate"]: r["percentRate"] for r in get(EFFR.format(FIRST, last))["refRates"]}
    out["dollar"] = h10(get(H10, bytes.decode))
    if empty := [s for s, x in out.items() if not x]:
        raise ValueError(f"no values for {empty}: a source has changed its format")
    return out


def fetch(name: str, last: str, get=get) -> dict[str, dict[str, float]]:
    """{series: {date: value}} of one source up to the day `last` ("YYYY-MM-DD")."""
    if name == "stablecoins":
        rows = get("https://stablecoins.llama.fi/stablecoincharts/all")
        out = {"USD": {_date(r["date"]): r["totalCirculating"]["peggedUSD"] for r in rows}}
    elif name == "tvl":
        found = {c: get(f"https://api.llama.fi/v2/historicalChainTvl/{quote(c)}") for c in CHAINS}
        out = {c: {_date(r["date"]): r["tvl"] for r in rows} for c, rows in found.items() if rows}
    elif name == "macro":
        out = _macro(last, get)
    else:
        base = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user"
        out = {}
        for title in dict.fromkeys(t for titles in ARTICLES.values() for t in titles):
            d = get(f"{base}/{quote(title, safe='')}/daily/{FIRST.replace('-', '')}/{last.replace('-', '')}")
            if d:
                out[title] = {"-".join((i["timestamp"][:4], i["timestamp"][4:6], i["timestamp"][6:8])): i["views"]
                              for i in d["items"]}
    return {s: {d: v for d, v in x.items() if FIRST <= d <= last} for s, x in out.items()}


def update(root, last: str, names=NAMES, get=get):
    """Download the sources in `names` up to the day `last` and replace their files."""
    os.makedirs(os.path.join(root, "outside"), exist_ok=True)
    for name in names:
        path = os.path.join(root, "outside", f"{name}.json")
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(fetch(name, last, get), f)
        os.replace(path + ".tmp", path)


def load(root, calendar_root=None) -> dict:
    """What is stored, for `ctx["outside"]` (keys: the module doc). `calendar_root` holds macro/ if `root` does not."""
    out = {}
    for name in NAMES:
        path = os.path.join(root, "outside", f"{name}.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                out[name] = json.load(f)
    rows = store.load(calendar_root or root)
    releases = sorted({(r["ts"], r["kind"]) for r in rows if r["kind"] in NEWS and r["exact"]})
    return out | ({"releases": releases} if releases else {})


def aligned(series: dict[str, float], day: np.ndarray, lag: int = DEFAULT_LAG) -> np.ndarray:
    """[T] the newest value that was known at each midnight `day` (a value dated D counts from day D + `lag`), NaN if it
    is more than MAX_AGE days older than that."""
    if not series:
        return np.full(len(day), np.nan)
    dates = sorted(series)
    known = np.array(dates, dtype="datetime64[D]").astype(np.int64) * DAY_MS + lag * DAY_MS
    i = np.searchsorted(known, day, "right") - 1
    ok = (i >= 0) & (day - known[np.maximum(i, 0)] <= MAX_AGE * DAY_MS)
    return np.where(ok, np.array([series[d] for d in dates], dtype=float)[np.maximum(i, 0)], np.nan)


def views(series: dict, name: str) -> dict[str, float]:
    """The daily views of a coin's article under all its titles."""
    out = {}
    for title in ARTICLES[name]:
        for d, v in series.get(title, {}).items():
            out[d] = out.get(d, 0) + v
    return out
