"""Sector maps: hand-curated, versioned TOML files in `sectors/`, one per asset class (crypto.toml today).

A map lists instrument ids per sector. The logic here only sees {id: sector}; how an exchange symbol becomes an id is
the one venue-specific step (`instrument_id`: Binance USD-M drops the quote currency). An equity map would list
tickers under GICS-style sectors and pass its symbols through unchanged.
"""
import os
import tomllib

QUOTES = ("USDT", "USDC", "BUSD")
OTHER = "Other"


def load(name: str = "crypto", path: str | None = None) -> dict:
    """{"version", "updated", "excluded": [sectors], "sectors": {sector: [ids]}, "asset": {id: sector}} of the map
    `sectors/<name>.toml` (or the file at `path`). An id listed twice is an error: the file is edited by hand."""
    path = path or os.path.join(os.path.dirname(__file__), "sectors", f"{name}.toml")
    with open(path, "rb") as f:
        doc = tomllib.load(f)
    asset = {}
    for sector, ids in doc["sectors"].items():
        for i in ids:
            if i in asset:
                raise ValueError(f"{path}: {i!r} is listed twice ({asset[i]} and {sector})")
            asset[i] = sector
    unknown = set(doc.get("excluded", [])) - set(doc["sectors"])
    if unknown:
        raise ValueError(f"{path}: excluded sectors {sorted(unknown)} are not defined")
    return {"version": doc["version"], "updated": doc.get("updated"), "excluded": list(doc.get("excluded", [])),
            "sectors": doc["sectors"], "asset": asset}


def instrument_id(symbol: str) -> str:
    """BTCUSDT -> BTC, 1000PEPEUSDT -> 1000PEPE: a Binance perp's symbol without its quote currency."""
    for q in QUOTES:
        if symbol.endswith(q) and len(symbol) > len(q):
            return symbol[:-len(q)]
    return symbol


def sector_of(symbols, smap: dict) -> list[str]:
    """Each symbol's sector, "Other" when the map does not list it."""
    return [smap["asset"].get(instrument_id(s), OTHER) for s in symbols]
