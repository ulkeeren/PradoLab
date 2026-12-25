"""Outside data: parsing, storage, and above all the day from which a value may be used (TG-65)."""
import numpy as np
import pytest

from pradolab.xs import outside

DAY = 86_400_000
ms = lambda s: int(np.datetime64(s, "ms").astype(np.int64))  # noqa: E731


def test_a_value_is_known_only_after_its_lag_and_not_forever():
    day = np.arange(ms("2024-01-01"), ms("2024-02-10"), DAY)
    x = outside.aligned({"2024-01-03": 1.0, "2024-01-05": 2.0}, day, lag=2)
    assert np.isnan(x[:4]).all()  # midnight of the 4th: the value of the 3rd is not out yet
    assert x[4] == x[5] == 1 and x[6] == 2  # known at midnight of the 5th, the next one at midnight of the 7th
    assert x[6 + outside.MAX_AGE] == 2 and np.isnan(x[7 + outside.MAX_AGE:]).all()
    assert np.isnan(outside.aligned({}, day)).all()


def entry(day, **fields):
    return f'<entry><d:NEW_DATE m:type="Edm.DateTime">{day}T00:00:00</d:NEW_DATE>' + "".join(
        f'<d:{k} m:type="Edm.Double">{v}</d:{k}>' for k, v in fields.items()) + "</entry>"


def fake(url, parse=None):
    if "stablecoincharts" in url:
        return [{"date": "1704067200", "totalCirculating": {"peggedUSD": 5.0, "peggedEUR": 9}},
                {"date": "1893456000", "totalCirculating": {"peggedUSD": 6.0}}]  # after the last day asked for
    if "historicalChainTvl" in url:
        return [{"date": 1704067200, "tvl": 7}] if "Tron" in url or "OP%20Mainnet" in url else None
    if "treasury.gov" in url:
        if not url.endswith("=2024"):
            return "<feed></feed>"
        if "real_yield" in url:
            return entry("2024-01-02", TC_5YEAR=1.9, TC_10YEAR=1.74)
        return entry("2024-01-02", BC_2YEAR=4.33, BC_10YEAR=3.95, BC_30YEAR=4.08) + entry("2024-01-03", BC_10YEAR=3.91)
    if "newyorkfed" in url:
        assert "startDate=2019-06-01&endDate=2024-01-10" in url
        return {"refRates": [{"effectiveDate": "2024-01-02", "type": "EFFR", "percentRate": 5.33}]}
    if "federalreserve.gov" in url:
        return """<tr><th id="r1" headers="a1"> 1-JAN-24 </th><td headers="a2 a1 r1">      ND     </td></tr>
                  <tr><th id="r1" headers="a1"> 2-JAN-24 </th><td headers="a2 a1 r1">  119.5   </td></tr>
                  <tr><th id="r1" headers="a1">11-JAN-24 </th><td headers="a2 a1 r1">  119.9   </td></tr>"""
    assert "/user/" in url and "/daily/20190601/20240110" in url
    old = "Ripple_%28payment_protocol%29" in url
    return {"items": [{"timestamp": "2024010100", "views": 3 if old else 10}]} if old or "XRP_Ledger" in url else None


def test_every_source_becomes_dated_series_and_comes_back_from_disk(tmp_path):
    outside.update(tmp_path, "2024-01-10", ("stablecoins", "tvl", "views"), fake)
    x = outside.load(tmp_path)
    assert x["stablecoins"] == {"USD": {"2024-01-01": 5.0}}
    assert x["tvl"] == {"Tron": {"2024-01-01": 7}, "OP Mainnet": {"2024-01-01": 7}}  # unknown chains are skipped
    assert "macro" not in x and "releases" not in x  # never downloaded: no key, no error
    assert outside.views(x["views"], "XRP") == {"2024-01-01": 13}  # both titles of a renamed article
    assert outside.views(x["views"], "BTC") == {}
    outside.update(tmp_path, "2024-01-10", ("macro",), fake)
    assert outside.load(tmp_path)["macro"] == {
        "us2y": {"2024-01-02": 4.33}, "us10y": {"2024-01-02": 3.95, "2024-01-03": 3.91},  # a missing maturity stays so
        "real10y": {"2024-01-02": 1.74}, "fedfunds": {"2024-01-02": 5.33}, "dollar": {"2024-01-02": 119.5}}


def test_a_source_that_changed_its_format_does_not_replace_the_stored_file(tmp_path):
    outside.update(tmp_path, "2024-01-10", ("macro",), fake)
    with pytest.raises(ValueError, match="dollar"):
        outside.update(tmp_path, "2024-01-10", ("macro",),
                       lambda url, parse=None: "<html></html>" if "h10" in url else fake(url))
    assert outside.load(tmp_path)["macro"]["dollar"] == {"2024-01-02": 119.5}


def test_every_mapped_coin_is_in_the_sector_map():
    from pradolab.xs import sectors
    known = sectors.load()["asset"]
    assert not {c for coins in outside.CHAINS.values() for c in coins} - set(known)
    assert not set(outside.ARTICLES) - set(known) - {"Cryptocurrency"}
