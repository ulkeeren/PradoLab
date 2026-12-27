"""Free official data about more than prices (TG-78): who holds futures, what money costs, how dear a currency is, fear indices.

    python -m pradolab.xs.fundamentals --root E:\\tgdata     # downloads what is missing, one file at a time, to ROOT/fundamentals/raw

- CFTC, Commitments of Traders (public domain): positions of each Tuesday, published the Friday after at 15:30 New York time.
  `deacot`: all markets since 1986, commercial and non-commercial. `disagg` (commodities) and `fin` (financial): finer groups
  since June 2006.
- BIS: effective exchange rates, central bank rates, consumer prices. "BIS statistics", name the source.
- World Bank, Commodity Price Data ("Pink Sheet", CC BY 4.0): monthly AVERAGES, no price anyone could trade at.
- Bank of Canada: weekly commodity price indices since 1972.
- Caldara & Iacoviello, geopolitical risk (daily); Baker, Bloom & Davis, economic policy uncertainty (daily); Gilchrist &
  Zakrajsek as the Federal Reserve updates it, excess bond premium (monthly). All three are revised after the fact.
- Philadelphia Fed, Real-Time Data Set: first, second and third release of prices, jobs, production and housing starts.
`PRICES` are the files of `markets.py`, in ROOT/markets/raw. `joined.refresh` downloads what `changing` names every week (TG-86).
"""
import argparse
import datetime
import os
import re
import time
import zipfile

from ..record.backfill import OPENER, _req

CFTC = "https://www.cftc.gov/files/dea/history/"
BIS = "https://data.bis.org/static/bulk/"
PHILLY = "https://www.philadelphiafed.org/-/media/frbp/assets/surveys-and-data/real-time-data/data-files/xlsx/"
YEARS = range(2017, datetime.date.today().year + 1)
URLS = {url.rsplit("/", 1)[1].split("?")[0]: url for url in (
    CFTC + "deacot1986_2016.zip", *(f"{CFTC}deacot{y}.zip" for y in YEARS),
    CFTC + "fut_disagg_txt_hist_2006_2016.zip", *(f"{CFTC}fut_disagg_txt_{y}.zip" for y in YEARS),
    CFTC + "fin_fut_txt_2006_2016.zip", *(f"{CFTC}fut_fin_txt_{y}.zip" for y in YEARS),
    *(f"{BIS}{n}_csv_flat.zip" for n in ("WS_EER", "WS_CBPOL", "WS_LONG_CPI")),
    "https://thedocs.worldbank.org/en/doc/74e8be41ceb20fa0da750cda2f6b9e4e-0050012026/related/CMO-Historical-Data-Monthly.xlsx",
    "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls",
    "https://www.policyuncertainty.com/media/All_Daily_Policy_Data.csv",
    "https://www.federalreserve.gov/econres/notes/feds-notes/ebp_csv.csv",
    *(f"{PHILLY}{n}_first_second_third.xlsx" for n in ("pcpi", "pcpix", "pconx", "employ_pct_chg", "ipt", "hstarts")))}
URLS["BCPI_WEEKLY.csv"] = "https://www.bankofcanada.ca/valet/observations/group/BCPI_WEEKLY/csv"
FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
PRICES = {**{n: FRENCH + n for n in ("F-F_Research_Data_Factors_daily_CSV.zip", "5_Industry_Portfolios_daily_CSV.zip")},
          "feds200628.csv": "https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv",
          "H10.zip": "https://www.federalreserve.gov/datadownload/Output.aspx?rel=H10&filetype=zip"}
MOST, SPEED = 30 << 20, 1.5e6  # bytes a file, bytes a second: the recorder shares the line
MAGIC = {"zip": b"PK\x03\x04", "xlsx": b"PK\x03\x04", "xls": b"\xd0\xcf\x11\xe0"}


def changing(today: datetime.date) -> dict[str, str]:
    """{path below ROOT: url} of the files that are not finished yet. The CFTC's file of a year is, a month after its end."""
    years = {today.year, (today - datetime.timedelta(31)).year}
    of = {n: re.search(r"(\d{4})\.zip$", n) for n in URLS}
    return {**{f"markets/raw/{n}": u for n, u in PRICES.items()},
            **{f"fundamentals/raw/{n}": u for n, u in URLS.items() if not of[n] or int(of[n][1]) in years}}


def fetch(url: str, dest: str, opener=OPENER) -> int:
    """Bytes written; raises when the answer is not the kind of file its name says, is cut short or is too large."""
    got, began = bytearray(), time.monotonic()
    with opener(_req(url), timeout=60) as r:
        size = r.headers.get("Content-Length")
        while block := r.read(1 << 16):
            got += block
            if len(got) > MOST:
                raise ValueError(f"{url}: more than {MOST >> 20} MB")
            time.sleep(max(len(got) / SPEED - (time.monotonic() - began), 0))
        if r.status != 200 or size and int(size) != len(got):
            raise ValueError(f"{url}: status {r.status}, {len(got)} of {size} bytes")
    want = MAGIC.get(dest.rsplit(".", 1)[1])
    if want and not got.startswith(want) or not want and got.lstrip()[:1] in (b"", b"<"):
        raise ValueError(f"{url}: not a {dest.rsplit('.', 1)[1]} file, starts with {bytes(got[:40])!r}")
    with open(dest + ".part", "wb") as f:
        f.write(got)
    if dest.endswith(".zip") and zipfile.ZipFile(dest + ".part").testzip():
        raise ValueError(f"{url}: damaged zip")
    os.replace(dest + ".part", dest)
    return len(got)


def main() -> int:
    a = argparse.ArgumentParser(prog="python -m pradolab.xs.fundamentals")
    a.add_argument("--root", required=True)
    raw = os.path.join(a.parse_args().root, "fundamentals", "raw")
    os.makedirs(raw, exist_ok=True)
    total, failed = 0, []
    for name, url in URLS.items():
        dest = os.path.join(raw, name)
        if os.path.exists(dest):
            continue
        try:
            n = fetch(url, dest)
        except Exception as e:  # noqa: BLE001 - one source being down must not stop the others
            failed.append(name)
            print(f"FAILED {name}: {e}", flush=True)
            continue
        total += n
        print(f"{n / 1e6:7.2f} MB {name}", flush=True)
    print(f"{total / 1e6:.1f} MB downloaded, {len(failed)} of {len(URLS)} files failed")
    return bool(failed)


if __name__ == "__main__":
    raise SystemExit(main())
