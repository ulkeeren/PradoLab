"""New papers of the journals we follow, and the ones that bear on our work (TG-92).

    python -m research.journals --out E:\\tgdata\\papers\\journals.json            fetch what is new since the last run and print it
    python -m research.journals --out E:\\tgdata\\papers\\journals.json --top 40    the most cited per year, of all we know

Titles, abstracts, dates and citation counts come from Crossref's open catalogue, one request at a time. No full texts.
"""
import argparse
import html
import json
import os
import re
import time
import urllib.parse
from datetime import date, timedelta

from pradolab.record.futures import request_json

JOURNALS = {
    "1467-9965": "Mathematical Finance", "1469-7696": "Quantitative Finance", "1945-497X": "SIAM J. Financial Mathematics",  # named by the user; the last two are not Q1
    # Q1 in finance, economics or operations research by SJR 2025
    "1432-1122": "Finance and Stochastics", "2199-4730": "Financial Innovation", "1479-8417": "J. Financial Econometrics", "0169-2070": "Int. J. Forecasting",
    # as well; many thousand papers each: `seen` was set to 27 December 2026 in the file, so only newer ones are fetched
    "0022-1082": "J. of Finance", "0304-405X": "J. of Financial Economics", "0893-9454": "Review of Financial Studies", "1572-3097": "Review of Finance",
    "0022-1090": "J. of Financial and Quantitative Analysis", "0025-1909": "Management Science", "0735-0015": "J. of Business & Economic Statistics",
    "0304-4076": "J. of Econometrics", "0378-4266": "J. of Banking & Finance", "0927-5398": "J. of Empirical Finance", "1386-4181": "J. of Financial Markets",
    "1057-5219": "Int. Review of Financial Analysis", "0377-2217": "European J. of Operational Research", "0957-4174": "Expert Systems with Applications"}
TOPICS = {
    "regimes": r"regime|markov.switch|hidden markov|jump model|change.?point|structural break|bull and bear",
    "labels": r"meta.?label|triple.?barrier|label(l)?ing",
    "bars": r"information.driven|dollar bar|volume (bar|clock|time)|business time|intrinsic time|trade time|event time|directional change",
    "overfitting": r"overfit|multiple testing|data.snooping|deflated|reality check|false discover|p.hacking|out.of.sample performance",
    "learning": r"machine learning|boosting|xgboost|random forest|deep learning|neural net|reinforcement learning|\blstm\b|transformer",
    "portfolio": r"portfolio (selection|optimi[sz]ation|choice|construction|allocation)|risk parity|mean.variance|covariance (matrix|estimat)|asset allocation|kelly",
    "volatility": r"realized vol|volatility forecast|rough vol|volatility model|volatility.manag|volatility target",
    "signals": r"momentum|trend.follow|mean.rever|pairs trading|statistical arbitrage|cross.section|carry trade|technical (analysis|trading)|return predictab",
    "microstructure": r"order (book|flow|imbalance)|market impact|price impact|optimal execution|transaction cost|slippage|market making|liquidity provision",
    "crypto": r"bitcoin|crypto|perpetual|funding rate",
    "options": r"option (return|pric|trad|market|strateg)|(index|equity|stock|bitcoin|crypto\w*) options|implied volatilit|variance risk premi|delta.hedg|straddle",
}
BROAD = {"Management Science", "European J. of Operational Research", "Expert Systems with Applications"}  # most of their papers are not on finance
FINANCE = r"\b(stock (market|price|return|trad|index|select)|equit(y|ies)|financial|trading|traders?|investors?|investment|portfolio|crypto|bitcoin|futures|hedging|arbitrage|exchange rate|foreign exchange|bonds?\b|currenc|volatility|order book|return predict|transaction cost|risk.adjusted|asset (return|pric)|option (pric|market))"
FIELDS = "DOI,title,abstract,author,published,is-referenced-by-count,license,type"


def paper(x: dict, journal: str) -> dict:
    text = lambda v: re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", v or ""))).strip()  # noqa: E731
    when = ((x.get("published") or {}).get("date-parts") or [[None]])[0]
    return {"title": text((x.get("title") or [""])[0]), "journal": journal, "date": "-".join(f"{v:02d}" for v in when if v), "cited": x.get("is-referenced-by-count", 0),
            "authors": ", ".join(a.get("family", a.get("name", "")) for a in x.get("author", ())), "abstract": text(x.get("abstract")),
            "open": any("creativecommons" in v.get("URL", "") for v in x.get("license", ()))}


def topics(p: dict) -> list[str]:
    text = f"{p['title']} {p['abstract']}"
    if p["journal"] in BROAD and not re.search(FINANCE, text, re.I):
        return []
    return [t for t, rx in TOPICS.items() if re.search(rx, text, re.I)]


def fetch(issn: str, since: str | None = None, get=request_json, pause: float = 6.0) -> dict[str, dict]:
    """{DOI: paper} of a journal; `since` "2026-12-01": only those that came into the catalogue from that day on."""
    out, cursor = {}, "*"
    while True:
        q = {"rows": 500, "cursor": cursor, "select": FIELDS, "filter": "type:journal-article" + (f",from-created-date:{since}" if since else "")}
        m = get(f"https://api.crossref.org/journals/{issn}/works?{urllib.parse.urlencode(q)}")["message"]
        out |= {x["DOI"].lower(): paper(x, JOURNALS[issn]) for x in m["items"]}
        cursor = m.get("next-cursor")
        if len(m["items"]) < q["rows"] or not cursor:
            return out
        time.sleep(pause)


def update(path, get=request_json, today: date | None = None, pause: float = 6.0) -> list[str]:
    """Brings the file up to date and returns the DOIs that are new; a journal's first run brings all its papers and counts none as new."""
    today = today or date.today()
    known = {"seen": {}, "papers": {}}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            known = json.load(f)
    new = []
    for issn in JOURNALS:
        last = known["seen"].get(issn)
        got = fetch(issn, (date.fromisoformat(last) - timedelta(days=7)).isoformat() if last else None, get, pause)  # it may come in late
        new += [d for d in got if last and d not in known["papers"]]
        known["papers"] |= got
        known["seen"][issn] = today.isoformat()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(f"{path}.tmp", "w", encoding="utf-8") as f:
            json.dump(known, f, ensure_ascii=False)
        os.replace(f"{path}.tmp", path)
        time.sleep(pause)
    return new


def a_year(p: dict, today: date) -> float:
    return p["cited"] / max(today.year + 1 - int(p["date"][:4] or today.year), 1)


def line(doi: str, p: dict) -> str:
    return f"{p['date']:<10} {p['cited']:>5} {'open' if p['open'] else '    '} {p['journal']}: {p['title']} ({p['authors'][:60]}) [{', '.join(topics(p))}] https://doi.org/{doi}"


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--out", required=True)
    a.add_argument("--top", type=int, help="print this many of each topic instead of fetching")
    a = a.parse_args()
    if a.top is None:
        new = update(a.out)
    with open(a.out, encoding="utf-8") as f:
        papers = {d: p for d, p in json.load(f)["papers"].items() if p["journal"] in JOURNALS.values()}  # some are no longer followed
    if a.top is None:
        ours = [d for d in new if topics(papers[d])]
        print(f"{len(papers)} papers known, {len(new)} new, {len(ours)} of them on our topics")
        for d in sorted(ours, key=lambda d: -len(topics(papers[d]))):
            print(line(d, papers[d]) + f"\n    {papers[d]['abstract'][:600]}")
        return
    for t in TOPICS:
        hits = [d for d, p in papers.items() if t in topics(p)]
        print(f"\n== {t}: {len(hits)}")
        for d in sorted(hits, key=lambda d: -a_year(papers[d], date.today()))[:a.top]:
            print(line(d, papers[d]))


if __name__ == "__main__":
    main()
