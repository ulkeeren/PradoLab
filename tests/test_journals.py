import json
from datetime import date
from urllib.parse import parse_qs, urlparse

import pytest

from research import journals as J


def item(doi, title, abstract="", cited=0, year=2026, url=""):
    return {"DOI": doi, "title": [title], "abstract": abstract, "is-referenced-by-count": cited, "published": {"date-parts": [[year, 3]]},
            "author": [{"family": "Ang"}, {"name": "A Lab"}], "license": [{"URL": url}]}


class Catalogue:
    """Crossref with one journal's papers, handed out in pages."""

    def __init__(self, items):
        self.items, self.asked = items, []

    def __call__(self, url):
        q = parse_qs(urlparse(url).query)
        self.asked.append(q)
        if "/1467-9965/" not in url:
            return {"message": {"items": [], "next-cursor": "x"}}
        at, rows = int(q["cursor"][0].replace("*", "0")), int(q["rows"][0])
        return {"message": {"items": self.items[at:at + rows], "next-cursor": str(at + rows)}}


def test_a_first_run_reads_every_page_and_later_runs_tell_what_is_new(tmp_path):
    path = tmp_path / "papers" / "journals.json"
    cat = Catalogue([item(f"10.1/{i}", "On something else") for i in range(1203)])
    assert J.update(path, cat, date(2026, 12, 27), 0) == []
    assert len(json.loads(path.read_text(encoding="utf-8"))["papers"]) == 1203
    cat.items, cat.asked = [item("10.1/5", "On something else", cited=9), item("10.1/NEW", "Regimes and meta-labeling")], []
    assert J.update(path, cat, date(2027, 1, 3), 0) == ["10.1/new"]
    assert all("from-created-date:2026-12-20" in q["filter"][0] for q in cat.asked)  # a week before the last run
    got = json.loads(path.read_text(encoding="utf-8"))
    assert got["papers"]["10.1/5"]["cited"] == 9 and got["seen"]["1467-9965"] == "2027-01-03"


def test_a_paper_is_plain_text_with_its_topics():
    p = J.paper(item("d", "Triple-barrier labelling", "<jats:p>Trading costs &amp; a <i>hidden Markov</i>\n model</jats:p>", 4, 2025, "https://creativecommons.org/licenses/by/4.0/"), "X")
    assert p["abstract"] == "Trading costs & a hidden Markov model" and p["open"] and p["date"] == "2025-03" and p["authors"] == "Ang, A Lab"
    assert J.topics(p) == ["regimes", "labels"]
    assert J.topics(J.paper(item("d", "Expected Option Returns"), "X")) == ["options"] and not J.topics(J.paper(item("d", "The option to wait in shipping"), "X"))
    broad = "Expert Systems with Applications"
    assert J.topics(J.paper(item("d", "Stock price forecasting with a transformer"), broad)) == ["learning"] and not J.topics(J.paper(item("d", "A transformer for crop videos"), broad))
    assert J.a_year(p, date(2026, 12, 27)) == pytest.approx(2.0)
    assert J.paper({"DOI": "d"}, "X")["title"] == "" and J.a_year(J.paper({"DOI": "d"}, "X"), date(2026, 1, 1)) == 0
