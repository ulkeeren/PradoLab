"""Enrichment at ingest: symbol linking to our Binance universe, topic rules, sentiment scorers. Pure stdlib."""
import glob
import json
import logging
import os
import re

from .model import fold, tokens

log = logging.getLogger("pradolab.news")


def latest_universe(root) -> tuple[str, list[str]]:
    """(path, symbols) of the newest thresholds-*.json the recorder wrote; ("", []) when there is none."""
    files = sorted(glob.glob(os.path.join(root, "meta", "exchange=binance_futures", "thresholds-*.json")))
    if not files:
        return "", []
    with open(files[-1], encoding="utf-8") as f:
        return files[-1], sorted(json.load(f))


# Tickers that are also everyday words or acronyms: linked only as $CASHTAG or a pair (ONE/USDT), never bare.
STOP = set("""
ACE ACT ALL AND ANT APE APP ARC ARK AT AVA BAN BAND BANK BAS BAT BE BEAT BILL BIO BLESS BOT CAP CAT CEO CFO CHIP CPI
CROSS CTO DATA DEEP DOGS EDGE EPS ERA ETF EU FED FIGHT FLEX FLOW FOMC FOR FORM GAS GDP GUN HOME HOT ID IN IO IPO IT
JOE KITE LAB LAYER LIGHT LIT LITE MAGIC MASK ME MEGA MEME MET MOVE NET NEW NIGHT NOT NOW OF ON ONE OPEN OR ORDER
PEOPLE PLAY POWER PROVE PUMP RARE RE RED REZ RIVER ROBO SAFE SAGA SEC SHELL SIGN SIREN SKY SPACE SPELL STABLE STAR
SUN SUPER TAG TAKE TEAM THE TO TOWN TREE TRUMP TRUST TRUTH TURBO TURTLE UK UN US USA USUAL USELESS VELVET WEN WET
AI AML API APR APY ATH ATL AUM BB BOE BOJ CET CEX COO DAO DEX DOJ ECB EST ET EV FBI FTC GBP GMT GPS HFT IMF IP IRS
JPY KYC MOM NATO NFP NFT OP OPEC OTC PCE PMI PPI PST QOQ TVL USD UTC YOY
""".split())

_MULT = re.compile(r"^(1000000|1000|1M)(?=[A-Z])")


class SymbolLinker:
    """Text -> our symbols (BTCUSDT ...) from cashtags, pairs, upper-case tickers and coin/company names.

    Bare tickers must be written in capitals, at least 3 characters (2 inside parentheses: "(GS)"), not in STOP,
    and not on a mostly-capitals line ("TRUMP SAYS ..."), which keeps common words from matching. `aliases` maps
    lower-case names to a ticker or symbol ({"bitcoin": "BTC", "pepe": "1000PEPE"}).
    """

    def __init__(self, symbols, aliases: dict | None = None):
        self.by_ticker: dict[str, str] = {}
        self.cjk: dict[str, str] = {}
        for sym in symbols:
            base = sym.removesuffix("USDT")
            if not base:
                continue
            if not base.isascii():
                self.cjk[base] = sym  # no word boundaries in CJK: substring match
                continue
            self.by_ticker[base] = sym
            short = _MULT.sub("", base)
            self.by_ticker.setdefault(short, sym)  # PEPE -> 1000PEPEUSDT unless a plain PEPEUSDT exists
        self.names: dict[str, str] = {}
        for name, target in (aliases or {}).items():
            sym = self.by_ticker.get(target.upper().removesuffix("USDT"))
            if sym:
                self.names[fold(name)] = sym
        self.name_re = (re.compile(r"(?<!\w)(" + "|".join(sorted(map(re.escape, self.names), key=len, reverse=True))
                                   + r")(?!\w)") if self.names else None)

    _CASHTAG = re.compile(r"(?<![\w$])\$([A-Za-z][A-Za-z0-9]{0,14})\b")
    _PAIR = re.compile(r"\b([A-Z0-9]{1,15})[/\-]?(USDT|USDC|USD|PERP)\b")
    _BARE = re.compile(r"(?<![\w$])([A-Z][A-Z0-9]{2,14})\b")
    _PAREN = re.compile(r"\(([A-Z][A-Z0-9]{1,14})\)")  # "Goldman Sachs (GS)": two letters are fine here

    def link(self, text: str) -> list[str]:
        found: set[str] = set()
        for m in self._CASHTAG.finditer(text):
            if s := self.by_ticker.get(m.group(1).upper()):
                found.add(s)
        for m in self._PAIR.finditer(text):
            if s := self.by_ticker.get(m.group(1)):
                found.add(s)
        for m in self._PAREN.finditer(text):
            if m.group(1) not in STOP and (s := self.by_ticker.get(m.group(1))):
                found.add(s)
        for line in text.splitlines():
            letters = [c for c in line if c.isalpha()]
            if len(letters) > 12 and sum(c.isupper() for c in letters) > 0.6 * len(letters):
                continue
            for m in self._BARE.finditer(line):
                t = m.group(1)
                if t not in STOP and (s := self.by_ticker.get(t)):
                    found.add(s)
        if self.name_re:
            for m in self.name_re.finditer(fold(text)):
                found.add(self.names[m.group(1)])
        for name, s in self.cjk.items():
            if name in text:
                found.add(s)
        return sorted(found)


def _term_pattern(term: str) -> str:
    """'faiz kararı' -> exact words; 'atan*' -> prefix (Turkish suffixes, plurals)."""
    t = fold(term.strip())
    if t.endswith("*"):
        return re.escape(t[:-1]) + r"\w*"
    return re.escape(t)


class TopicTagger:
    """Config rules -> topic tags. `keywords` match whole words case/accent-insensitively in any language
    (a trailing * makes a prefix); `regex` entries run case-insensitively on the original text."""

    def __init__(self, rules: dict):
        self.rules = []
        for name, r in rules.items():
            kws = [_term_pattern(k) for k in r.get("keywords", [])]
            kw_re = re.compile(r"(?<!\w)(" + "|".join(kws) + r")(?!\w)") if kws else None
            regexes = [re.compile(x, re.I) for x in r.get("regex", [])]
            self.rules.append((name, kw_re, regexes))

    def tag(self, text: str) -> list[str]:
        folded = fold(text)
        return [name for name, kw_re, regexes in self.rules
                if (kw_re and kw_re.search(folded)) or any(x.search(text) for x in regexes)]


# Small finance lexicon (inspired by Loughran-McDonald plus crypto and Turkish market words). Weight +-1, or +-2 for
# strong words; a trailing * matches any ending. Negators within the 3 previous words flip the sign.
POSITIVE = """
approv* gain* surg* soar* rall* jump* climb* rebound* recover* bullish beat beats upgrad* outperform* inflow*
partnership* adopt* launch* listing boost* strong* growth grow* profit* win wins expand* breakout* uptrend higher
rise rises rising rose positive optimis* easing
yüksel* artış* artt* kazanç* olumlu büyüme
""".split()
POSITIVE_STRONG = "skyrocket* ath soars surges".split()
NEGATIVE = """
fall* fell drop* declin* slump* plung* tumbl* sink* sank slid* slide* loss* losses bearish miss missed misses
downgrad* outflow* lawsuit* sue sues sued fined penalt* ban bans banned delist* probe* investigat* fraud* scam*
exploit* hack* stolen theft attack* breach* liquidat* selloff weak* warn* fear* lower recession* defaults defaulted
bankrupt* insolven* halt* suspend* reject* crisis negative pessimis* tighten*
düştü düşüş* düşüyor geriledi kayıp* zarar* olumsuz ceza* yasak* soruşturma* çöküş*
""".split()
NEGATIVE_STRONG = "crash* collaps* plummet* hacked exploited bankruptcy insolvency rugpull".split()
NEGATORS = set("not no never without fails failed denies denied unlikely değil yok".split())


class LexiconScorer:
    """Fast in-process default. score = sum(w) / (sum|w| + 1) over title + lead, in (-1, 1)."""
    name = "lexicon-v1"
    blocking = False

    def __init__(self):
        self.exact: dict[str, int] = {}
        prefixes = []
        for words, w in ((POSITIVE, 1), (POSITIVE_STRONG, 2), (NEGATIVE, -1), (NEGATIVE_STRONG, -2)):
            for word in words:
                word = fold(word)
                if word.endswith("*"):
                    prefixes.append((word[:-1], w))
                else:
                    self.exact[word] = w
        prefixes.sort(key=lambda p: -len(p[0]))  # longest prefix wins
        self.prefixes = prefixes

    def _weight(self, tok: str) -> int:
        if tok in self.exact:
            return self.exact[tok]
        for p, w in self.prefixes:
            if tok.startswith(p):
                return w
        return 0

    def score(self, title: str, text: str = "") -> dict:
        toks = tokens(f"{title} {title} {(text or '')[:600]}")  # title counted twice: it carries the news
        total = mass = 0
        for i, tok in enumerate(toks):
            w = self._weight(tok)
            if w and any(t in NEGATORS for t in toks[max(0, i - 3):i]):
                w = -w
            total += w
            mass += abs(w)
        score = total / (mass + 1)
        label = "positive" if score > 0.2 else "negative" if score < -0.2 else "neutral"
        return {"score": round(score, 3), "label": label, "model": self.name}


class FinbertScorer:
    """ProsusAI/finbert through transformers, only if both are already installed locally (never downloads)."""
    blocking = True  # ~50 ms per item on CPU: the service runs it in a thread

    def __init__(self, model: str = "ProsusAI/finbert"):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer  # ImportError when absent
        self.tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(model, local_files_only=True)
        self.labels = [self.model.config.id2label[i].lower() for i in range(self.model.config.num_labels)]
        self.name = f"finbert:{model}"

    def score(self, title: str, text: str = "") -> dict:
        import torch
        enc = self.tok(f"{title}. {(text or '')[:400]}", return_tensors="pt", truncation=True, max_length=128)
        with torch.no_grad():
            p = torch.softmax(self.model(**enc).logits[0], dim=-1).tolist()
        probs = dict(zip(self.labels, p))
        score = probs.get("positive", 0.0) - probs.get("negative", 0.0)
        return {"score": round(score, 3), "label": max(probs, key=probs.get), "model": self.name}


def make_scorer(name: str = "lexicon", model: str = ""):
    """The configured scorer; FinBERT falls back to the lexicon (with a warning) when it is not installed."""
    if name == "finbert":
        try:
            return FinbertScorer(model or "ProsusAI/finbert")
        except Exception as e:  # ImportError, or OSError when the model is not in the local cache
            log.warning("finbert unavailable (%s), using the lexicon scorer", type(e).__name__)
    return LexiconScorer()
