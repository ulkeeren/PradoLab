"""Build research/exchange_report.html from survey_clean.json + leadlag.json."""
import html
import json

d = json.load(open("research/survey_clean.json", encoding="utf-8"))
ll = json.load(open("research/leadlag.json", encoding="utf-8"))
E = html.escape


def b(x, nd=2):
    return "–" if x is None else f"{x / 1e9:,.{nd}f}"


def tier(f):
    if f["n"] < 20:
        return "C"
    if f["lag_ok"] and f["p50"] <= 300 and f["tps"] >= 1:
        return "A"
    return "B"


rows = []
for v in d["venues"]:
    for f in v.get("feeds", []):
        t = tier(f)
        if t == "C":
            continue
        flags = []
        r = f["ratio"]
        if r is not None and r > 5:
            flags.append("ölçülen hacim kontrat birimli, güvenilmez")
        elif r is not None and r < 0.12:
            flags.append("bildirilen hacim ölçülenin 8 katından fazla")
        if not f["lag_ok"]:
            flags.append("saat kalibre edilemedi / zaman damgası bozuk")
        rows.append((t, f["p50"] if f["p50"] is not None else 10**9, v["id"], f, flags))
rows.sort(key=lambda x: (x[0], x[1], x[2]))
nA = sum(1 for r in rows if r[0] == "A")
nB = sum(1 for r in rows if r[0] == "B")
n_ok = sum(1 for v in d["venues"] if v["ok"])
n_live = len({r[2] for r in rows})

maxp50 = 700.0
lag_rows = []
for t, p50, vid, f, flags in rows:
    if not f["lag_ok"]:
        continue
    lag_rows.append((vid, f["kind"], f["p50"], f["p99"], t))
lag_rows = lag_rows[:30]


def lag_bar(p50, p99):
    w50 = min(100, p50 / maxp50 * 100)
    w99 = min(100, p99 / maxp50 * 100)
    return f'<div class="lbar"><div class="l99" style="width:{w99:.1f}%"></div><div class="l50" style="width:{w50:.1f}%"></div></div>'


tbody = ""
for t, p50, vid, f, flags in rows:
    lag = "–" if f["p50"] is None else f'{f["p50"]} / {f["p99"]}'
    tbody += (
        f'<tr data-t="{t}"><td>{E(vid)}</td><td>{f["kind"]}</td><td class="mono">{E(f["symbol"])}</td>'
        f'<td><span class="badge t{t}">{t}</span></td><td class="num">{f["tps"]:.2f}</td><td class="num">{lag}</td>'
        f'<td class="num">{f["jitter"] if f["jitter"] is not None else "–"}</td>'
        f'<td class="num">{b(f["reported_btc_usd"])}</td>'
        f'<td class="num">{"–" if f["ratio"] is None or f["ratio"] > 5 else b(f["measured_btc_usd_day"])}</td>'
        f'<td class="small">{E("; ".join(flags))}</td></tr>\n'
    )

lagchart = ""
for vid, kind, p50, p99, t in lag_rows:
    lagchart += f'<div class="lrow"><span>{E(vid)} <i>{kind}</i></span>{lag_bar(p50, p99)}<span class="num">{p50} / {p99} ms</span></div>\n'

ll_ok = [x for x in ll if x["corr"] >= 0.2 and not x["venue"].startswith("deepcoin") and x["venue"] != "binance|swap"]
llchart = ""
for x in sorted(ll_ok, key=lambda x: (x["lag_ms"], x["venue"])):
    w = x["lag_ms"] / 800 * 100
    llchart += f'<div class="lrow"><span>{E(x["venue"].replace("|", " "))}</span><div class="lbar"><div class="l50" style="width:{max(w, 0.8):.1f}%"></div></div><span class="num">+{x["lag_ms"]} ms</span></div>\n'

pairs = [p for p in d["pairs"] if "htx" not in (p["a"], p["b"]) and p["n"] >= 60]
pairs.sort(key=lambda p: -p["p95_bps"])
ptable = "".join(
    f'<tr><td>{E(p["a"])} ↔ {E(p["b"])}</td><td>{p["quote"]}</td><td class="num">{p["n"]}</td><td class="num">{p["median_bps"]:.2f}</td><td class="num">{p["p95_bps"]:.2f}</td><td class="num">{p["max_bps"]:.2f}</td></tr>'
    for p in pairs[:10]
)

# reported totals only for venues whose numbers pass the sanity checks
tot_rows, excluded = "", []
for v in sorted((v for v in d["venues"] if v["ok"]), key=lambda v: -(v["reported_spot_usd"] + v["reported_swap_usd"])):
    sp, sw = v["reported_spot_usd"], v["reported_swap_usd"]
    ratios = [f["ratio"] for f in v.get("feeds", []) if f["ratio"] is not None and f["n"] >= 20]
    bad = sp > 100e9 or sw > 200e9 or any(r < 0.12 for r in ratios)  # r>5 only means ccxt returned contract units for the *measured* side
    if sp + sw < 0.3e9:
        continue
    if bad:
        excluded.append(v["id"])
        continue
    tot_rows += f'<tr><td>{E(v["id"])}</td><td class="num">{b(sp, 1)}</td><td class="num">{b(sw, 1)}</td></tr>'

WS = [
    ("Binance Futures", "Hayır", "1.024 stream/bağlantı, saniyede en fazla 10 gelen mesaj (aşılırsa kopar), bağlantı ömrü 24 saat, ping her 3 dk", "doküman"),
    ("Bybit", "Hayır", "5 dk'da IP başına 500 bağlantı, spot'ta istek başına 10 arg, ping her 20 sn", "doküman"),
    ("OKX", "Hayır", "IP başına saniyede 3 abonelik/giriş isteği, bağlantı başına saatte 480 abonelik isteği, 30 sn veri yoksa kopar", "doküman"),
    ("Kraken (spot v2)", "Hayır", "IP başına 10 dk'da yaklaşık 150 bağlantı denemesi, ~1 dk boşta kalırsa kapanır", "doküman"),
    ("Coinbase Advanced", "Hayır (market_trades)", "IP başına saniyede 8 bağlantı ve 8 kimliksiz mesaj, aboneliği 5 sn içinde yap", "doküman"),
    ("Hyperliquid", "Hayır", "IP başına 10 bağlantı, dakikada 30 yeni bağlantı, 1.000 abonelik, dakikada 2.000 mesaj", "doküman"),
    ("Gate", "Hayır (spot.trades)", "Limitleri okuduğum sayfada yok", "doküman (kısmi)"),
    ("KuCoin", "Evet, REST ile ücretsiz token (24 sa geçerli)", "Ping 18 sn, zaman aşımı 10 sn. Spot ve futures token'ı ayrı. Limitler sayfada yok", "doküman (kısmi)"),
    ("Deribit", "Hayır (ölçümde çalıştı)", "Kredi bazlı limit sayfası okundu ama WS abonelik limiti çıkmadı", "doküman (kısmi)"),
    ("Bitget", "Hayır (ölçümde çalıştı)", "Doğru sayfayı bulamadım, limitler okunamadı", "okunamadı"),
    ("MEXC", "Hayır (swap ölçümde çalıştı)", "Sayfa limitleri vermiyor, okunamadı", "okunamadı"),
]
ws_rows = "".join(f"<tr><td>{E(a)}</td><td>{E(k)}</td><td>{E(l)}</td><td><span class='badge {'b-ok' if 'doküman' == s else 'b-snip' if 'kısmi' in s else 'b-know'}'>{E(s)}</span></td></tr>" for a, k, l, s in WS)

CSS = open("research/report.css", encoding="utf-8").read()
page = open("research/report_template.html", encoding="utf-8").read()
page = (
    page.replace("__CSS__", CSS)
    .replace("__TBODY__", tbody)
    .replace("__LAGCHART__", lagchart)
    .replace("__LLCHART__", llchart)
    .replace("__PTABLE__", ptable)
    .replace("__TOTROWS__", tot_rows)
    .replace("__WSROWS__", ws_rows)
    .replace("__EXCLUDED__", ", ".join(excluded))
    .replace("__NA__", str(nA))
    .replace("__NB__", str(nB))
    .replace("__NOK__", str(n_ok))
    .replace("__NLIVE__", str(n_live))
)
open("research/exchange_report.html", "w", encoding="utf-8").write(page)
print("built", nA, nB, n_ok, n_live, "excluded:", excluded)
