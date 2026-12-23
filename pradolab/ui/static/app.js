'use strict';
// Bars & backtest page. The x axis is the bar index (information-driven bars are not evenly spaced in time);
// axis labels and the legend map the index back to the bar's UTC time.

const LWC = window.LightweightCharts;
const $ = (id) => document.getElementById(id);
const STORE = 'pradolab-ui-v1';
const FIELDS = ['exchange', 'symbol', 'start', 'end', 'kind', 'size_mode', 'size', 'strategy', 'side', 'venue', 'fee_bps',
  'slippage_bps', 'execution', 'leverage', 'margin', 'size_pct'];
const UNITS = { time: 'seconds', tick: 'trades', volume: 'base qty', dollar: 'USDT', tick_run: 'trades (E0[T])',
  volume_run: 'trades (E0[T])', dollar_run: 'trades (E0[T])', tick_imbalance: 'trades (E0[T])',
  volume_imbalance: 'trades (E0[T])', dollar_imbalance: 'trades (E0[T])' };
const SIDE_LABELS = { long_short: 'long & short', long_only: 'long only', short_only: 'short only' };
const EXEC_LABELS = { next_open: 'next bar open', close: 'signal bar close' };

let META = null;
let chart = null;
let lastData = null;
let lastBarsKey = null;
let paramValues = {};

// ---------------------------------------------------------------------------------------------------- formatting
const pad = (x) => String(x).padStart(2, '0');
function fmtTime(ms, date = true, sec = true) {
  const d = new Date(ms);
  const t = `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}${sec ? ':' + pad(d.getUTCSeconds()) : ''}`;
  return date ? `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())} ${t}` : t;
}
function fmtDur(ms) {
  const s = ms / 1000;
  if (s < 60) return `${s.toFixed(1)}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m${pad(Math.round(s % 60))}s`;
  return `${Math.floor(s / 3600)}h${pad(Math.round((s % 3600) / 60))}m`;
}
function fmtBig(v) {
  const a = Math.abs(v);
  if (a >= 1e9) return `${(v / 1e9).toFixed(2)}B`;
  if (a >= 1e6) return `${(v / 1e6).toFixed(2)}M`;
  if (a >= 1e4) return `${(v / 1e3).toFixed(1)}K`;
  return Number(v.toPrecision(5)).toString();
}
const fmtNum = (v, d = 2) => (v === null || v === undefined ? '–' : v.toLocaleString('en-US', { maximumFractionDigits: d, minimumFractionDigits: d }));
const fmtPct = (v, d = 2) => (v === null || v === undefined ? '–' : `${v > 0 ? '+' : ''}${(v * 100).toFixed(d)}%`);
const toInput = (ms) => new Date(ms).toISOString().slice(0, 16);
const fromInput = (v) => (v ? Date.parse(v.length === 16 ? `${v}:00Z` : `${v}Z`) : null);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

// ---------------------------------------------------------------------------------------------------- form state
function saveForm() {
  try {
    const s = { params: paramValues };
    FIELDS.forEach((f) => { s[f] = $(f).value; });
    s.funding = $('funding').checked;
    localStorage.setItem(STORE, JSON.stringify(s));
  } catch (e) { /* storage unavailable: the form just isn't remembered */ }
}
function loadForm() {
  try { return JSON.parse(localStorage.getItem(STORE)) || {}; } catch (e) { return {}; }
}
function setOptions(sel, values, labels = {}) {
  sel.innerHTML = values.map((v) => `<option value="${esc(v)}">${esc(labels[v] || v)}</option>`).join('');
}
function setStatus(msg, err = false) {
  $('status').textContent = msg;
  $('status').classList.toggle('err', err);
}
function setBusy(busy) {
  $('show').disabled = busy;
  $('run').disabled = busy;
  $('scan_all').disabled = busy;
}

async function api(path, body) {
  const r = await fetch(path, body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {});
  let j;
  try { j = await r.json(); } catch (e) { throw new Error(`${r.status} ${r.statusText}`); }
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

function onExchange(keepRange) {
  const ex = META.exchanges[$('exchange').value];
  if (!ex) return;
  $('symbols').innerHTML = ex.symbols.map((s) => `<option value="${esc(s)}">`).join('');
  if (!$('symbol').value || (ex.symbols.length && !ex.symbols.includes($('symbol').value.toUpperCase()))) {
    $('symbol').value = ex.symbols.includes('BTCUSDT') ? 'BTCUSDT' : (ex.symbols[0] || '');
  }
  $('range').textContent = ex.end ? `Data: ${fmtTime(ex.start, true, false)} → ${fmtTime(ex.end, true, false)} UTC` : 'No data';
  if (!keepRange && ex.end) {
    $('start').value = toInput(Math.max(ex.start, ex.end - 7 * 864e5));
    $('end').value = toInput(ex.end);
  }
}

function onSize() {
  const kind = $('kind').value;
  const thr = $('size_mode').value === 'threshold';
  $('size_label').textContent = thr ? UNITS[kind] : 'bars / day';
  $('size_hint').textContent = /_(run|imbalance)$/.test(kind)
    ? 'Sets only the initial expected bar length E0[T]; these bars adapt it (0.1-10x), so the count will differ.'
    : kind === 'time' ? 'Time bars: 1440 bars/day = 1 minute, 288 = 5 minutes, 24 = 1 hour.' : '';
}

function renderParams() {
  const s = META.strategies.find((x) => x.name === $('strategy').value);
  if (!s) return;
  $('doc').textContent = s.doc;
  const saved = paramValues[s.name] || {};
  $('params').innerHTML = '';
  s.params.forEach((p) => {
    const lab = document.createElement('label');
    lab.textContent = p.name;
    const inp = document.createElement('input');
    inp.type = 'number';
    inp.step = p.int ? '1' : 'any';
    if (p.min !== null) inp.min = p.min;
    if (p.max !== null) inp.max = p.max;
    inp.value = saved[p.name] ?? p.default;
    inp.dataset.param = p.name;
    inp.addEventListener('change', () => {
      (paramValues[s.name] ||= {})[p.name] = inp.value;
      saveForm();
    });
    lab.appendChild(inp);
    $('params').appendChild(lab);
  });
}

function request(withStrategy) {
  const req = {
    exchange: $('exchange').value, symbol: $('symbol').value.trim().toUpperCase(),
    start: fromInput($('start').value), end: fromInput($('end').value),
    kind: $('kind').value, size_mode: $('size_mode').value, size: Number($('size').value),
  };
  const barsKey = JSON.stringify(req);
  if (withStrategy) {
    const params = {};
    $('params').querySelectorAll('input').forEach((i) => { params[i.dataset.param] = i.value; });
    Object.assign(req, {
      strategy: $('strategy').value, params, side: $('side').value, execution: $('execution').value,
      venue: $('venue').value,
      fee_bps: Number($('fee_bps').value), slippage_bps: Number($('slippage_bps').value), leverage: Number($('leverage').value),
      margin: $('margin').value, size_pct: Number($('size_pct').value), funding: $('funding').checked,
    });
  }
  return { req, barsKey };
}

async function run(withStrategy) {
  const { req, barsKey } = request(withStrategy);
  saveForm();
  setBusy(true);
  setStatus(withStrategy ? 'Building bars and running the backtest…' : 'Building bars…');
  try {
    const data = await api('/api/run', req);
    render(data, barsKey === lastBarsKey);
    lastData = data;
    lastBarsKey = barsKey;
    renderMetrics(data);
    renderTrades(data);
    const i = data.info;
    const notes = [];
    if (i.gaps) notes.push(`${i.gaps} feed gap(s): partial bars dropped`);
    if (i.missing_hours) notes.push(`${i.missing_hours} hour(s) not recorded`);
    setStatus(`${i.bars.toLocaleString('en-US')} ${i.kind} bars of ${i.symbol} · threshold ${fmtBig(i.threshold)} ${UNITS[i.kind]} · `
      + `${i.trades.toLocaleString('en-US')} aggTrades in ${i.hours} h · ${i.cached ? 'cached' : `${i.seconds} s`}`
      + (notes.length ? ` · ${notes.join(' · ')}` : ''));
  } catch (e) {
    setStatus(e.message, true);
  } finally {
    setBusy(false);
  }
}

// ---------------------------------------------------------------------------------------------------- chart
function render(data, keepRange) {
  const prev = keepRange && chart ? chart.timeScale().getVisibleLogicalRange() : null;
  if (chart) { chart.remove(); chart = null; }
  const b = data.bars;
  const n = b.c.length;
  const sig = data.signal;
  const res = data.result;
  if (!n) {
    $('empty').hidden = false;
    $('empty').textContent = 'No closed bars in this range: widen it or make the bars smaller.';
    $('legend').innerHTML = '';
    return;
  }
  $('empty').hidden = true;
  const C = {
    text: css('--muted'), line: css('--line'), grid: css('--grid'), panel: css('--panel'), up: css('--up'),
    down: css('--down'), s: [css('--s1'), css('--s2'), css('--s3')], eq: css('--eq'), bench: css('--bench'),
  };
  const spanDays = (b.tc[n - 1] - b.t[0]) / 864e5;
  const mid = Math.abs(b.c[Math.floor(n / 2)]) || 1;
  const prec = Math.min(8, Math.max(0, 6 - Math.ceil(Math.log10(mid))));
  const pf = { type: 'price', precision: prec, minMove: 10 ** -prec };

  chart = LWC.createChart($('chart'), {
    autoSize: true,
    layout: {
      background: { type: LWC.ColorType.Solid, color: C.panel }, textColor: C.text, fontSize: 11,
      fontFamily: getComputedStyle(document.body).fontFamily,
      panes: { separatorColor: C.line, separatorHoverColor: C.grid, enableResize: true },
    },
    grid: { vertLines: { color: C.grid }, horzLines: { color: C.grid } },
    rightPriceScale: { borderColor: C.line },
    timeScale: {
      borderColor: C.line, rightOffset: 4,
      tickMarkFormatter: (t) => (b.t[t] === undefined ? '' : spanDays > 1.5 ? fmtTime(b.t[t], true, false).slice(5) : fmtTime(b.t[t], false, false)),
    },
    localization: { timeFormatter: (t) => (b.t[t] === undefined ? '' : fmtTime(b.t[t])) },
    crosshair: { mode: LWC.CrosshairMode.Normal },
  });

  const candles = chart.addSeries(LWC.CandlestickSeries, {
    upColor: C.up, downColor: C.down, wickUpColor: C.up, wickDownColor: C.down, borderVisible: false, priceFormat: pf,
  });
  candles.setData(b.c.map((c, i) => ({ time: i, open: b.o[i], high: b.h[i], low: b.l[i], close: c })));
  const vol = chart.addSeries(LWC.HistogramSeries, {
    priceScaleId: 'vol', priceFormat: { type: 'volume' }, lastValueVisible: false, priceLineVisible: false,
  });
  vol.priceScale().applyOptions({ scaleMargins: { top: 0.86, bottom: 0 } });
  vol.setData(b.v.map((v, i) => ({ time: i, value: v, color: `${b.c[i] >= b.o[i] ? C.up : C.down}55` })));

  const line = (values, color, pane, opts = {}) => {
    const s = chart.addSeries(LWC.LineSeries, {
      color, lineWidth: 2, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false, ...opts,
    }, pane);
    s.setData(values.map((v, i) => (v === null ? { time: i } : { time: i, value: v })));
    return s;
  };
  const legendLines = []; // [name, color, values, format, dashed]
  const fmtPrice = (v) => v.toFixed(prec);
  const fmtMoney = (v) => fmtNum(v, 2);
  const fmtOsc = (v) => Number(v.toPrecision(4)).toString();
  const stretch = [5];
  if (sig) {
    Object.entries(sig.overlays).forEach(([name, vals], k) => {
      line(vals, C.s[k], 0, { priceFormat: pf });
      legendLines.push([name, C.s[k], vals, fmtPrice]);
    });
    const panel = Object.entries(sig.panel);
    if (panel.length) {
      const pane = stretch.length;
      stretch.push(1.6);
      let first = null;
      panel.forEach(([name, vals], k) => {
        const s = line(vals, C.s[k], pane);
        first = first || s;
        legendLines.push([name, C.s[k], vals, fmtOsc]);
      });
      sig.levels.forEach((v) => first.createPriceLine({
        price: v, color: C.bench, lineWidth: 1, lineStyle: LWC.LineStyle.Dashed, axisLabelVisible: false,
      }));
    }
  }
  if (res) {
    const eqPane = stretch.length;
    stretch.push(2);
    const money = { type: 'price', precision: 2, minMove: 0.01 };
    line(res.benchmark, C.bench, eqPane, { lineStyle: LWC.LineStyle.Dashed, priceFormat: money });
    line(res.equity, C.eq, eqPane, { priceFormat: money, lastValueVisible: true });
    legendLines.push(['equity', C.eq, res.equity, fmtMoney], ['buy & hold', C.bench, res.benchmark, fmtMoney, true]);
    const posPane = stretch.length;
    stretch.push(0.7);
    const pos = chart.addSeries(LWC.HistogramSeries, {
      priceLineVisible: false, lastValueVisible: false, priceFormat: { type: 'price', precision: 2, minMove: 0.01 },
    }, posPane);
    pos.setData(res.position.map((p, i) => ({ time: i, value: p, color: p > 0 ? C.up : p < 0 ? C.down : 'transparent' })));

    const text = res.trades.length <= 150;
    const marks = [];
    res.trades.forEach((t) => {
      const long = t.side > 0;
      marks.push({
        time: t.entry_bar, position: long ? 'belowBar' : 'aboveBar', shape: long ? 'arrowUp' : 'arrowDown',
        color: long ? C.up : C.down, text: text ? (long ? 'L' : 'S') : '',
      });
      if (t.exit_bar !== null) {
        marks.push(t.liquidated
          ? { time: t.exit_bar, position: long ? 'belowBar' : 'aboveBar', shape: 'square', color: C.down, text: 'LIQ' }
          : { time: t.exit_bar, position: long ? 'aboveBar' : 'belowBar', shape: 'circle', color: C.bench,
            text: text ? fmtPct(t.ret, 1) : '' });
      }
    });
    marks.sort((a, z) => a.time - z.time);
    LWC.createSeriesMarkers(candles, marks);
  }
  chart.panes().forEach((p, k) => p.setStretchFactor(stretch[k] || 1));

  const legend = (i) => {
    if (i === undefined || i < 0 || i >= n) i = n - 1;
    const chg = b.c[i] / b.o[i] - 1;
    const parts = [
      `<span><b>${esc(data.info.symbol)}</b> ${esc(data.info.kind)} #${i.toLocaleString('en-US')}</span>`,
      `<span>${fmtTime(b.t[i])} → ${fmtTime(b.tc[i], false)} (${fmtDur(b.tc[i] - b.t[i])})</span>`,
      `<span>O <b>${b.o[i].toFixed(prec)}</b> H <b>${b.h[i].toFixed(prec)}</b> L <b>${b.l[i].toFixed(prec)}</b> C <b>${b.c[i].toFixed(prec)}</b> ${fmtPct(chg)}</span>`,
      `<span>trades <b>${b.n[i].toLocaleString('en-US')}</b> vol <b>${fmtBig(b.v[i])}</b></span>`,
    ];
    legendLines.forEach(([name, color, vals, format, dashed]) => {
      const v = vals[i];
      parts.push(`<span><i class="sw${dashed ? ' dash' : ''}" style="background:${color}"></i>${esc(name)} <b>${v === null ? '–' : format(v)}</b></span>`);
    });
    if (res) {
      const p = res.position[i];
      parts.push(`<span>position <b>${p > 0 ? 'long' : p < 0 ? 'short' : 'flat'}${p && Math.abs(p) !== 1 ? ` ${p}` : ''}</b></span>`);
    }
    $('legend').innerHTML = parts.join('');
  };
  chart.subscribeCrosshairMove((p) => legend(p && p.time !== undefined ? p.time : undefined));
  legend(n - 1);

  if (prev) chart.timeScale().setVisibleLogicalRange(prev);
  else if (n > 2000) chart.timeScale().setVisibleLogicalRange({ from: n - 600, to: n + 4 });
  else chart.timeScale().fitContent();
}

// ---------------------------------------------------------------------------------------------------- results
const METRICS = [
  ['total_return', 'Return', 'pct', true], ['return_before_costs', 'Before costs', 'pct', true],
  ['benchmark_return', 'Buy & hold', 'pct', true], ['max_drawdown', 'Max drawdown', 'pct', true],
  ['sharpe', 'Sharpe', 'num'], ['sortino', 'Sortino', 'num'], ['dsr', 'P(Sharpe > 0)', 'pct1'], ['trades', 'Trades', 'int'],
  ['win_rate', 'Win rate', 'pct1'], ['profit_factor', 'Profit factor', 'num'], ['avg_trade', 'Avg trade', 'pct', true],
  ['avg_bars_held', 'Avg bars held', 'num1'], ['exposure', 'Exposure', 'pct1'],
  ['fees', 'Fees paid', 'money'], ['slippage', 'Slippage', 'money'], ['funding', 'Funding paid', 'money'],
  ['liquidations', 'Liquidations', 'liq'], ['turnover', 'Turnover', 'x'], ['final_equity', 'Final equity', 'money'],
];

function renderMetrics(data) {
  const res = data.result;
  if (!res) {
    $('metrics').innerHTML = '';
    $('metrics_note').textContent = '';
    return;
  }
  const m = res.metrics;
  const fmt = (v, kind) => {
    if (v === null || v === undefined) return '–';
    switch (kind) {
      case 'pct': return fmtPct(v);
      case 'pct1': return `${(v * 100).toFixed(1)}%`;
      case 'int': return v.toLocaleString('en-US');
      case 'num1': return fmtNum(v, 1);
      case 'money': return fmtNum(v, 2);
      case 'x': return `${fmtNum(v, 1)}×`;
      case 'liq': return v ? `${v} (−${fmtNum(m.liquidation_losses, 0)})` : '0';
      default: return fmtNum(v, 2);
    }
  };
  $('metrics').innerHTML = METRICS.map(([k, label, kind, signed]) => {
    const v = m[k];
    const cls = (signed && v ? (v > 0 ? ' pos' : ' neg') : '') + (k === 'liquidations' && v ? ' neg' : '');
    const val = k === 'profit_factor' && v === null ? (m.trades ? '∞' : '–') : fmt(v, kind);
    return `<div class="card"><div class="k">${label}</div><div class="v${cls}">${val}</div></div>`;
  }).join('');
  const s = data.signal;
  const params = Object.entries(s.params).map(([k, v]) => `${k}=${v}`).join(', ');
  $('metrics_note').textContent = `${$('strategy').selectedOptions[0].text} (${params}), ${SIDE_LABELS[$('side').value]}, `
    + `${m.leverage}× ${$('margin').value} margin. ${m.bars.toLocaleString('en-US')} bars over ${fmtNum(m.days, 2)} days; `
    + 'Sharpe/Sortino are annualised from per-bar returns; P(Sharpe > 0) is the probabilistic Sharpe ratio, which '
    + 'allows for skew and fat tails (the scan deflates it for the number of symbols tried: DSR). '
    + 'Buy & hold has no costs. "Before costs" adds back fees, '
    + `slippage, funding and liquidation losses.${m.open_trade ? ' The last trade is still open (marked at the last close, not counted in the trade stats).' : ''}`
    + dataNotes(m);
}

function dataNotes(m) {
  const notes = [];
  if (!$('funding').checked) notes.push('Funding is switched off.');
  else if (!m.funding_data) notes.push('No funding data for this range: funding is left out.');
  if (!m.mark_data) notes.push('No mark prices: liquidations are checked on trade prices, which wick further.');
  if (!m.bracket_data) notes.push('No margin brackets: a 2.5% maintenance rate is assumed.');
  if (m.orders_capped || m.orders_rejected) {
    notes.push(`${META.venues[$('venue').value].label}'s position limit for ${m.leverage}×: ${m.orders_capped} entr${m.orders_capped === 1 ? 'y was' : 'ies were'} cut `
      + `and ${m.orders_rejected} refused (the wanted size allows at most ${m.max_leverage_allowed}×).`);
  }
  if (m.ruined) notes.push('The account was wiped out.');
  if (notes.length && (!m.funding_data || !m.mark_data || !m.bracket_data)) {
    notes.push('Fetch the data with: python -m pradolab.record futures --root <root>'
      + ($('venue').value === 'binance_futures' ? '' : ` --exchange ${$('venue').value} --symbols ${$('symbol').value}`));
  }
  return notes.length ? ` ${notes.join(' ')}` : '';
}

function renderTrades(data) {
  const res = data.result;
  if (!res || !res.trades.length) {
    $('trades').innerHTML = res ? '<p class="hint">No trades.</p>' : '';
    return;
  }
  const LIMIT = 2000;
  const rows = res.trades.slice(-LIMIT).map((t, k) => {
    const cls = t.ret > 0 ? 'pos' : t.ret < 0 ? 'neg' : '';
    const open = t.exit_bar === null;
    return `<tr data-from="${t.entry_bar}" data-to="${open ? data.bars.c.length - 1 : t.exit_bar}">
      <td>${res.trades.length - Math.min(LIMIT, res.trades.length) + k + 1}</td>
      <td class="l">${t.side > 0 ? 'long' : 'short'}</td>
      <td class="l">${fmtTime(t.entry_ts)}</td><td>${fmtNum(t.entry_price, 4)}</td>
      <td class="l">${open ? 'open' : fmtTime(t.exit_ts)}${t.liquidated ? ' <b class="neg">liquidated</b>' : ''}</td>
      <td>${open ? '–' : fmtNum(t.exit_price, 4)}</td>
      <td>${open ? '–' : t.bars_held}</td><td class="${cls}">${fmtPct(t.ret)}</td><td class="${cls}">${fmtNum(t.pnl, 2)}</td>
      <td>${fmtNum(t.fees, 2)}</td><td>${fmtNum(t.funding, 2)}</td></tr>`;
  });
  $('trades').innerHTML = `<div class="tablewrap"><table>
    <thead><tr><th>#</th><th class="l">Side</th><th class="l">Entry (UTC)</th><th>Entry</th><th class="l">Exit (UTC)</th>
    <th>Exit</th><th>Bars</th><th>Return</th><th>PnL</th><th>Fees</th><th>Funding</th></tr></thead>
    <tbody>${rows.join('')}</tbody></table></div>`
    + (res.trades.length > LIMIT ? `<p class="hint">Showing the last ${LIMIT} of ${res.trades.length} trades.</p>` : '');
  $('trades').querySelectorAll('tbody tr').forEach((tr) => tr.addEventListener('click', () => {
    const from = Number(tr.dataset.from);
    const to = Number(tr.dataset.to);
    const padBars = Math.max(20, Math.round((to - from) * 0.5));
    chart.timeScale().setVisibleLogicalRange({ from: from - padBars, to: to + padBars });
    $('chart').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }));
}

// ---------------------------------------------------------------------------------------------------- all symbols
const SCAN_COLS = [
  ['symbol', 'Symbol', 'text'], ['bars', 'Bars', 'int'], ['total_return', 'Return', 'pct'],
  ['benchmark_return', 'Buy & hold', 'pct'], ['max_drawdown', 'Max DD', 'pct'], ['sharpe', 'Sharpe', 'num'],
  ['dsr', 'DSR', 'pct1'], ['trades', 'Trades', 'int'], ['win_rate', 'Win rate', 'pct1'], ['profit_factor', 'PF', 'num'],
  ['fees', 'Fees', 'num'], ['funding', 'Funding', 'num'], ['liquidations', 'Liq', 'int'],
  ['exposure', 'Exposure', 'pct1'], ['agg_trades', 'aggTrades', 'int'],
];
let scanData = null;
let scanSort = { key: 'sharpe', desc: true };

async function runScan() {
  const { req } = request(true);
  delete req.symbol;
  saveForm();
  setBusy(true);
  const t0 = Date.now();
  const tick = () => setStatus(`Running ${$('strategy').selectedOptions[0].text} on every symbol… ${Math.round((Date.now() - t0) / 1000)} s`
    + ' (each recorded hour is read once for all symbols; the first run of a range takes longest)');
  tick();
  const timer = setInterval(tick, 1000);
  try {
    scanData = await api('/api/scan', req);
    renderScan();
    const i = scanData.info;
    setStatus(`${i.symbols} symbols · ${i.trades.toLocaleString('en-US')} aggTrades in ${i.hours} h · bars `
      + `${i.cached ? 'cached' : `${i.seconds} s`} · backtests ${i.backtest_seconds} s`
      + (scanData.skipped.length ? ` · ${scanData.skipped.length} symbol(s) with < 50 bars skipped` : '')
      + (scanData.info.not_listed ? ` · ${scanData.info.not_listed} symbol(s) not on ${META.venues[$('venue').value].label} left out` : '')
      + ' · click a row to chart it');
  } catch (e) {
    setStatus(e.message, true);
  } finally {
    clearInterval(timer);
    setBusy(false);
  }
}

function renderScan() {
  const box = $('scan');
  if (!scanData) {
    box.innerHTML = '';
    return;
  }
  const sm = scanData.summary;
  const fmtCell = (v, kind) => {
    if (v === null || v === undefined) return '–';
    switch (kind) {
      case 'text': return esc(v);
      case 'int': return v.toLocaleString('en-US');
      case 'pct': return fmtPct(v);
      case 'pct1': return `${(v * 100).toFixed(1)}%`;
      default: return fmtNum(v, 2);
    }
  };
  const { key, desc } = scanSort;
  const val = (r) => (r[key] === null || r[key] === undefined ? (desc ? -Infinity : Infinity) : r[key]);
  const rows = [...scanData.rows].sort((a, z) => {
    const x = val(a);
    const y = val(z);
    const c = typeof x === 'string' ? x.localeCompare(y) : x - y;
    return desc ? -c : c;
  });
  const params = Object.entries(scanData.params).map(([k, v]) => `${k}=${v}`).join(', ');
  const cards = sm.symbols ? [
    ['Symbols', sm.symbols.toLocaleString('en-US')],
    ['Profitable', `${(sm.profitable * 100).toFixed(0)}%`],
    ['Beat buy & hold', `${(sm.beat_benchmark * 100).toFixed(0)}%`],
    ['Equal-weight return', fmtPct(sm.equal_weight_return), sm.equal_weight_return],
    ['Buy & hold (mean)', fmtPct(sm.benchmark_mean_return), sm.benchmark_mean_return],
    ['Median return', fmtPct(sm.median_return), sm.median_return],
    ['Median Sharpe', fmtNum(sm.median_sharpe, 2)],
    ['PBO (best symbol)', fmtCell(sm.pbo, 'pct1'), sm.pbo >= 0.5 ? -1 : 0],
    ['Trades', sm.trades.toLocaleString('en-US')],
    ['Fees + slippage', fmtNum(sm.fees + sm.slippage, 0)],
    ['Funding paid', fmtNum(sm.funding, 0)],
    ['Liquidations', `${sm.liquidations} on ${sm.liquidated_symbols}`, sm.liquidations ? -1 : 0],
    ['Accounts wiped out', String(sm.ruined), sm.ruined ? -1 : 0],
    ['Size cut / refused', `${sm.capped_symbols} / ${sm.refused_symbols} symbols`],
  ].map(([k, v, signed]) => `<div class="card"><div class="k">${k}</div><div class="v${signed ? (signed > 0 ? ' pos' : ' neg') : ''}">${v}</div></div>`).join('') : '';
  box.innerHTML = `<div class="scanhead"><b>${esc($('strategy').selectedOptions[0].text)}</b> (${esc(params)}) on every symbol
      <button type="button" class="link" id="scan_close">close</button></div>
    <div class="cards">${cards}</div>
    <div class="tablewrap"><table><thead><tr>${SCAN_COLS.map(([k, label]) => `<th class="${k === 'symbol' ? 'l ' : ''}sortable" data-key="${k}">${label}${k === key ? (desc ? ' ↓' : ' ↑') : ''}</th>`).join('')}</tr></thead>
    <tbody>${rows.map((r) => `<tr data-symbol="${esc(r.symbol)}">${SCAN_COLS.map(([k, , kind]) => {
      const v = r[k];
      const cls = ['total_return', 'benchmark_return'].includes(k) && v ? (v > 0 ? 'pos' : 'neg') : '';
      const text = k === 'profit_factor' && v === null && r.trades && r.win_rate === 1 ? '∞' : fmtCell(v, kind);
      return `<td class="${k === 'symbol' ? 'l' : ''} ${cls}">${text}</td>`;
    }).join('')}</tr>`).join('')}</tbody></table></div>
    <p class="hint">Each symbol is backtested alone with its own bar size. Equal-weight return = the mean of the per-symbol
      returns (capital split equally at the start, never rebalanced). The share of profitable symbols and the median say
      more than the best row.</p>`;
  $('scan_close').addEventListener('click', () => { scanData = null; renderScan(); });
  box.querySelectorAll('th.sortable').forEach((th) => th.addEventListener('click', () => {
    const k = th.dataset.key;
    scanSort = { key: k, desc: scanSort.key === k ? !scanSort.desc : k !== 'symbol' };
    renderScan();
  }));
  box.querySelectorAll('tbody tr').forEach((tr) => tr.addEventListener('click', () => {
    $('symbol').value = tr.dataset.symbol;
    box.querySelectorAll('tr.sel').forEach((x) => x.classList.remove('sel'));
    tr.classList.add('sel');
    run(true);
  }));
}

// ---------------------------------------------------------------------------------------------------- init
async function init() {
  if (!LWC) {
    setStatus('Could not load the chart library from unpkg.com (no internet?).', true);
    return;
  }
  try {
    META = await api('/api/meta');
  } catch (e) {
    setStatus(`Server not reachable: ${e.message}`, true);
    return;
  }
  $('root').textContent = META.root;
  const saved = loadForm();
  paramValues = saved.params || {};
  const exs = Object.keys(META.exchanges);
  setOptions($('exchange'), exs);
  setOptions($('kind'), META.kinds);
  setOptions($('side'), META.sides, SIDE_LABELS);
  setOptions($('execution'), META.executions, EXEC_LABELS);
  setOptions($('margin'), META.margins);
  setOptions($('venue'), Object.keys(META.venues), Object.fromEntries(Object.entries(META.venues).map(([k, v]) => [k, v.label])));
  if (saved.funding === false) $('funding').checked = false;
  const families = [...new Set(META.strategies.map((s) => s.family))];
  $('strategy').innerHTML = families.map((f) => `<optgroup label="${esc(f)}">${META.strategies.filter((s) => s.family === f)
    .map((s) => `<option value="${esc(s.name)}">${esc(s.label)}</option>`).join('')}</optgroup>`).join('');
  $('kind').value = 'dollar';

  const sameExchange = saved.exchange && exs.includes(saved.exchange);
  FIELDS.forEach((f) => {
    if (saved[f] === undefined || saved[f] === '') return;
    if (f === 'exchange' && !sameExchange) return;
    const el = $(f);
    if (el.tagName === 'SELECT' && ![...el.options].some((o) => o.value === saved[f])) return;
    el.value = saved[f];
  });
  if (!exs.length) {
    $('empty').textContent = `No recorded data under ${META.root}. Record with "python -m pradolab --record <root>" or import `
      + 'history with "python -m pradolab.record vision".';
    setStatus('');
    return;
  }
  onExchange(sameExchange && saved.start && saved.end);
  onSize();
  renderParams();

  $('exchange').addEventListener('change', () => { onExchange(false); saveForm(); });
  $('kind').addEventListener('change', onSize);
  $('size_mode').addEventListener('change', () => {
    if ($('size_mode').value === 'threshold' && lastData && lastData.info.kind === $('kind').value) {
      $('size').value = Number(lastData.info.threshold.toPrecision(6));  // keep the bars that are on screen
    }
    onSize();
  });
  $('strategy').addEventListener('change', () => { renderParams(); saveForm(); });
  $('venue').addEventListener('change', () => { $('fee_bps').value = META.venues[$('venue').value].taker_bps; saveForm(); });
  $('defaults').addEventListener('click', () => { delete paramValues[$('strategy').value]; renderParams(); saveForm(); });
  $('show').addEventListener('click', () => run(false));
  $('scan_all').addEventListener('click', runScan);
  $('form').addEventListener('submit', (e) => {
    e.preventDefault();
    if (!document.body.classList.contains('ml')) run(true);  // Enter in an ML input must not start a backtest
  });
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { if (lastData) render(lastData, true); });

  if ($('symbol').value) run(false);
  else setStatus('Pick a symbol.');
}

const APP_READY = init(); // ml.js waits for META (the strategy list) before drawing its forms
