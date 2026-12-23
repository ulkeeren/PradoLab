'use strict';
// Activity page (TG-44): GET /api/activity?exchange= returns the saved report of python -m pradolab.activity.

const $ = (id) => document.getElementById(id);
const SVG = 'http://www.w3.org/2000/svg';
let R = null;

const num = (v, d = 2) => (v === null || v === undefined ? '–' : Number(v).toFixed(d));
const utc = (ms) => new Date(ms).toISOString().slice(0, 16).replace('T', ' ');

function el(tag, attrs = {}, text) {
  const svgTags = ['svg', 'line', 'rect', 'text', 'g', 'path', 'polyline'];
  const e = svgTags.includes(tag) ? document.createElementNS(SVG, tag) : document.createElement(tag);
  Object.entries(attrs).forEach(([k, v]) => e.setAttribute(k, v));
  if (text !== undefined) e.textContent = text;
  return e;
}

function tableOf(cols, rows) {
  const wrap = el('div', { class: 'tablewrap' });
  const t = el('table');
  const head = t.createTHead().insertRow();
  cols.forEach((c, i) => head.append(el('th', i === 0 ? { class: 'l' } : {}, c)));
  const body = t.createTBody();
  rows.forEach((r) => {
    const tr = body.insertRow();
    r.forEach((v, i) => {
      const td = tr.insertCell();
      td.textContent = v;
      if (i === 0) td.className = 'l';
    });
  });
  wrap.append(t);
  return wrap;
}

function cards(items) {
  $('cards').replaceChildren(...items.map(([k, v]) => {
    const d = el('div', { class: 'card' });
    d.append(el('div', { class: 'k' }, k), el('div', { class: 'v' }, String(v)));
    return d;
  }));
}

// A line/bar chart. series: [{y: [...], color, band: [lo, hi]?, dash?, bars?}], x labels via xtick(i) -> string|null.
function chart(id, series, { w = 900, h = 220, xtick = () => null, vlines = [], ylog = false, yfmt = (v) => num(v, 1) } = {}) {
  const pad = { l: 46, r: 10, t: 8, b: 22 };
  const n = Math.max(...series.map((s) => s.y.length));
  const tf = (v) => (ylog ? Math.log10(v) : v);
  const vals = series.flatMap((s) => [...s.y, ...(s.band ? [...s.band[0], ...s.band[1]] : [])])
    .filter((v) => v !== null && Number.isFinite(v) && (!ylog || v > 0)).map(tf);
  if (!vals.length) { $(id).textContent = 'no data'; return; }
  let lo = Math.min(...vals), hi = Math.max(...vals);
  if (series.some((s) => s.bars)) lo = Math.min(lo, 0);
  if (hi === lo) hi = lo + 1;
  const X = (i) => pad.l + (i / Math.max(n - 1, 1)) * (w - pad.l - pad.r);
  const Y = (v) => pad.t + (1 - (tf(v) - lo) / (hi - lo)) * (h - pad.t - pad.b);
  const svg = el('svg', { width: w, height: h });
  for (let k = 0; k <= 4; k++) {
    const v = lo + (k / 4) * (hi - lo);
    const y = pad.t + (1 - k / 4) * (h - pad.t - pad.b);
    svg.append(el('line', { x1: pad.l, x2: w - pad.r, y1: y, y2: y, stroke: '#8883' }));
    svg.append(el('text', { x: pad.l - 4, y: y + 4, 'text-anchor': 'end', fill: '#888' }, yfmt(ylog ? 10 ** v : v)));
  }
  for (let i = 0; i < n; i++) {
    const t = xtick(i);
    if (t !== null) svg.append(el('text', { x: X(i), y: h - 6, 'text-anchor': 'middle', fill: '#888' }, t));
  }
  vlines.forEach((i) => svg.append(el('line', { x1: X(i), x2: X(i), y1: pad.t, y2: h - pad.b, stroke: '#d9534f', 'stroke-dasharray': '4 3', opacity: 0.6 })));
  const path = (y) => {
    let d = '', pen = false;
    y.forEach((v, i) => {
      if (v === null || !Number.isFinite(v) || (ylog && v <= 0)) { pen = false; return; }
      d += `${pen ? 'L' : 'M'}${X(i).toFixed(1)},${Y(v).toFixed(1)}`;
      pen = true;
    });
    return d;
  };
  series.forEach((s) => {
    if (s.band) {
      const [a, b] = s.band;
      const up = a.map((v, i) => [i, b[i]]).filter(([, v]) => v !== null);
      const dn = a.map((v, i) => [i, v]).filter(([, v]) => v !== null).reverse();
      const d = [...up, ...dn].map(([i, v], k) => `${k ? 'L' : 'M'}${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join('') + 'Z';
      svg.append(el('path', { d, fill: s.color, opacity: 0.15 }));
    }
    if (s.bars) {
      const bw = Math.max(1, (w - pad.l - pad.r) / n - 1);
      s.y.forEach((v, i) => {
        if (v === null) return;
        svg.append(el('rect', { x: X(i) - bw / 2, y: Y(Math.max(v, lo)), width: bw, height: Math.max(0, Y(lo) - Y(v)), fill: s.color }));
      });
    } else {
      svg.append(el('path', { d: path(s.y), fill: 'none', stroke: s.color, 'stroke-width': s.width || 1.5, 'stroke-dasharray': s.dash || '' }));
    }
  });
  $(id).replaceChildren(svg);
}

function calendar() {
  const d = R.intraday;
  chart('intraday', [{ y: d.median, color: '#4a7bd0', band: [d.q25, d.q75] }], {
    xtick: (i) => (i % 120 === 0 ? `${String(i / 60).padStart(2, '0')}:00` : null), vlines: [0, 480, 960], yfmt: (v) => `${num(v, 1)}×`,
  });
  const days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];
  chart('weekly', [{ y: R.weekly, color: '#4a7bd0', bars: true }], { h: 180, xtick: (i) => (i % 24 === 12 ? days[i / 24 | 0] : null), yfmt: (v) => `${num(v, 1)}×` });
  const f = R.funding;
  chart('funding', [{ y: f.control, color: '#888' }, { y: f.funding, color: '#d9534f', width: 2 }], {
    h: 200, xtick: (i) => (f.offsets[i] % 10 === 0 ? `${f.offsets[i] > 0 ? '+' : ''}${f.offsets[i]}m` : null), vlines: [f.offsets.indexOf(0)], yfmt: (v) => `${num(v, 2)}×`,
  });
}

function bursts() {
  chart('startmin', [{ y: R.burst_start_minute, color: '#4a7bd0', bars: true }], { h: 160, xtick: (i) => (i % 5 === 0 ? `:${String(i).padStart(2, '0')}` : null), yfmt: (v) => num(v, 0) });
  const rows = R.bursts.slice(0, 40).map((b) => [utc(b.start), b.minutes, `${num(b.peak_ratio, 1)}×`, Math.round(b.peak_trades).toLocaleString(),
    Math.round(b.trades).toLocaleString(), b.move_pct === null || b.move_pct === undefined ? '–' : `${b.move_pct > 0 ? '+' : ''}${num(b.move_pct, 2)}%`]);
  $('bursts').replaceChildren(el('p', { class: 'note' }, `${R.n_bursts} episodes; the 40 largest by trades:`),
    tableOf(['Start (UTC)', 'Minutes', 'Peak vs 6h median', 'Peak trades/min', 'Trades', `${R.symbol} move`], rows));
}

function hawkes() {
  const B = R.hawkes_burst, C = R.hawkes_calm;
  if (!B) { $('hawkes').textContent = 'no burst found'; return; }
  const part = (x, a, b) => x.hawkes.branching_by_scale.slice(a, b).reduce((u, v) => u + v, 0);
  const row = (name, x) => (x ? [name, utc(x.start), x.n.toLocaleString(), num(x.hawkes.mu, 2), num(x.hawkes.branching, 3),
    num(part(x, 0, 3), 3), num(part(x, 3, 6), 3), num(x.ks, 3), num(x.ks_one_scale, 3), num(x.ks_poisson, 3), num(x.acd.persistence, 3)]
    : [name, '–', '–', '–', '–', '–', '–', '–', '–', '–', '–']);
  $('hawkes').replaceChildren(tableOf(['Window (30 min)', 'Start (UTC)', `${R.symbol} trades`, 'Outside rate μ /s', 'Branching',
    '… within 0.1 s', '… over 0.7 s', 'KS', 'KS one scale', 'KS Poisson', 'ACD persistence'], [row('Largest burst', B), row('Same time, day before', C)]));
  const ps = B.per_second;
  chart('intensity', [{ y: ps.counts, color: '#9ab', width: 1 }, { y: ps.intensity, color: '#d9534f', width: 1.5 }], {
    xtick: (i) => (i % 300 === 0 ? utc(B.start + i * 1000).slice(11) : null), yfmt: (v) => num(v, 0),
  });
  const tl = R.branching_timeline || [];
  const slow = tl.map((r) => (r.branching_by_scale ? r.branching_by_scale.slice(3).reduce((u, v) => u + v, 0) : null));
  chart('branching', [{ y: slow, color: '#4a7bd0', bars: true }, { y: tl.map((r) => r.branching), color: '#d9534f' }], {
    h: 180, xtick: (i) => (i % 6 === 0 ? utc(tl[i].start).slice(11) : null), vlines: [tl.findIndex((r) => r.start + 300000 > B.start + 600000)], yfmt: (v) => num(v, 2),
  });
}

function harHourly() {
  const H = R.har_hourly;
  if (!H || H.error) { $('harh').textContent = H ? H.error : 'missing'; return; }
  const rows = [['naive (this hour again)', H.naive], ['hour-of-week pattern only', H.season], ['HAR', H.har], ['HAR + pattern', H.har_season]]
    .map(([k, v]) => [k, num(v.r2, 3), v.hit5 === null ? '–' : `${num(v.hit5 * 100, 0)}%`]);
  $('harh').replaceChildren(tableOf(['Forecast', 'R² (test)', 'Top-5% hit rate'], rows));
  const s = H.series, a = s.split;
  chart('harplot', [{ y: s.target.slice(a).map((v) => (v === null ? null : Math.exp(v))), color: '#9ab', width: 1 },
    { y: s.pred.slice(a).map((v) => (v === null ? null : Math.exp(v))), color: '#d9534f', width: 1.2 }], {
    ylog: true, xtick: (i) => (i % 48 === 0 ? `+${i / 24 | 0}d` : null), yfmt: (v) => (v >= 1e6 ? `${num(v / 1e6, 1)}M` : `${num(v / 1e3, 0)}k`),
  });
}

function harDaily() {
  const D = R.har_daily || {};
  const syms = Object.keys(D);
  if (!$('sym').options.length) $('sym').replaceChildren(...syms.map((s) => el('option', {}, s)));
  const rows = syms.map((s) => (D[s].error ? [s, D[s].error, '', ''] : [s, num(D[s].naive.r2, 3), num(D[s].har.r2, 3), D[s].n_test]));
  $('hard').replaceChildren(tableOf(['Symbol', 'R² naive', 'R² HAR-RV', 'Test days'], rows));
  const d = D[$('sym').value];
  if (!d || d.error) { $('volplot').textContent = d ? d.error : ''; return; }
  const toVol = (v) => (v === null ? null : Math.sqrt(Math.exp(v) * 365) * 100);
  chart('volplot', [{ y: d.series.target.map(toVol), color: '#9ab' }, { y: d.series.pred.map(toVol), color: '#d9534f' }], {
    h: 200, vlines: [d.series.split], xtick: (i) => (i % 7 === 0 ? `d${i}` : null), yfmt: (v) => `${num(v, 0)}%`,
  });
}

async function load() {
  const ex = $('exchange').value;
  $('status').textContent = 'Loading…';
  const r = await fetch(`/api/activity?exchange=${encodeURIComponent(ex)}`);
  const j = await r.json();
  if (!r.ok || j.error) {
    $('status').textContent = j.error || r.statusText;
    $('status').className = 'err';
    return;
  }
  R = j;
  $('status').className = '';
  $('status').textContent = `${R.days} days from ${utc(R.t0).slice(0, 10)}, built ${utc(R.built)} UTC`;
  const B = R.hawkes_burst;
  cards([['Days', R.days], ['Recorded minutes', R.minutes_recorded.toLocaleString()], ['Burst episodes', R.n_bursts],
    ['Largest burst', R.bursts.length ? utc(R.bursts[0].start) : '–'], ['Branching in it', B ? num(B.hawkes.branching, 2) : '–'],
    ['Branching day before', R.hawkes_calm ? num(R.hawkes_calm.hawkes.branching, 2) : '–'],
    ['Next-hour R²', R.har_hourly && R.har_hourly.har_season ? num(R.har_hourly.har_season.r2, 2) : '–']]);
  calendar();
  bursts();
  hawkes();
  harHourly();
  harDaily();
}

$('exchange').addEventListener('change', () => { $('sym').replaceChildren(); load(); });
$('sym').addEventListener('change', harDaily);
load();
