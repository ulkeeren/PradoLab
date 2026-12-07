'use strict';
// Correlation panel page: POST /api/correlation, draw the N x N return-correlation heatmap on a canvas.

const $ = (id) => document.getElementById(id);
const STORE = 'pradolab-panel-v1';
const FIELDS = ['exchange', 'start', 'end', 'top', 'size_mode', 'size', 'coarse'];
const DAY = 86_400_000;
let META = null;
let DATA = null;
let sortKey = null;
let sortDir = 1;

const toInput = (ms) => new Date(ms).toISOString().slice(0, 16);
const fromInput = (v) => (v ? Date.parse(v.length === 16 ? `${v}:00Z` : `${v}Z`) : null);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const num = (v, d = 2) => (v === null || v === undefined ? '–' : v.toLocaleString('en-US', { maximumFractionDigits: d, minimumFractionDigits: d }));
const big = (v) => (v >= 1e9 ? `${(v / 1e9).toFixed(2)}B` : v >= 1e6 ? `${(v / 1e6).toFixed(2)}M` : v >= 1e3 ? `${(v / 1e3).toFixed(1)}K` : num(v, 0));
const secs = (s) => (s === null ? '–' : s < 60 ? `${s.toFixed(s < 10 ? 2 : 1)} s` : `${(s / 60).toFixed(1)} min`);

function status(text, err = false) {
  $('status').textContent = text;
  $('status').className = err ? 'err' : '';
}

// ---------------------------------------------------------------------------------------------------- colors
// Diverging blue (+) / red (-) around a neutral gray, interpolated in sRGB.
const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
function palette() {
  return { pos: hex(css('--accent')), neg: hex(css('--down')), mid: hex(css('--mid')) };
}
function color(v, pal) {
  if (v === null) return null;
  const t = Math.min(Math.abs(v), 1);
  const end = v >= 0 ? pal.pos : pal.neg;
  return `rgb(${pal.mid.map((m, i) => Math.round(m + (end[i] - m) * t)).join(',')})`;
}

// ---------------------------------------------------------------------------------------------------- heatmap
let geom = null;

function draw() {
  if (!DATA) return;
  const coarse = document.querySelector('input[name=clock]:checked').value === 'coarse';
  const m = coarse ? DATA.corr_coarse : DATA.corr;
  const syms = DATA.symbols;
  const n = syms.length;
  const canvas = $('canvas');
  const ctx = canvas.getContext('2d');
  const font = '11px system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
  ctx.font = font;
  const labelW = Math.ceil(Math.max(...syms.map((s) => ctx.measureText(s).width))) + 8;
  const avail = Math.max($('heat').clientWidth - 22 - labelW, 200);
  const cell = Math.max(10, Math.min(26, Math.floor(avail / n)));
  const w = labelW + n * cell;
  const h = labelW + n * cell;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  canvas.style.width = `${w}px`;
  canvas.style.height = `${h}px`;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const pal = palette();
  const line = css('--line');
  const gap = cell >= 14 ? 1 : 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const c = color(m[i][j], pal);
      const x = labelW + j * cell;
      const y = labelW + i * cell;
      if (c) {
        ctx.fillStyle = c;
        ctx.fillRect(x, y, cell - gap, cell - gap);
      } else {  // no correlation (too few rows, or a price that never moved): outlined, empty
        ctx.strokeStyle = line;
        ctx.strokeRect(x + 0.5, y + 0.5, cell - gap - 1, cell - gap - 1);
      }
    }
  }
  ctx.fillStyle = css('--muted');
  ctx.font = font;
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'right';
  syms.forEach((s, i) => ctx.fillText(s, labelW - 6, labelW + i * cell + cell / 2));
  ctx.save();
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = 'left';
  syms.forEach((s, j) => ctx.fillText(s, -(labelW - 6), labelW + j * cell + cell / 2));
  ctx.restore();
  geom = { labelW, cell, n, m };
  highlight(null);
}

// The hovered cell gets an outline box over the canvas, so hovering never redraws the grid.
function highlight(i, j) {
  const hl = $('hl');
  if (i === null) { hl.hidden = true; return; }
  const c = $('canvas');
  Object.assign(hl.style, { left: `${c.offsetLeft + geom.labelW + j * geom.cell}px`,
    top: `${c.offsetTop + geom.labelW + i * geom.cell}px`, width: `${geom.cell}px`, height: `${geom.cell}px` });
  hl.hidden = false;
}

function hover(ev) {
  if (!geom) return;
  const r = $('canvas').getBoundingClientRect();
  const j = Math.floor((ev.clientX - r.left - geom.labelW) / geom.cell);
  const i = Math.floor((ev.clientY - r.top - geom.labelW) / geom.cell);
  const tip = $('tip');
  if (i < 0 || j < 0 || i >= geom.n || j >= geom.n) {
    tip.hidden = true;
    highlight(null);
    return;
  }
  highlight(i, j);
  const s = DATA.symbols;
  const st = DATA.staleness_s;
  const k = DATA.info.coarse;
  tip.replaceChildren();
  const add = (tag, text) => { const e = document.createElement(tag); e.textContent = text; tip.append(e); };
  add('b', num(geom.m[i][j], 3));
  add('div', `${s[i]} × ${s[j]}`);
  add('div', `every bar ${num(DATA.corr[i][j], 3)} · every ${k} bars ${num(DATA.corr_coarse[i][j], 3)}`);
  add('div', `median staleness ${secs(st[i])} / ${secs(st[j])}`);
  tip.hidden = false;
  const x = Math.min(ev.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
  const y = Math.min(ev.clientY + 14, window.innerHeight - tip.offsetHeight - 8);
  tip.style.left = `${x}px`;
  tip.style.top = `${y}px`;
}

// ---------------------------------------------------------------------------------------------------- cards & table
function cards() {
  const f = DATA.info;
  const items = [
    ['Bars (T)', num(f.bars, 0)], ['Symbols (N)', num(f.symbols, 0)], ['USDT per bar', big(f.threshold)],
    ['Bars / day', num(f.bars_per_day, 0)], ['Median staleness', secs(f.median_staleness_s)],
    ['Mean corr, every bar', num(f.mean_corr, 3)], [`Mean corr, every ${f.coarse} bars`, num(f.mean_corr_coarse, 3)],
    ['aggTrades', big(f.trades)],
  ];
  $('cards').replaceChildren(...items.map(([k, v]) => {
    const d = document.createElement('div');
    d.className = 'card';
    d.innerHTML = '<div class="k"></div><div class="v"></div>';
    d.firstChild.textContent = k;
    d.lastChild.textContent = v;
    return d;
  }));
}

function meanRow(m, i) {
  const v = m[i].filter((x, j) => j !== i && x !== null);
  return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
}

function table() {
  const k = DATA.info.coarse;
  const rows = DATA.symbols.map((s, i) => {
    const fine = meanRow(DATA.corr, i);
    const coarse = meanRow(DATA.corr_coarse, i);
    return { rank: i + 1, symbol: s, stale: DATA.staleness_s[i], fine, coarse,
      lift: fine === null || coarse === null ? null : coarse - fine };
  });
  const cols = [['rank', '#'], ['symbol', 'symbol'], ['stale', 'median staleness'], ['fine', 'mean corr, every bar'],
    ['coarse', `mean corr, every ${k} bars`], ['lift', 'change']];
  if (sortKey) {
    rows.sort((a, b) => {
      const x = a[sortKey];
      const y = b[sortKey];
      if (x === null) return 1;
      if (y === null) return -1;
      return (x < y ? -1 : x > y ? 1 : 0) * sortDir;
    });
  }
  const wrap = document.createElement('div');
  wrap.className = 'tablewrap';
  const t = document.createElement('table');
  const head = t.createTHead().insertRow();
  cols.forEach(([key, label]) => {
    const th = document.createElement('th');
    th.className = `sortable${key === 'symbol' ? ' l' : ''}`;
    th.textContent = label + (sortKey === key ? (sortDir > 0 ? ' ▲' : ' ▼') : '');
    th.onclick = () => { sortDir = sortKey === key ? -sortDir : (key === 'symbol' || key === 'rank' ? 1 : -1); sortKey = key; table(); };
    head.append(th);
  });
  const body = t.createTBody();
  rows.forEach((r) => {
    const tr = body.insertRow();
    [num(r.rank, 0), r.symbol, secs(r.stale), num(r.fine, 3), num(r.coarse, 3),
      r.lift === null ? '–' : `${r.lift > 0 ? '+' : ''}${num(r.lift, 3)}`].forEach((v, c) => {
      const td = tr.insertCell();
      td.textContent = v;
      if (c === 1) td.className = 'l';
    });
  });
  wrap.append(t);
  const cap = document.createElement('p');
  cap.className = 'hint';
  cap.textContent = '# = rank by dollar volume; click a header to sort. Stale symbols tend to gain the most correlation on the coarser clock.';
  $('table').replaceChildren(cap, wrap);
}

// ---------------------------------------------------------------------------------------------------- form
function save() {
  try {
    const s = {};
    FIELDS.forEach((f) => { s[f] = $(f).value; });
    localStorage.setItem(STORE, JSON.stringify(s));
  } catch (e) { /* storage unavailable: the form just isn't remembered */ }
}

function showRange() {
  const ex = META.exchanges[$('exchange').value];
  $('range').textContent = ex && ex.end ? `recorded ${toInput(ex.start).replace('T', ' ')} → ${toInput(ex.end).replace('T', ' ')} UTC` : 'nothing recorded';
}

function sizeLabel() {
  $('size_label').textContent = $('size_mode').value === 'threshold' ? 'USDT per bar' : 'bars / day';
}

async function build(ev) {
  if (ev) ev.preventDefault();
  save();
  const req = { exchange: $('exchange').value, start: fromInput($('start').value), end: fromInput($('end').value),
    top: $('top').value, size_mode: $('size_mode').value, size: $('size').value, coarse: $('coarse').value };
  $('build').disabled = true;
  const t0 = performance.now();
  status('Building the panel… the first build of a range reads every symbol once (about a minute per day).');
  try {
    const res = await fetch('api/correlation', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(req) });
    const out = await res.json();
    if (!res.ok) throw new Error(out.error || res.statusText);
    DATA = out;
    const f = out.info;
    status(`${f.symbols} symbols × ${f.bars.toLocaleString('en-US')} bars, ${toInput(f.first).replace('T', ' ')} → ${toInput(f.last).replace('T', ' ')} UTC; `
      + `${f.cached ? 'cached' : `built in ${f.seconds.toFixed(1)} s`}${f.missing_hours ? `, ${f.missing_hours} missing hour(s)` : ''}`
      + `${f.gap_bars ? `, ${f.gap_bars} bar(s) across a recording outage left out` : ''}`
      + ` (${((performance.now() - t0) / 1000).toFixed(1)} s round trip)`);
    $('fine_label').textContent = `every bar (${f.bars.toLocaleString('en-US')})`;
    $('coarse_label').textContent = `every ${f.coarse} bars (${f.bars_coarse.toLocaleString('en-US')})`;
    $('bar').hidden = false;
    $('heat').hidden = false;
    cards();
    draw();
    table();
  } catch (e) {
    status(e.message, true);
  } finally {
    $('build').disabled = false;
  }
}

async function init() {
  META = await (await fetch('api/meta')).json();
  const names = Object.keys(META.exchanges);
  $('exchange').replaceChildren(...names.map((e) => new Option(e, e)));
  let s = {};
  try { s = JSON.parse(localStorage.getItem(STORE)) || {}; } catch (e) { /* ignore */ }
  FIELDS.forEach((f) => { if (s[f] !== undefined && s[f] !== '') $(f).value = s[f]; });
  if (!names.includes($('exchange').value)) $('exchange').value = names.includes('binance_futures') ? 'binance_futures' : names[0];
  const ex = META.exchanges[$('exchange').value];
  if (ex && ex.end && !s.start) {  // default: the last complete UTC day
    const end = Math.floor(ex.end / DAY) * DAY;
    $('start').value = toInput(end - DAY);
    $('end').value = toInput(end);
  }
  showRange();
  sizeLabel();
  const sw = $('scale');
  const pal = palette();
  sw.style.background = `linear-gradient(90deg, ${color(-1, pal)}, ${color(0, pal)}, ${color(1, pal)})`;
  status('Pick a range and build the panel.');
}

$('form').addEventListener('submit', build);
$('exchange').addEventListener('change', showRange);
$('size_mode').addEventListener('change', sizeLabel);
document.querySelectorAll('input[name=clock]').forEach((r) => r.addEventListener('change', draw));
$('canvas').addEventListener('mousemove', hover);
$('canvas').addEventListener('mouseleave', () => { $('tip').hidden = true; highlight(null); });
window.addEventListener('resize', draw);
init().catch((e) => status(`Could not load metadata: ${e.message}`, true));
