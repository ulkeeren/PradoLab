'use strict';
// HRP page: list saved runs (GET /api/hrp/runs), show one (GET /api/hrp/run?id=): trial table, dendrogram, weights.

const $ = (id) => document.getElementById(id);
const SVG = 'http://www.w3.org/2000/svg';
const RULES = [['hrp', 'HRP'], ['equal_weight', 'equal'], ['inverse_vol', 'inverse vol'], ['min_variance_long', 'min var long'], ['min_variance', 'min variance'],
  ['mean_variance', 'mean-variance']];
let RUN = null;

const pct = (v, d = 2, sign = true) => (v === null || v === undefined ? '–' : `${sign && v > 0 ? '+' : ''}${(v * 100).toFixed(d)}%`);
const num = (v, d = 2) => (v === null || v === undefined ? '–' : v.toFixed(d));

function status(text, err = false) {
  $('status').textContent = text;
  $('status').className = err ? 'err' : '';
}

function el(tag, attrs = {}, text) {
  const e = tag === 'svg' || ['line', 'rect', 'text', 'g'].includes(tag) ? document.createElementNS(SVG, tag) : document.createElement(tag);
  Object.entries(attrs).forEach(([k, v]) => e.setAttribute(k, v));
  if (text !== undefined) e.textContent = text;
  return e;
}

function tableOf(cols, rows) {
  const wrap = el('div', { class: 'tablewrap' });
  const t = el('table');
  const head = t.createTHead().insertRow();
  cols.forEach(([, label], c) => head.append(el('th', c === 0 ? { class: 'l' } : {}, label)));
  const body = t.createTBody();
  rows.forEach((r) => {
    const tr = body.insertRow();
    r.forEach((v, c) => {
      const td = tr.insertCell();
      td.textContent = v;
      if (c === 0) td.className = 'l';
    });
  });
  wrap.append(t);
  return wrap;
}

function cards() {
  const best = (k) => Math.max(...RUN.trials.map((m) => m[k] ?? -Infinity));
  const a = RUN.args;
  const items = [['Trials', RUN.n_trials], ['Folds', RUN.folds.length], ['Symbols', RUN.symbols.length],
    ['Best DSR', pct(best('dsr'), 1, false)], ['PBO', pct(RUN.pbo, 1, false)],
    ['Best DSR, no fees', pct(best('dsr_gross'), 1, false)], ['PBO, no fees', pct(RUN.pbo_gross, 1, false)],
    ['Costs', `${a.fee_bps} + ${a.slippage_bps} bps`]];
  $('cards').replaceChildren(...items.map(([k, v]) => {
    const d = el('div', { class: 'card' });
    d.append(el('div', { class: 'k' }, k), el('div', { class: 'v' }, String(v)));
    return d;
  }));
}

function trials() {
  const label = (m) => `${m.method}${m.lookback_days === null ? '' : ` ${m.lookback_days}d`}`;
  const rows = [...RUN.trials].sort((a, b) => (a.vol ?? Infinity) - (b.vol ?? Infinity)).map((m) => [label(m),
    pct(m.vol, 1, false), pct(m.total_return), pct(m.return_before_costs), num(m.sharpe), pct(m.dsr, 1, false),
    pct(m.max_drawdown), num(m.turnover, 1), num(m.funding, 2)]);
  const cols = [['', 'rule (sorted by out-of-sample vol)'], ['', 'vol / yr'], ['', 'return'], ['', 'before costs'],
    ['', 'Sharpe'], ['', 'DSR'], ['', 'max drawdown'], ['', 'turnover ×'], ['', 'funding $']];
  const cap = el('p', { class: 'hint' }, 'vol and Sharpe are annualised from the trading span; DSR deflates every Sharpe for all the trials; '
    + 'funding > 0 = paid. Equal weight has no lookback.');
  $('trials').replaceChildren(cap, tableOf(cols, rows));
}

// Horizontal dendrogram: leaves on the right next to their HRP weight bar, the root on the left.
function tree(f) {
  const h = f.hrp;
  const n = f.symbols.length;
  const row = 18;
  const treeW = 260;
  const labelW = 90;
  const barW = 220;
  const H = n * row + 24;
  const svg = el('svg', { width: treeW + labelW + barW + 60, height: H, role: 'img', 'aria-label': 'HRP dendrogram and weights' });
  const ys = {};
  const xs = {};
  const hmax = Math.max(...h.link.map((l) => l[2]), 1e-12);
  const x = (height) => treeW * (1 - height / hmax);
  h.order.forEach((leaf, i) => { ys[leaf] = 12 + i * row + row / 2; xs[leaf] = treeW; });
  const stroke = getComputedStyle(document.documentElement).getPropertyValue('--muted').trim();
  const accent = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim();
  h.link.forEach(([a, b, height], k) => {
    const id = n + k;
    const xh = x(height);
    ys[id] = (ys[a] + ys[b]) / 2;
    xs[id] = xh;
    [a, b].forEach((c) => svg.append(el('line', { x1: xs[c], y1: ys[c], x2: xh, y2: ys[c], stroke })));
    svg.append(el('line', { x1: xh, y1: ys[a], x2: xh, y2: ys[b], stroke }));
  });
  const wmax = Math.max(...h.weights);
  h.order.forEach((leaf) => {
    const y = ys[leaf];
    svg.append(el('text', { x: treeW + 6, y, 'dominant-baseline': 'middle', fill: stroke }, f.symbols[leaf]));
    const w = h.weights[leaf];
    svg.append(el('rect', { x: treeW + labelW, y: y - 6, width: Math.max(1, (barW * w) / wmax), height: 12, fill: accent, rx: 2 }));
    svg.append(el('text', { x: treeW + labelW + (barW * w) / wmax + 5, y, 'dominant-baseline': 'middle', fill: stroke }, pct(w, 1, false)));
  });
  $('tree').replaceChildren(svg);
  $('tree').hidden = false;
}

function weights(f) {
  const rules = RULES.filter(([k]) => f.weights[k]);  // older runs lack some rules
  const rows = f.hrp.order.map((leaf) => [f.symbols[leaf], ...rules.map(([k]) => pct(f.weights[k][leaf], 1, false))]);
  $('weights').replaceChildren(el('p', { class: 'hint' }, 'Negative = short (min-variance and mean-variance are unconstrained). '
    + 'Each column adds up to 100% in absolute value.'), tableOf([['', 'symbol'], ...rules], rows));
}

function showFold() {
  const f = RUN.folds_detail[+$('fold').value];
  if (!f || !f.hrp) {
    $('tree').hidden = true;
    $('weights').replaceChildren();
    status('This fold had fewer than two tradable symbols or too few rows.', true);
    return;
  }
  const flat = f.flat && f.flat.length ? `; flat in the lookback, left out: ${f.flat.join(', ')}` : '';
  $('tree_title').textContent = `Dendrogram and HRP weights, ${f.day} (${f.symbols.length} symbols${flat})`;
  tree(f);
  weights(f);
}

async function load() {
  status('Loading the run…');
  try {
    const res = await fetch(`api/hrp/run?id=${encodeURIComponent($('run').value)}`);
    const out = await res.json();
    if (!res.ok) throw new Error(out.error || res.statusText);
    RUN = out;
    const a = RUN.args;
    $('fold').replaceChildren(...RUN.folds_detail.map((f, i) => new Option(f.day, i)));
    $('fold').value = RUN.folds_detail.length - 1;
    status(`${a.exchange} ${a.start} → ${a.end}, top ${a.top}, formation ${a.formation_days} d, lookbacks ${a.lookbacks} d, `
      + `${a.leverage}x ${a.margin}${a.no_funding ? ', no funding' : ''}`);
    cards();
    trials();
    showFold();
  } catch (e) {
    status(e.message, true);
  }
}

async function init() {
  const out = await (await fetch('api/hrp/runs')).json();
  if (!out.runs.length) {
    status('No saved HRP runs yet: run the CLI shown on the left.');
    return;
  }
  $('run').replaceChildren(...out.runs.map((r) => new Option(r.id, r.id)));
  await load();
}

$('run').addEventListener('change', load);
$('fold').addEventListener('change', showFold);
init().catch((e) => status(`Could not list runs: ${e.message}`, true));
