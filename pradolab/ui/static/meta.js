'use strict';
// ML tab, meta-labeling mode (pradolab/ml/meta.py): pick a primary model, train the meta model on its bets and compare
// the primary alone, filtered by the meta model and sized by it. Uses ml.js (ML, mlState, mlSave, mlStatus, pollJob,
// plot, legend, cards, pct1, num) and app.js ($, api, esc, request, META, fmtPct, fmtNum, fmtTime).

let metaRuns = [];
let metaShown = null;
let metaPick = 0; // primary on screen (a CLI run can hold several)

const FAMILIES = [['rule', 'Rule on one symbol'], ['pairs', 'Pairs · ETF series'], ['pca', 'PCA residuals · ETF series']];
const PANEL_PARAMS = {
  pairs: [['entry', 2, 'Open when the spread is this many formation standard deviations from its mean (z).'],
    ['exit', 0, 'Close when z gets back to this.'], ['stop', 4, 'Close and stay flat when |z| reaches this.'],
    ['n_pairs', 5, 'Pairs traded per day (the most cointegrated in the formation days first); 1 = the best pair only.']],
  pca: [['k', 1, 'Eigenportfolios (market-like factors) taken out of every symbol\'s returns.'],
    ['window', 400, 'Rows of returns behind each PCA fit and AR(1) residual model.'],
    ['entry', 1.25, 'Open when the residual\'s s-score is this far from its equilibrium.'],
    ['exit', 0.5, 'Close when the s-score gets back inside this.']],
};
const VARIANT_DOC = {
  primary: 'every bet the primary makes, size 1',
  filter: 'only the bets the meta model gives p > 0.5, size 1',
  sized: 'every bet, sized 2Φ(z) − 1 from p (0 when p ≤ 0.5)',
};
const COLORS = { primary: 'var(--bench)', filter: 'var(--s1)', sized: 'var(--s2)' };

// erf, Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7): for the size curve drawn next to the controls
function erf(x) {
  const s = Math.sign(x);
  const a = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * a);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
  return s * y;
}
const betSize = (p) => erf((p - 0.5) / Math.sqrt(p * (1 - p)) / Math.SQRT2);

function modeSwitch() {
  const m = mlState.mode === 'meta' ? 'meta' : 'clf';
  return `<nav class="tabs modes" role="tablist" aria-label="ML mode">
    <button type="button" role="tab" data-mode="clf" aria-selected="${m === 'clf'}">Classifier</button>
    <button type="button" role="tab" data-mode="meta" aria-selected="${m === 'meta'}">Meta-labeling</button></nav>`;
}
function bindModes() {
  $('ml_form').querySelectorAll('.modes button').forEach((b) => b.addEventListener('click', () => setMlMode(b.dataset.mode)));
}
function setMlMode(mode) {
  mlState.mode = mode;
  mlSave();
  document.body.classList.toggle('meta', mode === 'meta');
  renderMlForm();
  if (mode === 'meta') metaInit();
}

// ---------------------------------------------------------------------------------------------------- form
function renderMetaForm() {
  if (!META) { // app.js could not reach /api/meta
    $('ml_form').innerHTML = `${modeSwitch()}<p class="hint">The strategy list did not load: reload the page.</p>`;
    bindModes();
    return;
  }
  const ms = mlState.meta || (mlState.meta = { family: 'rule', strategy: 'sma_cross', params: {}, top: 40, every: 5, step: 0 });
  ms.label_rule = ms.label_rule || 'take';
  const fam = ms.family;
  const field = (p, doc) => {
    const v = mlState.values[p.name] ?? p.default ?? '';
    return `<label for="mlp_${p.name}">${esc(p.name)}<input id="mlp_${p.name}" data-name="${p.name}" type="number"
      step="${p.int ? 1 : 'any'}" min="${p.min}" max="${p.max}" value="${esc(v)}"${p.default === null ? ' placeholder="auto"' : ''}></label>
      <p class="pdoc">${esc(doc || p.doc)}</p>`;
  };
  const byName = Object.fromEntries(ML.params.map((p) => [p.name, p]));
  const labelDocs = {
    pt: 'Profit take: this many volatility units in the bet\'s favour (up for a long, down for a short).',
    sl: 'Stop: this many units against the bet.',
    max_bars: 'Vertical barrier: the bet ends after this many rows (or at the end of a pair\'s trading day).',
    vol_span: 'Rows of returns behind the volatility that sizes both barriers (1 unit = volatility × √max_bars).',
  };
  let primary;
  if (fam === 'rule') {
    const st = META.strategies.find((s) => s.name === ms.strategy) || META.strategies[0];
    const pv = ms.params[st.name] || {};
    primary = `<label>Strategy <select id="meta_strategy">${META.strategies.map((s) => `<option value="${s.name}"${s.name === st.name ? ' selected' : ''}>${esc(s.label)}</option>`).join('')}</select></label>
      <p class="pdoc">${esc(st.doc)}</p><div class="grid2">${st.params.map((p) => `<label>${esc(p.name)}<input data-mparam="${p.name}"
        type="number" step="${p.int ? 1 : 'any'}" value="${esc(pv[p.name] ?? p.default)}"></label>`).join('')}</div>
      <p class="pdoc">Uses the symbol and bars of the Data box. Its oscillator (z, RSI…) and the distance of the close from
        its lines go into the meta model as "state" features.</p>`;
  } else {
    const pv = ms.params[fam] || {};
    primary = `${PANEL_PARAMS[fam].map(([k, d, doc]) => `<label>${k}<input data-mparam="${k}" type="number" step="any"
        value="${esc(pv[k] ?? d)}"></label><p class="pdoc">${esc(doc)}</p>`).join('')}
      <div class="grid2"><label>Top N symbols <input id="meta_top" type="number" min="5" max="60" step="1" value="${esc(ms.top)}"></label>
        <label>Every k-th bar <input id="meta_every" type="number" min="1" max="50" step="1" value="${esc(ms.every)}"></label></div>
      <p class="pdoc">The TG-8 setup on the Start/End of the Data box (symbol and bar settings are not used): a common
        dollar clock over the top N symbols, universe and clock size from the first day, 2 formation days then 1 trading
        day, rolling. Each ${fam === 'pairs' ? 'pair' : 'residual portfolio'} becomes one ETF-trick series: what $1 put in
        it is worth over time. Fills at the first trade after each close; funding where it was recorded.</p>`;
  }
  $('ml_form').innerHTML = `${modeSwitch()}
    <fieldset><legend>Primary model · picks the side</legend>
      <p class="pdoc">The primary decides long or short. Every time it opens or flips a position is one bet. The meta
        model never changes the side: it only says "take this bet or not, and how big".</p>
      <label>Primary <select id="meta_family">${FAMILIES.map(([v, t]) => `<option value="${v}"${v === fam ? ' selected' : ''}>${t}</option>`).join('')}</select></label>
      ${primary}</fieldset>
    <fieldset><legend>Meta label · triple barrier in the bet's direction</legend>
      <label>Label 1 means <select id="meta_label"><option value="take"${ms.label_rule === 'take' ? ' selected' : ''}>reached its profit take first</option>
        <option value="profit"${ms.label_rule === 'profit' ? ' selected' : ''}>made money when it ended</option></select></label>
      <p class="pdoc">"Profit take first": the bet hit its profit take before its stop or its time ran out, and still made
        money after the round-trip fee and slippage; a bet that ran out of time is a 0 even in profit. "Made money": the
        return when the bet ended, whichever barrier ended it, beat the costs (AFML's own rule). The first is stricter:
        fewer bets win, and the meta model must be surer to say yes.</p>
      ${['pt', 'sl', 'max_bars', 'vol_span'].map((k) => field(byName[k], labelDocs[k])).join('')}
      ${samplingField()}${field(byName.cusum_k)}${field(byName.cusum_h)}</fieldset>
    <fieldset><legend>Sample weights</legend>${weightsField()}${field(byName.decay)}</fieldset>
    <fieldset><legend>Validation and costs</legend>
      ${['folds', 'embargo', 'fee_bps', 'slippage_bps'].map((k) => field(byName[k])).join('')}
      <label>Meta model <select id="meta_model">${ML.models.map((m) => `<option${m === mlState.model ? ' selected' : ''}>${m}</option>`).join('')}</select></label>
      <p class="pdoc">Same purged folds, embargo and time holdout (the last ${ML.holdout * 100}%) as the Classifier mode;
        its tree settings are used here too.</p></fieldset>
    <fieldset><legend>Bet sizing</legend>
      <label>Round sizes to <input id="meta_step" type="number" min="0" max="0.5" step="0.05" value="${esc(ms.step)}"></label>
      <p class="pdoc">0 = no rounding. Rounding to 0.1 or 0.25 avoids many tiny resizes, each of which pays fees.</p>
      ${legend([['size from p', 'var(--s2)'], ['line 2p − 1', 'var(--bench)', true]])}${sizeCurve(Number(ms.step) || 0)}
      <p class="pdoc">z = (p − 0.5) / √(p(1 − p)) asks "how sure are we this bet wins more often than it loses?";
        size = 2Φ(z) − 1. Near 0.5 the size grows slower than the line (weak evidence, small bets), fastest around
        0.9, then flattens at 1. Below 0.5 the bet is skipped, not reversed.</p>
      <button type="button" class="primary" id="meta_run">Run meta-labeling</button></fieldset>`;
  bindModes();
  const save = () => mlSave();
  $('ml_form').querySelectorAll('input[data-name]').forEach((el) => el.addEventListener('change', () => { mlState.values[el.dataset.name] = el.value; save(); }));
  $('ml_form').querySelectorAll('input[data-mparam]').forEach((el) => el.addEventListener('change', () => {
    const key = fam === 'rule' ? $('meta_strategy').value : fam;
    ms.params[key] = { ...(ms.params[key] || {}), [el.dataset.mparam]: el.value };
    save();
  }));
  $('meta_family').addEventListener('change', () => { ms.family = $('meta_family').value; save(); renderMetaForm(); });
  if ($('meta_strategy')) $('meta_strategy').addEventListener('change', () => { ms.strategy = $('meta_strategy').value; save(); renderMetaForm(); });
  [['meta_top', 'top'], ['meta_every', 'every']].forEach(([id, k]) => { if ($(id)) $(id).addEventListener('change', () => { ms[k] = $(id).value; save(); }); });
  $('meta_step').addEventListener('change', () => { ms.step = $('meta_step').value; save(); renderMetaForm(); });
  $('meta_label').addEventListener('change', () => { ms.label_rule = $('meta_label').value; save(); });
  $('meta_model').addEventListener('change', () => { mlState.model = $('meta_model').value; save(); });
  $('meta_run').addEventListener('click', metaStart);
  bindWeights();
  bindSampling();
  setMlBusy(mlPolling);
}

function sizeCurve(step) {
  // small enough for the sidebar: p from 0.5 (size 0) to 1
  const W = 230;
  const H = 140;
  const L = 26;
  const B = 18;
  const sx = (p) => L + ((p - 0.5) / 0.5) * (W - L - 6);
  const sy = (v) => 6 + (1 - v) * (H - B - 6);
  const ps = Array.from({ length: 101 }, (_, i) => 0.5 + i * 0.005).map((p) => Math.min(p, 0.9999));
  const sz = (p) => { const m = Math.max(0, betSize(p)); return step > 0 ? Math.round(m / step) * step : m; };
  const path = ps.map((p, i) => `${i ? 'L' : 'M'}${sx(p).toFixed(1)},${sy(sz(p)).toFixed(1)}`).join('');
  let g = [0, 0.5, 1].map((v) => `<line class="grid" x1="${L}" x2="${W - 6}" y1="${sy(v)}" y2="${sy(v)}"/><text x="${L - 4}" y="${sy(v) + 3}" text-anchor="end">${v}</text>`).join('');
  g += [0.5, 0.75, 1].map((p) => `<text x="${sx(p)}" y="${H - 4}" text-anchor="middle">p ${p}</text>`).join('');
  g += `<path d="M${sx(0.5)},${sy(0)}L${sx(1)},${sy(1)}" fill="none" style="stroke:var(--bench)" stroke-dasharray="4 3"/>`;
  g += `<path d="${path}" fill="none" style="stroke:var(--s2)" stroke-width="2"/>`;
  return `<svg class="plot" viewBox="0 0 ${W} ${H}" role="img" aria-label="bet size against the meta model's probability">${g}</svg>`;
}

function metaRequest() {
  const ms = mlState.meta;
  const { req } = request(false);
  Object.entries(mlState.values).forEach(([k, v]) => { req[k] = v; });  // tree settings from the Classifier mode
  $('ml_form').querySelectorAll('input[data-name]').forEach((el) => { req[el.dataset.name] = el.value; });
  const params = {};
  $('ml_form').querySelectorAll('input[data-mparam]').forEach((el) => { params[el.dataset.mparam] = el.value; });
  return { ...req, model: mlState.model, weights: mlState.weights, sampling: mlState.sampling, family: ms.family, strategy: ms.family === 'rule' ? $('meta_strategy').value : undefined,
    params, top: Number(ms.top), every: Number(ms.every), step: Number(ms.step) || 0, label_rule: ms.label_rule };
}

async function metaStart() {
  try {
    const { job } = await api('/api/ml/metalabel', metaRequest());
    pollJob(job);
  } catch (e) {
    mlStatus(e.message, true);
  }
}

// ---------------------------------------------------------------------------------------------------- runs
let metaLoaded = false;
async function metaInit() {
  if (metaLoaded || ML.missing.length) return;
  metaLoaded = true;
  await metaLoadRuns();
  if (!metaShown && metaRuns.length) {
    const done = metaRuns.find((r) => r.status === 'FINISHED');
    if (done) await metaShow(done.id);
  }
  if (!mlPolling) mlStatus('Pick a primary on the left and "Run meta-labeling". Runs are logged to MLflow.');
}

async function metaLoadRuns() {
  try {
    metaRuns = (await api('/api/ml/metalabel/runs')).runs;
    renderMetaRuns();
  } catch (e) {
    mlStatus(e.message, true);
  }
}

async function metaShow(id) {
  try {
    metaShown = await api(`/api/ml/metalabel/run?id=${encodeURIComponent(id)}`);
    metaPick = 0;
    renderMetaRun();
    renderMetaRuns();
  } catch (e) {
    mlStatus(e.message, true);
  }
}

function renderMetaRuns() {
  if (!metaRuns.length) {
    $('meta_runs').innerHTML = '<h2>Meta-labeling runs</h2><p class="hint">No runs yet.</p>';
    return;
  }
  $('meta_runs').innerHTML = `<h2>Meta-labeling runs <small>newest first · click one to show it</small></h2>
    <div class="tablewrap"><table><thead><tr><th class="l">Run</th><th class="l">Started (UTC)</th><th class="l">Data</th>
    <th>Trials</th><th>Counted in DSR</th><th>Best dev DSR</th><th>PBO dev</th></tr></thead><tbody>
    ${metaRuns.map((r) => `<tr data-id="${esc(r.id)}" class="${metaShown && metaShown.id === r.id ? 'sel' : ''}">
      <td class="l">${esc(r.name)}${r.status === 'FINISHED' ? '' : ` <small>${esc(r.status.toLowerCase())}</small>`}</td>
      <td class="l">${fmtTime(r.start, true, false)}</td><td class="l">${esc(r.source === 'panel' ? 'TG-8 panel' : r.symbol || '')}</td>
      <td>${r.n_trials ?? '–'}</td><td>${r.dsr_trials ?? '–'}</td><td>${pct1(r.best_dev_dsr)}</td><td>${pct1(r.pbo_dev)}</td></tr>`).join('')}
    </tbody></table></div>`;
  $('meta_runs').querySelectorAll('tbody tr').forEach((tr) => tr.addEventListener('click', () => metaShow(tr.dataset.id)));
}

// ---------------------------------------------------------------------------------------------------- one run
function renderMetaRun() {
  const r = metaShown;
  if (!r) { $('meta_result').innerHTML = ''; return; }
  const p = r.primaries[metaPick];
  const c = r.config;
  const d = r.data;
  const trials = Object.fromEntries(r.trials.filter((t) => t.primary === p.name).map((t) => [t.variant, t]));
  const what = d.source === 'panel'
    ? `TG-8 panel, top ${d.top} symbols, every ${d.every} bars, ${fmtTime(d.start, true, false)} → ${fmtTime(d.end, true, false)} UTC`
    : `${esc(d.symbol)} ${esc(d.kind)} bars, ${fmtTime(d.start, true, false)} → ${fmtTime(d.end, true, false)} UTC`;
  const pick = r.primaries.length > 1
    ? `<select id="meta_pick" aria-label="primary">${r.primaries.map((x, i) => `<option value="${i}"${i === metaPick ? ' selected' : ''}>${esc(x.name)}</option>`).join('')}</select>`
    : esc(p.name);
  const rows = ['dev', 'holdout'].flatMap((seg) => ['primary', 'filter', 'sized'].map((v) => {
    const m = p.segments[seg][v];
    const t = trials[v] || {};
    return `<tr><td class="l">${v === 'primary' ? `<b>${seg === 'dev' ? 'development (out of fold)' : 'holdout'}</b>` : ''}</td>
      <td class="l" title="${esc(VARIANT_DOC[v])}"><i class="sw" style="background:${COLORS[v]}"></i> ${v}</td><td>${m.bets.toLocaleString('en-US')}</td>
      <td>${pct1(m.precision)}</td><td>${pct1(m.recall)}</td><td>${num(m.f1, 2)}</td>
      <td class="${m.total_return > 0 ? 'pos' : 'neg'}">${fmtPct(m.total_return)}</td><td>${fmtPct(m.return_before_costs)}</td>
      <td>${fmtNum(m.sharpe, 1)}</td><td>${pct1(t[`${seg}_dsr`])}</td><td>${pct1(t[`${seg}_dsr_gross`])}</td></tr>`;
  })).join('');
  $('meta_result').innerHTML = `<h2>Meta-labeling ${pick} <small>${what} · label: ${c.label_rule === 'profit' ? 'made money' : 'profit take first'} · pt ${c.pt} · sl ${c.sl} · max ${c.max_bars} rows ·
      fee ${c.fee_bps} + slippage ${c.slippage_bps} bps · ${esc(c.model)} · MLflow run ${esc(r.id)}</small></h2>
    ${cards([
    ['Bets', p.bets.toLocaleString('en-US')], ['Labelled (dev / holdout)', `${p.dev} / ${p.holdout_bets}`],
    ['Won (label 1)', pct1(p.winners)], ['Profit take / stop / time', `${pct1(p.touch.upper)} / ${pct1(p.touch.lower)} / ${pct1(p.touch.vertical)}`],
    ['Meta CV AUC', `${num(p.cv.model.auc, 3)} <small>logistic ${num(p.cv.logistic.auc, 3)}</small>`, p.cv.model.auc > 0.5 ? 1 : -1],
    ['Meta holdout AUC', num(p.holdout.model.auc, 3), p.holdout.model.auc > 0.5 ? 1 : -1],
    ['Trials in the DSR', `${r.dsr_trials} <small>holdout looked at ${r.holdout_looks}×</small>`], ['PBO (dev)', pct1(r.pbo_dev), r.pbo_dev === null ? 0 : r.pbo_dev < 0.5 ? 1 : -1],
  ])}
    ${r.skipped.length ? `<p class="hint err">Skipped: ${r.skipped.map((s) => esc(s.reason)).join('; ')}</p>` : ''}
    <div class="mlgrid">
      <div class="panel wide"><h3>Primary alone vs filtered vs sized by the meta model, after costs</h3>
        <div class="tablewrap"><table><thead><tr><th class="l">Segment</th><th class="l">Way</th><th>Bets taken</th>
          <th>Precision</th><th>Recall</th><th>F1</th><th>Return</th><th>Before costs</th><th>Sharpe</th><th>DSR</th>
          <th>DSR before costs</th></tr></thead><tbody>${rows}</tbody></table></div>
        <p class="hint">Precision = of the bets taken, the share that won (label 1). Recall = of all winning bets, the share
          that was taken. The primary takes every bet, so its precision is the base rate and its recall 100%. Meta-labeling
          works when precision goes up and recall stays high (F1 combines both). Return and Sharpe come from trading the
          bets: held from the decision close to the barrier touch, overlapping bets averaged. DSR = the chance the true
          Sharpe beats the best of ${r.dsr_trials} zero-edge trials (every primary, setting, label rule and way tried on
          these data); on the holdout of ${r.holdout_looks} looks at it, the classifier's runs on the same bars included;
          after costs a negative Sharpe gives ~0% by construction, so "before costs" is shown too.</p></div>
      <div class="panel"><h3>Who got taken: primary vs meta</h3>${metaConfusion(p)}
        <p class="hint">Rows: what the bet did. Columns: what was done with it. The primary takes all bets, so its "lost
          but taken" cell is every loser. The meta model (p > 0.5) should move losers to "skipped" without skipping
          many winners.</p></div>
      <div class="panel"><h3>Bet sizes of the "sized" way</h3>${sizeHistogram(p)}
        <p class="hint">How many bets got each size. A model that cannot tell winners apart puts almost everything at
          0 (skipped, p ≤ 0.5) or in the lowest bins.</p></div>
      <div class="panel wide"><h3>Equity after costs</h3>${metaEquity(p)}
        <p class="hint">What $1 became, trading the three ways. Development uses the out-of-fold predictions, the holdout
          the final model (trained on development bets only). The meta model is ${p.trees} trees; its features:
          ${esc(Object.entries(p.gain).sort((a, b) => b[1] - a[1]).slice(0, 5).map(([k, v]) => `${k} ${pct1(v)}`).join(', '))}
          (share of gain, top 5).</p></div>
    </div>`;
  if ($('meta_pick')) $('meta_pick').addEventListener('change', () => { metaPick = Number($('meta_pick').value); renderMetaRun(); });
}

function metaConfusion(p) {
  const t = (name, m) => {
    const total = m[0][0] + m[0][1] + m[1][0] + m[1][1] || 1;
    const cell = (v, ok) => `<td class="${ok ? 'pos' : ''}">${v.toLocaleString('en-US')}<br><small>${pct1(v / total)}</small></td>`;
    return `<table class="cm"><thead><tr><th>${name}</th><th>skipped</th><th>taken</th></tr></thead><tbody>
      <tr><th>lost (0)</th>${cell(m[0][0], true)}${cell(m[0][1])}</tr><tr><th>won (1)</th>${cell(m[1][0])}${cell(m[1][1], true)}</tr></tbody></table>`;
  };
  return ['dev', 'holdout'].map((seg) => `<div><small>${seg === 'dev' ? 'development (out of fold)' : 'holdout'}</small><br>
    ${t('primary', p.confusion[seg].primary)}${t('meta', p.confusion[seg].meta)}</div>`).join('');
}

function sizeHistogram(p) {
  const W = 600;
  const H = 180;
  const L = 40;
  const B = 26;
  const segs = [['dev', 'var(--s1)'], ['holdout', 'var(--s2)']];
  const top = Math.max(1, ...segs.flatMap(([s]) => p.sizes[s]));
  const bw = (W - L - 10) / 10;
  let g = `<line class="grid" x1="${L}" x2="${W - 10}" y1="${H - B}" y2="${H - B}"/><text x="${L - 4}" y="14" text-anchor="end">${top}</text>`;
  segs.forEach(([s, color], k) => p.sizes[s].forEach((n, i) => {
    const h = (n / top) * (H - B - 12);
    g += `<rect x="${L + i * bw + 3 + k * (bw - 6) / 2}" y="${H - B - h}" width="${(bw - 6) / 2}" height="${h}" style="fill:${color}"><title>${s}: ${n} bets with size ${(i / 10).toFixed(1)}–${((i + 1) / 10).toFixed(1)}</title></rect>`;
  }));
  for (let i = 0; i <= 10; i += 2) g += `<text x="${L + i * bw}" y="${H - 8}" text-anchor="middle">${(i / 10).toFixed(1)}</text>`;
  return legend([['development', 'var(--s1)'], ['holdout', 'var(--s2)']])
    + `<svg class="plot" viewBox="0 0 ${W} ${H}" role="img" aria-label="bet size histogram">${g}</svg>`;
}

function metaEquity(p) {
  const d = p.equity.dev;
  const h = p.equity.holdout;
  const span = d.t[d.t.length - 1] - d.t[0] + h.t[h.t.length - 1] - h.t[0];
  const fmtX = (v) => fmtTime(v, true, false).slice(5, span > 2 * 864e5 ? 10 : 16);
  const series = ['primary', 'filter', 'sized'].flatMap((v) => [d, h].map((e) => ({ x: e.t, y: e[v].map((x) => x - 1), color: COLORS[v],
    dash: v === 'primary', width: v === 'primary' ? 1.2 : 1.6 })));
  return legend([['primary alone', COLORS.primary, true], ['filtered by meta', COLORS.filter], ['sized by meta', COLORS.sized]])
    + plot({ series, vlines: [[h.t[0], 'holdout']], xFmt: fmtX, yFmt: (v) => `${(v * 100).toFixed(1)}%`, label: 'equity after costs' });
}
