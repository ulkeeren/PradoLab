'use strict';
// ML tab: dataset, training form, Optuna studies, results of one run and the runs table (runs live in MLflow).
// Reuses app.js: $, api, esc, fmtNum, fmtPct, fmtTime, request() (the Data fieldset). Charts are small inline SVGs, no
// extra library; Optuna's own plots are in optuna-dashboard, MLflow's run comparison in the MLflow UI (linked).

const ML_STORE = 'pradolab-ml-v1';
const GROUPS = [['label', 'Labels · triple barrier'], ['weights', 'Sample weights'], ['features', 'Extra features'],
  ['cv', 'Validation'], ['model', 'Model'],
  ['strategy', 'Strategy check']];
let ML = null; // /api/ml/meta
let mlState = { tab: 'bt', mode: 'clf', model: 'xgboost', weights: 'none', sampling: 'every', experiment: '', values: {}, study: '', trials: 20, timeout: 0 };
let mlRuns = [];
let mlShown = null; // run on screen
let mlPolling = false;
let mlJob = null; // job being polled

const pct1 = (v) => (v === null || v === undefined ? '–' : `${(v * 100).toFixed(1)}%`);
const num = (v, d = 4) => (v === null || v === undefined ? '–' : v.toFixed(d));
const sleep = (ms) => new Promise((r) => { setTimeout(r, ms); });

function mlSave() {
  try { localStorage.setItem(ML_STORE, JSON.stringify(mlState)); } catch (e) { /* not remembered */ }
}
function mlStatus(msg, err = false) {
  $('ml_status').textContent = msg;
  $('ml_status').classList.toggle('err', err);
}

function setTab(tab) {
  mlState.tab = tab;
  mlSave();
  document.body.classList.toggle('ml', tab === 'ml');
  document.querySelectorAll('.tabs button').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.tab === tab)));
  if (tab === 'ml' && !ML) mlInit();
}

// ---------------------------------------------------------------------------------------------------- form
function renderMlForm() {
  if (mlState.mode === 'meta') { renderMetaForm(); return; } // meta.js
  const model = mlState.model;
  const field = (p) => {
    const v = mlState.values[p.name] ?? p.default ?? '';  // a null default is derived on the server (empty = auto)
    return `<label for="mlp_${p.name}">${esc(p.name)}<input id="mlp_${p.name}" data-name="${p.name}" type="number"
      step="${p.int ? 1 : 'any'}" min="${p.min}" max="${p.max}" value="${esc(v)}"${p.default === null ? ' placeholder="auto"' : ''}></label>
      <p class="pdoc">${esc(p.doc)}</p>`;
  };
  const space = ML.space[model].map((p) => `<li title="${esc(p.doc)}"><b>${esc(p.name)}</b> ${p.low} – ${p.high}${p.log ? ' (log scale)' : ''}</li>`).join('');
  $('ml_form').innerHTML = modeSwitch() + GROUPS.map(([g, title]) => {
    const ps = ML.params.filter((p) => p.group === g && p.models.includes(model));
    const head = g === 'model'
      ? `<label>Library <select id="ml_model">${ML.models.map((m) => `<option${m === model ? ' selected' : ''}>${m}</option>`).join('')}</select></label>`
      : g === 'weights' ? weightsField() : g === 'label' ? samplingField() : '';
    const tail = {
      cv: `<p class="hint">The last ${ML.holdout * 100}% of the samples is the holdout: scored once by the final model, never
        used for early stopping, CV or tuning. Early stopping watches the last ${ML.valid * 100}% of each training set.</p>`,
      strategy: `<label>Experiment <input id="ml_experiment" placeholder="SYMBOL-bars" value="${esc(mlState.experiment)}"></label>
        <p class="pdoc">The MLflow experiment of a train run. Train runs of one experiment count as trials of one
          another in the Deflated Sharpe.</p>
        <button type="button" id="ml_load">Load dataset</button>
        <button type="button" class="primary" id="ml_train">Train</button>`,
    }[g] || '';
    return `<fieldset><legend>${title}</legend>${head}${ps.map(field).join('')}${tail}</fieldset>`;
  }).join('') + `<fieldset><legend>Tune · Optuna</legend>
      <label>Study <input id="ml_study" placeholder="SYMBOL-bars-${esc(model)}" value="${esc(mlState.study)}"></label>
      <p class="pdoc">Also the MLflow experiment. Starting a study that exists resumes it (same data and fixed settings).</p>
      <div class="grid2"><label>Trials <input id="ml_trials" type="number" min="1" max="1000" step="1" value="${esc(mlState.trials)}"></label>
        <label>Timeout (min) <input id="ml_timeout" type="number" min="0" step="any" value="${esc(mlState.timeout)}"></label></div>
      <p class="pdoc">Searched for ${esc(model)} (TPE sampler, seed above):</p><ul class="space">${space}</ul>
      <p class="pdoc">Objective: mean purged-CV log loss; the holdout is not used. From fold ${ML.warmup_folds + 1} on, a trial is
        pruned when its running mean is worse than the median of earlier trials (after ${ML.startup_trials} complete
        ones). Everything else above stays fixed. The best settings then get one full evaluation with the holdout.</p>
      <button type="button" class="primary" id="ml_tune">Start study</button>
      <button type="button" id="ml_stop" disabled>Stop after this trial</button></fieldset>`;
  $('ml_form').querySelectorAll('input[data-name]').forEach((el) => el.addEventListener('change', () => {
    mlState.values[el.dataset.name] = el.value;
    mlSave();
  }));
  $('ml_model').addEventListener('change', () => { mlState.model = $('ml_model').value; mlSave(); renderMlForm(); });
  bindWeights();
  bindSampling();
  [['ml_experiment', 'experiment'], ['ml_study', 'study'], ['ml_trials', 'trials'], ['ml_timeout', 'timeout']].forEach(([id, key]) => {
    $(id).addEventListener('change', () => { mlState[key] = $(id).value.trim(); mlSave(); });
  });
  $('ml_load').addEventListener('click', mlDataset);
  $('ml_train').addEventListener('click', mlTrain);
  $('ml_tune').addEventListener('click', mlTune);
  $('ml_stop').addEventListener('click', mlStop);
  bindModes();
  setMlBusy(mlPolling);
}

function setMlBusy(busy, kind = null) {
  if (mlState.mode === 'meta') { if ($('meta_run')) $('meta_run').disabled = busy || ML.missing.length > 0; return; }
  $('ml_train').disabled = busy || ML.missing.length > 0;
  $('ml_tune').disabled = busy || ML.missing.length > 0;
  $('ml_stop').hidden = !(busy && kind === 'tune');  // a training run has no point to stop at
  $('ml_stop').disabled = false;
}

function mlRequest() {
  const { req } = request(false);
  req.model = mlState.model;
  req.weights = mlState.weights;
  req.sampling = mlState.sampling;
  req.experiment = $('ml_experiment').value.trim();
  $('ml_form').querySelectorAll('input[data-name]').forEach((el) => { req[el.dataset.name] = el.value; });
  return req;
}

// one select for both modes: which bars become samples (classifier) or bets (meta-labeling); events.py
function samplingField() {
  const cur = ML.samplings.find((w) => w.name === mlState.sampling) || ML.samplings[0];
  return `<label>Event sampling <select id="ml_sampling">${ML.samplings.map((w) => `<option${w.name === cur.name ? ' selected' : ''}>${w.name}</option>`).join('')}</select></label>
    <p class="pdoc" id="ml_sampling_doc">${esc(cur.doc)}</p>`;
}
function bindSampling() {
  $('ml_sampling').addEventListener('change', () => {
    mlState.sampling = $('ml_sampling').value;
    mlSave();
    $('ml_sampling_doc').textContent = ML.samplings.find((w) => w.name === mlState.sampling).doc;
  });
}

// one select for both modes: which sample weights (AFML ch. 4) training uses
function weightsField() {
  const cur = ML.weights.find((w) => w.name === mlState.weights) || ML.weights[0];
  return `<label>Weights <select id="ml_weights">${ML.weights.map((w) => `<option${w.name === cur.name ? ' selected' : ''}>${w.name}</option>`).join('')}</select></label>
    <p class="pdoc" id="ml_weights_doc">${esc(cur.doc)}</p>
    <p class="pdoc">Labels that share bars repeat the same price move; weighting by uniqueness counts each move about
      once. The weights change training only: every run is scored the same two ways, unweighted and by uniqueness,
      so weightings compare on one yardstick.</p>`;
}
function bindWeights() {
  $('ml_weights').addEventListener('change', () => {
    mlState.weights = $('ml_weights').value;
    mlSave();
    $('ml_weights_doc').textContent = ML.weights.find((w) => w.name === mlState.weights).doc;
  });
}

// ---------------------------------------------------------------------------------------------------- actions
async function mlInit() {
  $('ml').innerHTML = `<div id="ml_links" class="hint"></div><div id="ml_status"></div><div id="ml_setup"></div>
    <div id="ml_job"></div><section id="ml_data" class="clf-only"></section><section id="ml_result" class="clf-only"></section>
    <section id="ml_runs" class="clf-only"></section><section id="meta_result" class="meta-only"></section>
    <section id="meta_runs" class="meta-only"></section>`;
  document.body.classList.toggle('meta', mlState.mode === 'meta');
  try {
    ML = await api('/api/ml/meta');
    await APP_READY;
  } catch (e) {
    mlStatus(`Server not reachable: ${e.message}`, true);
    return;
  }
  renderMlForm();
  $('ml_links').innerHTML = `<a href="${esc(ML.links.mlflow)}" target="_blank" rel="noopener">MLflow UI</a> (start it with
    <code>${esc(ML.commands.mlflow)}</code>) · <a href="${esc(ML.links.dashboard)}" target="_blank" rel="noopener">Optuna
    dashboard</a> (<code>${esc(ML.commands.dashboard)}</code>): run comparison, optimisation history and parameter
    importance live there.`;
  if (ML.missing.length) {
    $('ml_setup').innerHTML = `<div class="setup"><b>Training, tuning and the run list need ${esc(ML.missing.join(', '))}.</b>
      <p>This server runs on a Python without them. Create the project venv once (in the repository folder) and start
      the UI from it:</p><pre>${esc(ML.setup)}</pre><p class="hint">"Load dataset" works here too.</p></div>`;
  }
  mlStatus('Pick the data on the left, then "Load dataset" to see the samples, "Train" one model or start a study.');
  await loadRuns();
  const done = mlRuns.filter((r) => r.status === 'FINISHED');
  if (ML.jobs.length) pollJob(ML.jobs[0].id);
  else if (done.length) showRun(done[done.length - 1].id);
  if (mlState.mode === 'meta') metaInit();
}

async function mlDataset() {
  mlStatus('Building bars and labels…');
  $('ml_load').disabled = true;
  try {
    const out = await api('/api/ml/dataset', mlRequest());
    renderDataset(out.dataset, out.info);
    mlStatus(`${out.info.bars.toLocaleString('en-US')} ${out.info.kind} bars of ${out.info.symbol} · experiment "${out.experiment}"`
      + ` · ${out.info.cached ? 'cached' : `${out.info.seconds} s`}`);
  } catch (e) {
    mlStatus(e.message, true);
  } finally {
    $('ml_load').disabled = false;
  }
}

async function mlStart(path, extra = {}) {
  try {
    const { job } = await api(path, { ...mlRequest(), ...extra });
    pollJob(job);
  } catch (e) {
    mlStatus(e.message, true);
  }
}
const mlTrain = () => mlStart('/api/ml/train');
const mlTune = () => mlStart('/api/ml/tune', { study: $('ml_study').value.trim(), n_trials: Number($('ml_trials').value),
  timeout: Number($('ml_timeout').value) || 0 });

async function mlStop() {
  if (!mlJob) return;
  try {
    await api('/api/ml/stop', { job: mlJob });
    $('ml_stop').disabled = true;
  } catch (e) {
    mlStatus(e.message, true);
  }
}

async function pollJob(id) {
  mlPolling = true;
  mlJob = id;
  setMlBusy(true);
  try {
    for (;;) {
      const j = await api(`/api/ml/job?id=${encodeURIComponent(id)}`);
      const what = j.kind === 'tune' ? `Study ${j.study || `${j.experiment}-${j.model}`}`
        : j.kind === 'meta' ? `Meta-labeling ${j.experiment} (${j.model})` : `Training ${j.model} (${j.experiment})`;
      setMlBusy(true, j.kind);
      if ($('ml_stop')) $('ml_stop').disabled = j.stopping; // not in the meta-labeling form
      $('ml_job').innerHTML = `<div class="progress"><i style="width:${(j.progress * 100).toFixed(0)}%"></i></div>`;
      mlStatus(`${what}: ${j.message}${j.stopping ? ' · stopping after this trial' : ''} · ${Math.round(j.seconds)} s`);
      if (j.state === 'done' && j.kind === 'meta') {
        await metaLoadRuns();
        await metaShow(j.result);
        mlStatus(`${what}: run ${j.result} logged to MLflow · ${Math.round(j.seconds)} s`);
        break;
      }
      if (j.state === 'done') {
        await loadRuns();
        await showRun(j.result);
        mlStatus(`${what}: run ${j.result} logged to MLflow · ${Math.round(j.seconds)} s`);
        break;
      }
      if (j.state === 'error') {
        mlStatus(j.error, true);
        break;
      }
      if (j.state === 'stopped') {
        mlStatus(`${what}: stopped before it started`);
        break;
      }
      await sleep(1000);
    }
  } catch (e) {
    mlStatus(e.message, true);
  } finally {
    mlPolling = false;
    mlJob = null;
    $('ml_job').innerHTML = '';
    setMlBusy(false);
  }
}

async function loadRuns() {
  try {
    mlRuns = (await api('/api/ml/runs')).runs;
    renderRuns();
  } catch (e) {
    mlStatus(e.message, true);
  }
}

async function showRun(id) {
  try {
    mlShown = await api(`/api/ml/run?id=${encodeURIComponent(id)}`);
    renderRun();
    renderRuns();
  } catch (e) {
    mlStatus(e.message, true);
  }
}

async function mlRegister() {
  try {
    const out = await api('/api/ml/register', { run_id: mlShown.id, name: $('ml_reg_name').value.trim(),
      alias: $('ml_reg_alias').value.trim() || 'champion' });
    mlStatus(`Registered ${out.name} version ${out.version} as @${out.alias}: load it with ${out.uri}`);
    await loadRuns();
    await showRun(mlShown.id);
  } catch (e) {
    mlStatus(e.message, true);
  }
}

// ---------------------------------------------------------------------------------------------------- charts
function plot({ series, xFmt = (v) => String(Math.round(v)), yFmt = (v) => v.toFixed(3), vlines = [], square = false, label = '' }) {
  const W = 600;
  const H = 230;
  const L = 52;
  const R = 12;
  const T = 10;
  const B = 24;
  const xs = [];
  const ys = [];
  series.forEach((s) => s.x.forEach((x, i) => { if (s.y[i] !== null) { xs.push(x); ys.push(s.y[i]); } }));
  if (!xs.length) return '<p class="hint">No data.</p>';
  const min = (a) => a.reduce((m, v) => Math.min(m, v), Infinity);
  const max = (a) => a.reduce((m, v) => Math.max(m, v), -Infinity);
  let [x0, x1, y0, y1] = [min(xs), max(xs), min(ys), max(ys)];
  if (square) { x0 = y0 = Math.min(x0, y0); x1 = y1 = Math.max(x1, y1); }
  const padY = (y1 - y0) * 0.05 || Math.abs(y0) * 0.01 || 1e-6;
  y0 -= padY; y1 += padY;
  if (square) { x0 = y0; x1 = y1; }
  if (x1 === x0) x1 = x0 + 1;
  const sx = (v) => L + ((v - x0) / (x1 - x0)) * (W - L - R);
  const sy = (v) => T + (1 - (v - y0) / (y1 - y0)) * (H - T - B);
  const ticks = (a, b) => [0, 1, 2, 3, 4].map((k) => a + (k * (b - a)) / 4);
  let g = '';
  ticks(y0, y1).forEach((v) => {
    g += `<line class="grid" x1="${L}" x2="${W - R}" y1="${sy(v)}" y2="${sy(v)}"/><text x="${L - 4}" y="${sy(v) + 3}" text-anchor="end">${esc(yFmt(v))}</text>`;
  });
  ticks(x0, x1).forEach((v, k) => {
    g += `<text x="${sx(v)}" y="${H - 8}" text-anchor="${['start', 'middle', 'middle', 'middle', 'end'][k]}">${esc(xFmt(v))}</text>`;
  });
  vlines.forEach(([v, text]) => {
    g += `<line x1="${sx(v)}" x2="${sx(v)}" y1="${T}" y2="${H - B}" style="stroke:var(--bench)" stroke-dasharray="3 3"/>`
      + `<text x="${sx(v) + 4}" y="${T + 10}">${esc(text)}</text>`;
  });
  series.forEach((s) => {
    let d = '';
    let pen = false;
    s.x.forEach((x, i) => {
      if (s.y[i] === null) { pen = false; return; }
      d += `${pen ? 'L' : 'M'}${sx(x).toFixed(1)},${sy(s.y[i]).toFixed(1)}`;
      pen = true;
    });
    g += `<path d="${d}" fill="none" style="stroke:${s.color}" stroke-width="${s.width || 1.6}"${s.dash ? ' stroke-dasharray="4 3"' : ''}/>`;
    (s.dots || []).forEach(([x, y, tip]) => {
      g += `<circle cx="${sx(x)}" cy="${sy(y)}" r="3.5" style="fill:${s.color}"><title>${esc(tip)}</title></circle>`;
    });
  });
  return `<svg class="plot" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(label)}">${g}</svg>`;
}
const legend = (items) => `<div class="plotlegend">${items.map(([name, color, dash]) => `<span><i class="sw${dash ? ' dash' : ''}" style="background:${color}"></i>${esc(name)}</span>`).join('')}</div>`;
const cards = (items) => `<div class="cards">${items.map(([k, v, sign]) => `<div class="card"><div class="k">${k}</div><div class="v${sign ? (sign > 0 ? ' pos' : ' neg') : ''}">${v}</div></div>`).join('')}</div>`;

// ---------------------------------------------------------------------------------------------------- dataset
function renderDataset(d, info) {
  const t = d.touch;
  $('ml_data').innerHTML = `<h2>Dataset <small>${esc(info ? `${info.symbol} ${info.kind}` : '')}</small></h2>${cards([
    ['Bars', d.bars.toLocaleString('en-US')], ['Samples', d.samples.toLocaleString('en-US')],
    ['Label up', pct1(d.up_share)], ['Upper barrier', pct1(t.upper)], ['Lower barrier', pct1(t.lower)],
    ['Vertical barrier', pct1(t.vertical)], ['Bars to touch', fmtNum(d.mean_bars_to_touch, 1)],
    ['Avg uniqueness', fmtNum(d.uniqueness, 3)],
    ...(d.events === null || d.events === undefined ? [] : [['CUSUM events', `${d.events.toLocaleString('en-US')} <small>${esc(d.sampling)}</small>`]]),
    ['Development', d.dev.toLocaleString('en-US')], ['Holdout', d.holdout.toLocaleString('en-US')],
    ['Holdout up', pct1(d.holdout_up_share)], ['Purged', d.purged.toLocaleString('en-US')],
  ])}<p class="hint">A sample is one bar's close: ${d.features} features from that bar and the ones before it, and a label
    that says whether the price went up first within the barriers. Bars without enough history (the 100-bar warm-up) or
    without a full label window (the last bars) are left out. Development ${fmtTime(d.dev_range[0], true, false)} →
    ${fmtTime(d.dev_range[1], true, false)}, holdout ${fmtTime(d.holdout_range[0], true, false)} →
    ${fmtTime(d.holdout_range[1], true, false)} UTC; purged = development labels that reach into the holdout. Folds
    (train / test): ${d.folds.map((f) => `${f.train.toLocaleString('en-US')} / ${f.test.toLocaleString('en-US')}`).join(', ')};
    each fold's training set loses the samples overlapping its test block and the embargo after it.</p>`;
}

// ---------------------------------------------------------------------------------------------------- one run
function renderRun() {
  const r = mlShown;
  if (!r) { $('ml_result').innerHTML = ''; return; }
  renderDataset(r.dataset, r.data);
  const o = r.cv;
  const h = r.holdout;
  const sd = r.strategy.dev;
  const sh = r.strategy.holdout;
  const better = (a, b) => (a === null || b === null ? 0 : a < b ? 1 : -1);
  const c = r.config;
  const st = r.study;
  const studyCards = r.run_type !== 'study' ? '' : `${cards([
    ['Trials complete / pruned', `${st.n_trials} / ${st.pruned}`], ['Best CV log loss', num(st.best_value, 5)],
    [`CV DSR, ${r.trials} tries`, pct1(sd.dsr)], ['CV DSR as 1 try', pct1(r.dev_psr)],
    ['PBO across trials', pct1(st.pbo), st.pbo === null ? 0 : st.pbo < 0.5 ? 1 : -1]])}
    <p class="hint">The study picked the trial with the lowest CV log loss. Its out-of-fold Sharpe is deflated for every
      model tried on these data: ${r.trials} tries, this study's ${st.n_trials} complete and ${st.pruned} pruned trials
      included (the best of many tries looks good by luck alone); "as 1 try" is what it would claim if it were the only
      one. PBO: how often the trial that wins on half the time blocks ranks below the median on the other half (about
      50% = the choice is luck). The holdout is scored only after a session that completed new trials.</p>`;
  $('ml_result').innerHTML = `<h2>${r.run_type === 'study' ? 'Study' : 'Run'} ${esc(r.name)} <small>${esc(r.model)} ·
      experiment "${esc(r.experiment)}" · ${r.trials} trial(s) in the DSR · ${fmtTime(r.created, true, false)} UTC ·
      MLflow run ${esc(r.id)}</small></h2>
    ${studyCards}
    ${cards([
    ['CV AUC', `${num(o.model.auc, 3)} <small>logistic ${num(o.logistic.auc, 3)}</small>`, o.model.auc > 0.5 ? 1 : -1],
    ['CV log loss', `${num(o.model.logloss)} <small>base ${num(o.majority.logloss)}</small>`, better(o.model.logloss, o.majority.logloss)],
    ['Holdout AUC', `${num(h.model.auc, 3)} <small>logistic ${num(h.logistic.auc, 3)}</small>`, h.model.auc > 0.5 ? 1 : -1],
    ['Holdout log loss', `${num(h.model.logloss)} <small>base ${num(h.majority.logloss)}</small>`, better(h.model.logloss, h.majority.logloss)],
    ['CV log loss by uniqueness', r.cv_u ? `${num(r.cv_u.model.logloss)} <small>base ${num(r.cv_u.majority.logloss)}</small>` : '–',
      r.cv_u ? better(r.cv_u.model.logloss, r.cv_u.majority.logloss) : 0],
    ['Holdout log loss by uniqueness', r.holdout_u ? `${num(r.holdout_u.model.logloss)} <small>base ${num(r.holdout_u.majority.logloss)}</small>` : '–',
      r.holdout_u ? better(r.holdout_u.model.logloss, r.holdout_u.majority.logloss) : 0],
    ['Trees (final)', String(r.final.trees)],
    ['CV return', fmtPct(sd.metrics.total_return), sd.metrics.total_return],
    ['CV Sharpe / DSR', `${fmtNum(sd.metrics.sharpe, 2)} / ${pct1(sd.dsr)}`],
    ['Holdout return', fmtPct(sh.metrics.total_return), sh.metrics.total_return],
    ['Holdout Sharpe / DSR', `${fmtNum(sh.metrics.sharpe, 2)} / ${pct1(sh.dsr)} <small>holdout looked at ${r.holdout_looks}×</small>`],
  ])}
    <p class="hint">Labels pt ${c.pt} · sl ${c.sl} · max ${c.max_bars} bars · vol ${c.vol_span}; weights ${esc(c.weights || 'none')}
      (decay ${c.decay ?? 1}); ${c.folds} folds, embargo
      ${c.embargo}; ${esc(Object.entries(c).filter(([k]) => ML.params.some((p) => p.group === 'model' && p.name === k && p.models.includes(r.model)))
  .map(([k, v]) => `${k} ${v}`).join(' · '))}; band ${c.band}, fee ${c.fee_bps} bps, slippage ${c.slippage_bps} bps.
      ${r.git.commit ? `Code ${r.git.commit.slice(0, 8)}${r.git.dirty ? ' (uncommitted changes)' : ''}` : ''} ·
      ${esc(Object.entries(r.versions).map(([k, v]) => `${k} ${v}`).join(', '))}.</p>
    <div class="register">Model Registry: <input id="ml_reg_name" aria-label="registered model name"
      placeholder="pradolab-${esc(r.data.symbol)}-${esc(r.data.kind)}-${esc(r.model)}" spellcheck="false">
      alias <input id="ml_reg_alias" aria-label="alias" value="champion" spellcheck="false">
      <button type="button" id="ml_register">Register model</button>
      <span>${r.registered ? `registered as ${esc(r.registered)}` : 'not registered'}</span></div>
    <div class="mlgrid">
      <div class="panel"><h3>Learning curve <select id="ml_curve">${r.curves.map((_, k) => `<option value="${k}">${k < r.folds.length ? `fold ${k + 1}` : 'final model'}</option>`).join('')}</select></h3>
        <div id="ml_curve_plot"></div>
        <p class="hint">Log loss after each boosting round on the fit data and on the validation block (the last
          ${ML.valid * 100}% of the training set by time). Training loss keeps falling; validation loss stops improving
          once new trees fit noise. The dashed line is the round early stopping kept.</p></div>
      <div class="panel"><h3>Calibration</h3>${calibrationPlot(r)}
        <p class="hint">Mean predicted P(up) against how often the label was 1, in bins of 0.1 (hover a dot for its
          count). Calibrated predictions sit on the dashed diagonal. On noisy market data they crowd around 0.5.</p></div>
      <div class="panel wide"><h3>Scores per fold</h3>${foldTable(r)}
        <p class="hint">Each test block is predicted by a model that never saw it: training samples overlapping it are
          purged and the next ${c.embargo} bars are embargoed. Skill means log loss below the majority baseline (the
          base rate as a constant) and AUC above 0.5; beating the logistic regression means the trees use more than a
          linear signal. Folds before the last are predicted by models that also trained on later data. The pooled
          out-of-fold AUC of the majority baseline is not exactly 0.5: each fold predicts its own training base rate, so
          it measures how the base rate drifts between blocks.</p></div>
      <div class="panel wide"><h3>Feature importance</h3>${importanceTable(r)}
        <p class="hint">SHAP: mean |contribution| to the log-odds on the test blocks (TreeSHAP, from the library). Gain:
          share of the loss reduction of all splits on the feature (in sample; favours features with many distinct
          values). Permutation: how much the test log loss rises when the feature's column is shuffled; ≤ 0 means the
          model does not need it. Correlated features (ret_1, rsi_14, stoch_20…) share or steal each other's credit.
          All three are averaged over the folds.</p></div>
      <div class="panel"><h3>Confusion matrix (P(up) > 0.5)</h3>${confusionTables(r)}
        <p class="hint">Rows: what happened; columns: what the model said. Accuracy alone misleads when the classes are
          unbalanced: compare it with the majority baseline in the table above.</p></div>
      ${r.cpcv ? `<div class="panel wide"><h3>CPCV · Sharpe after costs on each backtest path${r.cpcv.after_selection
    ? ` · after choosing these settings from ${r.cpcv.selected_from} tried on the same data` : ''}</h3>${cpcvPlot(r.cpcv)}
        <p class="hint">Combinatorial purged CV: the development samples in ${r.cpcv.n_groups} groups, every choice of
          ${r.cpcv.k} tested once (${r.cpcv.splits} splits, each trained on the rest, purged and embargoed). Putting the
          splits back together gives ${r.cpcv.paths.length} complete histories, out of sample for the model fit, instead of
          walk-forward's one.${r.cpcv.after_selection ? ` The settings were chosen on these same samples by a study, so the
          paths are not out of sample of that choice: their Deflated Sharpe counts the ${r.cpcv.selected_from} tries
          (${esc(r.cpcv.paths.map((x) => pct1(x.dsr)).join(', '))}).` : ''}
          A spread that crosses 0 means the one number from a single path could have been luck. Log loss per path:
          ${esc(r.cpcv.paths.map((x) => num(x.logloss)).join(', '))}.</p></div>` : ''}
      <div class="panel"><h3>Out-of-sample equity after costs</h3>${equityPlot(r)}
        <p class="hint">Long when P(up) > ${0.5 + c.band}, short below ${(0.5 - c.band).toFixed(2)}, else flat; filled at
          the next bar's open with fees, slippage${sh.metrics.funding_data ? ' and funding' : ' (no funding data for the range: left out)'}.
          Development uses the out-of-fold predictions, the holdout the final model. Trades: ${sd.metrics.trades} / ${sh.metrics.trades};
          before costs ${fmtPct(sd.metrics.return_before_costs)} / ${fmtPct(sh.metrics.return_before_costs)}. DSR = P(true
          Sharpe > the best of ${r.trials} zero-edge run(s)).</p></div>
    </div>`;
  const drawCurve = () => {
    const cv = r.curves[Number($('ml_curve').value)];
    const x = cv.train.map((_, i) => i + 1);
    $('ml_curve_plot').innerHTML = legend([['train (fit)', 'var(--s1)'], ['validation', 'var(--s2)']])
      + plot({ series: [{ x, y: cv.train, color: 'var(--s1)' }, { x, y: cv.valid, color: 'var(--s2)' }],
        vlines: [[cv.trees, `best: ${cv.trees} trees`]], yFmt: (v) => v.toFixed(4), label: 'learning curve' });
  };
  $('ml_register').disabled = ML.missing.length > 0;
  $('ml_register').addEventListener('click', mlRegister);
  $('ml_curve').value = String(r.curves.length - 1);
  $('ml_curve').addEventListener('change', drawCurve);
  drawCurve();
}

function calibrationPlot(r) {
  const s = (pts, color) => ({ x: pts.map((p) => p.p), y: pts.map((p) => p.freq), color,
    dots: pts.map((p) => [p.p, p.freq, `predicted ${p.p.toFixed(3)}, observed ${p.freq.toFixed(3)}, ${p.n} samples`]) });
  const all = [...r.calibration.oof, ...r.calibration.holdout].flatMap((p) => [p.p, p.freq]);
  const lo = Math.min(...all);
  const hi = Math.max(...all);
  return legend([['out-of-fold', 'var(--s1)'], ['holdout', 'var(--s2)'], ['perfect', 'var(--bench)', true]])
    + plot({ series: [{ x: [lo, hi], y: [lo, hi], color: 'var(--bench)', dash: true, width: 1 },
      s(r.calibration.oof, 'var(--s1)'), s(r.calibration.holdout, 'var(--s2)')],
    square: true, xFmt: (v) => v.toFixed(2), yFmt: (v) => v.toFixed(2), label: 'calibration' });
}

function foldTable(r) {
  const row = (label, sc, extra) => {
    const m = sc.model;
    const cls = m.logloss !== null && sc.majority.logloss !== null ? (m.logloss < sc.majority.logloss ? 'pos' : 'neg') : '';
    return `<tr><td class="l">${label}</td>${extra}<td class="${cls}">${num(m.logloss)}</td><td>${num(sc.logistic.logloss)}</td>
      <td>${num(sc.majority.logloss)}</td><td class="${m.auc > 0.5 ? 'pos' : 'neg'}">${num(m.auc, 3)}</td><td>${num(sc.logistic.auc, 3)}</td>
      <td>${num(m.brier)}</td><td>${num(sc.majority.brier)}</td><td>${pct1(m.accuracy)}</td><td>${pct1(sc.majority.accuracy)}</td></tr>`;
  };
  const n = (v) => v.toLocaleString('en-US');
  return `<div class="tablewrap"><table><thead><tr><th class="l">Test block</th><th>Train</th><th>Test</th><th>Trees</th>
    <th>Log loss</th><th>logistic</th><th>majority</th><th>AUC</th><th>logistic</th><th>Brier</th><th>majority</th>
    <th>Accuracy</th><th>majority</th></tr></thead><tbody>
    ${r.folds.map((f) => row(`fold ${f.fold}`, f.scores, `<td>${n(f.train)}</td><td>${n(f.test)}</td><td>${f.trees}</td>`)).join('')}
    ${row('<b>mean of folds</b> (CV)', r.cv, '<td></td><td></td><td></td>')}
    ${row('pooled out-of-fold', r.oof, `<td></td><td>${n(r.oof.model.n)}</td><td></td>`)}
    ${row('<b>holdout</b> (final model)', r.holdout, `<td>${n(r.final.fit + r.final.valid)}</td><td>${n(r.holdout.model.n)}</td><td>${r.final.trees}</td>`)}
    </tbody></table></div>`;
}

function importanceTable(r) {
  const imp = r.importance;
  const docs = Object.fromEntries(ML.feature_docs || ML.features);
  const top = (a) => Math.max(...a.map((v) => Math.abs(v)), 1e-12);
  const tops = { shap: top(imp.shap), gain: top(imp.gain), permutation: top(imp.permutation) };
  const bar = (k, v, text) => `<td class="bars"><div class="bar" title="${esc(text)}"><i style="width:${Math.max(0, (v / tops[k]) * 100).toFixed(1)}%"></i><span${v < 0 ? ' class="neg"' : ''}>${text}</span></div></td>`;
  const order = r.features.map((_, i) => i).sort((a, b) => imp.shap[b] - imp.shap[a]);
  return `<div class="tablewrap"><table><thead><tr><th class="l">Feature</th><th class="l">SHAP (mean |log-odds|)</th>
    <th class="l">Gain (share)</th><th class="l">Permutation (Δ log loss)</th></tr></thead><tbody>
    ${order.map((i) => `<tr><td class="l" title="${esc(docs[r.features[i]] || '')}">${esc(r.features[i])}</td>
      ${bar('shap', imp.shap[i], imp.shap[i].toFixed(4))}${bar('gain', imp.gain[i], pct1(imp.gain[i]))}
      ${bar('permutation', imp.permutation[i], imp.permutation[i].toFixed(5))}</tr>`).join('')}
    </tbody></table></div>`;
}

function confusionTables(r) {
  const t = (name, m) => {
    const total = m[0][0] + m[0][1] + m[1][0] + m[1][1] || 1;
    const cell = (v, ok) => `<td class="${ok ? 'pos' : ''}">${v.toLocaleString('en-US')}<br><small>${pct1(v / total)}</small></td>`;
    return `<table class="cm"><thead><tr><th>${name}</th><th>said down</th><th>said up</th></tr></thead><tbody>
      <tr><th>went down</th>${cell(m[0][0], true)}${cell(m[0][1])}</tr><tr><th>went up</th>${cell(m[1][0])}${cell(m[1][1], true)}</tr></tbody></table>`;
  };
  return t('out-of-fold', r.confusion.oof) + t('holdout', r.confusion.holdout);
}

function cpcvPlot(c) {
  const sh = c.paths.map((x) => x.sharpe).filter((v) => v !== null).sort((x, y) => x - y);
  const xs = sh.map((_, i) => i + 1);
  const mean = sh.reduce((a, v) => a + v, 0) / Math.max(sh.length, 1);
  return legend([['path Sharpe (sorted)', 'var(--s1)'], ['mean', 'var(--bench)', true]])
    + plot({ series: [{ x: [1, Math.max(sh.length, 2)], y: [mean, mean], color: 'var(--bench)', dash: true, width: 1 },
      { x: xs, y: sh, color: 'var(--s1)', dots: sh.map((v, i) => [i + 1, v, `path ${i + 1}: Sharpe ${v.toFixed(2)}`]) }],
    xFmt: (v) => `#${Math.round(v)}`, yFmt: (v) => v.toFixed(1), label: 'CPCV Sharpe by path' });
}

function equityPlot(r) {
  const seg = (e) => ({ x: e.t, eq: e.equity.map((v) => v / e.equity[0] - 1), bh: e.benchmark.map((v) => v / e.benchmark[0] - 1) });
  const d = seg(r.equity.dev);
  const h = seg(r.equity.holdout);
  const span = d.x[d.x.length - 1] - d.x[0] + h.x[h.x.length - 1] - h.x[0];
  const fmtX = (v) => fmtTime(v, true, false).slice(5, span > 2 * 864e5 ? 10 : 16);
  return legend([['development (out-of-fold)', 'var(--s1)'], ['holdout', 'var(--s2)'], ['buy & hold', 'var(--bench)', true]])
    + plot({ series: [{ x: d.x, y: d.bh, color: 'var(--bench)', dash: true, width: 1 }, { x: h.x, y: h.bh, color: 'var(--bench)', dash: true, width: 1 },
      { x: d.x, y: d.eq, color: 'var(--s1)' }, { x: h.x, y: h.eq, color: 'var(--s2)' }],
    vlines: [[h.x[0], 'holdout']], xFmt: fmtX, yFmt: (v) => `${(v * 100).toFixed(1)}%`, label: 'equity' });
}

// ---------------------------------------------------------------------------------------------------- runs table
function renderRuns() {
  if (!mlRuns.length) {
    $('ml_runs').innerHTML = '<h2>Runs</h2><p class="hint">No runs yet.</p>';
    return;
  }
  const rows = [...mlRuns].reverse().map((r) => {
    const skill = r.cv_logloss !== null && r.cv_logloss_majority !== null && r.cv_logloss < r.cv_logloss_majority;
    return `<tr data-id="${esc(r.id)}" class="${mlShown && mlShown.id === r.id ? 'sel' : ''}">
      <td class="l">${esc(r.name)}${r.status === 'FINISHED' ? '' : ` <small>${esc(r.status.toLowerCase())}</small>`}</td>
      <td class="l">${esc(r.run_type)}</td><td class="l">${esc(r.model || '')}</td><td class="l">${esc(r.experiment)}</td>
      <td class="l">${esc(`${r.symbol || ''} ${r.kind || ''}`)}</td><td>${r.samples === null ? '–' : r.samples.toLocaleString('en-US')}</td>
      <td class="${r.cv_auc > 0.5 ? 'pos' : 'neg'}">${num(r.cv_auc, 3)}</td><td>${num(r.cv_auc_logistic, 3)}</td>
      <td class="${skill ? 'pos' : 'neg'}">${num(r.cv_logloss)}</td><td>${num(r.cv_logloss_majority)}</td>
      <td>${num(r.holdout_auc, 3)}</td><td>${fmtNum(r.dev_sharpe, 2)}</td><td>${pct1(r.dev_dsr)}</td>
      <td>${fmtNum(r.holdout_sharpe, 2)}</td><td>${r.dsr_trials ?? '–'}</td><td>${r.holdout_looks ?? '–'}</td><td>${pct1(r.pbo)}</td>
      <td class="l">${esc(r.registered || '')}</td></tr>`;
  });
  $('ml_runs').innerHTML = `<h2>Runs <small>${mlRuns.length} train and study runs from MLflow · newest first · click one to show it</small></h2>
    <div class="tablewrap"><table><thead><tr><th class="l">Run</th><th class="l">Type</th><th class="l">Model</th>
    <th class="l">Experiment</th><th class="l">Data</th><th>Samples</th><th>CV AUC</th><th>logistic</th><th>CV log loss</th>
    <th>majority</th><th>Holdout AUC</th><th>CV Sharpe</th><th>CV DSR</th><th>Holdout Sharpe</th><th>DSR tries</th>
    <th>Holdout looks</th><th>PBO</th><th class="l">Registered</th></tr></thead>
    <tbody>${rows.join('')}</tbody></table></div>
    <p class="hint">Compare runs on the CV columns (means over the purged folds). Look at the holdout only after choosing;
      picking settings because the holdout looks good turns it into one more validation set. DSR counts every model tried
      on the same data and labels, whatever the experiment is called: train runs and study trials, pruned ones included.
      The holdout's DSR counts every look at it (each train run, each study evaluation). Trials are nested under their
      study: see them in the MLflow UI or the Optuna dashboard.</p>`;
  $('ml_runs').querySelectorAll('tbody tr').forEach((tr) => tr.addEventListener('click', () => showRun(tr.dataset.id)));
}

// ---------------------------------------------------------------------------------------------------- init
try { mlState = { ...mlState, ...(JSON.parse(localStorage.getItem(ML_STORE)) || {}) }; } catch (e) { /* defaults */ }
document.querySelectorAll('.tabs button').forEach((b) => b.addEventListener('click', () => setTab(b.dataset.tab)));
setTab(mlState.tab === 'ml' ? 'ml' : 'bt');
