import {flowLabels, languages, scenarios, steps} from './i18n.js';
import {renderTransfers} from './trace.js';

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const engine = {atlas: 'Jolt Atlas', deepprove: 'DeepProve'};
const state = {lang: localStorage.getItem('proof-locale') === 'pt' ? 'pt' : 'en', catalog: null, run: null,
  tab: 'trace', selected: null, scenario: 'original', error: null, starting: false, clock: 0, poll: null};

function t(key, values = {}) {
  const strings = languages[state.lang];
  return (strings[key] ?? flowLabels[state.lang][key] ?? strings.internalError).replace(/\{(\w+)\}/g, (_, field) => values[field] ?? '—');
}
const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[c]);
const loc = () => state.lang === 'pt' ? 'pt-BR' : 'en';
const number = (value, digits = 0) => value == null ? t('unknown') : new Intl.NumberFormat(loc(), {maximumFractionDigits: digits}).format(value);
const seconds = (value) => value == null ? t('unknown') : `${number(value, 3)} s`;
function bytes(value) {
  if (value == null) return t('unknown');
  const unit = value >= 2**30 ? ['GiB', 2**30] : value >= 2**20 ? ['MiB', 2**20] : value >= 2**10 ? ['KiB', 2**10] : ['B', 1];
  return `${number(value / unit[1], 2)} ${unit[0]}`;
}
const byId = (id) => state.catalog?.profiles.find((profile) => profile.id === id);
const configured = () => state.catalog?.profiles.find((profile) => profile.modelId === $('#model').value && profile.backend === $('#backend').value);
const currentProfile = () => byId(state.run?.profile) || configured();
const label = (profile) => profile ? `${profile.label} / ${engine[profile.backend]}` : '';
const active = () => state.starting || state.run?.status === 'running' || state.run?.attempt?.status === 'running';
const deep = () => currentProfile()?.backend === 'deepprove';
const stageName = (stage) => languages[state.lang].stages[stage];

async function api(path, body) {
  const options = body === undefined ? {} : {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)};
  let response;
  try { response = await fetch(path, options); } catch { throw {message: 'disconnected'}; }
  const data = await response.json();
  if (!response.ok) throw data;
  return data;
}

function staticStrings() {
  document.documentElement.lang = loc();
  document.title = t('brand');
  $$('[data-t]').forEach((element) => { element.textContent = t(element.dataset.t); });
  $$('[data-label]').forEach((element) => element.setAttribute('aria-label', t(element.dataset.label)));
  $$('[data-placeholder]').forEach((element) => { element.placeholder = t(element.dataset.placeholder); });
  $('#tabs').setAttribute('aria-label', t('traceNav'));
  $('#flow').setAttribute('aria-label', t('flowNav'));
  $('#en').setAttribute('aria-pressed', state.lang === 'en');
  $('#pt').setAttribute('aria-pressed', state.lang === 'pt');
  $('#examples').innerHTML = `<span>${t('example')}</span>${languages[state.lang].examples.map((example, n) => `<button type="button" data-example="${n}">${esc(example)}</button>`).join('')}`;
  const names = {prompt: 'promptControl', model: 'modelControl'};
  $('#scenario').innerHTML = scenarios.map((scenario) => `<option value="${scenario}">${t(names[scenario] || scenario)}</option>`).join('');
  $('#scenario').value = state.scenario;
}

function renderModels() {
  if (!state.catalog) return;
  const model = $('#model');
  const previous = model.value;
  const options = [...new Map(state.catalog.profiles.map((p) => [p.modelId, p.label])).entries()];
  model.innerHTML = options.map(([id, name]) => `<option value="${id}">${esc(name)}</option>`).join('');
  if (options.some(([id]) => id === previous)) model.value = previous;
  const budget = $('#budget');
  const selectedBudget = budget.value;
  budget.innerHTML = Array.from({length: state.catalog.maxTokens}, (_, index) => `<option>${index + 1}</option>`).join('');
  budget.value = selectedBudget || '2';
  renderBackends();
}

function renderBackends(preferred = $('#backend').value) {
  if (!state.catalog) return;
  const backends = state.catalog.profiles.filter((profile) => profile.modelId === $('#model').value);
  $('#backend').innerHTML = backends.map((p) => `<option value="${p.backend}">${engine[p.backend]}</option>`).join('');
  if (backends.some((profile) => profile.backend === preferred)) $('#backend').value = preferred;
  renderForm();
}

function renderForm() {
  const profile = configured();
  $('#profile-note').textContent = profile?.ready ? t('profileReady', {parameters: number(profile.parameters), format: t(profile.backend === 'atlas' ? 'atlasFormat' : 'deepFormat')}) : t('setupNeeded');
  $('#run-button').disabled = active() || !profile?.ready;
  $('#verify-button').disabled = active();
  $('#character-count').textContent = `${number($('#prompt').value.length)} / ${number(1024)}`;
}

function tokenizeDisplay(ids, pieces = []) {
  return `<div class="token-list">${ids.map((id, index) => `<span class="token">${pieces[index] === undefined ? '' : `<b>${esc(pieces[index])}</b>`}<code>${id}</code></span>`).join('')}</div>`;
}

function renderOutput() {
  const run = state.run;
  const verified = run?.verification?.status === 'accepted';
  const status = run?.status === 'error' ? 'failed' : verified ? 'verified' : run?.status === 'ready' ? 'ready' : active() ? 'working' : 'pending';
  $('#state-chip').textContent = t(status);
  $('#state-chip').dataset.state = status;
  const output = run?.output;
  $('#output').innerHTML = output ? `<pre class="continuation">${esc(output.text || t('noVisibleText'))}</pre>${tokenizeDisplay(output.ids)}
    ${run.status === 'ready' ? `<button type="button" class="text-button" data-open="verify">${t('verifyTab')} <span aria-hidden="true">↗</span></button>` : ''}` : `<p class="empty-copy">${t('noOutput')}</p>`;
}

const phaseNodes = [
  ['tokenize', 'modelGroup', 'tokensFlow', 'token-icon'], ['operations', 'modelGroup', 'tensorFlow', 'matrix-icon'],
  ['witness', 'proofGroup', 'witnessFlow', 'witness-icon'], ['proof', 'proofGroup', 'proofFlow', 'proof-icon'],
  ['verify', 'verifierGroup', 'checkFlow', 'verify-icon'],
];

function observationEntries(o = {}) {
  return [['graphNodes', number(o.nodes)], ['outputShape', o.shape?.join(' × ')], ['fracBits', o.fractionalBits == null ? null : number(o.fractionalBits)],
    ['vocab', number(o.vocab)], ['commits', o.commitments == null ? null : number(o.commitments)], ['sumchecks', o.sumchecks == null ? null : number(o.sumchecks)],
    ['responseRows', o.responseRows?.join(', ')], ['lastScore', o.lastScore == null ? null : `${number(o.lastScore)} / 16 384`]];
}

function dataList(entries) {
  return `<dl class="data-list">${entries.filter(([, value]) => value != null).map(([key,value]) => `<div><dt>${t(key)}</dt><dd>${esc(value)}</dd></div>`).join('')}</dl>`;
}

function operatorDiagram() {
  return `<div class="diagram-label"><span class="chip" data-state="illustration">${t('abstraction')}</span></div><div class="tensor-flow">
    <div><span class="tile token-icon" aria-hidden="true"></span><b>${t('opEmbed')}</b><code>x → E[x]</code></div>
    <div><span class="tile matrix-icon" aria-hidden="true"></span><b>${t('opAttention')}</b><code>QKᵀ → A · V</code></div>
    <div><span class="tile witness-icon" aria-hidden="true"></span><b>${t('opMlp')}</b><code>x → f(Wx)</code></div>
    <div><span class="tile proof-icon" aria-hidden="true"></span><b>${t('opScores')}</b><code>scores → argmax</code></div>
  </div><p class="caption">${t('operationsCaption')}</p><p>${t('forwardFormula')}</p>`;
}

function renderStages() {
  const run = state.run;
  const events = [...(run?.events || []), ...(run?.verificationEvents || [])];
  const last = events.at(-1);
  const ready = new Set(events.map((event) => event.stage));
  const highlighted = state.selected || last?.stage || 'submit';
  const overview = {
    tokenize: run?.tokenization && t('traceTokenCount', {count: number(run.tokenization.ids.length)}),
    operations: run?.output && t('traceOutputCount', {count: number(run.output.ids.length)}),
    witness: ready.has('witness') && t('traceTraceReady'),
    proof: run?.artifacts && bytes(run.artifacts.proof.bytes),
    verify: ['accepted', 'rejected'].includes(run?.attempt?.status) ?
      t('traceLastAttempt', {status:t(run.attempt.status === 'accepted' ? 'acceptance' : 'rejection')}) : null,
  };
  $('#follow-trace').textContent = t(state.selected ? 'traceFollow' : 'traceFollowing');
  $('#follow-trace').setAttribute('aria-pressed', !state.selected);
  $('#flow').innerHTML = phaseNodes.map(([stage, group, caption, icon]) => {
    const related = stage === 'operations' ? ['forward'] : stage === 'witness' ? ['relation', 'witness'] : stage === 'verify' ? ['verify', 'result'] : [stage];
    const pulse = active() && related.includes(last?.stage);
    return `<button type="button" class="flow-node ${pulse ? 'pulse' : ''} ${related.some((id) => ready.has(id)) ? 'observed' : ''}" data-stage="${stage}" aria-pressed="${highlighted === stage}">
      <span class="tile ${icon}" aria-hidden="true"></span><small>${t(group)}</small><b>${t(caption)}</b>${overview[stage] ? `<samp>${esc(overview[stage])}</samp>` : ''}</button>`;
  }).join('<span class="flow-arrow" aria-hidden="true">→</span>');
  const order = deep() ? ['submit', 'tokenize', 'relation', 'forward', 'operations', 'witness', 'proof', 'decode', 'verify', 'result'] : steps;
  $('#stage-list').innerHTML = order.map((stage, index) => `<li><button type="button" data-stage="${stage}" aria-pressed="${highlighted === stage}">
    <span class="step-number ${ready.has(stage) ? 'observed' : ''} ${active() && stage === last?.stage ? 'pulse' : ''}">${String(index + 1).padStart(2, '0')}</span>
    <span><b>${stageName(stage)}</b>${stage === 'operations' ? `<small>${t('abstraction')}</small>` : ''}</span></button></li>`).join('');
  const keys = {submit:'submitted', tokenize:'tokenizeText', forward: deep() ? 'deepForward' : 'atlasForward', operations: deep() ? 'deepOp' : 'atlasOp', decode:'decodeText',
    relation: deep() ? 'deepRelation' : 'atlasRelation', witness: deep() ? 'deepWitness' : 'atlasWitness', proof: deep() ? 'deepProof' : 'atlasProof', verify:'verifyText', result:'resultText'};
  let sample = '';
  if (highlighted === 'operations') sample = operatorDiagram() + (run?.observations ? dataList(observationEntries(run.observations).slice(0,4)) : '');
  if (highlighted === 'proof' && run?.artifacts) sample = `<button type="button" class="text-button" data-open="proof">${t('proofTab')} ↗</button>`;
  if (highlighted === 'verify' || highlighted === 'result') sample = `<button type="button" class="text-button" data-open="verify">${t('verifyTab')} ↗</button>`;
  const relevant = events.filter((event) => event.stage === highlighted);
  const transfers = renderTransfers(highlighted, run, deep(), events, {t, bytes, esc, stageName, tokens: tokenizeDisplay});
  $('#stage-detail').innerHTML = `<div class="kicker">${t('inspect')}</div><h3 tabindex="-1">${stageName(highlighted)}</h3><p>${t(keys[highlighted])}</p>${transfers}${sample}
    ${relevant.length ? `<ul class="events">${relevant.map((event) => `<li><div><span>${t(event.source)}</span><time>+${seconds(event.seconds)}</time></div><p>${t(event.message)}</p></li>`).join('')}</ul>` : ''}`;
}

function renderProof() {
  const run = state.run;
  if (!run?.artifacts) {
    $('#proof-data').innerHTML = `<div class="empty-block">${t('proofEmpty')}</div>`;
    return;
  }
  const m = run.metrics;
  const v = run.verification;
  const parts = {proof:'proofBytes', io:'ioBytes', key:'keyBytes'};
  const verifyBytes = run.artifacts.key.bytes + run.artifacts.io.bytes + run.artifacts.proof.bytes + m.referenceBytes;
  const metrics = [['params', number(m.parameters)], ['promptTokens', number(m.promptTokens)], ['outputTokens', number(m.outputTokens)], ['inference', seconds(m.inference)],
    ['proofTime', seconds(m.proofTime)], ['totalProve', seconds(m.inferenceAndProof)], ['draft', m.draftWall == null ? null : seconds(m.draftWall)],
    ['prep', seconds(m.prepare)], ['wall', seconds(m.proverWall)], ['verifyTime', seconds(v?.seconds)], ['verifierWall', seconds(v?.wall)],
    ['registration', m.registration == null ? null : seconds(m.registration)], ['registrationRss', m.registrationRss == null ? null : bytes(m.registrationRss)],
    ['proverRss', bytes(m.proverRss)], ['verifierRss', bytes(v?.rss)]];
  const here = `/api/runs/${run.id}`;
  $('#proof-data').innerHTML = `<div class="panel-heading"><h3>${t('artifactsTitle')}</h3><a class="text-button" href="${here}/bundle">${t('download')} ↓</a></div>
    <div class="artifacts">${Object.entries(run.artifacts).map(([part, data]) => `<article><div>${t(parts[part])}</div><strong title="${t('byteCount', {count: number(data.bytes)})}">${bytes(data.bytes)}</strong><p>${t('fingerprint')}</p><code>${esc(data.sha256)}</code></article>`).join('')}</div>
    <div class="inline-download"><a href="${here}/proof">${t('proofFile')} ↓</a><a href="${here}/io">${t('ioFile')} ↓</a></div>
    <p class="caption">${t('proofPreview')}</p><pre class="hex">${esc(run.proofPreview)}</pre>
    <h3>${t('referenceTitle')}</h3>${dataList([['modelRevision', run.reference.modelRevision], ['proverRevision', run.reference.engineRevision], ['numericProfile', t(deep() ? 'deepFormat' : 'atlasFormat')], ['tokenizerDigest', run.reference.tokenizerSha256],
      ['referenceBytes', m.referenceBytes ? bytes(m.referenceBytes) : null], ['verifyTotalBytes', bytes(verifyBytes)], ...observationEntries(run.observations)])}
    ${deep() ? `<p class="caption">${t('testContext')}</p>` : ''}
    <details class="reference-files"><summary>${t('profileFiles')}</summary><dl class="data-list">${Object.entries(run.reference.files).map(([path, digest]) => `<div><dt>${esc(path)}</dt><dd>${esc(digest)}</dd></div>`).join('')}</dl></details>
    <h3>${t('timing')}</h3>${dataList(metrics)}<p class="caption">${t('costNote')}</p>`;
}

const editable = new Set(['prompt', 'answer', 'tokens', 'model']);
function scenarioFields(reset) {
  const type = state.scenario;
  const run = state.run;
  const show = editable.has(type);
  $('#value-label').hidden = !show;
  $('#value-label').textContent = t('editedValue');
  $('#claim-value').hidden = !show;
  $('#claim-value').required = show && type !== 'answer';
  $('#verify-hint').textContent = languages[state.lang].hints[type];
  if (reset && run?.claim) {
    const ids = run.claim.tokenIds.slice();
    ids[ids.length - 1] = (ids.at(-1) + 1) % (run.observations?.vocab || 50257);
    const changed = {prompt: languages[state.lang].examples.find((example) => example !== run.prompt),
      answer: run.claim.text + '!', tokens: ids.join(', '), model: `${run.reference.modelRevision[0] === '0' ? '1' : '0'}${run.reference.modelRevision.slice(1)}`};
    $('#claim-value').value = changed[type] || '';
  }
}

function renderVerification() {
  const run = state.run;
  const available = run?.status === 'ready';
  $('#verify-form').hidden = !available;
  $('#verify-empty').hidden = available;
  scenarioFields(false);
  const result = run?.attempt;
  if (!result) { $('#verdict').innerHTML = ''; return; }
  const status = {accepted: 'acceptance', rejected: 'rejection', error: 'verificationError', running: 'verifyRunning'};
  const crypto = {passed: 'passed', failed: 'failedCrypto', notRun: 'notRun'};
  $('#verdict').innerHTML = `<article class="verdict ${result.status}"><h3>${t(status[result.status])}</h3>
    ${result.reason ? `<p>${t(result.reason, result)}</p>` : ''}
    ${result.crypto ? dataList([['cryptoLabel', t(crypto[result.crypto])], ['verifyTime', result.seconds == null ? null : seconds(result.seconds)],
      ['verifierWall', result.wall == null ? null : seconds(result.wall)], ['verifierRss', result.rss == null ? null : bytes(result.rss)]]) : ''}</article>`;
}

function renderComparison() {
  const runs = state.catalog?.history || [];
  if (!runs.length) { $('#compare-content').innerHTML = `<p class="empty-copy">${t('compareEmpty')}</p>`; return; }
  const groups = Map.groupBy(runs.toReversed(), (run) => JSON.stringify([run.prompt,run.budget]));
  const headers = ['backend', 'outputTokens', 'totalProve', 'verifyTime', 'proofBytes', 'ioBytes', 'keyBytes', 'proverRss', 'verifyTab'];
  $('#compare-content').innerHTML = [...groups.values()].map((group) => {
    const max = Math.max(...group.map((run) => run.metrics.inferenceAndProof));
    const rows = group.map((run) => {
      const profile = byId(run.profile);
      const total = run.metrics.inferenceAndProof;
      return `<tr><th scope="row"><button type="button" class="text-button" data-load="${run.id}">${esc(label(profile))}</button></th><td>${number(run.metrics.outputTokens)}</td>
        <td>${seconds(total)} <meter min="0" max="${max}" value="${total}" aria-label="${t('totalProve')}"></meter></td><td>${seconds(run.verification.seconds)}</td>
        <td>${bytes(run.artifacts.proof.bytes)}</td><td>${bytes(run.artifacts.io.bytes)}</td><td>${bytes(run.artifacts.key.bytes)}</td><td>${bytes(run.metrics.proverRss)}</td>
        <td>${t(run.verification.status === 'accepted' ? 'acceptance' : 'rejection')}</td></tr>`;
    });
    return `<div class="comparison-group"><h3><code>${esc(group[0].prompt)}</code> <small>${t('budgetLabel', group[0])}</small></h3><div class="table-scroll"><table><thead><tr>${headers.map((key) => `<th scope="col">${t(key)}</th>`).join('')}</tr></thead><tbody>${rows.join('')}</tbody></table></div></div>`;
  }).join('');
}

function render() {
  const focus = document.activeElement;
  const selector = focus?.dataset.stage ? `[data-stage="${focus.dataset.stage}"]` : focus?.matches('#stage-detail h3') ? 'h3' : null;
  const container = focus?.closest('#flow, #stage-list, .transfer-card, #stage-detail');
  const transferId = container?.dataset.artifact;
  const transferDirection = container?.closest('[data-direction]')?.dataset.direction;
  const error = state.error || state.run?.error;
  $('#banner').hidden = !error;
  $('#banner').textContent = error ? t(error.message, error) : '';
  const profile = currentProfile();
  $('#run-line').textContent = state.run ? t('executionFor', {profile: label(profile), budget: state.run.budget}) : t('executionIdle');
  $('#coverage').textContent = t(deep() ? 'deepCoverage' : 'atlasCoverage');
  for (const button of $$('[data-tab]')) {
    const selected = state.tab === button.dataset.tab;
    button.setAttribute('aria-pressed', selected);
    $(`#${button.dataset.tab}-panel`).hidden = !selected;
  }
  renderForm();
  renderOutput();
  renderStages();
  renderProof();
  renderVerification();
  renderComparison();
  if (selector && container) {
    const target = transferId ? $(`[data-direction="${transferDirection}"] [data-artifact="${transferId}"]`) : container;
    target?.querySelector(selector)?.focus({preventScroll:true});
  }
}

let lastRunData;
async function loadRun(id) {
  if (state.poll) clearTimeout(state.poll);
  const run = await api(`/api/runs/${id}`);
  const previous = state.run;
  const serialized = JSON.stringify(run);
  state.run = run;
  sessionStorage.setItem('proof-run', id);
  if (previous?.id !== run.id || (!previous?.claim && run.claim)) scenarioFields(true);
  if (previous?.id !== run.id || (previous?.attempt?.status !== 'running' && run.attempt?.status === 'running')) {
    const started = run.attempt?.startedAt ?? run.startedAt;
    state.clock = started ? started * 1000 : Date.now();
  }
  if (serialized !== lastRunData) {
    lastRunData = serialized;
    if (run.verification && previous?.verification?.status !== run.verification.status) state.catalog = await api('/api/catalog');
    render();
  }
  if (active()) state.poll = setTimeout(() => loadRun(id).catch(showError), 700);
}

function showError(error) {
  state.error = error;
  state.starting = false;
  render();
}

function switchTab(tab) {
  state.tab = tab;
  render();
}

$('#run-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  state.error = null;
  state.selected = null;
  state.scenario = 'original';
  $('#scenario').value = 'original';
  state.starting = true;
  switchTab('trace');
  try {
    const data = await api('/api/runs', {profile: configured().id, prompt: $('#prompt').value, budget: Number($('#budget').value)});
    state.starting = false;
    await loadRun(data.id);
  } catch (error) { showError(error); }
});

$('#verify-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  state.error = null;
  state.starting = true;
  state.clock = Date.now();
  render();
  try {
    const id = state.run.id;
    await api(`/api/runs/${id}/verify`, {scenario: state.scenario, value: $('#claim-value').value});
    state.starting = false;
    await loadRun(id);
  } catch (error) { showError(error); }
});

$('#scenario').addEventListener('change', (event) => { state.scenario = event.target.value; scenarioFields(true); });
$('#model').addEventListener('change', () => { renderBackends(); render(); });
$('#backend').addEventListener('change', render);
$('#prompt').addEventListener('input', renderForm);
for (const lang of ['en', 'pt']) $(`#${lang}`).addEventListener('click', () => {
  state.lang = lang;
  localStorage.setItem('proof-locale', lang);
  staticStrings();
  render();
});

document.addEventListener('click', (event) => {
  const button = event.target.closest('button');
  if (!button) return;
  const {example, tab, stage, open, load} = button.dataset;
  if (example !== undefined) { $('#prompt').value = languages[state.lang].examples[Number(example)]; renderForm(); $('#prompt').focus(); }
  if (tab || open) switchTab(tab || open);
  if (button.id === 'follow-trace') { state.selected = null; renderStages(); }
  if (stage) {
    const container = button.closest('#flow, #stage-list');
    state.selected = stage;
    renderStages();
    if ('transfer' in button.dataset || matchMedia('(max-width: 600px)').matches) {
      $('#stage-detail h3').focus({preventScroll: true});
      $('#stage-detail').scrollIntoView({block: 'nearest'});
    } else {
      container?.querySelector(`[data-stage="${stage}"]`)?.focus({preventScroll:true});
    }
  }
  if (load) {
    if (active()) { showError({message: 'busy'}); return; }
    state.selected = null;
    state.error = null;
    state.scenario = 'original';
    $('#scenario').value = 'original';
    loadRun(load).then(() => {
      switchTab('proof');
      $('#inspector-title').scrollIntoView({block:'center'});
    }).catch(showError);
  }
});

setInterval(() => {
  $('#clock').textContent = active() && state.clock ? t('elapsed', {seconds: number((Date.now() - state.clock) / 1000)}) : '';
}, 500);

staticStrings();
render();
try {
  state.catalog = await api('/api/catalog');
  renderModels();
  render();
  const latest = sessionStorage.getItem('proof-run') || state.catalog.latest;
  if (latest) await loadRun(latest);
} catch (error) { showError(error); }
