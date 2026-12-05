// The same artifact appears on both sides of every connection.
function artifacts(run, events, t, formatBytes) {
  const promptIds = run?.tokenization?.ids;
  const outputIds = run?.output?.ids;
  const tensors = run?.observations?.inputs;
  const inputIds = tensors?.input_ids;
  const parts = inputIds && promptIds && outputIds ? [
    ['tracePromptIds', inputIds.slice(0, promptIds.length)],
    ['traceGeneratedPrefix', inputIds.slice(promptIds.length, promptIds.length + outputIds.length - 1)],
    ['tracePaddingIds', inputIds.slice(promptIds.length + outputIds.length - 1)],
  ].filter(([, ids]) => ids.length) : null;
  const attempt = run?.attempt;
  const input = run?.verificationInputs;
  const original = attempt?.scenario === 'original';
  const recorded = (file) => {
    const bytes = run?.artifacts?.[file]?.bytes;
    return bytes == null ? null : formatBytes(bytes);
  };
  const witnessReady = events.some(({message}) => message === 'traceCommit' || message === 'traceHandoff');
  const verdict = {accepted: 'acceptance', rejected: 'rejection', error: 'verificationError'}[attempt?.status];
  const verifiedIds = attempt?.authenticated ?? (attempt?.status === 'accepted' ? (input?.tokenIds ?? outputIds) : null);
  return {
    prompt:     {label:'tracePrompt', tone:'prompt', text:run?.prompt},
    promptIds:  {label:'tracePromptIds', tone:'tokens', ids:promptIds, pieces:run?.tokenization?.pieces},
    generated:  {label:'traceGeneratedIds', tone:'tokens', ids:outputIds},
    prefix:     {label:'traceGeneratedPrefix', tone:'tokens', ids:outputIds?.slice(0, -1), note:'traceExcludesFinal'},
    text:       {label:'traceText', tone:'prompt', text:run?.output?.text},
    driver:     {label:'traceDriverInput', tone:'tokens', ids:promptIds, note:'traceDriverBudget', fields:{budget:run?.budget}},
    graph:      {label:'traceGraphInput', tone:'tokens', ids:inputIds, parts, detail:tensors},
    internal:   {label:'traceIntermediate', tone:'internal', text:witnessReady ? t('traceInternalTransfer') : null},
    proof:      {label:'traceProofFile', tone:'proof', text:recorded('proof'), detail:run?.artifacts?.proof?.sha256},
    io:         {label:'tracePublicIo', tone:'proof', text:recorded('io'), detail:run?.artifacts?.io?.sha256},
    key:        {label:'traceLocalKey', tone:'proof', text:recorded('key'), detail:run?.artifacts?.key?.sha256, note:'traceKeySource'},
    claim:      {label:'traceClaimIds', tone:'tokens', ids:outputIds},
    verdict:    {label:'traceVerdict', tone:'result', text:verdict ? t(verdict) : null, ids:verifiedIds},
    expected:   {label:'traceExpectedPrompt', tone:'prompt', text:input?.prompt ?? (original ? run?.prompt : null)},
    expectedIds:{label:'traceExpectedIds', tone:'tokens', ids:input?.promptIds ?? (original ? promptIds : null)},
    checked:    {label:'traceCheckedPrefix', tone:'tokens', ids:input?.transcript, note:'traceExcludesFinal'},
    checkedIds: {label:'traceClaimIds', tone:'tokens', ids:input?.tokenIds ?? (original ? outputIds : null)},
    checkedText:{label:'traceText', tone:'prompt', text:input?.text ?? (original ? run?.output?.text : null)},
    revision:   {label:'traceClaimedRevision', tone:'proof', text:input?.claimedRevision},
    registered: {label:'traceRegisteredRevision', tone:'proof', text:input?.registeredRevision},
    copy:       {label:'traceModifiedFile', tone:'proof', text:input?.changedArtifact ?
                  `${input.changedArtifact === 'key' ? t('traceLocalKey') : 'proof.bin'} · ${formatBytes(input.artifacts[input.changedArtifact])}` : null},
  };
}

function connections(deep) {
  const common = [
    ['submit', 'tokenize', 'prompt'], ['submit', 'verify', 'prompt'],
    ['tokenize', 'relation', 'promptIds'], ['decode', 'verify', 'text'],
    ['proof', 'verify', 'proof'],
    ['proof', 'verify', 'io'], ['verify', 'result', 'verdict'],
  ];
  if (deep) return [...common,
    ['relation', 'forward', 'driver'], ['forward', 'witness', 'internal'],
    ['witness', 'proof', 'internal'], ['proof', 'decode', 'generated'], ['proof', 'verify', 'claim'],
  ];
  return [...common,
    ['tokenize', 'forward', 'promptIds'], ['forward', 'decode', 'generated'],
    ['forward', 'relation', 'prefix'], ['relation', 'witness', 'graph'],
    ['witness', 'proof', 'internal'], ['forward', 'verify', 'claim'],
  ];
}

export function renderTransfers(stage, run, deep, events, {t, bytes, esc, stageName, tokens}) {
  const items = artifacts(run, events, t, bytes);
  const graph = connections(deep);
  const examined = stage === 'operations' ? 'forward' : stage;
  const snapshot = run?.verificationInputs;
  const scenario = run?.attempt?.scenario;
  // A modified scenario receives its own values at the verifier. Keep the originals on the producing stages.
  const edits = {prompt:['prompt', 'expected'], tokens:['claim', 'checkedIds'], answer:['text', 'checkedText']};

  function cards(outgoing) {
    const groups = new Map();
    for (const [from, to, id] of graph) {
      if ((outgoing ? from : to) !== examined) continue;
      const peer = outgoing ? to : from;
      const edited = !outgoing && stage === 'verify' && edits[scenario]?.[0] === id;
      const copy = !outgoing && stage === 'verify' && snapshot?.changedArtifact === id;
      const inputId = copy ? 'copy' : edited ? edits[scenario][1] : id;
      const peers = groups.get(inputId) || [];
      if (!edited) peers.push(peer);
      groups.set(inputId, peers);
    }
    if (!outgoing && stage === 'submit') groups.set('prompt', []);
    if (outgoing && stage === 'result') groups.set('verdict', []);
    if (!outgoing && stage === 'verify') {
      groups.set(snapshot?.changedArtifact === 'key' ? 'copy' : 'key', []);
      if (snapshot) {
        groups.set('expectedIds', []);
        groups.set('checked', []);
      }
      if (scenario === 'model') {
        groups.set('revision', []);
        groups.set('registered', []);
      }
    }
    return [...groups.entries()].map(([id, peers]) => {
      const {label, tone, text, ids, pieces, detail, note, fields, parts} = items[id];
      const visible = text != null || ids != null;
      const grouped = parts && `<samp>input_ids</samp>` + parts.map(([name, values]) => `<div class="tensor-part" data-part="${name}"><span>${t(name)}</span>${tokens(values)}</div>`).join('');
      const contents = [grouped || (ids && (ids.length ? tokens(ids, pieces) : `<p>${t('traceEmptyIds')}</p>`)),
        text != null && `<samp>${esc(text || t('traceEmptyText'))}</samp>`].filter(Boolean).join('');
      const additional = detail && (typeof detail === 'string' ? `<samp class="flow-hash" title="${esc(detail)}">${esc(detail.slice(0, 12))}…</samp>` :
        Object.entries(detail).filter(([name]) => name !== 'input_ids').map(([name, values]) => `<samp>${esc(name)} [${esc(values.join(', '))}]</samp>`).join(''));
      const links = peers.map((peer) => `<button type="button" data-stage="${peer}" data-transfer aria-label="${esc(t(outgoing ? 'traceGoesTo' : 'traceComesFrom', {stage:stageName(peer)}))}">${outgoing ? '↗' : '↖'} ${esc(stageName(peer))}</button>`).join('');
      return `<article class="transfer-card" data-artifact="${id}" data-tone="${tone}" data-available="${visible}"><h4>${t(label)}</h4>
        ${contents || `<p class="transfer-pending">${t(['ready','error'].includes(run?.status) && run?.attempt?.status !== 'running' ? 'traceNotRecorded' : 'tracePending')}</p>`}${additional || ''}
        ${note && visible ? `<p class="transfer-note">${t(note, fields)}</p>` : ''}
        ${links ? `<div class="transfer-links">${links}</div>` : ''}</article>`;
    }).join('');
  }

  return `<section class="transfers" aria-label="${t('traceTransfers')}">
    ${stage === 'operations' ? `<p class="transfer-context">${t('traceOperatesOn')}</p>` : ''}
    <div class="transfer-grid">
      <section class="transfer-side" data-direction="input"><h4>${t('traceInput')}</h4>${cards(false)}</section>
      <div class="transfer-arrow" aria-hidden="true"><span>→</span></div>
      <section class="transfer-side" data-direction="output"><h4>${t('traceOutput')}</h4>${cards(true)}</section>
    </div>
  </section>`;
}
