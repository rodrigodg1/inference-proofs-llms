"""Connect the registered model, native prover and independent verifier."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

from native import DemoError, NativeError, native
from settings import ADAPTERS, MAX_NEW_TOKENS, MAX_POSITIONS, RUNTIME

if not (ADAPTERS / 'model_profiles.py').is_file():
    sys.exit('Install the pinned adapters with python3 setup.py first.')
sys.path.insert(0, str(ADAPTERS))
import example as upstream
from model_profiles import DEEP_BINARY, DEEP_REVISION, Installation

PROFILES = {
    'gpt2-atlas': ('gpt2', 'atlas', 'GPT-2', 124439808),
    'gpt2-deepprove': ('gpt2', 'deepprove', 'GPT-2', 124439808),
    'qwen3-atlas': ('qwen3', 'atlas', 'Qwen3-0.6B-Base', 596049920),
}
ARTIFACT_LIMITS = {'proof.bin': 64 * 2**20, 'io.bin': 192 * 2**20}
ATLAS_SOURCES = ['inference.rs', 'proof_progress.rs', 'Cargo.toml', 'Cargo.lock']
DEEP_SOURCES = ['deepprove.rs', 'DeepProve.Cargo.lock', 'setup_deepprove.py']


def no_event(*_args):
    pass


def profile(profile_id):
    if not isinstance(profile_id, str) or profile_id not in PROFILES:
        raise DemoError('badProfile')
    model, backend, _, _ = PROFILES[profile_id]
    return Installation(RUNTIME, model), backend


def profiles():
    options = []
    for identifier, (model, backend, label, parameters) in PROFILES.items():
        install, _ = profile(identifier)
        files = [install.binary, *(install.model / name for name in install.profile.files)]
        if backend == 'deepprove':
            files += [RUNTIME / 'deepprove' / DEEP_BINARY, *(install.deep_source / name for name in install.deep_digests)]
        options.append({'id': identifier, 'modelId': model, 'backend': backend, 'label': label,
                        'parameters': parameters, 'ready': all(p.is_file() for p in files)})
    return options


def local_profile(profile_id, *, proving=False):
    install, backend = profile(profile_id)
    try:
        engines = [(install.root, install.binary, 'sources', ATLAS_SOURCES)]
        if backend == 'deepprove':
            if proving:
                upstream.check_backend(install, backend)
            directory = RUNTIME / 'deepprove'
            engines.append((directory, directory / DEEP_BINARY, 'inputs', DEEP_SOURCES))
        for directory, binary, field, sources in engines:
            stamp = json.loads((directory / 'build.json').read_text())
            expected = {field: {name: upstream.sha256(ADAPTERS / name) for name in sources},
                        'binary': upstream.sha256(binary)}
            if stamp != expected:
                raise DemoError('installationError')
        files = install.profile.files
        if backend == 'deepprove':
            files = {'tokenizer.json': files['tokenizer.json']}
        upstream.check_files(install.model, files)
    except (OSError, ValueError) as error:
        raise DemoError('installationError') from error
    return install, backend


def check_request(prompt, budget):
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 1024:
        raise DemoError('badPrompt')
    try:
        prompt.encode('utf-8')
    except UnicodeError as error:
        raise DemoError('badPrompt') from error
    if type(budget) is not int or not 1 <= budget <= MAX_NEW_TOKENS:
        raise DemoError('badBudget')


def encode(install, prompt, budget, log):
    check_request(prompt, budget)
    tokens, _, _ = native([install.binary, 'encode', install.model], prompt, no_event, log)
    count = len(tokens['ids'])
    if not count or count + budget - 1 > MAX_POSITIONS:
        raise DemoError('contextLimit', tokens=count, positions=MAX_POSITIONS)
    return tokens


def decode(install, ids, log):
    result, _, _ = native([install.binary, 'decode', install.model], json.dumps(ids), no_event, log)
    return result['text']


def validate_ids(ids, budget, eos):
    if not isinstance(ids, list) or not 1 <= len(ids) <= budget:
        raise DemoError('badTokens')
    if any(type(i) is not int or not 0 <= i < 2**32 for i in ids):
        raise DemoError('badTokens')
    if eos in ids[:-1] or (len(ids) < budget and ids[-1] != eos):
        raise DemoError('badTokens')


def registry_key(install, backend, log, event, register=False):
    # The verifier selects its key before it reads the proof bundle.
    directory = (install.directory if backend == 'atlas' else RUNTIME / 'deepprove') / 'keys'
    final = directory / (f'context-{MAX_POSITIONS}.vk' if backend == 'atlas' else install.deep_key_name)
    key = final if backend == 'atlas' else final / 'verifier.vk'
    if key.is_file():
        return key, None
    if not register:
        raise DemoError('missingKey')
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    event('relation', 'registerKey', 'app')
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp) / 'registered'
        if backend == 'deepprove':
            stage.mkdir()
        command = upstream.proof_command(install, backend, 'register', [0] * MAX_POSITIONS, stage)
        _, usage, _ = native(command, '[]', event, log)
        stage.rename(final)
    return key, usage


def reference(install, backend):
    return {
        'model': install.profile.repository,
        'modelRevision': install.profile.revision,
        'engineRevision': upstream.ATLAS if backend == 'atlas' else DEEP_REVISION,
        'files': install.profile.files if backend == 'atlas' else install.deep_digests,
        'tokenizerSha256': install.profile.files['tokenizer.json'],
    }


def check_artifacts(directory):
    for name, limit in ARTIFACT_LIMITS.items():
        path = directory / name
        if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= limit:
            raise DemoError('invalidArtifact')


def generate(directory, profile_id, prompt, budget, event, update):
    log = directory / 'native.log'
    event('submit', 'requestReceived', 'app')
    install, backend = local_profile(profile_id, proving=True)
    encoded = encode(install, prompt, budget, log)
    prefix, eos = encoded['ids'], encoded['eos']
    update(tokenization=encoded)
    event('tokenize', 'tokenized', 'native')
    key, setup = registry_key(install, backend, log, event, register=True)
    expected = reference(install, backend)
    update(reference=expected)
    evidence = directory / 'evidence'
    draft_usage = None
    if backend == 'atlas':
        event('forward', 'draftStarted', 'app')
        result, draft_usage, _ = native([install.binary, 'draft-response', install.model, budget],
                                        json.dumps(prefix), event, log)
        ids = result['tokenIds']
        validate_ids(ids, budget, eos)
        answer = decode(install, ids, log)
        update(output={'ids': ids, 'text': answer, 'eos': eos})
        event('decode', 'decoded', 'native')
        transcript = prefix + ids[:-1]
        command = upstream.proof_command(install, backend, 'prove', [0] * MAX_POSITIONS, evidence)
    else:
        evidence.mkdir(mode=0o700)
        transcript = prefix
        command = [RUNTIME / 'deepprove' / DEEP_BINARY, 'prove-response', key.parent / 'prover.pk.zst', evidence, budget]
    event('relation', 'proofInputs', 'app')
    timings, usage, observations = native(command, json.dumps(transcript), event, log,
                                          publish=lambda observed: update(observations=observed))
    if backend == 'deepprove':
        ids = timings['tokenIds']
        validate_ids(ids, budget, eos)
        answer = decode(install, ids, log)
        update(output={'ids': ids, 'text': answer, 'eos': eos})
        event('decode', 'decoded', 'native')
    check_artifacts(evidence)
    claim = {'schema': 1, 'profile': profile_id, 'prompt': prompt, 'budget': budget,
             'reference': expected, 'keySha256': upstream.sha256(key), 'tokenIds': ids, 'text': answer}
    (directory / 'claim.json').write_text(json.dumps(claim, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    public = [evidence / 'proof.bin', evidence / 'io.bin', key]
    artifacts = {label: {'bytes': path.stat().st_size, 'sha256': upstream.sha256(path)}
                 for label, path in zip(('proof', 'io', 'key'), public)}
    with public[0].open('rb') as file:
        preview = file.read(64).hex(' ')
    trace = observations.pop('traceSeconds', {})
    proof_total = timings.get('proveSeconds')
    traced = None
    if 'traceForward' in trace and 'traceCommit' in trace:
        traced = round(trace['traceCommit'] - trace['traceForward'], 1)
    if backend == 'atlas':
        observations['lastScore'] = timings['score']
    observations['responseRows'] = list(range(len(prefix) - 1, len(prefix) - 1 + len(ids)))
    files = install.profile.files if backend == 'atlas' else ('tokenizer.json',)
    update(claim=claim, observations=observations, artifacts=artifacts, proofPreview=preview,
           metrics={'parameters': PROFILES[profile_id][3], 'promptTokens': len(prefix), 'outputTokens': len(ids),
                    'proverWall': usage['wallSeconds'], 'proverRss': usage['rssBytes'],
                    'inference': traced if backend == 'atlas' else timings['inferenceSeconds'],
                    'draftWall': draft_usage['wallSeconds'] if draft_usage else None,
                    'proofTime': (max(0, proof_total - traced) if traced is not None else None)
                        if backend == 'atlas' else timings['proofOnlySeconds'],
                    'inferenceAndProof': proof_total if backend == 'atlas' else timings['inferenceSeconds'] + timings['proofOnlySeconds'],
                    'prepare': timings['prepareSeconds'], 'registration': setup['wallSeconds'] if setup else None,
                    'registrationRss': setup['rssBytes'] if setup else None,
                    'referenceBytes': sum((install.model / name).stat().st_size for name in files)})
    event('proof', 'serialized', 'app')


def rejected(reason, crypto='notRun', **facts):
    return {'status': 'rejected', 'reason': reason, 'crypto': crypto, **facts}


def verify(directory, profile_id, prompt, budget, claim, scenario='original', event=no_event, trusted_key=None, report_inputs=None):
    log = directory / 'verifier.log'
    if not isinstance(claim, dict) or claim.get('schema') != 1:
        raise DemoError('invalidArtifact')
    install, backend = local_profile(profile_id)
    encoded = encode(install, prompt, budget, log)
    prefix, eos = encoded['ids'], encoded['eos']
    ids = claim['tokenIds']
    validate_ids(ids, budget, eos)
    registered = reference(install, backend)
    key = trusted_key
    if key is None:
        key, _ = registry_key(install, backend, log, event)
    evidence = directory / 'evidence'
    check_artifacts(evidence)
    if claim.get('keySha256') != upstream.sha256(key):
        return rejected('keyMismatch')
    event('verify', 'verifyStarted', 'app')
    # Atlas authenticates the prefix and public score tensor. DeepProve authenticates public token output.
    transcript = prefix + ids[:-1]
    mutates_binary = scenario in {'proof', 'key'}
    with tempfile.TemporaryDirectory(dir=directory) if mutates_binary else nullcontext() as temp:
        if scenario == 'proof':
            source = evidence
            evidence = Path(temp)
            shutil.copyfile(source / 'io.bin', evidence / 'io.bin')
            target = evidence / 'proof.bin'
            shutil.copyfile(source / 'proof.bin', target)
            with target.open('r+b') as f:
                f.seek(-1, os.SEEK_END)
                byte = f.read(1)[0]
                f.seek(-1, os.SEEK_END)
                f.write(bytes([byte ^ 1]))
        if scenario == 'key':
            target = Path(temp) / 'modified.vk'
            shutil.copyfile(key, target)
            with target.open('r+b') as f:
                f.truncate(target.stat().st_size // 2)
            key = target
        if report_inputs is not None:
            report_inputs({
                'prompt': prompt, 'promptIds': prefix, 'transcript': transcript,
                'tokenIds': ids, 'text': claim['text'],
                'claimedRevision': claim.get('reference', {}).get('modelRevision'),
                'registeredRevision': registered['modelRevision'],
                'artifacts': {
                    'proof': (evidence / 'proof.bin').stat().st_size,
                    'io': (evidence / 'io.bin').stat().st_size,
                    'key': key.stat().st_size,
                },
                'changedArtifact': scenario if mutates_binary else None,
            })
        if backend == 'atlas':
            command = [install.binary, 'verify-response', install.model, MAX_POSITIONS, evidence, key]
        else:
            command = [RUNTIME / 'deepprove' / DEEP_BINARY, 'verify-response', key, evidence]
        try:
            result, usage, _ = native(command, json.dumps(transcript), event, log)
        except NativeError as error:
            if error.code != 'nativeFailure':
                raise
            diagnostic = error.diagnostic.lower()
            if any(term in diagnostic for term in ('input tensor', 'public input differs', 'unexpected public input', 'expected prefix', 'proof inputs differ')):
                return rejected('inputMismatch', wall=error.usage['wallSeconds'], rss=error.usage['rssBytes'])
            if scenario == 'key':
                return rejected('modifiedKey', 'failed', wall=error.usage['wallSeconds'], rss=error.usage['rssBytes'])
            if scenario == 'proof' or 'rejected the proof' in diagnostic or 'verif' in diagnostic:
                return rejected('nativeRejected', 'failed', wall=error.usage['wallSeconds'], rss=error.usage['rssBytes'])
            raise
    facts = {'crypto': 'passed', 'seconds': result['verifySeconds'], 'wall': usage['wallSeconds'], 'rss': usage['rssBytes']}
    winners = result['rowWinners'][len(prefix) - 1:]
    if winners != ids:
        return rejected('tokenMismatch', **facts, authenticated=winners)
    if claim['text'] != decode(install, winners, log):
        return rejected('textMismatch', **facts, authenticated=winners)
    if claim.get('profile') != profile_id or claim.get('reference') != registered:
        return rejected('modelMismatch', **facts)
    if claim.get('prompt') != prompt or claim.get('budget') != budget:
        return rejected('requestMismatch', **facts)
    if mutates_binary:
        # Some encodings can admit byte variants. Acceptance follows the native verifier.
        return {'status': 'accepted', 'reason': 'variantAccepted', **facts}
    return {'status': 'accepted', 'reason': 'accepted', **facts}


def load_claim(directory):
    with (directory / 'claim.json').open('rb') as file:
        data = file.read(65537)
    if len(data) > 65536:
        raise DemoError('invalidArtifact')
    return json.loads(data)


def attempt(directory, profile_id, prompt, budget, scenario, value, event, report_inputs=None):
    claim = load_claim(directory)
    if scenario == 'prompt':
        if value == prompt:
            raise DemoError('sameValue')
        prompt = value
    elif scenario == 'answer':
        if not isinstance(value, str) or len(value) > 2048:
            raise DemoError('badAnswer')
        if claim['text'] == value:
            raise DemoError('sameValue')
        claim['text'] = value
    elif scenario == 'tokens':
        if not isinstance(value, str) or not re.fullmatch(r'\s*\d{1,10}(?:[\s,]+\d{1,10})*\s*', value):
            raise DemoError('badTokens')
        tokens = [int(number) for number in re.findall(r'\d+', value)]
        if tokens == claim['tokenIds']:
            raise DemoError('sameValue')
        claim['tokenIds'] = tokens
    elif scenario == 'model':
        if not isinstance(value, str) or not re.fullmatch(r'[a-f0-9]{40}', value):
            raise DemoError('badRevision')
        if claim['reference']['modelRevision'] == value:
            raise DemoError('sameValue')
        claim['reference']['modelRevision'] = value
    return verify(directory, profile_id, prompt, budget, claim, scenario, event, report_inputs=report_inputs)
