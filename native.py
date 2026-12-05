"""Run one isolated native worker and report events and measured resource use."""
import json
from copy import deepcopy
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time

from settings import NATIVE_DEADLINE, NATIVE_THREADS, RSS_LIMIT


class DemoError(Exception):
    def __init__(self, code, **details):
        super().__init__(code)
        self.code = code
        self.details = details


class NativeError(DemoError):
    def __init__(self, code, diagnostic, usage):
        super().__init__(code)
        self.diagnostic = diagnostic
        self.usage = usage


# These events come from the pinned Rust adapters. Each pattern uses the literal trace description.
TRACE = (
    (r'Loading the registered model graph', 'relation', 'traceLoadAtlas'),
    (r'Registering the trusted GPT-2 graph', 'relation', 'traceDeepRegister'),
    (r'DeepProve is loading the registered GPT-2 graph', 'relation', 'traceLoadDeep'),
    (r'Checking the graph for operations', 'relation', 'traceGraph'),
    (r'Preparing the Dory commitment parameters', 'relation', 'traceDory'),
    (r'Running the fixed-point forward pass and recording', 'forward', 'traceForward'),
    (r'Running the quantized GPT-2 forward pass', 'forward', 'traceDeepForward'),
    (r'Committing to polynomials', 'witness', 'traceCommit'),
    (r'Building sumcheck proofs', 'proof', 'traceSumcheck'),
    (r'Combining polynomial evaluation claims', 'proof', 'traceOpening'),
    (r'Constructing the DeepProve proof', 'proof', 'traceHyperKzg'),
    (r'Binding the supplied inputs to the proof transcript', 'verify', 'traceBind'),
    (r'Checking the proofs for the graph operations', 'verify', 'traceVerifyOps'),
    (r'Checking the batched evaluation claims', 'verify', 'traceVerifyOpening'),
    (r'Matched \d+ public input IDs', 'verify', 'traceDeepVerify'),
    (r'Public token IDs, attention mask, positions and output dimensions match', 'verify', 'traceAtlasInput'),
)
GRAPH = re.compile(r'Loaded (\d+) graph nodes, (\d+) fractional bits. Public output: scores with shape \[(\d+), (\d+), (\d+)\]')
DEEP_GRAPH = re.compile(r'Loaded (\d+) graph nodes and (\d+) vocabulary entries. The next-token decision uses output row (\d+)')
COUNTS = re.compile(r'Serialized \d+ bytes of proof: (\d+) polynomial commitments and (\d+) sumcheck proof entries')
INPUT = re.compile(r'(input_ids|attention_mask|position_ids) \([^)]*\) = (\[[\d, \-]+\])')
ATLAS_CLOCK = re.compile(r'\[Atlas \+(\d+\.\d)s\]')


def observe(line, event, observations, publish):
    changed = True
    if match := GRAPH.search(line):
        nodes, fractional, batch, positions, vocab = map(int, match.groups())
        observations.update(nodes=nodes, fractionalBits=fractional, shape=[batch, positions, vocab], vocab=vocab)
    elif match := DEEP_GRAPH.search(line):
        nodes, vocab, row = map(int, match.groups())
        observations.update(nodes=nodes, vocab=vocab, row=row)
    elif match := COUNTS.search(line):
        observations.update(commitments=int(match[1]), sumchecks=int(match[2]))
    elif match := INPUT.search(line):
        observations.setdefault('inputs', {})[match[1]] = json.loads(match[2])
    else:
        changed = False
    if changed and publish:
        publish({key: deepcopy(value) for key, value in observations.items() if key != 'traceSeconds'})
    for pattern, stage, message in TRACE:
        if re.search(pattern, line):
            timestamp = ATLAS_CLOCK.search(line)
            if timestamp:
                observations.setdefault('traceSeconds', {})[message] = float(timestamp[1])
            if message == 'traceHyperKzg':
                event('witness', 'traceHandoff', 'native')
            event(stage, message, 'native')
            return


def current_rss(pid):
    result = subprocess.run(['ps', '-o', 'rss=', '-p', str(pid)], capture_output=True, text=True)
    value = result.stdout.strip()
    return int(value) * 1024 if value.isdecimal() else 0


def native(command, payload, event, log, publish=None):
    env = {**os.environ, 'RAYON_NUM_THREADS': str(NATIVE_THREADS), 'TOKENIZERS_PARALLELISM': 'false'}
    env.pop('RNG_SEED', None)
    args = [str(arg) for arg in command]
    started = time.monotonic()
    observations, lines = {}, []
    failure = None
    with tempfile.TemporaryFile() as stdin, tempfile.TemporaryFile() as stdout:
        stdin.write(payload.encode('utf-8'))
        stdin.seek(0)
        with subprocess.Popen(args, stdin=stdin, stdout=stdout, stderr=subprocess.PIPE,
                              env=env, start_new_session=True) as worker:
            def read_trace():
                with log.open('a', encoding='utf-8') as trace:
                    for raw in worker.stderr:
                        line = raw.decode('utf-8', 'replace').rstrip()
                        trace.write(line + '\n')
                        lines.append(line)
                        observe(line, event, observations, publish)

            reader = threading.Thread(target=read_trace, daemon=True)
            reader.start()
            next_sample = started + 1
            while True:
                pid, status, usage = os.wait4(worker.pid, os.WNOHANG)
                if pid:
                    worker.returncode = os.waitstatus_to_exitcode(status)
                    break
                now = time.monotonic()
                if not failure and now >= next_sample:
                    if now - started > NATIVE_DEADLINE:
                        failure = 'workerTimeout'
                    elif current_rss(worker.pid) > RSS_LIMIT:
                        failure = 'memoryLimit'
                    if failure:
                        try:
                            os.killpg(worker.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    next_sample = now + 1
                time.sleep(0.12)
            reader.join()
        measured = {
            'wallSeconds': time.monotonic() - started,
            'rssBytes': usage.ru_maxrss * (1 if sys.platform == 'darwin' else 1024),
            'cpuSeconds': usage.ru_utime + usage.ru_stime,
        }
        if failure or worker.returncode:
            raise NativeError(failure or 'nativeFailure', '\n'.join(lines[-16:]), measured)
        stdout.seek(0)
        raw = stdout.read(65537)
        if len(raw) > 65536:
            raise DemoError('nativeFailure')
        result = json.loads(raw) if raw.strip() else {}
    return result, measured, observations
