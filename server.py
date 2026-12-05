#!/usr/bin/env python3
"""Serve the lab on loopback, or independently verify an exported bundle."""
import argparse
from contextlib import contextmanager
import fcntl
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import threading
import time
from uuid import uuid4
from zipfile import ZipFile

import demo
from native import DemoError
from settings import MAX_NEW_TOKENS, MAX_POSITIONS, ROOT, RUNTIME

RUNS = RUNTIME / 'runs'
RUN_ID = re.compile(r'[a-f0-9]{32}')
SCENARIOS = {'original', 'prompt', 'answer', 'tokens', 'model', 'proof', 'key'}
ASSETS = {'/': ('index.html', 'text/html'), '/style.css': ('style.css', 'text/css'),
          '/app.js': ('app.js', 'text/javascript'), '/i18n.js': ('i18n.js', 'text/javascript'),
          '/trace.js': ('trace.js', 'text/javascript')}


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False).encode('utf-8')


@contextmanager
def exclusive():
    with (RUNTIME / 'worker.lock').open('a') as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise DemoError('busy') from error
        yield


class Lab:
    def __init__(self):
        self.lock = threading.Lock()
        self.active = None
        self.runs = {}
        RUNS.mkdir(mode=0o700, parents=True, exist_ok=True)
        for file in sorted(RUNS.glob('*/run.json'), key=lambda p: p.stat().st_mtime)[-32:]:
            if not RUN_ID.fullmatch(file.parent.name):
                continue
            try:
                record = json.loads(file.read_text())
                self.runs[record['id']] = record
            except (OSError, ValueError, KeyError):
                continue

    def snapshot(self, id):
        with self.lock:
            if id not in self.runs:
                raise DemoError('missingRun')
            return json_bytes(self.runs[id])

    def catalog(self):
        with self.lock:
            history = [{key: run[key] for key in ('id', 'profile', 'prompt', 'budget', 'metrics', 'artifacts', 'verification')}
                       for run in self.runs.values() if run['status'] == 'ready' and run.get('verification')]
            latest = next(reversed(self.runs), None)
        return {'profiles': demo.profiles(), 'maxTokens': MAX_NEW_TOKENS, 'positions': MAX_POSITIONS,
                'history': history[-24:], 'latest': latest}

    def dispatch(self, record, scenario=None, value=None):
        id = record['id']
        directory = RUNS / id
        with self.lock:
            if self.active:
                raise DemoError('busy')
            if scenario is None:
                directory.mkdir(mode=0o700)
                self.runs[id] = record
            elif record['status'] != 'ready':
                raise DemoError('missingProof')
            self.active = id
            if scenario is not None:
                record.update(attempt={'scenario': scenario, 'status': 'running', 'startedAt': time.time()},
                              verificationEvents=[], verificationInputs=None)
        threading.Thread(target=self.execute, args=(record, directory, scenario, value), daemon=True).start()

    def execute(self, record, directory, scenario, value):
        started = time.monotonic()
        event_key = 'events' if scenario is None else 'verificationEvents'

        def event(stage, message, source):
            with self.lock:
                record[event_key].append({'stage': stage, 'message': message, 'source': source,
                                          'seconds': round(time.monotonic() - started, 2)})

        def update(**fields):
            with self.lock:
                record.update(fields)

        def failure(code, **details):
            if scenario is None:
                update(error={'message': code, **details}, status='error')
            else:
                update(attempt={'status': 'error', 'scenario': scenario, 'reason': code, **details})

        try:
            with exclusive():
                args = (directory, record['profile'], record['prompt'], record['budget'])
                if scenario is None:
                    demo.generate(*args, event, update)
                    update(status='ready')
                else:
                    result = demo.attempt(*args, scenario, value, event,
                                          report_inputs=lambda inputs: update(verificationInputs=inputs))
                    event('result', result['reason'], 'app')
                    update(attempt={'scenario': scenario, **result})
                    if scenario == 'original':
                        update(verification=result)
        except DemoError as error:
            failure(error.code, **error.details)
        except Exception as error:
            print(f'Job {record["id"]}: {type(error).__name__}: {error}', file=sys.stderr, flush=True)
            failure('internalError')
        finally:
            with self.lock:
                try:
                    pending = directory / 'run.json.pending'
                    pending.write_bytes(json_bytes(record))
                    pending.replace(directory / 'run.json')
                finally:
                    self.active = None

    def start(self, data):
        selection, prompt, budget = data.get('profile'), data.get('prompt'), data.get('budget')
        demo.profile(selection)
        demo.check_request(prompt, budget)
        record = {'id': uuid4().hex, 'profile': selection, 'prompt': prompt, 'budget': budget,
                  'status': 'running', 'startedAt': time.time(), 'events': [], 'verificationEvents': []}
        self.dispatch(record)
        return record['id']

    def verify(self, id, data):
        scenario = data.get('scenario')
        if not isinstance(scenario, str) or scenario not in SCENARIOS:
            raise DemoError('badScenario')
        if id not in self.runs:
            raise DemoError('missingRun')
        self.dispatch(self.runs[id], scenario, data.get('value'))


class Handler(BaseHTTPRequestHandler):
    def allowed(self):
        port = self.server.server_port
        hosts = {f'localhost:{port}', f'127.0.0.1:{port}'}
        if port == 80:
            hosts |= {'localhost', '127.0.0.1'}
        origin = self.headers.get('Origin')
        return self.headers.get('Host') in hosts and (origin is None or origin in {'http://' + host for host in hosts})

    def send_data(self, mime, data, status=200, name=None):
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'self'; base-uri 'none'; frame-ancestors 'none'; object-src 'none'")
        if name:
            self.send_header('Content-Disposition', f'attachment; filename="{name}"')
        size = len(data) if isinstance(data, bytes) else os.fstat(data.fileno()).st_size
        self.send_header('Content-Length', str(size))
        self.end_headers()
        if isinstance(data, bytes):
            self.wfile.write(data)
        else:
            shutil.copyfileobj(data, self.wfile)

    def problem(self, code, status=HTTPStatus.BAD_REQUEST, **details):
        self.send_data('application/json', json_bytes({'message': code, **details}), status)

    def log_message(self, _format, *_args):
        pass  # Keep prompts and file names out of terminal request logs.

    def do_GET(self):
        if not self.allowed():
            return self.problem('forbidden', 403)
        if self.path in ASSETS:
            name, mime = ASSETS[self.path]
            return self.send_data(mime + '; charset=utf-8', (ROOT / 'web' / name).read_bytes())
        lab = self.server.lab
        if self.path == '/api/catalog':
            return self.send_data('application/json', json_bytes(lab.catalog()))
        match = re.fullmatch(r'/api/runs/([a-f0-9]{32})(?:/(bundle|proof|io|claim))?', self.path)
        if not match or match[1] not in lab.runs:
            return self.problem('missingRun', 404)
        id, artifact = match.groups()
        if not artifact:
            return self.send_data('application/json', lab.snapshot(id))
        if lab.runs[id]['status'] != 'ready':
            return self.problem('missingProof')
        root = RUNS / id
        paths = {'claim': 'claim.json', 'proof': 'evidence/proof.bin', 'io': 'evidence/io.bin'}
        try:
            if artifact == 'bundle':
                with tempfile.TemporaryFile() as file:
                    with ZipFile(file, 'w') as bundle:
                        for path in paths.values():
                            bundle.write(root / path, path)
                    file.seek(0)
                    return self.send_data('application/zip', file, name=f'inference-{id[:8]}.zip')
            path = root / paths[artifact]
            with path.open('rb') as file:
                return self.send_data('application/octet-stream', file, name=path.name)
        except FileNotFoundError:
            return self.problem('invalidArtifact', 404)

    def do_POST(self):
        if not self.allowed():
            return self.problem('forbidden', 403)
        if self.headers.get_content_type() != 'application/json':
            return self.problem('badRequest', 415)
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 < size <= 16000:
                return self.problem('badRequest', 413)
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                return self.problem('badRequest')
            lab = self.server.lab
            if self.path == '/api/runs':
                id = lab.start(body)
            elif match := re.fullmatch(r'/api/runs/([a-f0-9]{32})/verify', self.path):
                id = match[1]
                lab.verify(id, body)
            else:
                return self.problem('missingRun', 404)
            self.send_data('application/json', json_bytes({'id': id}), 202)
        except DemoError as error:
            self.problem(error.code, 409 if error.code == 'busy' else 400, **error.details)
        except (ValueError, UnicodeError):
            self.problem('badRequest')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    app = commands.add_parser('serve')
    app.add_argument('--port', type=int, default=8765)
    check = commands.add_parser('verify')
    check.add_argument('bundle', type=Path, help='Directory containing claim.json and evidence/.')
    check.add_argument('--profile', required=True, choices=demo.PROFILES)
    check.add_argument('--prompt', required=True)
    check.add_argument('--tokens', required=True, type=int)
    check.add_argument('--trusted-key', type=Path, help='Use a verifier key obtained from a trusted source.')
    check.add_argument('--key-sha256', help='Expected SHA-256 of the supplied key, obtained separately.')
    register = commands.add_parser('register')
    register.add_argument('--profile', required=True, choices=demo.PROFILES)
    args = parser.parse_args()
    os.umask(0o077)
    if args.command == 'register':
        try:
            with exclusive():
                install, engine = demo.local_profile(args.profile, proving=True)
                key, _ = demo.registry_key(install, engine, RUNTIME / 'registration.log', demo.no_event, register=True)
                print(f'{demo.upstream.sha256(key)}  {key}')
        except (DemoError, OSError) as error:
            print(error, file=sys.stderr)
            return 2
        return 0
    if args.command == 'verify':
        try:
            with exclusive():
                claim = demo.load_claim(args.bundle)
                if args.trusted_key or args.key_sha256:
                    if not args.trusted_key or not args.key_sha256 or demo.upstream.sha256(args.trusted_key) != args.key_sha256:
                        raise DemoError('keyMismatch')
                result = demo.verify(args.bundle, args.profile, args.prompt, args.tokens, claim,
                                     trusted_key=args.trusted_key)
        except (DemoError, KeyError, ValueError, OSError) as error:
            code = error.code if isinstance(error, DemoError) else 'invalidArtifact'
            print(json.dumps({'status': 'error', 'reason': code}))
            return 2
        print(json.dumps(result))
        return int(result['status'] != 'accepted')
    with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as web:
        web.lab = Lab()
        print(f'Inference Proof Lab at http://127.0.0.1:{web.server_port}', flush=True)
        try:
            web.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == '__main__':
    sys.exit(main())
