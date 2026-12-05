#!/usr/bin/env python3
"""Check the local API with one genuine proof and controlled claim changes."""
import argparse
import json
import time
from urllib.request import Request, urlopen


def check(profile, base):
    def request(path, payload=None):
        body = None if payload is None else json.dumps(payload).encode('utf-8')
        headers = {'Content-Type': 'application/json'} if body else {}
        with urlopen(Request(base + path, data=body, headers=headers), timeout=15) as reply:
            return json.load(reply)

    def wait(task):
        until = time.monotonic() + 3600
        while time.monotonic() < until:
            result = task()
            if result['status'] != 'running':
                return result
            time.sleep(0.75)
        raise TimeoutError('The lab did not finish within one hour.')

    prompt = 'The capital of France is'
    budget = 2
    run = request('/api/runs', {'profile': profile, 'prompt': prompt, 'budget': budget})
    path = '/api/runs/' + run['id']
    print(f'{profile} {run["id"]}', flush=True)
    run = wait(lambda: request(path))
    if run['status'] != 'ready':
        raise RuntimeError(run.get('error', run['status']))
    ids = run['output']['ids'].copy()
    ids[-1] = (ids[-1] + 1) % run['observations']['vocab']
    cases = [
        ('original', None, 'accepted', 'accepted', 'passed'),
        ('prompt', 'The capital of Italy is', 'rejected', 'inputMismatch', 'notRun'),
        ('answer', run['output']['text'] + '!', 'rejected', 'textMismatch', 'passed'),
        ('tokens', ','.join(map(str, ids)), 'rejected', 'tokenMismatch', 'passed'),
        ('model', '0' * 40, 'rejected', 'modelMismatch', 'passed'),
        ('proof', None, 'rejected', 'nativeRejected', 'failed'),
        ('key', None, 'rejected', 'modifiedKey', 'failed'),
        ('original', None, 'accepted', 'accepted', 'passed'),
    ]
    for scenario, value, status, reason, crypto in cases:
        request(path + '/verify', {'scenario': scenario, 'value': value})
        result = wait(lambda: request(path)['attempt'])
        actual = tuple(result[key] for key in ('status', 'reason', 'crypto'))
        if actual != (status, reason, crypto):
            raise RuntimeError((scenario, result))
        print(f'{scenario:>8}  {actual}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', choices=['gpt2-atlas', 'gpt2-deepprove', 'qwen3-atlas'])
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    check(args.profile, f'http://127.0.0.1:{args.port}')
