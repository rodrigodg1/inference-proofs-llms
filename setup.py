#!/usr/bin/env python3
"""Install pinned model exports and the native adapters under .runtime."""
import argparse
import fcntl
import os
import subprocess
import sys

from settings import ADAPTERS, RUNTIME


def run(*command):
    subprocess.run(command, check=True)


def requested_profiles(args):
    choices = ["gpt2-atlas"]
    if args.profiles == "all" or args.deep:
        choices.append("gpt2-deepprove")
    if args.profiles in ("all", "atlas") or args.qwen3 or args.qwen3_model:
        choices.append("qwen3-atlas")
    return choices


def installed(profiles):
    from demo import local_profile
    from native import DemoError

    try:
        for profile in profiles:
            local_profile(profile, proving=True)
    except DemoError:
        return False
    return True


def prepare(args, profiles):
    checkpoint = ['--checkpoint', args.gpt2_checkpoint] if args.gpt2_checkpoint else []
    run(sys.executable, '-B', ADAPTERS / 'setup.py', '--runtime', RUNTIME,
        '--model-name', 'gpt2', '--export-python', args.export_python, *checkpoint)
    if 'gpt2-deepprove' in profiles:
        run(sys.executable, '-B', ADAPTERS / 'setup_deepprove.py', '--runtime', RUNTIME, *checkpoint)
    if 'qwen3-atlas' in profiles:
        existing = ['--model', args.qwen3_model] if args.qwen3_model else []
        run(sys.executable, '-B', ADAPTERS / 'setup.py', '--runtime', RUNTIME,
            '--model-name', 'qwen3', '--export-python', args.export_python, *existing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profiles', choices=('all', 'atlas', 'gpt2'), default='gpt2')
    parser.add_argument('--check', action='store_true', help='Check the requested installation without downloading or compiling.')
    parser.add_argument('--deep', action='store_true', help='Also install the CPU DeepProve adapter for local evaluation.')
    parser.add_argument('--qwen3', action='store_true', help='Also install the Qwen3-0.6B-Base Atlas profile.')
    parser.add_argument('--qwen3-model', type=os.path.abspath, help='Reuse a registered Qwen3 ONNX export.')
    parser.add_argument('--export-python', default=sys.executable, help='Python 3.12 executable for model export.')
    parser.add_argument('--gpt2-checkpoint', type=os.path.abspath, help='Reuse the complete pinned GPT-2 SafeTensors checkpoint.')
    args = parser.parse_args()
    os.umask(0o077)
    profiles = requested_profiles(args)
    if args.check:
        return 0 if installed(profiles) else 1
    RUNTIME.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (RUNTIME / 'bootstrap.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not installed(profiles):
            prepare(args, profiles)
        if not installed(profiles):
            sys.exit('Setup did not produce the requested verified profiles.')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f'Setup failed: {error}')
