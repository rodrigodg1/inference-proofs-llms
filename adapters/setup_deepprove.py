"""Install the optional CPU DeepProve GPT-2 adapter for the local inference example."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from example import DEFAULT_RUNTIME, HERE, check_files, sha256
from model_profiles import DEEP_BINARY as NAME, DEEP_REVISION as REVISION, Installation

NIGHTLY = "nightly-2026-01-27"


def build(checkout, work):
    head = subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip()
    if head != REVISION:
        raise ValueError(f"Expected DeepProve {REVISION}.")
    subprocess.run(["git", "-C", checkout, "diff", "--quiet", "HEAD"], check=True)
    upstream = (checkout / "Cargo.toml").read_text()
    patches = upstream[upstream.index("[patch.crates-io]"):upstream.index("#[patch.")]
    manifest = f'''[package]
name = "{NAME}"
version = "0.1.0"
edition = "2024"
[[bin]]
name = "{NAME}"
path = {json.dumps(str(HERE / "deepprove.rs"))}
[dependencies]
zkml = {{ path = {json.dumps(str(checkout / "zkml"))} }}
tenstore = {{ path = {json.dumps(str(checkout / "tenstore"))} }}
anyhow = "1"
ark-bn254 = {{ version = "0.5", features = ["std"] }}
dp-crypto = {{ git = "https://github.com/Lagrange-Labs/dp-crypto.git", branch = "feat/hkzg_gpu", features = ["parallel"] }}
rmp-serde = "1.3"
serde = "1"
serde_json = "1"
zstd = "0.13.3"
[profile.release]
debug = 0
debug-assertions = true
{patches}
'''
    work.mkdir(exist_ok=True)
    (work / "Cargo.toml").write_text(manifest)
    shutil.copyfile(HERE / "DeepProve.Cargo.lock", work / "Cargo.lock")
    target = Path(os.environ.get("CARGO_TARGET_DIR", work / "target")).resolve()
    subprocess.run(["cargo", f"+{NIGHTLY}", "build", "--release", "--locked", "-j", "3", "--target-dir", target], cwd=work,
                   env={**os.environ, "RUSTFLAGS": "--cfg tokio_unstable"}, check=True)
    return target / "release" / NAME


def install_source(profile, temp, local):
    source = profile.deep_source
    safe = profile.deep_weights == "safetensors"
    if source.exists():
        check_files(source if safe else source.parent, profile.deep_digests)
        return
    staged = temp / source.name
    if safe:
        staged.mkdir()
    for name in profile.deep_digests:
        dest = staged / name if safe else staged
        if local is not None:
            shutil.copyfile(local / name if safe else local, dest)
        else:
            url = (f"https://huggingface.co/{profile.profile.repository}/resolve/{profile.profile.revision}/{name}" if safe
                   else f"https://media.githubusercontent.com/media/Lagrange-Labs/deep-prove/{REVISION}/zkml/model_cache/{name}")
            print(f"Downloading {name} ...", flush=True)
            subprocess.run(["curl", "-fLsS", "--retry", "2", "-o", dest, url], check=True)
    check_files(staged if safe else temp, profile.deep_digests)
    staged.rename(source)


def install(runtime, checkout=None, local=None, source_format="safetensors"):
    dest = runtime / "deepprove"
    dest.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (dest / ".install.lock").open("a") as lock, tempfile.TemporaryDirectory(dir=dest) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX)
        tmp = Path(tmp)
        install_source(Installation(runtime, "gpt2", source_format), tmp, local)
        inputs = {name: sha256(HERE / name) for name in ("deepprove.rs", "DeepProve.Cargo.lock", "setup_deepprove.py")}
        binary, stamp = dest / NAME, dest / "build.json"
        if binary.is_file() and stamp.is_file() and json.loads(stamp.read_text()) == {"inputs": inputs, "binary": sha256(binary)}:
            print(f"Ready. The DeepProve adapter can use the registered GPT-2 {source_format} weights.")
            return
        if not checkout:
            checkout = tmp / "source"
            subprocess.run(["git", "init", "-q", checkout], check=True)
            subprocess.run(["git", "-C", checkout, "fetch", "--depth=1", "https://github.com/Lagrange-Labs/deep-prove.git", REVISION], check=True)
            subprocess.run(["git", "-C", checkout, "checkout", "--detach", "FETCH_HEAD"], check=True,
                           env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"})
        if subprocess.run(["rustup", "run", NIGHTLY, "cargo", "--version"], capture_output=True).returncode:
            subprocess.run(["rustup", "toolchain", "install", NIGHTLY, "--profile", "minimal", "--no-self-update"], check=True)
        staged_binary = tmp / NAME
        shutil.copy2(build(checkout.resolve(), tmp / "build"), staged_binary)
        staged_binary.replace(binary)
        built = tmp / "build.json"
        built.write_text(json.dumps({"inputs": inputs, "binary": sha256(binary)}, indent=2) + "\n")
        built.replace(stamp)
    print(f"Installed the DeepProve GPT-2 adapter in {dest}.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime", type=Path, default=DEFAULT_RUNTIME)
    p.add_argument("--checkout", type=Path, help="Reuse an unmodified checkout of the pinned revision.")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", type=Path, help="Reuse the original GPT-2 SafeTensors, tokenizer and config from this directory.")
    source.add_argument("--gguf", action="store_true", help="Install the additional Q2_K GGUF profile.")
    source.add_argument("--weights", type=Path, help="Reuse a local copy of the Q2_K GGUF for the additional profile.")
    args = p.parse_args()
    try:
        os.umask(0o077)
        install(args.runtime.resolve(), args.checkout, args.checkpoint or args.weights,
                "gguf" if args.gguf or args.weights else "safetensors")
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
