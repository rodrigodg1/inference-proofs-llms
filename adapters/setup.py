#!/usr/bin/env python3
"""Build Jolt Atlas and prepare a pinned pretrained model for the interactive example."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

from example import DEFAULT_RUNTIME, HERE, check_files, sha256
from model_profiles import GPT2_SOURCE, Installation, MODELS, PANEL_CHECKPOINTS


CHECKPOINT_FILES = {
    "qwen3": {
        **PANEL_CHECKPOINTS["qwen3"].files,
        "generation_config.json":"8c970692323e3ea0e9b8b0a4dca79388d31226e41f83c9fd6014804280ebf6e8",
        "tokenizer_config.json":"3c04ed3ca964ea2f6b2b5faf0dc4d31aec1cb1e8b4bcf63f402d295046b422b5",
        "merges.txt":"8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
        "vocab.json":"ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    },
    "qwen2": {
        "config.json": "b2388df676bbbe4f6aae6b617bdfa6e7c471c7a5b23862baae3dfbf85a5fe9ef",
        "generation_config.json": "8c970692323e3ea0e9b8b0a4dca79388d31226e41f83c9fd6014804280ebf6e8",
        "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
        "model.safetensors": "9cd8fc8c85a197b8c551d6b931b5709fe2611889d6b44945876472fecdf77cad",
        "tokenizer.json": "f7c9b2dba4a296b1aa76c16a34b8225c0c118978400d4bb66bff0902d702f5b8",
        "tokenizer_config.json": "80d64fccf954f022eb43b7425eb45a133cbb92c76a5f24d4cea6dbe3d45548d9",
        "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    },
    "gpt2": {
        **GPT2_SOURCE,
        "generation_config.json": "ed0b32ac72c0f5f44a719abb2d7786ea5146c871f83717b7f2018065954de02b",
        "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
        "tokenizer_config.json": "5e04eb606e3a1583530a42e36c2a6b6615c86f34fe77e44d9ddeb43ff940931f",
        "vocab.json": "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
    },
}


def build_engine(runtime):
    binary = runtime / "qwen-inference-example"
    stamp = runtime / "build.json"
    sources = {name: sha256(HERE / name) for name in ("inference.rs", "proof_progress.rs", "Cargo.toml", "Cargo.lock")}
    if binary.is_file() and stamp.is_file():
        if json.loads(stamp.read_text()) == {"sources": sources, "binary": sha256(binary)}:
            return
    if not shutil.which("rustup"):
        raise ValueError("Install rustup from https://rustup.rs and run setup again.")
    if subprocess.run(["rustup", "run", "1.95", "cargo", "--version"], capture_output=True).returncode:
        subprocess.run(["rustup", "toolchain", "install", "1.95", "--profile", "minimal", "--no-self-update"], check=True)
    print("Building the pinned Atlas prover and verifier ...", flush=True)
    with tempfile.TemporaryDirectory(dir=runtime) as temp:
        target = Path(temp)
        subprocess.run(["cargo", "+1.95", "build", "--release", "--locked", "-j", "3", "--target-dir", target],
                       cwd=HERE, check=True)
        (target / "release" / binary.name).replace(binary)
        record = target / "build.json"
        record.write_text(json.dumps({"sources": sources, "binary": sha256(binary)}, indent=2) + "\n")
        record.replace(stamp)


def export_python(requested):
    candidates = [requested] if requested else [sys.executable, shutil.which("python3.11"), shutil.which("python3.12")]
    for candidate in filter(None, candidates):
        if subprocess.run([candidate, "-c", "import sys; sys.exit(sys.version_info[:2] not in ((3,11),(3,12)))"]).returncode == 0:
            return candidate
    raise ValueError("Model export needs Python 3.11 or 3.12. Supply --export-python /path/to/python, or use --model with a registered export.")


def install_fast_preview(runtime, requested_python):
    env = runtime / "preview-env"
    python = env / "bin" / "python"
    if not python.is_file():
        subprocess.run([requested_python or sys.executable, "-m", "venv", env], check=True)
    pins = [line for line in (HERE / "requirements-export.txt").read_text().splitlines()
            if line.startswith(("onnxruntime==", "numpy=="))]
    print("Preparing ONNX Runtime for the floating-point preview ...", flush=True)
    subprocess.run([python, "-m", "pip", "--disable-pip-version-check", "install", "--quiet",
                    "--no-cache-dir", "--only-binary=:all:", *pins], check=True)
    subprocess.run([python, "-c", "import onnxruntime, numpy"], check=True)
    (env / ".ready").write_text("\n".join(pins) + "\n")


def export_model(work, args):
    profile = MODELS[args.model_name]
    checkpoint_files = CHECKPOINT_FILES[args.model_name]
    python = export_python(args.export_python)
    checkpoint = args.checkpoint
    if checkpoint is None:
        checkpoint = work / "checkpoint"
        checkpoint.mkdir()
        for name in checkpoint_files:
            print(f"Downloading {profile.repository}/{name} ...", flush=True)
            url = f"https://huggingface.co/{profile.repository}/resolve/{profile.revision}/{name}"
            subprocess.run(["curl", "-fLsS", "--retry", "2", "-o", checkpoint / name, url], check=True)
    check_files(checkpoint, checkpoint_files)
    py = python
    if not getattr(args, "prepared_export_env", False):
        venv = work / "export-env"
        subprocess.run([python, "-m", "venv", venv], check=True)
        py = venv / "bin" / "python"
        pip = [py, "-m", "pip", "--disable-pip-version-check", "install", "--no-cache-dir", "--only-binary=:all:"]
        print("Installing the pinned model export packages ...", flush=True)
        if platform.system() == "Linux":
            subprocess.run([*pip, "--index-url", "https://download.pytorch.org/whl/cpu", "torch==2.9.1"], check=True)
        subprocess.run([*pip, "-r", HERE / "requirements-export.txt"], check=True)
    output = work / "exported"
    print(f"Exporting {profile.repository} locally. This can take several minutes.", flush=True)
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "2"}
    log_path = work / "export.log"
    with log_path.open("w") as log:
        result = subprocess.run([py, "-m", "optimum.exporters.onnx", "--model", checkpoint.resolve(),
                                 "--task", "text-generation", "--opset", "18", output],
                                env=env, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        log = log_path.read_text(errors="replace")
        if "No space left on device" not in log or not (output / "model.onnx").is_file():
            raise ValueError("ONNX export failed.\n" + log[-4000:])
        print("Consolidating the temporary weights one tensor at a time to save disk space.", flush=True)
        subprocess.run([py, HERE / "pack_weights.py", output], check=True)
    (output / "model.onnx").rename(output / "network.onnx")
    if args.model_name == "qwen3":
        shutil.copyfile(checkpoint / "tokenizer.json", output / "tokenizer.json")
    check_files(output, profile.files)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=DEFAULT_RUNTIME)
    parser.add_argument("--model-name", choices=MODELS, default="qwen2", help="Checkpoint to install.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model", type=Path, help="Use an existing registered ONNX export without copying its weights.")
    source.add_argument("--checkpoint", type=Path, help="Use a local copy of the selected pinned checkpoint.")
    parser.add_argument("--export-python", help="Python 3.11 or 3.12 for the one-time export.")
    parser.add_argument("--prepared-export-env", action="store_true",
                        help="Use --export-python directly after installing requirements-export.txt.")
    parser.add_argument("--fast-preview", action="store_true",
                        help="Install ONNX Runtime locally to preview text before selecting tokens to prove.")
    args = parser.parse_args()
    os.umask(0o077)
    runtime = args.runtime.expanduser().resolve()
    installed = Installation(runtime, args.model_name)
    installed.directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    with (runtime / ".setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        build_engine(runtime)
        model = installed.model
        if model.exists():
            check_files(model, installed.profile.files)
        elif args.model:
            original = args.model.expanduser().resolve(strict=True)
            check_files(original, installed.profile.files)
            model.symlink_to(original, target_is_directory=True)
        else:
            with tempfile.TemporaryDirectory(dir=runtime) as temp:
                work = Path(temp)
                output = export_model(work, args)
                verified = work / "verified-model"
                verified.mkdir()
                for name in installed.profile.files:
                    (output / name).rename(verified / name)
                verified.rename(model)
        if args.fast_preview:
            install_fast_preview(runtime, args.export_python)
    print(f"Ready. The prover, model and tokenizer are installed in {runtime}.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"Setup failed: {error}")
