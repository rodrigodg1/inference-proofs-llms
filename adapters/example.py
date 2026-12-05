"""File integrity and native command selection shared by the adapter installers."""
import hashlib
from pathlib import Path

from model_profiles import DEEP_BINARY

HERE = Path(__file__).resolve().parent
DEFAULT_RUNTIME = HERE.parent / '.runtime'
ATLAS = '329b21efa6f6a74355e6096cf27c3e0cc7dfc226'


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as reader:
        for block in iter(lambda: reader.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_files(directory, expected):
    if not expected:
        raise ValueError("This model has no registered file digests.")
    for name, digest in expected.items():
        if sha256(directory / name) != digest:
            raise ValueError(f"Unexpected SHA-256 for {directory / name}")


def check_backend(runtime, prover):
    if prover == "deepprove":
        if runtime.model_id != "gpt2":
            raise ValueError("This DeepProve adapter supports the full GPT-2 model only.")
        directory = runtime.root / "deepprove"
        if not (directory / DEEP_BINARY).is_file():
            raise ValueError("Install the optional DeepProve adapter with python3 setup_deepprove.py.")
        source_dir = runtime.deep_source if runtime.deep_weights == "safetensors" else directory
        if not runtime.deep_source.exists():
            flag = "" if runtime.deep_weights == "safetensors" else " --gguf"
            raise ValueError(f"Install the selected GPT-2 weights with python3 setup_deepprove.py{flag}.")
        check_files(source_dir, runtime.deep_digests)


def proof_command(runtime, prover, phase, prefix, path, key=None):
    length = capacity(prefix)
    if prover == "atlas":
        args = [runtime.binary, phase, runtime.model, str(length), path]
        return args + ([key] if phase == "verify" else [])
    directory = runtime.root / "deepprove"
    binary = directory / DEEP_BINARY
    if phase == "register":
        return [binary, phase, runtime.deep_source, path]
    if phase == "prove":
        return [binary, phase, key.parent / "prover.pk.zst", path]
    return [binary, phase, key, path]


def capacity(prefix):
    return max(8, 1 << (len(prefix) - 1).bit_length())
