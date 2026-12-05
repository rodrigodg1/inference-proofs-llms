#!/usr/bin/env bash
# Install the requested proof profiles and run the local lab.
set -euo pipefail
umask 077
export GIT_TERMINAL_PROMPT=0

root_dir=$(cd -- "$(dirname -- "$0")" && pwd -P)
cd "$root_dir"
profiles=all
port=8765
install_only=false

fail() { printf 'Inference Proof Lab: %s\n' "$*" >&2; exit 1; }
usage() {
    cat <<'HELP'
Usage: ./run.sh [--profiles all|atlas|gpt2] [--port PORT] [--install-only]
  all    GPT-2 with Atlas and DeepProve, plus Qwen3 with Atlas (default)
  atlas  GPT-2 and Qwen3 with Atlas
  gpt2   GPT-2 with Atlas
  --install-only  Prepare the requested profiles without starting the server
  INFERENCE_LAB_DATA_DIR selects the directory for dependencies, models and runs.
HELP
}

while (( $# )); do
    case "$1" in
        --profiles) [[ $# -ge 2 ]] || fail 'Specify all, atlas or gpt2.'; profiles=$2; shift 2 ;;
        --port) [[ $# -ge 2 ]] || fail 'Specify a port.'; port=$2; shift 2 ;;
        --install-only) install_only=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) fail "Unknown option $1. Run ./run.sh --help." ;;
    esac
done
case "$profiles" in all|atlas|gpt2) ;; *) fail 'Choose all, atlas or gpt2 for --profiles.' ;; esac
[[ "$port" =~ ^[0-9]{1,5}$ ]] && (( 10#$port >= 1 && 10#$port <= 65535 )) || fail 'Choose a port from 1 to 65535.'

os=$(uname -s)
arch=$(uname -m)
case "$os/$arch" in
    Darwin/arm64) target=aarch64-apple-darwin ;;
    Linux/aarch64|Linux/arm64) target=aarch64-unknown-linux-gnu ;;
    Linux/x86_64) target=x86_64-unknown-linux-gnu ;;
    *) fail 'Use macOS on Apple Silicon or Linux on x86-64 or ARM64. On Windows, use Ubuntu in WSL 2 (see README.md).' ;;
esac

mkdir -p -- "${INFERENCE_LAB_DATA_DIR:-$root_dir/.runtime}"
export INFERENCE_LAB_DATA_DIR
INFERENCE_LAB_DATA_DIR=$(cd -- "${INFERENCE_LAB_DATA_DIR:-$root_dir/.runtime}" && pwd -P)
tools_dir="$INFERENCE_LAB_DATA_DIR/tools"
mkdir -p -- "$tools_dir/bin"

missing_build_tools() {
    ! command -v git >/dev/null || ! command -v curl >/dev/null ||
        ! command -v cc >/dev/null || ! command -v c++ >/dev/null || ! command -v ps >/dev/null ||
        { [[ "$os" == Linux ]] && ! command -v pkg-config >/dev/null; }
}

if [[ "$os" == Darwin ]]; then
    if ! xcode-select -p >/dev/null 2>&1; then
        xcode-select --install || true
        fail 'Complete the Apple Command Line Tools installation and run ./run.sh again.'
    fi
else
    glibc=$(getconf GNU_LIBC_VERSION 2>/dev/null) || fail 'Use a Linux distribution with glibc, such as Ubuntu or Debian.'
    IFS=. read -r glibc_major glibc_minor <<< "${glibc#glibc }"
    if (( glibc_major < 2 || (glibc_major == 2 && glibc_minor < 28) )); then
        fail 'The pinned PyTorch CPU wheel needs glibc 2.28 or newer.'
    fi
fi

if [[ "$os" == Linux ]] && missing_build_tools; then
    elevate=()
    if (( EUID != 0 )); then
        command -v sudo >/dev/null || fail 'An administrator must install Git, curl, a C/C++ compiler and ps.'
        elevate=(sudo)
    fi
    printf 'Installing OS packages for Git, HTTPS and native compilation.\n'
    if command -v apt-get >/dev/null; then
        "${elevate[@]+"${elevate[@]}"}" apt-get update
        "${elevate[@]+"${elevate[@]}"}" apt-get install -y ca-certificates curl git build-essential pkg-config procps
    elif command -v dnf >/dev/null; then
        "${elevate[@]+"${elevate[@]}"}" dnf install -y ca-certificates curl git gcc gcc-c++ make pkgconf-pkg-config procps-ng
    else
        fail 'Install Git, curl, a C/C++ compiler, pkg-config and ps with your distribution package manager.'
    fi
fi
if missing_build_tools; then fail 'Git, curl, a C/C++ compiler and ps are required.'; fi

stage_dir=
trap 'if [[ -n "$stage_dir" ]]; then rm -rf -- "$stage_dir"; fi' EXIT
verified_download() {
    local url=$1 filename=$2 expected=$3 actual
    curl -fLsS --retry 3 --connect-timeout 20 --output "$filename" "$url"
    if [[ "$os" == Darwin ]]; then
        actual=$(shasum -a 256 "$filename")
    else
        actual=$(sha256sum "$filename")
    fi
    [[ "${actual%% *}" == "$expected" ]] || fail "SHA-256 mismatch for $url."
}

# Hashes for the pinned platform archives and executables listed in README.md.
case "$target" in
    aarch64-apple-darwin)
        uv_sha=9e859ab62a9ad9a37ad8f33bb6982fd1529f1d6cd166355b77eb30fec703a5e5
        rustup_sha=aeb4105778ca1bd3c6b0e75768f581c656633cd51368fa61289b6a71696ac7e1 ;;
    aarch64-unknown-linux-gnu)
        uv_sha=0fde2c32458c8679c6abfd391a99a3c313527d777859ac2331aa9882bff0aa9e
        rustup_sha=9732d6c5e2a098d3521fca8145d826ae0aaa067ef2385ead08e6feac88fa5792 ;;
    x86_64-unknown-linux-gnu)
        uv_sha=f5721ccf97321af0b405ca7d615a830a332848e3dfb293bcd93e95c829ab37a9
        rustup_sha=4acc9acc76d5079515b46346a485974457b5a79893cfb01112423c89aeb5aa10 ;;
esac

uv_version=0.13.13
rustup_version=1.29.0
python_version=3.12.14
python_path="$tools_dir/bin/python"
python_ready() {
    "$1" -c 'import ensurepip, ssl, sys; assert sys.version_info[:3] == (3,12,14)' >/dev/null 2>&1
}

if ! python_ready "$python_path"; then
    if python_ready python3.12; then
        resolved_python=$(command -v python3.12)
    else
        uv_path="$tools_dir/bin/uv-$uv_version"
        if [[ ! -x "$uv_path" ]]; then
            stage_dir=$(mktemp -d "$tools_dir/uv.XXXXXX")
            printf 'Installing uv %s for %s.\n' "$uv_version" "$target"
            verified_download "https://github.com/astral-sh/uv/releases/download/$uv_version/uv-$target.tar.gz" "$stage_dir/uv.tar.gz" "$uv_sha"
            tar -xzf "$stage_dir/uv.tar.gz" -C "$stage_dir"
            mv -f -- "$stage_dir/uv-$target/uv" "$uv_path"
            rm -rf -- "$stage_dir"
            stage_dir=
        fi
        export UV_PYTHON_INSTALL_DIR="$tools_dir/python" UV_CACHE_DIR="$tools_dir/uv-cache"
        "$uv_path" --no-config python install "$python_version" --no-bin
        resolved_python=$("$uv_path" --no-config python find --managed-python "$python_version")
    fi
    ln -sfn -- "$resolved_python" "$python_path"
fi

# Existing approved binaries and model files suffice on subsequent launches.
if ! "$python_path" -B "$root_dir/setup.py" --profiles "$profiles" --check; then
    toolchains_ready() {
        command -v rustup >/dev/null && cargo +1.95 --version >/dev/null 2>&1 &&
            { [[ "$profiles" != all ]] || cargo +nightly-2026-01-27 --version >/dev/null 2>&1; }
    }
    export PATH="$PATH:$HOME/.cargo/bin"
    if ! toolchains_ready; then
        export CARGO_HOME="$tools_dir/cargo" RUSTUP_HOME="$tools_dir/rustup"
        export PATH="$CARGO_HOME/bin:$PATH"
        if [[ ! -x "$CARGO_HOME/bin/rustup" ]]; then
            stage_dir=$(mktemp -d "$tools_dir/rustup.XXXXXX")
            printf 'Installing Rustup %s for %s.\n' "$rustup_version" "$target"
            verified_download "https://static.rust-lang.org/rustup/archive/$rustup_version/$target/rustup-init" "$stage_dir/rustup-init" "$rustup_sha"
            chmod 700 "$stage_dir/rustup-init"
            "$stage_dir/rustup-init" -y --no-modify-path --default-toolchain none --profile minimal
            rm -rf -- "$stage_dir"
            stage_dir=
        fi
    fi
    "$python_path" -B "$root_dir/setup.py" --profiles "$profiles" --export-python "$python_path"
fi
printf 'Ready. Dependencies, models and generated data are in %s\n' "$INFERENCE_LAB_DATA_DIR"
if ! "$install_only"; then
    exec "$python_path" -B "$root_dir/server.py" serve --port "$port"
fi
