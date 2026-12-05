# Install and reproduce the lab

## Get the repository

Copy the source ZIP to the target machine and extract it, or clone a repository revision that contains `run.sh`. The ZIP contains the adapter sources and lockfiles, so setup also works from the extracted directory.

```sh
cd inference-proofs-llms
bash run.sh
```

| System | Before running the installer |
| --- | --- |
| macOS on Apple Silicon | Open Terminal in the source directory. If the script launches Apple's Command Line Tools installer, finish the system dialog and rerun `./run.sh`. |
| Ubuntu or Debian on x86-64 or ARM64 | Run `./run.sh` from Bash. If tools are missing, the script installs the system packages with `apt-get` and may prompt for `sudo`. |
| Fedora on x86-64 or ARM64 | The script uses `dnf` for missing tools. Other glibc-based Linux distributions must supply `git`, `curl`, `cc`, `c++`, `pkg-config` and `ps` before the script can continue. |
| Windows | Run `wsl --install -d Ubuntu` in an administrator PowerShell window if WSL 2 is missing. Restart if prompted and finish Ubuntu's first-run setup. Open Ubuntu, put the project in the Linux home directory and run `./run.sh` there. Open the localhost URL from your Windows browser. [Microsoft WSL setup](https://learn.microsoft.com/en-us/windows/wsl/install) |

If ZIP extraction removed the executable bit, use `bash run.sh`. Intel Macs require a supported Linux guest for this installer. Use glibc 2.28 or newer on Linux to load the PyTorch CPU wheel. The scripted proof uses the CPU and requires no GPU drivers. Initial builds and model exports can take several minutes. Budget at least 15 GB of free disk space for a full installation. This is a planning figure. The measured memory use of the proof workers appears in the [README](README.md#measurements-and-checks).

## What `./run.sh` does

1. Detects the operating system and CPU and checks the system tools. It can install missing tool packages on Debian, Ubuntu and Fedora. Apple's Command Line Tools and the Windows WSL service follow their operating system installation procedures.
2. Selects Python 3.12.14. If no suitable Python is available, it downloads and checks the SHA-256 of the uv 0.13.13 archive and uses uv to install a managed Python. It exposes the chosen interpreter at `.runtime/tools/bin/python`. [uv releases](https://github.com/astral-sh/uv/releases/tag/0.13.13)
3. Checks the selected profiles. If it must build the native adapters, it uses compatible Rust toolchains already installed or downloads the platform's Rustup 1.29.0 executable, checks its SHA-256 and sets up a project-local Cargo and Rustup directory. The adapter installers select Rust 1.95 for Atlas and `nightly-2026-01-27` for DeepProve. [Rustup downloads](https://rust-lang.github.io/rustup/installation/other.html)
4. Builds the native adapters from [adapters/](adapters/) with their Cargo locks. The DeepProve installer retrieves the pinned upstream revision for local evaluation. The installation does not need access to a private source repository. The [model registry](adapters/model_profiles.py) and [export installer](adapters/setup.py) specify the Hugging Face checkpoint revisions, files, SHA-256 checks and export settings. The exporter uses the package versions in [requirements-export.txt](adapters/requirements-export.txt). [DeepProve evaluation license](https://github.com/Lagrange-Labs/deep-prove/blob/9d1a53e2ef49ffa2c902b8689cd3c58057a4e662/LICENSE)
5. Starts the app and prints its local address. Open [http://127.0.0.1:8765](http://127.0.0.1:8765) and keep the terminal open. Press `Ctrl+C` to stop it. Subsequent launches check the installed files and skip downloads and compilation if the requested profiles are ready.

| Command or setting | Effect |
| --- | --- |
| `./run.sh` | Installs and serves GPT-2 with Atlas and DeepProve, and Qwen3 with Atlas. |
| `./run.sh --profiles atlas` | Installs GPT-2 and Qwen3 with Atlas. |
| `./run.sh --profiles gpt2` | Installs GPT-2 with Atlas only. |
| `./run.sh --install-only` | Installs and verifies the selected files, then exits without serving. |
| `./run.sh --port 8766` | Serves the lab at `http://127.0.0.1:8766`. Use an unused port if 8765 is busy. |
| `INFERENCE_LAB_DATA_DIR=/absolute/path ./run.sh` | Stores Python tools, native binaries, models, keys and runs in that directory. Keep the variable set when running `server.py` or `setup.py` directly against it. |

Compiled files, model weights and generated runs live outside Git under `.runtime/` by default. Preserve the data directory to reuse completed installations and verification keys. A fresh machine can run new proofs using its own registration. To check an existing export, supply the verification parameters trusted for that run. [Verify a downloaded bundle](README.md#verify-a-downloaded-bundle)

## Validate the installation

Run one real proof and the verification controls through the web server. Keep the server running in a separate terminal. Add `--port PORT` to the smoke command if you selected a nondefault port.

```sh
./.runtime/tools/bin/python -B smoke.py gpt2-atlas
./.runtime/tools/bin/python -B smoke.py gpt2-deepprove
./.runtime/tools/bin/python -B smoke.py qwen3-atlas
```

The DeepProve adapter calibrates its integer graph on the fixed 25-token sequence in [deepprove.rs](adapters/deepprove.rs). It selects that sequence before any demonstration prompt. The smoke script creates one run for each invocation using `The capital of France is` and a two-token budget. It expects the native verifier to accept the original proof and reject the controlled changes to the request or evidence. The exported output is in `.runtime/runs/`. The [README](README.md#change-the-claim-and-recheck-it) explains which changes the native proof check detects and which the application detects after authenticating the output.

To check the same sources with an empty runtime directory, select a new directory and run the installer there. This operation leaves the existing profiles and runs available.

```sh
INFERENCE_LAB_DATA_DIR="$PWD/.runtime/fresh-check" ./run.sh --install-only
INFERENCE_LAB_DATA_DIR="$PWD/.runtime/fresh-check" ./run.sh --port 8766
```

The `setup.py` entry point also supports using an already registered Qwen3 ONNX export with `--qwen3-model /path/to/export` and a pinned GPT-2 checkpoint with `--gpt2-checkpoint /path/to/checkpoint`. It checks the same reference digests before accepting either path. Use the interpreter selected by `./run.sh`, or provide a compatible Python via `--export-python` for manual setup.

## Verified platforms

- On macOS 27.2.1 with Apple Silicon, a blank project data directory received Python 3.12.14, newly compiled native adapters and fresh exports of both checkpoints. The build reused the Rust toolchains already present on the host. The final launcher recognized all three profiles. Each profile generated and verified a fresh proof. The GPT-2 Atlas run also passed all six alteration controls.
- On Ubuntu 24.04 ARM64 in a Linux container, a blank project data directory received Python, Rustup, both Rust toolchains, both compiled adapters and both model exports. The final launcher recognized all three profiles. GPT-2 Atlas generated and verified a fresh proof and passed the six alteration controls. The Ubuntu verifier also accepted the DeepProve and Qwen3 proof bundles generated on macOS using independently supplied reference keys.
- The launcher provides an x86-64 Linux path and instructions for running inside Ubuntu on WSL 2. The full installation and proof run on those platforms remain unverified.
