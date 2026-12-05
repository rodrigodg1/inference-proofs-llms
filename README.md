# Inference Proof Lab

Run a pretrained language model, inspect a real inference proof and verify its continuation with a separate process. The web app defaults to English. Select **PT-BR** to translate the interface and explanations while retaining the exact prompt, token IDs, continuation and proof.

## Install and run

Download or clone this repository and open a terminal in its root directory. Run the same command on macOS with Apple Silicon, on Linux with an x86-64 or ARM64 CPU, or inside Ubuntu on Windows Subsystem for Linux 2 (WSL 2).

```sh
./run.sh
```

The launcher installs the missing dependencies, builds Jolt Atlas and DeepProve, downloads GPT-2 and Qwen3, checks their fingerprints and starts the lab on loopback. It reuses the approved files on later launches. The first run needs internet access and disk space for weights, Python and Rust tools, and temporary build files. You can select a smaller installation with `./run.sh --profiles gpt2`. See the platform instructions, what the installer downloads and how to run the checks. [Reproduction guide](REPRODUCE.md)

Open [the local lab](http://127.0.0.1:8765). Choose **Qwen3-0.6B-Base / Jolt Atlas** if installed, set **New tokens** to `2`, and submit `The capital of France is`. Click **Generate proof**. The original verification is a separate action under **Verification**. Before a first proof, the selected profile registers its verification key. The application schedules one native worker at a time and uses three Rayon threads. The default port is `8765`. Use `./run.sh --port PORT` to change it.

The demo accepts a maximum of eight input positions, including every generated token except the last. It accepts one to three new tokens and may stop early at the model's end-of-text token. The service samples each native worker's resident memory once per second and stops a worker above 12 GiB, with a 20-minute limit per native call. These controls bound the workload on the tested 24 GB Mac. System load and memory allocated between samples affect total memory use. Each run directory under `.runtime/runs/` holds its exact prompt, public tensors, proof, measured costs and native logs. Treat these local files as you would the text entered into the application.

## Follow the computation

In **Pipeline**, select a stage to see its **Input** and **Output**. Follow a link on an output card to find the same value in the next stage. The Atlas input tensor groups prompt IDs, generated prefix IDs and padding. The verifier shows the prefix it rebuilt independently, the proof and public tensors it reads and the local key it loads. The run record stores the inputs of the latest verification attempt, including edits made to the test claim. Click **Follow live trace** to return to the newest event.

1. The pinned tokenizer converts raw prompt text to token IDs. The demo uses base models and treats the prompt as the start of text to continue. It applies no chat template.
2. The Atlas adapter drafts tokens using the same 14-fractional-bit graph it will prove. It then runs one causal forward pass over the prompt IDs and the generated prefix. The proof authenticates the resulting score tensor. The verifier reads each response row starting at the last prompt position and checks the maximum, choosing the lowest ID for ties. DeepProve's driver decodes the continuation and records a trace of its calibrated integer GPT-2 graph. Its adapter returns the public output after proving. The verified graph computes the highest-scoring ID at each position and can select any maximum if scores tie. [Jolt Atlas preprint](https://doi.org/10.48550/arXiv.2602.17452) [DeepProve at ACM CCS](https://doi.org/10.1145/3830454.3832622)
3. The trace supplies the witness, the intermediate values used to prove the graph's calculations. Atlas reports commitments to witness polynomials, graph-operation sumcheck arguments and a batched Dory opening. DeepProve reports the trace handoff and the phase that constructs its HyperKZG-based proof. The app shows observed graph sizes, actual Atlas input tensors and the events the adapters expose. The operation diagram explains embeddings, causal attention, matrix products and activations. It marks its formulas as illustrations because the adapters do not stream individual layer tensors. [Atlas proof implementation](https://github.com/ICME-Lab/jolt-atlas/blob/329b21efa6f6a74355e6096cf27c3e0cc7dfc226/jolt-atlas-core/src/onnx_proof/mod.rs) [DeepProve language-model driver](https://github.com/Lagrange-Labs/deep-prove/blob/9d1a53e2ef49ffa2c902b8689cd3c58057a4e662/zkml/src/model/llm.rs)
4. The independent verifier re-tokenizes the expected text, reconstructs the expected public inputs and reads a key from its local registry. It authenticates the public results, checks the ordered continuation IDs and decodes them again. Verification runs in a fresh process and does not run the model forward pass again. Atlas imports the pinned model graph and reads the local Dory key. DeepProve reads the local verification context and uses the pinned GPT-2 tokenizer to reconstruct the inputs and decode the output. The verifier must trust the tokenizer, the model registration, the reference key and the mathematical assumptions of the chosen construction.

The demo builds a local DeepProve test context. The upstream code calls `PCS::test_setup` when generating that context. Its measurements establish local operation with those parameters. The lab makes no production security or confidentiality claim. A valid proof checks the registered numerical calculation. It provides no evidence of factual correctness, server identity, when the calculation happened or whether this was the first use of that proof. [DeepProve context setup](https://github.com/Lagrange-Labs/deep-prove/blob/9d1a53e2ef49ffa2c902b8689cd3c58057a4e662/zkml/src/poly_commit/context.rs)

## Change the claim and recheck it

In **Verification**, select a scenario and click **Run verifier**. The app preserves the original run and shows both the final claim verdict and the status of the mathematical check.

| Change | Expected result |
| --- | --- |
| Expected prompt | A new token sequence fails the public input check. If two strings tokenize identically, the proof can still pass. The app separately compares raw text with the saved request. |
| Answer text | The original proof can pass. The verifier rejects text that differs from its own decoding of the authenticated IDs. |
| Output token IDs | Changing the last ID can leave the proof valid for the same input. The claimed ID then disagrees with the authenticated result. Changing an earlier ID can also change the expected input to the proved forward pass. |
| Claimed checkpoint revision | The proof can pass for the registered model. The app rejects a revision that differs from the trusted reference. |
| Last proof bit or verifier key | The verifier reads a modified copy. The proof encoding, proof equations or key may fail. |

## Verify a downloaded bundle

The **Proof & metrics** tab makes the proof, public input/output file and claim available as a ZIP archive. Extract it and provide the prompt, profile and token budget from the request you intended to verify.

```sh
unzip inference-RUN.zip -d bundle
./.runtime/tools/bin/python -B server.py verify bundle \
  --profile qwen3-atlas --prompt 'The capital of France is' --tokens 2
```

The command prints an acceptance or rejection record and returns exit status `0` on acceptance, `1` on rejection and `2` if it could not perform the check. It selects the verifier's local key for the profile, or accepts `--trusted-key PATH --key-sha256 DIGEST` using a fingerprint acquired independently of the proof sender. The archive contains no key. `server.py register --profile PROFILE` generates or opens the local reference key and prints its fingerprint and path. For a proof made with another registration, use the exact independently trusted key required for that run. A fingerprint printed in a claim does not by itself establish which model or setup you trust. Native adapter diagnostics are saved in `verifier.log` under the extracted directory.

## Measurements and checks

The app reports seconds, artifact bytes and the peak resident set size (RSS) returned by `wait4` for each native process. Peak RSS is a per-process measurement. For Atlas, the span between the start of the fixed-point forward pass and the start of witness commitment estimates inference plus trace preparation. Subtracting that interval from the combined native timer estimates proof construction. Trace timestamps have 0.1 s precision. The draft wall time is separate. DeepProve times its forward-pass call and proof call independently. Both systems report native verification time and separate process wall time. The file totals count the model or tokenizer files used by the verifier, the key, the proof and the public tensors. They exclude the executable, the ZIP headers and the application claim.

The comparison groups verified runs by the exact text and token budget. GPT-2 starts from the same SafeTensors checkpoint for both engines. Atlas's fixed-point export and DeepProve's calibrated integer graph can produce different continuations. The table describes measured configurations. It does not isolate changes caused by the proof systems alone.

The local validation used macOS 27.2.1 on an Apple M4 Pro with 24 GB, Python 3.14.7 for the server, Python 3.12.14 for model export and the pinned Rust toolchains. The GPT-2 export and DeepProve build were prepared locally. The test reused a digest-matched Qwen3 export and an existing Atlas binary that matched the pinned build manifest. The following control uses one run with the default decoding rules and no sampling seed. Times vary with load and key registration.

```sh
# Run with the lab server idle.
./.runtime/tools/bin/python -B smoke.py gpt2-atlas
./.runtime/tools/bin/python -B smoke.py gpt2-deepprove
./.runtime/tools/bin/python -B smoke.py qwen3-atlas
```

The smoke check generates one proof for a two-token continuation, verifies the original, reruns the verifier for each change and checks the original again. For a browser check, change language while a run is active and confirm that the prompt, output IDs and pending verification edit keep their original values. Open the stages and compare the observed native trace with the labeled operation diagram. Shorten the prompt and run again if the tokenizer exceeds the eight-position limit.

For `The capital of France is` with a two-token budget, all three configurations passed native verification in the local check. Each continuation began with a space. These are individual runs on the tested host.

| Profile | Output | Inference and proof (s) | Native verification (s) | Proof (B) | Prover peak RSS (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| GPT-2 / Jolt Atlas | ` the capital` | 27.801 | 3.423 | 2,210,711 | 4.099 |
| GPT-2 / DeepProve | ` now the` | 41.075 | 0.820 | 7,036,213 | 6.667 |
| Qwen3-0.6B-Base / Jolt Atlas | ` Paris.` | 66.923 | 13.170 | 7,134,069 | 8.048 |

The GPT-2 checks on both engines rejected the changed prompt, text, output ID, reference revision, proof and key. The successful mathematical checks paired with rejected text, output ID and revision claims appear as separate results in the interface. Local browser checks exercised language switching, preservation of edited text, and the layout at desktop and 390 px viewport widths. Artifact downloads for the Qwen3 and DeepProve runs matched the recorded proof and public I/O hashes.
