//! One registered language-model forward pass. Prover and verifier use separate processes.
mod proof_progress;
use anyhow::{anyhow, bail, ensure, Context, Result};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use atlas_onnx_import::fixtures::{inputs_with_ids, standard_bindings, GOLDEN_SEED};
use atlas_onnx_import::ImportedModel;
use atlas_trace::{trace::ModelExecutionIO, Model, Tensor};
use jolt_atlas_core::{
    loader::{load_imported, RunArgs},
    onnx_proof::{
        proof_serialization::serialize_proof, AtlasProverPreprocessing, AtlasSharedPreprocessing,
        AtlasVerifierPreprocessing, Blake2bTranscript, DoryScheme, Fr, ONNXProof,
    },
};
use joltworks::poly::commitment::dory::DoryVerifierSetup;
use serde_json::json;
use std::{
    env, fs,
    io::{self, BufRead, BufReader, BufWriter, Read, Write},
    path::Path,
    time::Instant,
};
use tokenizers::Tokenizer;

type Proof = ONNXProof<Fr, Blake2bTranscript, DoryScheme>;
type Key = AtlasVerifierPreprocessing<Fr, DoryScheme>;
const MAX_CAPACITY: usize = 128;
const MAX_IO_BYTES: usize = 192 * 1024 * 1024;
const MAX_PROOF_BYTES: u64 = 64 * 1024 * 1024;

fn tokenizer(model: &Path) -> Result<Tokenizer> {
    Tokenizer::from_file(model.join("tokenizer.json")).map_err(|e| anyhow!("{e}"))
}

fn end_token(tok: &Tokenizer) -> Result<u32> {
    tok.token_to_id("<|endoftext|>").or_else(|| tok.token_to_id("<eos>"))
        .context("Missing registered end token.")
}

fn capacity(value: &str) -> Result<usize> {
    let n: usize = value.parse()?;
    ensure!(
        (8..=MAX_CAPACITY).contains(&n) && n.is_power_of_two(),
        "Expected a power of two from 8 to {MAX_CAPACITY}."
    );
    Ok(n)
}

fn load_graph(model: &Path, length: usize) -> Result<ImportedModel> {
    let path = model.join("network.onnx");
    let imported = load_imported(
        path.to_str().context("Expected a UTF-8 path.")?,
        &RunArgs::new(standard_bindings(length)),
    );
    let names: Vec<_> = imported
        .input_descriptors
        .iter()
        .map(|d| d.name.as_str())
        .collect();
    ensure!(
        names == ["input_ids", "attention_mask", "position_ids"]
            || names == ["input_ids", "attention_mask"]
            || names == ["input_ids"],
        "Unexpected model inputs: {names:?}"
    );
    ensure!(
        imported.model.scale().log2() == 14,
        "The registered model uses 14 fractional bits."
    );
    ensure!(
        imported.model.outputs().len() == 1,
        "Expected one logits tensor."
    );
    let dims = imported.model.raw_dims(imported.model.outputs()[0]);
    ensure!(
        dims.len() == 3 && dims[0] == 1 && dims[1] == length && matches!(dims[2], 64 | 128 | 256 | 50257 | 151936 | 262144),
        "Unexpected logical score dimensions: {dims:?}"
    );
    Ok(imported)
}

fn model_inputs(
    graph: &ImportedModel,
    prefix: &[u32],
    length: usize,
    eos: u32,
) -> Result<Vec<Tensor<i32>>> {
    ensure!(
        !prefix.is_empty() && prefix.len() <= length,
        "The prefix must fit in the chosen context."
    );
    ensure!(
        prefix
            .iter()
            .all(|&id| (id as usize) < graph.model.raw_dims(graph.model.outputs()[0])[2]),
        "Token outside the model vocabulary."
    );
    let mut ids: Vec<i32> = prefix.iter().map(|&id| id as i32).collect();
    ids.resize(length, eos as i32);
    Ok(inputs_with_ids(graph, &ids, GOLDEN_SEED))
}

fn prepare_forward_pass(
    model: &Path,
    length: usize,
    prefix: &[u32],
    show_inputs: bool,
) -> Result<(AtlasSharedPreprocessing, Vec<Tensor<i32>>)> {
    eprintln!("  Loading the registered model graph for {length} positions.");
    let graph = load_graph(model, length)?;
    let eos = end_token(&tokenizer(model)?)?;
    let inputs = model_inputs(&graph, prefix, length, eos)?;
    if show_inputs {
        let model = &graph.model;
        let dims = model.raw_dims(model.outputs()[0]);
        eprintln!("  Loaded {} graph nodes, {} fractional bits. Public output: scores with shape {dims:?} [batch, position, token ID].",
                  model.graph().nodes.len(), model.scale().log2());
        for (descriptor, tensor) in graph.input_descriptors.iter().zip(&inputs) {
            eprintln!(
                "    {} ({:?}) = {:?}",
                descriptor.name,
                descriptor.kind,
                tensor.data()
            );
        }
        eprintln!("  The next-token decision reads row {} (zero-based, last prompt or generated token) and compares {} scores.", prefix.len() - 1, dims[2]);
    }
    Ok((AtlasSharedPreprocessing::preprocess(graph.model), inputs))
}

fn prefix_scores<'a>(
    model: &Model,
    execution: &'a ModelExecutionIO,
    expected: &[Tensor<i32>],
    prefix_len: usize,
    length: usize,
) -> Result<&'a [i32]> {
    let graph = model.graph();
    ensure!(
        execution.inputs == expected,
        "The proof inputs differ from the expected prompt, mask or positions."
    );
    ensure!(
        execution
            .input_indices
            .iter()
            .copied()
            .eq(graph.inputs.iter().map(|id| id.index()))
            && execution
                .output_indices
                .iter()
                .copied()
                .eq(graph.outputs.iter().map(|id| id.index())),
        "Unexpected graph input/output indices."
    );
    ensure!(
        graph.outputs.len() == 1 && execution.outputs.len() == 1,
        "Expected one logits tensor."
    );
    last_scores(model, &execution.outputs[0], prefix_len, length)
}

fn last_scores<'a>(
    model: &Model,
    logits: &'a Tensor<i32>,
    prefix_len: usize,
    length: usize,
) -> Result<&'a [i32]> {
    let output = model.outputs()[0];
    let raw = model.raw_dims(output);
    ensure!(
        raw.len() == 3
            && raw[0] == 1
            && raw[1] == length
            && logits.dims() == model.physical_dims(output),
        "Unexpected logits shape."
    );
    // Atlas can pad the storage width to a power of two. Those extra columns are not tokens.
    let start = (prefix_len - 1) * logits.dims()[2];
    logits
        .data()
        .get(start..start + raw[2])
        .context("Missing last real logits row.")
}

// Speculative decoding only. Acceptance independently verifies Atlas and recomputes
// each constrained decision using the authenticated output tensor.
fn draft_plan(model: &Path, length: usize) -> Result<()> {
    let (prefix, choices): (Vec<u32>, Vec<Vec<u32>>) = serde_json::from_reader(io::stdin().lock())?;
    ensure!(!prefix.is_empty() && (2..=16).contains(&choices.len()));
    ensure!(choices.iter().all(|c| !c.is_empty() && prefix.len()+c.len()-1 <= length));
    let graph = load_graph(model, length)?;
    let eos = end_token(&tokenizer(model)?)?;
    let mut ids = Vec::new();
    let mut candidates = choices.clone();
    let mut branches = Vec::new();
    while candidates.len() > 1 {
        let pos = ids.len();
        ensure!(candidates.iter().all(|c| pos < c.len()), "Expected prefix-free choices.");
        let mut eligible: Vec<_> = candidates.iter().map(|c| c[pos]).collect();
        eligible.sort_unstable();
        eligible.dedup();
        let mut winner = eligible[0];
        if eligible.len() > 1 {
            let mut query = prefix.clone();
            query.extend_from_slice(&ids);
            let trace = graph.model.trace(&model_inputs(&graph, &query, length, eos)?)?;
            let row = last_scores(&graph.model, trace.output(graph.model.outputs()[0]), query.len(), length)?;
            let mut scores = std::collections::BTreeMap::new();
            for id in eligible {
                ensure!((id as usize) < row.len());
                scores.insert(id.to_string(), row[id as usize]);
                if row[id as usize] > row[winner as usize] { winner = id; }
            }
            branches.push(json!({"position":pos, "eligibleScores":scores}));
        }
        ids.push(winner);
        candidates.retain(|c| c[pos] == winner);
    }
    println!("{}", json!({"tokenIds":candidates[0], "branches":branches}));
    Ok(())
}

fn greedy_token(row: &[i32]) -> (usize, i32) {
    // Scanning in token-ID order selects the lowest ID if scores tie.
    let mut winner = 0;
    for id in 1..row.len() {
        if row[id] > row[winner] {
            winner = id;
        }
    }
    (winner, row[winner])
}

// Evaluate the same transcript as the proof and read the requested publisher
// columns from the original output head. This path performs no proving.
fn reference_plan(model: &Path, length: usize) -> Result<()> {
    let (transcript, prefix_len, choices): (Vec<u32>, usize, Vec<Vec<u32>>) =
        serde_json::from_reader(io::stdin().lock())?;
    ensure!(prefix_len > 0 && prefix_len <= transcript.len() && transcript.len() <= length);
    let graph = load_graph(model, length)?;
    let eos = end_token(&tokenizer(model)?)?;
    let trace = graph.model.trace(&model_inputs(&graph, &transcript, length, eos)?)?;
    let logits = trace.output(graph.model.outputs()[0]);
    let mut candidates = choices;
    let mut branches = Vec::new();
    for pos in 0..=transcript.len()-prefix_len {
        if candidates.len() == 1 { break; }
        ensure!(!candidates.is_empty() && candidates.iter().all(|c| c.len() > pos));
        let eligible: std::collections::BTreeSet<_> = candidates.iter().map(|c| c[pos]).collect();
        let row = last_scores(&graph.model, logits, prefix_len + pos, length)?;
        let mut winner = *eligible.first().context("Empty plan grammar.")?;
        if eligible.len() > 1 {
            let mut scores = std::collections::BTreeMap::new();
            for token in eligible {
                let score = row.get(token as usize).context("Invalid reference token.")?;
                scores.insert(token.to_string(), *score);
                if *score > row[winner as usize] { winner = token; }
            }
            branches.push(json!({"position":pos,"eligibleScores":scores}));
        }
        candidates.retain(|c| c[pos] == winner);
    }
    ensure!(candidates.len() == 1, "The reference transcript does not resolve a complete alternative.");
    println!("{}", json!({"tokenIds":candidates[0], "branches":branches}));
    Ok(())
}

// Preview uses the same fixed-point graph, padding and greedy selection as the prover.
// Keep its weights in memory until the prefix outgrows the current graph.
fn preview(model: &Path, mut prefix: Vec<u32>, budget: usize, stream: bool, fixed_capacity: bool) -> Result<()> {
    ensure!(
        !prefix.is_empty() && prefix.len() <= MAX_CAPACITY,
        "Invalid prompt length."
    );
    ensure!(
        (1..=MAX_CAPACITY - prefix.len() + 1).contains(&budget),
        "Preview exceeds the context limit."
    );
    let tok = tokenizer(model)?;
    let eos = end_token(&tok)?;
    let positions = if fixed_capacity { prefix.len() + budget - 1 } else { prefix.len() };
    let mut length = positions.next_power_of_two().max(8);
    let mut graph = load_graph(model, length)?;
    let mut generated = Vec::with_capacity(budget);
    for _ in 0..budget {
        if prefix.len() > length {
            drop(graph);
            length = prefix.len().next_power_of_two();
            graph = load_graph(model, length)?;
        }
        let inputs = model_inputs(&graph, &prefix, length, eos)?;
        let trace = graph.model.trace(&inputs)?;
        let logits = trace.output(graph.model.outputs()[0]);
        let scores = last_scores(&graph.model, logits, prefix.len(), length)?;
        let (winner, score) = greedy_token(scores);
        let token = winner as u32;
        ensure!(
            tok.id_to_token(token).is_some(),
            "Generated an unmapped token ID."
        );
        if stream {
            println!(
                "{}",
                json!({"tokenId":token, "score":score, "prefixLength":prefix.len(),
                                  "positions":length, "scoresCompared":scores.len()})
            );
            io::stdout().flush()?;
        }
        generated.push(token);
        prefix.push(token);
        if token == eos {
            break;
        }
    }
    if !stream {
        println!("{}", json!({"tokenIds":generated}));
    }
    Ok(())
}

// A single tokenizer serves the entire live preview. A character split across tokens is
// shown only when the decoder has received the bytes needed to display it.
fn decode_stream(model: &Path) -> Result<()> {
    let tok = tokenizer(model)?;
    let mut decoder = tok.decode_stream(true);
    let mut text = String::new();
    let mut output = io::stdout().lock();
    for request in io::stdin().lock().lines() {
        let ids: Vec<u32> = serde_json::from_str(&request?)?;
        for id in ids {
            ensure!(
                tok.id_to_token(id).is_some(),
                "Generated an unmapped token ID."
            );
            if let Some(fragment) = decoder.step(id).map_err(|e| anyhow!("{e}"))? {
                text.push_str(&fragment);
            }
        }
        writeln!(output, "{}", json!({"text":text}))?;
        output.flush()?;
    }
    Ok(())
}

fn bounded_reader(path: &Path, max: u64) -> Result<BufReader<fs::File>> {
    let metadata = path
        .symlink_metadata()
        .with_context(|| format!("Cannot read {}", path.display()))?;
    ensure!(
        metadata.is_file() && metadata.len() <= max,
        "Invalid or oversized file: {}",
        path.display()
    );
    Ok(BufReader::new(fs::File::open(path)?))
}

fn register(model: &Path, length: usize, output: &Path) -> Result<()> {
    let graph = load_graph(model, length)?;
    let shared = AtlasSharedPreprocessing::preprocess(graph.model);
    let pp = AtlasProverPreprocessing::new(shared);
    let key = Key::from(&pp);
    let mut writer = BufWriter::new(fs::File::create_new(output)?);
    key.generators.serialize_compressed(&mut writer)?;
    writer.flush()?;
    Ok(())
}

fn prove(model: &Path, length: usize, prefix: &[u32], directory: &Path) -> Result<()> {
    let loading = Instant::now();
    let (shared, inputs) = prepare_forward_pass(model, length, prefix, true)?;
    let pp = AtlasProverPreprocessing::new(shared);
    let prepare_s = loading.elapsed().as_secs_f64();
    let started = Instant::now();
    let (proof, execution, _) = Proof::prove(&pp, &inputs);
    let seconds = started.elapsed().as_secs_f64();
    let scores = prefix_scores(pp.model(), &execution, &inputs, prefix.len(), length)?;
    let (id, score) = greedy_token(scores);
    let bytes = serialize_proof(&proof)?;
    eprintln!("  Serialized {} bytes of proof: {} polynomial commitments and {} sumcheck proof entries in the operation proof map.",
              bytes.len(), proof.commitments.len(), proof.proofs.len());
    fs::create_dir(directory)?;
    fs::write(directory.join("proof.bin"), &bytes)?;
    let mut writer = BufWriter::new(fs::File::create_new(directory.join("io.bin"))?);
    bincode::serde::encode_into_std_write(&execution, &mut writer, bincode::config::standard())?;
    writer.flush()?;
    println!(
        "{}",
        json!({"tokenId":id,"score":score,"prepareSeconds":prepare_s,"proveSeconds":seconds,"proofBytes":bytes.len()})
    );
    Ok(())
}

fn verify(
    model: &Path,
    length: usize,
    prefix: &[u32],
    directory: &Path,
    trusted_key: &Path,
    all_rows: bool,
) -> Result<()> {
    let (shared, inputs) = prepare_forward_pass(model, length, prefix, false)?;
    let mut reader = bounded_reader(&directory.join("io.bin"), MAX_IO_BYTES as u64)?;
    let execution: ModelExecutionIO = bincode::serde::decode_from_std_read(
        &mut reader,
        bincode::config::standard().with_limit::<MAX_IO_BYTES>(),
    )?;
    ensure!(
        reader.fill_buf()?.is_empty(),
        "Unexpected bytes after the public model output."
    );
    let scores = prefix_scores(shared.model(), &execution, &inputs, prefix.len(), length)?;
    let winners = if all_rows {
        (1..=prefix.len())
            .map(|n| last_scores(shared.model(), &execution.outputs[0], n, length)
                .map(|row| greedy_token(row).0))
            .collect::<Result<Vec<_>>>()?
    } else {
        Vec::new()
    };
    eprintln!("  Public token IDs, attention mask, positions and output dimensions match the expected graph and prefix.");
    let mut key_reader = bounded_reader(trusted_key, 4 * 1024 * 1024)?;
    let generators = DoryVerifierSetup::deserialize_compressed(&mut key_reader)?;
    ensure!(
        key_reader.fill_buf()?.is_empty(),
        "Unexpected bytes after the registered key."
    );
    let key = Key { generators, shared };
    eprintln!(
        "  Loaded the independently registered verification key from {}.",
        trusted_key.display()
    );
    let mut proof_reader = bounded_reader(&directory.join("proof.bin"), MAX_PROOF_BYTES)?;
    let proof = Proof::deserialize_compressed(&mut proof_reader)?;
    ensure!(
        proof_reader.fill_buf()?.is_empty(),
        "Unexpected bytes after the proof."
    );
    let started = Instant::now();
    proof
        .verify(&key, &execution, None)
        .map_err(|e| anyhow!("Atlas rejected the proof: {e:?}"))?;
    let seconds = started.elapsed().as_secs_f64();
    if all_rows {
        println!("{}", json!({"rowWinners": winners, "verifySeconds": seconds}));
        return Ok(());
    }
    let (id, score) = greedy_token(scores);
    eprintln!("  Proof accepted. The verifier compared {} authenticated scores at row {} and selected ID {id} (raw fixed-point score {score}).",
              scores.len(), prefix.len() - 1);
    println!(
        "{}",
        json!({"tokenId":id,"score":score,"verifySeconds":seconds})
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    if matches!(
        args.first().map(String::as_str),
        Some("register" | "prove" | "verify")
    ) {
        proof_progress::listen()?;
    }
    let stdin = io::stdin();
    match args.as_slice() {
        [cmd, model] if cmd == "encode" => {
            let mut prompt = String::new();
            stdin.lock().read_to_string(&mut prompt)?;
            let tok = tokenizer(Path::new(model))?;
            let encoded = tok.encode(prompt, false).map_err(|e| anyhow!("{e}"))?;
            let eos = end_token(&tok)?;
            println!(
                "{}",
                json!({"ids":encoded.get_ids(),"pieces":encoded.get_tokens(),"eos":eos})
            );
        }
        [cmd, model] if cmd == "decode-stream" => decode_stream(Path::new(model))?,
        [cmd, model] if cmd == "decode" => {
            let ids: Vec<u32> = serde_json::from_reader(stdin.lock())?;
            let tok = tokenizer(Path::new(model))?;
            ensure!(
                ids.iter().all(|&id| tok.id_to_token(id).is_some()),
                "Generated an unmapped token ID."
            );
            let answer = tok.decode(&ids, true).map_err(|e| anyhow!("{e}"))?;
            println!("{}", json!({"text":answer}));
        }
        [cmd, model, length] if cmd == "draft-plan" => draft_plan(Path::new(model), capacity(length)?)?,
        [cmd, model, length] if cmd == "reference-plan" => reference_plan(Path::new(model), capacity(length)?)?,
        [cmd, model, length, path] if cmd == "register" => {
            register(Path::new(model), capacity(length)?, Path::new(path))?
        }
        [cmd, model, budget] if matches!(cmd.as_str(), "preview" | "preview-steps" | "draft-response") => {
            let ids: Vec<u32> = serde_json::from_reader(stdin.lock())?;
            preview(
                Path::new(model),
                ids,
                budget.parse()?,
                cmd == "preview-steps",
                cmd == "draft-response",
            )?;
        }
        [cmd, model, length, path] if cmd == "prove" => {
            let ids: Vec<u32> = serde_json::from_reader(stdin.lock())?;
            prove(Path::new(model), capacity(length)?, &ids, Path::new(path))?;
        }
        [cmd, model, length, path, key] if cmd == "verify" || cmd == "verify-response" => {
            let ids: Vec<u32> = serde_json::from_reader(stdin.lock())?;
            verify(
                Path::new(model),
                capacity(length)?,
                &ids,
                Path::new(path),
                Path::new(key),
                cmd == "verify-response",
            )?;
        }
        _ => bail!("Use example.py for the interactive prompt and proof verification."),
    }
    Ok(())
}
