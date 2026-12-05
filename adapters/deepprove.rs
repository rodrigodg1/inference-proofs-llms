//! One GPT-2 next-token step with a separately registered DeepProve verifier.
use anyhow::{Context, Result, bail, ensure};
use ark_bn254::{Bn254, Fr};
use dp_crypto::arkyper::{HyperKZG, transcript::blake3::Blake3Transcript};
use serde_json::json;
use std::{
    env,
    fs::File,
    io::{self, BufReader, BufWriter, Write},
    path::Path,
    time::Instant,
};
use tenstore::GenStore;
use zkml::{
    Element, ProverContext, Shape,
    model::{
        llm::{Driver, LLMProof, LLMVerifierContext},
        transform::{ModelTransform, impls::gpt2rmsnorm::GPT2RMSNorm},
    },
    parser::{
        PipelineConfig,
        gguf::RawGGUF,
        llm::{Token, models::gpt2::GPT2},
        safe::RawSafeTensors,
    },
    quantization::{InferenceObserver, ToElement},
};

type Pcs = HyperKZG<Bn254>;
type Receipt = LLMProof<Fr, Pcs>;
type Key = LLMVerifierContext<Fr, Pcs>;
const VOCAB: u32 = 50257;
// GPT-2 token IDs for the independent calibration sentence in COMPARISON.md.
const CALIBRATION: [u32; 25] = [
    464, 5888, 9808, 319, 3321, 13, 317, 9173, 460, 804, 510, 257, 1573, 287, 262, 22155, 290, 788,
    1441, 262, 1492, 284, 262, 18316, 13,
];

fn write_file(path: &Path, data: &impl serde::Serialize) -> Result<()> {
    let mut out = BufWriter::new(File::create_new(path)?);
    rmp_serde::encode::write_named(&mut out, data)?;
    out.flush()?;
    Ok(())
}

fn inputs() -> Result<Vec<u32>> {
    let ids: Vec<u32> = serde_json::from_reader(io::stdin().lock())?;
    ensure!(
        (1..=128).contains(&ids.len()) && ids.iter().all(|id| *id < VOCAB),
        "Invalid GPT-2 prefix."
    );
    Ok(ids)
}

fn model(weights: &str) -> Result<Driver<Element>> {
    let sample = CALIBRATION.iter().map(|&id| id as f32).collect();
    let policy = PipelineConfig::new()
        .with_input_shapes(vec![Shape::from(vec![CALIBRATION.len()])])
        .with_strategy(InferenceObserver::new_with_representative_input(vec![
            vec![sample],
        ]));
    let source = Path::new(weights);
    let raw = if source.is_dir() {
        let data = RawSafeTensors::new(
            source.join("model.safetensors"),
            source.join("tokenizer.json"),
            source.join("config.json"),
        );
        let mut driver = Driver::load_from_model(GPT2::new(), &data, Some(130))?;
        // The upstream GPT-2 transform gives the separately scaled output projection
        // its own commitment identifier while folding LayerNorm into adjacent operations.
        driver.model = GPT2RMSNorm.apply(driver.model)?;
        driver
    } else {
        Driver::load_from_model(GPT2::new(), &RawGGUF::new(source), Some(130))?
    };
    let (driver, _) = raw.into_provable_llm_with_strategy(policy)?;
    Ok(driver)
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [action, weights, keys] if action == "register" => {
            eprintln!("  Registering the trusted GPT-2 graph and its HyperKZG parameters.");
            let driver = model(weights)?;
            let (pk, vk) = driver.context::<Fr, Pcs>()?;
            let file = File::create_new(Path::new(keys).join("prover.pk.zst"))?;
            let mut encoder = zstd::Encoder::new(BufWriter::new(file), 3)?;
            rmp_serde::encode::write_named(&mut encoder, &(&driver, &pk))?;
            encoder.finish()?.flush()?;
            write_file(&Path::new(keys).join("verifier.vk"), &vk)?;
            println!("{}", json!({"registered":true}));
        }
        [action, pk, dest, rest @ ..] if (action == "prove" && rest.is_empty())
            || (action == "prove-response" && rest.len() == 1) => {
            let ids = inputs()?;
            let budget: usize = match rest.first() {
                Some(value) => value.parse()?,
                None => 1,
            };
            ensure!((1..=129 - ids.len()).contains(&budget), "Invalid response budget.");
            let started = Instant::now();
            eprintln!("  DeepProve is loading the registered GPT-2 graph and proving parameters.");
            let compressed = zstd::Decoder::new(File::open(pk)?)?;
            let (mut driver, prover): (Driver<Element>, ProverContext<Fr, Pcs>) =
                rmp_serde::from_read(BufReader::new(compressed))?;
            // The upstream driver regenerates a padded trace after decoding. This budget
            // leaves exactly the supplied prefix in that trace for one next-token decision.
            driver.with_max_context(ids.len() + budget - 1);
            let prepare_s = started.elapsed().as_secs_f64();
            eprintln!(
                "  Loaded {} graph nodes and {} vocabulary entries. The next-token decision uses output row {}.",
                driver.model.graph().nodes().count(),
                driver.vocab_size(),
                ids.len() - 1
            );
            let tokens = ids.iter().copied().map(Token::from).collect::<Vec<_>>();
            eprintln!(
                "  Running the quantized GPT-2 forward pass for {} input IDs.",
                ids.len()
            );
            let started = Instant::now();
            let input = driver.tokens_to_tensor(&tokens)?;
            let trace = driver.run_elements(input, &mut GenStore::default())?;
            let inference_s = started.elapsed().as_secs_f64();
            eprintln!("  Constructing the DeepProve proof with HyperKZG.");
            let started = Instant::now();
            let (proof, io) = driver.prove(&prover, trace)?;
            let prove_s = started.elapsed().as_secs_f64();
            let token_id = io.output[0].data()[ids.len() - 1].to_element();
            let dir = Path::new(dest);
            // Separate files allow the reader to measure proof and public I/O bytes using the same rule as Atlas.
            write_file(&dir.join("proof.bin"), &proof)?;
            write_file(&dir.join("io.bin"), &io)?;
            if action == "prove-response" {
                let mut generated = Vec::new();
                for field in io.output[0].data().iter().skip(ids.len() - 1).take(budget) {
                    let id = field.to_element();
                    ensure!((0..VOCAB as i64).contains(&id) && **field == Fr::from(id as u32),
                            "Invalid generated GPT-2 token.");
                    generated.push(id);
                    if id == 50256 { break; }
                }
                println!("{}", json!({"tokenIds":generated,"prepareSeconds":prepare_s,
                    "inferenceSeconds":inference_s,"proofOnlySeconds":prove_s}));
                return Ok(());
            }
            println!(
                "{}",
                json!({"tokenId":token_id,"prepareSeconds":prepare_s,"inferenceSeconds":inference_s,"proofOnlySeconds":prove_s})
            );
        }
        [action, key_path, directory] if action == "verify" || action == "verify-response" => {
            let ids = inputs()?;
            let key: Key = rmp_serde::from_read(BufReader::new(File::open(key_path)?))?;
            let dir = Path::new(directory);
            let Receipt { proof, io } = Receipt {
                proof: rmp_serde::from_read(BufReader::new(File::open(dir.join("proof.bin"))?))?,
                io: rmp_serde::from_read(BufReader::new(File::open(dir.join("io.bin"))?))?,
            };
            ensure!(
                io.input.len() == 1 && io.output.len() == 1,
                "Unexpected public tensors."
            );
            let actual = io.input[0].data();
            let scores = io.output[0].data();
            let width = actual.len();
            ensure!(
                width == ids.len() || width == ids.len().next_power_of_two(),
                "Unexpected public input length."
            );
            ensure!(
                actual
                    .iter()
                    .zip(&ids)
                    .all(|(value, id)| **value == Fr::from(*id))
                    && actual[ids.len()..]
                        .iter()
                        .all(|value| **value == Fr::from(0u32)),
                "Public input differs from the expected token IDs or padding."
            );
            ensure!(scores.len() == width, "Unexpected output length.");
            let mut winners = Vec::new();
            if action == "verify-response" {
                for field in scores.iter().take(ids.len()) {
                    let id = field.to_element();
                    ensure!((0..VOCAB as i64).contains(&id) && **field == Fr::from(id as u32),
                            "Invalid GPT-2 output token.");
                    winners.push(id);
                }
            }
            let field = scores
                .get(ids.len() - 1)
                .context("Missing next-token decision.")?;
            let id = field.to_element();
            ensure!(
                (0..VOCAB as i64).contains(&id) && **field == Fr::from(id as u32),
                "Invalid GPT-2 output token."
            );
            let started = Instant::now();
            eprintln!(
                "  Matched {} public input IDs and {} padding positions. Verifying the proof against the registered graph.",
                ids.len(),
                width - ids.len()
            );
            zkml::verify::<_, Blake3Transcript, _>(&key.verifier_ctx, proof, io)?;
            if action == "verify-response" {
                println!("{}", json!({"rowWinners":winners,"verifySeconds":started.elapsed().as_secs_f64()}));
                return Ok(());
            }
            println!(
                "{}",
                json!({"tokenId":id,"verifySeconds":started.elapsed().as_secs_f64(),"publicInputPositions":width})
            );
        }
        _ => bail!(
            "Use register MODEL KEY_DIRECTORY, prove PROVING_BUNDLE OUTPUT_DIRECTORY or verify TRUSTED_KEY DIRECTORY. Supply token IDs on stdin for proving and verification."
        ),
    }
    Ok(())
}
