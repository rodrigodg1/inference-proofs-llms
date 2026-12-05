//! Print stage entries emitted by the pinned Atlas implementation.
use std::time::Instant;
use tracing::{span, Metadata, Subscriber};
use tracing_subscriber::{layer::Context, prelude::*, Layer};

struct AtlasStages(Instant);

fn stage(name: &str) -> Option<&'static str> {
    Some(match name {
        "AtlasSharedPreprocessing::preprocess" => "Checking the graph for operations Atlas can prove.",
        "AtlasProverPreprocessing::gen" => "Preparing the Dory commitment parameters for this graph.",
        "ONNXProof::prove" => "Running the fixed-point forward pass and recording the intermediate tensors.",
        "ONNXProof::commit_witness_polynomials" => "Committing to polynomials that encode intermediate values from this execution.",
        "ONNXProof::iop" => "Building sumcheck proofs for graph operations, working from the output back to the inputs.",
        "ONNXProof::prove_reduced_openings" => "Combining polynomial evaluation claims for the batched Dory opening proof.",
        "ONNXProof::verify" => "Binding the supplied inputs to the proof transcript and checking the claimed output scores.",
        "ONNXProof::verify_iop" => "Checking the proofs for the graph operations.",
        "ONNXProof::verify_reduced_openings" => "Checking the batched evaluation claims against the polynomial commitments.",
        _ => return None,
    })
}

impl<S: Subscriber> Layer<S> for AtlasStages {
    fn enabled(&self, meta: &Metadata<'_>, _: Context<'_, S>) -> bool {
        meta.target().starts_with("jolt_atlas_core::onnx_proof") && stage(meta.name()).is_some()
    }

    fn on_new_span(&self, attrs: &span::Attributes<'_>, _: &span::Id, _: Context<'_, S>) {
        if let Some(message) = stage(attrs.metadata().name()) {
            eprintln!(
                "  [Atlas +{:.1}s] {message}",
                self.0.elapsed().as_secs_f64()
            );
        }
    }
}

pub fn listen() -> anyhow::Result<()> {
    tracing::subscriber::set_global_default(
        tracing_subscriber::registry().with(AtlasStages(Instant::now())),
    )?;
    Ok(())
}
