"""Pinned pretrained checkpoints and filesystem layout for the example."""
from dataclasses import dataclass
from pathlib import Path

DEEP_REVISION = "9d1a53e2ef49ffa2c902b8689cd3c58057a4e662"
DEEP_WEIGHTS = "361dc033763f6698a5b21204692f5aec0622102796115c0392f1acb167ae1de4"
DEEP_BINARY = "deepprove-gpt2"
GPT2_SOURCE = {
    "config.json": "0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4",
    "model.safetensors": "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
    "tokenizer.json": "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
}


@dataclass(frozen=True)
class Model:
    repository: str
    revision: str
    files: dict[str, str]


PANEL_CHECKPOINTS = {
    "qwen3": Model("Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd", {
        "config.json":"504a6b58c4271583724e66584b6b7698aea18450209df6b2f7582df0e89cee59",
        "model.safetensors":"cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba",
        "tokenizer.json":"c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    }),
    "gemma3": Model("google/gemma-3-270m-it", "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3", {
        "config.json":"8983343e5bfbf8e336d222a522a1d781443491e9de2d081b8856f8fd26ab6046",
        "model.safetensors":"700b710a9a99c295ed546647aa81cacf9f81f4c573ea2be613a0e2517a44afab",
        "tokenizer.json":"7d4046bf0505a327dd5a0abbb427ecd4fc82f99c2ceaa170bc61ecde12809b0c",
    }),
}

MODELS = {
    "qwen3": Model(PANEL_CHECKPOINTS["qwen3"].repository, PANEL_CHECKPOINTS["qwen3"].revision, {
        "network.onnx":"cdd2fe93117fe0615f5538a2535c32ebc0cd0f16044073a8c56b3bf661ccf7e4",
        "model.onnx_data":"6df05998c8654a9121b3376ecc0282570e716a49091ea2e2bd9a40109da39eb4",
        "tokenizer.json":"c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    }),
    "qwen2": Model("Qwen/Qwen2-0.5B", "91d2aff3f957f99e4c74c962f2f408dcc88a18d8", {
        "network.onnx": "10cf5ed20136adfba9fa29abc5239c1a76c438bb3d50e6c3a31b10c89da6a6a5",
        "model.onnx_data": "c3cf4e9feeff0c60a640fad6e4e081578cb756263fc2d748951f3bf777348a4e",
        "tokenizer.json": "bcfe42da0a4497e8b2b172c1f9f4ec423a46dc12907f4349c55025f670422ba9",
    }),
    "gpt2": Model("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e", {
        "network.onnx": "40bba2b4e668c5c8fc4a013f9662182370c414d3c4b633b9e2e6df1e34d49994",
        "tokenizer.json": "1fe93b6152957cf9cfd6d89002467f789ce8b3f3e000b3a2edf27c808ddd0b9e",
    }),
}

PROFILES = {
    "qwen2-atlas": ("qwen2", "atlas", "safetensors"),
    "gpt2-atlas": ("gpt2", "atlas", "safetensors"),
    "gpt2-deepprove-safetensors": ("gpt2", "deepprove", "safetensors"),
    "gpt2-deepprove": ("gpt2", "deepprove", "gguf"),
}


def profile_label(model, prover, source):
    family = {"gpt2":"GPT-2", "qwen2":"Qwen2-0.5B", "qwen3":"Qwen3-0.6B-Base"}[model]
    system = "Atlas" if prover == "atlas" else ("DeepProve (SafeTensors)" if source == "safetensors" else "DeepProve (Q2_K)")
    return f"{family} / {system}"


@dataclass(frozen=True)
class Installation:
    root: Path
    model_id: str = "qwen2"
    deep_weights: str = "safetensors"

    @property
    def profile(self):
        return MODELS[self.model_id]

    @property
    def directory(self):
        # Keep Qwen's existing installation and verification keys usable.
        return self.root if self.model_id == "qwen2" else self.root / self.model_id

    @property
    def model(self):
        return self.directory / "model"

    @property
    def binary(self):
        return self.root / "qwen-inference-example"

    @property
    def deep_source(self):
        directory = self.root / "deepprove"
        return directory / ("gpt2-safetensors" if self.deep_weights == "safetensors" else "gpt2.Q2_K.gguf")

    @property
    def deep_digests(self):
        return GPT2_SOURCE if self.deep_weights == "safetensors" else {"gpt2.Q2_K.gguf": DEEP_WEIGHTS}

    @property
    def deep_key_name(self):
        return "gpt2-safetensors-calibration-v1" if self.deep_weights == "safetensors" else "gpt2-fixed-calibration-v1"
