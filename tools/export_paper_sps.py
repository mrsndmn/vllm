# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Convert an original Paper SPS training checkpoint to a vLLM model directory."""

import argparse
import json
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer


def export(checkpoint, destination, tokenizer):
    if destination.exists():
        raise FileExistsError(destination)
    state = torch.load(checkpoint, mmap=True, map_location="cpu", weights_only=False)
    a = state["model_args"]
    if (
        state["config"]["model"]["_target_"] != "modeling.models.sps.SPSModel"
        or a["window_size"] != 0
        or a.get("persistent_key_window") is not None
        or a["bias"]
        or a["predict_token_id"] != 50257
        or a["eos_token_id"] != 50256
    ):
        raise ValueError(
            "Expected GPT-2 zero-window paper SPS with unrestricted persistent keys"
        )
    t = AutoTokenizer.from_pretrained(tokenizer)
    if len(t) != 50257 or t.eos_token_id != 50256:
        raise ValueError("Expected the GPT-2 tokenizer")
    t.model_max_length = a["block_size"]
    weights = {k.removeprefix("_orig_mod."): v for k, v in state["model"].items()}
    emb = weights.pop("transformer.wte.weight")
    if not torch.equal(weights.pop("lm_head.weight"), emb):
        raise ValueError("Expected tied embeddings")
    out = {
        "model.embed_tokens.weight": emb,
        "prediction_embedding": emb[a["predict_token_id"]].clone(),
        "model.norm.weight": weights.pop("transformer.output_norm.weight"),
    }
    d, h = a["hidden_size"], a["n_head"]
    for i in range(a["n_layer"]):
        src = f"transformer.h.{i}."
        dst = f"model.layers.{i}."
        for target, source in (
            ("input_layernorm", "attention_norm"),
            ("post_attention_layernorm", "mlp_norm"),
            ("self_attn.o_proj", "attn.c_proj"),
            *((f"mlp.{m}_proj", f"mlp.{m}_proj") for m in ("gate", "up", "down")),
        ):
            out[dst + target + ".weight"] = weights.pop(src + source + ".weight")
        qkv = weights.pop(src + "attn.c_attn.weight").split(d)
        for name, matrix in zip(("q", "k", "v"), qkv, strict=True):
            if name != "v":
                # Convert adjacent complex RoPE pairs to the split-half layout.
                matrix = (
                    matrix.reshape(h, d // h // 2, 2, d).transpose(1, 2).reshape(d, d)
                )
            out[dst + f"self_attn.{name}_proj.weight"] = matrix.contiguous()
    if weights:
        raise ValueError(f"Unmapped checkpoint tensors: {list(weights)}")
    config = dict(
        architectures=["PaperSPSForCausalLM"],
        model_type="llama",
        vocab_size=a["vocab_size"],
        hidden_size=d,
        num_hidden_layers=a["n_layer"],
        intermediate_size=a["intermediate_size"],
        num_attention_heads=h,
        num_key_value_heads=h,
        max_position_embeddings=a["block_size"],
        hidden_act="silu",
        rms_norm_eps=a["norm_eps"],
        rope_theta=10000.0,
        tie_word_embeddings=True,
        bos_token_id=t.eos_token_id,
        eos_token_id=t.eos_token_id,
        dtype="float32",
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "export"
        stage.mkdir()
        t.save_pretrained(stage)
        (stage / "config.json").write_text(json.dumps(config, indent=2))
        save_file(out, stage / "model.safetensors")
        stage.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--tokenizer", default="gpt2")
    args = parser.parse_args()
    export(args.checkpoint, args.destination, args.tokenizer)
