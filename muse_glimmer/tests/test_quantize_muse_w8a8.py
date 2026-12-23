#!/usr/bin/env python3
"""Offline CPU unit tests for Muse Glimmer 1.5 30B & DFlash-2 Assistant W8A8 quantization
and token-forcing KL / quality gate utilities.

Run with:
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -m unittest muse_glimmer/tests/test_quantize_muse_w8a8.py -v
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from muse_glimmer.eval.eval_muse_quality import extract_mcq_letter, rep_ratio
from muse_glimmer.eval.token_forcing_kl import (
    TokenLogprobRecord,
    check_gates,
    compute_logprob_parity,
)
from muse_glimmer.eval.verify_w8a8_checkpoint import (
    verify_assistant_checkpoint,
    verify_main_checkpoint,
)
from muse_glimmer.scripts.quantize_muse_w8a8 import (
    detect_target,
    quantize_assistant_model,
    quantize_main_model,
    quantize_per_channel_sym_int8_np,
    should_quantize_assistant,
    should_quantize_main,
)


def _rand_bf16(shape: tuple[int, ...], gen: torch.Generator, scale: float = 0.05) -> torch.Tensor:
    return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(torch.bfloat16)


def _build_synthetic_main_checkpoint(
    root: Path,
    *,
    num_layers: int = 2,
    num_vis_layers: int = 2,
    hidden: int = 64,
    inter: int = 128,
    q_dim: int = 32,
    kv_dim: int = 16,
    vocab: int = 96,
    vis_hidden: int = 32,
    vis_inter: int = 64,
    adapter_dim: int = 48,
) -> Path:
    """Create a synthetic 2-shard BF16 Muse-Glimmer checkpoint with exact HF weight names."""
    root.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(20261220)

    shard1: dict[str, torch.Tensor] = {
        "lm_head.weight": _rand_bf16((vocab, hidden), gen),
        "model.language_model.embed_tokens.weight": _rand_bf16((vocab, hidden), gen),
        "model.language_model.norm.weight": _rand_bf16((hidden,), gen, scale=1.0),
    }
    for i in range(num_layers):
        p = f"model.language_model.layers.{i}"
        shard1[f"{p}.input_layernorm.weight"] = _rand_bf16((hidden,), gen, scale=0.2)
        shard1[f"{p}.post_attention_layernorm.weight"] = _rand_bf16((hidden,), gen, scale=0.2)
        shard1[f"{p}.pre_feedforward_layernorm.weight"] = _rand_bf16((hidden,), gen, scale=0.2)
        shard1[f"{p}.post_feedforward_layernorm.weight"] = _rand_bf16((hidden,), gen, scale=0.2)
        shard1[f"{p}.self_attn.q_proj.weight"] = _rand_bf16((q_dim, hidden), gen)
        shard1[f"{p}.self_attn.k_proj.weight"] = _rand_bf16((kv_dim, hidden), gen)
        shard1[f"{p}.self_attn.v_proj.weight"] = _rand_bf16((kv_dim, hidden), gen)
        shard1[f"{p}.self_attn.o_proj.weight"] = _rand_bf16((hidden, q_dim), gen)
        shard1[f"{p}.self_attn.gate_proj.weight"] = _rand_bf16((q_dim, hidden), gen)
        shard1[f"{p}.mlp.gate_proj.weight"] = _rand_bf16((inter, hidden), gen)
        shard1[f"{p}.mlp.up_proj.weight"] = _rand_bf16((inter, hidden), gen)
        shard1[f"{p}.mlp.down_proj.weight"] = _rand_bf16((hidden, inter), gen)

    shard2: dict[str, torch.Tensor] = {
        "model.vision_adapter.fc1.weight": _rand_bf16((adapter_dim, vis_hidden * 4), gen),
        "model.vision_adapter.fc2.weight": _rand_bf16((adapter_dim, adapter_dim), gen),
        "model.vision_projection.weight": _rand_bf16((hidden, adapter_dim), gen),
        "model.vision_tower.ln_pre.weight": _rand_bf16((vis_hidden,), gen, scale=1.0),
        "model.vision_tower.ln_pre.bias": _rand_bf16((vis_hidden,), gen, scale=0.1),
        "model.vision_tower.ln_post.weight": _rand_bf16((vis_hidden,), gen, scale=1.0),
        "model.vision_tower.ln_post.bias": _rand_bf16((vis_hidden,), gen, scale=0.1),
        "model.vision_tower.patch_embedder.patch_embedding.weight": _rand_bf16((vis_hidden, 24), gen),
        "model.vision_tower.patch_embedder.position_embedding_table.weight": _rand_bf16((16, vis_hidden), gen),
    }
    for i in range(num_vis_layers):
        p = f"model.vision_tower.layers.{i}"
        for proj in ("q_proj", "k_proj", "v_proj", "proj"):
            shard2[f"{p}.attn.{proj}.weight"] = _rand_bf16((vis_hidden, vis_hidden), gen)
            shard2[f"{p}.attn.{proj}.bias"] = _rand_bf16((vis_hidden,), gen, scale=0.1)
        shard2[f"{p}.mlp.fc1.weight"] = _rand_bf16((vis_inter, vis_hidden), gen)
        shard2[f"{p}.mlp.fc1.bias"] = _rand_bf16((vis_inter,), gen, scale=0.1)
        shard2[f"{p}.mlp.fc2.weight"] = _rand_bf16((vis_hidden, vis_inter), gen)
        shard2[f"{p}.mlp.fc2.bias"] = _rand_bf16((vis_hidden,), gen, scale=0.1)
        for ln in ("norm1", "norm2"):
            shard2[f"{p}.{ln}.weight"] = _rand_bf16((vis_hidden,), gen, scale=1.0)
            shard2[f"{p}.{ln}.bias"] = _rand_bf16((vis_hidden,), gen, scale=0.1)

    s1_name = "model-00001-of-00002.safetensors"
    s2_name = "model-00002-of-00002.safetensors"
    save_file(shard1, str(root / s1_name))
    save_file(shard2, str(root / s2_name))

    wm = {k: s1_name for k in shard1}
    wm.update({k: s2_name for k in shard2})
    total_size = sum(t.numel() * t.element_size() for t in (*shard1.values(), *shard2.values()))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": wm}, indent=2),
        encoding="utf-8",
    )

    cfg = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "dtype": "bfloat16",
        "model_type": "muse_glimmer",
        "image_token_id": 200092,
        "video_token_id": 200091,
        "text_config": {
            "model_type": "muse_glimmer_text",
            "dtype": "bfloat16",
            "hidden_size": hidden,
            "intermediate_size": inter,
            "num_hidden_layers": num_layers,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": vocab,
            "qk_scale_factor": 3.87,
            "output_multiplier": 0.19611613513818404,
            "final_logit_softcapping": 20.0,
        },
        "vision_config": {
            "model_type": "muse_glimmer_vision",
            "hidden_size": vis_hidden,
            "intermediate_size": vis_inter,
            "num_hidden_layers": num_vis_layers,
        },
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (root / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<s>"}), encoding="utf-8")
    return root


def _build_synthetic_assistant_checkpoint(
    root: Path,
    *,
    num_layers: int = 2,
    hidden: int = 64,
    inter: int = 128,
    q_dim: int = 32,
    kv_dim: int = 16,
    head_dim: int = 8,
    vocab: int = 96,
    rank: int = 16,
) -> Path:
    """Create a synthetic BF16 DFlash-2 assistant checkpoint matching Muse-Glimmer-1.5-30B-assistant."""
    root.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(20261221)

    tensors: dict[str, torch.Tensor] = {
        "candidate_selector.hidden_projection.weight": _rand_bf16((rank, hidden), gen),
        "candidate_selector.predecessor_codebook": _rand_bf16((vocab, rank), gen),
        "candidate_selector.successor_codebook": _rand_bf16((vocab, rank), gen),
        "fc.weight": _rand_bf16((hidden, hidden * 5), gen),
        "hidden_norm.weight": _rand_bf16((hidden,), gen, scale=1.0),
        "norm.weight": _rand_bf16((hidden,), gen, scale=1.0),
    }
    for i in range(num_layers):
        p = f"layers.{i}"
        tensors[f"{p}.attention_conv.base_kernel"] = _rand_bf16((2, 2, hidden), gen, scale=0.5)
        tensors[f"{p}.attention_conv.kernel_projection.weight"] = _rand_bf16((hidden // 4, hidden), gen)
        tensors[f"{p}.mlp_conv.base_kernel"] = _rand_bf16((2, 2, hidden), gen, scale=0.5)
        tensors[f"{p}.mlp_conv.kernel_projection.weight"] = _rand_bf16((hidden // 4, hidden), gen)
        tensors[f"{p}.input_layernorm.weight"] = _rand_bf16((hidden,), gen, scale=1.0)
        tensors[f"{p}.post_attention_layernorm.weight"] = _rand_bf16((hidden,), gen, scale=1.0)
        tensors[f"{p}.self_attn.q_norm.weight"] = _rand_bf16((head_dim,), gen, scale=1.0)
        tensors[f"{p}.self_attn.k_norm.weight"] = _rand_bf16((head_dim,), gen, scale=1.0)
        tensors[f"{p}.self_attn.q_proj.weight"] = _rand_bf16((q_dim, hidden), gen)
        tensors[f"{p}.self_attn.k_proj.weight"] = _rand_bf16((kv_dim, hidden), gen)
        tensors[f"{p}.self_attn.v_proj.weight"] = _rand_bf16((kv_dim, hidden), gen)
        tensors[f"{p}.self_attn.o_proj.weight"] = _rand_bf16((hidden, q_dim), gen)
        tensors[f"{p}.mlp.gate_proj.weight"] = _rand_bf16((inter, hidden), gen)
        tensors[f"{p}.mlp.up_proj.weight"] = _rand_bf16((inter, hidden), gen)
        tensors[f"{p}.mlp.down_proj.weight"] = _rand_bf16((hidden, inter), gen)

    save_file(tensors, str(root / "model.safetensors"))
    cfg = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "dtype": "bfloat16",
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": num_layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": head_dim,
        "vocab_size": vocab,
        "sliding_window": 2048,
        "use_sliding_window": True,
        "dflash_config": {
            "block_size": 16,
            "mask_token_id": 90,
            "target_layer_ids": [1, 13, 25, 37, 49],
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": rank,
            "selector_top_k": 16,
        },
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return root


def _simulate_muse_rename_mapper(qmd: dict[str, str]) -> dict[str, str]:
    """Mirror `MuseGlimmerForCausalLM.hf_to_vllm_mapper.get_rename_mapper().apply_dict(qmd)`."""
    substr_rules = {
        "model.vision_tower.patch_embedder.position_embedding_table.weight": (
            "model.vision_tower.positional_embedding_vlm"
        ),
        "model.vision_tower.layers.": "model.vision_tower.transformer.",
        ".norm1.": ".ln_1.",
        ".norm2.": ".ln_2.",
        ".attn.proj.": ".attn.o_proj.",
        ".mlp.fc1.": ".mlp.c_fc.",
        ".mlp.fc2.": ".mlp.c_proj.",
        ".self_attn.gate_proj": ".self_attn.output_gate_proj",
    }
    prefix_rules = {
        "model.language_model.": "model.",
        "language_model.": "model.",
        "model.vision_tower.patch_embedder.patch_embedding.": "model.vision_tower.conv1_linear.",
        "model.vision_tower.": "vision_encoder.",
        "vision_tower.": "vision_encoder.",
        "model.vision_encoder.": "vision_encoder.",
        "model.vision_adapter.fc1.": "model.vision_adapter.c_fc.",
        "model.vision_adapter.fc2.": "model.vision_adapter.c_proj.",
        "model.vision_adapter.": "vision_adapter.",
        "model.vision_projection.": "vision_projection.",
        "model.perception_emb_norm.": "perception_emb_norm.",
    }
    mapped: dict[str, str] = {}
    for k, v in qmd.items():
        if k in ("version", "metadata", "group_size", "optional"):
            mapped[k] = v
            continue
        nk = k
        for s_old, s_new in substr_rules.items():
            if s_old in nk:
                nk = nk.replace(s_old, s_new, 1)
        for p_old, p_new in prefix_rules.items():
            if nk.startswith(p_old):
                nk = nk.replace(p_old, p_new, 1)
        mapped[nk] = v
    return mapped


class TestMuseQuantizeW8A8(unittest.TestCase):
    def test_layer_classification_rules(self) -> None:
        # Quantized by default on main
        for k in (
            "model.language_model.layers.0.self_attn.q_proj.weight",
            "model.language_model.layers.51.self_attn.k_proj.weight",
            "model.language_model.layers.12.self_attn.v_proj.weight",
            "model.language_model.layers.3.self_attn.o_proj.weight",
            "model.language_model.layers.7.mlp.gate_proj.weight",
            "model.language_model.layers.7.mlp.up_proj.weight",
            "model.language_model.layers.7.mlp.down_proj.weight",
        ):
            self.assertTrue(should_quantize_main(k), f"Expected quantize for {k}")

        # Strictly protected by default on main
        for k in (
            "lm_head.weight",
            "model.language_model.embed_tokens.weight",
            "model.language_model.norm.weight",
            "model.language_model.layers.0.self_attn.gate_proj.weight",
            "model.language_model.layers.0.input_layernorm.weight",
            "model.language_model.layers.0.post_attention_layernorm.weight",
            "model.language_model.layers.0.pre_feedforward_layernorm.weight",
            "model.language_model.layers.0.post_feedforward_layernorm.weight",
            "model.vision_tower.layers.0.attn.q_proj.weight",
            "model.vision_tower.layers.0.mlp.fc1.weight",
            "model.vision_adapter.fc1.weight",
            "model.vision_projection.weight",
        ):
            self.assertFalse(should_quantize_main(k), f"Expected FLOAT protection for {k}")

        # Assistant modes
        self.assertTrue(should_quantize_assistant("layers.0.mlp.gate_proj.weight", mode="attn_mlp"))
        self.assertTrue(should_quantize_assistant("layers.0.self_attn.q_proj.weight", mode="attn_mlp"))
        self.assertFalse(should_quantize_assistant("layers.0.self_attn.q_proj.weight", mode="mlp"))
        self.assertTrue(should_quantize_assistant("layers.0.mlp.down_proj.weight", mode="mlp"))
        for k in (
            "fc.weight",
            "hidden_norm.weight",
            "norm.weight",
            "candidate_selector.hidden_projection.weight",
            "candidate_selector.predecessor_codebook",
            "layers.0.attention_conv.kernel_projection.weight",
            "layers.0.attention_conv.base_kernel",
            "layers.0.self_attn.q_norm.weight",
        ):
            self.assertFalse(should_quantize_assistant(k, mode="attn_mlp"))

    def test_main_model_quantization_and_vllm_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = _build_synthetic_main_checkpoint(Path(td) / "src")
            dst = Path(td) / "dst"
            self.assertEqual(detect_target(src), "main")

            report = quantize_main_model(src, dst, workers=2)
            self.assertEqual(report["w8a8_linear_layers"], 2 * 7)  # 2 layers * (q,k,v,o,gate,up,down)
            self.assertGreater(report["worst_sqnr_db"], 35.0)
            self.assertLess(report["worst_rel_err"], 0.02)

            # Verify config.json updated to float16
            cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["dtype"], "float16")
            self.assertEqual(cfg["text_config"]["dtype"], "float16")
            self.assertNotIn("quantization_config", cfg)
            self.assertTrue((dst / "tokenizer_config.json").exists())

            # Verify index.json and quant_model_description.json match 100%
            idx = json.loads((dst / "model.safetensors.index.json").read_text(encoding="utf-8"))
            qmd = json.loads((dst / "quant_model_description.json").read_text(encoding="utf-8"))
            wm = idx["weight_map"]
            qmd_tensor_keys = {k for k in qmd if k not in ("version", "metadata", "group_size", "optional")}
            self.assertEqual(set(wm.keys()), qmd_tensor_keys)

            # Verify exact tensor dtypes/shapes/values on disk
            loaded: dict[str, torch.Tensor] = {}
            for shard_name in sorted(set(wm.values())):
                with safe_open(str(dst / shard_name), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        loaded[k] = f.get_tensor(k)
            self.assertEqual(set(loaded.keys()), set(wm.keys()))

            # Check quantized weight contract (AscendW8A8DynamicLinearMethod310)
            w_q = loaded["model.language_model.layers.0.self_attn.q_proj.weight"]
            s_q = loaded["model.language_model.layers.0.self_attn.q_proj.weight_scale"]
            o_q = loaded["model.language_model.layers.0.self_attn.q_proj.weight_offset"]
            self.assertEqual(w_q.dtype, torch.int8)
            self.assertEqual(s_q.dtype, torch.float32)
            self.assertEqual(o_q.dtype, torch.float32)
            self.assertEqual(tuple(s_q.shape), (w_q.shape[0], 1))
            self.assertEqual(tuple(o_q.shape), (w_q.shape[0], 1))
            self.assertEqual(float(o_q.abs().max()), 0.0)

            # Check protected layers stay FP16 FLOAT
            for pk in (
                "lm_head.weight",
                "model.language_model.embed_tokens.weight",
                "model.language_model.layers.0.self_attn.gate_proj.weight",
                "model.vision_tower.layers.0.attn.q_proj.weight",
                "model.vision_adapter.fc1.weight",
                "model.vision_projection.weight",
            ):
                self.assertEqual(qmd[pk], "FLOAT", pk)
                self.assertEqual(loaded[pk].dtype, torch.float16, pk)
                self.assertNotIn(f"{pk}_scale", loaded)
                self.assertTrue(torch.isfinite(loaded[pk]).all(), pk)

            # Verify vLLM WeightsMapper + packed_modules_mapping lookup contract
            mapped_qmd = _simulate_muse_rename_mapper(qmd)
            packed = {
                "qkv_proj": ["q_proj", "k_proj", "v_proj"],
                "gate_up_proj": ["gate_proj", "up_proj"],
            }
            for i in range(2):
                for shard in packed["qkv_proj"]:
                    self.assertEqual(mapped_qmd[f"model.layers.{i}.self_attn.{shard}.weight"], "W8A8_DYNAMIC")
                self.assertEqual(mapped_qmd[f"model.layers.{i}.self_attn.o_proj.weight"], "W8A8_DYNAMIC")
                self.assertEqual(mapped_qmd[f"model.layers.{i}.self_attn.output_gate_proj.weight"], "FLOAT")
                for shard in packed["gate_up_proj"]:
                    self.assertEqual(mapped_qmd[f"model.layers.{i}.mlp.{shard}.weight"], "W8A8_DYNAMIC")
                self.assertEqual(mapped_qmd[f"model.layers.{i}.mlp.down_proj.weight"], "W8A8_DYNAMIC")
            self.assertEqual(mapped_qmd["lm_head.weight"], "FLOAT")
            self.assertEqual(mapped_qmd["model.embed_tokens.weight"], "FLOAT")

            # Verify static checkpoint verifier passes on synthesized W8A8 output
            audit = verify_main_checkpoint(dst, check_scales_values=True)
            self.assertTrue(audit["passed"], audit)
            self.assertEqual(audit["w8a8_linear_layers_checked"], 2 * 7)

            # Verify fast header-only --skip-existing resume reproduces identical index/qmd
            qmd_before = (dst / "quant_model_description.json").read_text(encoding="utf-8")
            idx_before = (dst / "model.safetensors.index.json").read_text(encoding="utf-8")
            rep_resume = quantize_main_model(src, dst, workers=2, skip_existing=True)
            self.assertEqual(rep_resume["w8a8_linear_layers"], 2 * 7)
            self.assertEqual(rep_resume["measured_w8a8_layers"], 0)
            self.assertEqual(len(rep_resume["resumed_shards"]), 2)
            self.assertIsNone(rep_resume["mean_sqnr_db"])
            self.assertIsNone(rep_resume["max_float_abs"])
            self.assertEqual((dst / "quant_model_description.json").read_text(encoding="utf-8"), qmd_before)
            self.assertEqual((dst / "model.safetensors.index.json").read_text(encoding="utf-8"), idx_before)

            # If running inside vllm-ascend container, also test REAL vLLM mapper & get_quant_type_for_layer!
            try:
                from vllm.model_executor.models.muse_glimmer import MuseGlimmerForCausalLM
                from vllm_ascend.quantization.configs.modelslim_config import get_quant_type_for_layer
            except ImportError:
                return

            real_mapper = MuseGlimmerForCausalLM.hf_to_vllm_mapper.get_rename_mapper()
            layer_desc = {k: v for k, v in qmd.items() if k != "optional"}
            real_mapped = real_mapper.apply_dict(layer_desc)
            pm = MuseGlimmerForCausalLM.packed_modules_mapping
            for i in range(2):
                self.assertEqual(
                    get_quant_type_for_layer(real_mapped, f"model.layers.{i}.self_attn.qkv_proj", pm),
                    "W8A8_DYNAMIC",
                )
                self.assertEqual(
                    get_quant_type_for_layer(real_mapped, f"model.layers.{i}.self_attn.o_proj", pm),
                    "W8A8_DYNAMIC",
                )
                self.assertIsNone(
                    get_quant_type_for_layer(real_mapped, f"model.layers.{i}.self_attn.output_gate_proj", pm),
                )
                self.assertEqual(
                    get_quant_type_for_layer(real_mapped, f"model.layers.{i}.mlp.gate_up_proj", pm),
                    "W8A8_DYNAMIC",
                )
                self.assertEqual(
                    get_quant_type_for_layer(real_mapped, f"model.layers.{i}.mlp.down_proj", pm),
                    "W8A8_DYNAMIC",
                )
            self.assertIsNone(get_quant_type_for_layer(real_mapped, "lm_head", pm))

    def test_assistant_quantization_both_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = _build_synthetic_assistant_checkpoint(Path(td) / "src")
            self.assertEqual(detect_target(src), "assistant")

            # Mode 1: attn_mlp (default)
            dst_all = Path(td) / "dst_attn_mlp"
            rep_all = quantize_assistant_model(src, dst_all, mode="attn_mlp")
            self.assertEqual(rep_all["w8a8_linear_layers"], 2 * 7)
            self.assertGreater(rep_all["worst_sqnr_db"], 35.0)

            with safe_open(str(dst_all / "model.safetensors"), framework="pt", device="cpu") as f:
                keys = set(f.keys())
                self.assertEqual(f.get_tensor("fc.weight").dtype, torch.float16)
                self.assertNotIn("fc.weight_scale", keys)
                self.assertEqual(f.get_tensor("hidden_norm.weight").dtype, torch.float32)
                self.assertEqual(f.get_tensor("candidate_selector.hidden_projection.weight").dtype, torch.float32)
                self.assertEqual(f.get_tensor("candidate_selector.predecessor_codebook").dtype, torch.float16)
                self.assertEqual(f.get_tensor("layers.0.attention_conv.base_kernel").dtype, torch.float32)
                self.assertEqual(f.get_tensor("layers.0.attention_conv.kernel_projection.weight").dtype, torch.float16)
                wq = f.get_tensor("layers.0.mlp.gate_proj.weight")
                sq = f.get_tensor("layers.0.mlp.gate_proj.weight_scale")
                self.assertEqual(wq.dtype, torch.int8)
                self.assertEqual(sq.dtype, torch.float32)
                self.assertEqual(sq.ndim, 1)
                self.assertEqual(sq.shape[0], wq.shape[0])

            cfg = json.loads((dst_all / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["dtype"], "float16")
            audit_a = verify_assistant_checkpoint(dst_all)
            self.assertTrue(audit_a["passed"], audit_a)
            self.assertEqual(audit_a["int8_linear_layers"], 2 * 7)

            # Mode 2: mlp-only
            dst_mlp = Path(td) / "dst_mlp"
            rep_mlp = quantize_assistant_model(src, dst_mlp, mode="mlp")
            self.assertEqual(rep_mlp["w8a8_linear_layers"], 2 * 3)
            with safe_open(str(dst_mlp / "model.safetensors"), framework="pt", device="cpu") as f:
                self.assertEqual(f.get_tensor("layers.0.self_attn.q_proj.weight").dtype, torch.float16)
                self.assertEqual(f.get_tensor("layers.0.mlp.down_proj.weight").dtype, torch.int8)

    def test_protect_source_and_resume_policy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = _build_synthetic_main_checkpoint(Path(td) / "src")
            for dst in (src, src / "nested", src.parent):
                with self.assertRaisesRegex(ValueError, "must not overlap"):
                    quantize_main_model(src, dst, workers=1)
            dst = Path(td) / "dst"
            quantize_main_model(src, dst, workers=1)
            with self.assertRaisesRegex(ValueError, "quantization policy"):
                quantize_main_model(src, dst, workers=1, skip_existing=True, quantize_lm_head=True)
            # Replace the real shard with an incomplete but syntactically valid safetensor.
            save_file({"lm_head.weight": torch.ones(1, 2)}, str(dst / "model-00001-of-00002.safetensors"))
            with self.assertRaisesRegex(ValueError, "quantization policy"):
                quantize_main_model(src, dst, workers=1, skip_existing=True)

    def test_shard_bijection_and_norm_protection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = _build_synthetic_main_checkpoint(Path(td) / "src")
            dst = Path(td) / "dst"
            quantize_main_model(src, dst, workers=1)
            index = dst / "model.safetensors.index.json"
            qmd_path = dst / "quant_model_description.json"
            idx = json.loads(index.read_text())
            idx["weight_map"]["lm_head.weight"] = "model-00002-of-00002.safetensors"
            index.write_text(json.dumps(idx))
            qmd = json.loads(qmd_path.read_text())
            qmd["model.language_model.layers.0.post_attention_layernorm.weight"] = "W8A8_DYNAMIC"
            qmd_path.write_text(json.dumps(qmd))
            report = verify_main_checkpoint(dst, check_scales_values=False)
            self.assertFalse(report["passed"])
            self.assertIn("incorrectly indexed", str(report["errors"]))
            self.assertIn("post_attention_layernorm", str(report["errors"]))

    def test_assistant_metadata_and_policy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = _build_synthetic_assistant_checkpoint(Path(td) / "src")
            dst = Path(td) / "dst"
            quantize_assistant_model(src, dst, mode="mlp")
            self.assertTrue(verify_assistant_checkpoint(dst)["passed"])
            meta_path = dst / "quant_meta.json"
            meta = json.loads(meta_path.read_text())
            meta["assistant_mode"] = "attn_mlp"
            meta_path.write_text(json.dumps(meta))
            self.assertFalse(verify_assistant_checkpoint(dst)["passed"])

    def test_nan_and_fp16_overflow_guards(self) -> None:
        w = np.ones((8, 16), dtype=np.float32)
        w[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            quantize_per_channel_sym_int8_np(w)

        with tempfile.TemporaryDirectory() as td:
            src = _build_synthetic_main_checkpoint(Path(td) / "src")
            # Inject FP16 overflow (> 65504) into lm_head.weight
            s1 = src / "model-00001-of-00002.safetensors"
            tensors = {}
            with safe_open(str(s1), framework="pt", device="cpu") as f:
                for k in f.keys():
                    tensors[k] = f.get_tensor(k)
            tensors["lm_head.weight"][0, 0] = torch.tensor(100000.0, dtype=torch.bfloat16)
            save_file(tensors, str(s1))
            with self.assertRaises(ValueError):
                quantize_main_model(src, Path(td) / "dst", workers=1)

    def test_kl_parity_and_quality_helpers(self) -> None:
        ref = [
            TokenLogprobRecord(
                prompt_id="p0",
                prompt="hello world",
                tokens=["hello", " world", "!"],
                token_logprobs=[None, -1.2, -0.5],
                top1_tokens=[None, " world", "!"],
            )
        ]
        cand_ok = [
            TokenLogprobRecord(
                prompt_id="p0",
                prompt="hello world",
                tokens=["hello", " world", "!"],
                token_logprobs=[None, -1.21, -0.49],
                top1_tokens=[None, " world", "!"],
            )
        ]
        s_ok = compute_logprob_parity(ref, cand_ok)
        self.assertEqual(s_ok.nonfinite_count, 0)
        self.assertLess(s_ok.k3_kl, 0.001)
        self.assertEqual(s_ok.top1_exact_rate, 1.0)
        self.assertEqual(check_gates(s_ok, max_k3_kl=0.05, max_abs_diff=None, require_zero_nonfinite=True), [])

        cand_bad = [
            TokenLogprobRecord(
                prompt_id="p0",
                prompt="hello world",
                tokens=["hello", " world", "!"],
                token_logprobs=[None, -0.2, float("nan")],
                top1_tokens=[None, " other", "!"],
            )
        ]
        s_bad = compute_logprob_parity(ref, cand_bad)
        self.assertEqual(s_bad.nonfinite_count, 1)
        self.assertGreater(s_bad.k3_kl, 0.05)
        fails = check_gates(s_bad, max_k3_kl=0.05, max_abs_diff=None, require_zero_nonfinite=True)
        self.assertEqual(len(fails), 2)

        self.assertEqual(extract_mcq_letter(r"Therefore the answer is \boxed{B}."), "B")
        self.assertEqual(extract_mcq_letter("Final Answer: C"), "C")
        self.assertEqual(extract_mcq_letter("最终答案：A"), "A")
        self.assertLess(rep_ratio("This is a completely diverse sentence with unique words."), 0.1)


if __name__ == "__main__":
    unittest.main()
