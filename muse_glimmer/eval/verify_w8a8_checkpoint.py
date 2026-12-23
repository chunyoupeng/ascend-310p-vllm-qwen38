#!/usr/bin/env python3
"""Static integrity, 310P3 dtype-safety, and AscendModelSlimConfig310 contract verifier
for quantized Muse Glimmer 1.5 30B and DFlash-2 Assistant checkpoints.

Checks:
  1. Zero BF16 tensors remain anywhere on disk (310P3 has no hardware BF16).
  2. Exact key bijection between `model.safetensors.index.json`, shard headers, and
     `quant_model_description.json`.
  3. All 52x7=364 text linear layers have `int8 [out, in]`, `weight_scale float32 [out, 1]`
     (strictly > 0, finite), and `weight_offset float32 [out, 1]` (all zeros).
  4. All protected layers (`lm_head`, `embed_tokens`, 52x `self_attn.gate_proj`, norms,
     50L vision tower + adapter + projection) are `FLOAT` + `FP16`.
  5. `config.json` specifies `dtype == "float16"` with no conflicting `quantization_config`.
  6. When run inside `vllm-ascend`, verifies EVERY runtime prefix through the real
     `MuseGlimmerForCausalLM.hf_to_vllm_mapper.get_rename_mapper()` and
     `vllm_ascend.quantization.configs.modelslim_config.get_quant_type_for_layer()`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open


def _read_safetensors_header(path: Path) -> dict[str, dict[str, Any]]:
    # Validate file length and offsets even in header-only mode.
    with safe_open(str(path), framework="numpy", device="cpu") as f:
        return {k: {"dtype": f.get_slice(k).get_dtype(), "shape": f.get_slice(k).get_shape()}
                for k in f.keys()}


def verify_main_checkpoint(model_dir: Path, *, check_scales_values: bool = True) -> dict[str, Any]:
    errors: list[str] = []
    cfg_path = model_dir / "config.json"
    idx_path = model_dir / "model.safetensors.index.json"
    qmd_path = model_dir / "quant_model_description.json"

    for req in (cfg_path, idx_path, qmd_path):
        if not req.exists():
            errors.append(f"Missing required file: {req}")
    if errors:
        return {"passed": False, "errors": errors}

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("dtype") != "float16":
        errors.append(f"config.json top-level dtype={cfg.get('dtype')!r} != 'float16'")
    if isinstance(cfg.get("text_config"), dict) and cfg["text_config"].get("dtype") != "float16":
        errors.append(f"config.json text_config.dtype={cfg['text_config'].get('dtype')!r} != 'float16'")
    if "quantization_config" in cfg:
        errors.append("config.json still contains quantization_config (conflicts with --quantization ascend)")

    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    wm: dict[str, str] = idx["weight_map"]
    qmd: dict[str, Any] = json.loads(qmd_path.read_text(encoding="utf-8"))
    qmd_meta_keys = {"version", "metadata", "group_size", "optional"}
    qmd_tensor_keys = set(qmd.keys()) - qmd_meta_keys

    if set(wm.keys()) != qmd_tensor_keys:
        missing_qmd = sorted(set(wm.keys()) - qmd_tensor_keys)[:5]
        extra_qmd = sorted(qmd_tensor_keys - set(wm.keys()))[:5]
        errors.append(f"Key mismatch index vs qmd: missing_in_qmd={missing_qmd}, extra_in_qmd={extra_qmd}")

    # Fast header scan across all shards (zero heavy tensor IO unless check_scales_values)
    shards = sorted(set(wm.values()))
    if set(shards) != {p.name for p in model_dir.glob("*.safetensors")}:
        errors.append("Shard files on disk do not match the index")
    all_headers: dict[str, dict[str, Any]] = {}
    bf16_keys: list[str] = []
    dtype_counts: dict[str, int] = {}

    for shard_name in shards:
        if Path(shard_name).name != shard_name or not shard_name.endswith(".safetensors"):
            errors.append(f"Invalid local shard filename {shard_name!r}")
            continue
        shard_path = model_dir / shard_name
        if not shard_path.exists():
            errors.append(f"Missing shard: {shard_path}")
            continue
        hdr = _read_safetensors_header(shard_path)
        for k, info in hdr.items():
            if k in all_headers or wm.get(k) != shard_name:
                errors.append(f"Duplicate or incorrectly indexed tensor {k} in {shard_name}")
            all_headers[k] = info
            dt = info["dtype"]
            dtype_counts[dt] = dtype_counts.get(dt, 0) + 1
            if dt == "BF16":
                bf16_keys.append(k)

        if check_scales_values:
            with safe_open(str(shard_path), framework="numpy", device="cpu") as f:
                for k in hdr:
                    if k.endswith(".weight_scale"):
                        arr = f.get_tensor(k)
                        if not np.isfinite(arr).all() or float(arr.min()) <= 0.0:
                            errors.append(f"Invalid weight_scale in {k}: min={arr.min()}")
                    elif k.endswith(".weight_offset"):
                        arr = f.get_tensor(k)
                        if not np.isfinite(arr).all() or float(np.max(np.abs(arr))) != 0.0:
                            errors.append(f"Non-zero weight_offset in {k}: max_abs={np.max(np.abs(arr))}")

    if bf16_keys:
        errors.append(f"Found {len(bf16_keys)} BF16 tensors (forbidden on 310P3): {bf16_keys[:5]}")

    if set(all_headers.keys()) != set(wm.keys()):
        errors.append(
            f"Disk headers ({len(all_headers)}) != index weight_map ({len(wm)})"
        )

    # Verify per-layer quantization & protection contract
    num_layers = int((cfg.get("text_config") or cfg).get("num_hidden_layers", 52))
    w8a8_checked = 0
    protected = {"lm_head.weight", "model.language_model.embed_tokens.weight", "model.language_model.norm.weight"}
    expected_quant = set()

    for i in range(num_layers):
        prefix = f"model.language_model.layers.{i}"
        for sub in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        ):
            wk = f"{prefix}.{sub}.weight"
            sk = f"{prefix}.{sub}.weight_scale"
            ok = f"{prefix}.{sub}.weight_offset"
            for req_k, exp_dt in ((wk, "I8"), (sk, "F32"), (ok, "F32")):
                expected_quant.add(req_k)
                if qmd.get(req_k) != "W8A8_DYNAMIC":
                    errors.append(f"Expected W8A8_DYNAMIC for {req_k}, got {qmd.get(req_k)!r}")
                info = all_headers.get(req_k)
                if info is None:
                    errors.append(f"Missing quantized tensor {req_k}")
                elif info["dtype"] != exp_dt:
                    errors.append(f"Wrong dtype for {req_k}: got {info['dtype']}, expected {exp_dt}")
            shape = all_headers.get(wk, {}).get("shape", [])
            if len(shape) != 2 or min(shape) <= 0:
                errors.append(f"Expected nonempty matrix for {wk}")
            else:
                for channel in (sk, ok):
                    if all_headers.get(channel, {}).get("shape") != [shape[0], 1]:
                        errors.append(f"Wrong channel shape for {channel}, expected [{shape[0]}, 1]")
            w8a8_checked += 1

        for name in ("self_attn.gate_proj", "input_layernorm", "post_attention_layernorm",
                     "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            protected.add(f"{prefix}.{name}.weight")

    vision_keys = [k for k in all_headers if "vision_" in k]
    if cfg.get("vision_config"):
        protected.update({"model.vision_adapter.fc1.weight", "model.vision_adapter.fc2.weight",
                          "model.vision_projection.weight", "model.vision_tower.ln_post.weight"})
        for i in range(int(cfg["vision_config"].get("num_hidden_layers", 50))):
            for name in ("attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj",
                         "mlp.fc1", "mlp.fc2", "norm1", "norm2"):
                for suffix in ("weight", "bias"):
                    protected.add(f"model.vision_tower.layers.{i}.{name}.{suffix}")
    protected.update(set(all_headers) - expected_quant)
    for pk in sorted(protected):
        if qmd.get(pk) != "FLOAT" or all_headers.get(pk, {}).get("dtype") != "F16":
            errors.append(f"Protected tensor missing or not FLOAT/F16: {pk}")

    # Optional live vLLM / AscendModelSlimConfig310 verification
    vllm_verified = False
    try:
        from vllm.model_executor.models.muse_glimmer import MuseGlimmerForCausalLM
        from vllm_ascend.quantization.configs.modelslim_config import get_quant_type_for_layer

        mapper = MuseGlimmerForCausalLM.hf_to_vllm_mapper.get_rename_mapper()
        mapped = mapper.apply_dict({k: v for k, v in qmd.items() if k != "optional"})
        pm = MuseGlimmerForCausalLM.packed_modules_mapping
        for i in range(num_layers):
            for mod_name, exp_q in (
                (f"model.layers.{i}.self_attn.qkv_proj", "W8A8_DYNAMIC"),
                (f"model.layers.{i}.self_attn.o_proj", "W8A8_DYNAMIC"),
                (f"model.layers.{i}.self_attn.output_gate_proj", None),
                (f"model.layers.{i}.mlp.gate_up_proj", "W8A8_DYNAMIC"),
                (f"model.layers.{i}.mlp.down_proj", "W8A8_DYNAMIC"),
            ):
                got_q = get_quant_type_for_layer(mapped, mod_name, pm)
                if got_q != exp_q:
                    errors.append(f"vLLM lookup mismatch for {mod_name}: got={got_q!r}, exp={exp_q!r}")
        if get_quant_type_for_layer(mapped, "lm_head", pm) is not None:
            errors.append("vLLM lookup mismatch for lm_head: expected None (FLOAT)")
        vllm_verified = True
    except ImportError:
        pass

    return {
        "passed": len(errors) == 0,
        "model_dir": str(model_dir),
        "num_shards": len(shards),
        "total_tensors": len(all_headers),
        "dtype_counts": dtype_counts,
        "w8a8_linear_layers_checked": w8a8_checked,
        "protected_checked": len(protected),
        "vision_fp16_tensors": len(vision_keys),
        "vllm_modelslim_verified": vllm_verified,
        "errors": errors,
    }


def verify_assistant_checkpoint(model_dir: Path) -> dict[str, Any]:
    errors: list[str] = []
    cfg_path = model_dir / "config.json"
    st_path = model_dir / "model.safetensors"
    meta_path = model_dir / "quant_meta.json"
    for req in (cfg_path, st_path, meta_path):
        if not req.exists():
            errors.append(f"Missing required file: {req}")
    if errors:
        return {"passed": False, "errors": errors}

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("dtype") != "float16":
        errors.append(f"assistant config.json dtype={cfg.get('dtype')!r} != 'float16'")

    hdr = _read_safetensors_header(st_path)
    bf16_keys = [k for k, v in hdr.items() if v["dtype"] == "BF16"]
    if bf16_keys:
        errors.append(f"Found {len(bf16_keys)} BF16 tensors in assistant: {bf16_keys[:5]}")

    if hdr.get("fc.weight", {}).get("dtype") != "F16" or "fc.weight_scale" in hdr:
        errors.append("Assistant fc.weight must remain unquantized F16")
    for k in ("hidden_norm.weight", "norm.weight", "candidate_selector.hidden_projection.weight"):
        if hdr.get(k, {}).get("dtype") != "F32":
            errors.append(f"Assistant {k} expected F32, got {hdr.get(k, {}).get('dtype')!r}")
    for k in ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"):
        if hdr.get(k, {}).get("dtype") not in ("F16", "F32"):
            errors.append(f"Assistant {k} expected F16/F32, got {hdr.get(k, {}).get('dtype')!r}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    mode = meta.get("assistant_mode")
    if mode not in ("attn_mlp", "mlp"):
        errors.append(f"Invalid assistant_mode {mode!r}")
    for field, dtype in (("quantized_weights", "I8"), ("kept_fp16_weights", "F16"), ("kept_fp32_weights", "F32")):
        actual = {k for k, v in hdr.items() if v["dtype"] == dtype and not k.endswith(".weight_scale")}
        if actual != set(meta.get(field, [])):
            errors.append(f"Assistant quant_meta mismatch for {field}")
    expected_int8 = set()
    for i in range(int(cfg.get("num_hidden_layers", 5))):
        prefix = f"layers.{i}"
        for name in ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            expected_int8.add(f"{prefix}.{name}.weight")
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            key = f"{prefix}.self_attn.{name}.weight"
            if mode == "attn_mlp":
                expected_int8.add(key)
            elif hdr.get(key, {}).get("dtype") not in ("F16", "F32"):
                errors.append(f"Missing or unprotected attention matrix: {key}")
        for name in ("attention_conv", "mlp_conv"):
            if hdr.get(f"{prefix}.{name}.kernel_projection.weight", {}).get("dtype") != "F16":
                errors.append(f"Missing or unprotected conv projection: {prefix}.{name}")
        for name in ("input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.k_norm.weight",
                     "self_attn.q_norm.weight", "attention_conv.base_kernel", "mlp_conv.base_kernel"):
            if hdr.get(f"{prefix}.{name}", {}).get("dtype") != "F32":
                errors.append(f"Missing or unprotected F32 tensor: {prefix}.{name}")
    int8_weights = [k for k, v in hdr.items() if v["dtype"] == "I8"]
    scales = {k for k in hdr if k.endswith(".weight_scale")}
    if set(int8_weights) != expected_int8 or scales != {f"{k}_scale" for k in expected_int8}:
        errors.append("Assistant INT8 matrices and scales do not match the requested layer policy")
    with safe_open(str(st_path), framework="numpy", device="cpu") as f:
        for wk in int8_weights:
            sk = f"{wk}_scale"
            if sk not in hdr:
                errors.append(f"Missing scale {sk} for INT8 weight {wk}")
                continue
            if len(hdr[wk]["shape"]) != 2 or min(hdr[wk]["shape"]) <= 0:
                errors.append(f"Expected nonempty matrix for {wk}")
                continue
            if hdr[sk]["dtype"] != "F32" or hdr[sk]["shape"] != [hdr[wk]["shape"][0]]:
                errors.append(f"Bad scale metadata for {sk}: {hdr[sk]}")
            s = f.get_tensor(sk)
            if not np.isfinite(s).all() or float(s.min()) <= 0.0:
                errors.append(f"Invalid scale values in {sk}: min={s.min()}")

    dtype_counts: dict[str, int] = {}
    for info in hdr.values():
        dt = info["dtype"]
        dtype_counts[dt] = dtype_counts.get(dt, 0) + 1

    return {
        "passed": len(errors) == 0,
        "model_dir": str(model_dir),
        "total_tensors": len(hdr),
        "dtype_counts": dtype_counts,
        "int8_linear_layers": len(int8_weights),
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify quantized Muse Glimmer 1.5 30B / Assistant checkpoints")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--target", choices=("main", "assistant"), required=True)
    parser.add_argument("--skip-scale-scan", action="store_true")
    args = parser.parse_args(argv)

    p = Path(args.model_dir)
    if args.target == "main":
        res = verify_main_checkpoint(p, check_scales_values=not args.skip_scale_scan)
    else:
        res = verify_assistant_checkpoint(p)

    print(json.dumps(res, indent=2))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
