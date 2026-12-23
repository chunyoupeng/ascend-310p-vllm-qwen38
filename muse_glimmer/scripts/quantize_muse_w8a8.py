#!/usr/bin/env python3
"""Offline BF16 -> Ascend 310P3 W8A8_DYNAMIC + FP16 quantizer for Muse Glimmer 1.5 30B
and its 2.8B DFlash-2 assistant model.

Supports two targets (auto-detected from `config.json` or explicitly selected via `--target`):

1. Main model (`Muse-Glimmer-1.5-30B`, `--quantization ascend` / ModelSlim format):
   - Quantizes the 52 text-decoder dense linear layers to symmetric per-output-channel INT8
     (`W8A8_DYNAMIC` matching `AscendW8A8DynamicLinearMethod310`):
       * `model.language_model.layers.{0..51}.self_attn.{q_proj,k_proj,v_proj,o_proj}.weight`
       * `model.language_model.layers.{0..51}.mlp.{gate_proj,up_proj,down_proj}.weight`
     For each quantized `<prefix>.weight`:
       * `<prefix>.weight`:        int8    [out_features, in_features]
       * `<prefix>.weight_scale`:  float32 [out_features, 1]
       * `<prefix>.weight_offset`: float32 [out_features, 1] (all zeros, symmetric)
   - Strictly protects sensitive layers as FP16 (`FLOAT`, zero quantization loss):
       * `lm_head.weight`
       * `model.language_model.embed_tokens.weight`
       * `model.language_model.layers.{0..51}.self_attn.gate_proj.weight`
         (mapped to `output_gate_proj` in vLLM for the per-head sigmoid attention gate)
       * All sandwich RMSNorms & final RMSNorm
       * Entire 50-layer ViT-G/14 vision tower (`model.vision_tower.*`),
         `model.vision_adapter.*`, and `model.vision_projection.*`
   - Emits `quant_model_description.json` (original HF checkpoint keys so vLLM's
     `MuseGlimmerForCausalLM.hf_to_vllm_mapper.get_rename_mapper()` maps every layer cleanly
     for `AscendModelSlimConfig310`), updated `model.safetensors.index.json`, updated
     `config.json` (`dtype="float16"`), and `quant_report.json`.

2. DFlash-2 assistant model (`Muse-Glimmer-1.5-30B-assistant`, 5L SWA-2048):
   - Quantizes the 5 decoder layers' heavy linear projections to symmetric per-output-channel
     INT8 (`<name>` int8 `[out, in]` + `<name>_scale` float32 `[out]`):
       * `--assistant-mode attn_mlp` (default): `self_attn.{q,k,v,o}_proj` + `mlp.{gate,up,down}_proj`
       * `--assistant-mode mlp`: `mlp.{gate,up,down}_proj` only
   - Strictly protects small/sensitive layers in FP16/FP32:
       * `fc.weight` (FP16; quality redline — never quantized)
       * `candidate_selector.{predecessor_codebook,successor_codebook}` (FP16, range-checked)
       * `candidate_selector.hidden_projection.weight` (FP32)
       * `layers.*.{attention_conv,mlp_conv}.kernel_projection.weight` (FP16, range-checked)
       * `layers.*.{attention_conv,mlp_conv}.base_kernel` (FP32)
       * All RMSNorm / QK-norm weights (`hidden_norm`, `norm`, `*_layernorm`, `*{q,k}_norm`) (FP32)
   - Emits `model.safetensors`, updated `config.json` (`dtype="float16"`), `quant_meta.json`,
     and `quant_report.json`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from safetensors.numpy import save_file as save_numpy_safetensors

FP16_MAX = 65504.0
FP16_SAFE_THRESHOLD = 60000.0

# ---------------------------------------------------------------------------
# Layer classification patterns
# ---------------------------------------------------------------------------

_MAIN_QUANT_RE = re.compile(
    r"^(?:model\.)?(?:language_model\.)?layers\.\d+\."
    r"(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj))\.weight$"
)
_MAIN_ATTN_GATE_RE = re.compile(
    r"^(?:model\.)?(?:language_model\.)?layers\.\d+\.self_attn\.(?:gate_proj|output_gate_proj)\.weight$"
)
_MAIN_LM_HEAD_NAMES = frozenset({"lm_head.weight", "model.language_model.lm_head.weight"})

_ASSIST_MLP_RE = re.compile(
    r"^(?:model\.)?layers\.\d+\.mlp\.(?:gate_proj|up_proj|down_proj)\.weight$"
)
_ASSIST_ATTN_RE = re.compile(
    r"^(?:model\.)?layers\.\d+\.self_attn\.(?:q_proj|k_proj|v_proj|o_proj)\.weight$"
)
_ASSIST_FP32_SUBSTRS = ("base_kernel", "norm", "hidden_projection")


def bf16_bytes_to_f32(t_bf16: torch.Tensor) -> np.ndarray:
    """Fast vectorized BF16 -> FP32 via uint16 bit-shift (avoids ARM64 scalar BF16 stall)."""
    u16 = t_bf16.contiguous().view(torch.uint16).numpy()
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def tensor_to_f32_np(t: torch.Tensor) -> np.ndarray:
    if t.dtype == torch.bfloat16:
        return bf16_bytes_to_f32(t)
    return t.contiguous().to(torch.float32).numpy()


def quantize_per_channel_sym_int8_np(
    w_f32: np.ndarray,
    *,
    scale_2d: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Symmetric per-output-channel INT8 quantization matching Ascend 310P W8A8_DYNAMIC.

    Args:
        w_f32: 2D float32 array of shape [out_features, in_features].
        scale_2d: If True, returns scale/offset shaped [out_features, 1] (ModelSlim
            AscendW8A8DynamicLinearMethod310 format). If False, returns 1D [out_features]
            (DFlash-2 assistant loader format).

    Returns:
        (q_int8, scale_f32, offset_f32, metrics_dict)
    """
    if w_f32.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {w_f32.shape}")
    if not np.isfinite(w_f32).all():
        raise ValueError("Non-finite values (NaN/Inf) detected in weight matrix before quantization")

    max_abs = np.max(np.abs(w_f32), axis=1, keepdims=True)
    max_abs = np.maximum(max_abs, 1e-8)
    scale_2d_arr = (max_abs / 127.0).astype(np.float32)
    q = np.clip(np.rint(w_f32 / scale_2d_arr), -127.0, 127.0).astype(np.int8)

    # Compute reconstruction accuracy metrics (rel L2 error, SQNR dB, max abs err)
    recon = q.astype(np.float32) * scale_2d_arr
    diff = w_f32 - recon
    sig_sq = float(np.sum(w_f32.astype(np.float64) ** 2))
    err_sq = float(np.sum(diff.astype(np.float64) ** 2))
    rel_err = math.sqrt(err_sq) / max(math.sqrt(sig_sq), 1e-12)
    sqnr_db = 10.0 * math.log10(max(sig_sq, 1e-24) / max(err_sq, 1e-24)) if err_sq > 0.0 else 99.0
    max_err = float(np.max(np.abs(diff))) if diff.size else 0.0

    scale_out = scale_2d_arr if scale_2d else scale_2d_arr.reshape(-1)
    offset_out = np.zeros_like(scale_out, dtype=np.float32)
    metrics = {
        "rel_err": rel_err,
        "sqnr_db": sqnr_db,
        "max_abs_err": max_err,
        "max_weight_abs": float(np.max(max_abs)),
    }
    return (
        np.ascontiguousarray(q),
        np.ascontiguousarray(scale_out),
        np.ascontiguousarray(offset_out),
        metrics,
    )


def should_quantize_main(
    name: str,
    *,
    quantize_attn_gate: bool = False,
    quantize_lm_head: bool = False,
) -> bool:
    """Return True iff `name` should be quantized to W8A8_DYNAMIC in Muse-Glimmer-1.5-30B."""
    if _MAIN_QUANT_RE.match(name):
        return True
    if quantize_attn_gate and _MAIN_ATTN_GATE_RE.match(name):
        return True
    if quantize_lm_head and name in _MAIN_LM_HEAD_NAMES:
        return True
    return False


def should_quantize_assistant(
    name: str,
    *,
    mode: str = "attn_mlp",
    quantize_conv_proj: bool = False,
) -> bool:
    """Return True iff `name` should be quantized in Muse-Glimmer-1.5-30B-assistant."""
    if mode not in ("attn_mlp", "mlp"):
        raise ValueError(f"Unsupported assistant mode: {mode!r} (expected 'attn_mlp' or 'mlp')")
    if _ASSIST_MLP_RE.match(name):
        return True
    if mode == "attn_mlp" and _ASSIST_ATTN_RE.match(name):
        return True
    if quantize_conv_proj and name.endswith(".kernel_projection.weight"):
        return True
    return False


def _convert_float_tensor_fp16_checked(name: str, t: torch.Tensor) -> tuple[np.ndarray, float]:
    """Convert BF16/FP32/FP16 tensor to FP16 with strict NaN/Inf and FP16-range guards."""
    if t.dtype in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8, torch.bool):
        return np.ascontiguousarray(t.contiguous().numpy()), 0.0
    arr_f32 = tensor_to_f32_np(t)
    if not np.isfinite(arr_f32).all():
        raise ValueError(f"Non-finite values (NaN/Inf) in protected tensor {name}")
    max_abs = float(np.max(np.abs(arr_f32))) if arr_f32.size else 0.0
    if max_abs > FP16_MAX:
        raise ValueError(f"FP16 overflow in protected tensor {name}: max_abs={max_abs} > {FP16_MAX}")
    arr_f16 = np.ascontiguousarray(arr_f32.astype(np.float16))
    if not np.isfinite(arr_f16).all():
        raise ValueError(f"Post-cast non-finite values in {name}")
    return arr_f16, max_abs


def _save_safetensors_atomic(tensors: dict[str, np.ndarray], dst_path: Path) -> None:
    tmp_path = dst_path.with_suffix(".safetensors.tmp")
    save_numpy_safetensors(tensors, str(tmp_path), metadata={"format": "pt"})
    os.chmod(tmp_path, 0o644)
    tmp_path.replace(dst_path)


def _copy_ancillary_files(src_dir: Path, dst_dir: Path) -> None:
    skip_names = {"config.json", "model.safetensors.index.json"}
    for entry in sorted(src_dir.iterdir()):
        if (
            entry.name in skip_names
            or entry.name.endswith(".safetensors")
            or entry.name.endswith(".safetensors.tmp")
            or entry.name.endswith(".aria2")
            or entry.name.endswith(".parts")
        ):
            continue
        target = dst_dir / entry.name
        if entry.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(entry, target)
        elif entry.is_file():
            shutil.copy2(entry, target)


def _write_updated_config(src_dir: Path, dst_dir: Path) -> None:
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    cfg.pop("quantization_config", None)
    cfg["dtype"] = "float16"
    if "torch_dtype" in cfg:
        cfg["torch_dtype"] = "float16"
    for sub_key in ("text_config", "vision_config"):
        sub = cfg.get(sub_key)
        if isinstance(sub, dict):
            sub.pop("quantization_config", None)
            sub["dtype"] = "float16"
            if "torch_dtype" in sub:
                sub["torch_dtype"] = "float16"
    (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main model (Muse-Glimmer-1.5-30B) shard worker & driver
# ---------------------------------------------------------------------------


def _prepare_output(src: Path, dst: Path) -> None:
    src, dst = src.resolve(), dst.resolve()
    if src == dst or src in dst.parents or dst in src.parents:
        raise ValueError("Source and destination directories must not overlap")
    dst.mkdir(parents=True, exist_ok=True)


def _resume_main_shard(src: Path, dst: Path, *, gate: bool, head: bool) -> dict[str, Any]:
    """Check headers against the requested policy. The source must be immutable.

    safe_open validates offsets and file length, while get_slice inspects only
    metadata. This is not a payload hash check and cannot detect a different
    revision with exactly the same shapes. Do not reuse a different run's dst.
    """
    expected: dict[str, tuple[str, list[int]]] = {}
    qmd = {}
    orig_bytes = 0
    total_bytes = 0
    num_quant = 0
    with safe_open(str(src), framework="pt", device="cpu") as f:
        for name in f.keys():
            view = f.get_slice(name)
            shape = view.get_shape()
            dtype = view.get_dtype()
            if dtype not in ("BF16", "F16", "F32"):
                raise ValueError(f"Unsupported source dtype for resume: {name} {dtype}")
            orig_bytes += math.prod(shape) * (4 if dtype == "F32" else 2)
            if should_quantize_main(name, quantize_attn_gate=gate, quantize_lm_head=head):
                if len(shape) != 2:
                    raise ValueError(f"Expected matrix for {name}")
                expected[name] = ("I8", shape)
                expected[name + "_scale"] = ("F32", [shape[0], 1])
                expected[name + "_offset"] = ("F32", [shape[0], 1])
                num_quant += 1
            else:
                expected[name] = ("F16", shape)
    with safe_open(str(dst), framework="pt", device="cpu") as f:
        if set(f.keys()) != set(expected):
            raise ValueError(f"Resume shard keys do not match requested quantization policy: {dst}")
        for name, (dtype, shape) in expected.items():
            view = f.get_slice(name)
            if view.get_dtype() != dtype or view.get_shape() != shape:
                raise ValueError(f"Resume dtype/shape mismatch for {name} in {dst}")
            qmd[name] = "FLOAT" if dtype == "F16" else "W8A8_DYNAMIC"
            total_bytes += math.prod(shape) * {"I8": 1, "F16": 2, "F32": 4}[dtype]
    return {
        "shard": dst.name,
        "orig_bytes": orig_bytes,
        "total_bytes": total_bytes,
        "num_quant": num_quant,
        "num_float": len(expected) - 3 * num_quant,
        "qmd_entries": qmd,
        "weight_map_entries": dict.fromkeys(expected, dst.name),
        "layer_stats": [],
        "max_float_abs": None,
    }


def _process_main_shard(task: dict[str, Any]) -> dict[str, Any]:
    src_path = Path(task["src_path"])
    dst_path = Path(task["dst_path"])
    out_filename = dst_path.name
    quantize_attn_gate: bool = task["quantize_attn_gate"]
    quantize_lm_head: bool = task["quantize_lm_head"]
    skip_existing: bool = task["skip_existing"]

    t0 = time.perf_counter()
    if skip_existing and dst_path.exists() and dst_path.stat().st_size > 0:
        return _resume_main_shard(src_path, dst_path, gate=quantize_attn_gate, head=quantize_lm_head)

    out_tensors: dict[str, np.ndarray] = {}
    qmd_entries: dict[str, str] = {}
    weight_map_entries: dict[str, str] = {}
    orig_bytes = 0
    total_bytes = 0
    num_quant = 0
    num_float = 0
    max_rel_err = 0.0
    sum_rel_err = 0.0
    min_sqnr_db = 999.0
    sum_sqnr_db = 0.0
    max_float_abs = 0.0
    layer_stats: list[dict[str, Any]] = []

    with safe_open(str(src_path), framework="pt", device="cpu") as f:
        for name in sorted(f.keys()):
            t = f.get_tensor(name)
            orig_bytes += t.numel() * t.element_size()

            if t.ndim == 2 and should_quantize_main(
                name,
                quantize_attn_gate=quantize_attn_gate,
                quantize_lm_head=quantize_lm_head,
            ):
                w_f32 = tensor_to_f32_np(t)
                w_i8, w_scale, w_offset, metrics = quantize_per_channel_sym_int8_np(
                    w_f32, scale_2d=True
                )
                s_name = f"{name}_scale"
                o_name = f"{name}_offset"

                out_tensors[name] = w_i8
                out_tensors[s_name] = w_scale
                out_tensors[o_name] = w_offset

                qmd_entries[name] = "W8A8_DYNAMIC"
                qmd_entries[s_name] = "W8A8_DYNAMIC"
                qmd_entries[o_name] = "W8A8_DYNAMIC"

                weight_map_entries[name] = out_filename
                weight_map_entries[s_name] = out_filename
                weight_map_entries[o_name] = out_filename

                total_bytes += w_i8.nbytes + w_scale.nbytes + w_offset.nbytes
                num_quant += 1
                sum_rel_err += metrics["rel_err"]
                max_rel_err = max(max_rel_err, metrics["rel_err"])
                sum_sqnr_db += metrics["sqnr_db"]
                min_sqnr_db = min(min_sqnr_db, metrics["sqnr_db"])
                layer_stats.append({"name": name, "shape": list(t.shape), **metrics})
            else:
                arr, m_abs = _convert_float_tensor_fp16_checked(name, t)
                out_tensors[name] = arr
                qmd_entries[name] = "FLOAT"
                weight_map_entries[name] = out_filename
                total_bytes += arr.nbytes
                num_float += 1
                max_float_abs = max(max_float_abs, m_abs)

    _save_safetensors_atomic(out_tensors, dst_path)

    return {
        "shard": out_filename,
        "dt": time.perf_counter() - t0,
        "orig_bytes": orig_bytes,
        "total_bytes": total_bytes,
        "num_quant": num_quant,
        "num_float": num_float,
        "max_rel_err": max_rel_err,
        "mean_rel_err": (sum_rel_err / num_quant) if num_quant else 0.0,
        "min_sqnr_db": min_sqnr_db if num_quant else 99.0,
        "mean_sqnr_db": (sum_sqnr_db / num_quant) if num_quant else 99.0,
        "max_float_abs": max_float_abs,
        "qmd_entries": qmd_entries,
        "weight_map_entries": weight_map_entries,
        "layer_stats": layer_stats,
    }


def quantize_main_model(
    src_dir: Path,
    dst_dir: Path,
    *,
    workers: int = 4,
    quantize_attn_gate: bool = False,
    quantize_lm_head: bool = False,
    skip_existing: bool = False,
) -> dict[str, Any]:
    """Quantize Muse-Glimmer-1.5-30B (BF16) -> Ascend 310P3 W8A8_DYNAMIC + FP16."""
    _prepare_output(src_dir, dst_dir)
    workers = max(1, min(16, workers))
    t_start = time.perf_counter()

    index_path = src_dir / "model.safetensors.index.json"
    if index_path.exists():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        shard_files = sorted(set(idx["weight_map"].values()))
    else:
        shard_files = sorted(p.name for p in src_dir.glob("*.safetensors"))
        if not shard_files:
            raise FileNotFoundError(f"No .safetensors files found in {src_dir}")

    if not shard_files or any(Path(fn).name != fn or not fn.endswith(".safetensors") for fn in shard_files):
        raise ValueError("Index must list local safetensors filenames")

    print(
        f"[Muse-30B W8A8] {src_dir} -> {dst_dir}\n"
        f"  shards={len(shard_files)}, workers={workers}, "
        f"quantize_attn_gate={quantize_attn_gate}, quantize_lm_head={quantize_lm_head}",
        flush=True,
    )

    tasks = [
        {
            "src_path": str(src_dir / fn),
            "dst_path": str(dst_dir / fn),
            "quantize_attn_gate": quantize_attn_gate,
            "quantize_lm_head": quantize_lm_head,
            "skip_existing": skip_existing,
        }
        for fn in shard_files
    ]

    all_qmd: dict[str, str] = {}
    all_weight_map: dict[str, str] = {}
    all_layer_stats: list[dict[str, Any]] = []
    orig_bytes = 0
    total_bytes = 0
    total_quant = 0
    total_float = 0
    measured_peaks: list[float] = []
    resumed_shards: list[str] = []

    def collect(done: int, res: dict[str, Any]) -> None:
        nonlocal orig_bytes, total_bytes, total_quant, total_float
        if all_weight_map.keys() & res["weight_map_entries"].keys():
            raise ValueError(f"Duplicate weight in shard {res['shard']}")
        all_qmd.update(res["qmd_entries"])
        all_weight_map.update(res["weight_map_entries"])
        all_layer_stats.extend(res["layer_stats"])
        orig_bytes += res["orig_bytes"]
        total_bytes += res["total_bytes"]
        total_quant += res["num_quant"]
        total_float += res["num_float"]
        if res["max_float_abs"] is None:
            resumed_shards.append(res["shard"])
            status = "resumed (headers only)"
        else:
            measured_peaks.append(res["max_float_abs"])
            status = f"{res['dt']:.1f}s"
            if res["num_quant"]:
                status += f", sqnr_min={res['min_sqnr_db']:.2f}dB"
        print(
            f"  [{done:2d}/{len(tasks)}] {res['shard']} "
            f"({res['orig_bytes']/1e9:.2f} -> {res['total_bytes']/1e9:.2f} GB, "
            f"w8a8={res['num_quant']}, fp16={res['num_float']}, {status})",
            flush=True,
        )

    if workers == 1 or len(tasks) == 1:
        for done, task in enumerate(tasks, 1):
            collect(done, _process_main_shard(task))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(_process_main_shard, task) for task in tasks]
            for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
                collect(done, future.result())

    sorted_wm = dict(sorted(all_weight_map.items()))
    out_index = {
        "metadata": {"total_size": total_bytes},
        "weight_map": sorted_wm,
    }
    (dst_dir / "model.safetensors.index.json").write_text(
        json.dumps(out_index, indent=2) + "\n", encoding="utf-8"
    )

    ordered_qmd: dict[str, Any] = {
        "version": "1.0.0",
        "metadata": {},
        "group_size": 0,
        "optional": {},
    }
    for k in sorted_wm:
        ordered_qmd[k] = all_qmd[k]
    (dst_dir / "quant_model_description.json").write_text(
        json.dumps(ordered_qmd, indent=2) + "\n", encoding="utf-8"
    )

    _copy_ancillary_files(src_dir, dst_dir)
    _write_updated_config(src_dir, dst_dir)

    all_layer_stats.sort(key=lambda x: x["sqnr_db"])
    measured = len(all_layer_stats)
    sqnr = [s["sqnr_db"] for s in all_layer_stats]
    rel = [s["rel_err"] for s in all_layer_stats]

    report = {
        "target": "main",
        "quant_format": "ascend_modelslim_w8a8_dynamic_310p",
        "src_dir": str(src_dir),
        "dst_dir": str(dst_dir),
        "quantize_attn_gate": quantize_attn_gate,
        "quantize_lm_head": quantize_lm_head,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "orig_bytes": orig_bytes,
        "quant_bytes": total_bytes,
        "compression_ratio": round(total_bytes / max(orig_bytes, 1), 4),
        "total_tensors_out": len(sorted_wm),
        "w8a8_linear_layers": total_quant,
        "float_tensors": total_float,
        "resumed_shards": sorted(resumed_shards),
        "measured_w8a8_layers": measured,
        "mean_rel_err": round(sum(rel) / measured, 6) if measured else None,
        "worst_rel_err": round(max(rel), 6) if measured else None,
        "mean_sqnr_db": round(sum(sqnr) / measured, 2) if measured else None,
        "worst_sqnr_db": round(min(sqnr), 2) if measured else None,
        "max_float_abs": round(max(measured_peaks), 4) if measured_peaks else None,
        "worst_10_layers": all_layer_stats[:10],
    }
    (dst_dir / "quant_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    print(
        f"\nQUANTIZE_MUSE_MAIN_W8A8_COMPLETE in {report['elapsed_s']}s:\n"
        f"  output_dir       = {dst_dir}\n"
        f"  size             = {orig_bytes/1e9:.2f} GB -> {total_bytes/1e9:.2f} GB "
        f"({report['compression_ratio']:.3f}x)\n"
        f"  w8a8_layers      = {total_quant} (x3 tensors = {total_quant*3})\n"
        f"  float_tensors    = {total_float}\n"
        f"  measured_layers  = {measured}/{total_quant} (excludes resumed shards)\n"
        f"  sqnr_db          = mean {report['mean_sqnr_db']}, worst {report['worst_sqnr_db']}\n"
        f"  rel_err          = mean {report['mean_rel_err']}, worst {report['worst_rel_err']}",
        flush=True,
    )
    return report


# ---------------------------------------------------------------------------
# DFlash-2 assistant model (Muse-Glimmer-1.5-30B-assistant) quantizer
# ---------------------------------------------------------------------------


def quantize_assistant_model(
    src_dir: Path,
    dst_dir: Path,
    *,
    mode: str = "attn_mlp",
    quantize_conv_proj: bool = False,
) -> dict[str, Any]:
    """Quantize Muse-Glimmer-1.5-30B-assistant (DFlash-2) to 310P W8A8_DYNAMIC."""
    _prepare_output(src_dir, dst_dir)
    t_start = time.perf_counter()

    src_weights_path = src_dir / "model.safetensors"
    if not src_weights_path.exists():
        raise FileNotFoundError(f"Expected {src_weights_path}")

    print(
        f"[Muse-Assistant DFlash2 W8A8] {src_dir} -> {dst_dir} "
        f"(mode={mode}, quantize_conv_proj={quantize_conv_proj})",
        flush=True,
    )

    out_tensors: dict[str, np.ndarray] = {}
    quant_names: list[str] = []
    kept_fp16_names: list[str] = []
    kept_fp32_names: list[str] = []
    layer_stats: list[dict[str, Any]] = []
    orig_bytes = 0
    new_bytes = 0
    max_float_abs = 0.0

    with safe_open(str(src_weights_path), framework="pt", device="cpu") as f:
        for name in sorted(f.keys()):
            t = f.get_tensor(name)
            orig_bytes += t.numel() * t.element_size()

            if t.ndim == 2 and should_quantize_assistant(
                name, mode=mode, quantize_conv_proj=quantize_conv_proj
            ):
                w_f32 = tensor_to_f32_np(t)
                w_i8, w_scale, _, metrics = quantize_per_channel_sym_int8_np(
                    w_f32, scale_2d=False
                )
                out_tensors[name] = w_i8
                out_tensors[f"{name}_scale"] = w_scale
                quant_names.append(name)
                new_bytes += w_i8.nbytes + w_scale.nbytes
                layer_stats.append({"name": name, "shape": list(t.shape), **metrics})
                print(
                    f"  [INT8] {name:56s} {str(tuple(t.shape)):16s} "
                    f"rel_err={metrics['rel_err']:.5f} sqnr={metrics['sqnr_db']:.2f}dB",
                    flush=True,
                )
            else:
                if t.dtype in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8, torch.bool):
                    arr = np.ascontiguousarray(t.contiguous().numpy())
                    m_abs = 0.0
                    kept_fp32_names.append(name)
                else:
                    arr_f32 = tensor_to_f32_np(t)
                    if not np.isfinite(arr_f32).all():
                        raise ValueError(f"Non-finite values in assistant tensor {name}")
                    m_abs = float(np.max(np.abs(arr_f32))) if arr_f32.size else 0.0
                    max_float_abs = max(max_float_abs, m_abs)
                    keep_fp32 = any(sub in name for sub in _ASSIST_FP32_SUBSTRS) or m_abs > FP16_SAFE_THRESHOLD
                    if keep_fp32:
                        arr = np.ascontiguousarray(arr_f32.astype(np.float32))
                        kept_fp32_names.append(name)
                    else:
                        arr = np.ascontiguousarray(arr_f32.astype(np.float16))
                        if not np.isfinite(arr).all():
                            raise ValueError(f"Post-cast non-finite values in assistant tensor {name}")
                        kept_fp16_names.append(name)

                out_tensors[name] = arr
                new_bytes += arr.nbytes
                print(
                    f"  [KEEP] {name:56s} {str(tuple(t.shape)):16s} "
                    f"{str(arr.dtype):10s} max={m_abs:.4g}",
                    flush=True,
                )

    _save_safetensors_atomic(out_tensors, dst_dir / "model.safetensors")
    _copy_ancillary_files(src_dir, dst_dir)
    _write_updated_config(src_dir, dst_dir)

    meta = {
        "quant_method": "w8a8_dynamic_310p",
        "assistant_mode": mode,
        "quantized_weights": quant_names,
        "kept_fp16_weights": kept_fp16_names,
        "kept_fp32_weights": kept_fp32_names,
        "orig_mb": round(orig_bytes / 1e6, 2),
        "quant_mb": round(new_bytes / 1e6, 2),
    }
    (dst_dir / "quant_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )

    layer_stats.sort(key=lambda x: x["sqnr_db"])
    mean_rel_err = (
        sum(s["rel_err"] for s in layer_stats) / len(layer_stats) if layer_stats else 0.0
    )
    mean_sqnr_db = (
        sum(s["sqnr_db"] for s in layer_stats) / len(layer_stats) if layer_stats else 99.0
    )
    report = {
        "target": "assistant",
        "quant_format": "dflash2_w8a8_dynamic_310p",
        "assistant_mode": mode,
        "src_dir": str(src_dir),
        "dst_dir": str(dst_dir),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "orig_bytes": orig_bytes,
        "quant_bytes": new_bytes,
        "compression_ratio": round(new_bytes / max(orig_bytes, 1), 4),
        "total_tensors_out": len(out_tensors),
        "w8a8_linear_layers": len(quant_names),
        "kept_fp16_tensors": len(kept_fp16_names),
        "kept_fp32_tensors": len(kept_fp32_names),
        "mean_rel_err": round(mean_rel_err, 6),
        "worst_rel_err": round(max((s["rel_err"] for s in layer_stats), default=0.0), 6),
        "mean_sqnr_db": round(mean_sqnr_db, 2),
        "worst_sqnr_db": round(min((s["sqnr_db"] for s in layer_stats), default=99.0), 2),
        "max_float_abs": round(max_float_abs, 4),
        "worst_10_layers": layer_stats[:10],
    }
    (dst_dir / "quant_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    print(
        f"\nQUANTIZE_MUSE_ASSISTANT_W8A8_COMPLETE in {report['elapsed_s']}s:\n"
        f"  output_dir       = {dst_dir}\n"
        f"  size             = {orig_bytes/1e9:.2f} GB -> {new_bytes/1e9:.2f} GB "
        f"({report['compression_ratio']:.3f}x)\n"
        f"  w8a8_layers      = {len(quant_names)} (mode={mode})\n"
        f"  kept_fp16/fp32   = {len(kept_fp16_names)} / {len(kept_fp32_names)} "
        f"(max_abs={max_float_abs:.4f})\n"
        f"  sqnr_db          = mean {report['mean_sqnr_db']:.2f} dB, worst {report['worst_sqnr_db']:.2f} dB",
        flush=True,
    )
    return report


def detect_target(src_dir: Path) -> str:
    cfg_path = src_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config.json in {src_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    archs = cfg.get("architectures") or []
    model_type = str(cfg.get("model_type", ""))
    if "DFlash2DraftModel" in archs or "dflash_config" in cfg or model_type == "muse_glimmer_assistant":
        return "assistant"
    if "muse_glimmer" in model_type or any("MuseGlimmer" in a for a in archs):
        return "main"
    raise ValueError(
        f"Could not auto-detect target from {cfg_path} "
        f"(model_type={model_type!r}, architectures={archs!r}); pass --target main|assistant."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline BF16 -> Ascend 310P3 W8A8_DYNAMIC quantizer for Muse Glimmer 1.5 30B & Assistant."
    )
    parser.add_argument("--src", required=True, help="Source BF16 model directory")
    parser.add_argument("--dst", required=True, help="Destination quantized model directory")
    parser.add_argument(
        "--target",
        choices=("auto", "main", "assistant"),
        default="auto",
        help="Target checkpoint kind (default: auto-detect from config.json)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel shard workers for main model (default 4 for HDD/SATA RAID; capped <= 16)",
    )
    parser.add_argument(
        "--quantize-attn-gate",
        action="store_true",
        help="[main] Also quantize self_attn.gate_proj (output_gate_proj). Default keeps FP16.",
    )
    parser.add_argument(
        "--quantize-lm-head",
        action="store_true",
        help="[main] Also quantize lm_head.weight. Default keeps FP16.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="[main] Resume only the same immutable source revision. Checks headers, not content hashes.",
    )
    parser.add_argument(
        "--assistant-mode",
        choices=("attn_mlp", "mlp"),
        default="attn_mlp",
        help="[assistant] Quantize 5L attn+mlp (default) or mlp-only.",
    )
    parser.add_argument(
        "--quantize-conv-proj",
        action="store_true",
        help="[assistant] Also quantize attention_conv/mlp_conv kernel_projection. Default keeps FP16.",
    )
    args = parser.parse_args(argv)

    src_dir = Path(args.src)
    dst_dir = Path(args.dst)
    target = detect_target(src_dir) if args.target == "auto" else args.target

    if target == "main":
        quantize_main_model(
            src_dir,
            dst_dir,
            workers=args.workers,
            quantize_attn_gate=args.quantize_attn_gate,
            quantize_lm_head=args.quantize_lm_head,
            skip_existing=args.skip_existing,
        )
    else:
        quantize_assistant_model(
            src_dir,
            dst_dir,
            mode=args.assistant_mode,
            quantize_conv_proj=args.quantize_conv_proj,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
