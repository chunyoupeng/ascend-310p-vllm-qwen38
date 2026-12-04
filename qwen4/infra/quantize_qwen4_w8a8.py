#!/usr/bin/env python3
"""Offline FP8/BF16 -> Ascend 310P W8A8_DYNAMIC + FP16 quantizer for Qwen4-35B-A3B.

Converts `/home/models/Qwen4-35B-A3B-FP8` (33 shards, 60.2 GB) into
`/home/models/Qwen4-35B-A3B-w8a8` in exact `vllm-ascend` ModelSlim (`--quantization ascend`)
format for Ascend 310P3 (`TP=4`, `dtype=float16`, `--engram-config '{"cpu_offload": true}'`):

1. Routed MoE experts (40 main layers x 256 experts x {gate,up,down}_proj) +
   MTP routed experts (1 MTP layer x 256 experts x {gate,up,down}_proj):
   - Exact 128x128 block FP8 E4M3FN -> FP32 dequantization using `weight_scale_inv`.
   - Symmetric per-output-channel INT8 quantization (`W8A8_DYNAMIC`):
       * `.weight`:        int8    [out_features, in_features]
       * `.weight_scale`:  float32 [out_features, 1]
       * `.weight_offset`: float32 [out_features, 1] (all zeros, symmetric)
   - Marked `"W8A8_DYNAMIC"` in `quant_model_description.json`.
   - Executes natively via `AscendW8A8DynamicFusedMoEMethod310`
     (`npu_quant_grouped_matmul_dequant(quant_mode="pertoken")` + `npu_swiglu`),
     avoiding `aclnnAddRmsNormDynamicQuantV2` completely.

2. Per-Layer N-gram Embedding (PLE) table (`layers.1.ple.ple_embedding.ngram_embedding.shard_0..127.weight`):
   - Exact FP8 E4M3FN * global `weight_scale` -> FP16 (`FLOAT`, 40.96 GB total = 10.24 GB/rank
     offloaded to host DDR4 RAM via `AscendPLEHostEmbedding310P`).
   - Drops global `ngram_embedding.weight_scale` so `Qwen4ExpPLEUnquantizedEmbeddingMethod`
     loads cleanly with zero extra quantization loss and zero runtime dequant math.
   - Marked `"FLOAT"` in `quant_model_description.json`.

3. All dense weights (attention, QSA indexer, GDN linear_attn, hyper-connections,
   shared_expert, routers, norms, embeddings, lm_head, vision, PLE dense, MTP dense):
   - Vectorized BF16 -> FP32 (`uint16 << 16`) -> FP16 conversion (avoids Kunpeng-920
     scalar BF16 emulation) with strict `max_abs < 65504` & NaN/Inf checks.
   - Preserves `int64` PLE metadata tensors (`layer_multipliers`, `ngram_heads_offsets`,
     `ngram_heads_vocab_sizes`) untouched.
   - Marked `"FLOAT"` in `quant_model_description.json` (avoids 310P `W8A8_DYNAMIC` linear
     known accuracy issues while keeping total NPU weights at ~10.0 GB/card on TP=4).

4. Config & ancillary files:
   - Copies all tokenizer/processor/code files (including `tokenizer-compat/`).
   - Writes updated `config.json` with `quantization_config` removed and `text_config.dtype="float16"`.
   - Writes `model.safetensors.index.json` and `quant_model_description.json`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from safetensors.numpy import save_file as save_numpy_safetensors

BLOCK_SIZE = 128
FP16_MAX = 65504.0


def build_fp8_e4m3fn_lut() -> np.ndarray:
    """Build bit-exact 256-entry FP8 E4M3FN -> FP32 lookup table using PyTorch."""
    raw = torch.arange(256, dtype=torch.uint8)
    f32 = raw.view(torch.float8_e4m3fn).to(torch.float32).numpy().copy()
    return f32


def bf16_bytes_to_f32(t_bf16: torch.Tensor) -> np.ndarray:
    """Fast vectorized BF16 -> FP32 via uint16 bit-shift (no Kunpeng-920 BF16 stall)."""
    u16 = t_bf16.view(torch.uint16).numpy()
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def dequant_fp8_block128(
    raw_u8: np.ndarray,
    scale_inv_f32: np.ndarray,
    fp8_lut: np.ndarray,
) -> np.ndarray:
    """Dequantize 128x128 block FP8 weight [out, in] with `weight_scale_inv` [out//128, in//128]."""
    out_dim, in_dim = raw_u8.shape
    bo, bi = scale_inv_f32.shape
    if out_dim != bo * BLOCK_SIZE or in_dim != bi * BLOCK_SIZE:
        raise ValueError(
            f"Block FP8 shape mismatch: weight={(out_dim, in_dim)}, scale_inv={(bo, bi)}"
        )
    w_f32 = fp8_lut[raw_u8].reshape(bo, BLOCK_SIZE, bi, BLOCK_SIZE)
    w_f32 *= scale_inv_f32[:, None, :, None]
    return w_f32.reshape(out_dim, in_dim)


def quantize_per_channel_sym_int8_np(
    w_f32: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Symmetric per-output-channel INT8 quantization matching Ascend W8A8_DYNAMIC."""
    max_abs = np.max(np.abs(w_f32), axis=1, keepdims=True)
    max_abs = np.maximum(max_abs, 1e-8)
    scale = (max_abs / 127.0).astype(np.float32)  # [out, 1]
    q = np.clip(np.rint(w_f32 / scale), -127.0, 127.0).astype(np.int8)
    offset = np.zeros_like(scale, dtype=np.float32)  # [out, 1]
    # Fast relative reconstruction error diagnostic
    diff_norm = float(np.linalg.norm(w_f32 - q.astype(np.float32) * scale))
    orig_norm = max(float(np.linalg.norm(w_f32)), 1e-8)
    return np.ascontiguousarray(q), np.ascontiguousarray(scale), np.ascontiguousarray(offset), diff_norm / orig_norm


def is_expert_weight(name: str) -> bool:
    return (
        ".mlp.experts." in name
        and name.endswith(".weight")
        and (name.startswith("model.language_model.layers.") or name.startswith("mtp.layers."))
    )


def is_ple_shard_weight(name: str) -> bool:
    return ".ple_embedding.ngram_embedding.shard_" in name and name.endswith(".weight")


def is_ple_global_scale(name: str) -> bool:
    return name.endswith(".ple_embedding.ngram_embedding.weight_scale")


def process_one_shard(task: dict[str, Any]) -> dict[str, Any]:
    src_path = Path(task["src_path"])
    dst_path = Path(task["dst_path"])
    out_filename = dst_path.name
    ple_scale_f32: float = task["ple_scale_f32"]
    ple_mode: str = task["ple_mode"]
    skip_existing: bool = task["skip_existing"]

    t0 = time.perf_counter()
    fp8_lut = build_fp8_e4m3fn_lut()
    ple_fp16_lut = np.clip(fp8_lut * ple_scale_f32, -FP16_MAX, FP16_MAX).astype(np.float16)

    out_tensors: dict[str, np.ndarray] = {}
    qmd_entries: dict[str, str] = {}
    weight_map_entries: dict[str, str] = {}
    total_bytes = 0
    num_experts = 0
    num_ple = 0
    num_float = 0
    max_expert_rel_err = 0.0
    sum_expert_rel_err = 0.0
    max_float_abs = 0.0

    with safe_open(str(src_path), framework="pt", device="cpu") as f:
        keys = sorted(f.keys())
        key_set = set(keys)

        for name in keys:
            # Handled alongside expert `.weight`
            if name.endswith(".weight_scale_inv"):
                continue
            # Handled by baking global scale into FP16 PLE shards
            if is_ple_global_scale(name):
                continue

            t = f.get_tensor(name)

            if is_expert_weight(name):
                scale_key = f"{name}_scale_inv"
                if t.dtype == torch.float8_e4m3fn:
                    if scale_key not in key_set:
                        raise KeyError(f"Missing {scale_key} in {src_path.name}")
                    scale_inv = f.get_tensor(scale_key).to(torch.float32).numpy()
                    w_f32 = dequant_fp8_block128(t.view(torch.uint8).numpy(), scale_inv, fp8_lut)
                elif t.dtype == torch.bfloat16:
                    w_f32 = bf16_bytes_to_f32(t)
                else:
                    w_f32 = t.to(torch.float32).numpy()

                if not np.isfinite(w_f32).all():
                    raise ValueError(f"Non-finite values in expert weight {name}")

                w_i8, w_scale, w_offset, rel_err = quantize_per_channel_sym_int8_np(w_f32)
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
                num_experts += 1
                sum_expert_rel_err += rel_err
                if rel_err > max_expert_rel_err:
                    max_expert_rel_err = rel_err

            elif is_ple_shard_weight(name):
                if ple_mode != "fp16":
                    raise ValueError(f"Unsupported ple_mode={ple_mode}")
                if t.dtype == torch.float8_e4m3fn:
                    # Direct 256-entry uint8 -> float16 LUT (bit-exact FP8*scale -> FP16)
                    w_f16 = np.ascontiguousarray(ple_fp16_lut[t.view(torch.uint8).numpy()])
                elif t.dtype == torch.bfloat16:
                    w_f32 = bf16_bytes_to_f32(t)
                    w_f16 = np.ascontiguousarray(w_f32.astype(np.float16))
                else:
                    w_f16 = np.ascontiguousarray(t.to(torch.float16).numpy())

                if not np.isfinite(w_f16).all():
                    raise ValueError(f"Non-finite values in PLE shard {name}")

                out_tensors[name] = w_f16
                qmd_entries[name] = "FLOAT"
                weight_map_entries[name] = out_filename
                total_bytes += w_f16.nbytes
                num_ple += 1

            else:
                if t.dtype == torch.bfloat16:
                    arr_f32 = bf16_bytes_to_f32(t)
                    if not np.isfinite(arr_f32).all():
                        raise ValueError(f"Non-finite values in {name}")
                    m = float(np.max(np.abs(arr_f32))) if arr_f32.size else 0.0
                    if m > FP16_MAX:
                        raise ValueError(f"FP16 overflow in {name}: max_abs={m}")
                    if m > max_float_abs:
                        max_float_abs = m
                    arr = np.ascontiguousarray(arr_f32.astype(np.float16))
                elif t.dtype in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8, torch.bool):
                    arr = np.ascontiguousarray(t.numpy())
                elif t.dtype == torch.float32:
                    arr = np.ascontiguousarray(t.numpy())
                elif t.dtype == torch.float16:
                    arr = np.ascontiguousarray(t.numpy())
                else:
                    raise ValueError(f"Unexpected dtype {t.dtype} for tensor {name}")

                out_tensors[name] = arr
                qmd_entries[name] = "FLOAT"
                weight_map_entries[name] = out_filename
                total_bytes += arr.nbytes
                num_float += 1

    if not (skip_existing and dst_path.exists() and dst_path.stat().st_size > 0):
        tmp_path = dst_path.with_suffix(".safetensors.tmp")
        save_numpy_safetensors(out_tensors, str(tmp_path), metadata={"format": "pt"})
        os.chmod(tmp_path, 0o644)
        tmp_path.replace(dst_path)

    dt = time.perf_counter() - t0
    return {
        "shard": out_filename,
        "dt": dt,
        "total_bytes": total_bytes,
        "num_experts": num_experts,
        "num_ple": num_ple,
        "num_float": num_float,
        "max_expert_rel_err": max_expert_rel_err,
        "mean_expert_rel_err": (sum_expert_rel_err / num_experts) if num_experts else 0.0,
        "max_float_abs": max_float_abs,
        "qmd_entries": qmd_entries,
        "weight_map_entries": weight_map_entries,
    }


def extract_ple_global_scale(src_dir: Path, weight_map: dict[str, str]) -> float:
    scale_keys = [k for k in weight_map if is_ple_global_scale(k)]
    if not scale_keys:
        return 1.0
    if len(scale_keys) != 1:
        raise ValueError(f"Expected 1 PLE weight_scale, found {scale_keys}")
    sk = scale_keys[0]
    fn = weight_map[sk]
    with safe_open(str(src_dir / fn), framework="pt", device="cpu") as f:
        t = f.get_tensor(sk)
        if t.dtype == torch.bfloat16:
            val = float(bf16_bytes_to_f32(t).reshape(-1)[0])
        else:
            val = float(t.to(torch.float32).reshape(-1)[0].item())
    return val


def copy_ancillary_files(src_dir: Path, dst_dir: Path) -> None:
    """Copy all non-safetensors files and directories (including tokenizer-compat/)."""
    skip_names = {"config.json", "model.safetensors.index.json"}
    for entry in sorted(src_dir.iterdir()):
        if entry.name in skip_names or entry.name.endswith(".safetensors") or entry.name.endswith(".parts"):
            continue
        target = dst_dir / entry.name
        if entry.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(entry, target)
        elif entry.is_file():
            shutil.copy2(entry, target)


def write_updated_config(src_dir: Path, dst_dir: Path) -> None:
    cfg = json.load(open(src_dir / "config.json"))
    # Remove source FP8 quantization_config so `--quantization ascend` reads quant_model_description.json
    cfg.pop("quantization_config", None)
    if "text_config" in cfg and isinstance(cfg["text_config"], dict):
        cfg["text_config"]["dtype"] = "float16"
        cfg["text_config"].pop("quantization_config", None)
    if "dtype" in cfg:
        cfg["dtype"] = "float16"
    with open(dst_dir / "config.json", "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Qwen4-35B-A3B FP8 -> Ascend 310P W8A8_DYNAMIC + FP16 quantizer.")
    parser.add_argument("--src", default="/home/models/Qwen4-35B-A3B-FP8")
    parser.add_argument("--dst", default="/home/models/Qwen4-35B-A3B-w8a8")
    parser.add_argument("--workers", type=int, default=12, help="Parallel shard workers (capped <=16)")
    parser.add_argument("--ple-mode", choices=("fp16",), default="fp16")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    workers = max(1, min(16, args.workers))
    src_dir = Path(args.src)
    dst_dir = Path(args.dst)
    dst_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    idx = json.load(open(src_dir / "model.safetensors.index.json"))
    weight_map: dict[str, str] = idx["weight_map"]
    shard_files = sorted(set(weight_map.values()))
    ple_scale_f32 = extract_ple_global_scale(src_dir, weight_map)
    print(
        f"Quantizing {src_dir} -> {dst_dir}\n"
        f"  shards={len(shard_files)}, workers={workers}, ple_mode={args.ple_mode}, "
        f"ple_scale={ple_scale_f32:.10g}",
        flush=True,
    )

    tasks = [
        {
            "src_path": str(src_dir / fn),
            "dst_path": str(dst_dir / fn),
            "ple_scale_f32": ple_scale_f32,
            "ple_mode": args.ple_mode,
            "skip_existing": args.skip_existing,
        }
        for fn in shard_files
    ]

    all_qmd: dict[str, Any] = {
        "version": "1.0.0",
        "metadata": {},
        "group_size": 0,
        "optional": {},
    }
    all_weight_map: dict[str, str] = {}
    total_bytes = 0
    total_experts = 0
    total_ple = 0
    total_float = 0
    worst_rel_err = 0.0
    max_float_abs = 0.0

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(process_one_shard, t): t["src_path"] for t in tasks}
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            done += 1
            all_qmd.update(res["qmd_entries"])
            all_weight_map.update(res["weight_map_entries"])
            total_bytes += res["total_bytes"]
            total_experts += res["num_experts"]
            total_ple += res["num_ple"]
            total_float += res["num_float"]
            worst_rel_err = max(worst_rel_err, res["max_expert_rel_err"])
            max_float_abs = max(max_float_abs, res["max_float_abs"])
            print(
                f"  [{done:2d}/{len(tasks)}] {res['shard']} "
                f"({res['total_bytes']/1e9:.2f} GB, exp={res['num_experts']}, ple={res['num_ple']}, "
                f"flt={res['num_float']}, rel_err={res['mean_expert_rel_err']:.5f}, {res['dt']:.1f}s)",
                flush=True,
            )

    # Sort keys deterministically for clean JSON diffs
    sorted_wm = dict(sorted(all_weight_map.items()))
    out_index = {
        "metadata": {"total_size": total_bytes},
        "weight_map": sorted_wm,
    }
    with open(dst_dir / "model.safetensors.index.json", "w") as f:
        json.dump(out_index, f, indent=2)
        f.write("\n")

    # Put ModelSlim metadata keys first, then sorted tensor keys
    ordered_qmd: dict[str, Any] = {
        "version": "1.0.0",
        "metadata": {},
        "group_size": 0,
        "optional": {},
    }
    for k in sorted(all_weight_map.keys()):
        ordered_qmd[k] = all_qmd[k]
    with open(dst_dir / "quant_model_description.json", "w") as f:
        json.dump(ordered_qmd, f, indent=2)
        f.write("\n")

    copy_ancillary_files(src_dir, dst_dir)
    write_updated_config(src_dir, dst_dir)

    dt_all = time.perf_counter() - t_start
    print(
        f"\nQUANTIZE_QWEN4_W8A8_COMPLETE in {dt_all:.1f}s:\n"
        f"  output_dir       = {dst_dir}\n"
        f"  total_size       = {total_bytes/1e9:.2f} GB\n"
        f"  total_tensors    = {len(sorted_wm)}\n"
        f"  w8a8_experts     = {total_experts} (x3 tensors = {total_experts*3})\n"
        f"  ple_fp16_shards  = {total_ple}\n"
        f"  float_dense      = {total_float}\n"
        f"  worst_exp_relerr = {worst_rel_err:.5f}\n"
        f"  max_float_abs    = {max_float_abs:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
