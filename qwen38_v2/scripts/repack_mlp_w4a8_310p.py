#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline Group-128 Symmetric W4A8 repacker for Qwen3.8-27B 64-layer MLP on 310P3.

Strictly converts ONLY the 64 language-model MLP projections:
  model.language_model.layers.<0..63>.mlp.{gate_proj,up_proj,down_proj}
from W8A8_DYNAMIC (or FP16/BF16) into Group-128 INT4 packed weights + FP32 group
scales at a NEW destination directory (default: /home/models/Qwen3.8-27B-mlp-w4a8-310p).

Hardware & precision redlines enforced:
  - NEVER modifies the source directory or any *w8a8* / *prod* directory.
  - NEVER touches GDN in_proj_ba / in_proj_b / in_proj_a / in_proj_qkvz / out_proj,
    Full-Attention qkv / o_proj, lm_head, mtp, visual blocks, or DFlash2.
  - Packs each Group-128 [g*128 : (g+1)*128] into 64 bytes:
      q_lo = q[:, g*128 + j], q_hi = q[:, g*128 + 64 + j]  (j in 0..63, q in [-8, +7])
      packed_u8 = ((q_hi + 8) << 4) | (q_lo + 8)
    stored as int8 [N, K // 2] + float32 weight_scale [N, K // 128], which slices
    cleanly across TP=4 MergedColumnParallelLinear (dim 0) & RowParallelLinear (dim 1).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import glob
import json
import os
import re
import shutil
import time
from typing import Any

import torch

GROUP_SIZE = 128
_MLP_WEIGHT_RE = re.compile(
    r"^model\.language_model\.layers\.([0-9]+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$"
)
_FORBIDDEN_TOKENS = (
    "visual",
    "linear_attn",
    "in_proj_ba",
    "in_proj_b",
    "in_proj_a",
    "in_proj_qkv",
    "in_proj_z",
    "self_attn",
    "lm_head",
    "mtp",
    "dflash",
    "CandidateSelector",
    "kernel_projection",
)


def is_target_mlp_weight(tensor_name: str) -> bool:
    """Return True iff tensor_name is one of the 64*3 language-model MLP weights."""
    if any(tok in tensor_name for tok in _FORBIDDEN_TOKENS):
        return False
    m = _MLP_WEIGHT_RE.match(tensor_name)
    if m is None:
        return False
    layer_idx = int(m.group(1))
    return 0 <= layer_idx < 64


def validate_paths(src_dir: str, dst_dir: str) -> tuple[str, str]:
    """Ensure dst_dir never aliases or overwrites src_dir or any protected prod/w8a8 dir."""
    src_real = os.path.realpath(os.path.abspath(src_dir))
    dst_real = os.path.realpath(os.path.abspath(dst_dir))
    if src_real == dst_real:
        raise ValueError(f"Destination must not equal source directory: {dst_real}")
    dst_base = os.path.basename(dst_real).lower()
    if (
        "prod" in dst_base
        or ("w8a8" in dst_base and "w4a8" not in dst_base)
        or "dflash" in dst_base
    ):
        raise ValueError(f"Refusing to write into protected model directory: {dst_real}")
    return src_real, dst_real


def quantize_pack_group128_w4(
    w_fp32: torch.Tensor,
    *,
    act_importance: torch.Tensor | None = None,
    grid_steps: int = 17,
    row_chunk: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """MSE-optimal + closed-form LSQ Group-128 INT4 [-8, +7] quantizer & nibble packer.

    Args:
        w_fp32: [N, K] float32 weight matrix (K % 128 == 0).
        act_importance: optional [K] positive channel importance (e.g. E[x_k^2]).
    Returns:
        w_packed_i8: [N, K // 2] int8 (raw bytes of ((q_hi + 8) << 4) | (q_lo + 8)).
        group_scales: [N, K // 128] float32.
    """
    if w_fp32.ndim != 2 or (w_fp32.shape[1] % GROUP_SIZE) != 0:
        raise ValueError(f"Expected 2D weight with K % 128 == 0, got {tuple(w_fp32.shape)}")
    n_rows, k_cols = int(w_fp32.shape[0]), int(w_fp32.shape[1])
    num_groups = k_cols // GROUP_SIZE

    imp = None
    if act_importance is not None:
        imp = act_importance.detach().float().reshape(1, num_groups, GROUP_SIZE).clamp_min(1e-8)

    alphas = torch.linspace(0.72, 1.00, steps=max(1, int(grid_steps)), dtype=torch.float32, device=w_fp32.device)
    packed_out = torch.empty((n_rows, k_cols // 2), dtype=torch.int8, device="cpu")
    scales_out = torch.empty((n_rows, num_groups), dtype=torch.float32, device="cpu")

    with torch.no_grad():
        for start in range(0, n_rows, row_chunk):
            end = min(start + row_chunk, n_rows)
            wg = w_fp32[start:end].float().view(end - start, num_groups, GROUP_SIZE)
            pos_scale = wg.clamp_min(0.0).amax(dim=-1) / 7.0
            neg_scale = (-wg).clamp_min(0.0).amax(dim=-1) / 8.0
            base_scale = torch.maximum(pos_scale, neg_scale).clamp_min(1e-7)

            best_err = torch.full((end - start, num_groups), float("inf"), dtype=torch.float32, device=wg.device)
            best_q = torch.zeros_like(wg, dtype=torch.int8)
            best_s = base_scale.clone()

            for alpha in alphas:
                cand_s = (base_scale * alpha).clamp_min(1e-7)
                q = torch.clamp(torch.round(wg / cand_s.unsqueeze(-1)), -8.0, 7.0)
                if imp is not None:
                    wq_num = (wg * q * imp).sum(dim=-1)
                    qq_den = (q * q * imp).sum(dim=-1)
                else:
                    wq_num = (wg * q).sum(dim=-1)
                    qq_den = (q * q).sum(dim=-1)
                lsq_s = torch.where(qq_den > 0.0, (wq_num / qq_den.clamp_min(1e-12)).clamp_min(1e-7), cand_s)
                diff = wg - q * lsq_s.unsqueeze(-1)
                err = ((diff * diff) * imp).sum(dim=-1) if imp is not None else (diff * diff).sum(dim=-1)
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_s = torch.where(better, lsq_s, best_s)
                best_q = torch.where(better.unsqueeze(-1), q.to(torch.int8), best_q)

            u = (best_q.to(torch.int16) + 8) & 0x0F  # [chunk, G, 128] in [0..15]
            u_lo = u[:, :, :64]
            u_hi = u[:, :, 64:]
            packed_u8 = ((u_hi << 4) | u_lo).to(torch.uint8)
            packed_out[start:end].copy_(packed_u8.view(torch.int8).reshape(end - start, k_cols // 2).cpu())
            scales_out[start:end].copy_(best_s.cpu())

    return packed_out, scales_out


def unpack_dequant_group128_w4(w_packed_i8: torch.Tensor, group_scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact inverse of quantize_pack_group128_w4 -> (q_int8 [N, K], w_dequant_fp32 [N, K])."""
    n_rows, k_half = int(w_packed_i8.shape[0]), int(w_packed_i8.shape[1])
    k_cols = k_half * 2
    num_groups = k_cols // GROUP_SIZE
    raw = w_packed_i8.view(torch.uint8).reshape(n_rows, num_groups, 64)
    q_lo = (raw & 0x0F).to(torch.int16) - 8
    q_hi = ((raw >> 4) & 0x0F).to(torch.int16) - 8
    q_i8 = torch.cat((q_lo, q_hi), dim=-1).to(torch.int8).reshape(n_rows, k_cols)
    w_deq = q_i8.float().view(n_rows, num_groups, GROUP_SIZE) * group_scales.float().unsqueeze(-1)
    return q_i8, w_deq.reshape(n_rows, k_cols)


def _load_scale_from_src(src_dir: str, scale_key: str, fallback_file: str, weight_map: dict[str, str]) -> torch.Tensor:
    from safetensors import safe_open

    shard_name = weight_map.get(scale_key, os.path.basename(fallback_file))
    shard_path = os.path.join(src_dir, shard_name)
    with safe_open(shard_path, framework="pt", device="cpu") as sf:
        return sf.get_tensor(scale_key)


def process_shard_task(args_tuple: tuple[str, str, str, dict[str, str], dict[str, Any] | None, int]) -> tuple[str, int, int]:
    from safetensors import safe_open
    from safetensors.torch import save_file

    sf_path, src_dir, dst_dir, weight_map, calib_map, grid_steps = args_tuple
    bn = os.path.basename(sf_path)
    dst_path = os.path.join(dst_dir, bn)

    with safe_open(sf_path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        has_mlp = any(is_target_mlp_weight(k) for k in keys)
        if not has_mlp:
            shutil.copy2(sf_path, dst_path)
            return bn, 0, os.path.getsize(dst_path)

        metadata = f.metadata()
        tensors: dict[str, torch.Tensor] = {}
        skip_scales: set[str] = set()
        repacked_count = 0

        for k in keys:
            if is_target_mlp_weight(k):
                prefix = k[:-7]
                skip_scales.add(prefix + ".weight_scale")
                skip_scales.add(prefix + ".weight_offset")

        for k in keys:
            if k in skip_scales:
                continue
            w = f.get_tensor(k)
            if is_target_mlp_weight(k):
                prefix = k[:-7]
                if w.dtype == torch.int8:
                    ws_orig = _load_scale_from_src(src_dir, prefix + ".weight_scale", sf_path, weight_map)
                    w_fp32 = w.float() * ws_orig.float().reshape(-1, 1)
                else:
                    w_fp32 = w.float()
                act_imp = calib_map.get(prefix) if calib_map else None
                w_pack, ws_grp = quantize_pack_group128_w4(w_fp32, act_importance=act_imp, grid_steps=grid_steps)
                tensors[k] = w_pack
                tensors[prefix + ".weight_scale"] = ws_grp
                tensors[prefix + ".weight_offset"] = torch.zeros((w_pack.shape[0], 1), dtype=torch.float32)
                repacked_count += 1
            else:
                tensors[k] = w

    save_file(tensors, dst_path, metadata=metadata)
    return bn, repacked_count, os.path.getsize(dst_path)


def update_quant_description(desc: dict[str, str]) -> tuple[dict[str, str], int]:
    """Rewrite ONLY the 64-layer MLP entries to W4A8_DYNAMIC; preserve all others verbatim."""
    updated: dict[str, str] = {}
    mlp_count = 0
    for k, v in desc.items():
        if k.endswith((".weight", ".weight_scale", ".weight_offset")):
            stem = k.rsplit(".", 1)[0] + ".weight"
            if is_target_mlp_weight(stem):
                updated[k] = "W4A8_DYNAMIC"
                if k.endswith(".weight"):
                    mlp_count += 1
                continue
        updated[k] = v
    return updated, mlp_count


def repack_model_dir(
    src_dir: str,
    dst_dir: str,
    *,
    workers: int = 9,
    grid_steps: int = 17,
    calib_path: str | None = None,
) -> dict[str, Any]:
    src_real, dst_real = validate_paths(src_dir, dst_dir)
    if not os.path.isdir(src_real):
        raise FileNotFoundError(f"Source model directory not found: {src_real}")
    os.makedirs(dst_real, exist_ok=True)

    calib_map: dict[str, torch.Tensor] | None = None
    if calib_path:
        calib_map = torch.load(calib_path, map_location="cpu")

    weight_map: dict[str, str] = {}
    index_files = [
        fn for fn in ("quant_model_weights.safetensors.index.json", "model.safetensors.index.json")
        if os.path.isfile(os.path.join(src_real, fn))
    ]
    for idx_fn in index_files:
        with open(os.path.join(src_real, idx_fn), encoding="utf-8") as fh:
            idx_data = json.load(fh)
        weight_map.update(idx_data.get("weight_map", {}))

    shards = sorted(glob.glob(os.path.join(src_real, "*.safetensors")))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in {src_real}")

    t0 = time.time()
    tasks = [(sf, src_real, dst_real, weight_map, calib_map, grid_steps) for sf in shards]
    total_repacked = 0
    total_bytes = 0

    if workers <= 1 or len(tasks) == 1:
        results = [process_shard_task(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
            results = list(ex.map(process_shard_task, tasks))

    for bn, cnt, nbytes in results:
        total_repacked += cnt
        total_bytes += nbytes
        print(f"[repack_mlp_w4a8] {bn}: repacked_mlp={cnt} size_MB={nbytes / (1024**2):.1f} ({time.time() - t0:.1f}s)", flush=True)

    # Copy non-safetensors metadata and update quant_model_description.json + index total_size
    for item in os.listdir(src_real):
        if item.endswith(".safetensors"):
            continue
        s_item = os.path.join(src_real, item)
        d_item = os.path.join(dst_real, item)
        if not os.path.isfile(s_item):
            continue
        if item == "quant_model_description.json":
            with open(s_item, encoding="utf-8") as fh:
                qdesc = json.load(fh)
            new_qdesc, desc_cnt = update_quant_description(qdesc)
            with open(d_item, "w", encoding="utf-8") as fh:
                json.dump(new_qdesc, fh, indent=2)
        elif item in index_files:
            with open(s_item, encoding="utf-8") as fh:
                idata = json.load(fh)
            wmap = dict(idata.get("weight_map", {}))
            for k in list(wmap.keys()):
                if is_target_mlp_weight(k):
                    pfx = k[:-7]
                    wmap[pfx + ".weight_scale"] = wmap[k]
                    wmap[pfx + ".weight_offset"] = wmap[k]
            idata["weight_map"] = wmap
            idata.setdefault("metadata", {})["total_size"] = total_bytes
            with open(d_item, "w", encoding="utf-8") as fh:
                json.dump(idata, fh, indent=2)
        else:
            shutil.copy2(s_item, d_item)

    return {
        "src": src_real,
        "dst": dst_real,
        "repacked_mlp_tensors": total_repacked,
        "total_bytes": total_bytes,
        "elapsed_s": time.time() - t0,
    }


def main() -> None:
    default_src = (
        "/home/models/Qwen3.8-27B-w8a8-gdn-310p"
        if os.path.isdir("/home/models/Qwen3.8-27B-w8a8-gdn-310p")
        else "/home/models/Qwen3.8-27B-w8a8-310p"
    )
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default=default_src, help="Read-only source W8A8/FP16 model dir")
    ap.add_argument("--dst", default="/home/models/Qwen3.8-27B-mlp-w4a8-310p", help="Output W4A8 MLP model dir")
    ap.add_argument("--workers", type=int, default=9, help="Parallel shard workers")
    ap.add_argument("--grid-steps", type=int, default=17, help="MSE scale search grid points")
    ap.add_argument("--calib-activations", default=None, help="Optional .pt dict of [K] channel importance")
    args = ap.parse_args()
    summary = repack_model_dir(
        args.src,
        args.dst,
        workers=args.workers,
        grid_steps=args.grid_steps,
        calib_path=args.calib_activations,
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
