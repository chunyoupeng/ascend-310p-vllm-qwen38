#!/usr/bin/env python3
"""Offline per-channel symmetric INT8 (W8A8_DYNAMIC) quantizer for DFlash2 draft models.

Quantizes heavy linear projections (fc, self_attn.{q,k,v,o}_proj, mlp.{gate,up,down}_proj)
to INT8 with FP32 per-output-channel scales, while preserving norms, grouped conv weights,
and CandidateSelector codebooks in high precision (FP16/FP32) for lossless speculative
acceptance rates on Ascend 310P.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

QUANT_SUFFIXES = (
    "fc.weight",
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
)


def should_quantize(
    name: str,
    quantize_conv_proj: bool = False,
    keep_fp16_suffixes: tuple[str, ...] = (),
) -> bool:
    if keep_fp16_suffixes and name.endswith(keep_fp16_suffixes):
        return False
    if name.endswith(QUANT_SUFFIXES):
        return True
    if quantize_conv_proj and name.endswith(".kernel_projection.weight"):
        return True
    return False


def quantize_per_channel_sym_int8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel symmetric INT8 quantization matching Ascend W8A8_DYNAMIC."""
    w_f32 = weight.to(torch.float32)
    max_abs = w_f32.abs().amax(dim=1).clamp(min=1e-8)
    scale = max_abs / 127.0  # [out_features] float32
    w_int8 = torch.round(w_f32 / scale[:, None]).clamp(-127, 127).to(torch.int8)
    return w_int8.contiguous(), scale.contiguous()


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize DFlash2 checkpoint to W8A8_DYNAMIC INT8.")
    parser.add_argument("--src", required=True, help="Source BF16/FP16 DFlash2 model directory")
    parser.add_argument("--dst", required=True, help="Destination quantized model directory")
    parser.add_argument(
        "--quantize-conv-proj",
        action="store_true",
        help="Also quantize attention_conv/mlp_conv kernel_projection weights to INT8",
    )
    parser.add_argument(
        "--keep-fp16",
        default="",
        help="Comma-separated weight name suffixes to keep in FP16 (e.g. fc.weight,.mlp.down_proj.weight)",
    )
    args = parser.parse_args()
    keep_fp16_suffixes = tuple(s.strip() for s in args.keep_fp16.split(",") if s.strip())

    src_dir = Path(args.src)
    dst_dir = Path(args.dst)
    dst_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    src_weights_path = src_dir / "model.safetensors"
    tensors = load_file(str(src_weights_path), device="cpu")
    print(f"Loaded {len(tensors)} tensors from {src_weights_path} in {time.perf_counter() - t0:.2f}s")

    out_tensors: dict[str, torch.Tensor] = {}
    quant_names: list[str] = []
    orig_bytes = 0
    new_bytes = 0

    for name, tensor in sorted(tensors.items()):
        orig_bytes += tensor.numel() * tensor.element_size()
        if tensor.ndim == 2 and should_quantize(name, args.quantize_conv_proj, keep_fp16_suffixes):
            w_int8, scale = quantize_per_channel_sym_int8(tensor)
            out_tensors[name] = w_int8
            out_tensors[f"{name}_scale"] = scale
            quant_names.append(name)
            new_bytes += w_int8.numel() * w_int8.element_size() + scale.numel() * scale.element_size()
            # Quick SQNR diagnostic
            recon = w_int8.to(torch.float32) * scale[:, None]
            orig = tensor.to(torch.float32)
            rel_err = (orig - recon).norm() / orig.norm().clamp(min=1e-8)
            print(f"  [INT8] {name:52s} {str(tuple(tensor.shape)):16s} rel_err={rel_err:.5f}")
        else:
            # Keep small/sensitive tensors in FP16 (or FP32 for tiny conv/norm params)
            if tensor.dtype == torch.bfloat16:
                if "base_kernel" in name or "norm" in name or "hidden_projection" in name:
                    kept = tensor.to(torch.float32).contiguous()
                else:
                    # Codebooks [248320, 256] and kernel_projection stay FP16 (safe range checked below)
                    max_val = float(tensor.abs().max())
                    if max_val > 60000.0:
                        kept = tensor.to(torch.float32).contiguous()
                    else:
                        kept = tensor.to(torch.float16).contiguous()
            else:
                kept = tensor.contiguous()
            out_tensors[name] = kept
            new_bytes += kept.numel() * kept.element_size()
            print(f"  [KEEP] {name:52s} {str(tuple(tensor.shape)):16s} {str(kept.dtype):14s} max={float(tensor.abs().max()):.3g}")

    out_path = dst_dir / "model.safetensors"
    save_file(out_tensors, str(out_path))

    for fname in ("config.json", "README.md"):
        p = src_dir / fname
        if p.exists():
            shutil.copy2(p, dst_dir / fname)

    meta = {
        "quant_method": "w8a8_dynamic_310p",
        "quantized_weights": quant_names,
        "orig_mb": round(orig_bytes / 1e6, 2),
        "quant_mb": round(new_bytes / 1e6, 2),
    }
    with open(dst_dir / "quant_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(
        f"Saved {len(out_tensors)} tensors to {out_path}: "
        f"{orig_bytes / 1e6:.1f} MB -> {new_bytes / 1e6:.1f} MB "
        f"({new_bytes / orig_bytes:.2f}x) in {time.perf_counter() - t0:.2f}s"
    )


if __name__ == "__main__":
    main()
