#!/usr/bin/env python3
"""Microbenchmark Ascend 310P3 hardware kernels for Qwen3.8-27B TP=4 decode shapes (M=8, 16, 32).

Tests:
1. W8A8_DYNAMIC (npu_dynamic_quant + npu_quant_matmul) vs W4A16/W4A8 (npu_weight_quant_batchmatmul)
2. Fused GemmaRMSNorm (precomputed w+1 + npu_add_rms_norm) vs baseline (1+w + x+res + npu_rms_norm)
3. DFlash2 SwiGLU (npu_swiglu vs chunk+silu+mul) & RoPE (npu_apply_rotary_pos_emb vs manual)
4. DFlash2 SDPA (manual matmul over W=2048 vs W=1024 vs W=512 vs _npu_flash_attention)
"""

from __future__ import annotations

import time
import torch
import torch.nn.functional as F
import torch_npu


def bench(name: str, fn, warmup: int = 10, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    e0 = torch.npu.Event(enable_timing=True)
    e1 = torch.npu.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    e1.synchronize()
    ms = e0.elapsed_time(e1) / iters
    print(f"  {name:52s}: {ms * 1000.0:8.1f} us  ({ms:.4f} ms)")
    return ms


def main() -> None:
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    print(f"=== Ascend 310P3 Op Microbenchmark (device={device}) ===")

    # 1. MLP linear shapes (TP=4 Qwen3.8-27B): gate_up [M, 5120]x[5120, 8704], down [M, 4352]x[4352, 5120]
    for M in (8, 16):
        print(f"\n[1] MLP GEMM (M={M}, K=5120, N=8704 -> gate_up TP=4 shard)")
        x = torch.randn(M, 5120, dtype=torch.float16, device=device)
        w_fp16 = torch.randn(8704, 5120, dtype=torch.float16, device=device)
        w_fp16_nz = torch_npu.npu_format_cast(w_fp16.contiguous(), 29)
        w_int8 = torch.randint(-127, 127, (8704, 5120), dtype=torch.int8, device=device)
        w_int8_nz = torch_npu.npu_format_cast(w_int8.contiguous(), 29).transpose(0, 1)
        w_scale = torch.rand(8704, dtype=torch.float32, device=device) * 0.01

        bench("FP16 NZ F.linear", lambda: F.linear(x, w_fp16_nz))

        def run_w8a8():
            qx, s = torch_npu.npu_dynamic_quant(x)
            return torch_npu.npu_quant_matmul(qx, w_int8_nz, w_scale, pertoken_scale=s, output_dtype=torch.float16)

        bench("W8A8_DYNAMIC NZ (dyn_quant + quant_matmul)", run_w8a8)

        # Test W8A16 npu_weight_quant_batchmatmul
        try:
            w_t_i8 = w_int8.transpose(0, 1).contiguous()
            w_t_i8_nz = torch_npu.npu_format_cast(w_t_i8, 29)
            aq_scale = torch.rand(8704, dtype=torch.float16, device=device) * 0.01
            out = torch_npu.npu_weight_quant_batchmatmul(x, w_t_i8_nz, aq_scale)
            bench("W8A16 NZ (npu_weight_quant_batchmatmul)", lambda: torch_npu.npu_weight_quant_batchmatmul(x, w_t_i8_nz, aq_scale))
        except Exception as e:
            print(f"  W8A16 npu_weight_quant_batchmatmul unsupported: {e}")

        # Test W4A16 int4pack
        try:
            w_i4 = torch.randint(-8, 7, (5120, 8704), dtype=torch.int32, device=device)
            w_i4_pack = torch_npu.npu_convert_weight_to_int4pack(w_i4)
            aq_scale_g = torch.rand((5120 // 128, 8704), dtype=torch.float16, device=device) * 0.01
            aq_off_g = torch.zeros((5120 // 128, 8704), dtype=torch.float16, device=device)
            out = torch_npu.npu_weight_quant_batchmatmul(x, w_i4_pack, aq_scale_g, aq_off_g, antiquant_group_size=128)
            bench(
                "W4A16 G128 (npu_weight_quant_batchmatmul)",
                lambda: torch_npu.npu_weight_quant_batchmatmul(x, w_i4_pack, aq_scale_g, aq_off_g, antiquant_group_size=128),
            )
        except Exception as e:
            print(f"  W4A16 G128 int4pack unsupported: {e}")

        # Test W4A16 per-channel int4pack
        try:
            w_i4 = torch.randint(-8, 7, (5120, 8704), dtype=torch.int32, device=device)
            w_i4_pack = torch_npu.npu_convert_weight_to_int4pack(w_i4)
            aq_scale_pc = torch.rand((8704,), dtype=torch.float16, device=device) * 0.01
            out = torch_npu.npu_weight_quant_batchmatmul(x, w_i4_pack, aq_scale_pc)
            bench(
                "W4A16 per-channel (npu_weight_quant_batchmatmul)",
                lambda: torch_npu.npu_weight_quant_batchmatmul(x, w_i4_pack, aq_scale_pc),
            )
        except Exception as e:
            print(f"  W4A16 per-channel int4pack unsupported: {e}")

        # Test W4A8 npu_quant_matmul with int4pack
        try:
            w_i4 = torch.randint(-8, 7, (5120, 8704), dtype=torch.int32, device=device)
            w_i4_pack = torch_npu.npu_convert_weight_to_int4pack(w_i4)
            def run_w4a8():
                qx, s = torch_npu.npu_dynamic_quant(x)
                return torch_npu.npu_quant_matmul(qx, w_i4_pack, w_scale, pertoken_scale=s, output_dtype=torch.float16)
            run_w4a8()
            bench("W4A8_DYNAMIC (npu_quant_matmul int4pack)", run_w4a8)
        except Exception as e:
            print(f"  W4A8_DYNAMIC npu_quant_matmul unsupported: {e}")

        # Test W4A16 int8-packed (2x int4 per int8)
        try:
            w_i4_i8 = torch.randint(-127, 127, (5120, 8704 // 2), dtype=torch.int8, device=device)
            aq_scale_g = torch.rand((5120 // 128, 8704), dtype=torch.float16, device=device) * 0.01
            out = torch_npu.npu_weight_quant_batchmatmul(x, w_i4_i8, aq_scale_g, antiquant_group_size=128)
            bench(
                "W4A16 int8-packed G128",
                lambda: torch_npu.npu_weight_quant_batchmatmul(x, w_i4_i8, aq_scale_g, antiquant_group_size=128),
            )
        except Exception as e:
            print(f"  W4A16 int8-packed G128 unsupported: {e}")

    # 2. GemmaRMSNorm (128x per step)
    print("\n[2] GemmaRMSNorm (M=8, H=5120 -> 128x per decode step)")
    x = torch.randn(8, 5120, dtype=torch.float16, device=device)
    res = torch.randn(8, 5120, dtype=torch.float16, device=device)
    w = torch.randn(5120, dtype=torch.float16, device=device) * 0.1
    w1 = (w.float() + 1.0).to(torch.float16).contiguous()

    def norm_orig():
        xr = x + res
        y, _ = torch_npu.npu_rms_norm(xr, 1.0 + w, 1e-6)
        return y, xr

    def norm_fused():
        y, _, xr = torch_npu.npu_add_rms_norm(x, res, w1, 1e-6)
        return y, xr

    t_orig = bench("Orig GemmaRMSNorm (x+res + (1+w) + rms_norm)", norm_orig, iters=500)
    t_fused = bench("Fused GemmaRMSNorm (precomp w1 + npu_add_rms_norm)", norm_fused, iters=500)
    print(f"  >> Estimated 128-call savings: {(t_orig - t_fused) * 128:.2f} ms/step")

    # 3. DFlash2 SDPA (B=1, H_kv=2, gqa=4, Q=8, D=128, W=2048 vs 1024 vs 512)
    print("\n[3] DFlash2 SDPA (B=1, H_kv=2, gqa*Q=32, D=128, 5 layers)")
    q_g = torch.randn(1, 2, 32, 128, dtype=torch.float16, device=device)
    k_q = torch.randn(1, 2, 8, 128, dtype=torch.float16, device=device)
    v_q = torch.randn(1, 2, 8, 128, dtype=torch.float16, device=device)
    for W in (2048, 1024, 512):
        k_ctx = torch.randn(1, 2, W, 128, dtype=torch.float16, device=device)
        v_ctx = torch.randn(1, 2, W, 128, dtype=torch.float16, device=device)
        mask = torch.zeros(1, 1, 1, W, dtype=torch.float32, device=device)
        def run_sdpa(kc=k_ctx, vc=v_ctx, m=mask, wlen=W):
            s_ctx = torch.matmul(q_g, kc.transpose(-1, -2)).float() * (128 ** -0.5) + m
            s_q = torch.matmul(q_g, k_q.transpose(-1, -2)).float() * (128 ** -0.5)
            probs = torch.softmax(torch.cat((s_ctx, s_q), dim=-1), dim=-1).to(torch.float16)
            return torch.matmul(probs[..., :wlen], vc) + torch.matmul(probs[..., wlen:], v_q)
        t_s = bench(f"Manual SDPA W={W}", run_sdpa, iters=200)
        print(f"     5 layers total = {t_s * 5:.2f} ms")


if __name__ == "__main__":
    main()
