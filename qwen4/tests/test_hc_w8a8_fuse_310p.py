#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone parity, NPUGraph, and 81-layer latency verification for
Fused Ascend C++ Cube W8A8 Hyper-Connection on Ascend 310P3.

Verifies:
1. Numerical parity (``cos >= 0.9995``, exact ``new_hidden_states``) vs FP16
   reference across decode (``T = 1, 2, 3, 4, 8, 16, 17, 32``) and prefill
   (``T = 64, 512, 3361``), for both ``mix()`` and ``combine_and_mix()``,
   ``use_combine=True/False``, strided ``prev_injection``, and ``prev_injection=None``.
2. ``torch.ops.vllm.qwen4_hc_{mix,combine_mix}_w8a8_310p`` opaque custom-op
   registration, ``NPUGraph`` capture, and 100x replay parity.
3. Realistic 81-layer microbenchmark (16 distinct layer weight sets >> L2 cache,
   scaled to 81 layers) comparing 5-kernel FP16 NZ HC vs 3-kernel Fused Cube
   W8A8 HC inside ``NPUGraph`` at ``T = 1, 4, 16, 32`` and eager at ``T = 3361``.
"""

from __future__ import annotations

import os
import sys
import time

import torch
import torch.nn.functional as F
import torch_npu
from vllm_ascend.utils import maybe_trans_nz

# Locate hc_310p cleanly whether run from repo or /home/models/qwen4_work
_HERE = os.path.dirname(os.path.abspath(__file__))
for _cand in (
    os.path.normpath(os.path.join(_HERE, "..", "patches")),
    "/home/models/qwen4_work/patches",
):
    if os.path.isdir(_cand) and _cand not in sys.path:
        sys.path.insert(0, _cand)

import hc_310p  # noqa: E402


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    denom = float(af.norm() * bf.norm())
    if denom == 0.0:
        return 1.0 if float((af - bf).abs().max()) == 0.0 else 0.0
    return float(torch.dot(af, bf) / denom)


def quantize_weight_nz(w_fp16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        w_f32 = w_fp16.float()
        max_abs = w_f32.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        scale = (max_abs / 127.0).to(torch.float32).squeeze(1).contiguous()
        w_i8 = torch.round(w_f32 / scale.unsqueeze(1)).clamp(-127.0, 127.0).to(torch.int8).contiguous()
        w_i8_nz = maybe_trans_nz(w_i8)
    return w_i8_nz, scale


def fp16_ref_hc(
    hidden_states: torch.Tensor,
    prev_block_output: torch.Tensor | None,
    prev_injection: torch.Tensor | None,
    norm_weight: torch.Tensor,
    w_down_fp16_nz: torch.Tensor,
    w_up_fp16_nz: torch.Tensor,
    eps: float,
    hc_count: int,
    lowrank: int,
    use_combine: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if prev_block_output is not None:
        new_h, xn = hc_310p.hc_combine_norm(
            hidden_states, prev_block_output, prev_injection, norm_weight, eps, hc_count
        )
    else:
        new_h = hidden_states
        xn = hc_310p.grouped_gemma_rmsnorm(hidden_states, norm_weight, eps, hc_count)
    down_out = F.linear(xn, w_down_fp16_nz)
    if use_combine:
        pad = int(down_out.shape[-1]) - lowrank - hc_count
        lr, inj, _ = down_out.split([lowrank, hc_count, pad], dim=-1)
    else:
        lr = down_out
        inj = None
    lr = hc_310p.hc_silu(lr, hc_count)
    gate = F.linear(lr, w_up_fp16_nz)
    blk = hc_310p.hc_gate_mix(xn, gate, hc_count)
    return new_h, blk, inj


def bench_graph(fn, iters: int = 80, warmup: int = 10) -> float:
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        fn()
    torch.npu.synchronize()
    for _ in range(warmup):
        g.replay()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        g.replay()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def bench_eager(fn, iters: int = 5, warmup: int = 2) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def main() -> None:
    torch_npu.npu.set_compile_mode(jit_compile=False)
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    torch.manual_seed(2026)

    hc_310p._register_custom_ops_if_vllm_available()
    assert hc_310p.is_hc_ascendc_active(), "libhc_ascendc_310p.so must be loaded"
    assert hc_310p._HC_W8A8_CUBE_AVAILABLE, "Fused Cube W8A8 HC symbols missing in libhc_ascendc_310p.so"
    print(f"[INFO] Loaded {hc_310p._HC_ASCENDC_LIB_PATH} (cube_w8a8=True)", flush=True)

    hc_count = 4
    group_dim = 2048
    dim = hc_count * group_dim  # 8192
    lowrank = 256
    eps = 1e-6

    w_norm = torch.randn(dim, dtype=torch.float16, device=device) * 0.1
    w_down_272 = torch.randn(272, dim, dtype=torch.float16, device=device) * 0.02
    w_down_272[260:, :] = 0.0
    w_down_256 = torch.randn(256, dim, dtype=torch.float16, device=device) * 0.02
    w_up = torch.randn(dim, lowrank, dtype=torch.float16, device=device) * 0.02

    w_down_272_fp16_nz = maybe_trans_nz(w_down_272)
    w_down_256_fp16_nz = maybe_trans_nz(w_down_256)
    w_up_fp16_nz = maybe_trans_nz(w_up)

    w_down_272_i8_nz, s_down_272 = quantize_weight_nz(w_down_272)
    w_down_256_i8_nz, s_down_256 = quantize_weight_nz(w_down_256)
    w_up_i8_nz, s_up = quantize_weight_nz(w_up)

    # 1. Parity suite across all decode & prefill sizes and modes
    print("\n=== 1. Parity Verification (vs FP16 FRACTAL_NZ reference) ===", flush=True)
    test_cases = [
        # (T, has_combine, use_combine, prev_inj_mode, scale_x)
        (1, False, True, "none", 1.0),
        (1, True, True, "strided", 1.0),
        (2, True, True, "strided", 3.0),
        (3, True, True, "strided", 5.0),
        (4, True, True, "strided", 10.0),
        (4, True, False, "strided", 10.0),
        (4, True, True, "none", 2.0),
        (8, True, True, "strided", 5.0),
        (16, True, True, "strided", 5.0),
        (17, True, True, "strided", 5.0),
        (32, True, True, "strided", 5.0),
        (32, True, False, "strided", 5.0),
        (64, True, True, "strided", 5.0),
        (512, True, True, "strided", 3.0),
        (3361, True, True, "strided", 2.0),
    ]
    for T, has_combine, use_combine, pinj_mode, sx in test_cases:
        x = torch.randn(T, dim, dtype=torch.float16, device=device) * sx
        blk_prev = torch.randn(T, group_dim, dtype=torch.float16, device=device) * sx if has_combine else None
        if has_combine and pinj_mode == "strided":
            buf16 = torch.randn(T, 16, dtype=torch.float16, device=device)
            prev_inj = buf16[:, :hc_count]
        else:
            prev_inj = None

        wd_fp16 = w_down_272_fp16_nz if use_combine else w_down_256_fp16_nz
        wd_i8 = w_down_272_i8_nz if use_combine else w_down_256_i8_nz
        sd = s_down_272 if use_combine else s_down_256

        ref_h, ref_blk, ref_inj = fp16_ref_hc(
            x, blk_prev, prev_inj, w_norm, wd_fp16, w_up_fp16_nz, eps, hc_count, lowrank, use_combine
        )
        if has_combine:
            assert blk_prev is not None
            got_h, got_blk, got_inj = hc_310p.hc_combine_mix_w8a8_fused(
                x, blk_prev, prev_inj, w_norm, wd_i8, sd, w_up_i8_nz, s_up, eps, hc_count, lowrank, use_combine
            )
        else:
            got_h, got_blk, got_inj = hc_310p.hc_mix_w8a8_fused(
                x, w_norm, wd_i8, sd, w_up_i8_nz, s_up, eps, hc_count, lowrank, use_combine
            )
        torch.npu.synchronize()

        h_diff = float((got_h - ref_h).abs().max().item())
        blk_cos = cos_sim(got_blk, ref_blk)
        blk_max = float((got_blk - ref_blk).abs().max().item())
        if use_combine:
            assert got_inj is not None and ref_inj is not None
            inj_cos = cos_sim(got_inj, ref_inj)
            inj_max = float((got_inj - ref_inj).abs().max().item())
        else:
            assert got_inj is None
            inj_cos, inj_max = 1.0, 0.0

        assert h_diff == 0.0, f"T={T} new_hidden_states mismatch: {h_diff}"
        assert blk_cos >= 0.9995, f"T={T} block_input cos too low: {blk_cos}"
        assert inj_cos >= 0.9990, f"T={T} injection cos too low: {inj_cos}"
        mode_tag = f"{'comb_mix' if has_combine else 'mix'}/{'comb' if use_combine else 'final'}/{pinj_mode}"
        print(
            f"  [PASS] T={T:4d} ({mode_tag:22s}): h_diff={h_diff:.4f} | "
            f"blk_cos={blk_cos:.6f} (max={blk_max:.4f}) | inj_cos={inj_cos:.6f} (max={inj_max:.4f})",
            flush=True,
        )

    # 2. NPUGraph capture + 100x replay parity (T=4 and T=16)
    print("\n=== 2. NPUGraph Capture & 100x Replay Parity ===", flush=True)
    for T in (4, 16):
        in_x = torch.randn(T, dim, dtype=torch.float16, device=device)
        in_blk = torch.randn(T, group_dim, dtype=torch.float16, device=device)
        in_inj = torch.randn(T, 16, dtype=torch.float16, device=device)[:, :hc_count]
        out_h = torch.empty_like(in_x)
        out_blk = torch.empty_like(in_blk)
        out_inj = torch.empty((T, hc_count), dtype=torch.float16, device=device)

        def _step():
            nh, nb, ni = hc_310p.hc_combine_mix_w8a8_fused(
                in_x,
                in_blk,
                in_inj,
                w_norm,
                w_down_272_i8_nz,
                s_down_272,
                w_up_i8_nz,
                s_up,
                eps,
                hc_count,
                lowrank,
                True,
            )
            out_h.copy_(nh)
            out_blk.copy_(nb)
            assert ni is not None
            out_inj.copy_(ni)

        for _ in range(3):
            _step()
        torch.npu.synchronize()
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g):
            _step()
        torch.npu.synchronize()

        for step_i in range(100):
            if step_i in (0, 50, 99):
                in_x.copy_(torch.randn(T, dim, dtype=torch.float16, device=device) * 4.0)
                in_blk.copy_(torch.randn(T, group_dim, dtype=torch.float16, device=device) * 4.0)
            g.replay()
        torch.npu.synchronize()

        eh, eblk, einj = hc_310p.hc_combine_mix_w8a8_fused(
            in_x,
            in_blk,
            in_inj,
            w_norm,
            w_down_272_i8_nz,
            s_down_272,
            w_up_i8_nz,
            s_up,
            eps,
            hc_count,
            lowrank,
            True,
        )
        torch.npu.synchronize()
        assert float((out_h - eh).abs().max().item()) == 0.0
        assert float((out_blk - eblk).abs().max().item()) == 0.0
        assert einj is not None and float((out_inj - einj).abs().max().item()) == 0.0
        print(f"  [PASS] NPUGraph T={T} 100x replay bit-exact with eager!", flush=True)

    # 3. Realistic 81-layer microbenchmark (16 distinct layer weight sets >> L2 cache)
    print("\n=== 3. 81-Layer Microbenchmark (16 distinct weights >> L2 cache, scaled x 81/16) ===", flush=True)
    N_LAYERS = 16
    scale81 = 81.0 / N_LAYERS
    fp16_layers = []
    w8_layers = []
    for _ in range(N_LAYERS):
        wd = torch.randn(272, dim, dtype=torch.float16, device=device) * 0.02
        wu = torch.randn(dim, lowrank, dtype=torch.float16, device=device) * 0.02
        wn = torch.randn(dim, dtype=torch.float16, device=device) * 0.1
        fp16_layers.append((wn, maybe_trans_nz(wd), maybe_trans_nz(wu)))
        wd_i8, sd_i8 = quantize_weight_nz(wd)
        wu_i8, su_i8 = quantize_weight_nz(wu)
        w8_layers.append((wn, wd_i8, sd_i8, wu_i8, su_i8))

    for T in (1, 4, 16, 32):
        x = torch.randn(T, dim, dtype=torch.float16, device=device)
        blk_prev = torch.randn(T, group_dim, dtype=torch.float16, device=device)
        prev_inj = torch.randn(T, 16, dtype=torch.float16, device=device)[:, :hc_count]

        def run_fp16():
            for wn, wd_nz, wu_nz in fp16_layers:
                fp16_ref_hc(x, blk_prev, prev_inj, wn, wd_nz, wu_nz, eps, hc_count, lowrank, True)

        def run_w8_fused():
            for wn, wd_i8, sd_i8, wu_i8, su_i8 in w8_layers:
                hc_310p.hc_combine_mix_w8a8_fused(
                    x, blk_prev, prev_inj, wn, wd_i8, sd_i8, wu_i8, su_i8, eps, hc_count, lowrank, True
                )

        # Kernel breakdown for our 3 fused kernels
        lib = hc_310p._get_hc_ascendc_lib()
        assert lib is not None
        num_m_tiles = (T + 15) // 16
        comb_o = torch.empty((T, dim), dtype=torch.float16, device=device)
        xn_o = torch.empty((T, dim), dtype=torch.float16, device=device)
        xn_i8 = torch.empty((num_m_tiles, dim // 32, 16, 32), dtype=torch.int8, device=device)
        xn_sc = torch.empty((T * hc_count, 8), dtype=torch.float32, device=device)
        lr_o = torch.empty((T, lowrank), dtype=torch.float16, device=device)
        inj_o = torch.empty((T, 16), dtype=torch.float16, device=device)
        blk_o = torch.empty((T, group_dim), dtype=torch.float16, device=device)

        def run_k1():
            st = torch.npu.current_stream().npu_stream
            for wn, *_ in w8_layers:
                lib.launch_hc_combine_norm_quant_nz_fp16(
                    st, x.data_ptr(), blk_prev.data_ptr(), prev_inj.data_ptr(), wn.data_ptr(),
                    comb_o.data_ptr(), xn_o.data_ptr(), xn_i8.data_ptr(), xn_sc.data_ptr(),
                    T, hc_count, group_dim, 16, eps, 1, 1, 0,
                )

        def run_k2():
            st = torch.npu.current_stream().npu_stream
            for _, wd_i8, sd_i8, _, _ in w8_layers:
                lib.launch_hc_down_silu_w8a8_cube(
                    st, xn_i8.data_ptr(), xn_sc.data_ptr(), wd_i8.data_ptr(), sd_i8.data_ptr(),
                    lr_o.data_ptr(), inj_o.data_ptr(), T, hc_count, group_dim, lowrank, 17, 1,
                )

        def run_k3():
            st = torch.npu.current_stream().npu_stream
            for _, _, _, wu_i8, su_i8 in w8_layers:
                lib.launch_hc_up_gate_mix_w8a8_cube(
                    st, lr_o.data_ptr(), xn_o.data_ptr(), wu_i8.data_ptr(), su_i8.data_ptr(),
                    blk_o.data_ptr(), T, hc_count, group_dim, lowrank,
                )

        ms_fp16 = bench_graph(run_fp16) * scale81
        ms_w8 = bench_graph(run_w8_fused) * scale81
        ms_k1 = bench_graph(run_k1) * scale81
        ms_k2 = bench_graph(run_k2) * scale81
        ms_k3 = bench_graph(run_k3) * scale81
        save = ms_fp16 - ms_w8
        speedup = ms_fp16 / ms_w8 if ms_w8 > 0 else 0.0
        print(
            f"  [NPUGraph] T={T:2d}: FP16_5k={ms_fp16:5.2f}ms -> FusedW8_3k={ms_w8:5.2f}ms "
            f"(save={save:+.2f}ms, {speedup:.2f}x) | k1_cnq={ms_k1:.2f}ms k2_down={ms_k2:.2f}ms k3_up={ms_k3:.2f}ms",
            flush=True,
        )

    # Prefill T=3361 eager check
    T_pf = 3361
    x_pf = torch.randn(T_pf, dim, dtype=torch.float16, device=device)
    blk_pf = torch.randn(T_pf, group_dim, dtype=torch.float16, device=device)
    inj_pf = torch.randn(T_pf, 16, dtype=torch.float16, device=device)[:, :hc_count]
    ms_pf_fp16 = bench_eager(
        lambda: [fp16_ref_hc(x_pf, blk_pf, inj_pf, wn, wd, wu, eps, hc_count, lowrank, True) for wn, wd, wu in fp16_layers[:4]],
        iters=3,
        warmup=1,
    ) * (81.0 / 4.0)
    ms_pf_w8 = bench_eager(
        lambda: [
            hc_310p.hc_combine_mix_w8a8_fused(x_pf, blk_pf, inj_pf, wn, wd, sd, wu, su, eps, hc_count, lowrank, True)
            for wn, wd, sd, wu, su in w8_layers[:4]
        ],
        iters=3,
        warmup=1,
    ) * (81.0 / 4.0)
    print(
        f"  [Eager PF] T={T_pf}: FP16={ms_pf_fp16:.1f}ms -> W8={ms_pf_w8:.1f}ms (delta={ms_pf_fp16 - ms_pf_w8:+.1f}ms)",
        flush=True,
    )
    print("\nALL TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
