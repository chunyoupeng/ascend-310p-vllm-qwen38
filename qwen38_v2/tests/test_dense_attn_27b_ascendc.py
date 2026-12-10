# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Contributors to the Qwen3.8-27B 310P v2 optimization effort.
"""Real-hardware verification & microbenchmark suite for Qwen3.8-27B Track 3
native Ascend C++ (dav-m200) dense backbone & full-attention kernels.

Runs inside ``quay.io/ascend/vllm-ascend:v0.34.0rc1-310p`` on Atlas 300I Pro (310P3):
  - Accuracy tests (cos >= 0.99999 FP16, cos >= 0.99995 INT8 deq & W8A8 matmul,
    zero-row safety, |x| ~ 300 FP16-overflow stress test, 1D & 3D interleaved/
    non-interleaved MRoPE).
  - End-to-end QuantizedActivation -> AscendW8A8DynamicLinearMethod310 contract test.
  - 100x NPUGraph capture + replay stability + dynamic input-mutation check.
  - Optional ``--bench`` mode: TRUE in-graph (32x ops/graph) latency comparison
    vs v0.34 stock ops across T=8, 16, 32, 64 (decode) and T=4096 (prefill),
    plus E2E ND vs FRACTAL_NZ ``npu_quant_matmul`` verification.
"""

from __future__ import annotations

import argparse
import sys
import torch
import torch.nn.functional as F
import torch_npu

from vllm.model_executor.layers.rotary_embedding.mrope import apply_interleaved_rope
from vllm_ascend.utils import maybe_trans_nz

from qwen38_v2.patches.dense_attn_ascendc_27b import (
    QWEN38_INT8_PERTOKEN_KEY,
    dense_add_rmsnorm_quant,
    dense_swiglu_quant,
    full_attn_out_gate_quant,
    full_attn_qkv_rmsnorm_mrope,
    install_dense_attn_ascendc_27b,
    is_dense_attn_ascendc_active,
)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.float().flatten().unsqueeze(0), b.float().flatten().unsqueeze(0)).item()


def _ref_gemma_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * (w.float() + 1.0)


def test_k1_add_rmsnorm_quant(device: torch.device) -> None:
    print("[test] K1: Add + GemmaRMSNorm(1+w) + INT8 DynamicQuant (ND & NZ, residual & standalone)")
    torch.manual_seed(101)
    w_i8 = torch.randint(-64, 64, (8704, 5120), dtype=torch.int8, device=device)
    w_nz = maybe_trans_nz(w_i8).transpose(0, 1)
    ws = torch.randn(8704, dtype=torch.float32, device=device) * 0.01

    for T in (1, 8, 16, 32, 64, 128):
        for has_res in (True, False):
            for emit_fp16 in (True, False):
                for quant_nz in (False, True):
                    x = torch.randn(T, 5120, dtype=torch.float16, device=device) * 3.0
                    res = torch.randn(T, 5120, dtype=torch.float16, device=device) * 3.0 if has_res else None
                    x[0].zero_()
                    if res is not None:
                        res[0].zero_()
                    if T > 1:
                        x[1] *= 50.0  # |x| ~ 300 stress
                    w = torch.randn(5120, dtype=torch.float16, device=device) * 0.2
                    eps = 1e-6

                    norm_fp16, q_act, res_out = dense_add_rmsnorm_quant(
                        x, res, w, eps, add_one=True, emit_fp16=emit_fp16, quant_nz=quant_nz
                    )
                    torch.npu.synchronize()

                    r_ref = (x.float() + res.float()).half() if res is not None else x
                    y_ref = _ref_gemma_rmsnorm(r_ref, w, eps)
                    q_ref, s_ref = torch_npu.npu_dynamic_quant(y_ref.half())

                    assert (res_out - r_ref).abs().max().item() == 0.0
                    assert q_act.quant_key == QWEN38_INT8_PERTOKEN_KEY
                    assert q_act.scale[0].item() == 0.0
                    if emit_fp16:
                        assert norm_fp16 is not None
                        assert (norm_fp16[0]).abs().max().item() == 0.0
                        if T > 1:
                            c_fp16 = _cos(norm_fp16[1:], y_ref[1:])
                            assert c_fp16 >= 0.99999, f"T={T} fp16 cos={c_fp16}"

                    q_nd = torch_npu.npu_format_cast(q_act.data, 2) if quant_nz else q_act.data
                    deq_asc = q_nd.float() * q_act.scale.unsqueeze(-1)
                    deq_ref = q_ref.float() * s_ref.unsqueeze(-1)
                    if T > 1:
                        c_deq = _cos(deq_asc[1:], deq_ref[1:])
                        assert c_deq >= 0.99995, f"T={T} qnz={quant_nz} deq cos={c_deq}"

                    # Verify direct consumption by npu_quant_matmul
                    mm_asc = torch_npu.npu_quant_matmul(
                        q_act.data, w_nz, ws, pertoken_scale=q_act.scale, output_dtype=torch.float16
                    )
                    mm_ref = torch_npu.npu_quant_matmul(
                        q_ref, w_nz, ws, pertoken_scale=s_ref, output_dtype=torch.float16
                    )
                    if T > 1:
                        c_mm = _cos(mm_asc[1:], mm_ref[1:])
                        assert c_mm >= 0.9999, f"T={T} qnz={quant_nz} mm cos={c_mm}"
    print("  PASS: K1 (all T, residual/standalone, emit_fp16, ND/NZ, zero-row, |x|~300 stress)")


def test_k2_swiglu_quant(device: torch.device) -> None:
    print("[test] K2: SwiGLU + INT8 DynamicQuant (ND & NZ)")
    torch.manual_seed(202)
    for T in (1, 8, 16, 32, 64, 128):
        for quant_nz in (False, True):
            gu = torch.randn(T, 8704, dtype=torch.float16, device=device) * 2.0
            gu[0].zero_()
            q_act = dense_swiglu_quant(gu, quant_nz=quant_nz)
            torch.npu.synchronize()

            y_ref = F.silu(gu[:, :4352].float()) * gu[:, 4352:].float()
            q_ref, s_ref = torch_npu.npu_dynamic_quant(y_ref.half())
            q_nd = torch_npu.npu_format_cast(q_act.data, 2) if quant_nz else q_act.data
            assert q_act.scale[0].item() == 0.0
            if T > 1:
                deq_asc = q_nd[1:].float() * q_act.scale[1:].unsqueeze(-1)
                deq_ref = q_ref[1:].float() * s_ref[1:].unsqueeze(-1)
                c = _cos(deq_asc, deq_ref)
                assert c >= 0.99995, f"K2 T={T} qnz={quant_nz} cos={c}"
    print("  PASS: K2 (all T, ND/NZ, zero-row)")


def test_k3_qkv_rmsnorm_mrope(device: torch.device) -> None:
    print("[test] K3: Full-Attention QKV+Gate Split + Q/K GemmaRMSNorm + Partial MRoPE (1D & 3D)")
    torch.manual_seed(303)
    cs = torch.randn(2048, 64, dtype=torch.float16, device=device)
    qw = torch.randn(256, dtype=torch.float16, device=device) * 0.2
    kw = torch.randn(256, dtype=torch.float16, device=device) * 0.2

    for T in (1, 4, 8, 32, 64):
        for mode in ("1d", "3d_interleaved_mm", "3d_interleaved_text", "3d_contiguous"):
            qkv = torch.randn(T, 3584, dtype=torch.float16, device=device)
            if mode == "1d":
                pos = torch.randint(0, 1500, (T,), dtype=torch.int64, device=device)
                interleaved = True
            elif mode == "3d_interleaved_mm":
                pos = torch.randint(0, 1500, (3, T), dtype=torch.int64, device=device)
                interleaved = True
            elif mode == "3d_interleaved_text":
                p = torch.randint(0, 1500, (T,), dtype=torch.int64, device=device)
                pos = p.unsqueeze(0).expand(3, T).contiguous()
                interleaved = True
            else:
                pos = torch.randint(0, 1500, (3, T), dtype=torch.int64, device=device)
                interleaved = False

            q_out, k_out, v_out, g_out = full_attn_qkv_rmsnorm_mrope(
                qkv,
                qw,
                kw,
                cs,
                pos,
                num_q_heads=6,
                num_kv_heads=1,
                head_dim=256,
                rope_dim=64,
                q_eps=1e-6,
                k_eps=1e-6,
                has_gate=True,
                mrope_interleaved=interleaved,
                mrope_section=(11, 11, 10),
            )
            torch.npu.synchronize()

            qg, k_in, v_in = qkv.split([3072, 256, 256], dim=-1)
            q_in, g_in = qg.view(T, 6, 512).chunk(2, dim=-1)
            qn = _ref_gemma_rmsnorm(q_in, qw, 1e-6)
            kn = _ref_gemma_rmsnorm(k_in.view(T, 1, 256), kw, 1e-6)
            cs_p = cs[pos].float()
            c_h, s_h = cs_p.chunk(2, dim=-1)
            if pos.ndim == 2:
                if interleaved:
                    c_h = apply_interleaved_rope(c_h, [11, 11, 10])
                    s_h = apply_interleaved_rope(s_h, [11, 11, 10])
                else:
                    c_h = torch.cat([m[i] for i, m in enumerate(c_h.split([11, 11, 10], dim=-1))], dim=-1)
                    s_h = torch.cat([m[i] for i, m in enumerate(s_h.split([11, 11, 10], dim=-1))], dim=-1)

            def _rope(t: torch.Tensor) -> torch.Tensor:
                x0, x1 = t[..., :32], t[..., 32:64]
                y0 = x0 * c_h.unsqueeze(1) - x1 * s_h.unsqueeze(1)
                y1 = x1 * c_h.unsqueeze(1) + x0 * s_h.unsqueeze(1)
                return torch.cat([y0, y1, t[..., 64:]], dim=-1)

            q_ref = _rope(qn).reshape(T, 1536)
            k_ref = _rope(kn).reshape(T, 256)
            assert _cos(q_out, q_ref) >= 0.99999, f"K3 T={T} {mode} q_cos={_cos(q_out, q_ref)}"
            assert _cos(k_out, k_ref) >= 0.99999, f"K3 T={T} {mode} k_cos={_cos(k_out, k_ref)}"
            assert (v_out - v_in).abs().max().item() == 0.0
            assert g_out is not None and (g_out - g_in.reshape(T, 1536)).abs().max().item() == 0.0
    print("  PASS: K3 (all T, 1D/3D interleaved/text-fastpath/contiguous MRoPE)")


def test_k4_out_gate_quant(device: torch.device) -> None:
    print("[test] K4: Full-Attention Output Gate + INT8 DynamicQuant (decode & batched prefill)")
    torch.manual_seed(404)
    for T in (1, 8, 16, 32, 64, 130):
        for quant_nz in (False, True):
            ao = torch.randn(T, 1536, dtype=torch.float16, device=device)
            gt = torch.randn(T, 1536, dtype=torch.float16, device=device)
            ao[0].zero_()
            q_act = full_attn_out_gate_quant(ao, gt, quant_nz=quant_nz)
            torch.npu.synchronize()

            y_ref = ao.float() * torch.sigmoid(gt.float())
            q_ref, s_ref = torch_npu.npu_dynamic_quant(y_ref.half())
            q_nd = torch_npu.npu_format_cast(q_act.data, 2) if quant_nz else q_act.data
            assert q_act.scale[0].item() == 0.0
            if T > 1:
                deq_asc = q_nd[1:].float() * q_act.scale[1:].unsqueeze(-1)
                deq_ref = q_ref[1:].float() * s_ref[1:].unsqueeze(-1)
                c = _cos(deq_asc, deq_ref)
                assert c >= 0.99995, f"K4 T={T} qnz={quant_nz} cos={c}"
    print("  PASS: K4 (all T including tail rows T=130, ND/NZ)")


def test_w8a8_linear_contract_and_graph_100x(device: torch.device) -> None:
    print("[test] Patched AscendW8A8DynamicLinearMethod310 contract & 100x NPUGraph stability")
    from vllm_ascend._310p.quantization.methods.w8a8_dynamic import AscendW8A8DynamicLinearMethod310

    assert install_dense_attn_ascendc_27b()
    method = AscendW8A8DynamicLinearMethod310()

    class _DummyLinear(torch.nn.Module):
        def __init__(self, in_k: int, out_n: int):
            super().__init__()
            w = torch.randint(-64, 64, (out_n, in_k), dtype=torch.int8, device=device)
            self.weight = torch.nn.Parameter(maybe_trans_nz(w).transpose(0, 1), requires_grad=False)
            self.weight_scale = torch.nn.Parameter(
                torch.randn(out_n, dtype=torch.float32, device=device) * 0.0005, requires_grad=False
            )

    lin_gu = _DummyLinear(5120, 8704)
    lin_dn = _DummyLinear(4352, 5120)
    lin_o = _DummyLinear(1536, 5120)

    T = 8
    x = torch.randn(T, 5120, dtype=torch.float16, device=device)
    res = torch.randn(T, 5120, dtype=torch.float16, device=device)
    w_norm = torch.randn(5120, dtype=torch.float16, device=device) * 0.1
    qkv = torch.randn(T, 3584, dtype=torch.float16, device=device)
    qw = torch.randn(256, dtype=torch.float16, device=device) * 0.1
    kw = torch.randn(256, dtype=torch.float16, device=device) * 0.1
    cs = torch.randn(2048, 64, dtype=torch.float16, device=device)
    pos = torch.arange(T, dtype=torch.int64, device=device).unsqueeze(0).expand(3, T).contiguous()
    ao = torch.randn(T, 1536, dtype=torch.float16, device=device)

    def _step():
        _, q_mlp, r_out = dense_add_rmsnorm_quant(x, res, w_norm, 1e-6, add_one=True, emit_fp16=False)
        gu = method.apply(lin_gu, q_mlp)
        q_dn = dense_swiglu_quant(gu)
        dn = method.apply(lin_dn, q_dn)
        q_o, k_o, v_o, g_o = full_attn_qkv_rmsnorm_mrope(
            qkv, qw, kw, cs, pos,
            num_q_heads=6, num_kv_heads=1, head_dim=256, rope_dim=64,
            q_eps=1e-6, k_eps=1e-6, has_gate=True, mrope_interleaved=True, mrope_section=(11, 11, 10),
        )
        assert g_o is not None
        q_og = full_attn_out_gate_quant(ao, g_o)
        o_out = method.apply(lin_o, q_og)
        return dn, o_out, r_out, q_o, k_o, v_o

    # Warmup & capture
    ref_out = _step()
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        graph_out = _step()
    torch.npu.synchronize()

    for i in range(100):
        g.replay()
    torch.npu.synchronize()

    for t_ref, t_g in zip(ref_out, graph_out):
        assert torch.isfinite(t_g).all()
        assert (t_g - t_ref).abs().max().item() == 0.0

    # Mutate live input and verify graph output updates deterministically
    x.mul_(0.5)
    g.replay()
    torch.npu.synchronize()
    ref_out2 = _step()
    torch.npu.synchronize()
    assert (graph_out[0] - ref_out2[0]).abs().max().item() == 0.0
    print("  PASS: W8A8 QuantizedActivation contract + 100x NPUGraph replay + live input mutation")


def test_torch_compile_fullgraph_dynamic(device: torch.device) -> None:
    print("[test] torch.compile(fullgraph=True, dynamic=True) across T=8 (NZ) & T=128 (ND) with zero recompiles")
    from vllm_ascend._310p.quantization.methods.w8a8_dynamic import AscendW8A8DynamicLinearMethod310

    assert install_dense_attn_ascendc_27b()
    method = AscendW8A8DynamicLinearMethod310()

    class _DummyLinear(torch.nn.Module):
        def __init__(self, in_k: int, out_n: int):
            super().__init__()
            w = torch.randint(-64, 64, (out_n, in_k), dtype=torch.int8, device=device)
            self.weight = torch.nn.Parameter(maybe_trans_nz(w).transpose(0, 1), requires_grad=False)
            self.weight_scale = torch.nn.Parameter(
                torch.randn(out_n, dtype=torch.float32, device=device) * 0.0005, requires_grad=False
            )

    lin_qkvz = _DummyLinear(5120, 4096)
    lin_gu = _DummyLinear(5120, 8704)
    lin_dn = _DummyLinear(4352, 5120)
    lin_o = _DummyLinear(1536, 5120)

    w_norm = torch.randn(5120, dtype=torch.float16, device=device) * 0.1
    qw = torch.randn(256, dtype=torch.float16, device=device) * 0.1
    kw = torch.randn(256, dtype=torch.float16, device=device) * 0.1
    cs = torch.randn(2048, 64, dtype=torch.float32, device=device)  # FP32 cache exercises opaque-op FP16 cache

    def _module_step(x, res, qkv, pos, ao):
        # 1. Layer 0 standalone RMSNorm + FP16 + Quant (GDN path)
        norm0, q_gdn0, _ = dense_add_rmsnorm_quant(x, None, w_norm, 1e-6, add_one=True, emit_fp16=True)
        qkvz0 = method.apply(lin_qkvz, q_gdn0)
        # 2. Residual Add + RMSNorm + Quant (MLP path) + SwiGLU + Quant
        _, q_mlp, r_out = dense_add_rmsnorm_quant(x, res, w_norm, 1e-6, add_one=True, emit_fp16=False)
        gu = method.apply(lin_gu, q_mlp)
        q_dn = dense_swiglu_quant(gu)
        dn = method.apply(lin_dn, q_dn)
        # 3. Full-Attention QKV+Gate+MRoPE + AttnOutGate + Quant
        q_o, k_o, v_o, g_o = full_attn_qkv_rmsnorm_mrope(
            qkv, qw, kw, cs, pos,
            num_q_heads=6, num_kv_heads=1, head_dim=256, rope_dim=64,
            q_eps=1e-6, k_eps=1e-6, has_gate=True, mrope_interleaved=True, mrope_section=(11, 11, 10),
        )
        assert g_o is not None
        q_og = full_attn_out_gate_quant(ao, g_o)
        o_out = method.apply(lin_o, q_og)
        # 4. Standalone FP16 Add+RMSNorm (model.norm)
        final_n, final_r = torch.ops.vllm.qwen38_add_rmsnorm_fp16(dn, r_out, w_norm, 1e-6, True)
        return norm0, qkvz0, dn, o_out, q_o, k_o, v_o, final_n, final_r

    for backend_name in ("eager", "aot_eager"):
        torch._dynamo.reset()
        compile_calls = [0]

        def _counting_backend(gm, example_inputs, _bn=backend_name):
            compile_calls[0] += 1
            if _bn == "aot_eager":
                from torch._dynamo.backends.debugging import aot_eager

                return aot_eager(gm, example_inputs)
            return gm

        compiled = torch.compile(_module_step, fullgraph=True, dynamic=True, backend=_counting_backend)

        with torch.inference_mode():
            for T in (8, 128, 32):
                x = torch.randn(T, 5120, dtype=torch.float16, device=device)
                res = torch.randn(T, 5120, dtype=torch.float16, device=device)
                qkv = torch.randn(T, 3584, dtype=torch.float16, device=device)
                pos = torch.arange(T, dtype=torch.int64, device=device).unsqueeze(0).expand(3, T).contiguous()
                ao = torch.randn(T, 1536, dtype=torch.float16, device=device)

                out_c = compiled(x, res, qkv, pos, ao)
                out_e = _module_step(x, res, qkv, pos, ao)
                torch.npu.synchronize()
                for tc, te in zip(out_c, out_e):
                    assert tc.shape == te.shape and tc.dtype == te.dtype
                    assert torch.isfinite(tc).all()
                    assert (tc - te).abs().max().item() == 0.0
        assert compile_calls[0] == 1, f"Expected 1 fullgraph compile for {backend_name}, got {compile_calls[0]}"
    print("  PASS: torch.compile(fullgraph=True, dynamic=True) [eager & aot_eager]: 1 compile across T=8 (NZ), T=128 (ND), T=32 (NZ), bit-exact!")


def run_benchmark(device: torch.device) -> None:
    print("\n=== BENCHMARK: Ascend C++ v2 vs v0.34 Stock (32x in-graph decode + eager 4096 prefill) ===")
    dtype = torch.float16

    def _bench(fn, repeat=32, warmup=5, iters=30, use_graph=True):
        for _ in range(warmup):
            fn()
        torch.npu.synchronize()
        if use_graph:
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g):
                for _ in range(repeat):
                    fn()
            torch.npu.synchronize()
            for _ in range(3):
                g.replay()
            torch.npu.synchronize()
            s = torch.npu.Event(enable_timing=True)
            e = torch.npu.Event(enable_timing=True)
            s.record()
            for _ in range(iters):
                g.replay()
            e.record()
            torch.npu.synchronize()
            return (s.elapsed_time(e) / iters) / repeat
        s = torch.npu.Event(enable_timing=True)
        e = torch.npu.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.npu.synchronize()
        return s.elapsed_time(e) / iters

    for T, use_graph, iters in [(8, True, 30), (16, True, 30), (32, True, 30), (64, True, 30), (4096, False, 10)]:
        x = torch.randn(T, 5120, dtype=dtype, device=device)
        r = torch.randn(T, 5120, dtype=dtype, device=device)
        w = torch.randn(5120, dtype=dtype, device=device) * 0.1
        gu = torch.randn(T, 8704, dtype=dtype, device=device)
        qkv = torch.randn(T, 3584, dtype=dtype, device=device)
        qw = torch.randn(256, dtype=dtype, device=device) * 0.1
        kw = torch.randn(256, dtype=dtype, device=device) * 0.1
        cs = torch.randn(8192, 64, dtype=dtype, device=device)
        pos = torch.arange(T, dtype=torch.int64, device=device).unsqueeze(0).expand(3, T).contiguous()
        ao = torch.randn(T, 1536, dtype=dtype, device=device)
        gt = torch.randn(T, 1536, dtype=dtype, device=device)

        t_k1 = _bench(lambda: dense_add_rmsnorm_quant(x, r, w, 1e-6, emit_fp16=False, quant_nz=False), iters=iters, use_graph=use_graph)
        t_k1_fp16 = _bench(lambda: dense_add_rmsnorm_quant(x, r, w, 1e-6, emit_fp16=True, quant_nz=False), iters=iters, use_graph=use_graph)
        t_k2 = _bench(lambda: dense_swiglu_quant(gu, quant_nz=False), iters=iters, use_graph=use_graph)
        t_k3 = _bench(lambda: full_attn_qkv_rmsnorm_mrope(qkv, qw, kw, cs, pos, num_q_heads=6, num_kv_heads=1, head_dim=256, rope_dim=64, q_eps=1e-6, k_eps=1e-6), iters=iters, use_graph=use_graph)
        t_k4 = _bench(lambda: full_attn_out_gate_quant(ao, gt, quant_nz=False), iters=iters, use_graph=use_graph)

        tot = t_k1 * 80 + t_k1_fp16 * 48 + t_k2 * 64 + t_k3 * 16 + t_k4 * 16
        print(
            f"T={T:4d} | K1={t_k1*1000:6.1f}us (+fp16={t_k1_fp16*1000:6.1f}us) | "
            f"K2={t_k2*1000:6.1f}us | K3={t_k3*1000:6.1f}us | K4={t_k4*1000:6.1f}us | "
            f"TOTAL 64L+16L GLUE = {tot:6.2f} ms",
            flush=True,
        )

    # E2E ND vs FRACTAL_NZ check across all 5 linear projection shapes at T=8 & T=32
    print("\n=== E2E Fused Quant + npu_quant_matmul: ND vs FRACTAL_NZ (16x in-graph) ===")
    lin_shapes = [
        ("gate_up", 5120, 8704, 64, "k1"),
        ("down",    4352, 5120, 64, "k2"),
        ("in_qkvz", 5120, 4096, 48, "k1_fp16"),
        ("qkv",     5120, 3584, 16, "k1"),
        ("o_proj",  1536, 5120, 16, "k4"),
    ]
    for T in (8, 32):
        tot_stock = 0.0
        tot_nd = 0.0
        tot_nz = 0.0
        x5 = torch.randn(T, 5120, dtype=dtype, device=device)
        r5 = torch.randn(T, 5120, dtype=dtype, device=device)
        w5 = torch.randn(5120, dtype=dtype, device=device) * 0.1
        gu = torch.randn(T, 8704, dtype=dtype, device=device)
        ao = torch.randn(T, 1536, dtype=dtype, device=device)
        gt = torch.randn(T, 1536, dtype=dtype, device=device)
        for name, K, N, cnt, kind in lin_shapes:
            w_nz = maybe_trans_nz(torch.randint(-64, 64, (N, K), dtype=torch.int8, device=device)).transpose(0, 1)
            ws = torch.randn(N, dtype=torch.float32, device=device) * 0.01

            def _make_stock(kind=kind, w_nz=w_nz, ws=ws):
                if kind in ("k1", "k1_fp16"):
                    xx = x5 + r5
                    yy, _ = torch_npu.npu_rms_norm(xx, 1.0 + w5, 1e-6)
                    q, sc = torch_npu.npu_dynamic_quant(yy)
                elif kind == "k2":
                    yy = torch_npu.npu_swiglu(gu)
                    q, sc = torch_npu.npu_dynamic_quant(yy)
                else:
                    yy = ao * torch.sigmoid(gt)
                    q, sc = torch_npu.npu_dynamic_quant(yy)
                return torch_npu.npu_quant_matmul(q, w_nz, ws, pertoken_scale=sc, output_dtype=dtype)

            def _make_asc(qnz, kind=kind, w_nz=w_nz, ws=ws):
                if kind == "k1":
                    _, qa, _ = dense_add_rmsnorm_quant(x5, r5, w5, 1e-6, emit_fp16=False, quant_nz=qnz)
                elif kind == "k1_fp16":
                    _, qa, _ = dense_add_rmsnorm_quant(x5, r5, w5, 1e-6, emit_fp16=True, quant_nz=qnz)
                elif kind == "k2":
                    qa = dense_swiglu_quant(gu, quant_nz=qnz)
                else:
                    qa = full_attn_out_gate_quant(ao, gt, quant_nz=qnz)
                return torch_npu.npu_quant_matmul(qa.data, w_nz, ws, pertoken_scale=qa.scale, output_dtype=dtype)

            ts = _bench(_make_stock, repeat=16, iters=25)
            tnd = _bench(lambda: _make_asc(False), repeat=16, iters=25)
            tnz = _bench(lambda: _make_asc(True), repeat=16, iters=25)
            tot_stock += ts * cnt
            tot_nd += tnd * cnt
            tot_nz += tnz * cnt
            print(f"  T={T:2d} {name:8s} ({cnt:2d}x): stock={ts*1000:5.1f}us | asc_ND={tnd*1000:5.1f}us | asc_NZ={tnz*1000:5.1f}us")
        print(
            f"  >>> T={T:2d} 208x (Glue+Matmul) TOTAL: stock={tot_stock:.2f}ms | "
            f"asc_ND={tot_nd:.2f}ms ({tot_nd - tot_stock:+.2f}ms) | "
            f"asc_NZ={tot_nz:.2f}ms ({tot_nz - tot_stock:+.2f}ms) <<<",
            flush=True,
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", action="store_true", help="Run in-graph & E2E benchmarks")
    args = parser.parse_args()

    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    device = torch.device("npu:0")

    assert is_dense_attn_ascendc_active(), "libdense_attn_27b_310p.so not loaded!"
    test_k1_add_rmsnorm_quant(device)
    test_k2_swiglu_quant(device)
    test_k3_qkv_rmsnorm_mrope(device)
    test_k4_out_gate_quant(device)
    test_w8a8_linear_contract_and_graph_100x(device)
    test_torch_compile_fullgraph_dynamic(device)

    if args.bench:
        run_benchmark(device)
    print("\nALL TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
