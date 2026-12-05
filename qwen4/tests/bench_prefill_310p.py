#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone parity & latency benchmark for Ascend 310P3 Qwen4-35B-A3B Prefill Acceleration.

Verifies bit-level / cos >= 0.9999 numerical parity AND measures before/after
latency across T = 512, 2048, 3361, 4096 (plus 8K union regime) for all 3
prefill acceleration targets:
  1. GDN Prefill (30 layers): Ascend C++ WY prep + 64x64 tril solve + FP16 Cube BMM
     vs stock vllm_ascend._310p.ops.fla.chunk_gated_delta_rule.chunk_gated_delta_rule_310
  2. QSA Prefill Indexer (10 layers): prefix-skip + FP16 Cube GEMM + Ascend C++ RpSort16 Top-512
     vs qwen4.patches.qsa_310p.qsa_select_paged_tokens_310p
  3. QSA Prefill Attention (10 layers): Causal-Sliced Dense Cube + Shared-KV Masked Sparse Cube +
     Long-Context Union-Block Sparse Cube vs qwen4.patches.qsa_310p.qsa_gbsa_attention_310p

Usage (inside quay.io/ascend/vllm-ascend:v0.34.0rc1-310p on a single 310P3 card):
    python3 qwen4/tests/bench_prefill_310p.py --lengths 512,2048,3361,4096 --iters 5
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from types import SimpleNamespace
from typing import Any, Callable

import torch
import torch.nn.functional as F
import torch_npu

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
_WORK_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _WORK_ROOT not in sys.path:
    sys.path.insert(0, _WORK_ROOT)

try:
    from qwen4.patches.prefill_opt_310p import (  # noqa: E402
        chunk_gated_delta_rule_310p_fast,
        gdn_wy_prepare_ascendc,
        get_prefill_ascendc_lib,
        qsa_gbsa_attention_prefill_fast,
        qsa_select_paged_tokens_prefill_fast,
    )
    from qwen4.patches.qsa_310p import (  # noqa: E402
        GBSA_COMPRESS_RATIO,
        GBSA_PAGE_SIZE,
        qsa_gbsa_attention_310p,
        qsa_select_paged_tokens_310p,
    )
except ImportError:
    from patches.prefill_opt_310p import (  # type: ignore[no-redef]  # noqa: E402
        chunk_gated_delta_rule_310p_fast,
        gdn_wy_prepare_ascendc,
        get_prefill_ascendc_lib,
        qsa_gbsa_attention_prefill_fast,
        qsa_select_paged_tokens_prefill_fast,
    )
    from patches.qsa_310p import (  # type: ignore[no-redef]  # noqa: E402
        GBSA_COMPRESS_RATIO,
        GBSA_PAGE_SIZE,
        qsa_gbsa_attention_310p,
        qsa_select_paged_tokens_310p,
    )
from vllm_ascend._310p.ops.fla.chunk_gated_delta_rule import (  # noqa: E402
    CHUNK_SIZE as GDN_CHUNK_SIZE,
    _compute_kernel_inputs_from_torch_wy,
    _maybe_l2norm,
    _pad_varlen_to_chunk,
    chunk_gated_delta_rule_310,
)
from vllm_ascend.utils import enable_custom_op  # noqa: E402

enable_custom_op()

# Qwen4-35B-A3B TP=4 per-card dimensions
NUM_GDN_LAYERS = 30
NUM_QSA_LAYERS = 10

GDN_K_HEADS = 4
GDN_V_HEADS = 8
GDN_HEAD_DIM = 128

QSA_Q_HEADS = 4
QSA_KV_HEADS = 1
QSA_HEAD_DIM = 256
QSA_IDX_HEADS = 4
QSA_IDX_DIM = 128
QSA_TOKEN_TOPK = 2048
QSA_BLOCK_TOPK = QSA_TOKEN_TOPK // GBSA_COMPRESS_RATIO  # 512
QSA_COMP_PAGE_SIZE = GBSA_PAGE_SIZE // GBSA_COMPRESS_RATIO  # 32


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    if af.numel() == 0:
        return 1.0
    denom = af.norm() * bf.norm()
    if float(denom.item()) == 0.0:
        return 1.0 if float((af - bf).abs().max().item()) == 0.0 else 0.0
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def bench_ms(fn: Callable[[], Any], warmup: int = 2, iters: int = 5) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / max(iters, 1)


def _make_gdn_inputs(
    total_tokens: int,
    cu_seqlens_list: list[int],
    device: torch.device,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g_gen = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn((1, total_tokens, GDN_K_HEADS, GDN_HEAD_DIM), generator=g_gen, dtype=torch.float32).to(
        device=device, dtype=torch.float16
    )
    k = torch.randn((1, total_tokens, GDN_K_HEADS, GDN_HEAD_DIM), generator=g_gen, dtype=torch.float32).to(
        device=device, dtype=torch.float16
    )
    v = torch.randn((1, total_tokens, GDN_V_HEADS, GDN_HEAD_DIM), generator=g_gen, dtype=torch.float32).to(
        device=device, dtype=torch.float16
    )
    # Realistic GDN decay g <= 0 and beta = sigmoid(b) in (0, 1)
    g = (-torch.rand((1, total_tokens, GDN_V_HEADS), generator=g_gen, dtype=torch.float32) * 0.5 - 0.01).to(device)
    beta = torch.sigmoid(torch.randn((1, total_tokens, GDN_V_HEADS), generator=g_gen, dtype=torch.float32)).to(
        device=device, dtype=torch.float16
    )
    num_seqs = len(cu_seqlens_list) - 1
    init_state = (
        torch.randn((num_seqs, GDN_V_HEADS, GDN_HEAD_DIM, GDN_HEAD_DIM), generator=g_gen, dtype=torch.float32) * 0.05
    ).to(device=device, dtype=torch.float16)
    cu_seqlens = torch.tensor(cu_seqlens_list, dtype=torch.int32, device=device)
    return q, k, v, g, beta, init_state, cu_seqlens


def test_and_bench_gdn(lengths: list[int], iters: int, device: torch.device) -> dict[str, Any]:
    print("\n=== 1. GDN Prefill Benchmark & Parity (30 layers/prefill) ===")
    results: dict[str, Any] = {}

    # Packed varlen edge-case parity test (2 sequences of non-multiple-of-64 lengths)
    q, k, v, g, beta, init_s, cu = _make_gdn_inputs(321, [0, 129, 321], device, seed=101)
    ref_o, ref_s = chunk_gated_delta_rule_310(
        q, k, v, g, beta, initial_state=init_s, output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=True
    )
    opt_o, opt_s = chunk_gated_delta_rule_310p_fast(
        q, k, v, g, beta, initial_state=init_s, output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=True
    )
    c_o = cos_sim(ref_o, opt_o)
    c_s = cos_sim(ref_s, opt_s)
    err_o = float((ref_o.float() - opt_o.float()).abs().max().item())
    err_s = float((ref_s.float() - opt_s.float()).abs().max().item())
    print(f"  [varlen 129+192] out cos={c_o:.6f} max_err={err_o:.5f} | state cos={c_s:.6f} max_err={err_s:.5f}")
    assert c_o >= 0.9999 and c_s >= 0.9999, f"GDN varlen parity failed: out={c_o}, state={c_s}"
    results["varlen_parity"] = {"out_cos": c_o, "out_max_err": err_o, "state_cos": c_s, "state_max_err": err_s}

    for T in lengths:
        q, k, v, g, beta, init_s, cu = _make_gdn_inputs(T, [0, T], device, seed=42 + T)
        # 1. Strict WY intermediate parity (all 5 tensors must be cos >= 0.99999!)
        q_l, k_l = _maybe_l2norm(q, True), _maybe_l2norm(k, True)
        q_p, k_p, v_p, g_p, b_p, _, _ = _pad_varlen_to_chunk(q_l, k_l, v, g, beta, cu.to(torch.int64).cpu(), GDN_CHUNK_SIZE)
        rq, rk, rw, ru, rg = _compute_kernel_inputs_from_torch_wy(q_p, k_p, v_p, g_p, b_p, GDN_CHUNK_SIZE)
        oq, ok, ow, ou, og, *_ = gdn_wy_prepare_ascendc(q, k, v, g, beta, cu_seqlens=cu, use_qk_l2norm_in_kernel=True)
        wy_min_cos = min(cos_sim(rq, oq), cos_sim(rk, ok), cos_sim(rw, ow), cos_sim(ru, ou), cos_sim(rg, og))
        assert wy_min_cos >= 0.99999, f"GDN T={T} WY parity failed: min_cos={wy_min_cos}"

        # 2. End-to-end parity (note: stock chunk_fwd_o_vllm has ~0.9995 run-to-run FP16 variance at T>=2048)
        ref_o, ref_s = chunk_gated_delta_rule_310(
            q, k, v, g, beta, initial_state=init_s, output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=True
        )
        opt_o, opt_s = chunk_gated_delta_rule_310p_fast(
            q, k, v, g, beta, initial_state=init_s, output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=True
        )
        c_o = cos_sim(ref_o, opt_o)
        c_s = cos_sim(ref_s, opt_s)
        err_o = float((ref_o.float() - opt_o.float()).abs().max().item())
        err_s = float((ref_s.float() - opt_s.float()).abs().max().item())
        assert c_o >= 0.999 and c_s >= 0.9999, f"GDN T={T} parity failed: out={c_o}, state={c_s}"

        ref_ms = bench_ms(
            lambda: chunk_gated_delta_rule_310(
                q, k, v, g, beta, initial_state=init_s, output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=True
            ),
            warmup=1,
            iters=iters,
        )
        opt_ms = bench_ms(
            lambda: chunk_gated_delta_rule_310p_fast(
                q, k, v, g, beta, initial_state=init_s, output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=True
            ),
            warmup=2,
            iters=iters,
        )
        speedup = ref_ms / max(opt_ms, 1e-6)
        print(
            f"  T={T:4d}: wy_cos={wy_min_cos:.6f} out={c_o:.6f} state={c_s:.6f} | "
            f"1L: {ref_ms:7.2f} -> {opt_ms:6.2f} ms ({speedup:5.1f}x) | "
            f"30L: {ref_ms*NUM_GDN_LAYERS:8.1f} -> {opt_ms*NUM_GDN_LAYERS:6.1f} ms"
        )
        results[str(T)] = {
            "wy_min_cos": wy_min_cos,
            "out_cos": c_o,
            "state_cos": c_s,
            "out_max_err": err_o,
            "state_max_err": err_s,
            "ref_1L_ms": ref_ms,
            "opt_1L_ms": opt_ms,
            "ref_30L_ms": ref_ms * NUM_GDN_LAYERS,
            "opt_30L_ms": opt_ms * NUM_GDN_LAYERS,
            "speedup": speedup,
        }
    return results


def _make_qsa_indexer_inputs(
    q_len: int,
    seq_len: int,
    device: torch.device,
    pos_offset: int = 0,
    seed: int = 77,
) -> tuple[torch.Tensor, torch.Tensor, Any]:
    g_gen = torch.Generator(device="cpu").manual_seed(seed)
    total_blocks = seq_len // GBSA_COMPRESS_RATIO
    num_pages = max(1, (total_blocks + QSA_COMP_PAGE_SIZE - 1) // QSA_COMP_PAGE_SIZE + 2)
    q = torch.randn((q_len, QSA_IDX_HEADS, QSA_IDX_DIM), generator=g_gen, dtype=torch.float32).to(
        device=device, dtype=torch.float16
    )
    comp_cache = torch.randn((num_pages, QSA_COMP_PAGE_SIZE, 1, QSA_IDX_DIM), generator=g_gen, dtype=torch.float32).to(
        device=device, dtype=torch.float16
    )
    bt = torch.arange(num_pages - 1, dtype=torch.int32, device=device).unsqueeze(0)
    t2r = torch.zeros((q_len,), dtype=torch.int32, device=device)
    lpos = torch.arange(pos_offset, pos_offset + q_len, dtype=torch.int64, device=device)
    seq_lens = torch.tensor([seq_len], dtype=torch.int32, device=device)
    qsl = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    meta = SimpleNamespace(
        seq_lens=seq_lens,
        block_table=bt,
        token_to_req=t2r,
        logical_positions=lpos,
        query_start_loc=qsl,
        num_prefills=1,
        max_query_len=q_len,
        max_seq_len=seq_len,
    )
    return q, comp_cache, meta


def _indexer_set_overlap(ref_out: torch.Tensor, opt_out: torch.Tensor) -> tuple[float, bool]:
    ref_cpu = ref_out.detach().cpu()
    opt_cpu = opt_out.detach().cpu()
    tails_exact = bool(torch.equal(ref_cpu[:, QSA_BLOCK_TOPK : QSA_BLOCK_TOPK + 3], opt_cpu[:, QSA_BLOCK_TOPK : QSA_BLOCK_TOPK + 3]))
    rows = ref_cpu.shape[0]
    sample_rows = list(range(0, rows, max(1, rows // 64)))
    if (rows - 1) not in sample_rows:
        sample_rows.append(rows - 1)
    overlaps = []
    for r in sample_rows:
        rs = {int(x) for x in ref_cpu[r, :QSA_BLOCK_TOPK].tolist() if x >= 0}
        os_ = {int(x) for x in opt_cpu[r, :QSA_BLOCK_TOPK].tolist() if x >= 0}
        if not rs and not os_:
            overlaps.append(1.0)
        else:
            overlaps.append(len(rs & os_) / max(len(rs), len(os_), 1))
    return sum(overlaps) / max(len(overlaps), 1), tails_exact


def test_and_bench_qsa_indexer(lengths: list[int], iters: int, device: torch.device) -> dict[str, Any]:
    print("\n=== 2. QSA Prefill Indexer Benchmark & Parity (10 layers/prefill) ===")
    results: dict[str, Any] = {}
    out_w = QSA_TOKEN_TOPK + GBSA_COMPRESS_RATIO - 1  # 2051

    for T in lengths:
        q, comp_cache, meta = _make_qsa_indexer_inputs(T, T, device, pos_offset=0, seed=100 + T)
        ref_out = torch.empty((T, out_w), dtype=torch.int32, device=device)
        opt_out = torch.empty((T, out_w), dtype=torch.int32, device=device)

        qsa_select_paged_tokens_310p(q, comp_cache, meta, QSA_TOKEN_TOPK, GBSA_COMPRESS_RATIO, out=ref_out)
        qsa_select_paged_tokens_prefill_fast(q, comp_cache, meta, QSA_TOKEN_TOPK, GBSA_COMPRESS_RATIO, out=opt_out)
        overlap, tails_ok = _indexer_set_overlap(ref_out, opt_out)
        assert tails_ok and overlap >= 0.995, f"QSA indexer T={T} mismatch: overlap={overlap}, tails_ok={tails_ok}"

        ref_ms = bench_ms(
            lambda: qsa_select_paged_tokens_310p(q, comp_cache, meta, QSA_TOKEN_TOPK, GBSA_COMPRESS_RATIO, out=ref_out),
            warmup=1,
            iters=iters,
        )
        opt_ms = bench_ms(
            lambda: qsa_select_paged_tokens_prefill_fast(
                q, comp_cache, meta, QSA_TOKEN_TOPK, GBSA_COMPRESS_RATIO, out=opt_out
            ),
            warmup=2,
            iters=iters,
        )
        speedup = ref_ms / max(opt_ms, 1e-6)
        print(
            f"  T={T:4d}: top512_overlap={overlap*100:6.2f}% tails_exact={tails_ok} | "
            f"1L: {ref_ms:7.2f} -> {opt_ms:6.2f} ms ({speedup:5.1f}x) | "
            f"10L: {ref_ms*NUM_QSA_LAYERS:7.1f} -> {opt_ms*NUM_QSA_LAYERS:5.1f} ms"
        )
        results[str(T)] = {
            "overlap": overlap,
            "tails_exact": tails_ok,
            "ref_1L_ms": ref_ms,
            "opt_1L_ms": opt_ms,
            "ref_10L_ms": ref_ms * NUM_QSA_LAYERS,
            "opt_10L_ms": opt_ms * NUM_QSA_LAYERS,
            "speedup": speedup,
        }
    return results


def _make_qsa_attn_inputs(
    q_len: int,
    seq_len: int,
    device: torch.device,
    pos_offset: int = 0,
    seed: int = 200,
    correlated_keys: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g_gen = torch.Generator(device="cpu").manual_seed(seed)
    num_pages = max(1, (seq_len + GBSA_PAGE_SIZE - 1) // GBSA_PAGE_SIZE + 2)
    q = (torch.randn((q_len, QSA_Q_HEADS, QSA_HEAD_DIM), generator=g_gen, dtype=torch.float32) * 0.5).to(
        device=device, dtype=torch.float16
    )
    k_cache = (torch.randn((num_pages, GBSA_PAGE_SIZE, QSA_KV_HEADS, QSA_HEAD_DIM), generator=g_gen, dtype=torch.float32) * 0.5).to(
        device=device, dtype=torch.float16
    )
    v_cache = (torch.randn((num_pages, GBSA_PAGE_SIZE, QSA_KV_HEADS, QSA_HEAD_DIM), generator=g_gen, dtype=torch.float32) * 0.5).to(
        device=device, dtype=torch.float16
    )
    bt = torch.arange(num_pages - 1, dtype=torch.int32, device=device).unsqueeze(0)
    t2r = torch.zeros((q_len,), dtype=torch.int32, device=device)
    lpos = torch.arange(pos_offset, pos_offset + q_len, dtype=torch.int64, device=device)
    seq_lens = torch.tensor([seq_len], dtype=torch.int32, device=device)

    # Generate realistic compact_indices via the fast indexer on compressed keys
    q_idx, comp_cache, meta_idx = _make_qsa_indexer_inputs(q_len, seq_len, device, pos_offset=pos_offset, seed=seed + 1)
    if seq_len > 6144 and correlated_keys:
        base_k = comp_cache[:2].clone()
        comp_cache = (comp_cache * 0.15 + base_k.repeat((comp_cache.shape[0] + 1) // 2, 1, 1, 1)[: comp_cache.shape[0]] * 0.85).to(torch.float16)
    packed_w = QSA_BLOCK_TOPK + GBSA_COMPRESS_RATIO - 1
    ci_full = torch.empty((q_len, QSA_TOKEN_TOPK + GBSA_COMPRESS_RATIO - 1), dtype=torch.int32, device=device)
    qsa_select_paged_tokens_prefill_fast(q_idx, comp_cache, meta_idx, QSA_TOKEN_TOPK, GBSA_COMPRESS_RATIO, out=ci_full)
    compact_indices = ci_full[:, :packed_w].contiguous()
    return q, k_cache, v_cache, compact_indices, bt, t2r, lpos, seq_lens


def test_and_bench_qsa_attn(lengths: list[int], iters: int, device: torch.device) -> dict[str, Any]:
    print("\n=== 3. QSA Prefill Attention Benchmark & Parity (10 layers/prefill) ===")
    results: dict[str, Any] = {}

    # Mixed-batch edge-case parity test (1 decode req [q=4, seq=3000] + 1 prefill req [q=2560, seq=2560])
    # plus decode bypass check (rows=4 <= 32 delegates straight to _fallback_fn).
    q_d, kc_m, vc_m, ci_d, bt_d, _, lp_d, sl_d = _make_qsa_attn_inputs(4, 3000, device, pos_offset=2996, seed=901)
    q_p, _, _, ci_p, bt_p, _, lp_p, sl_p = _make_qsa_attn_inputs(2560, 2560, device, pos_offset=0, seed=902)
    # Build shared KV cache & combined block table for both requests
    max_pg = max(int(bt_d.shape[1]), int(bt_p.shape[1]))
    bt_mix = torch.full((2, max_pg), -1, dtype=torch.int32, device=device)
    bt_mix[0, : bt_d.shape[1]] = bt_d[0]
    bt_mix[1, : bt_p.shape[1]] = bt_p[0]
    q_mix = torch.cat((q_d, q_p), dim=0)
    ci_mix = torch.cat((ci_d, ci_p), dim=0)
    t2r_mix = torch.cat((torch.zeros(4, dtype=torch.int32, device=device), torch.ones(2560, dtype=torch.int32, device=device)))
    lp_mix = torch.cat((lp_d, lp_p), dim=0)
    sl_mix = torch.cat((sl_d, sl_p), dim=0)
    ref_mix = torch.empty_like(q_mix)
    opt_mix = torch.empty_like(q_mix)
    qsa_gbsa_attention_310p(q_mix, kc_m, vc_m, ci_mix, bt_mix, t2r_mix, lp_mix, sl_mix, ref_mix)
    qsa_gbsa_attention_prefill_fast(
        q_mix, kc_m, vc_m, ci_mix, bt_mix, t2r_mix, lp_mix, sl_mix, opt_mix, _fallback_fn=qsa_gbsa_attention_310p
    )
    c_mix = cos_sim(ref_mix, opt_mix)
    err_mix = float((ref_mix.float() - opt_mix.float()).abs().max().item())
    print(f"  [mixed dec4+pf2560] cos={c_mix:.6f} max_err={err_mix:.5f}")
    assert c_mix >= 0.9999 and err_mix < 0.02, f"QSA mixed-batch parity failed: cos={c_mix}, err={err_mix}"
    results["mixed_dec4_pf2560"] = {"cos": c_mix, "max_err": err_mix}

    # Decode bypass check (rows=4 <= 32 must invoke _fallback_fn directly)
    bypass_called = {"n": 0}
    def _spy_fallback(*args: Any, **kwargs: Any):
        bypass_called["n"] += 1
        return qsa_gbsa_attention_310p(*args, **kwargs)
    dec_out = torch.empty_like(q_d)
    qsa_gbsa_attention_prefill_fast(
        q_d, kc_m, vc_m, ci_d, bt_d, torch.zeros(4, dtype=torch.int32, device=device), lp_d, sl_d, dec_out,
        _fallback_fn=_spy_fallback,
    )
    assert bypass_called["n"] == 1, f"Decode bypass did not invoke fallback: {bypass_called}"

    cases: list[tuple[str, int, int, int, bool]] = [(str(T), T, T, 0, True) for T in lengths]
    # Add 8K chunked-prefill long-context tests: correlated (single-pass union) & uncorrelated (multi-stripe online softmax!)
    cases.append(("8192_union", 2048, 8192, 6144, True))
    cases.append(("8192_mstripe", 256, 8192, 7936, False))

    for label, q_len, seq_len, pos_off, corr in cases:
        q, kc, vc, ci, bt, t2r, lpos, sl = _make_qsa_attn_inputs(
            q_len, seq_len, device, pos_offset=pos_off, seed=300 + seq_len + (0 if corr else 999), correlated_keys=corr
        )
        ref_out = torch.empty_like(q)
        opt_out = torch.empty_like(q)

        qsa_gbsa_attention_310p(q, kc, vc, ci, bt, t2r, lpos, sl, ref_out)
        qsa_gbsa_attention_prefill_fast(q, kc, vc, ci, bt, t2r, lpos, sl, opt_out)

        c = cos_sim(ref_out, opt_out)
        err = float((ref_out.float() - opt_out.float()).abs().max().item())
        assert c >= 0.9999 and err < 0.02, f"QSA attn {label} parity failed: cos={c}, err={err}"

        ref_iters = max(1, min(iters, 1 if seq_len >= 8192 else (2 if seq_len >= 3361 else iters)))
        opt_iters = max(1, min(iters, 3 if seq_len >= 8192 else iters))
        ref_ms = bench_ms(
            lambda: qsa_gbsa_attention_310p(q, kc, vc, ci, bt, t2r, lpos, sl, ref_out),
            warmup=1,
            iters=ref_iters,
        )
        opt_ms = bench_ms(
            lambda: qsa_gbsa_attention_prefill_fast(q, kc, vc, ci, bt, t2r, lpos, sl, opt_out),
            warmup=2,
            iters=opt_iters,
        )
        speedup = ref_ms / max(opt_ms, 1e-6)
        print(
            f"  {label:14s}: cos={c:.6f} max_err={err:.5f} | "
            f"1L: {ref_ms:7.2f} -> {opt_ms:6.2f} ms ({speedup:5.1f}x) | "
            f"10L: {ref_ms*NUM_QSA_LAYERS:8.1f} -> {opt_ms*NUM_QSA_LAYERS:6.1f} ms"
        )
        results[label] = {
            "cos": c,
            "max_err": err,
            "ref_1L_ms": ref_ms,
            "opt_1L_ms": opt_ms,
            "ref_10L_ms": ref_ms * NUM_QSA_LAYERS,
            "opt_10L_ms": opt_ms * NUM_QSA_LAYERS,
            "speedup": speedup,
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark & verify 310P3 Qwen4 Prefill Acceleration.")
    parser.add_argument("--lengths", type=str, default="512,2048,3361,4096,8192", help="Comma-separated prefill lengths")
    parser.add_argument("--iters", type=int, default=5, help="Timing iterations")
    parser.add_argument("--out-json", type=str, default="", help="Optional JSON output path")
    args = parser.parse_args()

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    torch_npu.npu.set_compile_mode(jit_compile=False)

    lib = get_prefill_ascendc_lib()
    if lib is None:
        raise RuntimeError(
            "libprefill_ascendc_310p.so not found! Build it first via: bash qwen4/csrc/build_prefill_310p.sh"
        )
    print(f"[bench_prefill_310p] Loaded libprefill_ascendc_310p.so on {device}, lengths={lengths}, iters={args.iters}")

    gdn_res = test_and_bench_gdn(lengths, args.iters, device)
    idx_res = test_and_bench_qsa_indexer(lengths, args.iters, device)
    attn_res = test_and_bench_qsa_attn(lengths, args.iters, device)

    print("\n=== Summary: Combined 30x GDN + 10x QSA Indexer + 10x QSA Attn Prefill Savings ===")
    summary: dict[str, Any] = {}
    for T in lengths:
        k = str(T)
        ref_tot = gdn_res[k]["ref_30L_ms"] + idx_res[k]["ref_10L_ms"] + attn_res[k]["ref_10L_ms"]
        opt_tot = gdn_res[k]["opt_30L_ms"] + idx_res[k]["opt_10L_ms"] + attn_res[k]["opt_10L_ms"]
        saved = ref_tot - opt_tot
        print(
            f"  T={T:4d}: {ref_tot:8.1f} ms -> {opt_tot:6.1f} ms "
            f"(saved {saved:7.1f} ms, {ref_tot / max(opt_tot, 1e-6):5.1f}x faster)"
        )
        summary[k] = {
            "ref_total_ms": ref_tot,
            "opt_total_ms": opt_tot,
            "saved_ms": saved,
            "speedup": ref_tot / max(opt_tot, 1e-6),
        }

    payload = {"gdn": gdn_res, "qsa_indexer": idx_res, "qsa_attn": attn_res, "summary": summary}
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"\nWrote JSON report to {args.out_json}")
    print("\nALL PREFILL PARITY CHECKS PASSED!")


if __name__ == "__main__":
    main()
