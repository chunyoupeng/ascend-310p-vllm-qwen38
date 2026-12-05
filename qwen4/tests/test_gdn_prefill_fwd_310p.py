#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone parity & microbenchmark test for Ascend 310P3 Prefill Kernels:
  1. GDN Fused FwdH+FwdO + Vectorized WY (varlen, chunked continuity, extreme decay)
  2. QSA Prefill Indexer v2 (16K..74K + tie-storm/all-zero/invalid-page edge cases)
  3. QSA Sparse Attn Cube4 (4-token packed 16x256x64 Cube, non-4-aligned rows & page_size=384)
"""

from __future__ import annotations

import os
import sys
import time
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
    from qwen4.patches import prefill_opt_310p as popt
except ImportError:
    from patches import prefill_opt_310p as popt  # type: ignore[no-redef]

from vllm_ascend._310p.ops.fla.chunk_gated_delta_rule import chunk_gated_delta_rule_310
from vllm_ascend.utils import enable_custom_op

enable_custom_op()

GDN_K_HEADS = 4
GDN_V_HEADS = 8
GDN_HEAD_DIM = 128
NUM_GDN_LAYERS = 30


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().cpu().float().reshape(-1)
    bf = b.detach().cpu().float().reshape(-1)
    if af.numel() == 0:
        return 1.0
    denom = af.norm() * bf.norm()
    if float(denom.item()) == 0.0:
        return 1.0 if float((af - bf).abs().max().item()) == 0.0 else 0.0
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def bench_ms(fn: Callable[[], Any], warmup: int = 2, iters: int = 6) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / max(iters, 1)


def torch_fp32_gdn_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact token-by-token FP32 recurrent reference on CPU for ground-truth verification."""
    input_was_tnd = q.ndim == 3
    if input_was_tnd:
        q = q.unsqueeze(0)
        k = k.unsqueeze(0)
        v = v.unsqueeze(0)
        g = g.unsqueeze(0)
        beta = beta.unsqueeze(0)

    q_f = q.detach().cpu().float()
    k_f = k.detach().cpu().float()
    v_f = v.detach().cpu().float()
    g_f = g.detach().cpu().float()
    b_f = beta.detach().cpu().float()

    if use_qk_l2norm_in_kernel:
        q_f = q_f * torch.rsqrt(q_f.square().sum(dim=-1, keepdim=True) + 1e-6)
        k_f = k_f * torch.rsqrt(k_f.square().sum(dim=-1, keepdim=True) + 1e-6)

    B, T, Hk, D = q_f.shape
    Hv = v_f.shape[2]
    grp = Hv // Hk
    q_f = q_f.repeat_interleave(grp, dim=2)
    k_f = k_f.repeat_interleave(grp, dim=2)
    scale_val = D**-0.5 if scale is None else float(scale)

    if cu_seqlens is None:
        ranges = [(b, 0, T) for b in range(B)]
    else:
        cu_list = cu_seqlens.detach().cpu().tolist()
        ranges = [(0, int(cu_list[i]), int(cu_list[i + 1])) for i in range(len(cu_list) - 1)]

    num_seqs = len(ranges)
    out = torch.zeros_like(v_f)
    final_states = torch.zeros((num_seqs, Hv, D, D), dtype=torch.float32)

    for s_idx, (b_idx, start, end) in enumerate(ranges):
        if initial_state is None:
            H = torch.zeros((Hv, D, D), dtype=torch.float32)  # [Hv, V, K]
        else:
            H = initial_state[s_idx].detach().cpu().float().clone()
        for t in range(start, end):
            qt = q_f[b_idx, t] * scale_val  # [Hv, K]
            kt = k_f[b_idx, t]              # [Hv, K]
            vt = v_f[b_idx, t]              # [Hv, V]
            gt = g_f[b_idx, t].exp()        # [Hv]
            bt = b_f[b_idx, t]              # [Hv]
            H = H * gt[:, None, None]
            # v_pred = H @ k
            v_pred = torch.einsum("hvk,hk->hv", H, kt)
            delta = (vt - v_pred) * bt[:, None]
            H = H + torch.einsum("hv,hk->hvk", delta, kt)
            out[b_idx, t] = torch.einsum("hvk,hk->hv", H, qt)
        final_states[s_idx] = H

    if input_was_tnd:
        out = out[0]
    return out, final_states


def make_inputs(
    total_tokens: int,
    cu_seqlens_list: list[int] | None,
    device: torch.device,
    seed: int = 42,
    batch_size: int = 1,
    init_state_dtype: torch.dtype | None = torch.float16,
    tnd: bool = False,
    extreme_decay: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    shape_qk = (total_tokens, GDN_K_HEADS, GDN_HEAD_DIM) if tnd else (batch_size, total_tokens, GDN_K_HEADS, GDN_HEAD_DIM)
    shape_v = (total_tokens, GDN_V_HEADS, GDN_HEAD_DIM) if tnd else (batch_size, total_tokens, GDN_V_HEADS, GDN_HEAD_DIM)
    shape_g = (total_tokens, GDN_V_HEADS) if tnd else (batch_size, total_tokens, GDN_V_HEADS)

    q = torch.randn(shape_qk, generator=gen).to(device=device, dtype=torch.float16)
    k = torch.randn(shape_qk, generator=gen).to(device=device, dtype=torch.float16)
    v = torch.randn(shape_v, generator=gen).to(device=device, dtype=torch.float16)
    if extreme_decay:
        g = torch.full(shape_g, -18.0, dtype=torch.float32, device=device)
    else:
        g = (-torch.rand(shape_g, generator=gen, dtype=torch.float32) * 0.5 - 0.01).to(device)
    beta = torch.sigmoid(torch.randn(shape_g, generator=gen)).to(device=device, dtype=torch.float16)

    num_seqs = (len(cu_seqlens_list) - 1) if cu_seqlens_list is not None else batch_size
    init_state = None
    if init_state_dtype is not None:
        scale_s = 32.0 if extreme_decay else 0.05
        init_state = (
            torch.randn((num_seqs, GDN_V_HEADS, GDN_HEAD_DIM, GDN_HEAD_DIM), generator=gen) * scale_s
        ).to(device=device, dtype=init_state_dtype)

    cu = torch.tensor(cu_seqlens_list, dtype=torch.int32, device=device) if cu_seqlens_list is not None else None
    return q, k, v, g, beta, init_state, cu


def run_parity_tests(device: torch.device) -> None:
    print("=== 1. GDN Fused FwdH+FwdO Parity Tests ===")

    cases = [
        ("varlen_129_192_fp16s", 321, [0, 129, 321], 1, torch.float16, False, False, 101),
        ("varlen_1_63_64_65_tnd", 193, [0, 1, 64, 128, 193], 1, torch.float32, True, False, 102),
        ("varlen_with_empty_seq", 321, [0, 129, 129, 321], 1, torch.float16, False, False, 103),
        ("varlen_init_none", 260, [0, 77, 260], 1, None, False, False, 104),
        ("bthd_b2_t130", 130, None, 2, torch.float16, False, False, 105),
        ("extreme_decay_g_neg18", 128, [0, 128], 1, torch.float32, False, True, 106),
        ("varlen_65_4096", 4161, [0, 65, 4161], 1, torch.float16, False, False, 107),
    ]

    for name, total_tok, cu_list, bs, s_dtype, tnd, extreme, seed in cases:
        q, k, v, g, beta, init_s, cu = make_inputs(
            total_tok, cu_list, device, seed=seed, batch_size=bs, init_state_dtype=s_dtype, tnd=tnd, extreme_decay=extreme
        )
        os.environ["QWEN4_PREFILL_GDN_FWD_ASCENDC"] = "1"
        opt_o, opt_s = popt.chunk_gated_delta_rule_310p_fast(
            q, k, v, g, beta, initial_state=init_s, output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=True
        )
        assert not torch.isnan(opt_o).any() and not torch.isinf(opt_o).any(), f"{name}: NaN/Inf in out"
        assert opt_s is not None and not torch.isnan(opt_s).any() and not torch.isinf(opt_s).any(), f"{name}: NaN/Inf in state"

        if total_tok <= 400:
            ref_o, ref_s = torch_fp32_gdn_reference(
                q, k, v, g, beta, initial_state=init_s, cu_seqlens=cu, use_qk_l2norm_in_kernel=True
            )
            c_o = cos_sim(ref_o, opt_o)
            c_s = cos_sim(ref_s, opt_s)
            e_o = float((ref_o - opt_o.cpu().float()).abs().max().item())
            e_s = float((ref_s - opt_s.cpu().float()).abs().max().item())
            print(f"  [{name:22s}] vs FP32 ref: out cos={c_o:.6f} (max_err={e_o:.5f}) | state cos={c_s:.6f} (max_err={e_s:.5f})")
            assert c_o >= 0.9995 and c_s >= 0.9999, f"{name} vs FP32 ref failed: out={c_o}, state={c_s}"

        if not (cu_list is not None and any(cu_list[i] == cu_list[i + 1] for i in range(len(cu_list) - 1))) and not extreme:
            os.environ["QWEN4_PREFILL_GDN_FWD_ASCENDC"] = "0"
            stk_o, stk_s = popt.chunk_gated_delta_rule_310p_fast(
                q, k, v, g, beta, initial_state=init_s, output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=True
            )
            c_o2 = cos_sim(stk_o, opt_o)
            c_s2 = cos_sim(stk_s, opt_s)
            print(f"  [{name:22s}] vs stock310: out cos={c_o2:.6f} | state cos={c_s2:.6f}")
            assert c_o2 >= 0.9995 and c_s2 >= 0.9999, f"{name} vs stock failed: out={c_o2}, state={c_s2}"

    # Multi-chunk prefill state continuity test (3 chunks of 1000 vs single-shot 3000)
    os.environ["QWEN4_PREFILL_GDN_FWD_ASCENDC"] = "1"
    q, k, v, g, beta, init_s, cu = make_inputs(3000, [0, 3000], device, seed=202, init_state_dtype=torch.float32)
    full_o, full_s = popt.chunk_gated_delta_rule_310p_fast(
        q, k, v, g, beta, initial_state=init_s, output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=True
    )
    st = init_s
    outs = []
    for s0, s1 in [(0, 1000), (1000, 2000), (2000, 3000)]:
        cu_c = torch.tensor([0, s1 - s0], dtype=torch.int32, device=device)
        co, st = popt.chunk_gated_delta_rule_310p_fast(
            q[:, s0:s1], k[:, s0:s1], v[:, s0:s1], g[:, s0:s1], beta[:, s0:s1],
            initial_state=st, output_final_state=True, cu_seqlens=cu_c, use_qk_l2norm_in_kernel=True
        )
        outs.append(co)
    cat_o = torch.cat(outs, dim=1)
    c_cont_o = cos_sim(full_o, cat_o)
    c_cont_s = cos_sim(full_s, st)
    print(f"  [chunked 3x1000 vs 3000] out cos={c_cont_o:.6f} | state cos={c_cont_s:.6f}")
    assert c_cont_o >= 0.9999 and c_cont_s >= 0.9999, f"Chunked continuity failed: out={c_cont_o}, state={c_cont_s}"

    # output_final_state=False test
    o_nf, s_nf = popt.chunk_gated_delta_rule_310p_fast(
        q, k, v, g, beta, initial_state=init_s, output_final_state=False, cu_seqlens=cu, use_qk_l2norm_in_kernel=True
    )
    assert s_nf is None and cos_sim(full_o, o_nf) >= 0.99999
    print("  [output_final_state=False] PASS")


def run_benchmarks(device: torch.device) -> None:
    print("\n=== 2. GDN Fused FwdH+FwdO vs Stock FwdH+FwdO Benchmark (1L & 30L) ===")
    lib = popt.get_prefill_ascendc_lib()
    ascend_ops = torch.ops._C_ascend

    for T in [512, 2048, 3361, 4096]:
        q, k, v, g, beta, init_s, cu = make_inputs(T, [0, T], device, seed=42 + T, init_state_dtype=torch.float16)

        os.environ["QWEN4_PREFILL_GDN_FWD_ASCENDC"] = "0"
        stk_o, stk_s = popt.chunk_gated_delta_rule_310p_fast(
            q, k, v, g, beta, initial_state=init_s, output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=True
        )
        os.environ["QWEN4_PREFILL_GDN_FWD_ASCENDC"] = "1"
        opt_o, opt_s = popt.chunk_gated_delta_rule_310p_fast(
            q, k, v, g, beta, initial_state=init_s, output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=True
        )
        c_o = cos_sim(stk_o, opt_o)
        c_s = cos_sim(stk_s, opt_s)
        assert c_o >= 0.9995 and c_s >= 0.9999, f"T={T} parity failed: out={c_o}, state={c_s}"

        # Isolated FwdH+FwdO benchmark
        q_f, k_f, w_f, u_f, g_f, cm_t, si_t, n_ch, _, cu_l, ch_i, n_st = popt._gdn_wy_prepare_flat(
            q, k, v, g, beta, cu_seqlens=cu, use_qk_l2norm_in_kernel=True
        )
        st_kv = init_s.transpose(-1, -2).contiguous()
        out_f = torch.empty((T, GDN_V_HEADS, GDN_HEAD_DIM), dtype=torch.float16, device=device)
        fs_kv = torch.empty((1, GDN_V_HEADS, GDN_HEAD_DIM, GDN_HEAD_DIM), dtype=torch.float32, device=device)
        scale = GDN_HEAD_DIM**-0.5

        def run_stock_ho():
            h, vn, _ = ascend_ops.chunk_gated_delta_rule_fwd_h_vllm(
                k_f.unsqueeze(0), w_f.unsqueeze(0), u_f.unsqueeze(0), g=g_f.unsqueeze(0), gk=None,
                initial_state=st_kv, output_final_state=True, chunk_size=64, save_new_value=True,
                cu_seqlens=cu_l, chunk_indices=ch_i, use_exp2=False, transpose_state_layout=False,
            )
            ascend_ops.chunk_fwd_o_vllm(
                q_f.unsqueeze(0), k_f.unsqueeze(0), vn, h, scale, g=g_f.unsqueeze(0), g_gamma=None,
                cu_seqlens=cu_l, chunk_indices=ch_i, chunk_size=64, transpose_state_layout=False,
            )

        def run_fused_ho():
            lib.launch_gdn_chunk_fwd_ho_fp16(
                popt._current_npu_stream_ptr(), q_f.data_ptr(), k_f.data_ptr(), w_f.data_ptr(),
                u_f.data_ptr(), g_f.data_ptr(), st_kv.data_ptr(), si_t.data_ptr(), cm_t.data_ptr(),
                out_f.data_ptr(), fs_kv.data_ptr(), T, n_st, n_ch, GDN_K_HEADS, GDN_V_HEADS,
                1, 0, 1, float(scale),
            )

        ms_ho_stk = bench_ms(run_stock_ho, warmup=2, iters=6)
        ms_ho_opt = bench_ms(run_fused_ho, warmup=2, iters=6)

        os.environ["QWEN4_PREFILL_GDN_FWD_ASCENDC"] = "0"
        ms_full_stk = bench_ms(
            lambda: popt.chunk_gated_delta_rule_310p_fast(
                q, k, v, g, beta, initial_state=init_s, output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=True
            ),
            warmup=2, iters=6,
        )
        os.environ["QWEN4_PREFILL_GDN_FWD_ASCENDC"] = "1"
        ms_full_opt = bench_ms(
            lambda: popt.chunk_gated_delta_rule_310p_fast(
                q, k, v, g, beta, initial_state=init_s, output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=True
            ),
            warmup=2, iters=6,
        )
        print(
            f"  T={T:4d} | cos(o/s)={c_o:.5f}/{c_s:.5f} | "
            f"FwdH+O 1L: {ms_ho_stk:5.2f} -> {ms_ho_opt:5.2f} ms ({ms_ho_stk/max(ms_ho_opt,1e-6):4.2f}x) | "
            f"Full GDN 30L: {ms_full_stk*30:6.1f} -> {ms_full_opt*30:6.1f} ms "
            f"(saved {(ms_full_stk-ms_full_opt)*30:5.1f} ms/chunk)"
        )


def run_qsa_long_ctx_tests(device: torch.device) -> None:
    print("\n=== 3. QSA Indexer v2 & Sparse Attn Cube4 Long-Context Parity & Benchmark ===")
    try:
        from qwen4.tests.bench_prefill_310p import _indexer_set_overlap, _make_qsa_indexer_inputs
    except ImportError:
        from tests.bench_prefill_310p import _indexer_set_overlap, _make_qsa_indexer_inputs  # type: ignore[no-redef]

    out_w = 2051
    for seq_len in [16384, 36864, 73728]:
        q_len = 4096
        pos_off = seq_len - q_len
        q_i, ck, meta = _make_qsa_indexer_inputs(q_len, seq_len, device, pos_offset=pos_off, seed=700 + seq_len)
        out_v1 = torch.empty((q_len, out_w), dtype=torch.int32, device=device)
        out_v2 = torch.empty((q_len, out_w), dtype=torch.int32, device=device)
        os.environ["QWEN4_PREFILL_QSA_IDX_V2"] = "0"
        popt.qsa_select_paged_tokens_prefill_fast(q_i, ck, meta, 2048, 4, out=out_v1)
        os.environ["QWEN4_PREFILL_QSA_IDX_V2"] = "1"
        popt.qsa_select_paged_tokens_prefill_fast(q_i, ck, meta, 2048, 4, out=out_v2)
        ov, tails = _indexer_set_overlap(out_v1, out_v2)
        assert tails and ov >= 0.995, f"QSA Indexer v2 parity failed at seq={seq_len}: ov={ov}, tails={tails}"

        os.environ["QWEN4_PREFILL_QSA_IDX_V2"] = "0"
        ms_v1 = bench_ms(lambda: popt.qsa_select_paged_tokens_prefill_fast(q_i, ck, meta, 2048, 4, out=out_v1), warmup=1, iters=3)
        os.environ["QWEN4_PREFILL_QSA_IDX_V2"] = "1"
        ms_v2 = bench_ms(lambda: popt.qsa_select_paged_tokens_prefill_fast(q_i, ck, meta, 2048, 4, out=out_v2), warmup=1, iters=3)
        print(
            f"  [Idx v2 seq={seq_len:5d}] ov={ov*100:6.2f}% tails={tails} | "
            f"1L: {ms_v1:6.2f} -> {ms_v2:6.2f} ms ({ms_v1/max(ms_v2,1e-6):4.2f}x) | "
            f"10L: {ms_v1*10:7.1f} -> {ms_v2*10:6.1f} ms"
        )

    # Edge cases: tie-storm, all-zero, invalid pages
    for mode in ["tie_const", "all_zero", "invalid_pages"]:
        q_i, ck, meta = _make_qsa_indexer_inputs(64, 36864, device, pos_offset=36800, seed=999)
        if mode == "tie_const":
            q_i.fill_(1.0)
            ck.fill_(1.0)
        elif mode == "all_zero":
            q_i.fill_(-1.0)
            ck.fill_(1.0)
        elif mode == "invalid_pages":
            meta.block_table[0, 10:20] = -1
        out_v1 = torch.empty((64, out_w), dtype=torch.int32, device=device)
        out_v2 = torch.empty((64, out_w), dtype=torch.int32, device=device)
        os.environ["QWEN4_PREFILL_QSA_IDX_V2"] = "0"
        popt.qsa_select_paged_tokens_prefill_fast(q_i, ck, meta, 2048, 4, out=out_v1)
        os.environ["QWEN4_PREFILL_QSA_IDX_V2"] = "1"
        popt.qsa_select_paged_tokens_prefill_fast(q_i, ck, meta, 2048, 4, out=out_v2)
        tails = bool(torch.equal(out_v1[:, 512:515], out_v2[:, 512:515]))
        uniq_cnts = [len({int(x) for x in out_v2[r, :512].tolist() if x >= 0}) for r in range(64)]
        assert tails and min(uniq_cnts) == 512, f"Idx v2 edge case {mode} failed: tails={tails}, min_uniq={min(uniq_cnts)}"
    print("  [Idx v2 edge cases: tie_const / all_zero / invalid_pages] PASS")

    # Cube4 parity across nTokQ tails (65 rows = 16*4 + 1) and high/med overlap @ 74K
    seq_len = 73728
    q_len = 4096
    pos_off = seq_len - q_len
    num_pages = seq_len // 128 + 2
    g_gen = torch.Generator(device="cpu").manual_seed(42)
    q = (torch.randn((q_len, 4, 256), generator=g_gen) * 0.5).to(device=device, dtype=torch.float16)
    kc = (torch.randn((num_pages, 128, 1, 256), generator=g_gen) * 0.5).to(device=device, dtype=torch.float16)
    vc = (torch.randn((num_pages, 128, 1, 256), generator=g_gen) * 0.5).to(device=device, dtype=torch.float16)
    bt = torch.arange(num_pages - 1, dtype=torch.int32, device=device).unsqueeze(0)
    t2r = torch.zeros((q_len,), dtype=torch.int32, device=device)
    lpos = torch.arange(pos_off, pos_off + q_len, dtype=torch.int64, device=device)
    sl = torch.tensor([seq_len], dtype=torch.int32, device=device)

    for label, n_shared, pool_size in [("high_95pct", 480, 1200), ("med_85pct", 420, 3000)]:
        ci_cpu = torch.full((q_len, 515), -1, dtype=torch.int32)
        base_shared = torch.arange(0, n_shared, dtype=torch.int32)
        for r in range(q_len):
            drift = (r // 128) * 16
            ci_cpu[r, :n_shared] = (base_shared + drift) % 17000
            rem = 512 - n_shared
            perm = torch.randint(0, pool_size, (rem,), generator=g_gen, dtype=torch.int32)
            ci_cpu[r, n_shared:512] = (n_shared + drift + perm) % 17000
            row_u = torch.unique(ci_cpu[r, :512])
            ci_cpu[r, :512] = -1
            ci_cpu[r, : row_u.numel()] = row_u
            cur_vis = pos_off + r + 1
            t_start = (cur_vis // 4) * 4
            for ti in range(3):
                if t_start + ti < cur_vis:
                    ci_cpu[r, 512 + ti] = t_start + ti
        ci = ci_cpu.to(device)
        out_c1 = torch.empty_like(q)
        out_c4 = torch.empty_like(q)
        os.environ["QWEN4_PREFILL_QSA_CUBE_DIRECT"] = "1"
        os.environ["QWEN4_PREFILL_QSA_CUBE4"] = "0"
        popt.qsa_gbsa_attention_prefill_fast(q, kc, vc, ci, bt, t2r, lpos, sl, out_c1)
        os.environ["QWEN4_PREFILL_QSA_CUBE4"] = "1"
        popt.qsa_gbsa_attention_prefill_fast(q, kc, vc, ci, bt, t2r, lpos, sl, out_c4)
        c = cos_sim(out_c1, out_c4)
        err = float((out_c1.float() - out_c4.float()).abs().max().item())
        assert c >= 0.9999 and err < 0.01, f"Cube4 {label} parity failed: cos={c}, err={err}"

        os.environ["QWEN4_PREFILL_QSA_CUBE4"] = "0"
        ms_c1 = bench_ms(lambda: popt.qsa_gbsa_attention_prefill_fast(q, kc, vc, ci, bt, t2r, lpos, sl, out_c1), warmup=1, iters=3)
        os.environ["QWEN4_PREFILL_QSA_CUBE4"] = "1"
        ms_c4 = bench_ms(lambda: popt.qsa_gbsa_attention_prefill_fast(q, kc, vc, ci, bt, t2r, lpos, sl, out_c4), warmup=1, iters=3)
        print(
            f"  [Cube4 {label:10s}] cos={c:.6f} err={err:.5f} | "
            f"1L: {ms_c1:6.2f} -> {ms_c4:6.2f} ms ({ms_c1/max(ms_c4,1e-6):4.2f}x) | "
            f"10L: {ms_c1*10:6.1f} -> {ms_c4*10:5.1f} ms"
        )

    # Non-multiple-of-4 row count parity (65 rows) + production page_size=384 (non-power-of-2 groupsPerPage=96)
    out_c1_s = torch.empty_like(q[:65])
    out_c4_s = torch.empty_like(q[:65])
    os.environ["QWEN4_PREFILL_QSA_CUBE4"] = "0"
    popt.qsa_gbsa_attention_prefill_fast(q[:65], kc, vc, ci[:65], bt, t2r[:65], lpos[:65], sl, out_c1_s)
    os.environ["QWEN4_PREFILL_QSA_CUBE4"] = "1"
    popt.qsa_gbsa_attention_prefill_fast(q[:65], kc, vc, ci[:65], bt, t2r[:65], lpos[:65], sl, out_c4_s)
    assert cos_sim(out_c1_s, out_c4_s) >= 0.99999

    num_pages_384 = (seq_len + 383) // 384 + 2
    kc384 = (torch.randn((num_pages_384, 384, 1, 256), generator=g_gen) * 0.5).to(device=device, dtype=torch.float16)
    vc384 = (torch.randn((num_pages_384, 384, 1, 256), generator=g_gen) * 0.5).to(device=device, dtype=torch.float16)
    bt384 = torch.arange(num_pages_384 - 1, dtype=torch.int32, device=device).unsqueeze(0)
    out_c1_384 = torch.empty_like(q[:129])
    out_c4_384 = torch.empty_like(q[:129])
    os.environ["QWEN4_PREFILL_QSA_CUBE4"] = "0"
    popt.qsa_gbsa_attention_prefill_fast(q[:129], kc384, vc384, ci[:129], bt384, t2r[:129], lpos[:129], sl, out_c1_384)
    os.environ["QWEN4_PREFILL_QSA_CUBE4"] = "1"
    popt.qsa_gbsa_attention_prefill_fast(q[:129], kc384, vc384, ci[:129], bt384, t2r[:129], lpos[:129], sl, out_c4_384)
    assert cos_sim(out_c1_384, out_c4_384) >= 0.99999
    print("  [Cube4 non-multiple-of-4 rows=65 & prod page_size=384] PASS")


def main() -> None:
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    torch_npu.npu.set_compile_mode(jit_compile=False)
    run_parity_tests(device)
    run_benchmarks(device)
    run_qsa_long_ctx_tests(device)
    print("\nALL GDN FUSED FWDH+FWDO & QSA LONG-CTX TESTS PASSED!")


if __name__ == "__main__":
    main()
