#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive per-component NPUGraph profiler for Qwen4-35B-A3B on Ascend 310P3.

Measures exact NPU execution time (ms) for every layer family and sub-operation
at TP=4 per-card dimensions inside ``torch.npu.NPUGraph`` for both standard decode
(``T=1``) and MTP=3 verification (``T=4``):

1. Hyper-Connection (81 blocks: 80 layer HC + 1 final mixer), FP16 vs W8A8 linear audit
2. GDN linear_attention (30 layers): projections, causal_conv1d, gating, l2norm,
   recurrent_gated_delta_rule, RMSNormGated, out_proj
3. QSA full_attention (10 layers): projections, RMSNorm+MRoPE, indexer, sparse
   paged attention across seq_lens (512, 2048, 8192)
4. MoE (40 layers): router, init_routing, GMM1(W8A8), SwiGLU, GMM2(W8A8),
   unpermute, shared_expert
5. PLE (1 layer): ngram_ids, kv_proj, ple_gate, ple_conv
6. Embedding & LM Head (vocab_per_rank=62080), FP16 vs W8A8 audit
7. MTP Draft Layer (NUM_SPEC=3: 1 prefill + 2 decode steps)

Run on a single Ascend 310P3 card (e.g. ljsan1 /dev/davinci6):
    python3 qwen4/tests/profile_qwen4_310p.py --tokens 1,4 --seq-lens 512,2048,8192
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

from qwen4.patches.hc_310p import (  # noqa: E402
    grouped_gemma_rmsnorm,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
)
from qwen4.patches.ple_310p import (  # noqa: E402
    ple_conv_decode,
    ple_conv_spec,
    ple_gate,
    ple_ngram_ids,
)
from qwen4.patches.qsa_310p import (  # noqa: E402
    GBSA_COMPRESS_RATIO,
    GBSA_PAGE_SIZE,
    apply_qsa_rmsnorm_310p,
    apply_qsa_rope_310p,
    prepare_qsa_gbsa_inputs_310p,
    prepare_qsa_visible_lengths_310p,
    qsa_gbsa_attention_310p,
    qsa_select_paged_tokens_310p,
    qsa_store_cache_rows_310p,
)
from vllm_ascend._310p.ops.fla.fused_gdn_gating import fused_gdn_gating_pytorch  # noqa: E402
from vllm_ascend._310p.ops.fla.l2norm import l2norm_310p  # noqa: E402
from vllm_ascend.utils import enable_custom_op  # noqa: E402

enable_custom_op()

# ---------------------------------------------------------------------------
# Qwen4-35B-A3B exact TP=4 per-card dimensions (from config.json)
# ---------------------------------------------------------------------------
TP_SIZE = 4
HIDDEN_SIZE = 2048
HC_COUNT = 4
HC_HIDDEN = HIDDEN_SIZE * HC_COUNT  # 8192
HC_LOWRANK = 256
HC_DOWN_OUT = 272  # 256 + 4 + 12 pad (16-aligned)
NUM_LAYERS = 40
NUM_GDN_LAYERS = 30
NUM_QSA_LAYERS = 10
NUM_HC_BLOCKS = 81  # 40*2 layer HCs + 1 final hyper_connection_mixer
RMS_EPS = 1e-6

# GDN per-card (TP=4)
GDN_K_HEADS = 16 // TP_SIZE  # 4
GDN_V_HEADS = 32 // TP_SIZE  # 8
GDN_HEAD_DIM = 128
GDN_CONV_DIM = GDN_K_HEADS * GDN_HEAD_DIM * 2 + GDN_V_HEADS * GDN_HEAD_DIM  # 512+512+1024 = 2048
GDN_Z_DIM = GDN_V_HEADS * GDN_HEAD_DIM  # 1024
GDN_QKVZ_OUT = GDN_CONV_DIM + GDN_Z_DIM  # 3072
GDN_BA_OUT = GDN_V_HEADS * 2  # 16
GDN_CONV_K = 4

# QSA per-card (TP=4)
QSA_Q_HEADS = 16 // TP_SIZE  # 4
QSA_KV_HEADS = 1  # num_key_value_heads=2 replicated across TP=4 -> 1/card
QSA_HEAD_DIM = 256
QSA_ROTARY_DIM = 64  # partial_rotary_factor = 0.25
QSA_QKV_OUT = QSA_Q_HEADS * QSA_HEAD_DIM * 2 + QSA_KV_HEADS * QSA_HEAD_DIM * 2  # 2048 + 512 = 2560
QSA_IDX_N_HEADS = 4
QSA_IDX_KV_HEADS = 1
QSA_IDX_HEAD_DIM = 128
QSA_IDX_BUDGET = 2048
QSA_IDX_PROJ_OUT = QSA_IDX_N_HEADS * QSA_IDX_HEAD_DIM + QSA_IDX_KV_HEADS * QSA_IDX_HEAD_DIM + QSA_IDX_N_HEADS  # 644

# MoE per-card (TP=4)
MOE_NUM_EXPERTS = 256
MOE_TOP_K = 8
MOE_INTER_PER_RANK = 512 // TP_SIZE  # 128
SHARED_INTER_PER_RANK = 512 // TP_SIZE  # 128

# Vocab per-card (TP=4)
VOCAB_SIZE = 248320
VOCAB_PER_RANK = VOCAB_SIZE // TP_SIZE  # 62080


def to_nz(t: torch.Tensor) -> torch.Tensor:
    return torch_npu.npu_format_cast(t.contiguous(), 29)


def bench_npu_graph(
    fn: Callable[[], Any],
    *,
    warmup: int = 10,
    iters: int = 40,
    repeats_in_graph: int = 1,
    reset_fn: Callable[[], None] | None = None,
) -> float:
    """Capture ``fn`` inside an NPUGraph and return average ms per single ``fn()`` call."""
    # Eager warmup (populates caches, tiling, operator compilation)
    for _ in range(3):
        if reset_fn is not None:
            reset_fn()
        fn()
    torch.npu.synchronize()

    g = torch.npu.NPUGraph()
    if reset_fn is not None:
        reset_fn()
    with torch.npu.graph(g):
        for _ in range(repeats_in_graph):
            fn()
    torch.npu.synchronize()

    for _ in range(warmup):
        if reset_fn is not None:
            reset_fn()
        g.replay()
    torch.npu.synchronize()

    start_evt = torch.npu.Event(enable_timing=True)
    end_evt = torch.npu.Event(enable_timing=True)
    start_evt.record()
    for _ in range(iters):
        g.replay()
    end_evt.record()
    torch.npu.synchronize()

    total_ms = float(start_evt.elapsed_time(end_evt))
    return total_ms / (iters * repeats_in_graph)


def bench_eager(fn: Callable[[], Any], *, warmup: int = 5, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


# ---------------------------------------------------------------------------
# 1. Hyper-Connection Profiler
# ---------------------------------------------------------------------------
def profile_hc(T: int, device: torch.device, iters: int) -> dict[str, float]:
    res = torch.randn((T, HC_HIDDEN), dtype=torch.float16, device=device)
    blk = torch.randn((T, HIDDEN_SIZE), dtype=torch.float16, device=device)
    inj_logits = torch.randn((T, HC_COUNT), dtype=torch.float16, device=device)
    norm_w = torch.randn((HC_HIDDEN,), dtype=torch.float16, device=device)

    w_down_fp16 = to_nz(torch.randn((HC_DOWN_OUT, HC_HIDDEN), dtype=torch.float16, device=device))
    w_up_fp16 = to_nz(torch.randn((HC_HIDDEN, HC_LOWRANK), dtype=torch.float16, device=device))

    # W8A8 dynamic audit weights (NZ transposed for npu_quant_matmul)
    w_down_i8 = to_nz(torch.ones((HC_DOWN_OUT, HC_HIDDEN), dtype=torch.int8, device=device)).transpose(0, 1)
    s_down = torch.ones((HC_DOWN_OUT,), dtype=torch.float32, device=device) * 0.01
    w_up_i8 = to_nz(torch.ones((HC_HIDDEN, HC_LOWRANK), dtype=torch.int8, device=device)).transpose(0, 1)
    s_up = torch.ones((HC_HIDDEN,), dtype=torch.float32, device=device) * 0.01

    xn = torch.randn((T, HC_HIDDEN), dtype=torch.float16, device=device)
    lr = torch.randn((T, HC_LOWRANK), dtype=torch.float16, device=device)
    gate = torch.randn((T, HC_HIDDEN), dtype=torch.float16, device=device)

    rep = 10
    ms_combine_norm = bench_npu_graph(
        lambda: hc_combine_norm(res, blk, inj_logits, norm_w, RMS_EPS, HC_COUNT),
        iters=iters,
        repeats_in_graph=rep,
    )
    ms_down_fp16 = bench_npu_graph(
        lambda: F.linear(xn, w_down_fp16),
        iters=iters,
        repeats_in_graph=rep,
    )
    ms_silu = bench_npu_graph(
        lambda: hc_silu(lr, HC_COUNT),
        iters=iters,
        repeats_in_graph=rep,
    )
    ms_up_fp16 = bench_npu_graph(
        lambda: F.linear(lr, w_up_fp16),
        iters=iters,
        repeats_in_graph=rep,
    )
    ms_gate_mix = bench_npu_graph(
        lambda: hc_gate_mix(xn, gate, HC_COUNT),
        iters=iters,
        repeats_in_graph=rep,
    )

    def full_hc_block_fp16():
        h, x_norm = hc_combine_norm(res, blk, inj_logits, norm_w, RMS_EPS, HC_COUNT)
        di = F.linear(x_norm, w_down_fp16)
        lowrank, inj, _ = di.split([HC_LOWRANK, HC_COUNT, HC_DOWN_OUT - HC_LOWRANK - HC_COUNT], dim=-1)
        lowrank = hc_silu(lowrank, HC_COUNT)
        g = F.linear(lowrank, w_up_fp16)
        out = hc_gate_mix(x_norm, g, HC_COUNT)
        return h, out, inj

    ms_full_block_fp16 = bench_npu_graph(full_hc_block_fp16, iters=iters, repeats_in_graph=5)

    def down_w8a8():
        qx, ps = torch_npu.npu_dynamic_quant(xn)
        return torch_npu.npu_quant_matmul(qx, w_down_i8, s_down, pertoken_scale=ps, output_dtype=torch.float16)

    def up_w8a8():
        qx, ps = torch_npu.npu_dynamic_quant(lr)
        return torch_npu.npu_quant_matmul(qx, w_up_i8, s_up, pertoken_scale=ps, output_dtype=torch.float16)

    ms_down_w8a8 = bench_npu_graph(down_w8a8, iters=iters, repeats_in_graph=rep)
    ms_up_w8a8 = bench_npu_graph(up_w8a8, iters=iters, repeats_in_graph=rep)

    return {
        "combine_norm_1x_ms": ms_combine_norm,
        "down_gemm_fp16_1x_ms": ms_down_fp16,
        "silu_1x_ms": ms_silu,
        "up_gemm_fp16_1x_ms": ms_up_fp16,
        "gate_mix_1x_ms": ms_gate_mix,
        "full_block_fp16_1x_ms": ms_full_block_fp16,
        "total_81x_fp16_ms": ms_full_block_fp16 * NUM_HC_BLOCKS,
        "vector_only_81x_ms": (ms_combine_norm + ms_silu + ms_gate_mix) * NUM_HC_BLOCKS,
        "gemm_only_81x_fp16_ms": (ms_down_fp16 + ms_up_fp16) * NUM_HC_BLOCKS,
        "gemm_only_81x_w8a8_ms": (ms_down_w8a8 + ms_up_w8a8) * NUM_HC_BLOCKS,
        "down_gemm_w8a8_1x_ms": ms_down_w8a8,
        "up_gemm_w8a8_1x_ms": ms_up_w8a8,
    }


# ---------------------------------------------------------------------------
# 2. GDN (linear_attention) Profiler
# ---------------------------------------------------------------------------
def profile_gdn(T: int, device: torch.device, iters: int) -> dict[str, float]:
    x = torch.randn((T, HIDDEN_SIZE), dtype=torch.float16, device=device)
    w_qkvz = to_nz(torch.randn((GDN_QKVZ_OUT, HIDDEN_SIZE), dtype=torch.float16, device=device))
    w_ba = to_nz(torch.randn((GDN_BA_OUT, HIDDEN_SIZE), dtype=torch.float16, device=device))
    w_out = to_nz(torch.randn((HIDDEN_SIZE, GDN_Z_DIM), dtype=torch.float16, device=device))

    # W8A8 audit
    w_qkvz_i8 = to_nz(torch.ones((GDN_QKVZ_OUT, HIDDEN_SIZE), dtype=torch.int8, device=device)).transpose(0, 1)
    s_qkvz = torch.ones((GDN_QKVZ_OUT,), dtype=torch.float32, device=device) * 0.01
    w_out_i8 = to_nz(torch.ones((HIDDEN_SIZE, GDN_Z_DIM), dtype=torch.int8, device=device)).transpose(0, 1)
    s_out = torch.ones((HIDDEN_SIZE,), dtype=torch.float32, device=device) * 0.01

    conv_w = torch.randn((GDN_CONV_K, GDN_CONV_DIM), dtype=torch.float16, device=device)
    conv_state = torch.zeros((32, GDN_CONV_K - 1, GDN_CONV_DIM), dtype=torch.float16, device=device)
    ssm_state = torch.zeros((32, GDN_V_HEADS, GDN_HEAD_DIM, GDN_HEAD_DIM), dtype=torch.float16, device=device)

    mixed_qkv = torch.randn((T, GDN_CONV_DIM), dtype=torch.float16, device=device)
    a = torch.randn((T, GDN_V_HEADS), dtype=torch.float16, device=device)
    b = torch.randn((T, GDN_V_HEADS), dtype=torch.float16, device=device)
    A_log = torch.randn((GDN_V_HEADS,), dtype=torch.float32, device=device)
    dt_bias = torch.randn((GDN_V_HEADS,), dtype=torch.float32, device=device)
    z = torch.randn((T, GDN_V_HEADS, GDN_HEAD_DIM), dtype=torch.float16, device=device)
    norm_w = torch.ones((GDN_HEAD_DIM,), dtype=torch.float16, device=device)

    is_spec = T > 1
    cache_idx = torch.zeros((1,), dtype=torch.int32, device=device)
    qsl = torch.tensor([0, T], dtype=torch.int32, device=device)
    actual_seq_lengths = torch.tensor([T], dtype=torch.int32, device=device)
    num_acc = torch.tensor([1], dtype=torch.int32, device=device) if is_spec else None
    flat_ssm_idx = torch.arange(T, dtype=torch.int32, device=device) if is_spec else torch.zeros((1,), dtype=torch.int32, device=device)

    q_in = torch.randn((1, T, GDN_K_HEADS, GDN_HEAD_DIM), dtype=torch.float16, device=device)
    k_in = torch.randn((1, T, GDN_K_HEADS, GDN_HEAD_DIM), dtype=torch.float16, device=device)
    v_in = torch.randn((1, T, GDN_V_HEADS, GDN_HEAD_DIM), dtype=torch.float16, device=device)
    g_in = torch.randn((1, T, GDN_V_HEADS), dtype=torch.float32, device=device) * -0.1
    beta_in = torch.sigmoid(torch.randn((1, T, GDN_V_HEADS), dtype=torch.float16, device=device))
    core_out = torch.randn((T, GDN_V_HEADS, GDN_HEAD_DIM), dtype=torch.float16, device=device)

    rep = 10
    ms_in_proj = bench_npu_graph(
        lambda: (F.linear(x, w_qkvz), F.linear(x, w_ba)),
        iters=iters,
        repeats_in_graph=rep,
    )
    ms_conv1d = bench_npu_graph(
        lambda: torch.ops._C_ascend.npu_causal_conv1d_310(
            mixed_qkv,
            conv_w,
            bias=None,
            conv_states=conv_state,
            query_start_loc=qsl if is_spec else None,
            cache_indices=cache_idx,
            initial_state_mode=None,
            num_accepted_tokens=num_acc,
            activation_mode=1,
            pad_slot_id=-1,
            run_mode=1,
        ),
        iters=iters,
        repeats_in_graph=rep,
    )
    ms_gating = bench_npu_graph(
        lambda: fused_gdn_gating_pytorch(A_log, a, b, dt_bias),
        iters=iters,
        repeats_in_graph=rep,
    )
    ms_l2norm = bench_npu_graph(
        lambda: (l2norm_310p(q_in), l2norm_310p(k_in)),
        iters=iters,
        repeats_in_graph=rep,
    )

    scale_val = GDN_HEAD_DIM ** -0.5

    def recurrent_op():
        return torch.ops._C_ascend.npu_recurrent_gated_delta_rule_310(
            query=q_in.squeeze(0),
            key=k_in.squeeze(0),
            value=v_in.squeeze(0),
            g=g_in.squeeze(0),
            gk=None,
            beta=beta_in.squeeze(0),
            state=ssm_state,
            actual_seq_lengths=actual_seq_lengths,
            ssm_state_indices=flat_ssm_idx,
            num_accepted_tokens=num_acc,
            scale_value=scale_val,
        )

    ms_recurrent = bench_npu_graph(recurrent_op, iters=iters, repeats_in_graph=rep)

    def gated_norm_op():
        y, _ = torch_npu.npu_rms_norm(core_out, norm_w, RMS_EPS)
        return torch.mul(y, torch.sigmoid(z))

    ms_gated_norm = bench_npu_graph(gated_norm_op, iters=iters, repeats_in_graph=rep)
    ms_out_proj = bench_npu_graph(
        lambda: F.linear(core_out.reshape(T, GDN_Z_DIM), w_out),
        iters=iters,
        repeats_in_graph=rep,
    )

    def full_gdn_layer():
        qkvz = F.linear(x, w_qkvz)
        ba = F.linear(x, w_ba)
        mqkv = qkvz[:, :GDN_CONV_DIM].contiguous()
        zv = qkvz[:, GDN_CONV_DIM:].reshape(T, GDN_V_HEADS, GDN_HEAD_DIM)
        bv = ba[:, :GDN_V_HEADS].contiguous()
        av = ba[:, GDN_V_HEADS:].contiguous()
        mqkv = torch.ops._C_ascend.npu_causal_conv1d_310(
            mqkv,
            conv_w,
            bias=None,
            conv_states=conv_state,
            query_start_loc=qsl if is_spec else None,
            cache_indices=cache_idx,
            initial_state_mode=None,
            num_accepted_tokens=num_acc,
            activation_mode=1,
            pad_slot_id=-1,
            run_mode=1,
        )
        q, k, v = torch.split(mqkv, [GDN_K_HEADS * GDN_HEAD_DIM, GDN_K_HEADS * GDN_HEAD_DIM, GDN_V_HEADS * GDN_HEAD_DIM], dim=-1)
        q = l2norm_310p(q.reshape(1, T, GDN_K_HEADS, GDN_HEAD_DIM))
        k = l2norm_310p(k.reshape(1, T, GDN_K_HEADS, GDN_HEAD_DIM))
        v = v.reshape(1, T, GDN_V_HEADS, GDN_HEAD_DIM)
        g_t, beta_t = fused_gdn_gating_pytorch(A_log, av, bv, dt_bias)
        rec = torch.ops._C_ascend.npu_recurrent_gated_delta_rule_310(
            query=q.squeeze(0).contiguous(),
            key=k.squeeze(0).contiguous(),
            value=v.squeeze(0).contiguous(),
            g=g_t.squeeze(0).contiguous(),
            gk=None,
            beta=beta_t.squeeze(0).contiguous(),
            state=ssm_state,
            actual_seq_lengths=actual_seq_lengths,
            ssm_state_indices=flat_ssm_idx,
            num_accepted_tokens=num_acc,
            scale_value=scale_val,
        )
        yn, _ = torch_npu.npu_rms_norm(rec, norm_w, RMS_EPS)
        yn = torch.mul(yn, torch.sigmoid(zv))
        return F.linear(yn.reshape(T, GDN_Z_DIM), w_out)

    ms_full_layer = bench_npu_graph(full_gdn_layer, iters=iters, repeats_in_graph=5)

    def in_out_w8a8():
        qx, ps = torch_npu.npu_dynamic_quant(x)
        _ = torch_npu.npu_quant_matmul(qx, w_qkvz_i8, s_qkvz, pertoken_scale=ps, output_dtype=torch.float16)
        qo, pso = torch_npu.npu_dynamic_quant(core_out.reshape(T, GDN_Z_DIM))
        return torch_npu.npu_quant_matmul(qo, w_out_i8, s_out, pertoken_scale=pso, output_dtype=torch.float16)

    ms_in_out_w8a8 = bench_npu_graph(in_out_w8a8, iters=iters, repeats_in_graph=rep)

    return {
        "in_proj_fp16_1x_ms": ms_in_proj,
        "conv1d_1x_ms": ms_conv1d,
        "gating_1x_ms": ms_gating,
        "l2norm_qk_1x_ms": ms_l2norm,
        "recurrent_1x_ms": ms_recurrent,
        "gated_norm_1x_ms": ms_gated_norm,
        "out_proj_fp16_1x_ms": ms_out_proj,
        "full_layer_1x_ms": ms_full_layer,
        "total_30x_ms": ms_full_layer * NUM_GDN_LAYERS,
        "in_out_gemm_30x_fp16_ms": (ms_in_proj + ms_out_proj) * NUM_GDN_LAYERS,
        "in_out_gemm_30x_w8a8_ms": ms_in_out_w8a8 * NUM_GDN_LAYERS,
    }


# ---------------------------------------------------------------------------
# 3. QSA (full_attention) Profiler
# ---------------------------------------------------------------------------
class _DummyNorm(torch.nn.Module):
    def __init__(self, dim: int, device: torch.device):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(dim, dtype=torch.float16, device=device))
        self.variance_epsilon = RMS_EPS


class _DummyRoPE(torch.nn.Module):
    def __init__(self, rotary_dim: int, max_pos: int, device: torch.device):
        super().__init__()
        self.rotary_dim = rotary_dim
        self.mrope_section = []
        self.cos_sin_cache = torch.randn((max_pos, rotary_dim), dtype=torch.float16, device=device)

    def _match_cos_sin_cache_dtype(self, t: torch.Tensor) -> torch.Tensor:
        return self.cos_sin_cache


def profile_qsa(T: int, seq_lens: list[int], device: torch.device, iters: int) -> dict[str, Any]:
    x = torch.randn((T, HIDDEN_SIZE), dtype=torch.float16, device=device)
    w_qkv = to_nz(torch.randn((QSA_QKV_OUT, HIDDEN_SIZE), dtype=torch.float16, device=device))
    w_idx = to_nz(torch.randn((QSA_IDX_PROJ_OUT, HIDDEN_SIZE), dtype=torch.float16, device=device))
    w_o = to_nz(torch.randn((HIDDEN_SIZE, QSA_Q_HEADS * QSA_HEAD_DIM), dtype=torch.float16, device=device))

    q_norm = _DummyNorm(QSA_HEAD_DIM, device)
    k_norm = _DummyNorm(QSA_HEAD_DIM, device)
    idx_q_norm = _DummyNorm(QSA_IDX_HEAD_DIM, device)
    idx_k_norm = _DummyNorm(QSA_IDX_HEAD_DIM, device)
    rope = _DummyRoPE(QSA_ROTARY_DIM, 32768, device)

    rep = 10
    ms_qkv_proj = bench_npu_graph(lambda: F.linear(x, w_qkv), iters=iters, repeats_in_graph=rep)
    ms_idx_proj = bench_npu_graph(lambda: F.linear(x, w_idx), iters=iters, repeats_in_graph=rep)
    o_in = torch.randn((T, QSA_Q_HEADS * QSA_HEAD_DIM), dtype=torch.float16, device=device)
    ms_o_proj = bench_npu_graph(lambda: F.linear(o_in, w_o), iters=iters, repeats_in_graph=rep)

    q_raw = torch.randn((T, QSA_Q_HEADS, QSA_HEAD_DIM), dtype=torch.float16, device=device)
    k_raw = torch.randn((T, QSA_KV_HEADS, QSA_HEAD_DIM), dtype=torch.float16, device=device)
    iq_raw = torch.randn((T, QSA_IDX_N_HEADS, QSA_IDX_HEAD_DIM), dtype=torch.float16, device=device)
    ik_raw = torch.randn((T, QSA_IDX_KV_HEADS, QSA_IDX_HEAD_DIM), dtype=torch.float16, device=device)
    pos = torch.arange(500, 500 + T, dtype=torch.int64, device=device)

    def norm_rope_op():
        qn = apply_qsa_rope_310p(rope, pos, apply_qsa_rmsnorm_310p(q_norm, q_raw))
        kn = apply_qsa_rope_310p(rope, pos, apply_qsa_rmsnorm_310p(k_norm, k_raw))
        iqn = apply_qsa_rope_310p(rope, pos, apply_qsa_rmsnorm_310p(idx_q_norm, iq_raw))
        ikn = apply_qsa_rope_310p(rope, pos, apply_qsa_rmsnorm_310p(idx_k_norm, ik_raw))
        return qn, kn, iqn, ikn

    ms_norm_rope = bench_npu_graph(norm_rope_op, iters=iters, repeats_in_graph=rep)

    # Allocate paged caches sized up to max(seq_lens) + 256
    max_seq = max(seq_lens) + 256
    num_main_pages = (max_seq + GBSA_PAGE_SIZE - 1) // GBSA_PAGE_SIZE + 2
    comp_page_size = GBSA_PAGE_SIZE // GBSA_COMPRESS_RATIO  # 32
    num_comp_pages = (max_seq // GBSA_COMPRESS_RATIO + comp_page_size - 1) // comp_page_size + 2
    k_cache = torch.randn((num_main_pages, GBSA_PAGE_SIZE, QSA_KV_HEADS, QSA_HEAD_DIM), dtype=torch.float16, device=device)
    v_cache = torch.randn((num_main_pages, GBSA_PAGE_SIZE, QSA_KV_HEADS, QSA_HEAD_DIM), dtype=torch.float16, device=device)
    comp_k_cache = torch.randn((num_comp_pages, comp_page_size, QSA_IDX_KV_HEADS, QSA_IDX_HEAD_DIM), dtype=torch.float16, device=device)
    main_bt = torch.arange(1, num_main_pages, dtype=torch.int32, device=device).unsqueeze(0)
    comp_bt = torch.arange(1, num_comp_pages, dtype=torch.int32, device=device).unsqueeze(0)
    token_to_req = torch.zeros((T,), dtype=torch.int32, device=device)
    qsl = torch.tensor([0, T], dtype=torch.int32, device=device)
    slot_mapping = torch.arange(GBSA_PAGE_SIZE, GBSA_PAGE_SIZE + T, dtype=torch.int64, device=device)
    q_gate = torch.randn((T, QSA_Q_HEADS, QSA_HEAD_DIM), dtype=torch.float16, device=device)
    packed_width = QSA_IDX_BUDGET // GBSA_COMPRESS_RATIO + GBSA_COMPRESS_RATIO - 1  # 515
    topk_buf = torch.full((T, QSA_IDX_BUDGET + GBSA_COMPRESS_RATIO - 1), -1, dtype=torch.int32, device=device)
    out_buf = torch.zeros((T, QSA_Q_HEADS, QSA_HEAD_DIM), dtype=torch.float16, device=device)

    per_seq: dict[str, dict[str, float]] = {}
    for seq_len in seq_lens:
        seq_lens_t = torch.tensor([seq_len], dtype=torch.int32, device=device)
        logical_pos = torch.arange(seq_len - T, seq_len, dtype=torch.int64, device=device)
        comp_meta = SimpleNamespace(
            num_actual_tokens=T,
            block_table=comp_bt,
            slot_mapping=slot_mapping,
            token_to_req=token_to_req,
            logical_positions=logical_pos,
            query_start_loc=qsl,
            seq_lens=seq_lens_t,
            num_prefills=0,
            max_query_len=T,
            max_seq_len=seq_len,
        )

        def kv_store_op():
            qsa_store_cache_rows_310p(k_cache, slot_mapping, k_raw)
            qsa_store_cache_rows_310p(v_cache, slot_mapping, k_raw)

        ms_kv_store = bench_npu_graph(kv_store_op, iters=iters, repeats_in_graph=rep)

        def indexer_op():
            return qsa_select_paged_tokens_310p(
                iq_raw,
                comp_k_cache,
                comp_meta,
                QSA_IDX_BUDGET,
                GBSA_COMPRESS_RATIO,
                topk_buf,
            )

        ms_indexer = bench_npu_graph(indexer_op, iters=iters, repeats_in_graph=3)

        # Precompute topk_buf for sparse attention benchmark
        qsa_select_paged_tokens_310p(
            iq_raw, comp_k_cache, comp_meta, QSA_IDX_BUDGET, GBSA_COMPRESS_RATIO, topk_buf
        )
        compact_idx = topk_buf[:, :packed_width].contiguous()

        def attn_op():
            qsa_gbsa_attention_310p(
                q_raw,
                k_cache,
                v_cache,
                compact_idx,
                main_bt,
                token_to_req,
                logical_pos,
                seq_lens_t,
                out_buf,
            )
            return out_buf * torch.sigmoid(q_gate)

        ms_attn = bench_npu_graph(attn_op, iters=iters, repeats_in_graph=3)

        total_1x = ms_qkv_proj + ms_idx_proj + ms_norm_rope + ms_kv_store + ms_indexer + ms_attn + ms_o_proj
        per_seq[str(seq_len)] = {
            "kv_store_1x_ms": ms_kv_store,
            "indexer_1x_ms": ms_indexer,
            "sparse_attn_1x_ms": ms_attn,
            "full_layer_1x_ms": total_1x,
            "total_10x_ms": total_1x * NUM_QSA_LAYERS,
        }

    return {
        "qkv_proj_1x_ms": ms_qkv_proj,
        "idx_proj_1x_ms": ms_idx_proj,
        "norm_rope_1x_ms": ms_norm_rope,
        "o_proj_1x_ms": ms_o_proj,
        "proj_only_10x_ms": (ms_qkv_proj + ms_idx_proj + ms_o_proj) * NUM_QSA_LAYERS,
        "by_seq_len": per_seq,
    }


# ---------------------------------------------------------------------------
# 4. MoE (40 layers, W8A8_DYNAMIC + shared_expert) Profiler
# ---------------------------------------------------------------------------
def profile_moe(T: int, device: torch.device, iters: int) -> dict[str, float]:
    x = torch.randn((T, HIDDEN_SIZE), dtype=torch.float16, device=device)
    w_router = to_nz(torch.randn((MOE_NUM_EXPERTS, HIDDEN_SIZE), dtype=torch.float16, device=device))

    # Routed experts W8A8_DYNAMIC (NZ)
    w13 = to_nz(torch.ones((MOE_NUM_EXPERTS, 2 * MOE_INTER_PER_RANK, HIDDEN_SIZE), dtype=torch.int8, device=device))
    w13_scale = torch.ones((MOE_NUM_EXPERTS, 2 * MOE_INTER_PER_RANK), dtype=torch.float32, device=device) * 0.01
    w2 = to_nz(torch.ones((MOE_NUM_EXPERTS, HIDDEN_SIZE, MOE_INTER_PER_RANK), dtype=torch.int8, device=device))
    w2_scale = torch.ones((MOE_NUM_EXPERTS, HIDDEN_SIZE), dtype=torch.float32, device=device) * 0.01

    # Shared expert FP16 (NZ)
    w_sh_gu = to_nz(torch.randn((2 * SHARED_INTER_PER_RANK, HIDDEN_SIZE), dtype=torch.float16, device=device))
    w_sh_down = to_nz(torch.randn((HIDDEN_SIZE, SHARED_INTER_PER_RANK), dtype=torch.float16, device=device))
    w_sh_gate = torch.randn((1, HIDDEN_SIZE), dtype=torch.float16, device=device)

    # Realistic distinct expert IDs: for T=1 -> 8 unique, for T=4 -> 28 unique (some overlap)
    if T == 1:
        topk_ids = torch.tensor([[3, 19, 44, 87, 112, 165, 201, 240]], dtype=torch.int32, device=device)
    else:
        rows = []
        for r in range(T):
            base = (r * 7 * 9) % (MOE_NUM_EXPERTS - 32)
            rows.append([(base + k * 7) % MOE_NUM_EXPERTS for k in range(MOE_TOP_K)])
        topk_ids = torch.tensor(rows, dtype=torch.int32, device=device)
    topk_weights = torch.full((T, MOE_TOP_K), 1.0 / MOE_TOP_K, dtype=torch.float16, device=device)

    rep = 10

    def router_op():
        logits = F.linear(x, w_router)
        probs = torch.softmax(logits.float(), dim=-1)
        tw, ti = torch.topk(probs, k=MOE_TOP_K, dim=-1)
        tw = (tw / tw.sum(dim=-1, keepdim=True)).to(torch.float16)
        return tw, ti.to(torch.int32)

    ms_router = bench_npu_graph(router_op, iters=iters, repeats_in_graph=rep)

    def init_routing_op():
        sorted_x, exp_row_idx, exp_tokens, _ = torch_npu.npu_moe_init_routing_v2(
            x,
            topk_ids,
            scale=None,
            active_num=T * MOE_TOP_K,
            expert_num=MOE_NUM_EXPERTS,
            expert_tokens_num_type=0,
            expert_tokens_num_flag=True,
            active_expert_range=[0, MOE_NUM_EXPERTS],
            quant_mode=-1,
        )
        # On 310P, npu_moe_init_routing_v2 already outputs cumulative group_list!
        gl = exp_tokens.to(torch.int64)
        return sorted_x, exp_row_idx, gl

    ms_init_routing = bench_npu_graph(init_routing_op, iters=iters, repeats_in_graph=rep)

    sorted_x_pre, exp_row_idx_pre, gl_pre = init_routing_op()
    ms_gmm1 = bench_npu_graph(
        lambda: torch_npu.npu_quant_grouped_matmul_dequant(
            x=sorted_x_pre,
            quantized_weight=w13,
            weight_scale=w13_scale,
            group_list=gl_pre,
            quant_mode="pertoken",
        ),
        iters=iters,
        repeats_in_graph=rep,
    )
    gmm1_out = torch_npu.npu_quant_grouped_matmul_dequant(
        x=sorted_x_pre,
        quantized_weight=w13,
        weight_scale=w13_scale,
        group_list=gl_pre,
        quant_mode="pertoken",
    )
    ms_swiglu = bench_npu_graph(lambda: torch_npu.npu_swiglu(gmm1_out), iters=iters, repeats_in_graph=rep)
    act_out = torch_npu.npu_swiglu(gmm1_out)

    ms_gmm2 = bench_npu_graph(
        lambda: torch_npu.npu_quant_grouped_matmul_dequant(
            x=act_out,
            quantized_weight=w2,
            weight_scale=w2_scale,
            group_list=gl_pre,
            quant_mode="pertoken",
        ),
        iters=iters,
        repeats_in_graph=rep,
    )
    gmm2_out = torch_npu.npu_quant_grouped_matmul_dequant(
        x=act_out,
        quantized_weight=w2,
        weight_scale=w2_scale,
        group_list=gl_pre,
        quant_mode="pertoken",
    )
    ms_unpermute = bench_npu_graph(
        lambda: torch_npu.npu_moe_token_unpermute(
            permuted_tokens=gmm2_out,
            sorted_indices=exp_row_idx_pre,
            probs=topk_weights,
        ),
        iters=iters,
        repeats_in_graph=rep,
    )

    def shared_expert_op():
        gu = F.linear(x, w_sh_gu)
        act = torch_npu.npu_swiglu(gu)
        dn = F.linear(act, w_sh_down)
        sg = torch.sigmoid(F.linear(x, w_sh_gate))
        return dn * sg

    ms_shared = bench_npu_graph(shared_expert_op, iters=iters, repeats_in_graph=rep)

    def full_moe_layer():
        logits = F.linear(x, w_router)
        probs = torch.softmax(logits.float(), dim=-1)
        tw, ti = torch.topk(probs, k=MOE_TOP_K, dim=-1)
        tw = (tw / tw.sum(dim=-1, keepdim=True)).to(torch.float16)
        sorted_x, exp_row_idx, exp_tokens, _ = torch_npu.npu_moe_init_routing_v2(
            x,
            ti.to(torch.int32),
            scale=None,
            active_num=T * MOE_TOP_K,
            expert_num=MOE_NUM_EXPERTS,
            expert_tokens_num_type=0,
            expert_tokens_num_flag=True,
            active_expert_range=[0, MOE_NUM_EXPERTS],
            quant_mode=-1,
        )
        gl = exp_tokens.to(torch.int64)
        h = torch_npu.npu_quant_grouped_matmul_dequant(
            x=sorted_x, quantized_weight=w13, weight_scale=w13_scale, group_list=gl, quant_mode="pertoken"
        )
        h = torch_npu.npu_swiglu(h)
        h = torch_npu.npu_quant_grouped_matmul_dequant(
            x=h, quantized_weight=w2, weight_scale=w2_scale, group_list=gl, quant_mode="pertoken"
        )
        routed = torch_npu.npu_moe_token_unpermute(permuted_tokens=h, sorted_indices=exp_row_idx, probs=tw)
        gu = F.linear(x, w_sh_gu)
        dn = F.linear(torch_npu.npu_swiglu(gu), w_sh_down)
        sg = torch.sigmoid(F.linear(x, w_sh_gate))
        return routed + dn * sg

    ms_full_layer = bench_npu_graph(full_moe_layer, iters=iters, repeats_in_graph=5)

    return {
        "router_1x_ms": ms_router,
        "init_routing_1x_ms": ms_init_routing,
        "gmm1_w8a8_1x_ms": ms_gmm1,
        "swiglu_1x_ms": ms_swiglu,
        "gmm2_w8a8_1x_ms": ms_gmm2,
        "unpermute_1x_ms": ms_unpermute,
        "shared_expert_1x_ms": ms_shared,
        "full_layer_1x_ms": ms_full_layer,
        "total_40x_ms": ms_full_layer * NUM_LAYERS,
    }


# ---------------------------------------------------------------------------
# 5. PLE (1 layer) Profiler
# ---------------------------------------------------------------------------
def profile_ple(T: int, device: torch.device, iters: int) -> dict[str, float]:
    input_ids = torch.randint(0, VOCAB_SIZE, (T,), dtype=torch.int32).to(device)
    qsl = torch.tensor([0, T], dtype=torch.int32, device=device)
    ngram_ctx = torch.randint(0, VOCAB_SIZE, (1, 2), dtype=torch.int32).to(device)
    mult = torch.randint(1, 1000000, (3,), dtype=torch.int64).to(device)
    sizes = torch.full((16,), 65536, dtype=torch.int64, device=device)
    offsets = torch.arange(16, dtype=torch.int64, device=device) * 65536

    ple_emb = torch.randn((T, HIDDEN_SIZE), dtype=torch.float16, device=device)
    hidden = torch.randn((T, HC_HIDDEN), dtype=torch.float16, device=device)
    w_kv = to_nz(torch.randn((HC_HIDDEN + HIDDEN_SIZE, HIDDEN_SIZE), dtype=torch.float16, device=device))
    nk = torch.zeros((HC_HIDDEN,), dtype=torch.float16, device=device)
    nq = torch.zeros((HC_HIDDEN,), dtype=torch.float16, device=device)
    ncw = torch.zeros((HC_HIDDEN,), dtype=torch.float16, device=device)
    conv_w = torch.randn((HC_HIDDEN, 4), dtype=torch.float16, device=device)
    conv_state = torch.zeros((16, 16, HC_HIDDEN), dtype=torch.float16, device=device)
    state_idx = torch.tensor([1], dtype=torch.int32, device=device)
    num_acc = torch.tensor([1], dtype=torch.int32, device=device)
    residual = torch.randn((T, HC_HIDDEN), dtype=torch.float16, device=device)
    normed = torch.randn((T, HC_HIDDEN), dtype=torch.float16, device=device)

    rep = 10
    ms_ngram = bench_npu_graph(
        lambda: ple_ngram_ids(input_ids, qsl, ngram_ctx, mult, sizes, offsets, 248044, 8),
        iters=iters,
        repeats_in_graph=rep,
    )
    ms_kv_proj = bench_npu_graph(lambda: F.linear(ple_emb, w_kv), iters=iters, repeats_in_graph=rep)
    key_t = torch.randn((T, HC_HIDDEN), dtype=torch.float16, device=device)
    val_t = torch.randn((T, HIDDEN_SIZE), dtype=torch.float16, device=device)
    ms_gate = bench_npu_graph(
        lambda: ple_gate(key_t, val_t, hidden, nk, nq, ncw, RMS_EPS),
        iters=iters,
        repeats_in_graph=rep,
    )
    if T == 1:
        ms_conv = bench_npu_graph(
            lambda: ple_conv_decode(normed, residual, conv_state, conv_w, state_idx, hidden, dilation=1),
            iters=iters,
            repeats_in_graph=rep,
        )
    else:
        ms_conv = bench_npu_graph(
            lambda: ple_conv_spec(
                normed,
                residual,
                conv_state,
                conv_w,
                state_idx,
                hidden,
                dilation=1,
                query_start_loc=qsl,
                num_accepted_tokens=num_acc,
                spec_query_len=T,
            ),
            iters=iters,
            repeats_in_graph=rep,
        )

    total_1x = ms_ngram + ms_kv_proj + ms_gate + ms_conv
    return {
        "ngram_ids_ms": ms_ngram,
        "kv_proj_ms": ms_kv_proj,
        "ple_gate_ms": ms_gate,
        "ple_conv_ms": ms_conv,
        "total_npu_1x_ms": total_1x,
    }


# ---------------------------------------------------------------------------
# 6. Embed & LM Head Profiler
# ---------------------------------------------------------------------------
def profile_embed_lm_head(T: int, device: torch.device, iters: int) -> dict[str, float]:
    emb_w = torch.randn((VOCAB_PER_RANK, HIDDEN_SIZE), dtype=torch.float16, device=device)
    lm_w_fp16 = to_nz(torch.randn((VOCAB_PER_RANK, HIDDEN_SIZE), dtype=torch.float16, device=device))
    lm_w_i8 = to_nz(torch.ones((VOCAB_PER_RANK, HIDDEN_SIZE), dtype=torch.int8, device=device)).transpose(0, 1)
    lm_scale = torch.ones((VOCAB_PER_RANK,), dtype=torch.float32, device=device) * 0.01

    ids = torch.randint(0, VOCAB_PER_RANK, (T,), dtype=torch.int64).to(device)
    h = torch.randn((T, HIDDEN_SIZE), dtype=torch.float16, device=device)
    logits_full = torch.randn((T, VOCAB_SIZE), dtype=torch.float16, device=device)

    ms_embed = bench_npu_graph(lambda: F.embedding(ids, emb_w), iters=iters, repeats_in_graph=10)
    ms_lm_fp16 = bench_npu_graph(lambda: F.linear(h, lm_w_fp16), iters=iters, repeats_in_graph=5)

    def lm_w8a8():
        qx, ps = torch_npu.npu_dynamic_quant(h)
        return torch_npu.npu_quant_matmul(qx, lm_w_i8, lm_scale, pertoken_scale=ps, output_dtype=torch.float16)

    ms_lm_w8a8 = bench_npu_graph(lm_w8a8, iters=iters, repeats_in_graph=5)
    ms_argmax = bench_npu_graph(lambda: torch.argmax(logits_full, dim=-1), iters=iters, repeats_in_graph=10)

    return {
        "embed_ms": ms_embed,
        "lm_head_fp16_ms": ms_lm_fp16,
        "lm_head_w8a8_ms": ms_lm_w8a8,
        "greedy_argmax_ms": ms_argmax,
    }


# ---------------------------------------------------------------------------
# 7. MTP Draft Extra Overhead (fc_embedding + fc_hidden + norms)
# ---------------------------------------------------------------------------
def profile_mtp_fc(T: int, device: torch.device, iters: int) -> dict[str, float]:
    emb = torch.randn((T, HIDDEN_SIZE), dtype=torch.float16, device=device)
    hid = torch.randn((T, HC_HIDDEN), dtype=torch.float16, device=device)
    w_fc_emb = to_nz(torch.randn((HIDDEN_SIZE, HIDDEN_SIZE), dtype=torch.float16, device=device))
    w_fc_hid = to_nz(torch.randn((HIDDEN_SIZE, HIDDEN_SIZE), dtype=torch.float16, device=device))
    nw_emb = torch.zeros((HIDDEN_SIZE,), dtype=torch.float16, device=device)
    nw_hid = torch.zeros((HC_HIDDEN,), dtype=torch.float16, device=device)

    def mtp_input_proj():
        e = grouped_gemma_rmsnorm(emb, nw_emb, RMS_EPS, 1)
        e = F.linear(e, w_fc_emb)
        h = grouped_gemma_rmsnorm(hid, nw_hid, RMS_EPS, HC_COUNT).reshape(T, HC_COUNT, HIDDEN_SIZE)
        h = F.linear(h, w_fc_hid)
        return (e.unsqueeze(-2) + h).flatten(-2)

    ms_fc = bench_npu_graph(mtp_input_proj, iters=iters, repeats_in_graph=10)
    return {"mtp_fc_input_1x_ms": ms_fc}


def profile_moe_gmm_ablation(device: torch.device, iters: int) -> dict[str, float]:
    """Audit why 256-expert npu_quant_grouped_matmul_dequant is slow on 310P3."""
    out: dict[str, float] = {}
    for E, active in ((256, 8), (64, 8), (8, 8), (256, 32), (32, 32)):
        w13 = to_nz(torch.ones((E, 2 * MOE_INTER_PER_RANK, HIDDEN_SIZE), dtype=torch.int8, device=device))
        s13 = torch.ones((E, 2 * MOE_INTER_PER_RANK), dtype=torch.float32, device=device) * 0.01
        w2 = to_nz(torch.ones((E, HIDDEN_SIZE, MOE_INTER_PER_RANK), dtype=torch.int8, device=device))
        s2 = torch.ones((E, HIDDEN_SIZE), dtype=torch.float32, device=device) * 0.01
        x = torch.randn((active, HIDDEN_SIZE), dtype=torch.float16, device=device)
        a = torch.randn((active, MOE_INTER_PER_RANK), dtype=torch.float16, device=device)
        counts = torch.zeros((E,), dtype=torch.int64, device=device)
        step = max(1, E // active)
        for i in range(active):
            counts[(i * step) % E] += 1
        gl = torch.cumsum(counts, dim=0)
        ms1 = bench_npu_graph(
            lambda: torch_npu.npu_quant_grouped_matmul_dequant(
                x=x, quantized_weight=w13, weight_scale=s13, group_list=gl, quant_mode="pertoken"
            ),
            iters=iters,
            repeats_in_graph=5,
        )
        ms2 = bench_npu_graph(
            lambda: torch_npu.npu_quant_grouped_matmul_dequant(
                x=a, quantized_weight=w2, weight_scale=s2, group_list=gl, quant_mode="pertoken"
            ),
            iters=iters,
            repeats_in_graph=5,
        )
        out[f"E{E}_act{active}_gmm1_ms"] = ms1
        out[f"E{E}_act{active}_gmm2_ms"] = ms2
        out[f"E{E}_act{active}_40x_ms"] = (ms1 + ms2) * NUM_LAYERS
        print(
            f"  MoE GMM ablation E={E:3d}, active={active:2d}: "
            f"gmm1={ms1:.3f} ms, gmm2={ms2:.3f} ms -> 40x={(ms1 + ms2) * NUM_LAYERS:6.2f} ms",
            flush=True,
        )

    # Also test packed FP16 BMM (torch.bmm on 8 gathered experts) & ND int8 gather cost
    w13_nd = torch.ones((MOE_NUM_EXPERTS, 2 * MOE_INTER_PER_RANK, HIDDEN_SIZE), dtype=torch.int8, device=device)
    w2_nd = torch.ones((MOE_NUM_EXPERTS, HIDDEN_SIZE, MOE_INTER_PER_RANK), dtype=torch.int8, device=device)
    idx8 = torch.tensor([3, 19, 44, 87, 112, 165, 201, 240], dtype=torch.int64, device=device)
    x8 = torch.randn((8, 1, HIDDEN_SIZE), dtype=torch.float16, device=device)
    s13_nd = torch.ones((MOE_NUM_EXPERTS, 2 * MOE_INTER_PER_RANK, 1), dtype=torch.float16, device=device) * 0.01
    s2_nd = torch.ones((MOE_NUM_EXPERTS, HIDDEN_SIZE, 1), dtype=torch.float16, device=device) * 0.01

    def gather_dequant_bmm8():
        gw13 = w13_nd.index_select(0, idx8).to(torch.float16) * s13_nd.index_select(0, idx8)
        h = torch.bmm(x8, gw13.transpose(1, 2)).squeeze(1)
        h = torch_npu.npu_swiglu(h).unsqueeze(1)
        gw2 = w2_nd.index_select(0, idx8).to(torch.float16) * s2_nd.index_select(0, idx8)
        return torch.bmm(h, gw2.transpose(1, 2)).squeeze(1)

    ms_bmm8 = bench_npu_graph(gather_dequant_bmm8, iters=iters, repeats_in_graph=5)
    out["gather_dequant_bmm8_1x_ms"] = ms_bmm8
    out["gather_dequant_bmm8_40x_ms"] = ms_bmm8 * NUM_LAYERS
    print(
        f"  MoE gather+dequant+bmm (8 experts, pure PyTorch): "
        f"1x={ms_bmm8:.3f} ms -> 40x={ms_bmm8 * NUM_LAYERS:6.2f} ms",
        flush=True,
    )
    return out


def profile_host_metadata_and_mtp_glue(T: int, device: torch.device, iters: int = 40) -> dict[str, float]:
    """Measure eager per-step host/ACLNN overhead outside ACLGraphs on Kunpeng-920 + 310P3:

    - `_build_qsa_metadata_torch` (called 3x on target + 3x*3 on MTP=3 draft = 12x/step!)
    - `RejectionSampler310V2` greedy verify + `synchronize_cpu()` D2H sync
    - `mtp_qwen4_310p` per-step draft-decode metadata sync, `_as_numpy_host` D2H sync,
      `non_blocking=False` H2D, and `update_draft_inputs_cpu` (2 draft decode steps/step)
    """
    from vllm.models.qwen4_exp.common.qsa_indexer import _build_qsa_metadata_torch
    from qwen4.patches.mtp_qwen4_310p import _safe_copy_1d_npu, _safe_copy_col_2d_npu

    num_reqs = 1
    max_blocks = 256
    block_table = torch.arange(1, max_blocks + 1, dtype=torch.int32, device=device).unsqueeze(0)
    seq_lens = torch.tensor([512], dtype=torch.int32, device=device)
    qsl = torch.tensor([0, T], dtype=torch.int32, device=device)
    qsl_cpu = torch.tensor([0, T], dtype=torch.int32)
    slot_map = torch.arange(128, 128 + T, dtype=torch.int64, device=device)
    t2r_buf = torch.zeros((32,), dtype=torch.int32, device=device)
    pos_buf = torch.zeros((32,), dtype=torch.int64, device=device)
    vis_buf = torch.zeros((32,), dtype=torch.int32, device=device)
    slot_buf = torch.zeros((32,), dtype=torch.int64, device=device)
    kwork_buf = torch.zeros((32, 2), dtype=torch.int32, device=device)

    class _FakeCommonMeta:
        def __init__(self, nt: int):
            self.num_actual_tokens = nt
            self.query_start_loc = qsl
            self.query_start_loc_cpu = qsl_cpu
            self.seq_lens = seq_lens
            self.block_table_tensor = block_table
            self.slot_mapping = slot_map

        def token_to_req_indices(self, buf):
            buf[: self.num_actual_tokens].zero_()
            return buf[: self.num_actual_tokens]

    cm = _FakeCommonMeta(T)

    def one_qsa_meta_build():
        # Main + Compressed (with k_work) + Raw (circular) = 3 cache groups per forward!
        _build_qsa_metadata_torch(cm, t2r_buf, pos_buf, vis_buf, slot_buf, storage_block_size=128, compress_ratio=1)
        _build_qsa_metadata_torch(
            cm,
            t2r_buf,
            pos_buf,
            vis_buf,
            slot_buf,
            storage_block_size=32,
            compress_ratio=4,
            k_work_metadata_buffer=kwork_buf[:4],
            request_capacity=1,
        )
        _build_qsa_metadata_torch(
            cm, t2r_buf, pos_buf, vis_buf, slot_buf, storage_block_size=4, compress_ratio=1, circular_buffer_size=4
        )

    ms_qsa_meta_3grp = bench_eager(one_qsa_meta_build, warmup=5, iters=iters)

    # RejectionSampler310V2 greedy verify + D2H sync
    logits = torch.randn((T, VOCAB_SIZE), dtype=torch.float16, device=device)
    draft_ids = torch.randint(0, VOCAB_SIZE, (max(T - 1, 1),), dtype=torch.int32).to(device)
    packed_dev = torch.zeros((16,), dtype=torch.int32, device=device)
    packed_cpu = torch.zeros((16,), dtype=torch.int32, device="cpu", pin_memory=True)
    evt = torch.npu.Event()

    def rej_sample_sync():
        target_argmax = logits[:-1].argmax(dim=-1).to(torch.int32) if T > 1 else logits.argmax(dim=-1).to(torch.int32)
        bonus = logits[-1:].argmax(dim=-1).to(torch.int32)
        matches = (target_argmax == draft_ids) if T > 1 else torch.ones((1,), dtype=torch.bool, device=device)
        num_acc = matches.to(torch.int32).sum().view(1)
        packed_dev[:1].copy_(bonus.view(-1))
        packed_dev[4:5].copy_(num_acc)
        packed_cpu[:6].copy_(packed_dev[:6], non_blocking=True)
        evt.record()
        evt.synchronize()

    ms_rej_sample = bench_eager(rej_sample_sync, warmup=5, iters=iters)

    # MTP draft per-step glue (sync D2H positions + sync H2D seq_lens + metadata copies + safe_copy)
    pos_dev = torch.tensor([512], dtype=torch.int64, device=device)
    seq_cpu = torch.tensor([513], dtype=torch.int32)
    draft_tok_2d = torch.zeros((16, 3), dtype=torch.int32, device=device)
    step_tok = torch.tensor([1234], dtype=torch.int32, device=device)
    in_ids = torch.zeros((16,), dtype=torch.int32, device=device)
    hid_src = torch.randn((16, HC_HIDDEN), dtype=torch.float16, device=device)
    hid_dst = torch.zeros((16, HC_HIDDEN), dtype=torch.float16, device=device)
    cap_bt = torch.zeros((1, max_blocks), dtype=torch.int32, device=device)
    cap_sl = torch.zeros((1,), dtype=torch.int32, device=device)
    cap_sm = torch.zeros((1,), dtype=torch.int64, device=device)
    cap_t2r = torch.zeros((32,), dtype=torch.int32, device=device)
    cap_pos = torch.zeros((32,), dtype=torch.int64, device=device)
    cap_vis = torch.zeros((32,), dtype=torch.int32, device=device)

    def mtp_step_glue():
        _ = pos_dev.detach().cpu().numpy()  # _as_numpy_host sync!
        _ = seq_cpu.to(device=device, non_blocking=False)  # sync H2D!
        # _sync_captured_metadata_tensors (~18 tensor copies across 3 draft cache groups)
        for _ in range(3):
            cap_bt.copy_(block_table, non_blocking=True)
            _safe_copy_1d_npu(cap_sl, seq_lens, 1)
            _safe_copy_1d_npu(cap_sm, slot_map[:1], 1)
            _safe_copy_1d_npu(cap_t2r, t2r_buf[:1], 1)
            _safe_copy_1d_npu(cap_pos, pos_buf[:1], 1)
            _safe_copy_1d_npu(cap_vis, vis_buf[:1], 1)
        # update_draft_inputs_cpu
        _safe_copy_col_2d_npu(draft_tok_2d, 1, step_tok, 1)
        _safe_copy_1d_npu(in_ids, step_tok, 1)
        hid_dst[:1].copy_(hid_src[:1])
        pos_dev.add_(1).clamp_max_(32767)
        cap_sl.add_(1).clamp_max_(32768)

    ms_mtp_glue_1step = bench_eager(mtp_step_glue, warmup=5, iters=iters)

    return {
        "qsa_meta_3grp_eager_ms": ms_qsa_meta_3grp,
        "qsa_meta_4x_per_step_ms": ms_qsa_meta_3grp * 4.0,  # 1 target + 3 MTP steps
        "rej_sample_plus_d2h_ms": ms_rej_sample,
        "mtp_step_glue_1x_ms": ms_mtp_glue_1step,
        "mtp_step_glue_2x_ms": ms_mtp_glue_1step * 2.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B Ascend 310P3 per-component profiler")
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--tokens", default="1,4", help="Comma-separated token counts (e.g. 1,4)")
    ap.add_argument("--seq-lens", default="512,2048,8192", help="Comma-separated QSA seq_lens")
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    torch_npu.npu.set_compile_mode(jit_compile=False)
    device = torch.device(args.device)
    if device.index is not None:
        torch.npu.set_device(device.index)

    token_list = [int(x) for x in args.tokens.split(",") if x.strip()]
    seq_lens = [int(x) for x in args.seq_lens.split(",") if x.strip()]
    ref_seq = str(seq_lens[0])

    results: dict[str, Any] = {"device": str(device), "seq_lens": seq_lens, "by_tokens": {}}

    for T in token_list:
        print(f"\n==================== T = {T} (TP=4 per-card NPUGraph) ====================", flush=True)
        hc = profile_hc(T, device, args.iters)
        print(
            f"  81x HC       : {hc['total_81x_fp16_ms']:6.2f} ms "
            f"(vec={hc['vector_only_81x_ms']:.2f} ms, gemm_fp16={hc['gemm_only_81x_fp16_ms']:.2f} ms, "
            f"gemm_w8a8={hc['gemm_only_81x_w8a8_ms']:.2f} ms)",
            flush=True,
        )
        print(
            f"    HC 1x      : combine_norm={hc['combine_norm_1x_ms']:.3f} down={hc['down_gemm_fp16_1x_ms']:.3f} "
            f"silu={hc['silu_1x_ms']:.3f} up={hc['up_gemm_fp16_1x_ms']:.3f} gate_mix={hc['gate_mix_1x_ms']:.3f} "
            f"full={hc['full_block_fp16_1x_ms']:.3f} ms",
            flush=True,
        )

        gdn = profile_gdn(T, device, args.iters)
        print(
            f"  30x GDN      : {gdn['total_30x_ms']:6.2f} ms "
            f"(gemm_fp16={gdn['in_out_gemm_30x_fp16_ms']:.2f} ms, gemm_w8a8={gdn['in_out_gemm_30x_w8a8_ms']:.2f} ms)",
            flush=True,
        )
        print(
            f"    GDN 1x     : in_proj={gdn['in_proj_fp16_1x_ms']:.3f} conv1d={gdn['conv1d_1x_ms']:.3f} "
            f"gating={gdn['gating_1x_ms']:.3f} l2norm={gdn['l2norm_qk_1x_ms']:.3f} "
            f"recurr={gdn['recurrent_1x_ms']:.3f} gnorm={gdn['gated_norm_1x_ms']:.3f} "
            f"out_proj={gdn['out_proj_fp16_1x_ms']:.3f} full={gdn['full_layer_1x_ms']:.3f} ms",
            flush=True,
        )

        qsa = profile_qsa(T, seq_lens, device, args.iters)
        for sl in seq_lens:
            qs = qsa["by_seq_len"][str(sl)]
            print(
                f"  10x QSA@{sl:4d}: {qs['total_10x_ms']:6.2f} ms "
                f"(proj={qsa['proj_only_10x_ms']:.2f}, norm_rope={qsa['norm_rope_1x_ms']*10:.2f}, "
                f"kv_store={qs['kv_store_1x_ms']*10:.2f}, idx={qs['indexer_1x_ms']*10:.2f}, "
                f"attn={qs['sparse_attn_1x_ms']*10:.2f})",
                flush=True,
            )

        moe = profile_moe(T, device, args.iters)
        print(f"  40x MoE      : {moe['total_40x_ms']:6.2f} ms", flush=True)
        print(
            f"    MoE 1x     : router={moe['router_1x_ms']:.3f} init_rt={moe['init_routing_1x_ms']:.3f} "
            f"gmm1={moe['gmm1_w8a8_1x_ms']:.3f} swiglu={moe['swiglu_1x_ms']:.3f} "
            f"gmm2={moe['gmm2_w8a8_1x_ms']:.3f} unperm={moe['unpermute_1x_ms']:.3f} "
            f"shared={moe['shared_expert_1x_ms']:.3f} full={moe['full_layer_1x_ms']:.3f} ms",
            flush=True,
        )

        ple = profile_ple(T, device, args.iters)
        print(
            f"   1x PLE      : {ple['total_npu_1x_ms']:6.2f} ms "
            f"(ngram={ple['ngram_ids_ms']:.3f} kv_proj={ple['kv_proj_ms']:.3f} "
            f"gate={ple['ple_gate_ms']:.3f} conv={ple['ple_conv_ms']:.3f})",
            flush=True,
        )

        emb = profile_embed_lm_head(T, device, args.iters)
        print(
            f"  Embed+LMHead : {emb['embed_ms'] + emb['lm_head_fp16_ms']:6.2f} ms "
            f"(embed={emb['embed_ms']:.3f} lm_fp16={emb['lm_head_fp16_ms']:.3f} "
            f"lm_w8a8={emb['lm_head_w8a8_ms']:.3f} argmax={emb['greedy_argmax_ms']:.3f})",
            flush=True,
        )

        mtp_fc = profile_mtp_fc(T, device, args.iters)
        qsa_ref_10x = qsa["by_seq_len"][ref_seq]["total_10x_ms"]
        target_compute_ms = (
            hc["total_81x_fp16_ms"]
            + gdn["total_30x_ms"]
            + qsa_ref_10x
            + moe["total_40x_ms"]
            + ple["total_npu_1x_ms"]
            + emb["embed_ms"]
            + emb["lm_head_fp16_ms"]
        )

        entry = {
            "hc": hc,
            "gdn": gdn,
            "qsa": qsa,
            "moe": moe,
            "ple": ple,
            "embed_lm_head": emb,
            "mtp_fc": mtp_fc,
            "target_compute_sum_ms_at_ref_seq": target_compute_ms,
        }
        results["by_tokens"][str(T)] = entry
        print(
            f"  >> TARGET NPU COMPUTE SUM (excl. SHM-HCCL & host, seq={ref_seq}): {target_compute_ms:.2f} ms",
            flush=True,
        )

    # Estimate MTP=3 draft compute (1 prefill T=1 + 2 decode T=1) if T=1 was profiled
    if "1" in results["by_tokens"]:
        t1 = results["by_tokens"]["1"]
        mtp_step_ms = (
            t1["embed_lm_head"]["embed_ms"]
            + t1["mtp_fc"]["mtp_fc_input_1x_ms"]
            + 3.0 * t1["hc"]["full_block_fp16_1x_ms"]
            + t1["qsa"]["by_seq_len"][ref_seq]["full_layer_1x_ms"]
            + t1["moe"]["full_layer_1x_ms"]
            + t1["embed_lm_head"]["lm_head_fp16_ms"]
            + t1["embed_lm_head"]["greedy_argmax_ms"]
        )
        # Note: draft prefill for MTP=3 runs on T=num_accepted (1..4, avg ~3) or T=4 padded!
        results["mtp_draft_1step_t1_compute_ms"] = mtp_step_ms
        results["mtp_draft_3step_t1_compute_ms"] = mtp_step_ms * 3.0
        print(
            f"\n  >> MTP DRAFT COMPUTE (per step T=1, seq={ref_seq}): {mtp_step_ms:.2f} ms "
            f"(x3 steps = {mtp_step_ms * 3.0:.2f} ms, excl. SHM-HCCL)",
            flush=True,
        )

    print("\n==================== MoE GMM Ablation (Why 256-expert GMM is slow) ====================", flush=True)
    results["moe_gmm_ablation"] = profile_moe_gmm_ablation(device, args.iters)

    print("\n==================== Eager Host / Metadata / MTP Glue Overhead ====================", flush=True)
    glue = profile_host_metadata_and_mtp_glue(4, device, min(args.iters, 40))
    results["host_metadata_mtp_glue"] = glue
    print(
        f"  QSA/Idx metadata (3 groups eager) : {glue['qsa_meta_3grp_eager_ms']:6.2f} ms "
        f"(x4 target+3*MTP = {glue['qsa_meta_4x_per_step_ms']:6.2f} ms/step)",
        flush=True,
    )
    print(f"  RejectionSampler greedy + D2H sync: {glue['rej_sample_plus_d2h_ms']:6.2f} ms/step", flush=True)
    print(
        f"  MTP per-step glue (sync+copies)   : {glue['mtp_step_glue_1x_ms']:6.2f} ms/step "
        f"(x2 decode steps = {glue['mtp_step_glue_2x_ms']:6.2f} ms/step)",
        flush=True,
    )

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved profiling JSON to {args.json_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
