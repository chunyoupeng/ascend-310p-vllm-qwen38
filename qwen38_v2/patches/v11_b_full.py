# SPDX-License-Identifier: Apache-2.0
"""Only the row-independent Full inputs move into the last B-layer AR window.

Caller: v9_lookahead's opaque D,D,B grouped op. No cross-step tensor cache.
Outputs are the original B hidden/residual taps plus next residual and QKV.
All attention work (including RoPE, cache writes, PA) remains in its layer.
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)
_SEEN = set()


def check(torch, full):
    if (os.getenv('QWEN38_V11_DENSE') != '1' or os.getenv('QWEN38_V10_ATTN_OUT') != '1'
            or os.getenv('QWEN38_V11_EARLY_AR') == '1' or os.getenv('QWEN38_V11_DENSE_NZ_DOWN') == '1'):
        raise ValueError('B_FULL_OVERLAP needs V11_DENSE, V10_ATTN_OUT, ND down, no EARLY_AR')
    proj = full.self_attn.qkv_proj
    if (getattr(proj, 'bias', None) is not None or proj.weight.shape != (5120, 3584)
            or proj.weight.dtype != torch.int8 or proj.weight_scale.shape != (3584,)
            or proj.weight_scale.dtype != torch.float32):
        raise RuntimeError('expected v5 TP4 W8A8 QKV+gate projection')


def run(torch, edges, dense, lib, comm, side, mm, r, weights, project, full):
    """B with D scheduling: down0 → norm0 + QKV0 concurrent with down1 AR."""
    import v11_dense
    norm, proj = full.input_layernorm, full.self_attn.qkv_proj
    next_r = torch.empty_like(r)

    def next_input(out, residual, span):
        span_m = span.stop - span.start
        q, xs = v11_dense.norm_into(torch, out[span], residual[span], norm.weight,
                                    next_r[span], None, float(norm.variance_epsilon))
        y = mm(q, proj.weight, proj.weight_scale, xs)
        return y[:span_m] if y.shape[0] != span_m else y

    out, post_r, qkv = edges.schedule(torch, edges.pipe, lib, comm, side, mm, 'D', r,
                                     weights, project, next_input,
                                     residual_dense=edges.residual_target(dense))
    rows = r.shape[0]
    if rows not in _SEEN:
        logger.warning('[V11-B-FULL] hit rows=%d', rows)
        _SEEN.add(rows)
    return out, post_r, next_r, qkv


def complete(values, dense, full):
    """Fill the same fixed result schema on all fallback shapes, including Q8."""
    if len(values) == 8:
        return values
    if len(values) != 6:
        raise RuntimeError('B→Full expected three complete GDN tap pairs')
    norm = full.input_layernorm
    _, q, r = dense.dense_add_rmsnorm_quant(
        values[4], values[5], norm.weight, float(norm.variance_epsilon),
        add_one=True, emit_fp16=False)
    qkv, _ = full.self_attn.qkv_proj(q)
    return (*values, r, qkv)
