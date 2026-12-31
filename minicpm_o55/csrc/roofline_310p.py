#!/usr/bin/env python3
"""MiniCPM-o 5.5, TP4 on 310P3: per-rank traffic, not a TPS forecast.

Run with plain python (no devices or downloads). Only the released routed
experts-only W8A8 / FP16 rest layout is assumed by default. Nonzero MTP is
strictly a counterfactual: no MTP weights are present in the BF16 release.
"""
import argparse
import json
import math

H, E, TOP, I = 2048, 256, 8, 128  # I is the TP-local FFN width
GDN, FA = 30, 10
LAYERS = GDN + FA
Q, KV, D = 4, 1, 256  # two KV heads replicated over four ranks
K_HEADS, V_HEADS, GD = 4, 8, 128
GDN_PROJ = H * (2*K_HEADS + 3*V_HEADS) * GD  # QKVZ + O
BA = H * 2 * V_HEADS  # always FP16
FA_PROJ = H * (3*Q + 2*KV) * D  # Q + gate + K + V + O
EXPERT = 3 * H * I
ROUTERS = H * (E + 1)  # replicated gate and shared gate
LM = 2 * H * (math.ceil(248168 / 64) * 64 // 4)  # padded FP16 vocab shard
KV_ROW = 2 * KV * D * 2  # K,V FP16 bytes / layer / rank
CONV_STATE = 2 * 3 * (2*K_HEADS + V_HEADS) * GD


def unique_experts(rows):
    """Uniform independent rows, sampling 8 distinct experts within a row."""
    return E * (1 - (1 - TOP / E) ** rows)


def decode(batch, context, mtp=0, *, dense_w8=False, gbps=164., ar_us=100., fp32_ssm=False):
    """One target verify forward and (if requested) serial one-layer drafts.

    Expert weights loaded once per distinct expert in each layer and forward.
    KV read once per sequence per layer per forward (ideal reuse across Q),
    write every row. One read and one write of recurrent state per sequence;
    speculative checkpoints, activation/scale traffic and cache effects omitted.
    """
    if batch < 1 or context < 0 or mtp not in range(4) or gbps <= 0 or ar_us < 0:
        raise ValueError('invalid batch, context, speculative length or hardware rate')
    m = batch * (1 + mtp)
    d = 1 if dense_w8 else 2
    used = unique_experts(m)
    # Stock 310P forcibly uses FP16 despite the checkpoint requesting FP32.
    state = (4 if fp32_ssm else 2) * V_HEADS * GD * GD + CONV_STATE
    b = {
        'routed': LAYERS * EXPERT * used,
        'shared': LAYERS * EXPERT * d,
        'router': LAYERS * ROUTERS * 2,
        'gdn': GDN * (GDN_PROJ * d + 2 * BA),
        'fa': FA * FA_PROJ * d,
        'lm_head': LM,
        'state': 2 * state * GDN * batch,
        'kv': KV_ROW * FA * (context * batch + m),
        # Counterfactual Qwen3_5MoeMTP: full-attn, one MoE layer, FP16
        # column-parallel fc(4096 -> 2048) and the shared LM head each step.
        'draft': mtp * (LM + 2 * (2 * H * H // 4) + d * (FA_PROJ + EXPERT)
                        + 2 * ROUTERS + unique_experts(batch) * EXPERT
                        + KV_ROW * batch * (context + 1)),
    }
    # Only TP SUMs at the two residual boundaries. Embedding, sampling,
    # draft FC gather, dispatch, skew, and graph/runtime costs are extra.
    ars = 2 * (LAYERS + mtp)
    return dict(batch=batch, context=context, rows=m, hypothetical_mtp=mtp,
                active_experts=used, bytes=b, hbm_ms=sum(b.values()) / (gbps * 1e6),
                sum_calls=ars, target_sum_bytes=2 * H * m,
                shm_budget_ms=ars * ar_us / 1000)


def prefill(tokens, chunk=4096, *, dense_w8=False, gbps=164.):
    """Causal, single-request. Work excludes media encoders and LM head."""
    if tokens <= 0 or chunk <= 0 or gbps <= 0:
        raise ValueError('positive token/chunk counts and bandwidth required')
    n, tail = divmod(tokens, chunk)
    linear = {
        'routed': LAYERS * TOP * EXPERT,
        'shared': LAYERS * EXPERT,
        'router': LAYERS * ROUTERS,
        'gdn': GDN * GDN_PROJ,
        'ba': GDN * BA,
        'fa': FA * FA_PROJ,
    }
    ops = {k: 2 * tokens * v for k, v in linear.items()}
    ops['causal_qk_pv'] = FA * 4 * Q * D * (tokens * (tokens + 1) // 2)
    int8 = sum(ops[k] for k in (('routed', 'shared', 'gdn', 'fa') if dense_w8 else ('routed',)))
    # Ideal gated delta recurrence (prediction, rank-one update, output,
    # decay), not a cost model of the chunked WY/solve algorithm.
    recurrence = GDN * tokens * V_HEADS * GD * GD * 7
    routed_bytes = LAYERS * EXPERT * (n * unique_experts(chunk) + unique_experts(tail))
    return dict(tokens=tokens, chunk=chunk, ops=ops, recurrence_ops=recurrence,
                int8_ms_at_96tops=int8/96e9, fp16_ms_at_48tflops=(sum(ops.values())-int8)/48e9,
                routed_weight_ms=routed_bytes/(gbps*1e6),
                sum_calls=LAYERS * 2 * (n + bool(tail)),
                sum_payload_bytes=LAYERS * 2 * tokens * H * 2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--context', type=int, default=4096)
    p.add_argument('--prefill', type=int, default=20000)
    p.add_argument('--chunk', type=int, default=4096)
    p.add_argument('--gbps', type=float, default=164.)
    p.add_argument('--ar-us', type=float, default=100., help='assumed SUM latency, not measured')
    p.add_argument('--fp32-ssm', action='store_true', help='model config instead of stock 310P FP16 state')
    p.add_argument('--dense-w8', action='store_true', help='hypothetical W8 GDN/FA/shared, never BA')
    a = p.parse_args()
    out = {'assumptions': vars(a), 'decode': [decode(b, a.context, k, dense_w8=a.dense_w8,
            gbps=a.gbps, ar_us=a.ar_us, fp32_ssm=a.fp32_ssm) for b in (1, 4) for k in range(4)],
           'prefill': prefill(a.prefill, a.chunk, dense_w8=a.dense_w8, gbps=a.gbps)}
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
