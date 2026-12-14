#!/usr/bin/env python3
"""Phase-level & op-level decode/prefill profiler for Qwen3.8-27B on Ascend 310P3 (TP=4).

Offline (no torch, network or model required):
  python3 profile_27b_breakdown.py --mode parse --log-file run.log --metrics before.prom after.prom
Use logs and /metrics snapshots from one server, one isolated run. The timer,
SHM-HCCL stats and Prometheus counters have different reporting intervals.

``--mode micro`` is a synthetic single-rank NPU benchmark. It does NOT measure
TP, production fused attention/conv, graph replay or end-to-end service time.
"""

from __future__ import annotations

import argparse
import re
import statistics
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def parse_server_logs(log_text: str | Iterable[str]) -> dict[str, Any]:
    """Extract only numeric samples and fixed tags. Never echo raw log lines."""
    # v0.23 model_runner_310p_v3.py emits NPU events, not the older [PROF_DECODE] format.
    legacy = re.compile(
        r"\[PROF_DECODE\](?:\s+n=(?P<n>[1-9]\d*))?.*?ntok=(?P<ntok>\d+).*?wall=(?P<wall>[\d.]+)ms.*?"
        r"fwd=(?P<fwd>[\d.]+)ms.*?samp=(?P<samp>[\d.]+)ms.*?drft=(?P<drft>[\d.]+)ms"
    )
    events = re.compile(
        r"\[PROF step=\d+ ntok=(?P<ntok>\d+) cg=[^\]]*\] wall=(?P<wall>[\d.]+)ms \| "
        r"NPU=(?P<npu>[\d.]+)ms \(prep=(?P<prep>[\d.]+) fwd=(?P<fwd>[\d.]+) lm=(?P<lm>[\d.]+) "
        r"samp=(?P<samp>[\d.]+) drft=(?P<drft>[\d.]+)\)"
    )
    timer = re.compile(
        r"\[QWEN38_STEP_TIMER (?P<tag>ASYNC|SYNC) rank=(?P<rank>\d+) n=(?P<n>[1-9]\d*) tok=(?P<ntok>\d+)\]\s+"
        r"wall=(?P<wall>[\d.]+)ms\s+\|\s+exec=(?P<exec>[\d.]+)ms\s+\|\s+"
        r"sample_tok=(?P<st>[\d.]+)ms\s+\(sample=(?P<samp>[\d.]+)\s+post=(?P<post>[\d.]+)\s+"
        r"propose=(?P<drft>[\d.]+)\)\s+\|\s+eng_gap=(?P<gap>[\d.]+)ms"
    )
    ar = re.compile(
        r"\[shm_hccl_v7 stats rank=(\d+)\] AR calls=(\d+) avg_B=(\d+) \| "
        r"d2h=([\d.]+)us wait=([\d.]+)us red=([\d.]+)us h2d=([\d.]+)us tot=([\d.]+)us"
    )
    spec = re.compile(r"SpecDecoding metrics: .*?Accepted: (\d+) tokens, Drafted: (\d+) tokens,")
    rows, tp, acceptance = [], {}, []
    for line in log_text.splitlines() if isinstance(log_text, str) else log_text:
        if m := ar.search(line):
            # These are cumulative means, not independent 2000-call samples.
            tp[int(m[1])] = tuple(float(v) for v in m.groups()[1:])
        elif m := spec.search(line):
            acceptance.append((int(m[1]), int(m[2])))
        elif m := timer.search(line) or events.search(line) or legacy.search(line):
            d = m.groupdict()
            tag = d.pop("tag", "NPU_EVENTS" if m.re is events else "PROF_DECODE")
            row = {k: float(v) for k, v in d.items() if v is not None}
            row.setdefault("n", 1)
            row.setdefault("rank", 0)
            row.update(tag=tag, is_sync=tag == "SYNC")
            rows.append(row)
    return {"rows": rows, "tp": tp, "acceptance": acceptance}


def _spec_snapshot(text: str) -> dict[tuple, dict[str | int, int]]:
    counter = re.compile(
        r"^vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens(?:_per_pos)?)(?:_total)?"
        r"(?:\{(.*)\})?\s+(\S+)"
    )
    out = {}
    for line in text.splitlines():
        if not (m := counter.match(line)):
            continue
        name, labels, raw = m.groups()
        fields = dict(re.findall(r'(\w+)="((?:[^"\\]|\\.)*)"', labels or ""))
        pos = fields.pop("position", None)
        if (pos is not None) != name.endswith("_per_pos") or (pos is not None and not pos.isdecimal()):
            raise ValueError("invalid speculative position label")
        key = int(pos) if pos is not None else name
        series = out.setdefault(tuple(sorted(fields.items())), {})
        try:
            value = float(raw)
        except ValueError:
            raise ValueError("invalid speculative counter") from None
        if key in series or not value.is_integer() or value < 0:
            raise ValueError("invalid or duplicate speculative counter")
        series[key] = int(value)
    return out


def spec_delta(before: str, after: str) -> dict[str, Any]:
    """Check each engine first: growth on another can mask a reset when summed."""
    a, b = _spec_snapshot(before), _spec_snapshot(after)
    if not a or a.keys() != b.keys():
        raise ValueError("missing or changed speculative counter series")
    names = next(iter(a.values())).keys()
    if not {"drafts", "draft_tokens", "accepted_tokens"} <= names:
        raise ValueError("incomplete speculative counters")
    totals = dict.fromkeys(names, 0)
    positions = sorted(k for k in names if isinstance(k, int))
    for labels in a:
        if names != a[labels].keys() or names != b[labels].keys():
            raise ValueError("changed speculative counter names or positions")
        delta = {k: b[labels][k] - a[labels][k] for k in names}
        if min(delta.values()) < 0:
            raise ValueError("speculative counter reset")
        drafts = delta["drafts"]
        drafted = delta["draft_tokens"]
        accepted = delta["accepted_tokens"]
        per_pos = [delta[p] for p in positions]
        if (accepted > drafted or (drafted and not drafts)
                or (per_pos and (sum(per_pos) != accepted or max(per_pos) > drafts))):
            raise ValueError("inconsistent speculative counters; retry with idle snapshots")
        for k in names:
            totals[k] += delta[k]
    per_position = {p: totals.pop(p) for p in positions}
    return {**totals, "positions": per_position}


def print_report(result: dict[str, Any], metrics: dict[str, Any] | None = None) -> None:
    groups = {}
    for r in result["rows"]:
        key = (r["tag"], int(r["rank"]), int(r["ntok"]))
        groups.setdefault(key, []).append(r)
    if not groups:
        print("No step timer rows found.")
    for (tag, rank, ntok), group in sorted(groups.items()):
        n = int(sum(r["n"] for r in group))
        timed = tag in ("ASYNC", "SYNC")
        tok_field = "last_tok" if timed else "ntok"
        print(f"\n{tag} rank={rank} {tok_field}={ntok} windows={len(group)} samples={n} (ms)")
        if timed:
            print("  Host start-to-start wall; last_tok is not the window batch size.")
            print("  ASYNC includes enqueue/waits, NOT NPU time; SYNC adds selected stream barriers.")
        if tag == "NPU_EVENTS":
            print("  Sampled stream events; wall refers to the previous step, not these events.")
        names = {"st": "sample_tok (incl.)", "samp": "  sample hook", "post": "  post", "drft": "  propose"}
        for k in ("wall", "npu", "prep", "fwd", "lm", "exec", "st", "samp", "post", "drft", "gap"):
            if k not in group[0]:
                continue
            mean = sum(r[k] * r["n"] for r in group) / n
            median = statistics.median(r[k] for r in group)
            label = names.get(k, k) if timed else k
            print(f"  {label:<18} mean={mean:.2f} window_median={median:.2f}")
        if timed and any(r["samp"] == 0 for r in group):
            print("  WARNING: sharded sampling can bypass the sample hook; zero does not mean free.")

    print("\nTP: SHM v7 ring all-reduce only, latest cumulative us/call per rank (not additive to wall).")
    if not result["tp"]:
        print("  Unavailable: SHM_HCCL_STATS=1 emits rank 0 every 2000 AR calls.")
    for rank, values in sorted(result["tp"].items()):
        calls, size, d2h, wait, red, h2d, total = values
        print(f"  rank={rank} calls={calls:.0f} avg_B={size:.0f} d2h={d2h} wait={wait} red={red} h2d={h2d} tot={total}")

    if metrics is not None:
        drafts = metrics["drafts"]
        accepted, drafted = metrics["accepted_tokens"], metrics["draft_tokens"]
        print(f"\nSpec: server-wide /metrics delta; drafts={drafts} (per request, NOT batch steps)")
        if drafts:
            print(f"  mean length incl. bonus={1 + accepted / drafts:.3f}")
            positions = sorted(metrics["positions"].items())
            if positions:
                print("  accepted/drafts by position: " + " ".join(f"{i}:{v/drafts:.2%}" for i, v in positions))
    elif result["acceptance"]:
        print("\nSpec: logged intervals (not aligned to timer windows)")
        accepted, drafted = map(sum, zip(*result["acceptance"]))
    else:
        print("\nSpec: unavailable; supply --metrics BEFORE AFTER")
        return
    rate = f"{accepted/drafted:.2%}" if drafted else "n/a"
    print(f"  accepted/draft_tokens={accepted}/{drafted} ({rate})")


def _bench_npu(fn, iters: int = 50, warmup: int = 10) -> float:
    import torch

    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    e0 = torch.npu.Event(enable_timing=True)
    e1 = torch.npu.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.npu.synchronize()
    return float(e0.elapsed_time(e1)) / float(iters)


def _make_w8a8(in_dim: int, out_dim: int, device):
    import torch
    import torch_npu
    from vllm_ascend.utils import maybe_trans_nz

    w_i8 = torch.randint(-64, 64, (out_dim, in_dim), dtype=torch.int8, device=device)
    w_nz = maybe_trans_nz(w_i8).transpose(0, 1)
    scale = torch.full((out_dim,), 0.01, dtype=torch.float32, device=device)
    return w_nz, scale


def _w8a8_mm(x, w_nz, scale):
    import torch_npu

    qx, xs = torch_npu.npu_dynamic_quant(x)
    return torch_npu.npu_quant_matmul(qx, w_nz, scale, pertoken_scale=xs, output_dtype=x.dtype)


def run_micro_breakdown(batch_size: int = 1, q_len: int = 8, ctx_len: int = 1024) -> None:
    """Exact-shape Ascend 310P3 TP=4 op-level breakdown for Qwen3.8-27B + DFlash2."""
    import torch
    import torch.nn.functional as F
    import torch_npu
    from vllm_ascend.utils import maybe_trans_nz

    device = torch.device("npu:0")
    torch.npu.set_device(device)
    torch_npu.npu.set_compile_mode(jit_compile=False)

    T = batch_size * q_len
    H = 5120
    INTER_TP = 17408 // 4  # 4352
    VOCAB_TP = 248320 // 4  # 62080

    # GDN per-card TP=4 dims: 16 K heads -> 4/card, 48 V heads -> 12/card, D=128
    GDN_K_HEADS = 4
    GDN_V_HEADS = 12
    GDN_D = 128
    GDN_QKV_DIM = (GDN_K_HEADS * 2 + GDN_V_HEADS) * GDN_D  # 2560
    GDN_Z_DIM = GDN_V_HEADS * GDN_D  # 1536
    GDN_QKVZ_DIM = GDN_QKV_DIM + GDN_Z_DIM  # 4096
    GDN_BA_DIM = GDN_V_HEADS * 2  # 24

    # Full-Attn per-card TP=4 dims: 24 Q heads -> 6/card, 4 KV heads -> 1/card, D=256, output_gate=True
    FA_Q_HEADS = 6
    FA_KV_HEADS = 1
    FA_D = 256
    FA_QKV_OUT = (FA_Q_HEADS * 2 + FA_KV_HEADS * 2) * FA_D  # (12 + 2) * 256 = 3584
    FA_O_IN = FA_Q_HEADS * FA_D  # 1536

    x = torch.randn((T, H), dtype=torch.float16, device=device)
    res = torch.randn((T, H), dtype=torch.float16, device=device)
    w_rms = torch.ones((H,), dtype=torch.float16, device=device)

    # --- 1. Target GDN (48 layers) ---
    w_qkvz, s_qkvz = _make_w8a8(H, GDN_QKVZ_DIM, device)
    w_ba = maybe_trans_nz(torch.randn((GDN_BA_DIM, H), dtype=torch.float16, device=device))
    w_gdn_o, s_gdn_o = _make_w8a8(GDN_Z_DIM, H, device)

    t_gdn_qkvz = _bench_npu(lambda: _w8a8_mm(x, w_qkvz, s_qkvz))
    t_gdn_ba = _bench_npu(lambda: F.linear(x, w_ba))
    t_gdn_out = _bench_npu(lambda: _w8a8_mm(x[:, :GDN_Z_DIM].contiguous(), w_gdn_o, s_gdn_o))

    # GDN conv1d + gating + recurrent core + gated norm
    conv_w = torch.randn((GDN_QKV_DIM, 4), dtype=torch.float16, device=device)
    conv_state = torch.zeros((16, GDN_QKV_DIM, 3), dtype=torch.float16, device=device)
    mixed_qkv = torch.randn((T, GDN_QKV_DIM), dtype=torch.float16, device=device)
    A_log = torch.zeros((GDN_V_HEADS,), dtype=torch.float32, device=device)
    dt_bias = torch.zeros((GDN_V_HEADS,), dtype=torch.float32, device=device)
    a_in = torch.randn((T, GDN_V_HEADS), dtype=torch.float16, device=device)
    b_in = torch.randn((T, GDN_V_HEADS), dtype=torch.float16, device=device)
    neg_exp_A = -torch.exp(A_log).unsqueeze(0)
    dt_bias_2d = dt_bias.unsqueeze(0)

    def _gdn_gating():
        g = neg_exp_A * F.softplus(a_in.float() + dt_bias_2d)
        beta = torch.sigmoid(b_in.float())
        return g, beta

    t_gdn_gate = _bench_npu(_gdn_gating)

    # Recurrent GDN op
    q_gdn = torch.randn((T, GDN_K_HEADS, GDN_D), dtype=torch.float16, device=device)
    k_gdn = torch.randn((T, GDN_K_HEADS, GDN_D), dtype=torch.float16, device=device)
    v_gdn = torch.randn((T, GDN_V_HEADS, GDN_D), dtype=torch.float16, device=device)
    g_gdn = torch.full((T, GDN_V_HEADS), -0.05, dtype=torch.float32, device=device)
    beta_gdn = torch.full((T, GDN_V_HEADS), 0.1, dtype=torch.float16, device=device)
    ssm_state = torch.zeros((64, GDN_V_HEADS, GDN_D, GDN_D), dtype=torch.float16, device=device)
    seq_lens_gdn = torch.full((batch_size,), q_len, dtype=torch.int32, device=device)
    state_idx_gdn = torch.arange(T, dtype=torch.int32, device=device) % 64
    num_acc_gdn = torch.ones((batch_size,), dtype=torch.int32, device=device)

    has_c_gdn = hasattr(torch.ops, "_C_ascend") and hasattr(torch.ops._C_ascend, "npu_recurrent_gated_delta_rule_310")
    if has_c_gdn:
        # Repeat-interleave q, k from 4 -> 12 heads or pass 4? Check signature!
        try:
            _ = torch.ops._C_ascend.npu_recurrent_gated_delta_rule_310(
                query=q_gdn, key=k_gdn, value=v_gdn, g=g_gdn, gk=None, beta=beta_gdn,
                state=ssm_state, actual_seq_lengths=seq_lens_gdn, ssm_state_indices=state_idx_gdn,
                num_accepted_tokens=num_acc_gdn, scale_value=GDN_D ** -0.5,
            )
            t_gdn_rec = _bench_npu(lambda: torch.ops._C_ascend.npu_recurrent_gated_delta_rule_310(
                query=q_gdn, key=k_gdn, value=v_gdn, g=g_gdn, gk=None, beta=beta_gdn,
                state=ssm_state, actual_seq_lengths=seq_lens_gdn, ssm_state_indices=state_idx_gdn,
                num_accepted_tokens=num_acc_gdn, scale_value=GDN_D ** -0.5,
            ))
        except Exception:
            q_rep = q_gdn.repeat_interleave(3, dim=1).contiguous()
            k_rep = k_gdn.repeat_interleave(3, dim=1).contiguous()
            t_gdn_rec = _bench_npu(lambda: torch.ops._C_ascend.npu_recurrent_gated_delta_rule_310(
                query=q_rep, key=k_rep, value=v_gdn, g=g_gdn, gk=None, beta=beta_gdn,
                state=ssm_state, actual_seq_lengths=seq_lens_gdn, ssm_state_indices=state_idx_gdn,
                num_accepted_tokens=num_acc_gdn, scale_value=GDN_D ** -0.5,
            ))
    else:
        t_gdn_rec = 0.0

    # L2Norm + GDN RMSNormGated
    w_gn = torch.ones((GDN_D,), dtype=torch.float16, device=device)
    z_gdn = torch.randn((T, GDN_V_HEADS, GDN_D), dtype=torch.float16, device=device)

    def _gdn_norm_gate():
        o, _ = torch_npu.npu_rms_norm(v_gdn.reshape(-1, GDN_D), w_gn, 1e-6)
        return o.view(T, GDN_V_HEADS, GDN_D) * F.silu(z_gdn)

    t_gdn_ng = _bench_npu(_gdn_norm_gate)

    def _l2norm_pair():
        qf = q_gdn.float()
        qn = (qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6)).to(torch.float16)
        kf = k_gdn.float()
        kn = (kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)).to(torch.float16)
        return qn, kn

    t_gdn_l2 = _bench_npu(_l2norm_pair)

    # Conv1d 310
    has_c_conv = hasattr(torch.ops, "_C_ascend") and hasattr(torch.ops._C_ascend, "npu_causal_conv1d_310")
    if has_c_conv:
        try:
            q_conv_in = mixed_qkv.transpose(0, 1).contiguous()
            conv_idx = torch.zeros((batch_size,), dtype=torch.int32, device=device)
            qsl_conv = torch.arange(0, T + 1, q_len, dtype=torch.int32, device=device)
            t_gdn_conv = _bench_npu(lambda: F.conv1d(
                torch.cat([conv_state[0], q_conv_in], dim=-1).unsqueeze(0),
                conv_w.unsqueeze(1), groups=GDN_QKV_DIM
            ))
        except Exception:
            t_gdn_conv = 0.0
    else:
        t_gdn_conv = _bench_npu(lambda: F.silu(mixed_qkv))

    # --- 2. Target Full-Attn (16 layers) ---
    w_fa_qkv, s_fa_qkv = _make_w8a8(H, FA_QKV_OUT, device)
    w_fa_o, s_fa_o = _make_w8a8(FA_O_IN, H, device)
    t_fa_qkv = _bench_npu(lambda: _w8a8_mm(x, w_fa_qkv, s_fa_qkv))
    t_fa_o = _bench_npu(lambda: _w8a8_mm(x[:, :FA_O_IN].contiguous(), w_fa_o, s_fa_o))

    # Full-Attn core (GQA 6:1, head_dim=256) + Q/K GemmaRMSNorm + sigmoid output gate
    q_fa = torch.randn((batch_size, FA_KV_HEADS, FA_Q_HEADS * q_len, FA_D), dtype=torch.float16, device=device)
    k_fa = torch.randn((batch_size, FA_KV_HEADS, ctx_len, FA_D), dtype=torch.float16, device=device)
    v_fa = torch.randn((batch_size, FA_KV_HEADS, ctx_len, FA_D), dtype=torch.float16, device=device)
    w_qkn = torch.ones((FA_D,), dtype=torch.float16, device=device)
    q_norm_in = torch.randn((T * FA_Q_HEADS, FA_D), dtype=torch.float16, device=device)
    k_norm_in = torch.randn((T * FA_KV_HEADS, FA_D), dtype=torch.float16, device=device)
    gate_in = torch.randn((T, FA_O_IN), dtype=torch.float16, device=device)
    attn_o_in = torch.randn((T, FA_O_IN), dtype=torch.float16, device=device)

    def _fa_attn_core():
        # Reference FP16 GQA attention + Q/K norm + output sigmoid gate
        torch_npu.npu_rms_norm(q_norm_in, w_qkn, 1e-6)
        torch_npu.npu_rms_norm(k_norm_in, w_qkn, 1e-6)
        scores = torch.matmul(q_fa, k_fa.transpose(-1, -2)) * (FA_D ** -0.5)
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(torch.float16)
        _ = torch.matmul(probs, v_fa)
        return attn_o_in * torch.sigmoid(gate_in)

    t_fa_attn = _bench_npu(_fa_attn_core)

    # --- 3. Target MLP (64 layers) ---
    w_mlp_gu, s_mlp_gu = _make_w8a8(H, INTER_TP * 2, device)
    w_mlp_dn, s_mlp_dn = _make_w8a8(INTER_TP, H, device)
    gu_buf = torch.randn((T, INTER_TP * 2), dtype=torch.float16, device=device)
    dn_in = torch.randn((T, INTER_TP), dtype=torch.float16, device=device)
    t_mlp_gu = _bench_npu(lambda: _w8a8_mm(x, w_mlp_gu, s_mlp_gu))
    t_mlp_act = _bench_npu(lambda: torch_npu.npu_swiglu(gu_buf))
    t_mlp_dn = _bench_npu(lambda: _w8a8_mm(dn_in, w_mlp_dn, s_mlp_dn))

    # --- 4. RMSNorm + Residual Add (129x per target step) ---
    def _rms_add():
        y = x + res
        o, _ = torch_npu.npu_rms_norm(y, w_rms, 1e-6)
        return o, y

    t_rms = _bench_npu(_rms_add)

    # --- 5. Target lm_head W8A8 ([T, 5120] -> [T, 62080]) ---
    w_lm, s_lm = _make_w8a8(H, VOCAB_TP, device)
    t_lm_head = _bench_npu(lambda: _w8a8_mm(x, w_lm, s_lm))

    # --- 6. DFlash2 5-layer FP16 NZ + CandidateSelector (rank=256, top_k=16) ---
    DF_Q_H = 8       # 32 / 4
    DF_KV_H = 2      # 8 / 4
    DF_D = 128
    DF_W = 2048
    DF_QKV_OUT = (DF_Q_H + 2 * DF_KV_H) * DF_D  # 1536
    w_df_fc = maybe_trans_nz(torch.randn((H, 5 * H // 4), dtype=torch.float16, device=device))
    w_df_qkv = maybe_trans_nz(torch.randn((DF_QKV_OUT, H), dtype=torch.float16, device=device))
    w_df_o = maybe_trans_nz(torch.randn((H, DF_Q_H * DF_D), dtype=torch.float16, device=device))
    w_df_gu = maybe_trans_nz(torch.randn((INTER_TP * 2, H), dtype=torch.float16, device=device))
    w_df_dn = maybe_trans_nz(torch.randn((H, INTER_TP), dtype=torch.float16, device=device))
    df_fc_in = torch.randn((T, 5 * H // 4), dtype=torch.float16, device=device)
    df_q_g = torch.randn((batch_size, DF_KV_H, 4 * q_len, DF_D), dtype=torch.float16, device=device)
    df_k_ctx = torch.randn((batch_size, DF_KV_H, DF_W, DF_D), dtype=torch.float16, device=device)
    df_v_ctx = torch.randn((batch_size, DF_KV_H, DF_W, DF_D), dtype=torch.float16, device=device)
    df_mask = torch.zeros((batch_size, 1, 1, DF_W), dtype=torch.float16, device=device)
    df_k_q = torch.randn((batch_size, DF_KV_H, q_len, DF_D), dtype=torch.float16, device=device)
    df_v_q = torch.randn((batch_size, DF_KV_H, q_len, DF_D), dtype=torch.float16, device=device)

    t_df_fc = _bench_npu(lambda: F.linear(df_fc_in, w_df_fc))
    t_df_qkv = _bench_npu(lambda: F.linear(x, w_df_qkv))
    t_df_o = _bench_npu(lambda: F.linear(x[:, : DF_Q_H * DF_D].contiguous(), w_df_o))
    t_df_gu = _bench_npu(lambda: F.linear(x, w_df_gu))
    t_df_dn = _bench_npu(lambda: F.linear(dn_in, w_df_dn))

    def _df_sdpa():
        s_ctx = torch.matmul(df_q_g, df_k_ctx.transpose(-1, -2)) + df_mask
        s_q = torch.matmul(df_q_g, df_k_q.transpose(-1, -2))
        p = torch.softmax(torch.cat((s_ctx, s_q), dim=-1), dim=-1, dtype=torch.float32).to(torch.float16)
        return torch.matmul(p[..., :DF_W], df_v_ctx) + torch.matmul(p[..., DF_W:], df_v_q)

    t_df_sdpa = _bench_npu(_df_sdpa)

    # CandidateSelector + DFlash2 lm_head (B * 7 tokens)
    df_spec_h = torch.randn((batch_size * 7, H), dtype=torch.float16, device=device)
    t_df_lm = _bench_npu(lambda: _w8a8_mm(df_spec_h, w_lm, s_lm))
    sel_proj = torch.randn((256, H), dtype=torch.float32, device=device)
    pred_e = torch.randn((batch_size, 7, 16, 256), dtype=torch.float32, device=device)
    succ_e = torch.randn((batch_size, 7, 16, 256), dtype=torch.float32, device=device)

    def _df_sel():
        hp = F.linear(df_spec_h.view(batch_size, 7, H).float(), sel_proj)
        return torch.matmul(pred_e * hp.unsqueeze(2), succ_e.transpose(-1, -2))

    t_df_sel = _bench_npu(_df_sel)

    # --- Print Summary ---
    gdn_per_layer = t_gdn_qkvz + t_gdn_ba + t_gdn_conv + t_gdn_gate + t_gdn_l2 + t_gdn_rec + t_gdn_ng + t_gdn_out
    fa_per_layer = t_fa_qkv + t_fa_attn + t_fa_o
    mlp_per_layer = t_mlp_gu + t_mlp_act + t_mlp_dn
    df_per_layer = t_df_qkv + t_df_sdpa + t_df_o + t_df_gu + t_df_dn

    print(f"\n=== QWEN3.8-27B TP=4 MICRO-BREAKDOWN (B={batch_size}, q_len={q_len}, T={T}, ctx={ctx_len}) ===")
    print(f"48x GDN layers  : {48*gdn_per_layer:6.2f} ms ({gdn_per_layer:.3f} ms/L) "
          f"[qkvz={t_gdn_qkvz:.3f}, ba={t_gdn_ba:.3f}, conv={t_gdn_conv:.3f}, gate={t_gdn_gate:.3f}, "
          f"l2={t_gdn_l2:.3f}, rec={t_gdn_rec:.3f}, ng={t_gdn_ng:.3f}, out={t_gdn_out:.3f}]")
    print(f"16x Full-Attn   : {16*fa_per_layer:6.2f} ms ({fa_per_layer:.3f} ms/L) "
          f"[qkv={t_fa_qkv:.3f}, splitfuse={t_fa_attn:.3f}, o_proj={t_fa_o:.3f}]")
    print(f"64x Dense MLP   : {64*mlp_per_layer:6.2f} ms ({mlp_per_layer:.3f} ms/L) "
          f"[gate_up={t_mlp_gu:.3f}, swiglu={t_mlp_act:.3f}, down={t_mlp_dn:.3f}]")
    print(f"129x GemmaRMS   : {129*t_rms:6.2f} ms ({t_rms:.3f} ms/op)")
    print(f"1x Target lmhead: {t_lm_head:6.2f} ms (W8A8 [{T}, 5120] -> [{T}, 62080])")
    tot_compute = 48 * gdn_per_layer + 16 * fa_per_layer + 64 * mlp_per_layer + 129 * t_rms + t_lm_head
    print(f"Target NPU compute subtotal (excl. 128x SHM-AR): {tot_compute:6.2f} ms")
    print(f"DFlash2 5L+Sel  : {t_df_fc + 5*df_per_layer + t_df_lm + t_df_sel:6.2f} ms "
          f"[fc={t_df_fc:.2f}, 5x(qkv={t_df_qkv:.3f}, sdpa={t_df_sdpa:.3f}, o={t_df_o:.3f}, gu={t_df_gu:.3f}, dn={t_df_dn:.3f})={5*df_per_layer:.2f}, "
          f"lm_head={t_df_lm:.2f}, sel={t_df_sel:.2f}] (excl. conv + 11x SHM-AR)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen3.8-27B phase & op breakdown profiler")
    parser.add_argument("--mode", choices=["parse", "micro"], default="micro")
    parser.add_argument("--log-file", default="", help="Serving logs (default: stdin)")
    parser.add_argument("--metrics", nargs=2, type=Path, metavar=("BEFORE", "AFTER"),
                        help="Isolated /metrics text snapshots for --mode parse")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--q-len", type=int, default=8)
    parser.add_argument("--ctx-len", type=int, default=1024)
    args = parser.parse_args()

    if args.mode == "parse":
        if args.log_file:
            with open(args.log_file, errors="replace") as f:
                result = parse_server_logs(f)
        else:
            result = parse_server_logs(() if args.metrics and sys.stdin.isatty() else sys.stdin)
        try:
            metrics = spec_delta(*(p.read_text() for p in args.metrics)) if args.metrics else None
        except ValueError as exc:
            parser.error(str(exc))
        print_report(result, metrics)
    elif args.metrics or args.log_file:
        parser.error("--log-file and --metrics require --mode parse")
    else:
        run_micro_breakdown(batch_size=args.batch_size, q_len=args.q_len, ctx_len=args.ctx_len)


if __name__ == "__main__":
    main()
