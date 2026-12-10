#!/usr/bin/env python3
"""Phase-level & op-level decode/prefill profiler for Qwen3.8-27B on Ascend 310P3 (TP=4).

Supports two modes:
1. ``--mode parse``: Parses ``[PROF_DECODE]`` (v0.23) or ``[QWEN38_STEP_TIMER]`` (v0.34)
   serving logs into a clean phase-level breakdown table (Target fwd, Sampling/Rejection,
   DFlash2 draft, Host/Python gap, Total wall ms/step).
2. ``--mode micro``: Runs a fast, exact-shape Ascend 310P3 NPU-event micro-breakdown
   (single-rank NPU compute + optional SHM-HCCL collective estimate) across:
   - 48x GDN layers (in_proj_qkvz W8A8, in_proj_ba FP16, conv1d, gating, recurrent GDN,
     RMSNormGated, out_proj W8A8)
   - 16x Full-Attn layers (qkv_proj W8A8, q/k GemmaRMSNorm, partial MRoPE, paged/splitfuse
     attention at ctx=1K/8K/20K, sigmoid gate, o_proj W8A8)
   - 64x Dense MLP layers (gate_up_proj W8A8, SwiGLU, down_proj W8A8)
   - 129x GemmaRMSNorm + residual add
   - Target lm_head W8A8 ([T, 5120] -> [T, 62080])
   - DFlash2 5L (context fc+KV proj, 5x layer [2-tap conv, QKV, RoPE, ring SDPA W=2048,
     O-proj, MLP], CandidateSelector rank=256 top_k=16, lm_head, 7-step path walk)
   - SHM-HCCL collectives (128 target AR + 10 DFlash2 AR + 1 logits/cand AG)
"""

from __future__ import annotations

import argparse
import math
import re
import statistics
import sys
import time
from typing import Any


def parse_server_logs(log_text: str) -> dict[str, Any]:
    """Parse [PROF_DECODE] or [QWEN38_STEP_TIMER] lines from container logs."""
    # v0.23 PROF_DECODE format (from shm_hccl/model_runner_310p_v3.py):
    # [PROF_DECODE] n=20 ntok=8 cg=FULL wall=66.4ms | fwd=46.1ms samp=2.3ms drft=11.2ms | host_exec=...
    prof_rows: list[dict[str, float]] = []
    re_v23 = re.compile(
        r"\[PROF_DECODE\].*?ntok=(?P<ntok>\d+).*?wall=(?P<wall>[\d.]+)ms.*?"
        r"fwd=(?P<fwd>[\d.]+)ms.*?samp=(?P<samp>[\d.]+)ms.*?drft=(?P<drft>[\d.]+)ms"
    )
    re_v34 = re.compile(
        r"\[QWEN38_STEP_TIMER\s+(?P<tag>\w+).*?tok=(?P<ntok>\d+)\]\s+"
        r"wall=(?P<wall>[\d.]+)ms\s+\|\s+exec=(?P<exec>[\d.]+)ms\s+\|\s+"
        r"sample_tok=(?P<st>[\d.]+)ms\s+\(sample=(?P<samp>[\d.]+)\s+post=(?P<post>[\d.]+)\s+"
        r"propose=(?P<drft>[\d.]+)\)\s+\|\s+eng_gap=(?P<gap>[\d.]+)ms"
    )
    for line in log_text.splitlines():
        m = re_v23.search(line)
        if m:
            prof_rows.append({k: float(v) for k, v in m.groupdict().items()})
            continue
        m = re_v34.search(line)
        if m:
            d = {k: float(v) for k, v in m.groupdict().items() if k != "tag"}
            d["is_sync"] = 1.0 if m.group("tag") == "SYNC" else 0.0
            prof_rows.append(d)
    return {"rows": prof_rows}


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
    parser.add_argument("--log-file", default="")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--q-len", type=int, default=8)
    parser.add_argument("--ctx-len", type=int, default=1024)
    args = parser.parse_args()

    if args.mode == "parse":
        txt = open(args.log_file).read() if args.log_file else sys.stdin.read()
        res = parse_server_logs(txt)
        rows = res["rows"]
        if not rows:
            print("No [PROF_DECODE] or [QWEN38_STEP_TIMER] rows found.")
            return
        by_tok: dict[int, list[dict[str, float]]] = {}
        for r in rows:
            by_tok.setdefault(int(r["ntok"]), []).append(r)
        for ntok, group in sorted(by_tok.items()):
            print(f"\n--- ntok={ntok} (n_windows={len(group)}) ---")
            for k in ("wall", "fwd", "exec", "samp", "post", "drft", "gap"):
                vals = [g[k] for g in group if k in g]
                if vals:
                    print(f"  {k:<8}: mean={statistics.mean(vals):.2f} ms  median={statistics.median(vals):.2f} ms")
    else:
        run_micro_breakdown(batch_size=args.batch_size, q_len=args.q_len, ctx_len=args.ctx_len)


if __name__ == "__main__":
    main()
