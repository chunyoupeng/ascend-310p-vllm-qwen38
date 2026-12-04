# SPDX-License-Identifier: Apache-2.0
"""Unit and ACLGraph replay tests for Ascend 310P3 HC & PLE Triton-free ops.

Run on ljsan2 /dev/davinci0:
    python3 qwen4/tests/test_hc_ple_310p.py
"""

from __future__ import annotations

import os
import sys
import time

import torch
import torch.nn.functional as F

# Allow running directly from repo root or tests dir
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    import torch_npu

    torch_npu.npu.set_compile_mode(jit_compile=False)
    DEVICE = torch.device("npu:0")
    HAS_NPU = True
except ImportError:
    DEVICE = torch.device("cpu")
    HAS_NPU = False

from qwen4.patches.hc_310p import (
    combine_final,
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
    install_hc_310p_patches,
    is_hc_ascendc_active,
)
from qwen4.patches.ple_310p import (
    NULL_BLOCK_ID,
    PLE_GROUP_SIZE,
    HostPleLookup310P,
    install_ple_310p_patches,
    ple_conv,
    ple_conv_decode,
    ple_conv_prefill,
    ple_conv_spec,
    ple_gate,
    ple_ngram_ids,
)


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().cpu().float().reshape(-1)
    bf = b.detach().cpu().float().reshape(-1)
    if af.numel() == 0:
        return 1.0
    if torch.all(af == 0) and torch.all(bf == 0):
        return 1.0
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def assert_close_cos(got: torch.Tensor, ref: torch.Tensor, name: str, min_cos: float = 0.9999) -> None:
    got_cpu = got.detach().cpu()
    ref_cpu = ref.detach().cpu()
    assert torch.isfinite(got_cpu).all(), f"{name}: output contains NaN/Inf!"
    cos = cosine_sim(got_cpu, ref_cpu)
    max_diff = float((got_cpu.float() - ref_cpu.float()).abs().max().item()) if got_cpu.numel() else 0.0
    assert cos >= min_cos, f"{name}: cos={cos:.6f} < {min_cos} (max_diff={max_diff:.6f})"
    print(f"  [PASS] {name}: cos={cos:.6f}, max_abs_diff={max_diff:.5f}")


# ---------------------------------------------------------------------------
# Reference FP32 CPU implementations
# ---------------------------------------------------------------------------
def ref_grouped_gemma_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float, num_groups: int) -> torch.Tensor:
    g = x.float().unflatten(-1, (num_groups, x.shape[-1] // num_groups))
    inv_rms = torch.rsqrt(g.square().mean(dim=-1, keepdim=True) + eps)
    aff = w.float().reshape(1, 1, -1) if w.numel() == g.shape[-1] else w.float().reshape(1, num_groups, -1)
    return (g * inv_rms * (1.0 + aff)).flatten(-2)


def ref_ple_ngram_ids_scalar(
    input_ids: torch.Tensor,
    qsl: torch.Tensor,
    ctx: torch.Tensor,
    mult: torch.Tensor,
    sizes: torch.Tensor,
    offsets: torch.Tensor,
    eos_token_id: int,
    heads_per_ngram: int,
) -> torch.Tensor:
    ids_l = input_ids.cpu().tolist()
    qsl_l = qsl.cpu().tolist()
    ctx_l = ctx.cpu().tolist()
    mult_l = mult.cpu().tolist()
    sizes_l = sizes.cpu().tolist()
    offsets_l = offsets.cpu().tolist()

    T = len(ids_l)
    R = len(qsl_l) - 1
    ctx_len = len(ctx_l[0])
    H = ctx_len * heads_per_ngram
    out = torch.zeros((T, H), dtype=torch.int64)

    def i64(v: int) -> int:
        v &= (1 << 64) - 1
        return v - (1 << 64) if v >= (1 << 63) else v

    for t in range(T):
        # Find request r
        r = R - 1
        for cand in range(R):
            if t < qsl_l[cand + 1]:
                r = cand
                break
        q_start = qsl_l[r]
        chunk_pos = t - q_start
        cur = i64(ids_l[t] * mult_l[0])
        mixed = [cur] * H
        crossed = False
        for shift in range(1, ctx_len + 1):
            if chunk_pos >= shift:
                cand_tok = ids_l[t - shift]
            else:
                cand_tok = ctx_l[r][ctx_len - shift + chunk_pos]
            if crossed:
                cand_tok = eos_token_id
            if cand_tok == eos_token_id:
                crossed = True
            term = i64(cand_tok * mult_l[shift])
            for g in range((shift - 1) * heads_per_ngram, H):
                mixed[g] = i64(mixed[g] ^ term)
        for g in range(H):
            rem = mixed[g] % sizes_l[g]
            if rem < 0:
                rem += sizes_l[g]
            out[t, g] = rem + offsets_l[g]
    return out


def ref_ple_gate(
    key: torch.Tensor,
    value: torch.Tensor,
    hidden: torch.Tensor,
    nk: torch.Tensor,
    nq: torch.Tensor,
    ncw: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    T, H = value.shape
    HC = hidden.shape[-1] // H
    k_n = ref_grouped_gemma_rmsnorm(key, nk, eps, HC).unflatten(-1, (HC, H))
    q_n = ref_grouped_gemma_rmsnorm(hidden, nq, eps, HC).unflatten(-1, (HC, H))
    d = (k_n * q_n).sum(dim=-1, keepdim=True) / (H**0.5)
    g = torch.sigmoid(torch.sign(d) * torch.sqrt(d.abs().clamp(min=1e-6)))
    gated = (g * value.float().unsqueeze(1)).flatten(-2)
    normed = ref_grouped_gemma_rmsnorm(gated.to(hidden.dtype), ncw, eps, HC)
    return gated, normed


def ref_ple_conv_scalar(
    inputs: torch.Tensor,
    residual: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weights: torch.Tensor,
    state_indices: torch.Tensor,
    outer_residual: torch.Tensor | None,
    *,
    mode: str,
    dilation: int,
    query_start_loc: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    has_initial_states: torch.Tensor | None = None,
    spec_query_len: int = 1,
    token_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact scalar reference matching vllm_ascend/ops/triton_ple.py line by line."""
    x = inputs.cpu().float()
    res = residual.cpu().clone()
    st = conv_state.cpu().clone()
    st_old = conv_state.cpu().float()
    w = conv_weights.cpu().float()  # [C, K]
    sids = state_indices.cpu().tolist()
    outer = outer_residual.cpu() if outer_residual is not None else None
    tok_map = token_indices.cpu().tolist() if token_indices is not None else None
    qsl = query_start_loc.cpu().tolist() if query_start_loc is not None else None
    has_init_l = has_initial_states.cpu().tolist() if has_initial_states is not None else None
    num_acc_l = num_accepted_tokens.cpu().tolist() if num_accepted_tokens is not None else None

    T = len(tok_map) if tok_map is not None else x.shape[0]
    C = x.shape[1]
    K = w.shape[1]
    state_len = (K - 1) * dilation
    state_width = state_len + (spec_query_len - 1 if mode == "spec" else 0)
    num_reqs = T if mode == "decode" else len(sids)

    for t in range(T):
        out_t = tok_map[t] if tok_map is not None else t
        if mode == "decode":
            r = t
            q_start = t
            j = 0
            slot_off = 0
            in_range = True
        else:
            assert qsl is not None
            r = num_reqs - 1
            for cand in range(num_reqs):
                if t < qsl[cand + 1]:
                    r = cand
                    break
            q_start = qsl[r]
            j = t - q_start
            in_range = t < qsl[num_reqs]
            slot_off = min(max(num_acc_l[r] - 1, 0), spec_query_len - 1) if mode == "spec" else 0

        sid = sids[r]
        state_ok = sid != NULL_BLOCK_ID
        has_init = bool(has_init_l[r]) if (has_init_l is not None and state_ok) else state_ok
        if mode == "spec":
            read_state = state_ok
            out_ok = in_range
        else:
            read_state = state_ok and has_init
            out_ok = in_range and state_ok

        acc = torch.zeros(C, dtype=torch.float32)
        for k in range(K):
            h = j + dilation * k
            if h < state_len:
                tap = st_old[sid, h + slot_off] if read_state else torch.zeros(C)
            else:
                in_idx = q_start + h - state_len
                if out_ok and 0 <= in_idx < T:
                    phys = tok_map[in_idx] if tok_map is not None else in_idx
                    tap = x[phys]
                else:
                    tap = torch.zeros(C)
            acc += w[:, k] * tap

        conv_val = acc.to(res.dtype).float()
        y = F.silu(conv_val).to(res.dtype)
        conv_out = y if out_ok else torch.zeros(C, dtype=res.dtype)
        if outer is not None:
            ple_out = (res[out_t] + conv_out).to(res.dtype)
            ple_out = (outer[out_t].float() + ple_out.float()).to(res.dtype)
        else:
            ple_out = conv_out
        res[out_t] = ple_out

    # State writeback
    if mode == "decode":
        for t in range(T):
            sid = sids[t]
            if sid == NULL_BLOCK_ID:
                continue
            has_init = bool(has_init_l[t]) if has_init_l is not None else True
            out_t = tok_map[t] if tok_map is not None else t
            for i in range(state_len):
                if i < state_len - 1:
                    st[sid, i] = st_old[sid, i + 1].to(st.dtype) if has_init else torch.zeros(C, dtype=st.dtype)
                else:
                    st[sid, i] = inputs.cpu()[out_t].to(st.dtype)
    else:
        assert qsl is not None
        for r in range(num_reqs):
            sid = sids[r]
            if sid == NULL_BLOCK_ID:
                continue
            q_start, q_end = qsl[r], qsl[r + 1]
            qlen = q_end - q_start
            if mode == "prefill" and qlen <= 0:
                continue
            slot_off = min(max(num_acc_l[r] - 1, 0), spec_query_len - 1) if mode == "spec" else 0
            shift = 1 if mode == "spec" else qlen
            has_init = bool(has_init_l[r]) if (mode == "prefill" and has_init_l is not None) else True
            write_w = state_width if mode == "spec" else state_len
            for i in range(write_w):
                if mode == "spec" and i >= state_len + qlen - 1:
                    continue
                m = shift + i
                if m < state_len:
                    val = st_old[sid, slot_off + m].to(st.dtype) if has_init else torch.zeros(C, dtype=st.dtype)
                else:
                    in_idx = q_start + m - state_len
                    phys = tok_map[in_idx] if tok_map is not None else in_idx
                    val = inputs.cpu()[phys].to(st.dtype)
                st[sid, i] = val

    return res, st


# ---------------------------------------------------------------------------
# Test Suites
# ---------------------------------------------------------------------------
def test_hc_ops() -> None:
    print("\n=== 1. Hyper-Connection (hc_310p.py) Tests ===")
    torch.manual_seed(42)
    hc_count, H, lowrank, pad, eps = 4, 2048, 256, 12, 1e-6
    D = hc_count * H  # 8192

    ascendc_on = HAS_NPU and is_hc_ascendc_active()
    print(f"  HC Ascend C++ kernel active: {ascendc_on}")
    strict_cos = 0.99999 if ascendc_on else 0.9999

    # Test per-branch and shared weights, plus FP16 overflow stress (|x| ~ 300)
    for M in (0, 1, 4, 8, 64):
        x_cpu = torch.randn(M, D, dtype=torch.float16) * (300.0 if M == 8 else 2.0)
        w_branch = torch.randn(D, dtype=torch.float16) * 0.2
        w_shared = torch.randn(H, dtype=torch.float16) * 0.2

        got_b = grouped_gemma_rmsnorm(x_cpu.to(DEVICE), w_branch.to(DEVICE), eps, hc_count)
        ref_b = ref_grouped_gemma_rmsnorm(x_cpu, w_branch, eps, hc_count)
        assert_close_cos(got_b, ref_b, f"grouped_gemma_rmsnorm(branch, M={M})", min_cos=strict_cos)

        got_s = grouped_gemma_rmsnorm(x_cpu.to(DEVICE), w_shared.to(DEVICE), eps, hc_count)
        ref_s = ref_grouped_gemma_rmsnorm(x_cpu, w_shared, eps, hc_count)
        assert_close_cos(got_s, ref_s, f"grouped_gemma_rmsnorm(shared, M={M})", min_cos=strict_cos)

    # hc_silu (contiguous + strided from split([256, 4, 12]))
    lr_cpu = torch.randn(32, lowrank, dtype=torch.float16) * 5.0
    got_silu = hc_silu(lr_cpu.to(DEVICE), hc_count)
    ref_silu = F.silu(lr_cpu.float() / hc_count)
    assert_close_cos(got_silu, ref_silu, "hc_silu(contiguous)", min_cos=strict_cos)

    di_cpu = torch.randn(32, lowrank + hc_count + pad, dtype=torch.float16) * 5.0
    lr_strided, inj_strided, _ = di_cpu.to(DEVICE).split([lowrank, hc_count, pad], dim=-1)
    got_silu_strided = hc_silu(lr_strided, hc_count)
    ref_silu_strided = F.silu(di_cpu[:, :lowrank].float() / hc_count)
    assert_close_cos(got_silu_strided, ref_silu_strided, "hc_silu(strided 272)", min_cos=strict_cos)

    # hc_gate_mix
    x_cpu = torch.randn(32, D, dtype=torch.float16) * 3.0
    gate_cpu = torch.randn(32, D, dtype=torch.float16) * 3.0
    got_mix = hc_gate_mix(x_cpu.to(DEVICE), gate_cpu.to(DEVICE), hc_count)
    ref_mix = (x_cpu.float().unflatten(-1, (hc_count, H)) * torch.sigmoid(gate_cpu.float().unflatten(-1, (hc_count, H)))).mean(dim=-2)
    assert_close_cos(got_mix, ref_mix, "hc_gate_mix", min_cos=strict_cos)

    # hc_combine (with contiguous logits, strided logits, and None)
    blk_cpu = torch.randn(32, H, dtype=torch.float16) * 2.0
    inj_logits = torch.randn(32, hc_count, dtype=torch.float16) * 4.0
    got_comb = hc_combine(x_cpu.to(DEVICE), blk_cpu.to(DEVICE), inj_logits.to(DEVICE), hc_count)
    ref_comb = (
        x_cpu.float().unflatten(-1, (hc_count, H))
        + blk_cpu.float().unsqueeze(-2) * (2.0 * torch.sigmoid(inj_logits.float() / hc_count)).unsqueeze(-1)
    ).flatten(-2)
    assert_close_cos(got_comb, ref_comb, "hc_combine(with_logits)", min_cos=strict_cos)

    got_comb_s = hc_combine(x_cpu.to(DEVICE), blk_cpu.to(DEVICE), inj_strided, hc_count)
    ref_comb_s = (
        x_cpu.float().unflatten(-1, (hc_count, H))
        + blk_cpu.float().unsqueeze(-2) * (2.0 * torch.sigmoid(di_cpu[:, lowrank : lowrank + hc_count].float() / hc_count)).unsqueeze(-1)
    ).flatten(-2)
    assert_close_cos(got_comb_s, ref_comb_s, "hc_combine(strided_logits)", min_cos=strict_cos)

    got_comb_none = hc_combine(x_cpu.to(DEVICE), blk_cpu.to(DEVICE), None, hc_count)
    ref_comb_none = (x_cpu.float().unflatten(-1, (hc_count, H)) + blk_cpu.float().unsqueeze(-2)).flatten(-2)
    assert_close_cos(got_comb_none, ref_comb_none, "hc_combine(None)", min_cos=strict_cos)

    # combine_final
    inj_final = 2.0 * torch.sigmoid(inj_logits.float() / hc_count).to(torch.float16)
    got_final = combine_final(x_cpu.to(DEVICE), blk_cpu.to(DEVICE), inj_final.to(DEVICE), hc_count)
    assert_close_cos(got_final, ref_comb, "combine_final", min_cos=strict_cos)

    # hc_combine_norm (contiguous + strided logits + fallback toggle QWEN4_HC_ASCENDC=0)
    w_branch = torch.randn(D, dtype=torch.float16) * 0.2
    got_c, got_n = hc_combine_norm(x_cpu.to(DEVICE), blk_cpu.to(DEVICE), inj_strided, w_branch.to(DEVICE), eps, hc_count)
    ref_n_s = ref_grouped_gemma_rmsnorm(ref_comb_s.to(torch.float16), w_branch, eps, hc_count)
    assert_close_cos(got_c, ref_comb_s, "hc_combine_norm.combined(strided)", min_cos=strict_cos)
    assert_close_cos(got_n, ref_n_s, "hc_combine_norm.normalized(strided)", min_cos=strict_cos)

    if ascendc_on:
        prev_env = os.environ.get("QWEN4_HC_ASCENDC")
        try:
            os.environ["QWEN4_HC_ASCENDC"] = "0"
            assert not is_hc_ascendc_active(), "QWEN4_HC_ASCENDC=0 did not disable AscendC!"
            fb_c, fb_n = hc_combine_norm(x_cpu.to(DEVICE), blk_cpu.to(DEVICE), inj_logits.to(DEVICE), w_branch.to(DEVICE), eps, hc_count)
            ref_n = ref_grouped_gemma_rmsnorm(ref_comb.to(torch.float16), w_branch, eps, hc_count)
            assert_close_cos(fb_c, ref_comb, "hc_combine_norm.fallback(QWEN4_HC_ASCENDC=0)", min_cos=0.9999)
            assert_close_cos(fb_n, ref_n, "hc_combine_norm.fallback_norm(QWEN4_HC_ASCENDC=0)", min_cos=0.9999)
        finally:
            if prev_env is None:
                os.environ.pop("QWEN4_HC_ASCENDC", None)
            else:
                os.environ["QWEN4_HC_ASCENDC"] = prev_env
        assert is_hc_ascendc_active(), "Restoring QWEN4_HC_ASCENDC failed!"

    # ACLGraph capture & 100x replay of full combine_and_mix sequence for B=1 and B=4
    if HAS_NPU:
        w_down = torch.randn(lowrank + hc_count + pad, D, dtype=torch.float16, device=DEVICE) * 0.02
        w_up = torch.randn(D, lowrank, dtype=torch.float16, device=DEVICE) * 0.02
        w_norm = w_branch.to(DEVICE)

        def hc_step(res, blk, inj):
            hs, xn = hc_combine_norm(res, blk, inj, w_norm, eps, hc_count)
            di = F.linear(xn, w_down)
            lr, new_inj, _ = di.split([lowrank, hc_count, pad], dim=-1)
            lr = hc_silu(lr, hc_count)
            gate = F.linear(lr, w_up)
            mixed = hc_gate_mix(xn, gate, hc_count)
            return hs, mixed, new_inj

        cap_stream = torch.npu.Stream()
        for B in (1, 4):
            s_res = torch.zeros(B, D, dtype=torch.float16, device=DEVICE)
            s_blk = torch.zeros(B, H, dtype=torch.float16, device=DEVICE)
            s_inj = torch.zeros(B, hc_count, dtype=torch.float16, device=DEVICE)
            o_hs = torch.empty(B, D, dtype=torch.float16, device=DEVICE)
            o_mix = torch.empty(B, H, dtype=torch.float16, device=DEVICE)
            o_inj = torch.empty(B, hc_count, dtype=torch.float16, device=DEVICE)

            with torch.npu.stream(cap_stream):
                hs, m, ni = hc_step(s_res, s_blk, s_inj)
                o_hs.copy_(hs)
                o_mix.copy_(m)
                o_inj.copy_(ni)
            torch.npu.synchronize()

            g = torch.npu.NPUGraph()
            with torch.inference_mode():
                with torch.npu.graph(g, stream=cap_stream):
                    hs, m, ni = hc_step(s_res, s_blk, s_inj)
                    o_hs.copy_(hs)
                    o_mix.copy_(m)
                    o_inj.copy_(ni)

            for step in range(100):
                r_in = torch.randn(B, D, dtype=torch.float16, device=DEVICE) * ((step % 5) + 1)
                b_in = torch.randn(B, H, dtype=torch.float16, device=DEVICE)
                i_in = torch.randn(B, hc_count, dtype=torch.float16, device=DEVICE)
                s_res.copy_(r_in)
                s_blk.copy_(b_in)
                s_inj.copy_(i_in)
                g.replay()
                if step in (0, 49, 99):
                    torch.npu.synchronize()
                    e_hs, e_mix, e_inj = hc_step(r_in, b_in, i_in)
                    torch.npu.synchronize()
                    assert torch.equal(o_hs.cpu(), e_hs.cpu()), f"HC graph B={B} step {step} hs mismatch"
                    assert torch.equal(o_mix.cpu(), e_mix.cpu()), f"HC graph B={B} step {step} mix mismatch"
                    assert torch.equal(o_inj.cpu(), e_inj.cpu()), f"HC graph B={B} step {step} inj mismatch"

            torch.npu.synchronize()
            t_hc0 = time.perf_counter()
            for _ in range(80):
                g.replay()
            torch.npu.synchronize()
            hc_80_ms = (time.perf_counter() - t_hc0) * 1000.0
            print(f"  [PASS] HC full combine_and_mix NPUGraph capture & 100x replay bit-exact! (B={B}, 80x warm replays: {hc_80_ms:.2f} ms)")
            del g


def test_ple_ngram_ids_and_gate() -> None:
    print("\n=== 2. PLE N-gram IDs & Gate Tests ===")
    torch.manual_seed(123)
    eos_id = 248044
    heads_per_ngram = 8
    ctx_len = 2  # ngram_size = 3
    ngram_heads = ctx_len * heads_per_ngram  # 16

    # Realistic 64-bit odd multipliers & prime vocab sizes >= 10M
    mult = torch.tensor([1173928471928371, 2948172938471923, 3819283746192837], dtype=torch.int64)
    sizes = torch.tensor([10000019 + 2 * i for i in range(ngram_heads)], dtype=torch.int64)
    offsets = torch.cumsum(torch.cat([torch.zeros(1, dtype=torch.int64), sizes[:-1]]), dim=0)

    # 3 variable-length reqs + graph padding (total real = 10, T = 16)
    qsl = torch.tensor([0, 1, 6, 10], dtype=torch.int32)
    input_ids = torch.randint(0, 248000, (16,), dtype=torch.int32)
    input_ids[3] = eos_id  # EOS inside req 1
    ctx = torch.tensor(
        [
            [eos_id, 42],       # EOS in oldest ctx
            [101, eos_id],      # EOS in newest ctx
            [500, 600],         # No EOS
        ],
        dtype=torch.int32,
    )

    got = ple_ngram_ids(
        input_ids.to(DEVICE),
        qsl.to(DEVICE),
        ctx.to(DEVICE),
        mult.to(DEVICE),
        sizes.to(DEVICE),
        offsets.to(DEVICE),
        eos_id,
        heads_per_ngram,
    )
    ref = ref_ple_ngram_ids_scalar(input_ids, qsl, ctx, mult, sizes, offsets, eos_id, heads_per_ngram)
    assert torch.equal(got.cpu(), ref), f"ple_ngram_ids mismatch!\ngot={got.cpu()[:4,:4]}\nref={ref[:4,:4]}"
    print("  [PASS] ple_ngram_ids: bit-exact match across variable reqs, EOS boundaries, and padding!")

    # ple_gate (standard + large-value stress)
    H, HC, eps = 2048, 4, 1e-6
    for T, scale in ((1, 2.0), (16, 200.0)):
        key = torch.randn(T, HC * H, dtype=torch.float16) * scale
        val = torch.randn(T, H, dtype=torch.float16) * 2.0
        hid = torch.randn(T, HC * H, dtype=torch.float16) * scale
        nk = torch.randn(HC * H, dtype=torch.float16) * 0.2
        nq = torch.randn(HC * H, dtype=torch.float16) * 0.2
        ncw = torch.randn(HC * H, dtype=torch.float16) * 0.2

        got_g, got_n = ple_gate(
            key.to(DEVICE), val.to(DEVICE), hid.to(DEVICE),
            nk.to(DEVICE), nq.to(DEVICE), ncw.to(DEVICE), eps,
        )
        ref_g, ref_n = ref_ple_gate(key, val, hid, nk, nq, ncw, eps)
        assert_close_cos(got_g, ref_g, f"ple_gate.gated(T={T}, scale={scale})")
        assert_close_cos(got_n, ref_n, f"ple_gate.normed(T={T}, scale={scale})")


def test_ple_short_conv() -> None:
    print("\n=== 3. PLE Dilated Short Conv Tests (decode / prefill / spec) ===")
    torch.manual_seed(77)
    C, K, dilation = 8192, 4, 3
    state_len = (K - 1) * dilation  # 9
    slots = 16
    window = 12  # > state_len to test extra MTP window capacity
    w = torch.randn(C, K, dtype=torch.float16) * 0.3

    # 3a. Decode (with NULL_BLOCK_ID padding, mixed has_initial_states, outer_residual, and token_indices)
    for use_outer in (True, False):
        for use_tok_map in (False, True):
            N = 8 if use_tok_map else 4
            T = 4
            x = torch.randn(N, C, dtype=torch.float16)
            res = torch.randn(N, C, dtype=torch.float16)
            outer = torch.randn(N, C, dtype=torch.float16) if use_outer else None
            st = torch.randn(slots, window, C, dtype=torch.float16)
            st[NULL_BLOCK_ID].fill_(7.5)  # sentinel in null slot — must stay untouched!
            sids = torch.tensor([3, NULL_BLOCK_ID, 7, NULL_BLOCK_ID], dtype=torch.int32)
            has_init = torch.tensor([True, False, False, True], dtype=torch.bool)
            tok_map = torch.tensor([6, 1, 4, 2], dtype=torch.int32) if use_tok_map else None

            res_npu = res.clone().to(DEVICE)
            st_npu = st.clone().to(DEVICE)
            ple_conv_decode(
                x.to(DEVICE),
                res_npu,
                st_npu,
                w.to(DEVICE),
                sids.to(DEVICE),
                outer.to(DEVICE) if outer is not None else None,
                dilation=dilation,
                has_initial_states=has_init.to(DEVICE),
                token_indices=tok_map.to(DEVICE) if tok_map is not None else None,
            )
            ref_res, ref_st = ref_ple_conv_scalar(
                x, res, st, w, sids, outer,
                mode="decode", dilation=dilation, has_initial_states=has_init, token_indices=tok_map,
            )
            assert_close_cos(res_npu, ref_res, f"ple_conv_decode.res(outer={use_outer}, map={use_tok_map})")
            assert_close_cos(st_npu, ref_st, f"ple_conv_decode.state(outer={use_outer}, map={use_tok_map})")
            assert torch.all(st_npu[NULL_BLOCK_ID].cpu() == 7.5), "NULL_BLOCK_ID slot was modified!"

    # 3b. Prefill (packed variable-length requests + NULL_BLOCK_ID + token_indices)
    N = 28
    T = 22
    x = torch.randn(N, C, dtype=torch.float16)
    res = torch.randn(N, C, dtype=torch.float16)
    outer = torch.randn(N, C, dtype=torch.float16)
    st = torch.randn(slots, window, C, dtype=torch.float16)
    st[NULL_BLOCK_ID].fill_(3.25)
    # 4 reqs: lengths [1, 4, 15, 2] -> sum = 22
    qsl = torch.tensor([0, 1, 5, 20, 22], dtype=torch.int32)
    sids = torch.tensor([2, 5, NULL_BLOCK_ID, 9], dtype=torch.int32)
    has_init = torch.tensor([True, False, True, True], dtype=torch.bool)
    tok_map = torch.randperm(N, dtype=torch.int32)[:T]

    res_npu = res.clone().to(DEVICE)
    st_npu = st.clone().to(DEVICE)
    ple_conv_prefill(
        x.to(DEVICE), res_npu, st_npu, w.to(DEVICE), sids.to(DEVICE), outer.to(DEVICE),
        dilation=dilation, query_start_loc=qsl.to(DEVICE), has_initial_states=has_init.to(DEVICE),
        token_indices=tok_map.to(DEVICE),
    )
    ref_res, ref_st = ref_ple_conv_scalar(
        x, res, st, w, sids, outer, mode="prefill", dilation=dilation,
        query_start_loc=qsl, has_initial_states=has_init, token_indices=tok_map,
    )
    assert_close_cos(res_npu, ref_res, "ple_conv_prefill.res(packed+null+map)")
    assert_close_cos(st_npu, ref_st, "ple_conv_prefill.state(packed+null+map)")
    assert torch.all(st_npu[NULL_BLOCK_ID].cpu() == 3.25), "NULL_BLOCK_ID slot was modified in prefill!"

    # 3c. Large chunked prefill (T = 1300 > _PREFILL_TOKEN_CHUNK = 1024)
    T_big = 1300
    x_big = torch.randn(T_big, 512, dtype=torch.float16)
    res_big = torch.randn(T_big, 512, dtype=torch.float16)
    st_big = torch.randn(4, state_len, 512, dtype=torch.float16)
    w_big = torch.randn(512, K, dtype=torch.float16) * 0.3
    qsl_big = torch.tensor([0, 600, 1300], dtype=torch.int32)
    sids_big = torch.tensor([1, 2], dtype=torch.int32)
    hi_big = torch.tensor([False, True], dtype=torch.bool)
    res_big_npu = res_big.clone().to(DEVICE)
    st_big_npu = st_big.clone().to(DEVICE)
    ple_conv_prefill(
        x_big.to(DEVICE), res_big_npu, st_big_npu, w_big.to(DEVICE), sids_big.to(DEVICE), None,
        dilation=dilation, query_start_loc=qsl_big.to(DEVICE), has_initial_states=hi_big.to(DEVICE),
    )
    ref_rb, ref_sb = ref_ple_conv_scalar(
        x_big, res_big, st_big, w_big, sids_big, None,
        mode="prefill", dilation=dilation, query_start_loc=qsl_big, has_initial_states=hi_big,
    )
    assert_close_cos(res_big_npu, ref_rb, "ple_conv_prefill.res(multi_chunk T=1300)")
    assert_close_cos(st_big_npu, ref_sb, "ple_conv_prefill.state(multi_chunk T=1300)")

    # 3d. Speculative (MTP) short-conv with draft rollback & tail preservation
    spec_q_len = 4
    T_spec = 10
    x_sp = torch.randn(12, C, dtype=torch.float16)
    res_sp = torch.randn(12, C, dtype=torch.float16)
    outer_sp = torch.randn(12, C, dtype=torch.float16)
    st_sp = torch.randn(slots, window, C, dtype=torch.float16)
    qsl_sp = torch.tensor([0, 4, 6, 10], dtype=torch.int32)  # reqs of len 4, 2, 4
    sids_sp = torch.tensor([1, 4, NULL_BLOCK_ID], dtype=torch.int32)
    num_acc = torch.tensor([3, 1, 2], dtype=torch.int32)
    tok_sp = torch.tensor([11, 2, 5, 0, 9, 3, 8, 1, 7, 4], dtype=torch.int32)

    res_sp_npu = res_sp.clone().to(DEVICE)
    st_sp_npu = st_sp.clone().to(DEVICE)
    ple_conv_spec(
        x_sp.to(DEVICE), res_sp_npu, st_sp_npu, w.to(DEVICE), sids_sp.to(DEVICE), outer_sp.to(DEVICE),
        dilation=dilation, query_start_loc=qsl_sp.to(DEVICE), num_accepted_tokens=num_acc.to(DEVICE),
        spec_query_len=spec_q_len, token_indices=tok_sp.to(DEVICE),
    )
    ref_rsp, ref_ssp = ref_ple_conv_scalar(
        x_sp, res_sp, st_sp, w, sids_sp, outer_sp, mode="spec", dilation=dilation,
        query_start_loc=qsl_sp, num_accepted_tokens=num_acc, spec_query_len=spec_q_len, token_indices=tok_sp,
    )
    assert_close_cos(res_sp_npu, ref_rsp, "ple_conv_spec.res(rollback+tail)")
    assert_close_cos(st_sp_npu, ref_ssp, "ple_conv_spec.state(rollback+tail)")

    # 3e. Unified ple_conv dispatcher with DS layout [slots, C, window]
    st_ds = st.transpose(1, 2).contiguous().to(DEVICE)
    res_ds = res[:4].to(DEVICE)
    ple_conv(
        x[:4].to(DEVICE), res_ds, st_ds, w.to(DEVICE),
        torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=DEVICE), None,
        mode="decode", dilation=dilation,
    )
    assert torch.isfinite(res_ds.cpu()).all() and torch.isfinite(st_ds.cpu()).all()
    print("  [PASS] ple_conv(DS layout) ran cleanly with finite outputs!")


def test_host_ple_lookup_and_e2e_graph() -> None:
    print("\n=== 4. Host PLE Lookup (FP16 / INT8 / FP8) & E2E PLE NPUGraph Tests ===")
    torch.manual_seed(999)
    local_rows, head_dim = 4096, 128
    vocab_start, vocab_end = 10000, 10000 + local_rows
    B, ngram_heads = 4, 16

    ids_cpu = torch.randint(vocab_start - 500, vocab_end + 500, (B, ngram_heads), dtype=torch.int64)
    owned = (ids_cpu >= vocab_start) & (ids_cpu < vocab_end)
    local = torch.where(owned, ids_cpu - vocab_start, torch.zeros_like(ids_cpu))

    # 4a. FP16 host table
    w_fp16 = torch.randn(local_rows, head_dim, dtype=torch.float16)
    eng_fp16 = HostPleLookup310P(w_fp16, vocab_start=vocab_start, vocab_end=vocab_end, output_dtype=torch.float16)
    got_fp16 = eng_fp16.lookup(ids_cpu.to(DEVICE))
    ref_fp16 = w_fp16[local] * owned.unsqueeze(-1).to(torch.float16)
    assert torch.equal(got_fp16.cpu(), ref_fp16), "FP16 host lookup mismatch!"
    print("  [PASS] HostPleLookup310P(FP16 eager): bit-exact!")

    # 4b. INT8 group-32 + FP32 CPU scales
    w_int8 = torch.randint(-127, 127, (local_rows, head_dim), dtype=torch.int8)
    s_fp32 = torch.rand(local_rows, head_dim // PLE_GROUP_SIZE, dtype=torch.float32) * 0.05 + 1e-4
    eng_int8 = HostPleLookup310P(
        w_int8, vocab_start=vocab_start, vocab_end=vocab_end, output_dtype=torch.float16, scale_cpu=s_fp32
    )
    got_int8 = eng_int8.lookup(ids_cpu.to(DEVICE))
    ref_int8 = (
        w_int8[local].float().reshape(B, ngram_heads, -1, PLE_GROUP_SIZE) * s_fp32[local].unsqueeze(-1)
    ).reshape(B, ngram_heads, head_dim) * owned.unsqueeze(-1).float()
    assert_close_cos(got_int8, ref_int8, "HostPleLookup310P(INT8 group-32 eager)")

    # 4c. FP8 E4M3FN + global scalar scale (256-entry LUT)
    if hasattr(torch, "float8_e4m3fn"):
        raw_fp8 = torch.randn(local_rows, head_dim, dtype=torch.float32).clamp(-400, 400).to(torch.float8_e4m3fn)
        g_scale = torch.tensor([0.0125], dtype=torch.float32)
        eng_fp8 = HostPleLookup310P(
            raw_fp8, vocab_start=vocab_start, vocab_end=vocab_end, output_dtype=torch.float16, fp8_global_scale=g_scale
        )
        got_fp8 = eng_fp8.lookup(ids_cpu.to(DEVICE))
        ref_fp8 = (raw_fp8[local].float() * g_scale) * owned.unsqueeze(-1).float()
        assert_close_cos(got_fp8, ref_fp8, "HostPleLookup310P(FP8 LUT eager)")

    # 4d. Full E2E PLE Decode Layer inside ONE NPUGraph:
    #     ple_ngram_ids -> HostPleLookup310P(INT8 via aclrtLaunchHostFunc) -> kv_proj -> ple_gate -> ple_conv_decode
    if HAS_NPU:
        H, HC, eps = 2048, 4, 1e-6
        C = H * HC
        K, dilation = 4, 3
        state_len = (K - 1) * dilation
        eos_id = 248044
        heads_per_ngram = 8

        # Build small table covering all hashed IDs so every row is owned
        mult = torch.tensor([1173928471928371, 2948172938471923, 3819283746192837], dtype=torch.int64, device=DEVICE)
        sizes = torch.full((ngram_heads,), 251, dtype=torch.int64, device=DEVICE)
        offsets = torch.arange(ngram_heads, dtype=torch.int64, device=DEVICE) * 251
        total_v = 251 * ngram_heads

        w_i8 = torch.randint(-127, 127, (total_v, head_dim), dtype=torch.int8)
        s_f32 = torch.rand(total_v, head_dim // PLE_GROUP_SIZE, dtype=torch.float32) * 0.02 + 1e-4
        eng_graph = HostPleLookup310P(w_i8, vocab_start=0, vocab_end=total_v, output_dtype=torch.float16, scale_cpu=s_f32)

        w_kv = torch.randn(C + H, ngram_heads * head_dim, dtype=torch.float16, device=DEVICE) * 0.02
        nk = torch.randn(C, dtype=torch.float16, device=DEVICE) * 0.1
        nq = torch.randn(C, dtype=torch.float16, device=DEVICE) * 0.1
        ncw = torch.randn(C, dtype=torch.float16, device=DEVICE) * 0.1
        w_conv = torch.randn(C, K, dtype=torch.float16, device=DEVICE) * 0.1

        # Static graph I/O buffers
        g_input_ids = torch.zeros(B, dtype=torch.int32, device=DEVICE)
        g_qsl = torch.arange(B + 1, dtype=torch.int32, device=DEVICE)
        g_ctx = torch.zeros(B, 2, dtype=torch.int32, device=DEVICE)
        g_hidden = torch.zeros(B, C, dtype=torch.float16, device=DEVICE)
        g_sids = torch.tensor([1, 2, 3, NULL_BLOCK_ID], dtype=torch.int32, device=DEVICE)
        g_state = torch.zeros(8, state_len, C, dtype=torch.float16, device=DEVICE)
        g_out = torch.zeros(B, C, dtype=torch.float16, device=DEVICE)

        def ple_decode_body(in_ids, qsl, ctx, hid, sids, conv_st):
            nids = ple_ngram_ids(in_ids, qsl, ctx, mult, sizes, offsets, eos_id, heads_per_ngram)
            emb = eng_graph.lookup(nids).reshape(B, ngram_heads * head_dim)
            kv = F.linear(emb, w_kv)
            k_t, v_t = kv.split([C, H], dim=-1)
            gated, conv_in = ple_gate(k_t, v_t, hid, nk, nq, ncw, eps)
            ple_conv_decode(conv_in, gated, conv_st, w_conv, sids, hid, dilation=dilation)
            return gated

        # Warmup eager before capture
        cap_stream = torch.npu.Stream()
        with torch.npu.stream(cap_stream):
            tmp = ple_decode_body(g_input_ids, g_qsl, g_ctx, g_hidden, g_sids, g_state)
            g_out.copy_(tmp)
        torch.npu.synchronize()

        # Capture full PLE decode layer under torch.inference_mode() (matching vLLM capture_model)!
        g_state.zero_()
        graph = torch.npu.NPUGraph()
        with torch.inference_mode():
            with torch.npu.graph(graph, stream=cap_stream):
                tmp = ple_decode_body(g_input_ids, g_qsl, g_ctx, g_hidden, g_sids, g_state)
                g_out.copy_(tmp)

        # Replay 5 steps and compare against an identical eager state!
        eager_state = torch.zeros_like(g_state)
        g_state.zero_()
        replay_ms = 0.0
        for step in range(5):
            step_ids = torch.randint(10, 50000, (B,), dtype=torch.int32, device=DEVICE)
            step_ctx = torch.randint(10, 50000, (B, 2), dtype=torch.int32, device=DEVICE)
            step_hid = torch.randn(B, C, dtype=torch.float16, device=DEVICE)

            g_input_ids.copy_(step_ids)
            g_ctx.copy_(step_ctx)
            g_hidden.copy_(step_hid)
            torch.npu.synchronize()
            t0 = time.perf_counter()
            graph.replay()
            torch.npu.synchronize()
            replay_ms += (time.perf_counter() - t0) * 1000.0

            eager_out = ple_decode_body(step_ids, g_qsl, step_ctx, step_hid, g_sids, eager_state)
            assert_close_cos(g_out, eager_out, f"E2E PLE NPUGraph step={step}", min_cos=0.99999)
            assert_close_cos(g_state, eager_state, f"E2E PLE NPUGraph state step={step}", min_cos=0.99999)
        print(f"  [PASS] Full E2E PLE NPUGraph (ngram_ids + Host INT8 lookup + gate + conv_decode) replay avg={replay_ms/5:.2f} ms/step!")
        del graph
        torch.npu.synchronize()
        eng_graph.clear_captured()

        # Also test FP16 HostPleLookup310P (pure-NumPy np.take callback) inside inference_mode NPUGraph!
        w_f16_tbl = torch.randn(total_v, head_dim, dtype=torch.float16)
        eng_f16_graph = HostPleLookup310P(w_f16_tbl, vocab_start=0, vocab_end=total_v, output_dtype=torch.float16)
        g_f16_out = torch.empty((B, ngram_heads, head_dim), dtype=torch.float16, device=DEVICE)
        g_f16_ids = torch.zeros((B, ngram_heads), dtype=torch.int64, device=DEVICE)
        g_f16 = torch.npu.NPUGraph()
        with torch.inference_mode():
            with torch.npu.graph(g_f16, stream=cap_stream):
                eng_f16_graph.lookup(g_f16_ids, output=g_f16_out)
        t_f16_ms = 0.0
        for step in range(5):
            s_ids = torch.randint(0, total_v, (B, ngram_heads), dtype=torch.int64)
            g_f16_ids.copy_(s_ids.to(DEVICE))
            torch.npu.synchronize()
            t0 = time.perf_counter()
            g_f16.replay()
            torch.npu.synchronize()
            t_f16_ms += (time.perf_counter() - t0) * 1000.0
            assert torch.equal(g_f16_out.cpu(), w_f16_tbl[s_ids]), f"FP16 NPUGraph step={step} mismatch!"
        print(f"  [PASS] HostPleLookup310P(FP16 NumPy callback under inference_mode) NPUGraph 5x bit-exact! avg={t_f16_ms/5:.2f} ms/step")
        del g_f16
        torch.npu.synchronize()
        eng_f16_graph.clear_captured()


def test_vllm_ascend_patch_integration() -> None:
    print("\n=== 5. vLLM-Ascend Patch Integration Check ===")
    install_hc_310p_patches()
    install_ple_310p_patches()
    try:
        import vllm.models.qwen4_exp.amd.hyperconnection as amd_hc
        import vllm.models.qwen4_exp.amd.ple_layer as amd_ple
        from vllm.model_executor.custom_op import op_registry_oot
        import vllm_ascend.models.qwen4_exp.model as va_model  # noqa: F401
        import vllm_ascend.models.qwen4_exp.ple as va_ple
    except ImportError as exc:
        print(f"  [SKIP] v0.34.0 qwen4_exp modules not present in this image ({exc})")
        return

    assert amd_hc.grouped_gemma_rmsnorm is grouped_gemma_rmsnorm
    assert amd_hc.hc_combine_norm is hc_combine_norm
    assert amd_ple.ple_ngram_ids is ple_ngram_ids
    assert va_ple.ple_conv_decode is ple_conv_decode
    assert va_ple.ple_conv_prefill is ple_conv_prefill
    assert va_ple.ple_conv_spec is ple_conv_spec
    oot_cls = op_registry_oot.get("Qwen4ExpPLEPinnedHostEmbedding")
    assert oot_cls is not None and oot_cls.__name__ == "AscendPLEHostEmbedding310P", f"Unexpected OOT cls: {oot_cls}"

    # Verify HyperConnectionConfig coerces hardcoded BF16 -> FP16 on 310P3
    from vllm.models.qwen4_exp.common.hyperconnection import HyperConnectionConfig

    hc_cfg = HyperConnectionConfig(hc_count=4, hidden_size=2048, params_dtype=torch.bfloat16)
    assert hc_cfg.params_dtype == torch.float16, f"Expected float16, got {hc_cfg.params_dtype}"

    # Verify idempotency when install_*_patches() is called a second time post-import
    install_hc_310p_patches()
    install_ple_310p_patches()

    # Verify registered custom ops dispatch cleanly on NPU without Triton!
    if HAS_NPU:
        k = torch.randn(2, 8192, dtype=torch.float16, device=DEVICE)
        v = torch.randn(2, 2048, dtype=torch.float16, device=DEVICE)
        h = torch.randn(2, 8192, dtype=torch.float16, device=DEVICE)
        w = torch.randn(8192, dtype=torch.float16, device=DEVICE) * 0.1
        g_out, n_out = torch.ops.vllm.qwen4_exp_ple_gate(k, v, h, w, w, w, 1e-6)
        assert g_out.shape == h.shape and torch.isfinite(g_out.cpu()).all() and torch.isfinite(n_out.cpu()).all()
        hc_out = torch.ops.vllm.qwen4_exp_ascend_grouped_gemma_rmsnorm(h, w, 1e-6, 4)
        assert hc_out.shape == h.shape and torch.isfinite(hc_out.cpu()).all()
        hc_c, hc_n = torch.ops.vllm.qwen4_exp_ascend_hc_combine_norm(
            h, v, torch.randn(2, 4, dtype=torch.float16, device=DEVICE), w, 1e-6, 4
        )
        assert hc_c.shape == h.shape and hc_n.shape == h.shape
        hc_s = torch.ops.vllm.qwen4_exp_ascend_hc_silu(torch.randn(2, 256, dtype=torch.float16, device=DEVICE), 4)
        assert hc_s.shape == (2, 256) and torch.isfinite(hc_s.cpu()).all()
        hc_gm = torch.ops.vllm.qwen4_exp_ascend_hc_gate_mix(h, k, 4)
        assert hc_gm.shape == v.shape and torch.isfinite(hc_gm.cpu()).all()
        print("  [PASS] All torch.ops.vllm.qwen4_exp_ascend_* custom ops executed cleanly on NPU!")

    print(f"  [PASS] v0.34.0rc1 qwen4_exp patch bindings verified! OOT={oot_cls.__name__}")


if __name__ == "__main__":
    print(f"Running HC & PLE 310P3 tests on device={DEVICE} (HAS_NPU={HAS_NPU})")
    test_hc_ops()
    test_ple_ngram_ids_and_gate()
    test_ple_short_conv()
    test_host_ple_lookup_and_e2e_graph()
    test_vllm_ascend_patch_integration()
    print("\nALL HC & PLE 310P3 TESTS PASSED!")
