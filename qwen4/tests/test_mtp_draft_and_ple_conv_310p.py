#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Bit-for-bit parity & latency unit tests for Ascend 310P3 fused kernels:
1. Optimization #4: MTP QSA draft-decode control & metadata kernels
   - launch_qsa_mtp_prepare_decode_inputs_310p
   - launch_qsa_mtp_prepare_draft_step_310p
   - launch_qsa_mtp_commit_draft_step_310p
2. Optimization #5: Fused PLE speculative dilated short-conv kernel
   - launch_ple_conv_spec_fp16 (via ple_conv_spec_ascendc)

Run on a single Ascend 310P3 card inside quay.io/ascend/vllm-ascend:v0.34.0rc1-310p:
    python3 qwen4/tests/test_mtp_draft_and_ple_conv_310p.py
"""

from __future__ import annotations

import os
import sys
import time

import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch_npu  # noqa: E402, F401

torch_npu.npu.set_compile_mode(jit_compile=False)
torch_npu.npu.config.allow_internal_format = False

from qwen4.patches import mtp_qwen4_310p as mtp_mod  # noqa: E402
from qwen4.patches import moe_gdn_310p as moe_gdn_mod  # noqa: E402
from qwen4.patches import ple_310p as ple_mod  # noqa: E402


def _ref_prepare_decode_inputs(
    draft_tokens: torch.Tensor,
    target_seq_lens: torch.Tensor,
    num_rejected: torch.Tensor,
    input_ids: torch.Tensor,
    sample_src_positions: torch.Tensor,
    positions: torch.Tensor,
    seq_lens_out: torch.Tensor,
    qsl_out: torch.Tensor,
    num_reqs: int,
    advance_positions: bool,
    max_model_len: int,
) -> None:
    if num_reqs > 0:
        input_ids[:num_reqs] = draft_tokens[:num_reqs, 0]
        sample_src_positions[:num_reqs] += 1
        if advance_positions:
            positions[:num_reqs] = (positions[:num_reqs] + 1).clamp_max(max_model_len - 1)
    seq_lens_out.zero_()
    if num_reqs > 0:
        ns = target_seq_lens[:num_reqs] - num_rejected[:num_reqs]
        if advance_positions:
            ns = ns + 1
        seq_lens_out[:num_reqs] = ns.clamp(0, max_model_len)
    qsl_out.copy_(torch.arange(qsl_out.shape[0], dtype=qsl_out.dtype, device=qsl_out.device).clamp_max(num_reqs))


def _ref_prepare_draft_step(
    seq_lens_in: torch.Tensor,
    pos_in: torch.Tensor,
    bt_main: torch.Tensor,
    bt_raw: torch.Tensor,
    bt_comp: torch.Tensor,
    num_reqs: int,
    num_tokens: int,
    step_value: int,
    main_kbs: int,
    raw_circ: int,
    comp_stor: int,
    comp_ratio: int,
    comp_kbs: int,
    max_k_work: int,
) -> dict[str, torch.Tensor]:
    dev = seq_lens_in.device
    main_slot = torch.full((num_tokens,), -1, dtype=torch.int32, device=dev)
    raw_seq = torch.zeros((num_tokens,), dtype=torch.int32, device=dev)
    raw_qsl = torch.arange(num_tokens + 1, dtype=torch.int32, device=dev).clamp_max(num_reqs)
    raw_t2r = torch.zeros((num_tokens,), dtype=torch.int32, device=dev)
    raw_lp = torch.full((num_tokens,), -1, dtype=torch.int64, device=dev)
    raw_vis = torch.zeros((num_tokens,), dtype=torch.int32, device=dev)
    raw_slot = torch.full((num_tokens,), -1, dtype=torch.int64, device=dev)
    comp_vis = torch.zeros((num_tokens,), dtype=torch.int32, device=dev)
    comp_slot = torch.full((num_tokens,), -1, dtype=torch.int64, device=dev)
    comp_kw = torch.full((max_k_work, 2), -1, dtype=torch.int32, device=dev)

    seq_cpu = seq_lens_in.cpu().tolist()
    pos_cpu = pos_in.cpu().tolist()
    btm_cpu = bt_main.cpu().tolist()
    btr_cpu = bt_raw.cpu().tolist()
    btc_cpu = bt_comp.cpu().tolist()

    for r in range(num_reqs):
        sl = int(seq_cpu[r])
        pos = int(pos_cpu[r])
        lp = sl - 1
        raw_seq[r] = sl
        raw_t2r[r] = r
        raw_lp[r] = lp
        raw_vis[r] = max(0, sl)
        comp_vis[r] = max(0, sl // comp_ratio)

        if pos >= 0:
            bidx = pos // main_kbs
            if 0 <= bidx < bt_main.shape[1]:
                pb = int(btm_cpu[r][bidx])
                if pb >= 0:
                    main_slot[r] = pb * main_kbs + (pos % main_kbs)

        if lp >= 0 and bt_raw.shape[1] > 0:
            pb = int(btr_cpu[r][0])
            if pb > 0:
                raw_slot[r] = pb * raw_circ + (lp % raw_circ)

        if lp >= 0 and (lp + 1) % comp_ratio == 0 and bt_comp.shape[1] > 0:
            cpos = lp // comp_ratio
            lblk = cpos // comp_stor
            if 0 <= lblk < bt_comp.shape[1]:
                pb = int(btc_cpu[r][lblk])
                c_ok = False
                if pos >= 0:
                    cblk = pos // comp_kbs
                    if 0 <= cblk < bt_comp.shape[1] and int(btc_cpu[r][cblk]) >= 0:
                        c_ok = True
                if pb >= 0 and c_ok:
                    comp_slot[r] = pb * comp_stor + (cpos % comp_stor)

    for w in range(min(num_reqs, max_k_work)):
        comp_kw[w, 0] = w
        comp_kw[w, 1] = 0

    return {
        "cur_step": torch.tensor(step_value, dtype=torch.int64, device=dev),
        "main_slot": main_slot,
        "raw_seq": raw_seq,
        "raw_qsl": raw_qsl,
        "raw_t2r": raw_t2r,
        "raw_lp": raw_lp,
        "raw_vis": raw_vis,
        "raw_slot": raw_slot,
        "comp_vis": comp_vis,
        "comp_slot": comp_slot,
        "comp_kw": comp_kw,
    }


def test_prepare_decode_inputs(lib) -> None:
    dev = torch.device("npu:0")
    for num_reqs, max_reqs, adv in [(1, 16, True), (3, 16, True), (4, 16, True), (4, 16, False), (8, 16, True)]:
        max_len = 32768
        draft = torch.randint(0, 248320, (max_reqs, 3), dtype=torch.int32, device=dev)
        tgt_seq = torch.tensor(
            [1, 4, 127, 32767, 32768, 512, 8, 999][:max_reqs] + [10] * max(0, max_reqs - 8),
            dtype=torch.int32,
            device=dev,
        )
        rej = torch.tensor([0, 1, 2, 0, 0, 3, 1, 2][:max_reqs] + [0] * max(0, max_reqs - 8), dtype=torch.int32, device=dev)

        # Reference buffers with sentinels past num_reqs
        in_ref = torch.full((max_reqs * 4,), 77777, dtype=torch.int32, device=dev)
        src_ref = torch.full((max_reqs,), 100, dtype=torch.int64, device=dev)
        pos_ref = torch.tensor(
            [0, 3, 126, 32766, 32767, 511, 7, 998][:max_reqs] + [55555] * max(0, max_reqs - 8),
            dtype=torch.int64,
            device=dev,
        )
        seq_ref = torch.full((max_reqs,), 999, dtype=torch.int32, device=dev)
        qsl_ref = torch.full((max_reqs + 1,), -9, dtype=torch.int32, device=dev)

        in_cpp, src_cpp, pos_cpp, seq_cpp, qsl_cpp = (
            in_ref.clone(),
            src_ref.clone(),
            pos_ref.clone(),
            seq_ref.clone(),
            qsl_ref.clone(),
        )

        _ref_prepare_decode_inputs(
            draft, tgt_seq, rej, in_ref, src_ref, pos_ref, seq_ref, qsl_ref, num_reqs, adv, max_len
        )
        stream = int(torch.npu.current_stream().npu_stream)
        rc = lib.launch_qsa_mtp_prepare_decode_inputs_310p(
            stream,
            int(draft.data_ptr()),
            int(tgt_seq.data_ptr()),
            int(rej.data_ptr()),
            int(in_cpp.data_ptr()),
            int(src_cpp.data_ptr()),
            int(pos_cpp.data_ptr()),
            int(seq_cpp.data_ptr()),
            int(qsl_cpp.data_ptr()),
            num_reqs,
            int(draft.stride(0)),
            int(seq_cpp.shape[0]),
            int(qsl_cpp.shape[0]),
            1 if adv else 0,
            max_len,
        )
        assert rc == 0
        torch.npu.synchronize()
        assert torch.equal(in_cpp, in_ref), f"input_ids mismatch (R={num_reqs}, adv={adv})"
        assert torch.equal(src_cpp, src_ref), f"sample_src_positions mismatch (R={num_reqs}, adv={adv})"
        assert torch.equal(pos_cpp, pos_ref), f"positions mismatch (R={num_reqs}, adv={adv})"
        assert torch.equal(seq_cpp, seq_ref), f"seq_lens mismatch (R={num_reqs}, adv={adv})"
        assert torch.equal(qsl_cpp, qsl_ref), f"query_start_loc mismatch (R={num_reqs}, adv={adv})"
    print("[PASS] launch_qsa_mtp_prepare_decode_inputs_310p (bit-exact + zero-spill)")


def test_prepare_draft_step(lib) -> None:
    dev = torch.device("npu:0")
    main_kbs, raw_circ, comp_stor, comp_ratio, comp_kbs = 128, 8, 32, 4, 128
    cases = [
        (1, 1, 1, [4], [3]),
        (1, 4, 2, [128], [127]),
        (3, 4, 2, [3, 4, 32768], [2, 3, 32767]),
        (4, 4, 1, [1, 8, 512, 513], [0, 7, 511, 512]),
        (4, 8, 3, [4, 7, 128, 16000], [3, 6, 127, 15999]),
    ]
    for num_reqs, num_tokens, step_val, seq_list, pos_list in cases:
        seq_in = torch.tensor(seq_list + [0] * (num_tokens - num_reqs), dtype=torch.int32, device=dev)
        pos_in = torch.tensor(pos_list + [0] * (num_tokens - num_reqs), dtype=torch.int64, device=dev)
        max_blks = 260
        bt_main = torch.randint(1, 500, (num_tokens, max_blks), dtype=torch.int32, device=dev)
        bt_raw = torch.randint(0, 100, (num_tokens, 1), dtype=torch.int32, device=dev)
        bt_raw[0, 0] = 5  # guarantee active ring
        if num_reqs > 1:
            bt_raw[1, 0] = 0  # test null ring block -> slot -1
        bt_comp = torch.randint(0, 400, (num_tokens, max_blks), dtype=torch.int32, device=dev)
        if num_reqs > 2:
            bt_comp[2, 0] = -1  # test invalid comp block

        cur_step = torch.tensor(0, dtype=torch.int64, device=dev)
        main_slot = torch.full((num_tokens,), 999, dtype=torch.int32, device=dev)
        main_slot_aux = torch.full((num_tokens,), 888, dtype=torch.int32, device=dev)
        raw_seq = torch.full((num_tokens,), 999, dtype=torch.int32, device=dev)
        raw_qsl = torch.full((num_tokens + 1,), 999, dtype=torch.int32, device=dev)
        raw_t2r = torch.full((num_tokens,), 999, dtype=torch.int32, device=dev)
        raw_lp = torch.full((num_tokens,), 999, dtype=torch.int64, device=dev)
        raw_vis = torch.full((num_tokens,), 999, dtype=torch.int32, device=dev)
        raw_slot = torch.full((num_tokens,), 999, dtype=torch.int64, device=dev)
        comp_seq = torch.full((num_tokens,), 999, dtype=torch.int32, device=dev)
        comp_qsl = torch.full((num_tokens + 1,), 999, dtype=torch.int32, device=dev)
        comp_t2r = torch.full((num_tokens,), 999, dtype=torch.int32, device=dev)
        comp_lp = torch.full((num_tokens,), 999, dtype=torch.int64, device=dev)
        comp_vis = torch.full((num_tokens,), 999, dtype=torch.int32, device=dev)
        comp_slot = torch.full((num_tokens,), 999, dtype=torch.int64, device=dev)
        comp_kw = torch.full((num_tokens, 2), 999, dtype=torch.int32, device=dev)

        stream = int(torch.npu.current_stream().npu_stream)
        rc = lib.launch_qsa_mtp_prepare_draft_step_310p(
            stream,
            int(seq_in.data_ptr()),
            int(pos_in.data_ptr()),
            int(bt_main.data_ptr()),
            int(bt_raw.data_ptr()),
            int(bt_comp.data_ptr()),
            int(cur_step.data_ptr()),
            int(main_slot.data_ptr()),
            int(main_slot_aux.data_ptr()),
            int(raw_seq.data_ptr()),
            int(raw_qsl.data_ptr()),
            int(raw_t2r.data_ptr()),
            int(raw_lp.data_ptr()),
            int(raw_vis.data_ptr()),
            int(raw_slot.data_ptr()),
            int(comp_seq.data_ptr()),
            int(comp_qsl.data_ptr()),
            int(comp_t2r.data_ptr()),
            int(comp_lp.data_ptr()),
            int(comp_vis.data_ptr()),
            int(comp_slot.data_ptr()),
            int(comp_kw.data_ptr()),
            num_reqs,
            num_tokens,
            step_val,
            1,
            int(bt_main.stride(0)),
            int(bt_main.shape[1]),
            main_kbs,
            int(bt_raw.stride(0)),
            int(bt_raw.shape[1]),
            raw_circ,
            int(bt_comp.stride(0)),
            int(bt_comp.shape[1]),
            comp_stor,
            comp_ratio,
            comp_kbs,
            num_tokens,
            0,
        )
        assert rc == 0
        torch.npu.synchronize()

        ref = _ref_prepare_draft_step(
            seq_in, pos_in, bt_main, bt_raw, bt_comp,
            num_reqs, num_tokens, step_val, main_kbs, raw_circ, comp_stor, comp_ratio, comp_kbs, num_tokens,
        )
        assert torch.equal(cur_step, ref["cur_step"])
        assert torch.equal(main_slot, ref["main_slot"])
        assert torch.equal(main_slot_aux, ref["main_slot"])
        assert torch.equal(raw_seq, ref["raw_seq"]) and torch.equal(comp_seq, ref["raw_seq"])
        assert torch.equal(raw_qsl, ref["raw_qsl"]) and torch.equal(comp_qsl, ref["raw_qsl"])
        assert torch.equal(raw_t2r, ref["raw_t2r"]) and torch.equal(comp_t2r, ref["raw_t2r"])
        assert torch.equal(raw_lp, ref["raw_lp"]) and torch.equal(comp_lp, ref["raw_lp"])
        assert torch.equal(raw_vis, ref["raw_vis"])
        assert torch.equal(raw_slot, ref["raw_slot"])
        assert torch.equal(comp_vis, ref["comp_vis"])
        assert torch.equal(comp_slot, ref["comp_slot"])
        assert torch.equal(comp_kw, ref["comp_kw"])
    print("[PASS] launch_qsa_mtp_prepare_draft_step_310p (bit-exact across B=1..4, padded, 32K, null rings)")


def test_commit_draft_step(lib) -> None:
    dev = torch.device("npu:0")
    hidden_dim = 8192
    max_len = 32768
    for num_reqs, step, adv_next in [(1, 1, 1), (1, 2, 0), (3, 1, 1), (4, 1, 1), (4, 2, 0)]:
        max_reqs = 16
        step_tok = torch.randint(10, 248320, (max_reqs,), dtype=torch.int32, device=dev)
        step_hid = torch.randn((max_reqs, hidden_dim), dtype=torch.float16, device=dev)

        out_draft_ref = torch.full((max_reqs, 3), -1, dtype=torch.int32, device=dev)
        out_draft_ref[:, 0] = 42
        next_hid_ref = torch.zeros((max_reqs, hidden_dim), dtype=torch.float16, device=dev)
        in_ids_ref = torch.full((max_reqs * 4,), 99999, dtype=torch.int32, device=dev)
        src_pos_ref = torch.full((max_reqs,), 10, dtype=torch.int64, device=dev)
        pos_ref = torch.tensor([5, 32766, 32767, 127] + [777] * (max_reqs - 4), dtype=torch.int64, device=dev)
        seq_ref = torch.tensor([6, 32767, 32768, 128] + [888] * (max_reqs - 4), dtype=torch.int32, device=dev)

        out_draft_cpp, next_hid_cpp, in_ids_cpp, src_pos_cpp, pos_cpp, seq_cpp = (
            out_draft_ref.clone(),
            next_hid_ref.clone(),
            in_ids_ref.clone(),
            src_pos_ref.clone(),
            pos_ref.clone(),
            seq_ref.clone(),
        )

        # Reference
        out_draft_ref[:num_reqs, step] = step_tok[:num_reqs]
        if adv_next:
            in_ids_ref[:num_reqs] = step_tok[:num_reqs]
            src_pos_ref[:num_reqs] += 1
            next_hid_ref[:num_reqs].copy_(step_hid[:num_reqs])
            pos_ref[:num_reqs] = (pos_ref[:num_reqs] + 1).clamp_max(max_len - 1)
            seq_ref[:num_reqs] = (seq_ref[:num_reqs] + 1).clamp_max(max_len)

        stream = int(torch.npu.current_stream().npu_stream)
        rc = lib.launch_qsa_mtp_commit_draft_step_310p(
            stream,
            int(step_tok.data_ptr()),
            int(step_hid.data_ptr()),
            int(out_draft_cpp.data_ptr()),
            int(next_hid_cpp.data_ptr()),
            int(in_ids_cpp.data_ptr()),
            int(src_pos_cpp.data_ptr()),
            int(pos_cpp.data_ptr()),
            int(seq_cpp.data_ptr()),
            num_reqs,
            step,
            int(out_draft_cpp.stride(0)),
            hidden_dim,
            adv_next,
            1,
            max_len,
        )
        assert rc == 0
        torch.npu.synchronize()
        assert torch.equal(out_draft_cpp, out_draft_ref), f"draft_tokens mismatch (R={num_reqs}, step={step})"
        assert torch.equal(next_hid_cpp, next_hid_ref), f"hidden_states mismatch (R={num_reqs}, step={step})"
        assert torch.equal(in_ids_cpp, in_ids_ref), f"input_ids mismatch (R={num_reqs}, step={step})"
        assert torch.equal(src_pos_cpp, src_pos_ref), f"sample_src_pos mismatch (R={num_reqs}, step={step})"
        assert torch.equal(pos_cpp, pos_ref), f"positions mismatch (R={num_reqs}, step={step})"
        assert torch.equal(seq_cpp, seq_ref), f"seq_lens mismatch (R={num_reqs}, step={step})"
    print("[PASS] launch_qsa_mtp_commit_draft_step_310p (bit-exact + zero-spill)")


def test_ple_conv_spec() -> None:
    dev = torch.device("npu:0")
    C, K = 8192, 4
    configs = [
        # (T_phys, num_reqs, qsl, sid, num_acc, dilation, spec_qlen, has_outer, use_tok_idx)
        (4, 1, [0, 4], [3], [2], 1, 4, True, False),
        (16, 4, [0, 4, 8, 12, 16], [1, 0, 5, 7], [1, 2, 3, 4], 1, 4, True, False),
        (16, 3, [0, 4, 8, 12], [2, 6, 9], [4, 1, 3], 1, 4, True, False),  # padded tail 12..15
        (16, 3, [0, 4, 8, 12], [2, 0, 9], [2, 3, 1], 2, 4, False, False),  # dilation=2, no outer
        (12, 2, [0, 4, 8], [4, 8], [3, 2], 1, 4, True, True),  # mixed batch with token_indices
    ]
    for T_phys, R, qsl_l, sid_l, acc_l, dil, sqlen, has_outer, use_tok_idx in configs:
        state_w = (K - 1) * dil + sqlen - 1
        inputs = torch.randn((T_phys, C), dtype=torch.float16, device=dev) * 0.5
        res_ref = torch.randn((T_phys, C), dtype=torch.float16, device=dev) * 0.5
        res_cpp = res_ref.clone()
        state_ref = torch.randn((16, state_w + 2, C), dtype=torch.float16, device=dev) * 0.5
        state_cpp = state_ref.clone()
        weights = torch.randn((C, K), dtype=torch.float16, device=dev) * 0.25
        outer = torch.randn((T_phys, C), dtype=torch.float16, device=dev) * 0.5 if has_outer else None
        qsl = torch.tensor(qsl_l, dtype=torch.int32, device=dev)
        sid = torch.tensor(sid_l, dtype=torch.int32, device=dev)
        acc = torch.tensor(acc_l, dtype=torch.int32, device=dev)
        tok_idx = torch.tensor([1, 3, 5, 7, 0, 2, 4, 6], dtype=torch.int64, device=dev) if use_tok_idx else None

        # Reference PyTorch path (force C++ off)
        old_flag = ple_mod._PLE_CONV_ASCENDC_ENABLED
        ple_mod._PLE_CONV_ASCENDC_ENABLED = False
        try:
            ple_mod.ple_conv_spec(
                inputs, res_ref, state_ref, weights, sid, outer,
                dilation=dil, query_start_loc=qsl, num_accepted_tokens=acc,
                spec_query_len=sqlen, token_indices=tok_idx,
            )
        finally:
            ple_mod._PLE_CONV_ASCENDC_ENABLED = old_flag

        ok = moe_gdn_mod.ple_conv_spec_ascendc(
            inputs, res_cpp, state_cpp, weights, sid, outer,
            dilation=dil, query_start_loc=qsl, num_accepted_tokens=acc,
            spec_query_len=sqlen, token_indices=tok_idx, null_block_id=0,
        )
        assert ok, "ple_conv_spec_ascendc unexpectedly returned False"
        torch.npu.synchronize()

        assert torch.equal(state_cpp, state_ref), f"conv_state mismatch on cfg={(T_phys, R, dil, has_outer, use_tok_idx)}"
        diff = (res_cpp.float() - res_ref.float()).abs().max().item()
        cos = torch.nn.functional.cosine_similarity(
            res_cpp.float().reshape(1, -1), res_ref.float().reshape(1, -1)
        ).item()
        assert diff <= 1e-2 and cos >= 0.99999, f"residual mismatch: max_diff={diff}, cos={cos}"
    print("[PASS] launch_ple_conv_spec_fp16 (bit-exact conv_state, cos >= 0.99999 residual)")


def bench(lib) -> None:
    dev = torch.device("npu:0")
    T, R, C, K = 4, 1, 8192, 4
    inputs = torch.randn((T, C), dtype=torch.float16, device=dev)
    res = torch.randn((T, C), dtype=torch.float16, device=dev)
    state = torch.randn((16, 8, C), dtype=torch.float16, device=dev)
    weights = torch.randn((C, K), dtype=torch.float16, device=dev)
    outer = torch.randn((T, C), dtype=torch.float16, device=dev)
    qsl = torch.tensor([0, 4], dtype=torch.int32, device=dev)
    sid = torch.tensor([3], dtype=torch.int32, device=dev)
    acc = torch.tensor([2], dtype=torch.int32, device=dev)

    for label, use_cpp in [("PyTorch ple_conv_spec (T=4)", False), ("AscendC ple_conv_spec (T=4)", True)]:
        ple_mod._PLE_CONV_ASCENDC_ENABLED = use_cpp
        for _ in range(10):
            ple_mod.ple_conv_spec(
                inputs, res, state, weights, sid, outer,
                dilation=1, query_start_loc=qsl, num_accepted_tokens=acc, spec_query_len=4,
            )
        torch.npu.synchronize()
        t0 = time.perf_counter()
        iters = 200
        for _ in range(iters):
            ple_mod.ple_conv_spec(
                inputs, res, state, weights, sid, outer,
                dilation=1, query_start_loc=qsl, num_accepted_tokens=acc, spec_query_len=4,
            )
        torch.npu.synchronize()
        us = (time.perf_counter() - t0) * 1e6 / iters
        print(f"[BENCH] {label}: {us:.1f} us/call")

    # Bench MTP draft prepare + commit (B=1, T=1) vs PyTorch eager equivalent
    seq_in = torch.tensor([128], dtype=torch.int32, device=dev)
    pos_in = torch.tensor([127], dtype=torch.int64, device=dev)
    bt_main = torch.ones((1, 256), dtype=torch.int32, device=dev)
    bt_raw = torch.ones((1, 1), dtype=torch.int32, device=dev) * 3
    bt_comp = torch.ones((1, 256), dtype=torch.int32, device=dev)
    cur_step = torch.tensor(1, dtype=torch.int64, device=dev)
    main_s32 = torch.zeros((1,), dtype=torch.int32, device=dev)
    raw_seq = torch.zeros((1,), dtype=torch.int32, device=dev)
    raw_qsl = torch.zeros((2,), dtype=torch.int32, device=dev)
    raw_t2r = torch.zeros((1,), dtype=torch.int32, device=dev)
    raw_lp = torch.zeros((1,), dtype=torch.int64, device=dev)
    raw_vis = torch.zeros((1,), dtype=torch.int32, device=dev)
    raw_slot = torch.zeros((1,), dtype=torch.int64, device=dev)
    comp_vis = torch.zeros((1,), dtype=torch.int32, device=dev)
    comp_slot = torch.zeros((1,), dtype=torch.int64, device=dev)
    kw = torch.zeros((1, 2), dtype=torch.int32, device=dev)
    step_tok = torch.tensor([42], dtype=torch.int32, device=dev)
    step_hid = torch.randn((1, 8192), dtype=torch.float16, device=dev)
    out_draft = torch.zeros((16, 3), dtype=torch.int32, device=dev)
    next_hid = torch.zeros((16, 8192), dtype=torch.float16, device=dev)
    in_ids = torch.zeros((16,), dtype=torch.int32, device=dev)
    src_pos = torch.zeros((16,), dtype=torch.int64, device=dev)

    # PyTorch eager baseline for update_draft_inputs_cpu (AICPU index_put_ + 8 eager ops)
    def _py_commit():
        mtp_mod._safe_copy_col_2d_npu(out_draft, 1, step_tok, 1)
        src_pos[:1].add_(1)
        mtp_mod._safe_copy_1d_npu(in_ids, step_tok, 1)
        next_hid[:1].copy_(step_hid[:1])
        p = pos_in[:1]
        p.add_(1)
        p.clamp_max_(32767)
        s = seq_in[:1]
        s.add_(1)
        s.clamp_max_(32768)

    for _ in range(10):
        _py_commit()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    iters_py = 200
    for _ in range(iters_py):
        _py_commit()
    torch.npu.synchronize()
    py_commit_us = (time.perf_counter() - t0) * 1e6 / iters_py
    print(f"[BENCH] PyTorch eager update_draft_inputs_cpu (B=1): {py_commit_us:.1f} us/step", flush=True)

    # Reset pos_in / seq_in before AscendC bench
    seq_in.fill_(128)
    pos_in.fill_(127)
    stream = int(torch.npu.current_stream().npu_stream)
    for _ in range(20):
        lib.launch_qsa_mtp_prepare_draft_step_310p(
            stream, int(seq_in.data_ptr()), int(pos_in.data_ptr()),
            int(bt_main.data_ptr()), int(bt_raw.data_ptr()), int(bt_comp.data_ptr()),
            int(cur_step.data_ptr()), int(main_s32.data_ptr()), 0,
            int(raw_seq.data_ptr()), int(raw_qsl.data_ptr()), int(raw_t2r.data_ptr()),
            int(raw_lp.data_ptr()), int(raw_vis.data_ptr()), int(raw_slot.data_ptr()),
            0, 0, 0, 0, int(comp_vis.data_ptr()), int(comp_slot.data_ptr()), int(kw.data_ptr()),
            1, 1, 1, 1, 256, 256, 128, 1, 1, 8, 256, 256, 32, 4, 128, 1, 0,
        )
        lib.launch_qsa_mtp_commit_draft_step_310p(
            stream, int(step_tok.data_ptr()), int(step_hid.data_ptr()),
            int(out_draft.data_ptr()), int(next_hid.data_ptr()),
            int(in_ids.data_ptr()), int(src_pos.data_ptr()),
            int(pos_in.data_ptr()), int(seq_in.data_ptr()),
            1, 1, 3, 8192, 1, 1, 32768,
        )
    torch.npu.synchronize()
    t0 = time.perf_counter()
    iters = 500
    for _ in range(iters):
        lib.launch_qsa_mtp_prepare_draft_step_310p(
            stream, int(seq_in.data_ptr()), int(pos_in.data_ptr()),
            int(bt_main.data_ptr()), int(bt_raw.data_ptr()), int(bt_comp.data_ptr()),
            int(cur_step.data_ptr()), int(main_s32.data_ptr()), 0,
            int(raw_seq.data_ptr()), int(raw_qsl.data_ptr()), int(raw_t2r.data_ptr()),
            int(raw_lp.data_ptr()), int(raw_vis.data_ptr()), int(raw_slot.data_ptr()),
            0, 0, 0, 0, int(comp_vis.data_ptr()), int(comp_slot.data_ptr()), int(kw.data_ptr()),
            1, 1, 1, 1, 256, 256, 128, 1, 1, 8, 256, 256, 32, 4, 128, 1, 0,
        )
        lib.launch_qsa_mtp_commit_draft_step_310p(
            stream, int(step_tok.data_ptr()), int(step_hid.data_ptr()),
            int(out_draft.data_ptr()), int(next_hid.data_ptr()),
            int(in_ids.data_ptr()), int(src_pos.data_ptr()),
            int(pos_in.data_ptr()), int(seq_in.data_ptr()),
            1, 1, 3, 8192, 1, 1, 32768,
        )
    torch.npu.synchronize()
    us = (time.perf_counter() - t0) * 1e6 / iters
    print(f"[BENCH] AscendC MTP prepare+commit pair (B=1): {us:.1f} us/step", flush=True)


def test_qsa_build_metadata_edge_cases() -> None:
    """Verify fixed launch_qsa_build_metadata_310p on real 310P3 hardware."""
    from qwen4.patches import qsa_310p as qsa_mod

    lib = qsa_mod._load_qsa_ascendc_lib()
    assert lib is not None and hasattr(lib, "launch_qsa_build_metadata_310p")
    dev = torch.device("npu:0")

    # 1. Empty-row block_table (0, 4) with num_reqs=0, num_tokens=0, non-empty k_work
    kw = torch.full((4, 2), 99, dtype=torch.int32, device=dev)
    stream = int(torch.npu.current_stream().npu_stream)
    rc = lib.launch_qsa_build_metadata_310p(
        stream, 0, 0, 0, 0, 0, 0, 0, 0, int(kw.data_ptr()),
        0, 0, 0, 0, 0, 0, 32, 4, 0, 0, 4, 4,
    )
    assert rc == 0
    torch.npu.synchronize()
    assert torch.equal(kw, torch.full((4, 2), -1, dtype=torch.int32, device=dev)), f"kw empty-batch mismatch: {kw}"

    # 2. B=4 mixed lengths up to 32768 (compressed key cache + k_work)
    num_reqs, num_tokens = 4, 8
    qsl = torch.tensor([0, 2, 4, 6, 8], dtype=torch.int32, device=dev)
    seq_lens = torch.tensor([4, 128, 513, 32768], dtype=torch.int32, device=dev)
    c_sm = torch.tensor([10, 11, 20, -1, 30, 31, 40, 41], dtype=torch.int64, device=dev)
    bt = torch.randint(1, 300, (4, 260), dtype=torch.int32, device=dev)
    t2r = torch.zeros((16,), dtype=torch.int32, device=dev)
    lp = torch.zeros((16,), dtype=torch.int64, device=dev)
    vis = torch.zeros((16,), dtype=torch.int32, device=dev)
    sm = torch.zeros((16,), dtype=torch.int64, device=dev)
    kw2 = torch.zeros((16, 2), dtype=torch.int32, device=dev)
    stream = int(torch.npu.current_stream().npu_stream)
    rc = lib.launch_qsa_build_metadata_310p(
        stream,
        int(qsl.data_ptr()), int(seq_lens.data_ptr()), int(c_sm.data_ptr()), int(bt.data_ptr()),
        int(t2r.data_ptr()), int(lp.data_ptr()), int(vis.data_ptr()), int(sm.data_ptr()), int(kw2.data_ptr()),
        num_reqs, num_tokens, num_tokens, 16, int(bt.stride(0)), int(bt.shape[1]),
        32, 4, 0, 1, 8, 16,
    )
    assert rc == 0
    torch.npu.synchronize()
    assert t2r[:8].cpu().tolist() == [0, 0, 1, 1, 2, 2, 3, 3], f"t2r={t2r[:8].cpu().tolist()}"
    assert lp[:8].cpu().tolist() == [2, 3, 126, 127, 511, 512, 32766, 32767], f"lp={lp[:8].cpu().tolist()}"
    assert vis[:8].cpu().tolist() == [0, 1, 31, 32, 128, 128, 8191, 8192], f"vis={vis[:8].cpu().tolist()}"
    assert sm[3].item() == -1  # masked by c_sm[3] == -1
    assert sm[1].item() >= 0 and sm[4].item() >= 0 and sm[7].item() >= 0
    assert sm[0].item() == -1 and sm[5].item() == -1 and sm[6].item() == -1
    assert kw2[:4].cpu().tolist() == [[0, 0], [1, 0], [2, 0], [3, 0]]
    assert kw2[4:8].cpu().tolist() == [[-1, -1]] * 4
    print("[PASS] launch_qsa_build_metadata_310p (empty-batch k_work, B=4 32K, common_slot mask)", flush=True)


def main() -> None:
    torch.npu.set_device(0)
    lib = mtp_mod._get_mtp_draft_ascendc_lib()
    assert lib is not None, "Failed to load libqsa_ascendc_310p.so with MTP draft symbols; rebuild via build_all_310p.sh"
    test_prepare_decode_inputs(lib)
    test_prepare_draft_step(lib)
    test_commit_draft_step(lib)
    test_qsa_build_metadata_edge_cases()
    test_ple_conv_spec()
    bench(lib)
    print("ALL TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
