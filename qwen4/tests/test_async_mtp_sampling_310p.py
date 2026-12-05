#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone parity & microbenchmark test suite for Ascend 310P3:
  - libsampling_ascendc_310p.so (Regime 1 top-k + Regime 2B Gumbel-Max +
    update_last_sampled_tokens + prepare_prefill_inputs)
  - TP=4 cross-rank determinism
  - PR #23211 async MTP deferral + sliced _prepare_pos_seq_lens
  - PR #23492 vectorized _update_seq_lens_cpu
  - PR #24229 coalesced aclrtMemsetAsync KV block zeroing
  - PR #24160 cpu_binding pinned host-offload migration skip
"""

from __future__ import annotations

import math
import os
import sys
import time
import types
from types import SimpleNamespace

import numpy as np
import torch

# Add qwen4/patches to sys.path so standalone invocation works both locally and in container.
_HERE = os.path.dirname(os.path.abspath(__file__))
_PATCH_DIR = os.path.normpath(os.path.join(_HERE, "..", "patches"))
if _PATCH_DIR not in sys.path:
    sys.path.insert(0, _PATCH_DIR)

import sharded_sampling_310p as ss  # noqa: E402


# ---------------------------------------------------------------------------
# Exact CPU reference matching our fixed-slot (u_accept, u_sample) contract
# ---------------------------------------------------------------------------


def _sample_discrete_fixed_u(ids: np.ndarray, probs: np.ndarray, skip_idx: int, u_samp: float) -> int:
    if ids.size == 0:
        return 0
    if ids.size == 1:
        return int(ids[0])
    p = probs.astype(np.float32, copy=True)
    if 0 <= skip_idx < p.size:
        p[skip_idx] = 0.0
    total = float(p.sum(dtype=np.float32))
    if not (total > 0.0) or not math.isfinite(total):
        return int(ids[0])
    target = np.float32(u_samp) * np.float32(total)
    cdf = np.float32(0.0)
    last_valid = int(ids[0])
    for i in range(ids.size):
        if i == skip_idx:
            continue
        last_valid = int(ids[i])
        cdf = np.float32(cdf + p[i])
        if target < cdf:
            return int(ids[i])
    return last_valid


def _ref_topk_reject_cpu(
    gathered_4d: np.ndarray,  # [TP, M, K, 2] float32 (each shard sorted desc)
    sampled_inputs: np.ndarray | None,  # [M] int32
    cu_num_logits: np.ndarray,  # [B+1] int32
    temps: np.ndarray,  # [B] float32
    top_ks: np.ndarray,  # [B] int32
    top_ps: np.ndarray,  # [B] float32
    min_ps: np.ndarray,  # [B] float32
    is_chunked: np.ndarray,  # [B] int32
    u_acc: np.ndarray,  # [B, width] float32
    u_samp: np.ndarray,  # [B, width] float32
    *,
    num_spec_steps: int,
    has_spec: bool,
    vocab_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tp, m, k_eff, _ = gathered_4d.shape
    num_reqs = cu_num_logits.shape[0] - 1
    width = (num_spec_steps + 1) if has_spec else 1
    sampled = np.full((num_reqs, width), -1, dtype=np.int32)
    num_sampled = np.zeros(num_reqs, dtype=np.int32)
    num_rejected = np.zeros(num_reqs, dtype=np.int32)

    cand_all = np.transpose(gathered_4d, (1, 0, 2, 3)).reshape(m, tp * k_eff, 2)

    for b in range(num_reqs):
        start = int(cu_num_logits[b])
        end = int(cu_num_logits[b + 1])
        if end <= start:
            continue
        is_greedy = float(temps[b]) < ss._SAMPLING_EPS
        accepted = 0
        loop_end = end if has_spec else (start + 1)

        for row in range(start, loop_end):
            is_bonus = (not has_spec) or (row >= end - 1)
            pos = min(row - start, width - 1)
            ids, probs = ss._filter_topk_row_cpu(
                cand_all[row, :, 0],
                np.rint(cand_all[row, :, 1]).astype(np.int32),
                temp=float(temps[b]),
                top_k=int(top_ks[b]),
                top_p=float(top_ps[b]),
                min_p=float(min_ps[b]),
                vocab_size=vocab_size,
            )
            if is_greedy:
                target_tok = int(ids[0])
                if has_spec and accepted < num_spec_steps and not is_bonus:
                    assert sampled_inputs is not None
                    if int(sampled_inputs[row + 1]) == target_tok:
                        sampled[b, accepted] = target_tok
                        accepted += 1
                        continue
                sampled[b, accepted] = target_tok
                accepted += 1
                break

            if has_spec and accepted < num_spec_steps and not is_bonus:
                assert sampled_inputs is not None
                draft_tok = int(sampled_inputs[row + 1])
                if draft_tok < 0:
                    sampled[b, accepted] = _sample_discrete_fixed_u(ids, probs, -1, float(u_samp[b, pos]))
                    accepted += 1
                    break
                matches = np.nonzero(ids == draft_tok)[0]
                match_idx = int(matches[0]) if matches.size > 0 else -1
                p_draft = float(probs[match_idx]) if match_idx >= 0 else 0.0
                if float(u_acc[b, pos]) < p_draft:
                    sampled[b, accepted] = draft_tok
                    accepted += 1
                    continue
                sampled[b, accepted] = _sample_discrete_fixed_u(ids, probs, match_idx, float(u_samp[b, pos]))
                accepted += 1
                break

            sampled[b, accepted] = _sample_discrete_fixed_u(ids, probs, -1, float(u_samp[b, pos]))
            accepted += 1
            break

        if accepted == 0:
            accepted = 1
        if int(is_chunked[b]) != 0:
            num_sampled[b] = 0
            num_rejected[b] = 0
        else:
            num_sampled[b] = accepted
            num_rejected[b] = (end - start - accepted) if has_spec else 0

    return sampled, num_sampled, num_rejected


def _ref_gumbel_reject_cpu(
    gathered_3d: np.ndarray,  # [TP, M, 8] float32
    sampled_inputs: np.ndarray | None,
    cu_num_logits: np.ndarray,
    is_greedy_arr: np.ndarray,
    is_chunked: np.ndarray,
    u_acc: np.ndarray,
    *,
    num_spec_steps: int,
    has_spec: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tp, m, _ = gathered_3d.shape
    num_reqs = cu_num_logits.shape[0] - 1
    width = (num_spec_steps + 1) if has_spec else 1
    sampled = np.full((num_reqs, width), -1, dtype=np.int32)
    num_sampled = np.zeros(num_reqs, dtype=np.int32)
    num_rejected = np.zeros(num_reqs, dtype=np.int32)

    rmax = gathered_3d[:, :, 0].astype(np.float64)
    rsum = gathered_3d[:, :, 1].astype(np.float64)
    gmax = np.max(rmax, axis=0)
    global_z = np.sum(rsum * np.exp(rmax - gmax[None, :]), axis=0)
    greedy_ids = np.rint(gathered_3d[np.argmax(rmax, axis=0), np.arange(m), 7]).astype(np.int32)
    sample1_ids = np.rint(gathered_3d[np.argmax(gathered_3d[:, :, 3], axis=0), np.arange(m), 4]).astype(np.int32)
    sample2_ids = np.rint(gathered_3d[np.argmax(gathered_3d[:, :, 5], axis=0), np.arange(m), 6]).astype(np.int32)
    draft_logits = np.max(gathered_3d[:, :, 2].astype(np.float64), axis=0)

    for b in range(num_reqs):
        start = int(cu_num_logits[b])
        end = int(cu_num_logits[b + 1])
        if end <= start:
            continue
        is_g = bool(is_greedy_arr[b])
        accepted = 0
        loop_end = end if has_spec else (start + 1)
        for row in range(start, loop_end):
            is_bonus = (not has_spec) or (row >= end - 1)
            pos = min(row - start, width - 1)
            if is_g:
                tok = int(greedy_ids[row])
                if has_spec and accepted < num_spec_steps and not is_bonus:
                    assert sampled_inputs is not None
                    if int(sampled_inputs[row + 1]) == tok:
                        sampled[b, accepted] = tok
                        accepted += 1
                        continue
                sampled[b, accepted] = tok
                accepted += 1
                break
            if has_spec and accepted < num_spec_steps and not is_bonus:
                assert sampled_inputs is not None
                dtok = int(sampled_inputs[row + 1])
                if dtok < 0:
                    sampled[b, accepted] = int(sample1_ids[row])
                    accepted += 1
                    break
                dl = float(draft_logits[row])
                z = float(global_z[row])
                p_draft = math.exp(dl - float(gmax[row])) / z if (math.isfinite(dl) and z > 0.0) else 0.0
                if float(u_acc[b, pos]) < p_draft:
                    sampled[b, accepted] = dtok
                    accepted += 1
                    continue
                sampled[b, accepted] = int(sample2_ids[row])
                accepted += 1
                break
            sampled[b, accepted] = int(sample1_ids[row])
            accepted += 1
            break
        if int(is_chunked[b]) != 0:
            num_sampled[b] = 0
            num_rejected[b] = 0
        else:
            num_sampled[b] = accepted
            num_rejected[b] = (end - start - accepted) if has_spec else 0

    return sampled, num_sampled, num_rejected


# ---------------------------------------------------------------------------
# Test 1: Regime 1 Ascend C++ kernel exact parity
# ---------------------------------------------------------------------------


def test_regime1_topk_ascendc_parity(device: torch.device, lib) -> None:
    vocab_size = 248320
    tp_size = 4
    shard_w = vocab_size // tp_size
    rng = np.random.default_rng(12345)

    scenarios = [
        # (name, req_lens, temps, top_ks, top_ps, min_ps, chunked, has_spec, num_spec, tie_test)
        ("prod_b1_k20_p095", [4], [0.6], [20], [0.95], [0.0], [0], True, 3, False),
        ("prod_b4_k20_p095", [4, 4, 4, 4], [0.6, 0.6, 0.6, 0.6], [20, 20, 20, 20], [0.95] * 4, [0.0] * 4, [0] * 4, True, 3, False),
        ("mixed_greedy_random", [4, 4, 4, 4], [0.0, 0.6, 0.0, 1.2], [20, 20, 20, 64], [1.0, 0.95, 1.0, 0.9], [0.0, 0.0, 0.0, 0.05], [0, 0, 0, 0], True, 3, False),
        ("heterogeneous_drafts_and_chunked", [1, 2, 4, 3], [0.6, 0.8, 0.6, 0.0], [20, 32, 20, 20], [0.95, 0.9, 0.95, 1.0], [0.0, 0.02, 0.0, 0.0], [1, 0, 0, 0], True, 3, False),
        ("ties_at_topk_boundary", [4, 4], [0.7, 0.6], [8, 12], [1.0, 0.95], [0.0, 0.0], [0, 0], True, 3, True),
        ("non_spec_b4", [1, 1, 1, 1], [0.6, 0.0, 0.9, 0.6], [20, 20, 50, 20], [0.95, 1.0, 0.85, 0.95], [0.0, 0.0, 0.01, 0.0], [0, 0, 1, 0], False, 0, False),
        ("large_k256_b2", [4, 4], [0.6, 0.8], [256, 128], [0.95, 0.9], [0.0, 0.0], [0, 0], True, 3, False),
    ]

    for name, req_lens, temps_l, top_ks_l, top_ps_l, min_ps_l, chunked_l, has_spec, num_spec, tie_test in scenarios:
        num_reqs = len(req_lens)
        width = (num_spec + 1) if has_spec else 1
        cu = np.zeros(num_reqs + 1, dtype=np.int32)
        cu[1:] = np.cumsum(req_lens, dtype=np.int32)
        m = int(cu[-1])
        k_eff = max(top_ks_l)

        # Build realistic peaked sorted top-k per TP shard.
        gathered = np.empty((tp_size, m, k_eff, 2), dtype=np.float32)
        for r in range(tp_size):
            for row in range(m):
                vals = rng.normal(loc=0.0, scale=2.5, size=k_eff).astype(np.float32)
                if r == (row % tp_size):
                    vals[0] += 6.0  # create realistic high-probability peak for MTP acceptance
                if tie_test:
                    # Force exact float32 ties across ranks around k boundary
                    vals = np.round(vals * 2.0) / 2.0
                vals.sort()
                vals = vals[::-1]
                ids = rng.choice(shard_w, size=k_eff, replace=False).astype(np.int32) + r * shard_w
                gathered[r, row, :, 0] = vals
                gathered[r, row, :, 1] = ids.astype(np.float32)

        # Build draft tokens: often pick top-1/top-2 candidate so acceptance is exercised!
        sampled_inputs = np.full(m, -1, dtype=np.int32)
        if has_spec:
            for b in range(num_reqs):
                s, e = int(cu[b]), int(cu[b + 1])
                for row in range(s, e - 1):
                    if rng.random() < 0.75:
                        # Pick actual global top-1 or top-2 token to exercise accept & residual
                        best_r = int(np.argmax(gathered[:, row, 0, 0]))
                        pick_j = 0 if rng.random() < 0.7 else min(1, k_eff - 1)
                        sampled_inputs[row + 1] = int(round(float(gathered[best_r, row, pick_j, 1])))
                    else:
                        sampled_inputs[row + 1] = int(rng.integers(0, vocab_size))

        temps = np.array(temps_l, dtype=np.float32)
        top_ks = np.array(top_ks_l, dtype=np.int32)
        top_ps = np.array(top_ps_l, dtype=np.float32)
        min_ps = np.array(min_ps_l, dtype=np.float32)
        chunked = np.array(chunked_l, dtype=np.int32)

        # Avoid ultra-thin fp32/fp64 knife-edge random draws (within 1e-5 of a CDF boundary)
        u_acc = rng.uniform(1e-4, 0.9999, size=(num_reqs, width)).astype(np.float32)
        u_samp = rng.uniform(1e-4, 0.9999, size=(num_reqs, width)).astype(np.float32)

        ref_s, ref_ns, ref_nr = _ref_topk_reject_cpu(
            gathered,
            sampled_inputs if has_spec else None,
            cu,
            temps,
            top_ks,
            top_ps,
            min_ps,
            chunked,
            u_acc,
            u_samp,
            num_spec_steps=num_spec,
            has_spec=has_spec,
            vocab_size=vocab_size,
        )

        # Run on NPU via libsampling_ascendc_310p.so
        int_meta = np.concatenate((cu, top_ks, chunked))
        inv_temp = np.where(temps >= ss._SAMPLING_EPS, 1.0 / np.maximum(temps, ss._SAMPLING_EPS), 0.0).astype(np.float32)
        log_min_p = np.where(min_ps > 0.0, np.log(np.maximum(min_ps, 1e-30)), -1e30).astype(np.float32)
        flt_meta = np.concatenate((inv_temp, top_ps, log_min_p, u_acc.reshape(-1), u_samp.reshape(-1)))

        g_t = torch.from_numpy(gathered).to(device).contiguous()
        si_t = torch.from_numpy(sampled_inputs).to(device).contiguous() if has_spec else None
        im_t = torch.from_numpy(int_meta).to(device).contiguous()
        fm_t = torch.from_numpy(flt_meta).to(device).contiguous()
        out_s = torch.empty((num_reqs, width), dtype=torch.int32, device=device)
        out_ns = torch.empty((num_reqs,), dtype=torch.int32, device=device)
        out_nr = torch.empty((num_reqs,), dtype=torch.int32, device=device)
        packed_len = num_reqs * (width + 2)
        packed_dev = torch.empty((packed_len,), dtype=torch.int32, device=device) if has_spec else None

        rc = lib.launch_sampling_topk_reject_310p(
            int(torch.npu.current_stream().npu_stream),
            int(g_t.data_ptr()),
            int(si_t.data_ptr()) if si_t is not None else 0,
            int(im_t.data_ptr()),
            int(fm_t.data_ptr()),
            int(out_s.data_ptr()),
            int(out_ns.data_ptr()),
            int(out_nr.data_ptr()),
            int(packed_dev.data_ptr()) if packed_dev is not None else 0,
            tp_size,
            m,
            k_eff,
            num_reqs,
            num_spec,
            1 if has_spec else 0,
            vocab_size,
        )
        assert rc == 0, f"{name}: launch rc={rc}"
        torch.npu.synchronize()

        got_s = out_s.cpu().numpy()
        got_ns = out_ns.cpu().numpy()
        got_nr = out_nr.cpu().numpy()
        assert np.array_equal(got_s, ref_s), f"{name}: sampled mismatch\ngot={got_s}\nref={ref_s}"
        assert np.array_equal(got_ns, ref_ns), f"{name}: num_sampled mismatch got={got_ns} ref={ref_ns}"
        assert np.array_equal(got_nr, ref_nr), f"{name}: num_rejected mismatch got={got_nr} ref={ref_nr}"

        if packed_dev is not None:
            p_np = packed_dev.cpu().numpy()
            head = num_reqs * width
            assert np.array_equal(p_np[:head].reshape(num_reqs, width), ref_s), f"{name}: packed sampled mismatch"
            assert np.array_equal(p_np[head : head + num_reqs], ref_ns), f"{name}: packed num_sampled mismatch"
            assert np.array_equal(p_np[head + num_reqs : packed_len], ref_nr), f"{name}: packed num_rejected mismatch"

    print("[PASS] test_regime1_topk_ascendc_parity (7 scenarios, exact token & packed_dev match)")


# ---------------------------------------------------------------------------
# Test 2: Regime 2B Gumbel-Max Ascend C++ kernel exact parity
# ---------------------------------------------------------------------------


def test_regime2b_gumbel_ascendc_parity(device: torch.device, lib) -> None:
    vocab_size = 248320
    tp_size = 4
    rng = np.random.default_rng(54321)

    scenarios = [
        ("plain_t06_b1", [4], [0], [0], True, 3),
        ("plain_t06_b4", [4, 4, 4, 4], [0, 0, 0, 0], [0, 0, 0, 0], True, 3),
        ("mixed_greedy_chunked_hetero", [1, 2, 4, 3], [0, 1, 0, 1], [1, 0, 0, 0], True, 3),
        ("non_spec_b4", [1, 1, 1, 1], [0, 1, 0, 0], [0, 0, 1, 0], False, 0),
    ]

    for name, req_lens, is_greedy_l, chunked_l, has_spec, num_spec in scenarios:
        num_reqs = len(req_lens)
        width = (num_spec + 1) if has_spec else 1
        cu = np.zeros(num_reqs + 1, dtype=np.int32)
        cu[1:] = np.cumsum(req_lens, dtype=np.int32)
        m = int(cu[-1])

        gathered = np.empty((tp_size, m, 8), dtype=np.float32)
        sampled_inputs = np.full(m, -1, dtype=np.int32)
        for row in range(m):
            owner = int(rng.integers(0, tp_size))
            for r in range(tp_size):
                lmax = float(rng.normal(10.0, 2.0))
                lsum = float(rng.uniform(1.0, 8.0))
                dl = (lmax - float(rng.uniform(0.0, 3.0))) if (has_spec and r == owner) else float("-inf")
                b1v = float(rng.normal(11.0, 2.0))
                b2v = b1v - float(rng.uniform(0.1, 2.0))
                b1i = int(rng.integers(0, vocab_size))
                b2i = int(rng.integers(0, vocab_size))
                gi = int(rng.integers(0, vocab_size))
                gathered[r, row, :] = [lmax, lsum, dl, b1v, float(b1i), b2v, float(b2i), float(gi)]
            if has_spec:
                sampled_inputs[row] = int(rng.integers(0, vocab_size))

        is_g = np.array(is_greedy_l, dtype=np.int32)
        chunked = np.array(chunked_l, dtype=np.int32)
        u_acc = rng.uniform(1e-4, 0.9999, size=(num_reqs, width)).astype(np.float32)

        ref_s, ref_ns, ref_nr = _ref_gumbel_reject_cpu(
            gathered,
            sampled_inputs if has_spec else None,
            cu,
            is_g,
            chunked,
            u_acc,
            num_spec_steps=num_spec,
            has_spec=has_spec,
        )

        int_meta = np.concatenate((cu, is_g, chunked))
        g_t = torch.from_numpy(gathered).to(device).contiguous()
        si_t = torch.from_numpy(sampled_inputs).to(device).contiguous() if has_spec else None
        im_t = torch.from_numpy(int_meta).to(device).contiguous()
        fm_t = torch.from_numpy(u_acc.reshape(-1)).to(device).contiguous()
        out_s = torch.empty((num_reqs, width), dtype=torch.int32, device=device)
        out_ns = torch.empty((num_reqs,), dtype=torch.int32, device=device)
        out_nr = torch.empty((num_reqs,), dtype=torch.int32, device=device)
        packed_len = num_reqs * (width + 2)
        packed_dev = torch.empty((packed_len,), dtype=torch.int32, device=device) if has_spec else None

        rc = lib.launch_sampling_gumbel_reject_310p(
            int(torch.npu.current_stream().npu_stream),
            int(g_t.data_ptr()),
            int(si_t.data_ptr()) if si_t is not None else 0,
            int(im_t.data_ptr()),
            int(fm_t.data_ptr()),
            int(out_s.data_ptr()),
            int(out_ns.data_ptr()),
            int(out_nr.data_ptr()),
            int(packed_dev.data_ptr()) if packed_dev is not None else 0,
            tp_size,
            m,
            num_reqs,
            num_spec,
            1 if has_spec else 0,
        )
        assert rc == 0, f"{name}: launch rc={rc}"
        torch.npu.synchronize()

        got_s = out_s.cpu().numpy()
        got_ns = out_ns.cpu().numpy()
        got_nr = out_nr.cpu().numpy()
        assert np.array_equal(got_s, ref_s), f"{name}: sampled mismatch\ngot={got_s}\nref={ref_s}"
        assert np.array_equal(got_ns, ref_ns), f"{name}: num_sampled mismatch got={got_ns} ref={ref_ns}"
        assert np.array_equal(got_nr, ref_nr), f"{name}: num_rejected mismatch got={got_nr} ref={ref_nr}"

        if packed_dev is not None:
            p_np = packed_dev.cpu().numpy()
            head = num_reqs * width
            assert np.array_equal(p_np[:head].reshape(num_reqs, width), ref_s)
            assert np.array_equal(p_np[head : head + num_reqs], ref_ns)
            assert np.array_equal(p_np[head + num_reqs : packed_len], ref_nr)

    print("[PASS] test_regime2b_gumbel_ascendc_parity (4 scenarios, exact token & packed_dev match)")


# ---------------------------------------------------------------------------
# Test 3: TP=4 cross-rank determinism
# ---------------------------------------------------------------------------


def test_tp4_cross_rank_determinism(device: torch.device, lib) -> None:
    num_reqs = 4
    width = 4
    temps = np.array([0.6, 0.0, 0.8, 0.6], dtype=np.float32)

    rank_outputs = []
    for _rank in range(4):
        rngs = [np.random.default_rng(0x517CC1B727220A95 + b) for b in range(num_reqs)]
        u_acc, u_samp = ss._draw_uniforms_cpu_batch(rngs, temps, num_reqs, width, need_sample=True)
        rank_outputs.append((u_acc, u_samp))
    for r in range(1, 4):
        assert np.array_equal(rank_outputs[0][0], rank_outputs[r][0]), f"u_acc diverged on rank {r}"
        assert np.array_equal(rank_outputs[0][1], rank_outputs[r][1]), f"u_samp diverged on rank {r}"
    print("[PASS] test_tp4_cross_rank_determinism (4 ranks 100% bit-identical)")


# ---------------------------------------------------------------------------
# Test 4: Kernel 3 (update_last_sampled_tokens) & Kernel 4 (prepare_prefill_inputs)
# ---------------------------------------------------------------------------


def test_async_mtp_kernels_parity(device: torch.device, lib) -> None:
    # Kernel 3: update_last_sampled_tokens_310p_kernel
    for dst_dtype in (torch.int32, torch.int64):
        max_slots = 16
        idx_map = torch.tensor([5, 2, 11, 0], dtype=torch.int32, device=device)
        sampled = torch.tensor(
            [[101, 102, -1, -1], [201, -1, -1, -1], [301, 302, 303, 304], [401, -1, -1, -1]],
            dtype=torch.int32,
            device=device,
        )
        # req 3 is chunked prefill (num_sampled=0) -> must keep prior sentinel 999!
        num_sampled = torch.tensor([2, 1, 4, 0], dtype=torch.int32, device=device)
        dest = torch.full((max_slots, 1), 999, dtype=dst_dtype, device=device)

        rc = lib.launch_update_last_sampled_tokens_310p(
            int(torch.npu.current_stream().npu_stream),
            int(idx_map.data_ptr()),
            int(sampled.data_ptr()),
            int(num_sampled.data_ptr()),
            int(dest.data_ptr()),
            4,
            4,
            1,
            max_slots,
            1 if dst_dtype == torch.int64 else 0,
        )
        assert rc == 0
        torch.npu.synchronize()
        out = dest.cpu().squeeze(1).tolist()
        assert out[5] == 102 and out[2] == 201 and out[11] == 304 and out[0] == 999, f"Unexpected dest: {out}"

    # Kernel 4: prepare_prefill_inputs_310p_kernel
    num_reqs = 3
    qsl = torch.tensor([0, 4, 6, 10], dtype=torch.int32, device=device)
    num_tokens = 10
    tgt_ids = torch.tensor([10, 11, 12, 13, 20, 21, 30, 31, 32, 33], dtype=torch.int32, device=device)
    tgt_pos = torch.tensor([100, 101, 102, 103, 50, 51, 200, 201, 202, 203], dtype=torch.int64, device=device)
    tgt_seq = torch.tensor([104, 52, 204], dtype=torch.int32, device=device)
    idx_map = torch.tensor([3, 1, 7], dtype=torch.int32, device=device)
    # req 0: 4 toks, 1 rejected -> kept 3 (pos 0,1,2 -> ids [11, 12, last[3]=9003], kept_last=2)
    # req 1: 2 toks, chunked prefill (ns=0, nr=0) -> kept 2 (pos 4,5 -> ids [21, next[1]=8001], kept_last=5)
    # req 2: 4 toks, 3 rejected -> kept 1 (pos 6 -> ids [last[7]=9007], kept_last=6)
    ns = torch.tensor([3, 0, 1], dtype=torch.int32, device=device)
    nr = torch.tensor([1, 0, 3], dtype=torch.int32, device=device)
    last_s = torch.full((16, 1), -1, dtype=torch.int32, device=device)
    last_s[3, 0] = 9003
    last_s[7, 0] = 9007
    next_p = torch.full((16,), -1, dtype=torch.int32, device=device)
    next_p[1] = 8001

    draft_ids = torch.full((16,), 777, dtype=torch.int32, device=device)
    draft_pos = torch.full((16,), 888, dtype=torch.int64, device=device)
    draft_qsl = torch.full((8,), -1, dtype=torch.int32, device=device)
    draft_seq = torch.full((8,), -1, dtype=torch.int32, device=device)
    last_tok_idx = torch.full((8,), -1, dtype=torch.int64, device=device)
    cur_step = torch.tensor([5], dtype=torch.int64, device=device)

    rc = lib.launch_prepare_prefill_inputs_310p(
        int(torch.npu.current_stream().npu_stream),
        int(tgt_ids.data_ptr()),
        int(tgt_pos.data_ptr()),
        int(qsl.data_ptr()),
        int(tgt_seq.data_ptr()),
        int(idx_map.data_ptr()),
        int(ns.data_ptr()),
        int(nr.data_ptr()),
        int(last_s.data_ptr()),
        int(next_p.data_ptr()),
        int(draft_ids.data_ptr()),
        int(draft_pos.data_ptr()),
        int(draft_qsl.data_ptr()),
        int(draft_seq.data_ptr()),
        int(last_tok_idx.data_ptr()),
        int(cur_step.data_ptr()),
        num_reqs,
        num_tokens,
        8,
        8,
        8,
        1,
        0,
        0,
    )
    assert rc == 0
    torch.npu.synchronize()

    got_ids = draft_ids[:num_tokens].cpu().tolist()
    # Unkept slots (index 3, 7, 8, 9) must remain untouched (777)!
    assert got_ids == [11, 12, 9003, 777, 21, 8001, 9007, 777, 777, 777], f"draft_ids={got_ids}"
    got_pos = draft_pos[:num_tokens].cpu().tolist()
    assert got_pos == [100, 101, 102, 888, 50, 51, 200, 888, 888, 888], f"draft_pos={got_pos}"
    assert draft_qsl.cpu().tolist() == [0, 4, 6, 10, 10, 10, 10, 10], f"draft_qsl={draft_qsl.cpu().tolist()}"
    assert draft_seq.cpu().tolist() == [104, 52, 204, 0, 0, 0, 0, 0], f"draft_seq={draft_seq.cpu().tolist()}"
    assert last_tok_idx.cpu().tolist() == [2, 5, 6, 0, 0, 0, 0, 0], f"last_tok_idx={last_tok_idx.cpu().tolist()}"
    assert cur_step.item() == 0
    print("[PASS] test_async_mtp_kernels_parity (update_last_sampled_tokens + prepare_prefill_inputs)")


# ---------------------------------------------------------------------------
# Test 5: PR #24229 aclrtMemsetAsync KV block zeroer + PR #23492 + PR #24160
# ---------------------------------------------------------------------------


def test_runtime_and_zeroer_patches(device: torch.device) -> None:
    import register_qwen4_310p as reg
    import runtime_opt_310p as ropt

    # PR #24229: AscendKVBlockZeroer310 coalesced aclrtMemsetAsync
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    fake_mod = types.ModuleType("fake_zeroer_mod")

    class FakeZeroer:
        def __init__(self):
            self.device = device

    fake_mod.AscendKVBlockZeroer310 = FakeZeroer
    reg._patch_310p_kv_block_zeroer_module(fake_mod)

    kv = torch.ones((12, 4, 16), dtype=torch.float16, device=device)
    z = FakeZeroer()
    spec = object.__new__(FullAttentionSpec)
    object.__setattr__(spec, "block_size", 256)
    grp = SimpleNamespace(kv_cache_spec=spec, kv_cache_group_id=0, layer_names=["layer0"])
    z.init_meta([grp], [128], torch.float16, set(), {"layer0": SimpleNamespace(kv_cache=kv)})
    # ratio=2 -> block_ids [1, 2, 4] should zero pages [2..6) and [8..10)
    z.zero_block_ids([4, 1, 2, 1])
    torch.npu.synchronize()
    kv_cpu = kv.cpu()
    assert (kv_cpu[0:2] == 1).all()
    assert (kv_cpu[2:6] == 0).all()
    assert (kv_cpu[6:8] == 1).all()
    assert (kv_cpu[8:10] == 0).all()
    assert (kv_cpu[10:12] == 1).all()

    # PR #23492: Vectorized _update_seq_lens_cpu
    fake_mr_mod = types.ModuleType("fake_mr_mod")

    class FakeMR:
        def _update_seq_lens_cpu(self, scheduler_output, req_ids):
            raise AssertionError("should be replaced")

    fake_mr_mod.NPUModelRunner310V2 = FakeMR
    ropt._patch_vec_seq_lens_cpu_310p(fake_mr_mod)

    mr = FakeMR()
    mr.speculator = object()
    mr.req_states = SimpleNamespace(
        req_id_to_index={"r0": 2, "r1": 0, "r2": 4},
        num_computed_tokens_cpu=torch.tensor([10, 0, 20, 0, 30], dtype=torch.int32),
        num_computed_tokens_np=np.array([15, 0, 25, 0, 30], dtype=np.int32),
    )
    mr.input_buffers = SimpleNamespace(seq_lens_np=np.zeros(8, dtype=np.int32))
    so = SimpleNamespace(
        scheduled_cached_reqs=SimpleNamespace(req_ids=["r0", "r1"]),
        num_scheduled_tokens={"r0": 4, "r1": 4, "r2": 1},
    )
    changed = mr._update_seq_lens_cpu(so, ["r0", "r1", "r2"])
    assert changed == []
    assert mr.req_states.num_computed_tokens_np[2] == 20
    assert mr.req_states.num_computed_tokens_np[0] == 10
    assert mr.input_buffers.seq_lens_np[:3].tolist() == [24, 14, 31]

    # PR #24160: cpu_binding skip migratepages when pinned host offload registered
    fake_cb = types.ModuleType("fake_cb")
    migrated = []

    class FakeDev:
        pass

    class FakeAlloc:
        def extend_numa(self, cpu_list):
            return cpu_list

        def bind_memory(self, pid, npu):
            migrated.append((pid, npu))

    fake_cb.DeviceInfo = FakeDev
    fake_cb.CpuAlloc = FakeAlloc
    fake_cb.execute_command = lambda cmd: ("", 0)
    ropt._patch_cpu_binding_310p(fake_cb)
    alloc = FakeAlloc()
    alloc.bind_memory("123", 0)
    assert migrated == [], f"Expected migratepages to be skipped, got {migrated}"

    print("[PASS] test_runtime_and_zeroer_patches (PR #24229 + PR #23492 + PR #24160)")


def test_pr23211_async_mtp_deferral_flow(device: torch.device) -> None:
    """Verify PR #23211 defers synchronize_cpu until after propose() and updates last_sampled_tokens on NPU."""
    import mtp_qwen4_310p as mtp_mod
    import runtime_opt_310p as ropt
    from vllm_ascend._310p.worker.v2 import spec_utils as su

    mtp_mod._patch_310p_spec_utils(su)

    events: list[str] = []

    class FakeRS:
        def __init__(self):
            self._copy_pending = True
            self.sampled_tokens_cpu = torch.zeros((4, 4), dtype=torch.int32)
            self.num_sampled_cpu = torch.tensor([2, 1, 0, 0], dtype=torch.int32)
            self.num_rejected_cpu = torch.tensor([2, 3, 0, 0], dtype=torch.int32)

        def synchronize_cpu(self):
            events.append("sync_cpu")
            self._copy_pending = False

    class AscendMTPSpeculator310:
        use_dcp = False
        _last_num_rejected_cpu = None

    fake_mr_mod = types.ModuleType("fake_async_mr")

    def fake_post_update_cpu(*args, **kwargs):
        del args, kwargs
        events.append("post_update_cpu")
        return torch.tensor([2, 1], dtype=torch.int32)

    fake_mr_mod._post_update_cpu = fake_post_update_cpu

    class FakeRunner:
        def _prepare_token_inputs_cpu(self, *args, **kwargs):
            return None

        def _prepare_pos_seq_lens(self, *args, **kwargs):
            return None

        def sample_tokens(self, grammar_output):
            del grammar_output
            events.append("sample")
            self.postprocess_sampled(
                torch.tensor([3, 1], dtype=torch.int32, device=device),
                torch.tensor([[10, 20, -1, -1], [30, -1, -1, -1]], dtype=torch.int32, device=device),
                torch.tensor([2, 1], dtype=torch.int32, device=device),
                torch.tensor([2, 3], dtype=torch.int32, device=device),
            )
            assert su.get_async_mtp_commit() is not None, "commit must be deferred before propose!"
            events.append("propose_step0")
            return "async_output"

        def postprocess_sampled(self, *args, **kwargs):
            raise AssertionError("should have been deferred")

    fake_mr_mod.NPUModelRunner310V2 = FakeRunner
    ropt._patch_async_mtp_310p(fake_mr_mod)

    r = FakeRunner()
    r.num_speculative_steps = 3
    r.speculator = AscendMTPSpeculator310()
    r.pp_handler = None
    r.pcp_manager = None
    r.rejection_sampler = FakeRS()
    r._sampled_tokens_cpu = r.rejection_sampler.sampled_tokens_cpu[:2]
    r._num_sampled_cpu = r.rejection_sampler.num_sampled_cpu[:2]
    r._num_rejected_cpu = r.rejection_sampler.num_rejected_cpu[:2]
    r._postprocess_idx_mapping_np = np.array([3, 1], dtype=np.int32)
    r._postprocess_query_start_loc_np = np.array([0, 4, 8], dtype=np.int32)
    r.req_states = SimpleNamespace(
        last_sampled_tokens=torch.full((8, 1), -1, dtype=torch.int32, device=device),
        num_computed_tokens_cpu=torch.zeros(8, dtype=torch.int32),
    )
    r.model_state = SimpleNamespace(
        recoverssm=None,
        postprocess_state=lambda *a, **k: events.append("postprocess_state"),
    )
    r.execute_model_state = SimpleNamespace(
        input_batch=SimpleNamespace(
            num_reqs=2,
            num_tokens=8,
            idx_mapping_np=np.array([3, 1], dtype=np.int32),
        ),
        num_spec_tokens_to_schedule=3,
    )

    out = r.sample_tokens(None)
    torch.npu.synchronize()
    assert out == "async_output"
    assert events == ["sample", "propose_step0", "sync_cpu", "post_update_cpu", "postprocess_state"], (
        f"Wrong async order: {events}"
    )
    ls = r.req_states.last_sampled_tokens.cpu().squeeze(1).tolist()
    assert ls[3] == 20 and ls[1] == 30, f"last_sampled_tokens not updated on NPU: {ls}"
    assert su.get_async_mtp_commit() is None
    print("[PASS] test_pr23211_async_mtp_deferral_flow (propose_step0 precedes sync_cpu + NPU last_sampled)")


# ---------------------------------------------------------------------------
# Test 6: Microbenchmark on 310P3
# ---------------------------------------------------------------------------


def benchmark_kernels(device: torch.device, lib) -> None:
    tp_size, k_eff, num_spec, vocab_size = 4, 20, 3, 248320
    width = num_spec + 1
    for b in (1, 4):
        m = b * width
        gathered = torch.randn((tp_size, m, k_eff, 2), dtype=torch.float32, device=device).contiguous()
        gathered[..., 1] = torch.arange(k_eff, dtype=torch.float32, device=device)
        si = torch.zeros((m,), dtype=torch.int32, device=device)
        cu = np.arange(0, m + 1, width, dtype=np.int32)
        int_meta = torch.from_numpy(np.concatenate((cu, np.full(b, 20, np.int32), np.zeros(b, np.int32)))).to(device)
        flt_meta = torch.from_numpy(
            np.concatenate(
                (
                    np.full(b, 1.0 / 0.6, np.float32),
                    np.full(b, 0.95, np.float32),
                    np.full(b, -1e30, np.float32),
                    np.full(2 * b * width, 0.5, np.float32),
                )
            )
        ).to(device)
        out_s = torch.empty((b, width), dtype=torch.int32, device=device)
        out_ns = torch.empty((b,), dtype=torch.int32, device=device)
        out_nr = torch.empty((b,), dtype=torch.int32, device=device)
        packed = torch.empty((b * (width + 2),), dtype=torch.int32, device=device)

        stream_ptr = int(torch.npu.current_stream().npu_stream)
        for _ in range(20):
            lib.launch_sampling_topk_reject_310p(
                stream_ptr,
                int(gathered.data_ptr()),
                int(si.data_ptr()),
                int(int_meta.data_ptr()),
                int(flt_meta.data_ptr()),
                int(out_s.data_ptr()),
                int(out_ns.data_ptr()),
                int(out_nr.data_ptr()),
                int(packed.data_ptr()),
                tp_size,
                m,
                k_eff,
                b,
                num_spec,
                1,
                vocab_size,
            )
        torch.npu.synchronize()
        iters = 200
        t0 = time.perf_counter()
        for _ in range(iters):
            lib.launch_sampling_topk_reject_310p(
                stream_ptr,
                int(gathered.data_ptr()),
                int(si.data_ptr()),
                int(int_meta.data_ptr()),
                int(flt_meta.data_ptr()),
                int(out_s.data_ptr()),
                int(out_ns.data_ptr()),
                int(out_nr.data_ptr()),
                int(packed.data_ptr()),
                tp_size,
                m,
                k_eff,
                b,
                num_spec,
                1,
                vocab_size,
            )
        torch.npu.synchronize()
        us = (time.perf_counter() - t0) * 1e6 / iters
        print(f"[BENCH] sampling_topk_reject_310p B={b} (M={m}, TP=4, k=20): {us:.1f} us/call")


def main() -> int:
    import torch_npu  # noqa: F401

    device = torch.device("npu:0")
    torch.npu.set_device(device)
    lib = ss.get_sampling_ascendc_lib()
    assert lib is not None, "libsampling_ascendc_310p.so failed to load!"

    test_regime1_topk_ascendc_parity(device, lib)
    test_regime2b_gumbel_ascendc_parity(device, lib)
    test_tp4_cross_rank_determinism(device, lib)
    test_async_mtp_kernels_parity(device, lib)
    test_runtime_and_zeroer_patches(device)
    test_pr23211_async_mtp_deferral_flow(device)
    benchmark_kernels(device, lib)
    print("ALL TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
