#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone single-card 310P3 verification & ABBA microbenchmark for Track D.

Build & run inside quay.io/ascend/vllm-ascend:v0.34.0rc1-310p on an idle card:
  bash qwen38_v2/csrc/build_dense_attn_27b_310p.sh qwen38_v2/csrc/v5_mm.cpp "$LAB/libv5_mm.so"
  bash qwen38_v2/csrc/build_dense_attn_27b_310p.sh qwen38_v2/csrc/v4_attention_split.cpp "$LAB/libv4_split.so"
  TASK_QUEUE_ENABLE=1 python3 -Bu qwen38_v2/tests/bench_track_d_npu.py \
    --v5-lib "$LAB/libv5_mm.so" --v4-lib "$LAB/libv4_split.so" --device 0
"""
from __future__ import annotations

import argparse
import ctypes as ct
from pathlib import Path
from statistics import median
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen38_v2.patches.v5_mm import repack_w4a8_device_weights
from qwen38_v2.scripts.repack_mlp_w4a8_310p import quantize_pack_group128_w4, unpack_dequant_group128_w4


def _abba_us(torch_mod, fn_a, fn_b, *, rounds: int = 3, iters: int = 12, unroll: int = 4) -> tuple[float, float]:
    graphs = []
    for fn in (fn_a, fn_b):
        for _ in range(3):
            fn()
        torch_mod.npu.synchronize()
        g = torch_mod.npu.NPUGraph()
        with torch_mod.npu.graph(g):
            for _ in range(unroll):
                fn()
        torch_mod.npu.synchronize()
        graphs.append(g)

    ev0 = torch_mod.npu.Event(enable_timing=True)
    ev1 = torch_mod.npu.Event(enable_timing=True)
    samples: list[list[float]] = [[], []]
    for g in graphs:
        for _ in range(2):
            g.replay()
    torch_mod.npu.synchronize()
    for idx in (0, 1, 1, 0) * rounds:
        ev0.record()
        for _ in range(iters):
            graphs[idx].replay()
        ev1.record()
        torch_mod.npu.synchronize()
        samples[idx].append(ev0.elapsed_time(ev1) * 1000.0 / (iters * unroll))
    return median(samples[0]), median(samples[1])


def verify_and_bench_v5_mm(v5_lib_path: Path, device: torch.device, rounds: int) -> None:
    import torch_npu as npu

    lib = ct.CDLL(str(v5_lib_path.resolve()))
    vp, u32 = ct.c_void_p, ct.c_uint32
    lib.launch_dense_v5_mm_ex.argtypes = [vp] * 6 + [u32] * 5
    lib.launch_dense_v5_mm_ex.restype = ct.c_int
    lib.launch_dense_v5_w4a8_mm.argtypes = [vp] * 6 + [u32] * 4
    lib.launch_dense_v5_w4a8_mm.restype = ct.c_int

    print("=== [1/4] Verifying v5_mm W8A8 M=8,16,32 bitwise parity & ABBA latency ===", flush=True)
    w8_shapes = [("gate_up", 5120, 8704), ("down", 4352, 5120), ("qkvz", 5120, 4096), ("out", 1536, 5120)]
    for name, k, n in w8_shapes:
        torch.manual_seed(3800 + k + n)
        w_cpu = torch.randint(-128, 128, (n, k), dtype=torch.int8)
        ws_cpu = torch.empty(n, dtype=torch.float32).uniform_(1e-4, 2e-3)
        w_nz = npu.npu_format_cast(w_cpu.to(device), 29).T
        ws_dev = ws_cpu.to(device)
        for m in (8, 16, 32):
            x_cpu = torch.randint(-127, 128, (m, k), dtype=torch.int8)
            pad_cpu = torch.zeros((m, 8), dtype=torch.float32)
            pad_cpu[:, 0].uniform_(1e-5, 0.03)
            q_nz = npu.npu_format_cast(x_cpu.to(device), 29)
            pad_dev = pad_cpu.to(device)
            xs_dev = pad_dev[:, 0]

            ref = npu.npu_quant_matmul(q_nz, w_nz, ws_dev, pertoken_scale=xs_dev, output_dtype=torch.float16)
            out = torch.empty((m, n), dtype=torch.float16, device=device)
            rc = lib.launch_dense_v5_mm_ex(
                int(torch.npu.current_stream().npu_stream),
                q_nz.data_ptr(), w_nz.data_ptr(), ws_dev.data_ptr(), xs_dev.data_ptr(), out.data_ptr(),
                m, k, n, 0, 8,
            )
            if rc != 0:
                raise RuntimeError(f"launch_dense_v5_mm_ex failed rc={rc} ({name} M={m})")
            torch.npu.synchronize()
            diff_bits = int((ref.cpu().view(torch.uint16) != out.cpu().view(torch.uint16)).sum().item())
            if diff_bits != 0:
                raise AssertionError(f"W8A8 {name} M={m} had {diff_bits} bitwise mismatches vs npu_quant_matmul")

            def _run_stock():
                return npu.npu_quant_matmul(q_nz, w_nz, ws_dev, pertoken_scale=xs_dev, output_dtype=torch.float16)

            def _run_cand():
                s = int(torch.npu.current_stream().npu_stream)
                lib.launch_dense_v5_mm_ex(
                    s, q_nz.data_ptr(), w_nz.data_ptr(), ws_dev.data_ptr(), xs_dev.data_ptr(),
                    out.data_ptr(), m, k, n, 0, 8,
                )
                return out

            us_a, us_b = _abba_us(torch, _run_stock, _run_cand, rounds=rounds)
            print(f"  [W8A8 OK] {name:7s} M={m:2d}: diff_bits=0 stock_us={us_a:.2f} -> v5_us={us_b:.2f}", flush=True)

    print("=== [2/4] Verifying v5_mm Group-128 MLP W4A8 (Decode M=8,16,32 & Prefill M=1,45,512) ===", flush=True)
    for name, k, n in [("gate_up", 5120, 8704), ("down", 4352, 5120)]:
        torch.manual_seed(4800 + k + n)
        w_fp32 = torch.randn(n, k, dtype=torch.float32) * 0.03
        w_pack_cpu, ws_grp_cpu = quantize_pack_group128_w4(w_fp32, grid_steps=9)
        q_i8_cpu, _ = unpack_dequant_group128_w4(w_pack_cpu, ws_grp_cpu)
        w_fr_cpu, ws_gn_cpu = repack_w4a8_device_weights(w_pack_cpu, ws_grp_cpu)
        w_fr_dev = w_fr_cpu.to(device)
        ws_gn_dev = ws_gn_cpu.to(device)

        # Also prepare W8A8 baseline tensor for direct Decode ABBA latency comparison
        w8_nz = npu.npu_format_cast(q_i8_cpu.to(device), 29).T
        ws8_dev = ws_gn_dev[0].contiguous()

        for m in (8, 16, 32, 1, 45, 512):
            x_cpu = torch.randint(-127, 128, (m, k), dtype=torch.int8)
            xs_stride = 8 if m <= 32 else 1
            pad_cpu = torch.zeros((m, 8), dtype=torch.float32) if xs_stride == 8 else torch.zeros((((m + 7) // 8) * 8,), dtype=torch.float32)
            xs_vals = torch.empty(m, dtype=torch.float32).uniform_(1e-4, 0.02)
            if xs_stride == 8:
                pad_cpu[:, 0] = xs_vals
            else:
                pad_cpu[:m] = xs_vals

            # Exact CPU Cube INT32 + FP32 group-scale accumulation oracle
            acc = torch.zeros((m, n), dtype=torch.float32)
            for g in range(k // 128):
                dot_g = (x_cpu[:, g * 128 : (g + 1) * 128].int() @ q_i8_cpu[:, g * 128 : (g + 1) * 128].int().T).float()
                acc = acc + (dot_g * ws_gn_cpu[g].unsqueeze(0))
            oracle = (acc * xs_vals.unsqueeze(1)).to(torch.float16)

            q_nz = npu.npu_format_cast(x_cpu.to(device), 29)
            pad_dev = pad_cpu.to(device)
            xs_dev = pad_dev[:, 0] if xs_stride == 8 else pad_dev[:m]
            out = torch.empty((m, n), dtype=torch.float16, device=device)
            rc = lib.launch_dense_v5_w4a8_mm(
                int(torch.npu.current_stream().npu_stream),
                q_nz.data_ptr(), w_fr_dev.data_ptr(), ws_gn_dev.data_ptr(), xs_dev.data_ptr(),
                out.data_ptr(), m, k, n, xs_stride,
            )
            if rc != 0:
                raise RuntimeError(f"launch_dense_v5_w4a8_mm failed rc={rc} ({name} M={m})")
            torch.npu.synchronize()
            diff_bits = int((oracle.view(torch.uint16) != out.cpu().view(torch.uint16)).sum().item())
            if diff_bits != 0:
                max_err = (oracle.float() - out.cpu().float()).abs().max().item()
                raise AssertionError(f"W4A8 {name} M={m} mismatch vs Cube oracle: diff_bits={diff_bits} max_err={max_err}")
            if m in (8, 16, 32):
                def _run_w8():
                    return npu.npu_quant_matmul(q_nz, w8_nz, ws8_dev, pertoken_scale=xs_dev, output_dtype=torch.float16)

                def _run_w4():
                    s = int(torch.npu.current_stream().npu_stream)
                    lib.launch_dense_v5_w4a8_mm(
                        s, q_nz.data_ptr(), w_fr_dev.data_ptr(), ws_gn_dev.data_ptr(), xs_dev.data_ptr(),
                        out.data_ptr(), m, k, n, xs_stride,
                    )
                    return out

                us_w8, us_w4 = _abba_us(torch, _run_w8, _run_w4, rounds=rounds)
                print(
                    f"  [W4A8 OK] {name:7s} M={m:3d}: diff_bits=0 w8_us={us_w8:.2f} -> w4_us={us_w4:.2f} "
                    f"speedup={us_w8 / max(us_w4, 1e-6):.2f}x",
                    flush=True,
                )
            else:
                print(f"  [W4A8 OK] {name:7s} M={m:3d} (Prefill chunked): diff_bits=0", flush=True)


def _attn_fp32_ref(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, tree_bits: list[int] | None = None) -> torch.Tensor:
    """Exact CPU FP32 reference for single-request [Q, 6, 256] x [L, 1, 256] attention."""
    q_len, h, d = q.shape
    length = k.shape[0]
    tree_start = length - q_len
    logits = (q.reshape(q_len * h, d).float() @ k[:, 0, :].float().T) * 0.0625
    logits = logits.view(q_len, h, length)
    for qi in range(q_len):
        allow = tree_bits[qi] if tree_bits is not None else ((1 << (qi + 1)) - 1)
        for kj in range(q_len):
            if ((allow >> kj) & 1) == 0:
                logits[qi, :, tree_start + kj] = -float("inf")
    probs = torch.softmax(logits, dim=-1)
    return (probs.reshape(q_len * h, length) @ v[:, 0, :].float()).view(q_len, h, d)


def verify_and_bench_v4_split(v4_lib_path: Path, device: torch.device, rounds: int, length_100k: int) -> None:
    import torch_npu as npu

    lib = ct.CDLL(str(v4_lib_path.resolve()))
    vp, u32 = ct.c_void_p, ct.c_uint32
    lib.launch_dense_v4_split_batch.argtypes = [vp] * 10 + [u32] * 4
    lib.launch_dense_v4_split_batch.restype = ct.c_int
    lib.launch_dense_v4_quest_update_slots.argtypes = [vp] * 4 + [u32] * 3
    lib.launch_dense_v4_quest_update_slots.restype = ct.c_int
    lib.launch_dense_v4_split_quest.argtypes = [vp] * 14 + [u32] * 8
    lib.launch_dense_v4_split_quest.restype = ct.c_int
    lib.launch_dense_v4_int8_kv_update_slots.argtypes = [vp] * 8 + [u32] * 3
    lib.launch_dense_v4_int8_kv_update_slots.restype = ct.c_int
    lib.launch_dense_v4_split_int8.argtypes = [vp] * 14 + [u32] * 5
    lib.launch_dense_v4_split_int8.restype = ct.c_int

    block = 64
    d = 256
    max_pages = (length_100k + block - 1) // block + 64
    k_cache = npu.empty_with_format((max_pages, 16, 64, 16), dtype=torch.float16, device=device, acl_format=29)
    v_cache = npu.empty_with_format((max_pages, 16, 64, 16), dtype=torch.float16, device=device, acl_format=29)
    zero_page = torch.zeros((block, d), dtype=torch.float16, device=device)
    work = torch.empty((4 * 2 * 8, 48 * 258), dtype=torch.float32, device=device)

    # Zero-initialize physical cache
    z_init = torch.zeros((4096, 1, d), dtype=torch.float16, device=device)
    all_slots = torch.arange(max_pages * block, dtype=torch.int32, device=device)
    for st in range(0, max_pages * block, 4096):
        sl = all_slots[st : st + 4096]
        npu._npu_reshape_and_cache(key=z_init[: len(sl)], value=z_init[: len(sl)],
                                   key_cache=k_cache, value_cache=v_cache, slot_indices=sl)

    print("=== [3/4] Verifying v4_attention_split M=8,16,32 (B=1,2,4 & Q=8,16 + DDTree 16x16) ===", flush=True)
    parents = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 2, 5, 8, 1, 4, 7]
    ddtree_bits = []
    for node in range(16):
        c, bits = node, 0
        while c != -1:
            bits |= (1 << c)
            c = parents[c]
        ddtree_bits.append(bits)

    for num_reqs, q_len, use_tree in [(1, 8, False), (1, 16, False), (1, 16, True), (2, 8, False), (4, 8, False)]:
        torch.manual_seed(500 + num_reqs * 31 + q_len + int(use_tree))
        req_lens = [4131 + r * 317 for r in range(num_reqs)]
        table_cpu = torch.zeros((num_reqs, 3200), dtype=torch.int32)
        q_list, ref_list = [], []
        page_cursor = 0
        for r, L in enumerate(req_lens):
            n_pg = (L + block - 1) // block
            pages = torch.arange(page_cursor, page_cursor + n_pg, dtype=torch.int32)
            page_cursor += n_pg
            table_cpu[r, :n_pg] = pages
            q_r = torch.randn(q_len, 6, d, dtype=torch.float16)
            k_r = torch.randn(L, 1, d, dtype=torch.float16)
            v_r = torch.randn(L, 1, d, dtype=torch.float16)
            # Spike probe on last q_len tokens to detect any future/sibling KV leak!
            q_r[:, :, 0] = 12.0
            k_r[:, :, 0] = 0.0
            k_r[-q_len:, :, 0] = 10.0
            v_r[:, :, :q_len] = 0.0
            v_r[-q_len:, 0, :q_len] = torch.eye(q_len, dtype=torch.float16)
            slots = (pages[:, None] * block + torch.arange(block, dtype=torch.int32)).flatten()[:L]
            npu._npu_reshape_and_cache(
                key=k_r.to(device), value=v_r.to(device),
                key_cache=k_cache, value_cache=v_cache, slot_indices=slots.to(device),
            )
            q_list.append(q_r)
            ref_list.append(_attn_fp32_ref(q_r, k_r, v_r, ddtree_bits if use_tree else None))

        q_dev = torch.cat(q_list, dim=0).to(device).contiguous()
        ref_all = torch.cat(ref_list, dim=0)
        out_dev = torch.empty_like(q_dev)
        table_dev = table_cpu.to(device)
        len_dev = torch.tensor(req_lens, dtype=torch.int32, device=device)
        tree_dev = (
            torch.tensor([ddtree_bits] * num_reqs, dtype=torch.uint16, device=device).contiguous()
            if use_tree else None
        )
        rc = lib.launch_dense_v4_split_batch(
            int(torch.npu.current_stream().npu_stream),
            q_dev.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(),
            table_dev.data_ptr(), len_dev.data_ptr(), work.data_ptr(),
            out_dev.data_ptr(), zero_page.data_ptr(),
            tree_dev.data_ptr() if tree_dev is not None else 0,
            max_pages, table_dev.shape[1], num_reqs, q_len,
        )
        if rc != 0:
            raise RuntimeError(f"launch_dense_v4_split_batch failed rc={rc}")
        torch.npu.synchronize()
        actual = out_dev.cpu()
        max_err = (actual.float() - ref_all).abs().max().item()
        # Check exact zero in forbidden future / sibling marker lanes
        for r in range(num_reqs):
            sub = actual[r * q_len : (r + 1) * q_len, :, :q_len]
            for qi in range(q_len):
                allow = ddtree_bits[qi] if use_tree else ((1 << (qi + 1)) - 1)
                for kj in range(q_len):
                    if ((allow >> kj) & 1) == 0 and int(torch.count_nonzero(sub[qi, :, kj])):
                        raise AssertionError(f"KV leak at B={num_reqs} Q={q_len} tree={use_tree} q={qi} k={kj}")
        if max_err > 0.01:
            raise AssertionError(f"B={num_reqs} Q={q_len} tree={use_tree} max_err={max_err}")
        print(f"  [SplitBatch OK] B={num_reqs} Q={q_len:2d} M={num_reqs*q_len:2d} tree={int(use_tree)}: leak=0 max_err={max_err:.6g}", flush=True)

    print(f"=== [4/4] Verifying 100K ({length_100k} tok) Quest Top-256 & Native INT8 KV ===", flush=True)
    torch.manual_seed(2026)
    L = length_100k
    n_pg = (L + block - 1) // block
    pages = torch.randperm(n_pg, dtype=torch.int32)
    table_dev = torch.zeros((1, 3200), dtype=torch.int32)
    table_dev[0, :n_pg] = pages
    table_dev = table_dev.to(device)
    len_dev = torch.tensor([L], dtype=torch.int32, device=device)

    q_100k = (torch.randn(8, 6, d, dtype=torch.float16) * 0.4)
    k_100k = (torch.randn(L, 1, d, dtype=torch.float16) * 0.4)
    v_100k = (torch.randn(L, 1, d, dtype=torch.float16) * 0.4)
    # Plant a sharp needle at logical page 713 (token 713*64 + 19) to prove Quest retrieves it!
    needle_page = min(n_pg - 4, 713)
    needle_tok = needle_page * 64 + 19
    q_100k[:, :, :16] = 4.0
    k_100k[needle_tok, 0, :16] = 8.0
    v_100k[needle_tok, 0, 0] = 25.0
    ref_100k = _attn_fp32_ref(q_100k, k_100k, v_100k)

    slots_100k = (pages[:, None] * block + torch.arange(block, dtype=torch.int32)).flatten()[:L].to(device)
    for st in range(0, L, 4096):
        sl = slots_100k[st : st + 4096]
        npu._npu_reshape_and_cache(
            key=k_100k[st : st + len(sl)].to(device), value=v_100k[st : st + len(sl)].to(device),
            key_cache=k_cache, value_cache=v_cache, slot_indices=sl,
        )

    mm_cache = torch.zeros((max_pages, 2, d), dtype=torch.float16, device=device)
    k_u8 = torch.full((max_pages, 16, 64, 16), 128, dtype=torch.uint8, device=device)
    v_u8 = torch.full((max_pages, 16, 64, 16), 128, dtype=torch.uint8, device=device)
    k_sc = torch.zeros((max_pages, 16), dtype=torch.float16, device=device)
    v_sc = torch.zeros((max_pages, 16), dtype=torch.float16, device=device)

    for st in range(0, L, 4096):
        sl = slots_100k[st : st + 4096]
        lib.launch_dense_v4_quest_update_slots(
            int(torch.npu.current_stream().npu_stream),
            k_cache.data_ptr(), sl.data_ptr(), mm_cache.data_ptr(), len(sl), max_pages, 0,
        )
        lib.launch_dense_v4_int8_kv_update_slots(
            int(torch.npu.current_stream().npu_stream),
            k_cache.data_ptr(), v_cache.data_ptr(), sl.data_ptr(),
            k_u8.data_ptr(), v_u8.data_ptr(), k_sc.data_ptr(), v_sc.data_ptr(),
            len(sl), max_pages, 0,
        )

    q_dev = q_100k.to(device).contiguous()
    out_full = torch.empty_like(q_dev)
    out_quest = torch.empty_like(q_dev)
    out_int8 = torch.empty_like(q_dev)
    quest_scores = torch.empty((1, 3200), dtype=torch.float32, device=device)
    quest_sel_bt = torch.zeros((1, 3200), dtype=torch.int32, device=device)
    quest_sel_len = torch.zeros((8,), dtype=torch.int32, device=device)

    def _run_full():
        s = int(torch.npu.current_stream().npu_stream)
        lib.launch_dense_v4_split_batch(
            s, q_dev.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(),
            table_dev.data_ptr(), len_dev.data_ptr(), work.data_ptr(),
            out_full.data_ptr(), zero_page.data_ptr(), 0, max_pages, 3200, 1, 8,
        )
        return out_full

    def _run_quest():
        s = int(torch.npu.current_stream().npu_stream)
        lib.launch_dense_v4_split_quest(
            s, q_dev.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(),
            table_dev.data_ptr(), len_dev.data_ptr(), mm_cache.data_ptr(),
            quest_scores.data_ptr(), quest_sel_bt.data_ptr(), quest_sel_len.data_ptr(),
            work.data_ptr(), out_quest.data_ptr(), zero_page.data_ptr(), 0,
            max_pages, 3200, 3200, 1, 8, 256, 2, 8,
        )
        return out_quest

    def _run_int8():
        s = int(torch.npu.current_stream().npu_stream)
        lib.launch_dense_v4_split_int8(
            s, q_dev.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(),
            k_u8.data_ptr(), v_u8.data_ptr(), k_sc.data_ptr(), v_sc.data_ptr(),
            table_dev.data_ptr(), len_dev.data_ptr(), work.data_ptr(),
            out_int8.data_ptr(), zero_page.data_ptr(), 0, max_pages, 3200, 1, 8, 1,
        )
        return out_int8

    _run_full()
    _run_quest()
    _run_int8()
    torch.npu.synchronize()

    err_full = (out_full.cpu().float() - ref_100k).abs().max().item()
    err_int8 = (out_int8.cpu().float() - ref_100k).abs().max().item()

    # Reconstruct exact CPU FP32 reference over Quest's selected Top-256 page subset
    eff_len_q = int(quest_sel_len.cpu()[0].item())
    n_sel_pg = (eff_len_q + block - 1) // block
    sel_phys = quest_sel_bt.cpu()[0, :n_sel_pg].tolist()
    phys_to_log = {int(pages[lp].item()): lp for lp in range(n_pg)}
    if int(pages[needle_page].item()) not in sel_phys:
        raise AssertionError(f"Quest failed to select needle page {needle_page}")
    k_sub_chunks, v_sub_chunks = [], []
    for idx_p, p_id in enumerate(sel_phys):
        lp = phys_to_log[int(p_id)]
        st_tok = lp * block
        ed_tok = min(L, st_tok + block)
        k_sub_chunks.append(k_100k[st_tok:ed_tok])
        v_sub_chunks.append(v_100k[st_tok:ed_tok])
    ref_quest_sub = _attn_fp32_ref(q_100k, torch.cat(k_sub_chunks, dim=0), torch.cat(v_sub_chunks, dim=0))
    err_quest_sub = (out_quest.cpu().float() - ref_quest_sub).abs().max().item()
    needle_val_quest = out_quest.cpu().float()[:, :, 0].mean().item()
    needle_val_ref = ref_quest_sub[:, :, 0].mean().item()
    if abs(needle_val_quest - needle_val_ref) > 0.01 or err_quest_sub > 0.005:
        raise AssertionError(
            f"Quest subset mismatch: needle={needle_val_quest} vs ref_sub={needle_val_ref}, max_err_sub={err_quest_sub}"
        )
    int8_tol = max(0.02, float(k_100k.abs().max().item()) / 127.0 * 2.0)
    if err_int8 > int8_tol:
        raise AssertionError(f"INT8 KV max_err={err_int8} exceeded tolerance {int8_tol:.4f}")

    us_full_q, us_quest = _abba_us(torch, _run_full, _run_quest, rounds=rounds, iters=6, unroll=1)
    us_full_i, us_int8 = _abba_us(torch, _run_full, _run_int8, rounds=rounds, iters=6, unroll=1)
    print(
        f"  [100K Quest OK] L={L} eff_len={eff_len_q} needle={needle_val_quest:.3f} (ref_sub={needle_val_ref:.3f}) "
        f"max_err_sub={err_quest_sub:.5f} full_us={us_full_q:.2f} -> quest_us={us_quest:.2f} ({us_full_q/max(us_quest,1e-6):.2f}x)",
        flush=True,
    )
    print(
        f"  [100K INT8  OK] L={L} max_err_fp32={err_int8:.5f} (full_fp16={err_full:.5f}) "
        f"full_us={us_full_i:.2f} -> int8_us={us_int8:.2f} ({us_full_i/max(us_int8,1e-6):.2f}x)",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v5-lib", type=Path, help="Absolute path to compiled libv5_mm.so")
    ap.add_argument("--v4-lib", type=Path, help="Absolute path to compiled libv4_split.so")
    ap.add_argument("--device", type=int, default=0, help="Idle NPU index")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--length-100k", type=int, default=100003)
    ap.add_argument("--simulate", action="store_true", help="Run CPU layout/oracle self-check only")
    args = ap.parse_args()

    if args.simulate:
        q = torch.randn(16, 6, 256, dtype=torch.float16)
        k = torch.randn(129, 1, 256, dtype=torch.float16)
        v = torch.randn(129, 1, 256, dtype=torch.float16)
        out = _attn_fp32_ref(q, k, v)
        assert out.shape == (16, 6, 256) and torch.isfinite(out).all()
        print("CPU simulation check OK", flush=True)
        return

    import torch_npu  # noqa: F401

    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.npu.config.allow_internal_format = True

    with torch.inference_mode():
        if args.v5_lib is not None:
            verify_and_bench_v5_mm(args.v5_lib, device, args.rounds)
        if args.v4_lib is not None:
            verify_and_bench_v4_split(args.v4_lib, device, args.rounds, args.length_100k)


if __name__ == "__main__":
    main()
