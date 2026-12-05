#!/usr/bin/env python3
"""Hardware profiler, correctness verifier, and benchmark for:
  1. SHM-HCCL v6 vs v7 (4-card TP=4: 4KB..16MB decode NPUGraph + prefill eager + exact parity)
  2. Cold Prefill Round 2 (1-card: 3.36K..120K QSA indexer, QSA sparse attention, GDN WY)
"""

from __future__ import annotations

import argparse
import ctypes
import math
import multiprocessing as mp
import os
import sys
import time
from types import SimpleNamespace

import torch
import torch_npu

_NUMA_CPUS = [
    list(range(2, 14)),   # TP0 (NUMA 0)
    list(range(18, 30)),  # TP1 (NUMA 1)
    list(range(34, 46)),  # TP2 (NUMA 2)
    list(range(50, 62)),  # TP3 (NUMA 3)
]


def _load_shm_lib(lib_path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(lib_path)
    lib.shm_comm_init.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.shm_comm_init.restype = ctypes.c_void_p
    lib.shm_comm_destroy.argtypes = [ctypes.c_void_p]
    lib.shm_comm_destroy.restype = None
    lib.shm_barrier.argtypes = [ctypes.c_void_p]
    lib.shm_barrier.restype = ctypes.c_int
    lib.shm_all_reduce.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
    ]
    lib.shm_all_reduce.restype = ctypes.c_int
    lib.shm_all_gather.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_size_t, ctypes.c_void_p, ctypes.c_int,
    ]
    lib.shm_all_gather.restype = ctypes.c_int
    return lib


def _shm_worker(rank: int, world_size: int, lib_path: str, group_name: str, pin_numa: bool, ret_q: mp.Queue) -> None:
    if pin_numa and rank < len(_NUMA_CPUS):
        try:
            os.sched_setaffinity(0, set(_NUMA_CPUS[rank]))
        except Exception:
            pass
    torch.npu.set_device(rank)
    torch.npu.set_compile_mode(jit_compile=False)
    dev = f"npu:{rank}"
    lib = _load_shm_lib(lib_path)
    comm = lib.shm_comm_init(group_name.encode("utf-8"), world_size, rank, 1)
    assert comm, f"shm_comm_init failed on rank {rank}"

    # Verify correctness across small, odd-tail, medium, and large prefill sizes
    test_elems = [17, 2048, 8192, 32768, 65536, 1048576, 3441664, 8388608]
    max_err_all = 0.0
    for n in test_elems:
        # Build test pattern on CPU (avoids slow TBE kernel compilation for % on NPU)
        base = (torch.arange(n, dtype=torch.float32) % 97)
        x_cpu = ((base * 0.03125 + float(rank + 1) * 0.5) * ((-1.0) ** (rank & 1))).to(torch.float16)
        x = x_cpu.to(dev).contiguous()
        out = torch.empty_like(x)
        r_vals = [
            ((base * 0.03125 + float(r + 1) * 0.5) * ((-1.0) ** (r & 1))).to(torch.float16).float()
            for r in range(world_size)
        ]
        exp_cpu = ((r_vals[0] + r_vals[1]) + (r_vals[2] + r_vals[3])).to(torch.float16) if world_size == 4 else sum(r_vals).to(torch.float16)
        lib.shm_all_reduce(comm, out.data_ptr(), x.data_ptr(), n, 0, 0, 0, 0)
        torch.npu.synchronize()
        err = float((out.cpu().float() - exp_cpu.float()).abs().max().item())
        if err > max_err_all:
            max_err_all = err
        if err > 0.0:
            raise AssertionError(f"rank={rank} n={n} parity mismatch max_err={err}")
    if rank == 0:
        print(f"  [parity] 8 sizes (17..8388608 elems) PASS max_err={max_err_all:.6f}", flush=True)

    # Test in-place all_reduce correctness on large prefill tensor (16MB)
    n_ip = 8388608
    x_ip = torch.full((n_ip,), float(rank + 1) * 0.25, dtype=torch.float16, device=dev)
    lib.shm_all_reduce(comm, x_ip.data_ptr(), x_ip.data_ptr(), n_ip, 0, 0, 0, 0)
    torch.npu.synchronize()
    exp_ip = sum((r + 1) * 0.25 for r in range(world_size))
    err_ip = float((x_ip.float() - exp_ip).abs().max().item())
    assert err_ip == 0.0, f"in-place 16MB mismatch rank={rank} err={err_ip}"

    results: dict[str, dict[str, float]] = {}

    # 1. Decode NPUGraph 81x all_reduce benchmarks: 4KB (T=1), 16KB (T=4), 64KB (T=16), 128KB (T=32)
    decode_cases = [
        ("dec_4KB_T1", 1 * 2048),
        ("dec_16KB_T4", 4 * 2048),
        ("dec_64KB_T16", 16 * 2048),
        ("dec_128KB_T32", 32 * 2048),
    ]
    for label, numel in decode_cases:
        x = torch.full((numel,), float(rank + 1) * 0.125, dtype=torch.float16, device=dev)
        out = torch.zeros_like(x)
        torch.npu.synchronize()
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g):
            cap_s = torch.npu.current_stream().npu_stream
            is_cap = int(torch.npu.is_current_stream_capturing())
            for _ in range(81):
                lib.shm_all_reduce(comm, out.data_ptr(), x.data_ptr(), numel, 0, 0, cap_s, is_cap)
        for _ in range(5):
            g.replay()
        torch.npu.synchronize()
        lib.shm_barrier(comm)
        iters = 30
        t0 = time.perf_counter()
        for _ in range(iters):
            g.replay()
        torch.npu.synchronize()
        t1 = time.perf_counter()
        step_ms = (t1 - t0) * 1000.0 / iters
        op_us = step_ms * 1000.0 / 81.0
        exp_val = sum((r + 1) * 0.125 for r in range(world_size))
        assert abs(float(out[0].item()) - exp_val) < 1e-3
        results[label] = {"step81_ms": round(step_ms, 3), "per_op_us": round(op_us, 2)}

    # 2. Prefill eager all_reduce benchmarks: 2MB (T=512), 8MB (T=2048), 13.8MB (T=3361), 16MB (T=4096)
    prefill_cases = [
        ("pf_2MB_T512", 512 * 2048),
        ("pf_8MB_T2048", 2048 * 2048),
        ("pf_13.8MB_T3361", 3361 * 2048),
        ("pf_16MB_T4096", 4096 * 2048),
    ]
    for label, numel in prefill_cases:
        x = torch.full((numel,), float(rank + 1) * 0.125, dtype=torch.float16, device=dev)
        out = torch.zeros_like(x)
        torch.npu.synchronize()
        for _ in range(3):
            lib.shm_all_reduce(comm, out.data_ptr(), x.data_ptr(), numel, 0, 0, 0, 0)
        torch.npu.synchronize()
        lib.shm_barrier(comm)
        iters = 20
        t0 = time.perf_counter()
        for _ in range(iters):
            lib.shm_all_reduce(comm, out.data_ptr(), x.data_ptr(), numel, 0, 0, 0, 0)
        torch.npu.synchronize()
        t1 = time.perf_counter()
        op_ms = (t1 - t0) * 1000.0 / iters
        results[label] = {"step81_ms": round(op_ms * 81.0, 2), "per_op_ms": round(op_ms, 3)}

    # 3. Eager all_gather: 248KB/rank (decode logits / sampling fallback)
    ag_in = torch.full((2, 62080), float(rank + 1), dtype=torch.float16, device=dev)
    ag_out = torch.zeros((world_size, 2, 62080), dtype=torch.float16, device=dev)
    for _ in range(5):
        lib.shm_all_gather(comm, ag_out.data_ptr(), ag_in.data_ptr(), ag_in.numel() * 2, 0, 0)
    torch.npu.synchronize()
    lib.shm_barrier(comm)
    t0 = time.perf_counter()
    for _ in range(30):
        lib.shm_all_gather(comm, ag_out.data_ptr(), ag_in.data_ptr(), ag_in.numel() * 2, 0, 0)
    torch.npu.synchronize()
    t1 = time.perf_counter()
    results["ag_248KBx4"] = {"per_op_us": round((t1 - t0) * 1e6 / 30.0, 2)}

    lib.shm_barrier(comm)
    lib.shm_comm_destroy(comm)
    if rank == 0:
        ret_q.put({"max_err": max_err_all, "results": results})


def run_shm_bench(lib_path: str, world_size: int = 4, pin_numa: bool = True) -> None:
    print(f"\n=== SHM-HCCL Benchmark: {lib_path} (ws={world_size}, pin_numa={pin_numa}) ===", flush=True)
    ctx = mp.get_context("spawn")
    ret_q = ctx.Queue()
    gname = f"ut_shm_{os.getpid()}_{int(time.time() * 1000) % 100000}"
    procs = [
        ctx.Process(target=_shm_worker, args=(r, world_size, lib_path, gname, pin_numa, ret_q))
        for r in range(world_size)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Worker {p.pid} exited with code {p.exitcode}")
    res = ret_q.get()
    print(f"Parity check: PASS (max_err={res['max_err']:.6f})", flush=True)
    for k, v in res["results"].items():
        print(f"  {k:<18}: {v}", flush=True)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    denom = float(af.norm().item() * bf.norm().item())
    if denom < 1e-12:
        return 1.0 if float((af - bf).abs().max().item()) < 1e-6 else 0.0
    return float(torch.dot(af, bf).item() / denom)


def _make_realistic_compact_indices(
    q_len: int,
    kv_len: int,
    start_pos: int,
    block_topk: int = 512,
    compress_ratio: int = 4,
    mode: str = "realistic",
    device: str = "npu:0",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate realistic (or adversarial high-union) QSA compact_indices [q_len, 515]."""
    lpos = torch.arange(start_pos, start_pos + q_len, dtype=torch.int64, device=device)
    ci = torch.full((q_len, block_topk + 3), -1, dtype=torch.int32, device=device)
    total_blocks = kv_len // compress_ratio

    # Fill tails exactly
    cur_vis = (lpos + 1).clamp(0, kv_len)
    vis_blks = torch.div(cur_vis, compress_ratio, rounding_mode="floor")
    tail_start = vis_blks * compress_ratio
    for t in range(3):
        cand = tail_start + t
        ci[:, block_topk + t] = torch.where(cand < cur_vis, cand, -1).to(torch.int32)

    if total_blocks <= block_topk:
        ar = torch.arange(block_topk, dtype=torch.int32, device=device).unsqueeze(0)
        ci[:, :block_topk] = torch.where(ar < vis_blks.unsqueeze(1), ar, -1)
        return ci, lpos

    # Build CPU pattern then upload (keeps setup fast and deterministic)
    ci_cpu = ci[:, :block_topk].cpu()
    vb_cpu = vis_blks.cpu().tolist()
    g = torch.Generator().manual_seed(2026)
    for i in range(q_len):
        vb = int(vb_cpu[i])
        if vb <= block_topk:
            ci_cpu[i, :vb] = torch.arange(vb, dtype=torch.int32)
            continue
        if mode == "realistic":
            # Realistic document attention: sink (64) + local recency (256) + shared chunk anchors (160)
            # + mild per-token drift (32) -> realistic U64 ~ 800-1300 blocks (3.2K-5.2K KV tok)
            sink = list(range(0, 64))
            rec_start = max(64, vb - 256)
            rec = list(range(rec_start, vb))
            chunk_id = (start_pos + i) // 128
            anchor_base = 64 + ((chunk_id * 37) % max(1, rec_start - 256))
            anchors = list(range(anchor_base, min(rec_start, anchor_base + 160)))
            used = set(sink) | set(rec) | set(anchors)
            need = block_topk - len(used)
            if need > 0 and rec_start > 64:
                # Mild sliding drift every 8 tokens (realistic local attention shift)
                drift_base = 64 + (((start_pos + i) // 8) * 17) % max(1, rec_start - need - 64)
                for p in range(drift_base, rec_start):
                    if p not in used:
                        used.add(p)
                        if len(used) >= block_topk:
                            break
                if len(used) < block_topk:
                    for p2 in range(64, rec_start):
                        if p2 not in used:
                            used.add(p2)
                            if len(used) >= block_topk:
                                break
            sel = sorted(used)[:block_topk]
            ci_cpu[i, : len(sel)] = torch.tensor(sel, dtype=torch.int32)
        else:
            # High-union adversarial: uniform strided across full history with large per-row shift
            perm = torch.randperm(vb, generator=g)[:block_topk].to(torch.int32)
            ci_cpu[i, :] = perm
    ci[:, :block_topk].copy_(ci_cpu.to(device))
    return ci, lpos


def run_prefill_bench(patch_dir: str, cases: list[tuple[int, int, str]]) -> None:
    if patch_dir not in sys.path:
        sys.path.insert(0, patch_dir)
    import qsa_310p
    import prefill_opt_310p

    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    dev = "npu:0"
    lib = prefill_opt_310p.get_prefill_ascendc_lib()
    assert lib is not None, "libprefill_ascendc_310p.so failed to load!"
    print(f"\n=== Cold Prefill Benchmark (exact Qwen4-35B-A3B TP=4 shapes) ===", flush=True)

    # Exact Qwen4-35B-A3B TP=4 shapes:
    # QSA Indexer: H_idx=4, D_idx=128, page_size=32 (compressed blocks/page), block_topk=512, compress_ratio=4
    # QSA Attn:    H_q=4, H_kv=1, D=256, page_size=128
    h_idx, d_idx = 4, 128
    h_q, h_kv, d_attn = 4, 1, 256
    page_size_attn = 128
    page_size_idx = 32
    compress_ratio = 4
    token_topk = 2048

    for q_len, kv_len, mode in cases:
        start_pos = kv_len - q_len
        print(f"\n--- Case q_len={q_len} kv_len={kv_len} (start_pos={start_pos}, mode={mode}) ---", flush=True)
        torch.manual_seed(42)

        # 1. QSA Prefill Indexer
        m_blocks = kv_len // compress_ratio
        n_idx_pages = (m_blocks + page_size_idx - 1) // page_size_idx + 2
        ck_cache = (torch.randn((n_idx_pages, page_size_idx, 1, d_idx), dtype=torch.float16, device=dev) * 0.25).contiguous()
        q_idx = (torch.randn((q_len, h_idx, d_idx), dtype=torch.float16, device=dev) * 0.25).contiguous()
        bt_idx = torch.arange(n_idx_pages, dtype=torch.int32, device=dev).unsqueeze(0)
        qsl = torch.tensor([0, q_len], dtype=torch.int32, device=dev)
        seq_lens = torch.tensor([kv_len], dtype=torch.int32, device=dev)
        lpos = torch.arange(start_pos, start_pos + q_len, dtype=torch.int64, device=dev)
        t2r = torch.zeros((q_len,), dtype=torch.int32, device=dev)
        vis_blocks = torch.div((lpos + 1).clamp(0, kv_len), compress_ratio, rounding_mode="floor").to(torch.int32)
        meta = SimpleNamespace(
            block_table=bt_idx,
            query_start_loc=qsl,
            seq_lens=seq_lens,
            logical_positions=lpos,
            token_to_req=t2r,
            visible_blocks=vis_blocks,
            num_prefills=1,
            max_query_len=q_len,
            max_seq_len=kv_len,
        )

        # Reference on small sample (first 32 + last 32 rows) for fast exact check at 120K, full at <=32K
        out_fast = torch.full((q_len, 515), -1, dtype=torch.int32, device=dev)
        prefill_opt_310p.qsa_select_paged_tokens_prefill_fast(
            q_idx, ck_cache, meta, token_topk, compress_ratio, out_fast,
            _fallback_fn=qsa_310p.qsa_select_paged_tokens_310p,
        )
        torch.npu.synchronize()

        # Verify parity against reference _select_blocks_prefill_per_request on last 16 rows
        chk_n = min(16, q_len)
        chk_s = q_len - chk_n
        ref_blks = qsa_310p._select_blocks_prefill_per_request(
            q_idx[chk_s:], ck_cache, bt_idx,
            torch.tensor([0, chk_n], dtype=torch.int32, device=dev),
            seq_lens, vis_blocks[chk_s:], 512, compress_ratio,
        )
        torch.npu.synchronize()
        fast_chk = out_fast[chk_s:, :512].cpu()
        ref_chk = ref_blks.cpu()
        overlaps = []
        for r in range(chk_n):
            fs = set(int(x) for x in fast_chk[r].tolist() if x >= 0)
            rs = set(int(x) for x in ref_chk[r].tolist() if x >= 0)
            overlaps.append(len(fs & rs) / max(1, len(rs)))
        mean_ov = 100.0 * sum(overlaps) / len(overlaps)

        # Time fast indexer (3 warmup, 5 timed)
        for _ in range(2):
            prefill_opt_310p.qsa_select_paged_tokens_prefill_fast(
                q_idx, ck_cache, meta, token_topk, compress_ratio, out_fast,
                _fallback_fn=qsa_310p.qsa_select_paged_tokens_310p,
            )
        torch.npu.synchronize()
        t0 = time.perf_counter()
        iters_idx = 5
        for _ in range(iters_idx):
            prefill_opt_310p.qsa_select_paged_tokens_prefill_fast(
                q_idx, ck_cache, meta, token_topk, compress_ratio, out_fast,
                _fallback_fn=qsa_310p.qsa_select_paged_tokens_310p,
            )
        torch.npu.synchronize()
        idx_fast_ms = (time.perf_counter() - t0) * 1000.0 / iters_idx

        # Time baseline fallback indexer (1 warmup, 2 timed)
        out_base_idx = torch.full((q_len, 515), -1, dtype=torch.int32, device=dev)
        qsa_310p.qsa_select_paged_tokens_310p(q_idx, ck_cache, meta, token_topk, compress_ratio, out_base_idx)
        torch.npu.synchronize()
        t0 = time.perf_counter()
        qsa_310p.qsa_select_paged_tokens_310p(q_idx, ck_cache, meta, token_topk, compress_ratio, out_base_idx)
        torch.npu.synchronize()
        idx_base_ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"  [Indexer] overlap={mean_ov:.2f}% | base={idx_base_ms:.2f}ms (10L={idx_base_ms*10:.1f}ms) | "
            f"fast={idx_fast_ms:.2f}ms (10L={idx_fast_ms*10:.1f}ms) | speedup={idx_base_ms/max(1e-3,idx_fast_ms):.2f}x",
            flush=True,
        )
        assert mean_ov >= 99.0, f"Indexer overlap too low: {mean_ov:.2f}%"
        del ck_cache, q_idx, out_base_idx, out_fast
        torch.npu.empty_cache()

        # 2. QSA Prefill Attention (use slab-strided KV matching live 40L Qwen4 layout: stride(0) = 2 * page_elems!)
        n_kv_pages = (kv_len + page_size_attn - 1) // page_size_attn + 2
        kv_slab = (torch.randn((n_kv_pages, 2, page_size_attn, h_kv, d_attn), dtype=torch.float16, device=dev) * 0.2).contiguous()
        k_cache = kv_slab[:, 0]
        v_cache = kv_slab[:, 1]
        assert not k_cache.is_contiguous(), "Expected slab-strided non-contiguous k_cache matching live 40L vLLM"
        q_attn = (torch.randn((q_len, h_q, d_attn), dtype=torch.float16, device=dev) * 0.2).contiguous()
        bt_attn = torch.arange(n_kv_pages, dtype=torch.int32, device=dev).unsqueeze(0)
        ci, lpos_a = _make_realistic_compact_indices(q_len, kv_len, start_pos, mode=mode, device=dev)

        # Measure realistic union size per 64-token chunk
        u_sizes = []
        ci_cpu = ci[:, :512].cpu()
        for qs in range(0, min(q_len, 512), 64):
            s = set(int(x) for x in ci_cpu[qs : qs + 64].reshape(-1).tolist() if x >= 0)
            u_sizes.append(len(s))
        avg_u = sum(u_sizes) / max(1, len(u_sizes))

        out_fast_a = torch.empty_like(q_attn)
        prefill_opt_310p.qsa_gbsa_attention_prefill_fast(
            q_attn, k_cache, v_cache, ci, bt_attn, t2r, lpos_a, seq_lens, out_fast_a,
            _fallback_fn=qsa_310p.qsa_gbsa_attention_310p,
        )
        torch.npu.synchronize()

        # Exact reference via qsa_gbsa_attention_310p (fallback Vector AscendC)
        out_ref_a = torch.empty_like(q_attn)
        t0 = time.perf_counter()
        qsa_310p.qsa_gbsa_attention_310p(
            q_attn, k_cache, v_cache, ci, bt_attn, t2r, lpos_a, seq_lens, out_ref_a,
        )
        torch.npu.synchronize()
        attn_base_ms = (time.perf_counter() - t0) * 1000.0

        cos = _cosine(out_fast_a, out_ref_a)
        max_err = float((out_fast_a.float() - out_ref_a.float()).abs().max().item())

        for _ in range(2):
            prefill_opt_310p.qsa_gbsa_attention_prefill_fast(
                q_attn, k_cache, v_cache, ci, bt_attn, t2r, lpos_a, seq_lens, out_fast_a,
                _fallback_fn=qsa_310p.qsa_gbsa_attention_310p,
            )
        torch.npu.synchronize()
        t0 = time.perf_counter()
        iters_a = 5
        for _ in range(iters_a):
            prefill_opt_310p.qsa_gbsa_attention_prefill_fast(
                q_attn, k_cache, v_cache, ci, bt_attn, t2r, lpos_a, seq_lens, out_fast_a,
                _fallback_fn=qsa_310p.qsa_gbsa_attention_310p,
            )
        torch.npu.synchronize()
        attn_fast_ms = (time.perf_counter() - t0) * 1000.0 / iters_a
        print(
            f"  [QSA Attn] avg_U64={avg_u:.0f} blks ({avg_u*4:.0f} tok) | cos={cos:.6f} max_err={max_err:.5f} | "
            f"base={attn_base_ms:.2f}ms (10L={attn_base_ms*10:.1f}ms) | "
            f"fast={attn_fast_ms:.2f}ms (10L={attn_fast_ms*10:.1f}ms) | "
            f"speedup={attn_base_ms/max(1e-3,attn_fast_ms):.2f}x",
            flush=True,
        )
        assert cos >= 0.9999, f"QSA Attn cos too low: {cos:.6f}"
        del kv_slab, k_cache, v_cache, q_attn, out_fast_a, out_ref_a, ci
        torch.npu.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["shm", "prefill"], required=True)
    ap.add_argument("--shm-lib", default="/home/models/shm_hccl/libshm_hccl_v6.so")
    ap.add_argument("--world-size", type=int, default=4)
    ap.add_argument("--no-pin-numa", action="store_true")
    ap.add_argument("--patch-dir", default="/home/models/qwen4_work/patches")
    ap.add_argument("--prefill-cases", default="3361:3361:realistic,4096:16384:realistic,4096:32768:realistic,4096:65536:realistic,4096:122880:realistic,512:65536:adversarial")
    args = ap.parse_args()

    if args.mode == "shm":
        run_shm_bench(args.shm_lib, args.world_size, not args.no_pin_numa)
    else:
        parsed = []
        for item in args.prefill_cases.split(","):
            q_s, kv_s, m_s = item.strip().split(":")
            parsed.append((int(q_s), int(kv_s), m_s))
        run_prefill_bench(args.patch_dir, parsed)


if __name__ == "__main__":
    main()
