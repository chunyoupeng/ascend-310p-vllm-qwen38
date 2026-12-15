# SPDX-License-Identifier: Apache-2.0
"""Isolated TP4 v11-B B→Full: two seeds, four SUMs, DFlash taps + next_r/QKV.

Uses bench_v8_pipeline_edges.main for rank setup and the four-rank SHM probe.
Excludes conv/WY/HO before the two output MMs and all attention after QKV.
Run with V11_DENSE=1, V11_DENSE_NZ_AR=1, V11_RESIDUAL_INTO=1 (QWEN38_ prefix),
TASK_QUEUE_ENABLE=1, --pin-920, --rows 4096 or 3584, and no other mode flags.
"""
import ctypes as ct
import os
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace as NS

import bench_v8_pipeline_edges as boundary


def make(torch, npu, dense, pipe, lib, comm, side, rank, rows, seed):
    import v8_pipeline_edges as edges
    import v11_b_full as candidate
    import v11_dense

    unused, r, weights = boundary.base.make_data(torch, npu, rank, rows, seed)
    del unused
    gen = torch.Generator().manual_seed(seed + rank + 3000)

    def fp(*shape):
        return torch.randn(*shape, generator=gen).half().to(r.device)

    def linear(k, n):
        w = torch.randint(-127, 128, (n, k), dtype=torch.int8, generator=gen)
        s = torch.rand(n, generator=gen).mul_(1.e-4).add_(1.e-4)
        return npu.npu_format_cast(w.to(r.device), 29).T, s.to(r.device)

    core = fp(rows, 12, 128)
    z = fp(rows, 4096)[:, 2560:].view(rows, 12, 128)
    gw = fp(128).mul_(.1).add_(1.)
    ow, oscale = linear(1536, 5120)
    iw, iscale = linear(5120, 3584)
    gen.manual_seed(seed + 4000)
    nw = fp(5120).mul_(.1)
    full = NS(input_layernorm=NS(weight=nw, variance_epsilon=1.e-6),
              self_attn=NS(qkv_proj=NS(weight=iw, weight_scale=iscale)))
    candidate.check(torch, full)

    def project(span):
        return v11_dense.gdn_out(torch, core[span], z[span], gw, ow, oscale, 1.e-6, 1)

    def mm(q, w, ws, xs):
        return npu.npu_quant_matmul(q, w, ws, pertoken_scale=xs, output_dtype=torch.float16)

    def step(mode):
        if mode == 'F':
            return candidate.run(torch, edges, dense, lib, comm, side, mm, r, weights, project, full)
        out, post_r, _ = edges.schedule(torch, pipe, lib, comm, side, mm, 'B', r, weights,
                                        project, lambda *_: None, residual_dense=dense)
        next_r, q, xs = torch.ops.vllm.qwen38_add_rmsnorm_quant_fp16(out, post_r, nw, 1.e-6, True, 2)
        return out, post_r, next_r, mm(q, iw, iscale, xs)

    return step


def bench(torch, npu, dense, pipe, lib, comm, rank, args):
    if (os.getenv('TASK_QUEUE_ENABLE') != '1' or os.getenv('QWEN38_V11_DENSE_NZ_AR') != '1'
            or os.getenv('QWEN38_V11_RESIDUAL_INTO') != '1'):
        raise ValueError('need TASK_QUEUE_ENABLE=1, NZ_AR=1 and RESIDUAL_INTO=1')
    side = torch.npu.Stream()
    count = lib.shm_v8_pipe_count
    count.argtypes, count.restype = [ct.c_void_p], ct.c_uint64
    labels = ('aux_down', 'aux_residual', 'next_residual', 'qkv_gate')
    for seed in (6251, 6252):
        step = make(torch, npu, dense, pipe, lib, comm, side, rank, args.rows, seed)
        for mode in 'BF':
            before = count(comm)
            values = [x.cpu() for x in step(mode)]
            if count(comm) - before != 4:
                raise RuntimeError(f'{rank=} {mode}: expected four v8 ARs')
            if mode == 'B':
                ref = values
                if not all(x.dtype == torch.float16 and torch.isfinite(x).all() and x.count_nonzero() for x in ref):
                    raise AssertionError('invalid reference')
            else:
                for name, x, y in zip(labels, values, ref, strict=True):
                    if x.dtype != y.dtype or not torch.equal(x.view(torch.int16), y.view(torch.int16)):
                        raise AssertionError(f'{rank=} {seed=} {name} bit mismatch')
        del values, ref
    lib.shm_barrier(comm)
    if not rank:
        print(f'TP4 BF bitwise OK; 2 seeds {labels}, 4 ARs. {args}', flush=True)
    times = {'B': [], 'F': []}
    for mode in 'BFFB' * args.rounds:
        step(mode)
        torch.npu.synchronize()
        lib.shm_barrier(comm)
        start = perf_counter_ns()
        for _ in range(args.iters):
            step(mode)
        torch.npu.synchronize()
        lib.shm_barrier(comm)
        times[mode].append((perf_counter_ns() - start) / (1.e6 * args.iters))
    if not rank:
        b, f = map(median, times.values())
        print(f'rows={args.rows} B={b:.4f} F={f:.4f} ms/boundary delta={f-b:+.4f} {times}', flush=True)


if __name__ == '__main__':
    boundary.bench = bench
    boundary.main()
