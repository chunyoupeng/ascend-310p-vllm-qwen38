#!/usr/bin/env python3
"""Single-card Y vs packed gate/up and optionally AR-boundary layouts (no TP SUM).

All timings include allocations and Python dispatch. ``edges`` is a layout
experiment: copies no data over SHM and assumes the 1536-wide quant producer
can emit NZ without penalty. It is NOT a measure of TP4 acceleration.
"""
import argparse
import os
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'patches'))
import v11_dense as b
from bench_v11_dense import symbols
from bench_v11_quant_layout import nd_cpu, require_identical


def run(torch, npu, args, m, seed):
    a = symbols(args.lib, args.baseline)
    torch.manual_seed(seed)
    half = torch.float16

    def rand(*shape):
        return torch.randn(*shape).half().npu()

    def weight(k, n):
        w = torch.randint(-127, 128, (n, k), dtype=torch.int8).npu()
        return npu.npu_format_cast(w, 29).T, ((torch.rand(n)+.25)*.0002).npu()

    def mm(q, w, ws, xs):
        return npu.npu_quant_matmul(q, w, ws, pertoken_scale=xs, output_dtype=half)

    def ref_norm(x, residual, norm, dst, fp=None):
        q = torch.empty((m, 5120), device=x.device, dtype=torch.int8)
        xs = torch.empty(m, device=x.device, dtype=torch.float32)
        rc = a.launch_dense_add_rmsnorm_quant_fp16(
            int(torch.npu.current_stream().npu_stream), x.data_ptr(), residual.data_ptr(), norm.data_ptr(), dst.data_ptr(),
            fp.data_ptr() if fp is not None else None, q.data_ptr(), xs.data_ptr(),
            m, 5120, 1e-6, 1, 1, fp is not None, 1, 0, 1)
        if rc:
            raise RuntimeError(rc)
        return q, xs

    def ref_mlp(x, residual, weights, r):
        norm, eps, gate, gs, down, ds = weights
        q, xs = ref_norm(x, residual, norm, r)
        gu = mm(q, gate, gs, xs)
        q = torch.empty((m, 4352), device=x.device, dtype=torch.int8)
        xs = torch.empty(m, device=x.device, dtype=torch.float32)
        if a.launch_dense_swiglu_quant_fp16(int(torch.npu.current_stream().npu_stream), gu.data_ptr(), q.data_ptr(), xs.data_ptr(), m, 4352, 0, 1):
            raise RuntimeError('stock swiglu')
        return mm(q, down, ds, xs)

    w = (rand(5120), 1e-6, *weight(5120, 8704), *weight(4352, 5120))
    ow, oscale = weight(1536, 5120)
    iw, iscale = weight(5120, 4096)
    inp = torch.randint(-127, 128, (m, 1536), dtype=torch.int8).npu()
    inp_nz = npu.npu_format_cast(inp, 29)
    ins = ((torch.rand(m)+.25)*.03).npu()
    nw = rand(5120)
    residual = rand(2*m, 5120)[m:]
    x = rand(2*m, 5120)[m:]
    torch.npu.synchronize()

    def chain(case, version):
        packed_in = case == 'edges' and version == 'B'
        packed_down = case != 'mlp' and version == 'B'
        if case == 'edges':
            z = b.qbm(torch, inp_nz, ow, oscale, ins) if packed_in else mm(inp, ow, oscale, ins)
        else:
            z = x
        r = torch.empty_like(residual)
        if version == 'A':
            y = ref_mlp(z, residual, w, r)
        else:
            y, _ = b.mlp(torch, mm, z, residual, w, r, packed_x=packed_in, packed_down=packed_down)
        if case == 'mlp':
            return (r, y)
        next_r, fp = torch.empty_like(r), torch.empty_like(r)
        if version == 'A':
            q, xs = ref_norm(y, r, nw, next_r, fp)
            spill = y
        else:
            spill = torch.empty_like(r)
            q, xs = b.norm_into(torch, y, r, nw, next_r, fp, 1e-6, packed=True, spill=spill)
        return r, spill, next_r, fp, q, xs, mm(q, iw, iscale, xs)

    for case in args.cases:
        outputs = {v: chain(case, v) for v in 'AB'}
        torch.npu.synchronize()
        for i, (before, after) in enumerate(zip(outputs['A'], outputs['B'], strict=True)):
            try:
                require_identical(torch, nd_cpu(npu, before), nd_cpu(npu, after))
            except AssertionError as e:
                raise AssertionError(f'{case} mismatch at return index {i}') from e
        del outputs
        times = {'A': [], 'B': []}
        for v in 'ABBA':
            for _ in range(3):
                chain(case, v)
            torch.npu.synchronize()
            for _ in range(args.rounds):
                start = time.perf_counter_ns()
                result = chain(case, v)
                torch.npu.synchronize()
                times[v].append((time.perf_counter_ns()-start)*1e-6)
                del result
        ta, tb = (statistics.median(times[v]) for v in 'AB')
        print(f'{case} m={m} seed={seed} bitwise ABBA_ms={ta:.4f}->{tb:.4f} save_ms={ta-tb:.4f}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('lib', type=Path)
    ap.add_argument('--qbm-lib', type=Path, required=True)
    ap.add_argument('--baseline', type=Path)
    ap.add_argument('--rows', nargs='+', type=int, choices=[2048, 1792], default=[2048, 1792])
    ap.add_argument('--cases', nargs='+', choices=['mlp','down','edges'], default=['mlp','down','edges'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[1207, 1208])
    ap.add_argument('--rounds', type=int, default=15)
    args = ap.parse_args()
    os.environ['QWEN38_V11_DENSE_LIB'] = str(args.lib.resolve())
    os.environ['QWEN38_V11_QBM_LIB'] = str(args.qbm_lib.resolve())
    import torch
    import torch_npu as npu
    torch.set_num_threads(2)
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    for rows in args.rows:
        for seed in args.seeds:
            run(torch, npu, args, rows, seed)
