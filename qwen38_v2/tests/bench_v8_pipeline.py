# SPDX-License-Identifier: Apache-2.0
r"""Idle 310P3 TP4, v5 container only. No service. At least 1 GiB free /dev/shm.

    export PYTHONPATH=/experiment:/path/to/v5/qwen38_v2/patches:$PYTHONPATH
    export QWEN38_310P_PATCHES=0 QWEN38_DENSE_ATTN_LIB=/path/libdense_attn_27b_310p.so
    OMP_DYNAMIC=FALSE OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=10 timeout -k 10s 240s \
      torchrun --nnodes=1 --nproc-per-node=4 --rdzv-backend=c10d \
      --rdzv-endpoint=127.0.0.1:0 --rdzv-id="$(python3 -c 'import uuid; print(uuid.uuid4())')" \
      bench_v8_pipeline.py /path/libshm_hccl_v7.so --pin-920 --overlap 1

Place v8_pipeline.py in /experiment. A: whole AR->norm->MLP->AR after the
local GDN output MM; S2/S4: split serial controls; P2/P4: same split with
side-stream AR. Not model TTFT. Repeat with --overlap 0 to test fallback.

Optional comparison: --parts 2 --feed-y 2 3 4 [--edges 1024 1216 1280]
Yk prioritizes input ARs before any output AR. Y3-N has N rows on each
edge; defaults for 4096 as above, for 3584 use --parts 2 --feed-y 2 3
(default edges 1024). With v8 MIN_ROWS=1024, 3584/4 falls back to v7.
"""
import argparse
import ctypes as ct
import hashlib
import os
import struct
from statistics import median
from time import perf_counter_ns


def make_data(torch, npu, rank, rows, seed):
    gen = torch.Generator().manual_seed(seed + rank)
    device = f'npu:{rank}'

    def weight(k, n):
        w = torch.randint(-127, 128, (n, k), dtype=torch.int8, generator=gen)
        scale = torch.rand(n, generator=gen).mul_(1.e-4).add_(1.e-4)
        return npu.npu_format_cast(w.to(device), 29).T, scale.to(device)

    y = torch.randn(rows, 5120, generator=gen).half().to(device)
    # Vary local weights and y across ranks; residual and norm are replicated.
    gen.manual_seed(seed)
    r = torch.randn(rows, 5120, generator=gen).half().to(device)
    norm = torch.randn(5120, generator=gen).mul_(0.15).half().to(device)
    gen.manual_seed(seed + rank + 1000)
    return y, r, (norm, 1.e-6, *weight(5120, 8704), *weight(4352, 5120))


def probe(torch, lib, comm, rank, name, overlap):
    # A failed v7 DMA worker cannot safely receive 40 MiB in its 20 MiB
    # single slot. Require proof of two steps on every rank before timing.
    x = torch.zeros(2**21, device=f'npu:{rank}', dtype=torch.float16)
    y = torch.empty_like(x)
    path = '/dev/shm/vllm_shm_' + name
    with open(path, 'rb') as f:
        lib.shm_barrier(comm)
        if not rank:
            os.unlink(path)

        def seq():
            return struct.unpack('=Q', os.pread(f.fileno(), 8, rank * 128 + 8))[0]

        before = seq()
        rc = lib.shm_all_reduce(comm, y.data_ptr(), x.data_ptr(), x.numel(), 0, 0, None, 0)
        if rc or seq() - before != 1 + overlap:
            raise RuntimeError(f'rank={rank} 4 MiB SHM probe failed')
    lib.shm_barrier(comm)


def feed_plans(rows, parts, edges=None):
    if edges and 3 not in parts:
        raise ValueError('--edges requires --feed-y 3')
    plans = {}
    for k in parts:
        if k == 3:
            # Solve a*(rows-2*edge) ~= m*edge: the first MLP should cover
            # the next input transfer. At m/a ~ 1.4, 4096/3.4 ~= 1216.
            for edge in edges or ([1024, 1216, 1280] if rows == 4096 else [1024]):
                sizes = (edge, rows - 2 * edge, edge)
                if min(sizes) < 1024 or any(size % 16 for size in sizes):
                    raise ValueError('Y3 needs at least 1024 rows per slice, each a multiple of 16')
                plans[f'Y3-{edge}'] = sizes
        elif k in (2, 4) and rows % (16 * k) == 0:
            plans[f'Y{k}'] = (rows // k,) * k
        else:
            raise ValueError('Y2/Y4 need equal splits of 16-aligned rows')
    return plans


def feed_y(torch, lib, comm, side, mm, y, residual, weights, sizes, pipe):
    # As in pipe.run, the initial AR drains main; later ARs are synchronous
    # on side, so no NPU consumer can be queued before its input is ready.
    main = torch.npu.current_stream()
    reduced = torch.empty_like(y)
    output = torch.empty_like(y)
    start = 0
    pending, residuals = [], []
    for size in sizes:
        span = slice(start, start + size)
        if start == 0:
            pipe.reduce_into(lib, comm, reduced[span], y[span])
        else:
            with torch.npu.stream(side):
                pipe.reduce_into(lib, comm, reduced[span], y[span])
        down, r = pipe.mlp(torch, mm, reduced[span], residual[span], weights)
        ready = torch.npu.Event()
        ready.record(main)
        pending.append((ready, span, down))
        residuals.append(r)
        start += size
    # Queue cat after all down events, not after the final blocking DMA.
    # Keep all sources alive until the side stream has consumed each one.
    r = torch.cat(residuals, dim=0)
    with torch.npu.stream(side):
        for ready, span, down in pending:
            side.wait_event(ready)
            pipe.reduce_into(lib, comm, output[span], down)
    return output, r


def bench(args, rank, torch, npu, pipe, lib, comm):
    side = torch.npu.Stream()
    main = torch.npu.current_stream()
    modes = {'A': (main, 1)}
    for k in args.parts:
        modes[f'S{k}'] = (main, k)
        modes[f'P{k}'] = (side, k)
    for name, sizes in args.plans.items():
        modes[name] = (side, sizes)

    count = None
    if args.plans and args.overlap and os.getenv('SHM_HCCL_V8_PIPE') in ('1', '2'):
        count = lib.shm_v8_pipe_count
        count.argtypes = [ct.c_void_p]
        count.restype = ct.c_uint64
        lo = int(os.getenv('SHM_HCCL_V8_MIN_ROWS', '4096'))

    def mm(q, w, ws, xs):
        return npu.npu_quant_matmul(q, w, ws, pertoken_scale=xs, output_dtype=torch.float16)

    def step(mode):
        stream, k = modes[mode]
        if mode in args.plans:
            return feed_y(torch, lib, comm, stream, mm, y, r, weights, k, pipe)
        return pipe.run(torch, lib, comm, stream, mm, y, r, weights, k)

    def checked_step(mode):
        if not count:
            return step(mode)
        before = count(comm)
        result = step(mode)
        k = modes[mode][1]
        sizes = k if mode in args.plans else (args.rows // k,) * k
        hits = count(comm) - before
        if hits != 2 * sum(size >= lo for size in sizes):
            raise AssertionError(f'rank={rank} {mode} sizes={sizes} min_rows={lo} hits={hits}')
        return result

    for seed in (6251, 6252):
        y, r, weights = make_data(torch, npu, rank, args.rows, seed)
        ref = [x.cpu() for x in checked_step('A')]
        if not all(torch.isfinite(x).all() and x.count_nonzero() for x in ref):
            raise AssertionError('invalid serial reference')
        for mode in list(modes)[1:]:
            for label, x, expected in zip(('down', 'residual'), checked_step(mode), ref):
                diff = (x.cpu().view(torch.int16) != expected.view(torch.int16)).sum().item()
                if diff:
                    raise AssertionError(f'rank={rank} seed={seed} {mode} {label} {diff} bit mismatches')
    lib.shm_barrier(comm)
    if not rank:
        print('TP4 whole vs split: two seeds bitwise OK', args, flush=True)
    times = {mode: [] for mode in modes}
    for i in range(args.rounds):
        order = list(modes)
        offset = i % len(order)
        order = order[offset:] + order[:offset]
        for mode in order + order[::-1]:
            step(mode)
            torch.npu.synchronize()
            lib.shm_barrier(comm)
            start = perf_counter_ns()
            for _ in range(args.iters):
                step(mode)
            torch.npu.synchronize()
            lib.shm_barrier(comm)
            ms = (perf_counter_ns() - start) / (1.e6 * args.iters)
            times[mode].append(ms)
            if not rank:
                print(f'round={i + 1} {mode} {ms:.3f} ms/layer', flush=True)
    if not rank:
        for mode, samples in times.items():
            ms = median(samples)
            print(f'{mode} median={ms:.3f} ms/layer vs A {ms - median(times["A"]):+.3f} ms')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('lib')
    p.add_argument('--overlap', type=int, choices=(0, 1), default=1)
    p.add_argument('--parts', nargs='+', type=int, choices=(2, 4), default=[2, 4])
    p.add_argument('--feed-y', nargs='+', type=int, choices=(2, 3, 4), default=[])
    p.add_argument('--edges', nargs='+', type=int, help='Y3 outer slice rows')
    p.add_argument('--rows', type=int, default=4096)
    p.add_argument('--rounds', type=int, default=2)
    p.add_argument('--iters', type=int, default=5)
    p.add_argument('--pin-920', action='store_true')
    args = p.parse_args()
    if not 2048 <= args.rows <= 4096 or args.rows % (16 * max(args.parts)):
        p.error('2048..4096 rows, multiple of 16 per part required')
    try:
        args.plans = feed_plans(args.rows, args.feed_y, args.edges)
    except ValueError as exc:
        p.error(str(exc))
    if min(args.rounds, args.iters) < 1:
        p.error('positive rounds and iters required')
    run_id = os.getenv('TORCHELASTIC_RUN_ID')
    if (os.getenv('WORLD_SIZE') != '4' or os.getenv('LOCAL_WORLD_SIZE') != '4'
            or not run_id or run_id == 'none' or os.getenv('QWEN38_310P_PATCHES') == '1'):
        p.error('need one idle TP4 node with fresh torchrun rendezvous and auto patches off')
    rank = int(os.environ['LOCAL_RANK'])
    if args.pin_920:
        os.sched_setaffinity(0, range(16 * rank + 2, 16 * rank + 14))
    os.environ.update(SHM_HCCL_LIB_PATH=os.path.abspath(args.lib), SHM_HCCL_FP16_REDUCE='0',
                      SHM_HCCL_OMP_THREADS='10', SHM_HCCL_LARGE_OVERLAP=str(args.overlap),
                      SHM_HCCL_ASYNC_EAGER='0', SHM_HCCL_PART_REDUCE='0', SHM_HCCL_STATS='0')
    import torch
    import torch_npu
    import dense_attn_ascendc_27b as dense
    import runtime_27b_310p as runtime
    import v8_pipeline as pipe

    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    torch.npu.synchronize()  # create the ACL context before the v7 DMA worker
    dense._prime_runtime_state()
    if not dense._DENSE_ATTN_ACTIVE:
        raise RuntimeError('set QWEN38_DENSE_ATTN_LIB')
    name = 'pipe_' + hashlib.sha256(run_id.encode()).hexdigest()[:24]
    lib = runtime._load_shm_lib()
    comm = lib.shm_comm_init(name.encode(), 4, rank, 0)
    if not comm:
        raise RuntimeError('shm_comm_init failed')
    try:
        with torch.inference_mode():
            probe(torch, lib, comm, rank, name, args.overlap)
            bench(args, rank, torch, torch_npu, pipe, lib, comm)
    finally:
        lib.shm_comm_destroy(comm)


if __name__ == '__main__':
    main()
