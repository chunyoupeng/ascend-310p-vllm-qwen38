r"""Idle TP4 only, >2 GiB free /dev/shm. Run in a writable directory, e.g. /tmp.
Place bench_v7_large.py beside this script. Compile per shm_hccl_v8.cpp.

    SHM_HCCL_V8_PIPE=1 SHM_HCCL_V8_TILES=32 SHM_HCCL_V8_MIN_ROWS=1024 \
      OMP_DYNAMIC=FALSE OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=10 timeout -k 10s 180s \
      torchrun --nnodes=1 --nproc-per-node=4 --rdzv-backend=c10d \
      --rdzv-endpoint=127.0.0.1:0 --rdzv-id="$(python3 -c 'import uuid; print(uuid.uuid4())')" \
      /path/to/bench_v8_rows.py /tmp/libshm_hccl_v8.so --pin-920

Same v8 .so, A=pipeline disabled (v7 overlap), B=pipeline enabled. Check two
seeds bitwise on every rank, including untouched suffix and dispatch count,
then time eager ARs in ABBA order. Includes end barrier. Not model TTFT.
With --slots 1 or 2, A and B both use PIPE=1. Only B reuses shared scratch.
With --slots 1 --lane-gather, both use one slot; B alone stripes the gather.
With --local, both stripe the gather; B skips copying the local shard and
uses non-temporal gather. With V8_TILES=16, B uses 20/24 tiles at 1792/2048.
Use --trace only to diagnose rank 0 body time after stream drain, not for timing.
"""
import argparse
import ctypes as ct
import hashlib
import os
from contextlib import ExitStack
from statistics import median
from time import perf_counter_ns

if __package__:
    from .bench_v7_large import ELEMS, prepare
else:
    from bench_v7_large import ELEMS, prepare


def run(lib, comm, rows, x, y, iters):
    for _ in range(iters):
        if lib.shm_all_reduce(comm, y, x, rows * 5120, 0, 0, None, 0):
            raise RuntimeError(f'shm_all_reduce failed: rows={rows}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('lib')
    p.add_argument('--rows', type=int, nargs='+', default=[1023, 1024, 1025, 1328, 1808, 2048, 3584, 3616, 4095, 4096, 4097])
    p.add_argument('--rounds', type=int, default=2)
    p.add_argument('--iters', type=int, default=8)
    p.add_argument('--pin-920', action='store_true')
    p.add_argument('--slots', type=int, choices=(1, 2))
    p.add_argument('--lane-gather', action='store_true')
    p.add_argument('--local', action='store_true')
    p.add_argument('--trace', action='store_true')
    args = p.parse_args()
    mode = os.getenv('SHM_HCCL_V8_PIPE')
    lo = int(os.getenv('SHM_HCCL_V8_MIN_ROWS', '4096'))
    if mode not in ('1', '2') or not 1024 <= lo <= 4096 or not any(lo <= t <= 4096 for t in args.rows):
        p.error('set SHM_HCCL_V8_PIPE=1 or 2 and choose at least one eligible row count')
    if args.local and not args.lane_gather:
        p.error('--local requires --lane-gather')
    if args.lane_gather and args.slots != 1:
        p.error('--lane-gather requires --slots 1')
    if args.slots and mode != '1':
        p.error('--slots requires SHM_HCCL_V8_PIPE=1')
    if min(args.rounds, args.iters) <= 0 or min(args.rows) < 512 or max(args.rows) >= 8192:
        p.error('positive --rounds and --iters, 512..8191 rows required')
    run_id = os.getenv('TORCHELASTIC_RUN_ID', '')
    if os.getenv('WORLD_SIZE') != '4' or os.getenv('LOCAL_WORLD_SIZE') != '4' or run_id in ('', 'none'):
        p.error('use torchrun with a fresh --rdzv-id on exactly one idle TP4 node')
    rank = int(os.environ['LOCAL_RANK'])
    if args.pin_920:
        os.sched_setaffinity(0, range(16 * rank + 2, 16 * rank + 14))

    import torch
    import torch_npu  # noqa: F401

    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    lib = ct.CDLL(args.lib)
    ptr, i = ct.c_void_p, ct.c_int
    lib.shm_comm_init.argtypes = [ct.c_char_p, i, i, i]
    lib.shm_comm_init.restype = ptr
    lib.shm_comm_destroy.argtypes = [ptr]
    lib.shm_comm_destroy.restype = None
    lib.shm_barrier.argtypes = [ptr]
    lib.shm_all_reduce.argtypes = [ptr, ptr, ptr, ct.c_size_t, i, i, ptr, i]
    lib.shm_v8_pipe_count.argtypes = [ptr]
    lib.shm_v8_pipe_count.restype = ct.c_uint64
    if args.slots:
        lib.shm_v8_slots.argtypes = [ptr]
        lib.shm_v8_slots.restype = ct.c_uint
    if args.lane_gather:
        lib.shm_v8_lane_gather.argtypes = [ptr]
        lib.shm_v8_lane_gather.restype = ct.c_uint
    if args.local:
        lib.shm_v11_local.argtypes = [ptr]
        lib.shm_v11_local.restype = ct.c_uint
    host = torch.empty(ELEMS, device='cpu', dtype=torch.float16)
    expected = torch.empty_like(host)
    poison = torch.full_like(host, 1234.)
    x = torch.empty_like(host, device=f'npu:{rank}')
    y = torch.empty_like(x)
    xp, yp = x.data_ptr(), y.data_ptr()
    os.environ.update(SHM_HCCL_FP16_REDUCE='0', SHM_HCCL_STATS='1' if args.trace else '0', SHM_HCCL_OMP_THREADS='10',
                      SHM_HCCL_LARGE_OVERLAP='1', SHM_HCCL_ASYNC_EAGER='0', SHM_HCCL_PART_REDUCE='0')
    prefix = hashlib.sha256(run_id.encode()).hexdigest()[:24]
    with ExitStack() as stack:
        comms = []
        for b in (0, 1):
            os.environ['SHM_HCCL_V8_PIPE'] = mode if b or args.slots else '0'
            slots = args.slots if args.slots and (b or args.lane_gather) else 0
            os.environ['SHM_HCCL_V8_SLOTS'] = str(slots)
            striped = int(args.lane_gather and (b or args.local))
            os.environ['SHM_HCCL_V8_LANE_GATHER'] = str(striped)
            os.environ['SHM_HCCL_V11_LOCAL'] = str(b if args.local else 0)
            comm = lib.shm_comm_init(f'rows_{prefix}_{b}'.encode(), 4, rank, 1)
            if not comm:
                raise RuntimeError('shm_comm_init failed')
            stack.callback(lib.shm_comm_destroy, comm)
            if args.slots and lib.shm_v8_slots(comm) != slots:
                raise RuntimeError(f'rank={rank} B={b} scratch slot mismatch')
            if args.local and lib.shm_v11_local(comm) != b:
                raise RuntimeError(f'rank={rank} B={b} local mode mismatch')
            if args.lane_gather and lib.shm_v8_lane_gather(comm) != striped:
                raise RuntimeError(f'rank={rank} B={b} gather mode mismatch')
            comms.append(comm)
        for seed in (6251, 6252):
            prepare(torch, rank, seed, host, expected)
            x.copy_(host)
            for rows in args.rows:
                n = rows * 5120
                for b, comm in enumerate(comms):
                    y.copy_(poison)
                    torch.npu.synchronize()
                    before = lib.shm_v8_pipe_count(comm)
                    run(lib, comm, rows, xp, yp, 1)
                    torch.npu.synchronize()
                    hits = lib.shm_v8_pipe_count(comm) - before
                    out = y.cpu().view(torch.int16)
                    if (hits != int((b or args.slots is not None) and lo <= rows <= 4096) or
                            not torch.equal(out[:n], expected[:n].view(torch.int16)) or
                            not torch.equal(out[n:], poison[n:].view(torch.int16))):
                        raise AssertionError(f'rank={rank} seed={seed} B={b} rows={rows} hits={hits}: dispatch/SUM/guard')
        lib.shm_barrier(comms[1])
        if not rank:
            with open(args.lib, 'rb') as f:
                print('sha256:', hashlib.sha256(f.read()).hexdigest())
            ab = f'A=pipe1 B=pipe1 slots={args.slots}' if args.slots else f'A=off B=pipe{mode}'
            if args.lane_gather:
                ab = 'slots=1 A=original B=lane-gather'
            if args.local:
                ab = 'slots=1 lane-gather A=original B=local'
            print(f'TP4 dispatch, SUM and guard OK; {ab} min_rows={lo} {args}', flush=True)
        for rows in args.rows:
            times = [[], []]
            for b in (0, 1, 1, 0) * args.rounds:
                comm = comms[b]
                run(lib, comm, rows, xp, yp, 2)
                torch.npu.synchronize()
                lib.shm_barrier(comm)
                start = perf_counter_ns()
                run(lib, comm, rows, xp, yp, args.iters)
                torch.npu.synchronize()
                lib.shm_barrier(comm)
                times[b].append((perf_counter_ns() - start) / (1e6 * args.iters))
            if not rank:
                a, b = map(median, times)
                print(f'rows={rows} hit={int(lo <= rows <= 4096)} median ms/AR A={a:.3f} B={b:.3f} '
                      f'change={100 * (b / a - 1):+.2f}%', flush=True)


if __name__ == '__main__':
    main()
