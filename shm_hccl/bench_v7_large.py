r"""Idle 310P3 TP4 only; >2 GiB free /dev/shm. No rebuild. Run from shm_hccl/:

    OMP_DYNAMIC=FALSE OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=10 timeout -k 10s 180s \
      torchrun --nnodes=1 --nproc-per-node=4 --rdzv-backend=c10d \
      --rdzv-endpoint=127.0.0.1:0 --rdzv-id="$(python3 -c 'import uuid; print(uuid.uuid4())')" \
      bench_v7_large.py /path/to/libshm_hccl_v7.so --pin-920

A: 2x4096 rows, LARGE_OVERLAP=1 (two halves per AR); B: 1x8192, same
communicator, automatic partitioned fallback; C: 2x4096, LARGE_OVERLAP=0.
Compare equal-volume eager AR time, NOT model TTFT. Includes stream drain and
one end barrier per timed group. Use --pin-920 only for the 64-core mapping
in test_v7_fp32.cpp. Use a fresh rendezvous ID. Requires v7 RankSync layout.
CANN needs a writable working directory for kernel_meta. In a networkless
container use --hostname localhost and run from /tmp with absolute paths.
"""
import argparse
import ctypes as ct
import hashlib
import os
import struct
from contextlib import ExitStack
from statistics import median
from time import perf_counter_ns


ELEMS = 8192 * 5120
PROBE = 4 * 1024 * 1024 // 2  # 4 MiB of FP16 fits one 20 MiB slot even without a DMA worker


def run(lib, comm, mode, x, y, iters=1):
    n = {'A': ELEMS // 2, 'B': ELEMS, 'C': ELEMS // 2, 'probe': PROBE}[mode]
    for _ in range(iters):
        for off in range(0, PROBE if mode == 'probe' else ELEMS, n):
            if lib.shm_all_reduce(comm, y + off * 2, x + off * 2, n, 0, 0, None, 0):
                raise RuntimeError(f'{mode}: shm_all_reduce failed')


def check_path(lib, comm, mode, x, y, fd, rank):
    # Only the local rank writes its own arrive_seq; eager large calls are
    # synchronous. Read our own benchmark file, never dereference private ABI.
    def seq():
        return struct.unpack('=Q', os.pread(fd, 8, rank * 128 + 8))[0]

    before = seq()
    run(lib, comm, mode, x, y)
    steps = seq() - before
    expected = {'probe': 2, 'A': 4, 'B': 1, 'C': 2}[mode]
    if steps != expected:
        raise RuntimeError(f'rank={rank} {mode} steps={steps}, expected {expected}; check v7 layout / DMA worker')


def prepare(torch, rank, seed, host, expected):
    # Generate the same oracle on each rank in bounded CPU scratch space.
    rng = torch.Generator().manual_seed(seed)
    for start in range(0, ELEMS, 1 << 20):
        s = slice(start, start + (1 << 20))
        v = torch.randint(-4096, 4097, (4, host[s].numel()), generator=rng, dtype=torch.int32).float()
        v[::2] *= 0.125
        v[1::2] *= 2**-13
        # Pairwise FP32 gives zero, left-fold FP32 gives 2^-11.
        v[:, 0] = torch.tensor([32768, 2**-11, -32768, 2**-11])
        v = v.half()
        host[s] = v[rank]
        a, b, c, d = v.float()
        expected[s] = ((a + b) + (c + d)).half()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('lib')
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--iters', type=int, default=12)
    p.add_argument('--pin-920', action='store_true')
    args = p.parse_args()
    if min(args.rounds, args.iters) <= 0:
        p.error('positive --rounds and --iters required')
    if os.getenv('WORLD_SIZE') != '4' or os.getenv('LOCAL_WORLD_SIZE') != '4':
        p.error('use torchrun on exactly one idle TP4 node')
    run_id = os.environ['TORCHELASTIC_RUN_ID']
    if run_id in ('', 'none'):
        p.error('use a unique --rdzv-id')
    prefix = hashlib.sha256(run_id.encode()).hexdigest()[:24]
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
    host = torch.empty(ELEMS, device='cpu', dtype=torch.float16)
    expected = torch.empty_like(host)
    x = torch.empty_like(host, device=f'npu:{rank}')
    x.copy_(host.zero_())
    y = torch.empty_like(x)
    poison = torch.full_like(host, float('nan'))
    torch.npu.synchronize()
    os.environ.update(SHM_HCCL_FP16_REDUCE='0', SHM_HCCL_STATS='0', SHM_HCCL_OMP_THREADS='10',
                      SHM_HCCL_ASYNC_EAGER='0', SHM_HCCL_PART_REDUCE='0')
    comms, files = {}, {}
    with ExitStack() as stack:
        for overlap in (1, 0):
            os.environ['SHM_HCCL_LARGE_OVERLAP'] = str(overlap)
            name = f'large_{prefix}_{overlap}'
            comm = lib.shm_comm_init(name.encode(), 4, rank, 0)
            if not comm:
                raise RuntimeError('shm_comm_init failed')
            stack.callback(lib.shm_comm_destroy, comm)
            comms[overlap] = comm
            path = f'/dev/shm/vllm_shm_{name}'
            files[overlap] = stack.enter_context(open(path, 'rb')).fileno()
            lib.shm_barrier(comm)  # all ranks opened their own read-only fd
            if not rank:
                os.unlink(path)
        xp, yp = x.data_ptr(), y.data_ptr()
        # No 40 MiB call until every rank has demonstrated two-half dispatch.
        # A mixed failed-worker case may stall here; keep the external timeout.
        check_path(lib, comms[1], 'probe', xp, yp, files[1], rank)
        lib.shm_barrier(comms[1])
        for seed in (6251, 6252):
            prepare(torch, rank, seed, host, expected)
            x.copy_(host)
            for mode in 'ABC':
                y.copy_(poison)
                torch.npu.synchronize()
                overlap = mode != 'C'
                check_path(lib, comms[overlap], mode, xp, yp, files[overlap], rank)
                torch.npu.synchronize()
                if not torch.equal(y.cpu().view(torch.int16), expected.view(torch.int16)):
                    raise AssertionError(f'rank={rank} mode={mode} seed={seed} FP32 SUM mismatch')
        lib.shm_barrier(comms[1])
        if not rank:
            with open(args.lib, 'rb') as f:
                print('sha256:', hashlib.sha256(f.read()).hexdigest())
            print(f'TP4 bitwise OK; A=2x40MiB overlap B=1x80MiB fallback C=2x40MiB fallback {args}', flush=True)
        timings = {m: [] for m in 'ABC'}
        for r in range(args.rounds):
            order = 'ABC'[r % 3:] + 'ABC'[:r % 3]
            for mode in order + order[::-1]:
                comm = comms[mode != 'C']
                run(lib, comm, mode, xp, yp, 2)
                torch.npu.synchronize()
                lib.shm_barrier(comm)
                start = perf_counter_ns()
                run(lib, comm, mode, xp, yp, args.iters)
                torch.npu.synchronize()
                lib.shm_barrier(comm)
                ms = (perf_counter_ns() - start) / (1e6 * args.iters)
                timings[mode].append(ms)
                if not rank:
                    print(f'round={r + 1} {mode} {ms:.3f} ms/80MiB', flush=True)
        if not rank:
            base = median(timings['A'])
            for mode, samples in timings.items():
                ms = median(samples)
                print(f'{mode} median={ms:.3f} ms/80MiB vs A={100 * (ms / base - 1):+.2f}%')


if __name__ == '__main__':
    main()
