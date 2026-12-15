r"""TP4 DMA-only probe, idle node, >1 GiB free /dev/shm. No rebuild required.

    OMP_NUM_THREADS=1 timeout -k 10s 180s torchrun --nnodes=1 --nproc-per-node=4 \
      --rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:0 \
      --rdzv-id="$(python3 -c 'import uuid; print(uuid.uuid4())')" \
      /path/bench_v8_dma.py /path/libshm_hccl_v8.so --pin-920 --tiles 1 16

Two persistent ACL-context threads per rank, separate device input/output and
host buffers. Each worker transfers a whole timed group without CPU reduction,
per-tile cross-rank waits, or producer/consumer handshakes. Uses synchronous
aclrtMemcpy via CDLL (GIL released); includes Python calls and an end barrier,
so this is a throughput diagnostic, NOT a theoretical floor or an AR time.
DP/DS = D2H pinned/rank-local tmpfs; HP = pinned H2D. '+' = simultaneous.
"""
import argparse
import ctypes as ct
import hashlib
import mmap
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from statistics import median
from threading import Barrier
from time import perf_counter_ns


def jobs(dst, src, size, tiles, kind):
    n, tail = divmod(size, tiles)
    if tail or not n:
        raise ValueError('tiles must evenly divide the byte count')
    return [(dst + off, n, src + off, n, kind) for off in range(0, size, n)]


def group(lib, comm, pool, d2h, h2d, iters):
    ready, start = Barrier(3, timeout=30), Barrier(3, timeout=30)

    def worker(copies):
        copy = lib.aclrtMemcpy
        ready.wait()
        start.wait()
        for _ in range(iters):
            for args in copies:
                rc = copy(*args)
                if rc:
                    raise RuntimeError(f'aclrtMemcpy kind={args[-1]} failed: {rc}')

    futures = [pool.submit(worker, copies) for copies in (d2h, h2d)]
    ready.wait()
    lib.shm_barrier(comm)
    t0 = perf_counter_ns()
    start.wait()
    for f in futures:
        f.result()
    lib.shm_barrier(comm)
    return (perf_counter_ns() - t0) / (1e6 * iters)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('lib')
    p.add_argument('--rows', type=int, choices=(1024, 2048, 4096), default=2048)
    p.add_argument('--tiles', type=int, nargs='+', choices=(1, 4, 8, 16, 32), default=[1, 16])
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--iters', type=int, default=16)
    p.add_argument('--pin-920', action='store_true')
    args = p.parse_args()
    run_id = os.getenv('TORCHELASTIC_RUN_ID', '')
    if os.getenv('WORLD_SIZE') != '4' or os.getenv('LOCAL_WORLD_SIZE') != '4' or run_id in ('', 'none'):
        p.error('use torchrun with a fresh --rdzv-id on exactly one idle TP4 node')
    if min(args.rounds, args.iters) <= 0:
        p.error('positive --rounds and --iters required')
    rank = int(os.environ['LOCAL_RANK'])
    if args.pin_920:
        os.sched_setaffinity(0, range(16 * rank + 2, 16 * rank + 14))

    import torch
    import torch_npu  # noqa: F401

    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    size = args.rows * 5120 * 2
    rng = torch.Generator().manual_seed(6251 + rank)
    send = torch.randint(0, 256, (size,), dtype=torch.uint8, generator=rng)
    recv = torch.randint(0, 256, (size,), dtype=torch.uint8, generator=rng)
    x = send.to(f'npu:{rank}')
    y = torch.empty_like(x)
    torch.npu.synchronize()
    lib = ct.CDLL(args.lib)
    ptr, i, n = ct.c_void_p, ct.c_int, ct.c_size_t
    lib.shm_comm_init.argtypes = [ct.c_char_p, i, i, i]
    lib.shm_comm_init.restype = ptr
    lib.shm_comm_destroy.argtypes = [ptr]
    lib.shm_comm_destroy.restype = None
    lib.shm_barrier.argtypes = [ptr]
    lib.aclrtMemcpy.argtypes = [ptr, n, ptr, n, i]
    lib.aclrtMallocHost.argtypes = [ct.POINTER(ptr), n]
    lib.aclrtFreeHost.argtypes = [ptr]
    lib.aclrtGetCurrentContext.argtypes = [ct.POINTER(ptr)]
    lib.aclrtSetCurrentContext.argtypes = [ptr]
    memcmp = ct.CDLL(None).memcmp
    memcmp.argtypes = [ptr, ptr, n]
    ctx, pin = ptr(), ptr()
    if lib.aclrtGetCurrentContext(ct.byref(ctx)) or not ctx.value:
        raise RuntimeError('missing ACL context')

    def bind():
        if lib.aclrtSetCurrentContext(ctx):
            raise RuntimeError('worker ACL context binding failed')

    # Only use the library communicator for rank barriers; disable its DMA helpers.
    os.environ['SHM_HCCL_LARGE_OVERLAP'] = '0'
    prefix = hashlib.sha256(run_id.encode()).hexdigest()[:24]
    with ExitStack() as stack:
        comm = lib.shm_comm_init(f'dma_{prefix}'.encode(), 4, rank, 1)
        if not comm:
            raise RuntimeError('shm_comm_init failed')
        stack.callback(lib.shm_comm_destroy, comm)
        if lib.aclrtMallocHost(ct.byref(pin), 2 * size) or not pin.value:
            raise RuntimeError('aclrtMallocHost failed')
        stack.callback(lib.aclrtFreeHost, pin)
        f = stack.enter_context(tempfile.TemporaryFile(dir='/dev/shm'))
        f.truncate(size)
        buf = stack.enter_context(mmap.mmap(f.fileno(), size))
        shared = ct.addressof(ct.c_char.from_buffer(buf))
        ct.memmove(pin.value + size, recv.data_ptr(), size)
        pool = stack.enter_context(ThreadPoolExecutor(2, initializer=bind))
        for tiles in args.tiles:
            dp = jobs(pin.value, x.data_ptr(), size, tiles, 2)
            ds = jobs(shared, x.data_ptr(), size, tiles, 2)
            hp = jobs(y.data_ptr(), pin.value + size, size, tiles, 1)
            modes = {'DP': (dp, []), 'DS': (ds, []), 'HP': ([], hp),
                     'DP+HP': (dp, hp), 'DS+HP': (ds, hp)}
            for mode, (d2h, h2d) in modes.items():
                if d2h:
                    ct.memset(d2h[0][0], 0, size)
                if h2d:
                    y.copy_(send)
                torch.npu.synchronize()
                group(lib, comm, pool, d2h, h2d, 2)
                if ((d2h and memcmp(d2h[0][0], send.data_ptr(), size)) or
                        (h2d and not torch.equal(y.cpu(), recv))):
                    raise AssertionError(f'rank={rank} {mode} tiles={tiles}: DMA mismatch')
            lib.shm_barrier(comm)
            if not rank:
                print(f'TP4 DMA bitwise OK rows={args.rows} tiles={tiles}', flush=True)
            samples = {m: [] for m in modes}
            for r in range(args.rounds):
                order = list(modes)[::1 if r % 2 == 0 else -1]
                for mode in order:
                    samples[mode].append(group(lib, comm, pool, *modes[mode], args.iters))
            if not rank:
                for mode, values in samples.items():
                    ms = median(values)
                    gib_s = size * (2 if '+' in mode else 1) * 1000 / (ms * 2**30)
                    print(f'tiles={tiles} {mode} median={ms:.3f} ms aggregate={gib_s:.2f} GiB/s/rank', flush=True)


if __name__ == '__main__':
    main()
