"""Idle 310P3 TP4 only. Same rebuilt v7 library for A=off, B=Q8_EARLY_TEAM.

    OMP_NUM_THREADS=1 timeout -k 10s 180s torchrun --standalone --nproc-per-node=4 \
        bench_v7_q8_team.py /path/to/libshm_hccl_v7.so --rounds 3 --pin-920

Allow >2 GiB free /dev/shm for two independent v7 communicators. Use --pin-920
only with the 64-core Kunpeng mapping in test_v7_fp32.cpp. This is 138 synthetic
80 KiB graph ARs, not model throughput. Time includes stream drain and a final
rank barrier per group of replays. Check both AR dispatch counts and every bit
on all ranks after changing captured inputs. No profiling inside the timed runs.
"""
import argparse
import ctypes as ct
import os
from statistics import median
from time import perf_counter_ns


CALLS = 138
N = 8 * 5120


def bind(path):
    lib = ct.CDLL(path)
    ptr, i = ct.c_void_p, ct.c_int
    lib.shm_comm_init.argtypes = [ct.c_char_p, i, i, i]
    lib.shm_comm_init.restype = ptr
    lib.shm_all_reduce.argtypes = [ptr, ptr, ptr, ct.c_size_t, i, i, ptr, i]
    lib.shm_barrier.argtypes = [ptr]
    lib.shm_q8_early_count.argtypes = [ptr]
    lib.shm_q8_early_count.restype = ct.c_uint64
    lib.shm_comm_destroy.argtypes = [ptr]
    lib.shm_comm_destroy.restype = None
    return lib


def capture(torch, lib, comm, x, y):
    graph = torch.npu.NPUGraph()
    torch.npu.synchronize()
    with torch.npu.graph(graph):
        if not torch.npu.is_current_stream_capturing():
            raise RuntimeError("missing graph capture")
        stream = torch.npu.current_stream().npu_stream
        for i in range(CALLS):
            off = i * N * 2
            if lib.shm_all_reduce(comm, y.data_ptr() + off, x.data_ptr() + off, N, 0, 0, stream, 1):
                raise RuntimeError("shm_all_reduce failed")
    torch.npu.synchronize()
    return graph


def check(torch, lib, comms, graphs, x, y, rank):
    rng = torch.Generator().manual_seed(6251)
    for rep in range(2):
        # Changing every AR catches stale slots. The first lane distinguishes
        # pairwise FP32 from sequential FP32; the rest stress FP16 rounding.
        host = torch.randint(-4096, 4097, (4, CALLS, N), generator=rng, dtype=torch.int32).float()
        host[::2] *= 0.125
        host[1::2] *= 2**-13
        host[:, :, 0] = torch.tensor([32768, 2**-11, -32768, 2**-11])[:, None]
        host = host.half()
        a, b, c, d = host.float()
        expected = ((a + b) + (c + d)).half().view(torch.int16)
        x.copy_(host[rank])
        for mode, graph in enumerate(graphs):
            y.fill_(float('nan'))
            torch.npu.synchronize()
            before = lib.shm_q8_early_count(comms[mode])
            graph.replay()
            torch.npu.synchronize()
            hits = lib.shm_q8_early_count(comms[mode]) - before
            if hits != mode * CALLS or not torch.equal(y.cpu().view(torch.int16), expected):
                raise AssertionError(f"rank={rank} replay={rep} mode={mode} hits={hits}: dispatch/SUM mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lib")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--iters", type=int, default=12)
    parser.add_argument("--pin-920", action="store_true")
    args = parser.parse_args()
    if min(args.iters, args.rounds) <= 0:
        parser.error("positive --rounds and --iters required")
    if os.getenv("WORLD_SIZE") != "4" or os.getenv("LOCAL_WORLD_SIZE") != "4":
        parser.error("run with torchrun on exactly one idle TP4 node")
    rank = int(os.environ["LOCAL_RANK"])
    if args.pin_920:
        os.sched_setaffinity(0, range(16 * rank + 2, 16 * rank + 14))

    import torch
    import torch_npu  # noqa: F401

    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    lib = bind(args.lib)
    os.environ.update(SHM_HCCL_PART_REDUCE="0", SHM_HCCL_FP16_REDUCE="0", SHM_HCCL_STATS="0",
                      SHM_HCCL_OMP_MIN_ELEMS="16384", SHM_HCCL_OMP_MAX_ELEMS="65536",
                      SHM_HCCL_OMP_THREADS="10", SHM_HCCL_ASYNC_EAGER="0")
    x = torch.empty((CALLS, N), device=f"npu:{rank}", dtype=torch.float16)
    y = torch.empty_like(x)
    comms, graphs = [], []  # two graphs share x/y, never replay concurrently
    for mode in (0, 1):
        os.environ["SHM_HCCL_Q8_EARLY_TEAM"] = str(mode)
        name = f"q8_{os.environ['TORCHELASTIC_RUN_ID']}_{mode}".encode()
        comm = lib.shm_comm_init(name, 4, rank, 1)
        if not comm:
            raise RuntimeError("shm_comm_init failed")
        comms.append(comm)
        graphs.append(capture(torch, lib, comm, x, y))
    check(torch, lib, comms, graphs, x, y, rank)
    lib.shm_barrier(comms[0])
    if not rank:
        print(f"TP4 bitwise OK, early hits A=0 B={CALLS}/replay; {args}", flush=True)
    timings = [[], []]
    for mode in (0, 1, 1, 0) * args.rounds:
        comm = comms[mode]
        for _ in range(4):
            graphs[mode].replay()
        torch.npu.synchronize()
        lib.shm_barrier(comm)
        start = perf_counter_ns()
        for _ in range(args.iters):
            graphs[mode].replay()
        torch.npu.synchronize()
        lib.shm_barrier(comm)
        ms = (perf_counter_ns() - start) / (1e6 * args.iters)
        timings[mode].append(ms)
        if not rank:
            print(f"{'AB'[mode]} {ms:.3f} ms/{CALLS} ARs ({ms * 1000 / CALLS:.2f} us/AR)", flush=True)
    if not rank:
        a, b = map(median, timings)
        print(f"median ms/{CALLS} ARs A={a:.3f} B={b:.3f} change={100 * (b / a - 1):+.2f}%")
    graphs.clear()
    for comm in comms:
        lib.shm_comm_destroy(comm)


if __name__ == "__main__":
    main()
