# SPDX-License-Identifier: Apache-2.0
r"""Isolated v8 TP4 GDN->MLP->next GDN boundary benchmark. No model patches.

Place bench_v8_pipeline.py, v8_pipeline.py and v8_pipeline_edges.py beside it. In a v5
container on one idle machine with >1 GiB free /dev/shm:

    export PYTHONPATH=/tmp:/lab/qwen38_v2/patches:$PYTHONPATH
    export QWEN38_310P_PATCHES=0 QWEN38_CSRC_DIR=/lab/qwen38_v2/csrc
    SHM_HCCL_V8_PIPE=1 SHM_HCCL_V8_TILES=16 SHM_HCCL_V8_MIN_ROWS=1024 \
      SHM_HCCL_V8_THREADS=10 OMP_DYNAMIC=FALSE OMP_THREAD_LIMIT=10 OMP_NUM_THREADS=1 \
      timeout -k 10s 240s torchrun --nnodes=1 --nproc-per-node=4 --rdzv-backend=c10d \
      --rdzv-endpoint=127.0.0.1:0 --rdzv-id="$(python3 -c 'import uuid; print(uuid.uuid4())')" \
      bench_v8_pipeline_edges.py /tmp/libshm_hccl_v8.so --pin-920 --rows 4096

A = whole gated out MM, original P2, whole next norm/QKVZ. E = same, enqueue
residual cat early. B = E + overlap split gated output projection with first
AR. C = E + overlap next input norm and QKVZ with last AR. D = B+C. Both
complete current-layer return tensors (aux taps) and all three next-layer
inputs are checked bitwise. --attention compares C/D on post-attention gate
and output projection only (unchanged full PA is outside the benchmark).
--early compares Y's D vs K (same D, four early ARs); add --attention to
use full attention output projection instead. Set V8_SLOTS=1 and
V8_LANE_GATHER=1 (both prefixed SHM_HCCL_) in addition to the example above.
--gdn includes Y's full conv, WY, solve, HO and state update on both halves,
starting with a cold slot and precomputed mixed QKV and unsplit BA results.
Use the v10 convolution, V9_HALF and V10_MID_VIEW flags from V11_COMM.md.
BA itself is NOT timed or split: it would receive
the original full FP16 norm tensor. These are per-boundary times, not TTFT.
"""
import argparse
import ctypes as ct
import hashlib
import os
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace as NS
from unittest.mock import patch

if __package__:
    from . import bench_v8_pipeline as base
else:
    import bench_v8_pipeline as base


def make_step(torch, npu, dense, pipe, lib, comm, side, rows, rank, seed, attention=False, gdn=False):
    from v8_pipeline_edges import norm_into, schedule

    device = f'npu:{rank}'
    unused, r, weights = base.make_data(torch, npu, rank, rows, seed)
    del unused
    gen = torch.Generator().manual_seed(seed + 3000 + rank)

    def fp(*shape):
        return torch.randn(*shape, generator=gen).half().to(device)

    def linear(k, n):
        w = torch.randint(-127, 128, (n, k), dtype=torch.int8, generator=gen)
        s = torch.rand(n, generator=gen).mul_(1.e-4).add_(1.e-4)
        return npu.npu_format_cast(w.to(device), 29).T, s.to(device)

    core = fp(rows, 12, 128)
    z = fp(rows, 4096)[:, 2560:].view(rows, 12, 128)
    gw = fp(128).mul_(0.1).add_(1.)
    ow, oscale = linear(1536, 5120)
    iw, iscale = linear(5120, 4096)
    gen.manual_seed(seed + 4000)
    nw = fp(5120).mul_(0.1)
    ops = torch.ops.vllm

    def mm(q, w, ws, xs):
        return npu.npu_quant_matmul(q, w, ws, pertoken_scale=xs, output_dtype=torch.float16)

    if attention:
        attn_out = core.view(rows, 1536)
        gate = z.contiguous().view(rows, 1536)

        def gate_inputs(span):
            return ops.qwen38_full_attn_out_gate_quant_fp16(attn_out[span], gate[span], 2)

        def project(span):
            if os.getenv('QWEN38_V11_DENSE_NZ_AR') == '1':
                import v11_dense
                q, xs = ops.qwen38_full_attn_out_gate_quant_fp16(attn_out[span], gate[span], 1)
                return v11_dense.qbm(torch, q, ow, oscale, xs)
            q, xs = gate_inputs(span)
            return mm(q, ow, oscale, xs)

        def intermediates(span):
            return [t.cpu().contiguous() for t in (*gate_inputs(span), project(span))]

        if args_nz:
            os.environ['QWEN38_V11_DENSE_NZ_AR']='0'
        for full, first, second, dtype in zip(intermediates(slice(None)),
                intermediates(slice(0, rows // 2)), intermediates(slice(rows // 2, rows)),
                (torch.int8, torch.int32, torch.int16), strict=True):
            if not torch.equal(full.view(dtype), torch.cat((first, second)).view(dtype)):
                raise AssertionError(f'full attention post split mismatch: {rank=} {seed=} {dtype=}')
    else:
        if gdn:
            import runtime_27b_310p as runtime
            import v9_halfstate as hs
            mod = NS(fused_gdn_gating_pytorch=lambda: None,
                     maybe_save_kv_layer_to_connector=lambda *_: None)
            runtime._patch_gdn_gating_310p(mod)
            cache = fp(4, 10, 2560), fp(4, 12, 128, 128) * .125
            layer = NS(tp_size=4, activation='silu', kv_cache=cache,
                       conv1d=NS(weight=fp(2560, 1, 4) * .25, bias=None),
                       A_log=fp(12).float().mul_(.3).sub_(2.), dt_bias=fp(12).sub_(1.))
            meta = NS(num_actual_tokens=rows, num_prefills=1, num_decodes=0,
                      spec_sequence_masks=None, num_spec_decodes=0,
                      has_initial_state=torch.tensor([False], dtype=torch.bool, device=device),
                      non_spec_state_indices_tensor=torch.tensor([2], dtype=torch.int32, device=device),
                      non_spec_query_start_loc=torch.tensor([0, rows], dtype=torch.int32, device=device))
            mixed = fp(rows, 4096)[:, :2560]
            b, a = fp(rows, 24).chunk(2, dim=-1)
            parts = None

        def project(span):
            nonlocal parts
            if gdn:
                if not span.start:
                    parts = hs.prepare(layer, meta, mixed, b, a, mod=mod)
                x = parts.second() if span.start else parts.first()
            else:
                x = core[span]
            if os.getenv('QWEN38_V11_DENSE_NZ_AR') == '1':
                import v11_dense
                return v11_dense.gdn_out(torch,x,z[span],gw,ow,oscale,1.e-6,1)
            return ops.qwen38_gdn_rmsnorm_gated_quant_matmul_310p(
                x, z[span], gw, ow, oscale, 1.e-6, 1, 2)

    def step(mode):
        if args_nz:
            os.environ['QWEN38_V11_DENSE_NZ_AR'] = '1' if mode in ('N','P') else '0'
            os.environ['QWEN38_V11_DENSE_NZ_DOWN'] = '1' if mode == 'P' else '0'
            mode = 'D'
        early = mode == 'K'
        if early:
            mode = 'D'
        if mode in ('C', 'D'):
            next_r, fp16 = torch.empty_like(r), torch.empty_like(r)
        else:
            next_r = fp16 = None

        def next_input(out, residual, span):
            nonlocal next_r, fp16
            if mode in ('C', 'D'):
                q, xs = norm_into(torch, dense, out, residual, nw, span, next_r, fp16)
            else:
                next_r, fp16, q, xs = ops.qwen38_add_rmsnorm_fp16_quant_fp16(
                    out, residual, nw, 1.e-6, True, 2)
            return mm(q, iw, iscale, xs)

        out, post_r, qkvz = schedule(torch, pipe, lib, comm, side, mm, mode, r,
                                     weights, project, next_input, early=early, residual_dense=dense if args_nz else None)
        values = out, post_r, next_r, fp16, qkvz
        return (*values, *cache) if gdn else values

    return step


def bench(torch, npu, dense, pipe, lib, comm, rank, args):
    side = torch.npu.Stream()
    count = lib.shm_v8_pipe_count
    count.argtypes, count.restype = [ct.c_void_p], ct.c_uint64
    labels = ('aux_down', 'aux_residual', 'next_residual', 'BA_input', 'QKVZ')
    if args.gdn:
        labels += ('conv_state', 'ssm_state')
    order = 'CD' if args.attention else 'AEBCD'
    if args.early:
        from v8_pipeline_edges import bind_early
        bind_early(lib, comm)
        order = 'DK'
    if args_nz:
        order = 'DNP'
    reference = order[0]
    for seed in (6251, 6252):
        step = make_step(torch, npu, dense, pipe, lib, comm, side, args.rows, rank, seed, args.attention, args.gdn)
        for mode in order:
            before = count(comm)
            values = [x.cpu() for x in step(mode)]
            if count(comm) - before != 4:
                raise RuntimeError(f'rank={rank} {mode}: expected four v8 ARs')
            if mode == reference:
                ref = values
                if not all(x.dtype == torch.float16 and torch.isfinite(x).all()
                           and x.count_nonzero() for x in ref):
                    raise AssertionError('invalid reference')
            else:
                for name, x, expected in zip(labels, values, ref, strict=True):
                    if x.shape != expected.shape or x.dtype != expected.dtype:
                        raise AssertionError(f'{mode} {name} invalid shape or dtype')
                    diff = (x.view(torch.int16) != expected.view(torch.int16)).sum().item()
                    if diff:
                        raise AssertionError(f'{rank=} {seed=} {mode} {name}: {diff} bit mismatches')
        del values, ref
    lib.shm_barrier(comm)
    if not rank:
        print(f'TP4 {order} bitwise OK, 2 seeds, {labels}, 4 v8 ARs; {args}', flush=True)
    times = {mode: [] for mode in order}
    for i in range(args.rounds):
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
                print(f'round={i + 1} {mode} {ms:.3f} ms/boundary', flush=True)
        order = order[1:] + order[:1]
    if not rank:
        for mode, samples in times.items():
            ms = median(samples)
            print(f'{mode} median={ms:.3f} ms/boundary vs {reference} {ms - median(times[reference]):+.3f} ms')


args_nz = os.getenv('V11_BENCH_NZ') == '1'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('lib')
    p.add_argument('--rows', type=int, choices=(3584, 4096), default=4096)
    p.add_argument('--rounds', type=int, default=2)
    p.add_argument('--iters', type=int, default=5)
    p.add_argument('--pin-920', action='store_true')
    p.add_argument('--gdn', action='store_true', help='include split GDN in --early experiment')
    p.add_argument('--trace', action='store_true', help='log rank 0 SHM phases; diagnostic only')
    p.add_argument('--early', action='store_true', help='compare D vs early D callbacks')
    p.add_argument('--attention', action='store_true', help='compare intact PA output C vs split gate/projection D')
    args = p.parse_args()
    if args.gdn and (args.attention or not args.early or not os.getenv('QWEN38_V10_CONV_LIB')):
        p.error('--gdn requires --early and Y conv library, no --attention')
    run_id = os.getenv('TORCHELASTIC_RUN_ID')
    if (os.getenv('WORLD_SIZE') != '4' or os.getenv('LOCAL_WORLD_SIZE') != '4'
            or not run_id or run_id == 'none' or os.getenv('QWEN38_310P_PATCHES') == '1'
            or min(args.rounds, args.iters) < 1):
        p.error('use one idle TP4 node, fresh rendezvous, positive rounds/iters and auto patches off')
    rank = int(os.environ['LOCAL_RANK'])
    if args.pin_920:
        os.sched_setaffinity(0, range(16 * rank + 2, 16 * rank + 14))
    os.environ.update(SHM_HCCL_LIB_PATH=os.path.abspath(args.lib), SHM_HCCL_FP16_REDUCE='0',
                      SHM_HCCL_OMP_THREADS='10', SHM_HCCL_LARGE_OVERLAP='1',
                      SHM_HCCL_ASYNC_EAGER='0', SHM_HCCL_PART_REDUCE='0', SHM_HCCL_STATS='1' if args.trace else '0')
    import torch
    import torch_npu
    import dense_attn_ascendc_27b as dense
    import gdn_ascendc_27b as gdn
    import runtime_27b_310p as runtime
    import v8_pipeline as pipe

    if args.gdn:
        import vllm_ascend.vllm_ascend_C  # noqa: F401; 310P index_copy_ supports int32 state slots
        torch_npu.npu.set_compile_mode(jit_compile=False)
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    torch.npu.synchronize()
    dense._prime_runtime_state()
    gdn._init_runtime_state()
    if not dense._DENSE_ATTN_ACTIVE or not gdn._GDN_ACTIVE:
        raise RuntimeError('set QWEN38_CSRC_DIR for both v5 dense and GDN DSOs')
    name = 'edges_' + hashlib.sha256(run_id.encode()).hexdigest()[:24]
    lib = runtime._load_shm_lib()
    comm = lib.shm_comm_init(name.encode(), 4, rank, 0)
    if not comm:
        raise RuntimeError('shm_comm_init failed')
    try:
        with torch.inference_mode():
            base.probe(torch, lib, comm, rank, name, 1)
            if args.gdn:
                import vllm.forward_context as context
                fc = NS(attn_metadata={}, _qwen38_gdn_step_cache={})
                with patch.object(context, 'get_forward_context', lambda: fc):
                    bench(torch, torch_npu, dense, pipe, lib, comm, rank, args)
            else:
                bench(torch, torch_npu, dense, pipe, lib, comm, rank, args)
    finally:
        lib.shm_comm_destroy(comm)


if __name__ == '__main__':
    main()
