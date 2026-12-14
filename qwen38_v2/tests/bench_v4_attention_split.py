# SPDX-License-Identifier: Apache-2.0
"""Non-production Split-KV probe. Requires a designated idle 310P3.

bash csrc/build_dense_attn_27b_310p.sh csrc/v4_attention_split.cpp /tmp/v4.so
python3 tests/bench_v4_attention_split.py /tmp/v4.so --device 0 --split-only
python3 tests/bench_v4_attention_split.py /tmp/v4.so --device 0 --diagnose --lengths 2049 2055 99969

--split-only is an independent CPU FP32 gate, not a waiver for diagnostics.
At lengths >=2048 it also checks a near-underflow case against a closed-form
FP64 oracle on the largest supplied length and 100003 if present.
--diagnose runs all three paths and exits nonzero on any accuracy failure.

Two kernels per graph: paged online softmax, then deterministic FP32 merge.
Compare to both the production SplitFuse v2 and an independent FP32 reference.
A changed summation order is expected; this test does NOT certify bit equality
or model quality, and does not install or enable a backend.
"""
from __future__ import annotations

import argparse
import ctypes
import math

import torch

if __package__:
    from .bench_v4_attention import Case, BLOCK, D, H, MAX_LEN, Q, check, compare, measure
else:
    from bench_v4_attention import Case, BLOCK, D, H, MAX_LEN, Q, check, compare, measure


GATE_LENGTHS = [8, 9, 65, 129, 257, 1024, 2048, 2049, 2055, 2056, 50000,
                99968, 99969, 99975, 99976, 100003, 100033]


def extreme_inputs(length):
    # One early peak, then a long tail: exp(-17.40625) < 2**-25. Only
    # the split containing the first key sees that entire gap. A marker
    # scale of 4096 keeps even a single forbidden tail entry observable.
    if length < 2048:
        raise ValueError('underflow probe requires at least 2048 tokens')
    gap = 17.40625
    q = torch.zeros(Q, H, D, dtype=torch.float16)
    q[:, :, 0] = 16
    k = torch.zeros(length, 1, D, dtype=torch.float16)
    k[0, 0, 0] = gap
    v = torch.full_like(k, 10.0)
    v[0] = 0
    v[:, :, :Q] = 0
    v[-Q:, 0, :Q] = torch.eye(Q) * 4096
    # The first key has weight exp(gap); every other visible key has 1.
    # Avoid an FP32 softmax over a very long nearly uniform tail here.
    n_tail = torch.arange(length-Q, length, dtype=torch.float64)
    denom = math.exp(gap) + n_tail
    ref = torch.empty(Q, H, D, dtype=torch.float64)
    ref[:, :, Q:] = (10.0 * n_tail / denom)[:, None, None]
    markers = torch.ones(Q, Q, dtype=torch.float64).tril() * 4096
    ref[:, :, :Q] = (markers / denom[:, None])[:, None, :]
    return q, k, v, ref.float()


class SplitCase(Case):
    def __init__(self, npu, device, width, library, names):
        super().__init__(npu, device, width, names)
        self.workspace = torch.empty(8, Q*H*(D+2), device=device, dtype=torch.float32)
        self.zero = torch.zeros(BLOCK, D, dtype=torch.float16, device=device)
        self.launch = ctypes.CDLL(library).launch_dense_v4_split_v2
        self.launch.argtypes = [ctypes.c_void_p]*9 + [ctypes.c_uint32]*2
        self.launch.restype = ctypes.c_int
        self.clear_cache()

    def clear_cache(self):
        device, width = self.device, self.width
        # Ensure all physical slots are finite. 0 * NaN is NaN even when
        # masked. The harness is isolated, not a shared serving KV pool.
        zero = torch.zeros(4096, 1, D, dtype=torch.float16, device=device)
        slots = torch.arange(width, dtype=torch.int32).to(device)
        for start in range(0, width, 4096):
            idx = slots[start:start+4096]
            self.npu._npu_reshape_and_cache(key=zero[:len(idx)], value=zero[:len(idx)],
                                           key_cache=self.cache[0], value_cache=self.cache[1],
                                           slot_indices=idx)

    def test_tail(self, graph, length):
        # Poison only unallocated slots AFTER checking outputs. Restore the
        # physical tail before reusing the cache on the next test case.
        start = length % BLOCK
        if not start:
            return
        page = int(self.tables[0, length // BLOCK].cpu())
        idx = torch.arange(page*BLOCK + start, (page+1)*BLOCK, dtype=torch.int32).to(self.device)
        key = torch.empty((len(idx), 1, D), device=self.device, dtype=torch.float16)
        value = torch.empty_like(key)
        before = self.out['split'].cpu()
        for poison in (float('nan'), 0.0):
            key.fill_(poison)
            value.fill_(poison)
            self.npu._npu_reshape_and_cache(key=key, value=value,
                                           key_cache=self.cache[0], value_cache=self.cache[1],
                                           slot_indices=idx)
            self.out['split'].fill_(float('nan'))
            graph.replay()
            if not torch.equal(before, self.out['split'].cpu()):
                raise AssertionError(f'length={length} read a masked K/V slot')

    def run(self, name):
        if name != 'split':
            return super().run(name)
        data = (self.q, *self.cache, self.tables, self.length, self.workspace, self.out[name], self.zero)
        status = self.launch(torch.npu.current_stream().npu_stream,
                             *(x.data_ptr() for x in data), self.width // BLOCK, self.tables.shape[1])
        if status:
            raise RuntimeError(f'launch_dense_v4_split: {status}')


def check_split_only(case, graph, length, probe, ref):
    out = case.out['split']
    out.fill_(float('nan'))
    case.run('split')
    eager = out.cpu().clone()
    out.fill_(float('nan'))
    graph.replay()
    actual = out.cpu()
    if not torch.equal(actual, eager):
        raise AssertionError(f'length={length} stale/mismatched split replay')
    # Keep the common exact-zero future-lane test, then independently bound
    # absolute error (including the spike probe) and relative L2 norm. An
    # absolute-only criterion could accept zero outputs on long flat inputs.
    err = check('split', actual, ref, probe)
    relative_l2 = ((actual.float() - ref).norm() / ref.norm().clamp_min(1e-12)).item()
    if not (err <= 0.003 and relative_l2 <= 0.003):
        raise AssertionError(f'length={length} split max_err_fp32={err:.6g} rel_l2={relative_l2:.6g}')
    print(f'length={length} probe={int(probe)} split max_err_fp32={err:.6g} '
          f'rel_l2={relative_l2:.6g}', flush=True)


def diagnose(case, graphs, length, probe, ref):
    # Do not let one reference path hide a discrepancy on another. Save the
    # actual eight marker lanes to distinguish a future key from a stale tail.
    failures = 0
    for name, graph in graphs.items():
        out = case.out[name]
        out.fill_(float('nan'))
        case.run(name)
        eager = out.cpu()
        out.fill_(float('nan'))
        graph.replay()
        actual = out.cpu()
        if name == 'v2':
            baseline = actual
        try:
            if not torch.equal(actual, eager):
                raise AssertionError('eager/replay mismatch')
            err = check(name, actual, ref, probe)
            delta = (actual - baseline).abs().max().item()
            print(f'length={length} probe={int(probe)} {name} max_err_fp32={err:.6g} '
                  f'max_diff_v2={delta:.6g}', flush=True)
        except AssertionError as exc:
            failures += 1
            print(f'FAIL length={length} probe={int(probe)} {name}: {exc}', flush=True)
            if probe:
                print('offending head:', actual[:, :, :Q].transpose(0, 1).triu(1).abs().amax((1, 2)))
                print(actual[:, 0, :Q].float(), flush=True)
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library')
    parser.add_argument('--device', type=int, required=True)
    parser.add_argument('--lengths', type=int, nargs='+')
    parser.add_argument('--iters', type=int, default=6)
    parser.add_argument('--rounds', type=int, default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--diagnose', action='store_true', help='add PA control, report all failures before exit')
    mode.add_argument('--split-only', action='store_true', help='run only Split-KV against the strict CPU FP32 gate')
    parser.add_argument('--clear-unused', action='store_true', help='zero all physical pages before each input')
    args = parser.parse_args()
    if args.lengths is None:
        args.lengths = GATE_LENGTHS if args.split_only else [8, 63, 128, 1024, 2048, 20000, 50000, 100003]
    if (args.device < 0 or min(args.lengths) < Q or max(args.lengths) > MAX_LEN
            or min(args.iters, args.rounds) < 1):
        parser.error('device >= 0, lengths 8..204800, iters/rounds > 0')
    import torch_npu

    device = torch.device(f'npu:{args.device}')
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.manual_seed(27)
    width = (max(args.lengths) + BLOCK - 1) // BLOCK * BLOCK
    with torch.inference_mode():
        names = ['split'] if args.split_only else ['v2', 'split']
        if args.diagnose:
            names.append('pa')
        case = SplitCase(torch_npu, device, width, args.library, names)
        failures = 0
        case.load(8, False)
        graphs = case.capture()
        # A genuine eight-token verify has context >= 8. Dummy graph
        # warmups can have a zero/short context; these must not expose
        # stale workspace, and must not be used for real shorter queries.
        for dummy in range(8):
            case.length.fill_(dummy)
            case.out['split'].fill_(float('nan'))
            graphs['split'].replay()
            if torch.count_nonzero(case.out['split'].cpu()):
                raise AssertionError(f'dummy context {dummy} returned nonzero rows')
        print('PASS dummy context 0..7 zero, Q=8 only', flush=True)
        for length in args.lengths:
            for probe in (True, False):
                if args.clear_unused:
                    case.clear_cache()
                ref = case.load(length, probe)
                if args.split_only:
                    check_split_only(case, graphs['split'], length, probe, ref)
                elif args.diagnose:
                    failures += diagnose(case, graphs, length, probe, ref)
                else:
                    compare(case, graphs, length, probe, ref)
                case.test_tail(graphs['split'], length)
                if not torch.isfinite(case.workspace.cpu()).all():
                    raise AssertionError('non-finite FP32 workspace')
            measure({name: graph for name, graph in graphs.items() if name != 'pa'}, length, args)
        if args.split_only:
            extreme = sorted({n for n in args.lengths if n >= 2048 and n in (100003, max(args.lengths))})
            for length in extreme:
                q, k, v, ref = extreme_inputs(length)
                if args.clear_unused:
                    case.clear_cache()
                case.stage(q, k, v)
                print(f'extreme length={length} gap=17.40625 reference=analytic', flush=True)
                check_split_only(case, graphs['split'], length, True, ref)
                # Also require visible markers to survive, so an all-zero
                # marker channel cannot pass the exact causal-zero check.
                markers = case.out['split'].cpu()[:, :, :Q].float()
                if not torch.allclose(markers, ref[:, :, :Q], atol=0, rtol=0.003):
                    raise AssertionError('missing or inaccurate visible tail marker')
                case.test_tail(graphs['split'], length)
                if not torch.isfinite(case.workspace.cpu()).all():
                    raise AssertionError('non-finite FP32 workspace on underflow probe')
            print(f'PASS split-only: {len(args.lengths)} lengths x 2 inputs + {len(extreme)} extreme; '
                  'FP32, causal, replay, tail', flush=True)
        if failures:
            raise AssertionError(f'{failures} accuracy failures; timings are diagnostic only')


if __name__ == '__main__':
    main()
