# SPDX-License-Identifier: Apache-2.0
"""One idle 310P3, no model. Run from the repo root in the CANN image:

  export MUSE_KERNEL_DIR=$(mktemp -d)
  bash muse_glimmer/csrc/build.sh qbm
  python3 -B -m muse_glimmer.tests.bench_s6_mlp --device 0 --out /tmp/mlp.json

Each attempt runs in a fresh process/cwd with a private copy of libmuse_qbm.so.
Auto tries native npu_swiglu on NZ29, then explicitly casts to ND on failure.
Only the gate_up projection changes. No fused SwiGLU or relaxed error bounds.
The exit code gates correctness, NOT speed. Smaller weighted_ms is better.
"""

import argparse
from functools import partial
import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import tempfile
import time


# TP4 'three' / 'stagger': 52 layers x [4*(1024,2048,1024)+(912,1792,912)].
CALLS = {1024: 416, 2048: 208, 1792: 52, 4096: 0, 912: 104}
ROOT = Path(__file__).resolve().parents[2]
STAGES = ('input_q', 'input_scale', 'gate_up', 'swiglu', 'down_q', 'down_scale', 'down')


def measure(args, sync, a, b):
    """Eager hot wall time; the sync between groups is charged to that group."""
    for _ in range(args.warmup):
        a()
        if b is not None:
            b()
    sync()

    def group(fn):
        start = time.perf_counter_ns()
        for _ in range(args.repeat):
            fn()
        sync()
        return (time.perf_counter_ns() - start) / (1e6 * args.repeat)

    aa, bb = [], []
    for _ in range(args.rounds):
        if b is None:
            aa.append(group(a))
            bb.append(aa[-1])  # Native-only unaligned tail, not a second measurement.
        else:
            a0, b0, b1, a1 = group(a), group(b), group(b), group(a)
            aa.append((a0 + a1) / 2)
            bb.append((b0 + b1) / 2)
    return median(aa), median(bb), [round(x - y, 5) for x, y in zip(aa, bb)]


def run(args, result):
    import torch
    import torch_npu as npu
    from muse_glimmer.csrc.prefill import qbm

    torch.npu.config.allow_internal_format = True
    torch.npu.set_device(args.device)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)

    def weight(n, k):
        w = torch.randint(-127, 128, (n, k), dtype=torch.int8).npu()
        return npu.npu_format_cast(w, 29).T, (torch.rand(n) * 0.0003).npu()

    def mm(q, xs, w, ws):
        return npu.npu_quant_matmul(q, w, ws, pertoken_scale=xs, output_dtype=torch.float16)

    def mlp(x, layout, trace=False):
        q, xs = npu.npu_dynamic_quant(x)
        if layout == 'native':
            gu = mm(q, xs, *gate)
        else:
            q, xs = npu.npu_format_cast(q, 29), xs.contiguous()
            gu = qbm(q, *gate, xs)
            if layout == 'nd':
                gu = npu.npu_format_cast(gu, 2)
        if trace:
            inputs = q, xs, gu
        act = npu.npu_swiglu(gu)
        q, xs = npu.npu_dynamic_quant(act)
        y = mm(q, xs, *down)
        if trace:
            return (*inputs, act, q, xs, y)
        return y

    def bits(t):
        if npu.get_npu_format(t) not in (0, 2):
            t = npu.npu_format_cast(t, 2)
        cpu = t.cpu().contiguous()
        if cpu.is_floating_point() and not torch.isfinite(cpu).all():
            raise ValueError('non-finite MLP tensor')
        # Integer views on the host include every FP bit, even the sign of zero.
        return cpu.view({torch.float16: torch.int16, torch.float32: torch.int32,
                         torch.int8: torch.int8}[cpu.dtype])

    def compare(name, ref, test):
        if ref.shape != test.shape or ref.dtype != test.dtype:
            raise ValueError(f'{name}: shape or dtype mismatch')
        a, b = bits(ref), bits(test)
        if not torch.equal(a, b):
            raise ValueError(f'{name}: {int((a != b).sum())}/{a.numel()} elements differ in bits')

    def validate(m, x, layout):
        ref = mlp(x, 'native', trace=True)
        cand = mlp(x, layout, trace=True)
        torch.npu.synchronize()
        formats = [[npu.get_npu_format(t) for t in ts] for ts in (ref, cand)]
        if formats[1][2] != (29 if layout == 'nz' else 2):
            raise ValueError('unexpected gate_up format')
        if formats[1][-1] not in (0, 2) or not cand[-1].is_contiguous():
            raise ValueError('down must return contiguous ND for SHM')
        dtypes = (torch.int8, torch.float32, torch.float16, torch.float16,
                  torch.int8, torch.float32, torch.float16)
        widths = (6656, None, 9984, 4992, 4992, None, 6656)
        for name, a, b, dtype, width in zip(STAGES, ref, cand, dtypes, widths):
            if a.dtype != dtype or a.shape != ((m, width) if width else (m,)):
                raise ValueError(f'unexpected native {name}: {a.dtype} {a.shape}')
            compare(name, a, b)
        # Also validate the actual fast path, which releases intermediates earlier.
        compare('untraced_down', ref[-1], mlp(x, layout))
        return formats

    with torch.inference_mode():
        gate, down = weight(9984, 6656), weight(6656, 4992)
        inputs = {m: torch.randn(m, 6656).half().npu() for m in CALLS}
        # Fail closed before timing ANY shape. Include a second independent draw
        # with zero/small rows and an outlier so the gate isn't just a cosine test.
        formats = {}
        for m, x in inputs.items():
            if m % 64:
                continue
            result['at'] = ['validate', m, 'normal']
            formats[m] = validate(m, x, args.worker)
            result['at'] = ['validate', m, 'stress']
            stress = torch.randn(m, 6656).half()
            stress[0].zero_()
            stress[1].mul_(0.001)
            stress[2, -1] = 64
            validate(m, stress.npu(), args.worker)

        rows, a_sum, b_sum = [], 0., 0.
        for m, x in inputs.items():
            result['at'] = ['time', m]
            a = partial(mlp, x, 'native')
            b = partial(mlp, x, args.worker) if m % 64 == 0 else None
            ams, bms, deltas = measure(args, torch.npu.synchronize, a, b)
            calls = CALLS[m]
            a_sum += calls * ams
            b_sum += calls * bms
            rows.append(dict(m=m, calls=calls, native_ms=round(ams, 5), candidate_ms=round(bms, 5),
                             abba_saved_ms=deltas if b else None, formats_ab=formats.get(m),
                             route=args.worker if b else 'native_only_unaligned'))
        result.pop('at')
        result.update(passed=True, rows=rows,
                      weighted_ms=dict(native=round(a_sum, 3), candidate=round(b_sum, 3),
                                       saved=round(a_sum - b_sum, 3)))


def attempt(layout, source):
    # A rejected NZ op can poison the task queue. Always retry in a clean process.
    with tempfile.TemporaryDirectory(prefix='muse-mlp-') as tmp:
        work = Path(tmp).resolve()
        kernels = work / 'kernels'
        kernels.mkdir()
        shutil.copy2(source, kernels / source.name)
        env = dict(os.environ, MUSE_KERNEL_DIR=str(kernels))
        proc = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()),
                               *sys.argv[1:], '--worker', layout],
                              cwd=work, env=env, stdout=sys.stderr)
        report = work / 'result.json'
        if not report.exists():
            return dict(layout=layout, passed=False, error=f'worker exit {proc.returncode}')
        result = json.loads(report.read_text())
        if proc.returncode:
            result.update(passed=False, error=result.get('error', f'worker exit {proc.returncode}'))
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--seed', type=int, default=6251)
    p.add_argument('--rounds', type=int, default=5)
    p.add_argument('--repeat', type=int, default=5, help='calls per synchronized group')
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--layout', choices=('auto', 'nz', 'nd'), default='auto')
    p.add_argument('--out', type=Path)
    p.add_argument('--worker', choices=('nz', 'nd'), help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.device < 0 or min(args.rounds, args.repeat, args.warmup) < 1:
        p.error('invalid device or iteration count')
    if args.worker:
        sys.path.insert(0, str(ROOT))
        result = dict(layout=args.worker, passed=False)
        try:
            run(args, result)
        except Exception as exc:
            result['error'] = f'{type(exc).__name__}: {exc}'[:600]
        Path('result.json').write_text(json.dumps(result, allow_nan=False))
        return 0 if result['passed'] else 1

    source = Path(os.environ.get('MUSE_KERNEL_DIR', ROOT / 'muse_glimmer/csrc/build')) / 'libmuse_qbm.so'
    attempts = []
    for layout in (('nz', 'nd') if args.layout == 'auto' else (args.layout,)):
        try:
            attempts.append(attempt(layout, source))
        except OSError as exc:
            attempts.append(dict(layout=layout, passed=False, error=str(exc)))
            break
        if attempts[-1]['passed']:
            break
    result = dict(passed=attempts[-1]['passed'], attempts=attempts, stages=STAGES,
                  seed=args.seed, device=args.device, repeat=args.repeat, rounds=args.rounds,
                  warmup=args.warmup, kernel=str(source.resolve()),
                  scope='TP4 one rank 20K three/stagger MLP only; hot eager ABBA median x calls; '
                        'synthetic reused weights/inputs may favor cache; no SHM or TTFT inference')
    text = json.dumps(result, separators=(',', ':'), allow_nan=False)
    if args.out:
        args.out.write_text(text + '\n')
    print(text)
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
