# SPDX-License-Identifier: Apache-2.0
"""Standalone causal boundary check using only installed native ATB operations.

python3 bench_v4_attention_boundary.py --device 0

For each query token the first eight output lanes are probabilities of the
last eight keys. Strictly upper-triangular entries must be exactly zero. No
custom .so, graph capture, model weights, prefix-cache reuse, or server.
"""
from __future__ import annotations

import argparse

import torch

if __package__:
    from .bench_v4_attention import Case, BLOCK, MAX_LEN, Q, check
else:
    from bench_v4_attention import Case, BLOCK, MAX_LEN, Q, check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, required=True)
    parser.add_argument('--lengths', type=int, nargs='+', default=[1025, *range(2047, 2057), 2113, 3073, 4097, 8193])
    args = parser.parse_args()
    if args.device < 0 or min(args.lengths) < 64 or max(args.lengths) > MAX_LEN:
        parser.error('device >= 0, lengths 64..204800')
    import torch_npu

    device = torch.device(f'npu:{args.device}')
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.manual_seed(27)
    width = (max(args.lengths) + BLOCK - 1) // BLOCK * BLOCK
    failures = []
    with torch.inference_mode():
        case = Case(torch_npu, device, width, ['v2', 'pa', 'fold1'])
        for length in args.lengths:
            # No stale markers in unread slots. Full write of random K/V first.
            case.load(width, False)
            ref = case.load(length, True)
            for name, out in case.out.items():
                out.fill_(float('nan'))
                case.run(name)
                actual = out.cpu()
                try:
                    err = check(name, actual, ref, True)
                    print(f'length={length} {name} future=0 max_err_fp32={err:.6g}', flush=True)
                except AssertionError as exc:
                    failures.append((length, name))
                    print(f'FAIL length={length} {exc} head0_row0={actual[0, 0, :Q].tolist()}', flush=True)
    if failures:
        raise AssertionError(f'causal/accuracy failures: {failures}')


if __name__ == '__main__':
    main()
