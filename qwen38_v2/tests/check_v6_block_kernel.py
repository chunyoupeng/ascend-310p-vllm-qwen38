#!/usr/bin/env python3
"""Check both top-k kernels with the same TP4 sparse proposals on a free 310P."""
import argparse
import ctypes
import math

import torch


def run(lib, device, *, recovery=False, invalid='', u1=.9, bonus=None, greedy=False, middle=False):
    # Draft 0 has p=.25, q=.5, so w1=.5. Draft 1 can restore w2=1
    # or give p=0, with correction mass .5 and conditional stop prob .5.
    # Put the two target candidates on different shards.
    data = torch.full((4, 8, 20, 2), -100., dtype=torch.float32)
    data[:, :, :, 1] = torch.arange(80).view(4, 1, 20)
    # Distinguish the input anchor, every proposal and the correction.
    draft = torch.arange(1, 9, dtype=torch.int32)
    inputs = torch.cat((torch.tensor([79], dtype=torch.int32), draft[:7]))
    data[0, :, :, 1] = (torch.arange(20) + draft[:, None]) % 20
    data[0, :, 0, 0] = 0.
    data[1, 0, 0, 0] = math.log(3)
    if not recovery and bonus is None:
        data[1, 1, 0, 0] = 100.
    data[1, 7, 0, 0] = 100.
    if middle:
        data[2, 4, 0, 0] = 100.
    ids = (torch.arange(16, dtype=torch.int32) + draft[:, None]) % 20
    probs = torch.zeros((8, 16))
    probs[:, 0] = 1.
    probs[0, :2] = .5
    ids[0, 1] = 20
    if recovery:
        probs[1, 0], probs[1, 1] = .25, .75
    valid = torch.ones(8, dtype=torch.int32)
    valid[-1] = 0
    if invalid == 'mask':
        valid[6] = 0
    elif invalid == 'token':
        draft[6] = 1
    elif invalid == 'support':
        probs[6, 0], probs[6, 1] = 0., 1.
    acc = [.9, u1, .9, .9, .9, .9, .9, .9 if bonus is None else bonus]
    meta = torch.tensor([0. if greedy else 1., .95, -1e30] + acc + [.5] * 8)
    tensors = [t.to(device) for t in (
        data, inputs, torch.tensor([0, 8, 20, 0], dtype=torch.int32),
        meta, ids, probs, draft, valid)]
    out = [torch.empty(n, dtype=torch.int32, device=device) for n in (8, 1, 1, 10)]
    launch = lib.launch_dflash2_sampling_topk_reject_310p
    launch.argtypes = [ctypes.c_void_p] * 15 + [ctypes.c_uint32] * 10
    stream = torch.npu.current_stream().npu_stream if device.type == 'npu' else None
    rc = launch(stream, *(t.data_ptr() for t in tensors), None, *(t.data_ptr() for t in out),
                None, 4, 8, 20, 1, 7, 1, 80, 1, 16, 0)
    if rc:
        raise RuntimeError(f'kernel launch failed: {rc}')
    tokens, n, rejected, packed = [t.tolist() for t in out]
    if (packed != tokens + n + rejected or not 1 <= n[0] <= 8 or n[0] + rejected[0] != 8
            or tokens[n[0]:] != [-1] * rejected[0]):
        raise ValueError(f'inconsistent output: {tokens}, {n}, {rejected}, {packed}')
    return tokens[:n[0]]


def check(serial, block, device):
    cases = [
        (dict(recovery=True), [1, 2, 3, 4, 5, 6, 7, 20]),
        (dict(recovery=True, middle=True), [1, 2, 3, 4, 40]),
        (dict(u1=.4), [1, 20]),
        (dict(u1=.6), [20]),
        (dict(bonus=.4), [1, 2, 3, 4, 5, 6, 7, 20]),
        (dict(bonus=.6), [20]),
        (dict(recovery=True, greedy=True), [20]),
        *((dict(recovery=True, invalid=flag), [20]) for flag in ('mask', 'token', 'support')),
    ]
    for args, expected in cases:
        old = run(serial, device, **args)
        new = run(block, device, **args)
        if old != [20] or new != expected:
            raise ValueError(f'{args}: serial={old}, block={new}, expected={expected}')
    print(f'{len(cases)} kernel pairs passed on {device}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('serial')
    parser.add_argument('block')
    parser.add_argument('--device', type=int, default=0)
    args = parser.parse_args()
    import torch_npu
    torch.npu.set_device(args.device)
    check(ctypes.CDLL(args.serial), ctypes.CDLL(args.block), torch.device(f'npu:{args.device}'))
