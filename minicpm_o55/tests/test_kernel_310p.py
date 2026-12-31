"""CPU oracles, shape/ABI checks, and standalone NPU parity/ABBA benchmark.

CPU: python -B -m unittest minicpm_o55.tests.test_kernel_310p
Hardware (exclusive only): python -B -m minicpm_o55.tests.test_kernel_310p --npu /path/to/build
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import unittest
from types import SimpleNamespace as NS
from unittest import mock

import torch

from minicpm_o55.csrc import ops_310p as ops
from minicpm_o55.csrc import roofline_310p as roof


def _phase(cs, pos):
    if pos.ndim == 1:
        return cs[pos]
    # Qwen3.5 apply_interleaved_mrope, independently of device bit masks.
    co, si = cs[pos].chunk(2, dim=-1)
    for part in (co, si):
        part[0, :, 1:33:3] = part[1, :, 1:33:3]
        part[0, :, 2:30:3] = part[2, :, 2:30:3]
    return torch.cat([co[0], si[0]], -1)


def _reference(qkv, qw, kw, cs, pos):
    n = qkv.shape[0]
    qg, k, v = qkv.split([2048, 256, 256], -1)
    q, gate = qg.reshape(n, 4, 512).chunk(2, -1)
    co, si = _phase(cs, pos).unsqueeze(1).chunk(2, -1)

    def norm_rotate(tensor, w):
        x = tensor.float().view(n, -1, 256)
        y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1.e-6) * (1 + w.float())
        a, b, tail = y.split([32, 32, 192], -1)
        return torch.cat([a*co-b*si, b*co+a*si, tail], -1).half().flatten(1)

    return norm_rotate(q, qw), norm_rotate(k, kw), v, gate.flatten(1)


def _route_reference(x, logits):
    values, ids = logits.float().topk(8, -1)
    order = ids.flatten().argsort(stable=True)
    groups = ids.flatten().bincount(minlength=256).cumsum(0)
    return x[order//8], order.argsort().int(), groups, values.softmax(-1).half()


class Tests(unittest.TestCase):
    def test_cos_sin(self):
        cs = ops.build_cos_sin(9001)
        self.assertEqual(cs.dtype, torch.float32)
        self.assertEqual(cs.device.type, 'cpu')
        self.assertEqual(cs.shape, (9001, 64))
        for p, j in [(0, 0), (90, 3), (8193, 0), (9000, 31)]:
            angle = p * 1.e7 ** (-j/32)
            self.assertAlmostEqual(cs[p, j].item(), math.cos(angle), places=5)
            self.assertAlmostEqual(cs[p, j+32].item(), math.sin(angle), places=5)

    def test_neo_x_and_canvas(self):
        cs = ops.build_cos_sin(32)
        pos = torch.tensor([[1, 1], [11, 1], [23, 1]])
        qkv = torch.arange(2*2560).half().reshape(2, 2560) / 4096
        w = torch.zeros(256, dtype=torch.float16)
        q, k, v, g = _reference(qkv, w, w, cs, pos)
        self.assertTrue(torch.equal(v, qkv[:, -256:]))
        self.assertTrue(torch.equal(g[:, 256:512], qkv[:, 768:1024]))
        t, tk, *_ = _reference(qkv, w, w, cs, pos[0])
        self.assertTrue(torch.equal(t[1], q[1]))
        self.assertTrue(torch.equal(tk[:, 64:], k[:, 64:]))
        self.assertFalse(torch.equal(tk[0, :64], k[0, :64]))
        # Constant mask bit layout must include H at 31 but no W at 32.
        for axis, mask in [(1, 0x9249249292492492), (2, 0x2492492424924924)]:
            for j in range(64):
                self.assertEqual(mask >> j & 1, (j % 32) % 3 == axis)

    def test_position_stride(self):
        self.assertEqual(ops._position_stride(torch.empty(3, 17)[:, :4], 4), 17)
        self.assertEqual(ops._position_stride(torch.empty(4), 4), 0)
        for pos in [torch.empty(4, 4), torch.empty(3, 8)[:, ::2], torch.empty(1, 4).expand(3, 4)]:
            with self.assertRaises(ValueError):
                ops._position_stride(pos, 4)

    def test_inverse_map(self):
        for m in (1, 3, 32):
            x = torch.arange(m*8).reshape(m, 8)
            l = torch.stack([torch.arange(256).roll(i) for i in range(m)])
            sx, idx, groups, weights = _route_reference(x, l)
            self.assertEqual(groups[-1], m*8)
            self.assertTrue(torch.equal(sx[idx.long()], x.repeat_interleave(8, dim=0)))
            torch.testing.assert_close(weights.float().sum(-1), torch.ones(m), atol=.001, rtol=0)

    def test_one_fresh_stream_per_raw_launch(self):
        streams = mock.Mock(side_effect=[NS(npu_stream=20), NS(npu_stream=32)])
        fn = mock.Mock(return_value=0)
        with mock.patch.object(torch, 'npu', NS(current_stream=streams), create=True):
            for _ in range(2):
                ops._launch(fn, [NS(data_ptr=lambda: 96)], 8)
        self.assertEqual(fn.call_args_list, [mock.call(20, 96, 8), mock.call(32, 96, 8)])

    def test_meta(self):
        with mock.patch.object(ops.ct, 'CDLL', return_value=mock.MagicMock()), \
                mock.patch.multiple(ops, _DIR=None, _LIB=None, _MOE=None, _CANVAS=None):
            ops.load_ops('/fake')
            ops.load_ops('/fake')
            with self.assertRaises(RuntimeError):
                ops.load_ops('/other')
            e = lambda *s: torch.empty(s, dtype=torch.float16, device='meta')
            q, k, v, g = ops.canvas_qkv(e(3, 2560), e(256), e(256), e(32, 64).float(), e(3, 3).long())
            self.assertEqual(ops.output_gate(q, g).shape, (3, 1024))
            self.assertEqual(k.shape, (3, 256))
            self.assertEqual(v.shape, (3, 256))
            sx, idx, gl, w = ops.route_top8(e(3, 2048), e(3, 256))
            self.assertEqual((sx.shape, idx.shape, gl.shape, w.shape), ((24, 2048), (24,), (256,), (3, 8)))
            self.assertEqual((idx.dtype, gl.dtype), (torch.int32, torch.int64))

    def test_opt_in_only(self):
        with mock.patch.dict(os.environ, {'O55_CANVAS_310P': '0'}):
            self.assertFalse(ops.install())

    def test_ledger(self):
        x = roof.decode(1, 4096)
        self.assertEqual(x['bytes']['routed'], 240*1024**2)
        self.assertEqual(x['bytes']['kv'], 4097*10240)
        self.assertEqual(x['bytes']['draft'], 0)
        y = roof.decode(1, 4096, dense_w8=True)
        self.assertEqual(y['bytes']['lm_head'], x['bytes']['lm_head'])
        self.assertEqual(2*y['bytes']['gdn'] - x['bytes']['gdn'], 2*30*16*2048)
        z = roof.decode(4, 4096, 3)
        self.assertEqual((z['rows'], z['sum_calls']), (16, 86))
        self.assertTrue(8 < z['active_experts'] < 128)
        self.assertEqual(roof.prefill(20000)['sum_calls'], 400)
        self.assertEqual(roof.prefill(4096)['sum_calls'], 80)
        with self.assertRaises(ValueError):
            roof.decode(4, 4096, -1)


def _time_us(fn, iters):
    a, b = (torch.npu.Event(enable_timing=True) for _ in range(2))
    torch.npu.synchronize()
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    torch.npu.synchronize()
    return a.elapsed_time(b)*1000/iters


def _graph(fn):
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out = fn()
    torch.npu.synchronize()
    return graph, out


def _abba(a, b, iters):
    times = [[], []]
    for i in (0, 1, 1, 0, 1, 0, 0, 1):
        times[i].append(_time_us((a, b)[i], iters))
    return [round(statistics.median(t), 3) for t in times]


@torch.inference_mode()
def npu_test(directory, device, rows, iters):
    import torch_npu
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.set_num_threads(2)
    torch.manual_seed(2105)
    ops.load_ops(directory)
    cs = ops.build_cos_sin()
    cs_npu = cs.npu()
    rand = lambda *shape: torch.randn(shape).half()
    for m in rows:
        x, qw, kw, attn = rand(m, 2560), rand(256)*.1, rand(256)*.1, rand(m, 1024)
        x[0, :256].zero_()
        x[0, 256:260] = torch.tensor([65504., -65504., 0., -15.])
        xn, qwn, kwn, attn_n = (t.npu() for t in (x, qw, kw, attn))
        pos = torch.randint(0, len(cs), (3, m+8), dtype=torch.long)
        pos[:, 0] = torch.tensor([100003, len(cs)-1, 7])
        pn = pos.npu()
        for p, d in [(pos[0, :m], pn[0, :m]), (pos[:, :m], pn[:, :m])]:
            want = _reference(x, qw, kw, cs, p)
            got = ops.canvas_qkv(xn, qwn, kwn, cs_npu, d)
            for i, (g, w) in enumerate(zip(got, want)):
                torch.testing.assert_close(g.cpu(), w, rtol=0, atol=.004 if i<2 else 0)
            gated = ops.output_gate(attn_n, got[3])
            torch.testing.assert_close(gated.cpu(), attn*want[3].sigmoid(), rtol=0, atol=.002)
        print(f'PASS M={m} 1D/3D strided canvas+gate vs CPU, Q/K max absolute = '
              f'{max((g.cpu()-w).abs().max().item() for g,w in zip(got[:2],want[:2])):.6g}', flush=True)

        # Same cached cos/sin preparation as 310P vLLM, outside timing.
        c, s = _phase(cs, pos[:, :m]).chunk(2, -1)
        co, si = [t.repeat(1, 2).half().view(1, m, 1, 64).npu() for t in (c,s)]

        def baseline():
            qg, k, v = xn.split([2048, 256, 256], -1)
            q, gate = qg.reshape(m, 4, 512).chunk(2, -1)
            q = torch_npu.npu_rms_norm(q.contiguous(), 1+qwn, 1.e-6)[0]
            k = torch_npu.npu_rms_norm(k.contiguous().view(m, 1, 256), 1+kwn, 1.e-6)[0]
            qr, kr = torch_npu.npu_apply_rotary_pos_emb(
                q[..., :64].contiguous().unsqueeze(0), k[..., :64].contiguous().unsqueeze(0), co, si,
                rotary_mode='half')
            return (torch.cat([qr.squeeze(0), q[...,64:]], -1).flatten(1),
                    torch.cat([kr.squeeze(0), k[...,64:]], -1).flatten(1), v,
                    attn_n * gate.reshape(m, -1).sigmoid())

        def candidate():
            q, k, v, gate = ops.canvas_qkv(xn, qwn, kwn, cs_npu, pn[:, :m])
            return q, k, v, ops.output_gate(attn_n, gate)

        for a, b in zip(baseline(), candidate()):
            torch.testing.assert_close(a.cpu(), b.cpu(), atol=.015, rtol=.003)
        if m <= 32:
            bg, bo = _graph(baseline)
            cg, co_out = _graph(candidate)
            xn.mul_(.5)  # pending Torch task on the same stream
            pn.add_(-1).clamp_min_(0)
            for _ in range(20):
                cg.replay()
            eager = candidate()
            for a, b in zip(co_out, eager):
                torch.testing.assert_close(a.cpu(), b.cpu(), atol=0, rtol=0)
            timings = _abba(bg.replay, cg.replay, iters)
        else:
            timings = _abba(baseline, candidate, iters)
        print(json.dumps(dict(rows=m, graph=m<=32, baseline_canvas_gate_us=timings[0],
                              candidate_canvas_gate_us=timings[1])), flush=True)
        if m > 32:
            continue
        h = rand(m, 2048)
        # Unique logits, with shared experts across rows and different top8 order.
        logits = torch.stack([torch.randperm(256) for _ in range(m)]).half() / 16
        hn, ln = h.npu(), logits.npu()
        got = ops.route_top8(hn, ln)
        for i, (a, b) in enumerate(zip(got, _route_reference(h, logits))):
            torch.testing.assert_close(a.cpu(), b, atol=2.e-4 if i==3 else 0, rtol=0)
        rg, ro = _graph(lambda: ops.route_top8(hn, ln))
        hn.mul_(-1)
        rg.replay()
        for a, b in zip(ro, ops.route_top8(hn, ln)):
            torch.testing.assert_close(a.cpu(), b.cpu(), rtol=0, atol=0)
        print(f'PASS M={m} routed FP16/INT32/INT64/FP16; graph replay '
              f'{_time_us(rg.replay, iters):.3f} us', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--npu', required=True, metavar='LIB_DIR')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--rows', type=int, nargs='+', default=[1, 3, 4, 8, 16, 32, 33, 4096])
    parser.add_argument('--iters', type=int, default=50)
    args = parser.parse_args()
    npu_test(args.npu, args.device, args.rows, args.iters)
