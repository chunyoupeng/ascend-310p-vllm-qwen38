"""CPU checks for QBM attribution, tiled DMA addresses and row scheduling."""
import unittest

import numpy as np

from qwen38_v2.scripts.v11_transdata import report
from qwen38_v2.tests.bench_v11_quant_layout import storage_dims


class ProjectionLayout(unittest.TestCase):
    def test_stream_adjacency(self):
        def op(t, name, x, src, dst, stream=1):
            return {'Device_id': '0', 'Stream ID': str(stream), 'OP Type': name,
                    'Op Name': 'aclnnQuantMatmulWeightNz_' + name, 'Input Shapes': x,
                    'Task Duration(us)': '4.467', 'Task Start Time(us)': str(t),
                    'Input Formats': src, 'Output Formats': dst,
                    'Input Data Types': 'INT8', 'Output Data Types': 'INT8',
                    'Output Shapes': '160,128,16,32'}
        nd, nz = 'ND', 'FRACTAL_NZ'
        qbm = '160,128,16,32;160,544,16,32;8704;2048'
        r = report([op(20, 'QuantBatchMatmulV3', qbm, nz, nz),
                    op(12, 'Add', '2048,5120', nd, nd, stream=2),
                    op(10, 'TransData', '2048,5120', nd, nz),
                    op(30, 'TransData', '544,128,16,16', nz, nd),
                    op(40, 'QuantBatchMatmulV3', qbm, nz, nz)])
        self.assertEqual((r['count'], r['ms']), (2, .008934))
        self.assertEqual([x['projection'] for x in r['transdata']], ['gate_up'] * 2)
        self.assertEqual([(x['input_td'], x['output_td']) for x in r['qbm']],
                         [(True, True), (False, False)])

    def test_direct_ub_layout(self):
        for d, tile in [(5120, 32), (4352, 32), (8704, 16)]:
            # 4 rows UB; repeat reads or writes four 32-byte blocks at stride 4.
            original = np.arange(4 * d).reshape(4, d)
            offsets = (np.arange(4)[:, None, None] * tile +
                       np.arange(d//tile)[None, :, None] * 4 * tile + np.arange(tile))
            packed = original.reshape(4, -1, tile).transpose(1, 0, 2).flatten()
            np.testing.assert_array_equal(packed[offsets].reshape(4, d), original)
            if tile == 16:  # gate plane precedes up plane
                self.assertEqual(offsets[0, 4352//tile, 0], 4352 * 4)
            for m in (1792, 2048, 3584, 4096):
                self.assertEqual(storage_dims((m, d), 29, 32//tile), (d//tile, m//16, 16, tile))
                visited = []
                for core in range(8):
                    for g in range(core * 8, m, 64):
                        for base in (g, g + 4):
                            last = base * tile + (d//tile-1) * m * tile + 4 * tile
                            self.assertLessEqual(last, m * d)
                            visited.extend(range(base, base+4))
                self.assertEqual(sorted(visited), list(range(m)))

    def test_reject_invalid_nz_storage(self):
        for shape, size in [((7, 5120), 1), ((16, 15), 2), ((2048,), 4)]:
            with self.assertRaises(ValueError):
                storage_dims(shape, 29, size)

    def test_swiglu_io_against_nd(self):
        # Mirrors V11's DMA + Cast offsets independently of the ND reference.
        # CPU verifies layout and grouping, not the exact dav-m200 exp/round.
        def act(gate, up):
            z = gate * np.reciprocal(1 + np.exp(np.clip(-gate, -40, 40))) * up
            peak = np.max(np.abs(z), axis=-1, keepdims=True)
            inv = np.divide(127, peak, out=np.zeros_like(peak), where=peak > 0)
            h = np.clip(z * inv, -127, 127).astype(np.float16)
            return (np.sign(h) * np.floor(np.abs(h) + .5)).astype(np.int8), peak * np.float32(1/127)

        m, d = 64, 4352
        gu = np.random.default_rng(1207).standard_normal((m, 2*d)).astype(np.float16)
        gu[::13] = 0
        expected, scales = act(*np.split(gu.astype(np.float32), 2, axis=1))
        src = gu.reshape(m, -1, 16).transpose(1, 0, 2).copy()
        dst, out_scales = np.empty((d//32, m, 32), dtype=np.int8), np.empty_like(scales)
        for base in range(0, m, 4):
            tile = src[:, base:base+4, :].copy().reshape(-1)
            staged = np.empty(4*d, dtype=np.int8)
            for j in (0, 2):
                row = np.arange(j, j+2)[:, None, None]
                idx = 16*row + np.arange(d//16)[None, :, None]*64 + np.arange(16)
                g, u = (tile[idx + k].reshape(2, d).astype(np.float32) for k in (0, 4*d))
                q, s = act(g, u)
                idx = 32*row + np.arange(d//32)[None, :, None]*128 + np.arange(32)
                staged[idx] = q.reshape(2, -1, 32)
                out_scales[base+j:base+j+2] = s
            dst[:, base:base+4, :] = staged.reshape(-1, 4, 32)
        np.testing.assert_array_equal(dst.transpose(1, 0, 2).reshape(m, d), expected)
        np.testing.assert_array_equal(out_scales.view(np.uint32), scales.view(np.uint32))
