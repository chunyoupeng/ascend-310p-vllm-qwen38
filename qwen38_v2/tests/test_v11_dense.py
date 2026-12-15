"""Guard tests without importing torch_npu or loading hardware DSOs."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from qwen38_v2.patches import v11_dense as dense


class DenseEdges(unittest.TestCase):
    def test_pair_layout_is_unambiguous(self):
        with patch.object(dense, '_load', return_value=(NS(get_npu_format=int), None, None)):
            self.assertTrue(dense.verify_pair(29, 29))
            self.assertFalse(dense.verify_pair(2, 2))
            with self.assertRaises(ValueError):
                dense.verify_pair(29, 2)
            with self.assertRaises(ValueError):
                dense.verify_pair(30, 30)

    def test_half_wire_and_tap_separate(self):
        with patch.object(dense, 'norm_into') as norm:
            dense.edge_norm_into('torch', ('ab', 'cd'), 'ef', 'w', slice(1, 2), 'gh', 'ij', .1)
            norm.assert_called_once_with('torch', 'b', 'f', 'w', 'h', 'j', .1, packed=True, spill='d')

    def test_guard(self):
        torch = NS(npu=NS(current_device=lambda:0, is_current_stream_capturing=lambda:False))
        x = NS(device=NS(type='npu', index=0), shape=(2048,5120))
        dense._guard(torch, x)
        for rows in (0, 8, 32, 4096):
            x.shape = rows,5120
            with self.assertRaises(ValueError):
                dense._guard(torch, x)
        x.shape = 1792,5120
        torch.npu.is_current_stream_capturing = lambda:True
        with self.assertRaises(ValueError):
            dense._guard(torch, x)

    def test_ba_weight_and_fresh_stream(self):
        npu = NS(get_npu_format=lambda t:t.fmt)
        x = NS(shape=(2048,5120), device=NS(type='npu',index=0), data_ptr=lambda:128)
        w = NS(shape=(24,5120), stride=lambda:(5120,1), dtype='half', device=x.device,
               storage_offset=lambda:0, untyped_storage=lambda:NS(nbytes=lambda:32*5120*2),
               data_ptr=lambda:256, fmt=29)
        stream = Mock(side_effect=[NS(npu_stream=11),NS(npu_stream=22)])
        torch = NS(npu=NS(current_device=lambda:0, is_current_stream_capturing=lambda:False,
                          current_stream=stream), float16='half', int8='i8', float32='float', empty=Mock(return_value=x))
        fn = Mock(return_value=0)
        with (patch.object(dense, '_load', return_value=(npu,None,None)), patch.object(dense, '_check'),
              patch.object(dense, '_empty', return_value=x), patch.object(dense, '_load_ba', return_value=fn)):
            for _ in range(2):
                dense.ba_norm_into(torch,x,x,x,x,x,1e-6,w)
            self.assertEqual([v.args[0] for v in fn.call_args_list], [11,22])
            w.fmt=2
            with self.assertRaises(ValueError):
                dense.ba_norm_into(torch,x,x,x,x,x,1e-6,w)

    def test_c_ba_workspace_exact_half_offsets(self):
        import numpy as np

        class Workspace:
            def __init__(self, rows, cols):
                self.shape = (rows, cols)
                self.data = np.empty((rows, cols), dtype=np.float16)

            def is_contiguous(self):
                return True

            def view(self, *shape):
                return self.data.reshape(*shape)

        for m in (1792, 2048):
            x = Workspace(2*m, 5120)
            t = dense.ba_workspace(x)
            self.assertTrue(np.shares_memory(x.data, t))
            self.assertEqual(t.shape, (2*m, 32))
            self.assertEqual(t[m:].ctypes.data - t.ctypes.data, m * 32 * 2)
        with self.assertRaises(ValueError):
            dense.ba_workspace(Workspace(8, 5120))

    def test_pair_max_layout(self):
        import numpy as np
        for width in (4352, 5120):
            x = np.random.default_rng(width).normal(size=(2, width)).astype(np.float32)
            x[0, -1] = -20
            x[1] = 0
            scratch = np.full(512, np.nan, dtype=np.float32)
            for j in (0, 1):
                start = j * 192
                scratch[start + 128:start + 192] = 0
                scratch[start:start + 2 * (width // 64):2] = np.abs(x[j]).reshape(-1, 64).max(1)
                v = scratch[start:start + 192:2].reshape(3, 32)
                scratch[384 + 8*j:390 + 8*j:2] = v.max(1)
            pair = scratch[384:400].reshape(2, 8)[:, :6:2].max(1)
            np.testing.assert_array_equal(pair, np.abs(x).max(1))

    def test_finite_gate_clamp_and_quant_bound(self):
        import numpy as np
        bits = np.arange(65536, dtype=np.uint16).view(np.float16)
        x = bits[np.isfinite(bits)].astype(np.float32)
        # Only remove the exp lower bound; exp(-40) is below half an ulp of 1.
        old = 1 + np.exp(np.clip(-x, -40, 40))
        new = 1 + np.exp(np.minimum(-x, 40))
        np.testing.assert_array_equal(old.view(np.uint32), new.view(np.uint32))
        # Sweep the finite model range, including tiny/large SwiGLU products.
        peaks = np.geomspace(1e-24, 1e12, 65536, dtype=np.float32)
        scaled = peaks * (np.float32(127) / peaks)
        self.assertLess(scaled.max(), 127.001)
        np.testing.assert_array_equal(scaled.astype(np.float16), np.full_like(scaled, 127))
