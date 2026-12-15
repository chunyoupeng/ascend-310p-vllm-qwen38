# SPDX-License-Identifier: Apache-2.0
"""Offline checks for the optional WY DMA wrapper, without PyTorch or a device."""
import itertools
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from qwen38_v2.patches import v8_merge as merge


class Tensor:
    _ids = itertools.count(512, 512)
    dtype, device, fmt, requires_grad = 'fp16', NS(type='npu'), 2, False

    def __init__(self, shape):
        self.shape = shape
        self.ptr = next(self._ids)

    def data_ptr(self):
        return self.ptr

    def is_contiguous(self):
        return True

    def new_empty(self, shape):
        return Tensor(shape)


class MergeTest(unittest.TestCase):
    def setUp(self):
        self.launch = Mock(return_value=0)
        self.bmm = Mock(side_effect=lambda a, b: Tensor(a.shape))
        torch = NS(float16='fp16', bmm=self.bmm, npu=NS(current_stream=lambda: NS(npu_stream=123)))
        self.enterContext(patch.dict(sys.modules, torch=torch, torch_npu=NS(get_npu_format=lambda x: x.fmt)))
        self.enterContext(patch.object(merge, '_load', return_value=self.launch))
        self.enterContext(patch.object(merge, '_HITS', {672, 768}))

    def test_gate(self):
        with patch.object(merge, '_PATH', None):
            self.assertFalse(merge.enabled(1, 4096, 1, 12, 768))
        with patch.object(merge, '_PATH', '/tmp/libv8_merge.so'):
            for rows, n in ((4096, 768), (3584, 672)):
                self.assertTrue(merge.enabled(1, rows, 1, 12, n))
                for args in [(2, rows, 1, 12, n), (1, rows, 2, 12, n),
                             (1, rows, 1, 6, n), (1, rows-1, 1, 12, n), (1, rows, 1, 12, n+1),
                             (1, 32, 1, 12, 12), (1, 8, 1, 12, 12)]:
                    self.assertFalse(merge.enabled(*args))

    def test_half_tile_gate(self):
        for rows, blocks in ((2048, 384), (1792, 336)):
            with patch.object(merge, '_PATH', '/tmp/libv8_merge.so'):
                for flag in ('0', '1'):
                    with patch.dict(merge.os.environ, QWEN38_V9_HALF=flag):
                        self.assertEqual(merge.enabled(1, rows, 1, 12, blocks), flag == '1')
                        self.assertFalse(merge.enabled(1, rows, 2, 12, blocks))

    def test_layout_and_product_order(self):
        for n in (336, 384, 672, 768):
            self.launch.reset_mock()
            self.bmm.reset_mock()
            a = Tensor((n, 64, 64))
            checkpoints = []
            self.assertIs(merge.merge(a, trace=checkpoints), a)
            self.assertEqual(len(checkpoints), 8)
            self.assertEqual(self.bmm.call_count, 4)
            self.assertEqual(self.launch.call_count, 3)
            previous = None
            for stage, shape in enumerate(((2*n, 16, 16), (n, 32, 32))):
                d0, d1, off, product = checkpoints[4*stage:4*stage+4]
                self.assertTrue(all(t.shape == shape for t in (d0, d1, off, product)))
                self.assertEqual(self.launch.call_args_list[stage].args,
                                 (123, a.ptr, d0.ptr, d1.ptr, off.ptr, previous, n, stage))
                self.assertEqual(self.bmm.call_args_list[2*stage].args, (d1, off))
                self.assertIs(self.bmm.call_args_list[2*stage+1].args[1], d0)
                previous = product.ptr
            self.launch.assert_called_with(123, a.ptr, None, None, None, previous, n, 2)

    def test_fail_closed(self):
        a = Tensor((672, 64, 64))
        for name, value in [('shape', (671, 64, 64)), ('fmt', 29), ('ptr', 1),
                            ('dtype', 'fp32'), ('requires_grad', True)]:
            with patch.object(a, name, value), self.assertRaises(ValueError):
                merge.merge(a)
        self.launch.assert_not_called()
        self.launch.side_effect = (0, -1)
        with self.assertRaisesRegex(RuntimeError, 'stage 1'):
            merge.merge(a)
        self.assertEqual(self.bmm.call_count, 2)


if __name__ == '__main__':
    unittest.main()
