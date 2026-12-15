# SPDX-License-Identifier: Apache-2.0
"""Admission and launch contract without torch. Numerics: bench_v8_conv.py."""
import os
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from qwen38_v2.patches import v8_conv as cv


class TestConv(unittest.TestCase):
    def setUp(self):
        self.dev = NS(type='npu', index=0)
        self.torch = NS(float16='half', int32='i32', int64='i64', bool='bool',
                        npu=NS(current_device=lambda: 0, current_stream=lambda: NS(npu_stream=17)))
        self.npu = NS(get_npu_format=lambda t: t.fmt)
        self.meta = NS(num_actual_tokens=4096, num_prefills=1, num_decodes=0,
                       spec_sequence_masks=None, num_spec_decodes=0)

    def tensor(self, ptr, shape, dtype='half', stride=None):
        return NS(data_ptr=lambda: ptr, shape=shape, ndim=len(shape), dtype=dtype,
                  device=self.dev, fmt=2, stride=lambda dim=None: stride if dim is None else stride[dim],
                  is_contiguous=lambda: True)

    def tensors(self):
        return (self.tensor(32, (4096, 2560), stride=(4096, 1)), self.tensor(64, (4, 2560)),
                self.tensor(96, (7, 10, 2560)), self.tensor(128, (1,), 'i32'),
                self.tensor(160, (1,), 'bool'), self.tensor(192, (2,), 'i32'))

    def test_defaults_and_lazy_hook(self):
        with patch.dict(os.environ, QWEN38_V8_CONV='0'):
            self.assertFalse(cv.install())
        gdn = NS(_INSTALLED_HOOKS=True, _on_module_imported=Mock())
        with patch.dict(sys.modules, {'qwen38_v2.patches.gdn_ascendc_27b': gdn}), \
                patch.dict(os.environ, QWEN38_V8_CONV='check'):
            self.assertTrue(cv.install())
        gdn._on_module_imported.assert_called_once_with('vllm_ascend._310p.attention.gdn_310', cv._patch)

    def test_only_unpadded_b1_prefill(self):
        self.assertTrue(cv.single_prefill(self.meta, 4096))
        self.assertFalse(cv.single_prefill(None, 4096))
        self.assertFalse(cv.single_prefill(self.meta, 3584))
        for key, bad in [('num_prefills', 2), ('num_decodes', 1), ('num_spec_decodes', 1),
                         ('spec_sequence_masks', object())]:
            with patch.object(self.meta, key, bad):
                self.assertFalse(cv.single_prefill(self.meta, 4096))
        for n in (8, 31, 32, 33, 3584, 4097):
            self.meta.num_actual_tokens = n
            self.assertEqual(cv.single_prefill(self.meta, n), 32 <= n <= 4096)

    def test_strides_storage_and_formats(self):
        args = self.tensors()
        self.assertTrue(cv.eligible(self.torch, self.npu, *args))
        for pos, attr, bad in ((0, 'stride', lambda: (2559, 1)), (0, 'dtype', 'bf16'),
                               (0, 'fmt', 29), (1, 'shape', (2560, 4)), (2, 'data_ptr', lambda: 2),
                               (2, 'shape', (7, 2, 2560)), (2, 'is_contiguous', lambda: False),
                               (3, 'dtype', 'i64'), (4, 'dtype', 'i32'), (5, 'shape', (3,))):
            with self.subTest(pos=pos, attr=attr), patch.object(args[pos], attr, bad):
                self.assertFalse(cv.eligible(self.torch, self.npu, *args))

    def test_packed_requires_one_whole_qkvz_half(self):
        x, *rest = self.tensors()
        x.shape = (2048, 4096)
        x.fmt = 29
        x.numel = lambda: 2048 * 4096
        x.storage_offset = lambda: 0
        x.untyped_storage = lambda: NS(nbytes=lambda: x.numel()*2)
        self.assertFalse(cv.eligible(self.torch, self.npu, x, *rest))
        self.assertTrue(cv.eligible(self.torch, self.npu, x, *rest, packed=True))
        for attr, value in [('fmt', 2), ('shape', (2048, 2560)), ('shape', (4096, 4096)),
                            ('storage_offset', lambda: 16), ('untyped_storage', lambda: NS(nbytes=lambda: 0))]:
            with patch.object(x, attr, value):
                self.assertFalse(cv.eligible(self.torch, self.npu, x, *rest, packed=True))

    def test_abi(self):
        args = self.tensors()[:-1]
        fn = Mock(return_value=0)
        self.torch.empty = Mock(return_value=self.tensor(224, (4096, 2560)))
        with patch.dict(sys.modules, torch=self.torch):
            cv.launch(fn, *args)
            fn.assert_called_once_with(17, 32, 64, 96, 128, 160, 224, 4096, 4096, 7, 10)
            fn.return_value = -1
            with self.assertRaises(RuntimeError):
                cv.launch(fn, *args)


if __name__ == '__main__':
    unittest.main()
