# SPDX-License-Identifier: Apache-2.0
"""Offline split contract. Numerical gate: bench_v9_halfstate.py on 310P3."""
import os
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock, call, patch

from qwen38_v2.patches import gdn_ascendc_27b as gdn, v9_halfstate as hs


class TestOverlay(unittest.TestCase):
    def test_solve_library_preflight(self):
        with (patch.dict(os.environ, QWEN38_V11_SOLVE_LIB='relative.so', QWEN38_V9_HALF='1'),
              self.assertRaisesRegex(ValueError, 'absolute path')):
            hs._load('/tmp/missing.so')

    def test_ho_library_preflight(self):
        with (patch.dict(os.environ, QWEN38_V11_HO_LIB='relative.so', QWEN38_V9_HALF='1'),
              self.assertRaisesRegex(ValueError, 'absolute path')):
            hs._load('/tmp/missing.so')

    def test_old_gdn_rejected_before_loading_conv(self):
        with (patch.object(hs, '_DEFER_MID', True),
              patch.object(gdn, 'chunk_gated_delta_rule_27b_fast', lambda: None),
              self.assertRaisesRegex(RuntimeError, 'v10 GDN overlay')):
            hs._load('/tmp/missing.so')


class TestHalfState(unittest.TestCase):
    def setUp(self):
        self.torch = NS(float16='fp16', float32='fp32', ones_like=Mock(return_value='true'),
                        compiler=NS(is_compiling=lambda: False),
                        npu=NS(is_current_stream_capturing=lambda: False))
        self.cv = NS(single_prefill=Mock(return_value=True), eligible=Mock(return_value=True),
                     launch=Mock(return_value='y'))
        self.kernel = Mock()
        for context in (patch.dict(os.environ, QWEN38_V8_CONV_LIB='/tmp/mock.so'),
                        patch.dict(sys.modules, torch=self.torch, torch_npu=NS()),
                        patch.object(hs, '_load', return_value=(self.cv, 'fn', NS(
                            chunk_gated_delta_rule_27b_fast=self.kernel)))):
            context.start()
            self.addCleanup(context.stop)

    def data(self, n):
        self.x = MagicMock(shape=(n, 2560), device=0)
        self.b, self.a = (MagicMock(shape=(n, 12), device=0) for _ in range(2))
        self.meta = NS(non_spec_state_indices_tensor='idx', has_initial_state=MagicMock(),
                       non_spec_query_start_loc='cu')
        self.state = MagicMock(shape=(3, 12, 128, 128), dtype='fp16', device=0)
        self.layer = NS(tp_size=4, activation='silu', A_log='log', dt_bias='bias',
                        conv1d=NS(bias=None, weight=MagicMock(shape=(2560, 1, 4))),
                        kv_cache=(NS(shape=(3, 10, 2560)), self.state),
                        rearrange_mixed_qkv=lambda y: ('q', 'k', 'v'))
        self.mod = NS(fused_gdn_gating_pytorch=Mock(return_value=('g', 'beta')),
                      maybe_save_kv_layer_to_connector=Mock())
        return self.layer, self.meta, self.x, self.b, self.a

    def test_two_halves_one_commit(self):
        for n in (4096, 3584):
            args = self.data(n)
            parts = hs.prepare(*args, mod=self.mod)
            init = self.state.__getitem__.return_value.contiguous.return_value
            mid, final = MagicMock(dtype='fp32'), MagicMock(dtype='fp32')
            self.kernel.reset_mock()
            self.cv.launch.reset_mock()
            self.kernel.side_effect = [(MagicMock(), mid), (MagicMock(), final)]
            with self.assertRaises(RuntimeError):
                parts.second()
            parts.first()
            init.masked_fill_.assert_called_once()
            self.assertIs(self.kernel.call_args.kwargs['initial_state'], init.float.return_value)
            commit = self.state.view.return_value.index_copy_
            commit.assert_not_called()
            self.mod.maybe_save_kv_layer_to_connector.assert_not_called()
            parts.second()
            self.assertIs(self.kernel.call_args.kwargs['initial_state'], mid)
            self.assertTrue(all(c.kwargs['cu_seqlens'] is None and c.kwargs['output_final_state']
                                and c.kwargs['use_qk_l2norm_in_kernel'] for c in self.kernel.call_args_list))
            self.assertIs(self.cv.launch.call_args_list[0].args[-1], self.meta.has_initial_state)
            self.assertEqual(self.cv.launch.call_args_list[1].args[-1], 'true')
            for t in (self.x, self.a, self.b):
                self.assertEqual(t.__getitem__.call_args_list,
                                 [call(slice(0, n//2)), call(slice(n//2, None))])
            self.mod.fused_gdn_gating_pytorch.assert_called_with('log', self.a.__getitem__.return_value,
                                                               self.b.__getitem__.return_value, 'bias')
            mid.to.assert_not_called()
            final.to.assert_called_once_with('fp16')
            commit.assert_called_once_with(0, 'idx', final.to.return_value.view.return_value)
            self.mod.maybe_save_kv_layer_to_connector.assert_called_once_with('', [])
            for fn in (parts.first, parts.second, parts.whole):
                with self.assertRaises(RuntimeError):
                    fn()

    def test_only_midpoint_may_return_a_transposed_view(self):
        for enabled in (True, False):
            args = self.data(4096)
            self.kernel.reset_mock()
            self.kernel.side_effect = [(MagicMock(), MagicMock(dtype='fp32')) for _ in range(3)]
            with patch.object(hs, '_DEFER_MID', enabled):
                parts = hs.prepare(*args, mod=self.mod)
                parts.first()
                parts.second()
                hs.prepare(*args, mod=self.mod).whole()
            self.assertEqual([c.kwargs.get('_return_state_view') for c in self.kernel.call_args_list],
                             [True if enabled else None, None, None])

    def test_whole_or_reject_before_launch(self):
        for n in (8, 32, 2048, 3583, 3585, 4095, 4097):
            args = self.data(n)
            self.assertIsNone(hs.prepare(*args, mod=self.mod))
        args = self.data(4096)
        for obj, key, bad in ((self.cv, 'single_prefill', lambda *_: False),
                              (self.cv, 'eligible', lambda *_: False),
                              (self.torch.npu, 'is_current_stream_capturing', lambda: True),
                              (self.layer, 'tp_size', 2), (self.layer.conv1d, 'bias', 1),
                              (self.state, 'dtype', 'bf16'), (self.a, 'shape', (2048, 12))):
            with patch.object(obj, key, bad):
                self.assertIsNone(hs.prepare(*args, mod=self.mod))
        self.cv.launch.assert_not_called()
        self.kernel.return_value = MagicMock(), MagicMock()
        parts = hs.prepare(*args, mod=self.mod)
        parts.whole()
        self.assertEqual(self.kernel.call_args.kwargs['cu_seqlens'], 'cu')
        self.assertIs(self.kernel.call_args.kwargs['initial_state'],
                      self.state.__getitem__.return_value.contiguous.return_value)
        with self.assertRaises(RuntimeError):
            parts.first()

    def test_late_inputs_use_whole_metadata_and_new_second_half(self):
        for n in (4096, 3584):
            layer, meta, x, b, a = self.data(n // 2)
            for t in (x, b, a):
                t.dtype = 'fp16'
            parts = hs.prepare_split(layer, meta, x, b, a, mod=self.mod)
            self.cv.single_prefill.assert_called_with(meta, n)
            self.assertEqual(parts.half, n // 2)
            with self.assertRaises(RuntimeError):
                parts.whole()
            mid = MagicMock(dtype='fp32')
            self.kernel.side_effect = [(MagicMock(), mid), (MagicMock(), MagicMock())]
            parts.first()
            self.state.view.return_value.index_copy_.assert_not_called()
            hi = [MagicMock(shape=t.shape, device=0, dtype='fp16') for t in (x, b, a)]
            parts.second(*hi)
            self.assertIs(self.cv.launch.call_args.args[1], hi[0].__getitem__.return_value)
            self.assertIs(self.kernel.call_args.kwargs['initial_state'], mid)
            self.mod.fused_gdn_gating_pytorch.assert_called_with(
                'log', hi[2].__getitem__.return_value, hi[1].__getitem__.return_value, 'bias')
            self.state.view.return_value.index_copy_.assert_called_once()

    def test_bad_late_inputs_cannot_retry_or_fall_back(self):
        layer, meta, x, b, a = self.data(2048)
        for t in (x, b, a):
            t.dtype = 'fp16'
        with patch.object(b, 'dtype', 'bf16'):
            self.assertIsNone(hs.prepare_split(layer, meta, x, b, a, mod=self.mod))
        self.cv.launch.assert_not_called()
        parts = hs.prepare_split(layer, meta, x, b, a, mod=self.mod)
        self.kernel.return_value = MagicMock(), MagicMock(dtype='fp32')
        parts.first()
        with self.assertRaises(ValueError):
            parts.second(x, None, a)
        with self.assertRaises(RuntimeError):
            parts.second(x, b, a)
        self.cv.launch.assert_called_once()
        self.state.view.return_value.index_copy_.assert_not_called()
        self.mod.maybe_save_kv_layer_to_connector.assert_not_called()

    def test_b1_metadata_exact_64_token_boundaries(self):
        for n in (4096, 3584):
            half = n // 2
            cu = Mock()
            cu.detach().to().cpu().tolist.return_value = [0, n]
            with patch.object(gdn, 'torch', NS(int64='int64')):
                full, seq, *_ = gdn._build_chunk_map_and_metadata(1, n, cu)
                part, subseq, *_ = gdn._build_chunk_map_and_metadata(1, half, None)
            self.assertEqual(full, part + [v + (half if i % 2 == 0 else 0) for i, v in enumerate(part)])
            self.assertEqual(seq, [0, 2 * subseq[1]])
            self.assertEqual(subseq, [0, half // 64])


if __name__ == '__main__':
    unittest.main()
