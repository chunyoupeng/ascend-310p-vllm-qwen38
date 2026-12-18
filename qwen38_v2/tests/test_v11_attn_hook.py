# SPDX-License-Identifier: Apache-2.0
"""Metadata-only tests for the opt-in prefill dispatcher and C ABI."""
import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from qwen38_v2.patches import v11_attn_prefill as hook
from qwen38_v2.tests.test_v4_split_hook import Tensor


class TestHook(unittest.TestCase):
    def setUp(self):
        self.launch = Mock(return_value=0)
        load = patch.object(hook, '_load', return_value=self.launch)
        self.load = load.start()
        self.addCleanup(load.stop)
        self.capturing = False
        torch = NS(float16='half', int32='int', npu=NS(
            current_stream=lambda: NS(npu_stream=33),
            is_current_stream_capturing=lambda: self.capturing))

        class Impl:
            num_heads, num_kv_heads, head_size, scale = 6, 1, 256, 0.0625
            sliding_window = alibi_slopes = sinks = kv_sharing_target_layer_name = None
            key_cache, value_cache = (Tensor((4096, 16, 64, 16), fmt=29) for _ in range(2))

            def forward_impl(self, query, key, value, kv_cache, attn_metadata, output):
                return 'stock'

        self.mod = NS(AscendAttentionBackendImpl310=Impl, torch=torch, torch_npu=NS(get_npu_format=lambda t: t.fmt),
                      AscendAttentionState=NS(PrefillNoCache='fresh', ChunkedPrefill='chunk'))
        self.impl = Impl()
        self.shape(4096, 8192, 'chunk')
        self.env = {'QWEN38_V11_ATTN_PREFILL': '1', 'QWEN38_V11_ATTN_PREFILL_LIB': '/abs/v11fa.so'}

    def shape(self, rows, length, state):
        self.q, self.o = Tensor((rows, 6, 256)), Tensor((rows, 1536))
        self.cache = (self.impl.key_cache, self.impl.value_cache)
        self.meta = NS(num_actual_tokens=rows, max_query_len=rows, actual_seq_lengths_q=[rows],
                       num_prefills=1, num_decodes=0, num_decode_tokens=0, seq_lens_list=[length],
                       model_runner_type='generate', causal=True, uses_pcp_sharded_layout=False,
                       diffusion_causal=None, attn_state=state, block_tables=Tensor((1, 3200), 'int'),
                       seq_lens=Tensor((1,), 'int'))

    def install(self):
        reg = {}
        with patch.dict(os.environ, self.env):
            hook.install(reg.__setitem__)
        cb = reg['vllm_ascend._310p.attention.attention_v1']
        cb(self.mod)
        cb(self.mod)

    def forward(self):
        return self.impl.forward_impl(self.q, object(), object(), self.cache, self.meta, self.o)

    def test_off_and_missing_library(self):
        register = Mock()
        with patch.dict(os.environ, {'QWEN38_V11_ATTN_PREFILL': '0'}):
            hook.install(register)
        with patch.dict(os.environ, dict(self.env, QWEN38_V11_ATTN_PREFILL_LIB='relative.so')):
            with self.assertRaises(ValueError):
                hook.install(register)
        register.assert_not_called()
        self.assertEqual(self.forward(), 'stock')

    def test_abi_and_hits(self):
        self.install()
        with self.assertLogs(hook.logger, level='WARNING') as log:
            for rows, length, state in [(4096, 4096, 'fresh'), (4096, 8192, 'chunk'),
                                        (4096, 204800, 'chunk'), (3584, 19968, 'chunk'),
                                        (2387, 30571, 'chunk'), (148, 99988, 'chunk'),
                                        (3616, 20000, 'chunk'), (128, 128, 'fresh')]:
                self.shape(rows, length, state)
                self.assertIs(self.forward(), self.o)
                self.launch.assert_called_with(33, self.q.ptr, self.cache[0].ptr, self.cache[1].ptr,
                                               self.meta.block_tables.ptr, self.o.ptr, 4096, rows, length)
        self.assertEqual(len(log.output), 7)
        self.assertEqual(self.launch.call_count, 8)
        self.load.assert_called_once_with('/abs/v11fa.so')
        self.launch.return_value = -1
        with self.assertRaisesRegex(RuntimeError, 'failed: -1'):
            self.forward()

    def test_current_stream_is_never_cached(self):
        self.install()
        current = Mock(side_effect=[NS(npu_stream=11), NS(npu_stream=22)])
        with patch.object(self.mod.torch.npu, 'current_stream', current), self.assertLogs(hook.logger):
            self.forward()
            self.forward()
        self.assertEqual([call.args[0] for call in self.launch.call_args_list], [11, 22])

    def test_declines_without_reading_device(self):
        self.install()
        self.capturing = True
        self.assertEqual(self.forward(), 'stock')
        self.capturing = False
        m = self.meta
        for obj, name, invalid in [
            (m, 'attn_state', 'SpecDecoding'), (m, 'attn_state', 'fresh'), (m, 'attn_state', 'cache_hit'),
            (m, 'actual_seq_lengths_q', [2048, 4096]), (m, 'seq_lens_list', [8192, 8192]),
            (m, 'seq_lens_list', [204800+1]), (m, 'seq_lens_list', [256]),
            (m, 'seq_lens_list', m.seq_lens), (m, 'num_prefills', 2), (m, 'num_actual_tokens', 4095),
            (m, 'max_query_len', 4095), (m, 'uses_pcp_sharded_layout', True), (m, 'causal', False),
            (m, 'diffusion_causal', m.seq_lens), (m, 'model_runner_type', 'pooling'),
            (m.block_tables, 'shape', (1, 3199)), (m.block_tables, 'dtype', 'long'),
            (self.impl, 'sliding_window', 1024), (self.impl, 'scale', 1.), (self.impl, 'num_heads', 8),
            (self.cache[0], 'fmt', 2), (self.cache[1], 'shape', (4096, 16, 128, 16)),
            (self.q, 'fmt', 29), (self.q, 'ptr', 35), (self.o, 'ptr', self.q.ptr),
            (self.o, 'contiguous', False), (self.o, 'device', NS(type='cpu')), (self, 'cache', ()),
        ]:
            with self.subTest(name=name), patch.object(obj, name, invalid):
                self.assertEqual(self.forward(), 'stock')
        for r, length in [(32, 20000), (8, 2048), (127, 512), (4097, 8192)]:
            self.shape(r, length, 'chunk')
            self.assertEqual(self.forward(), 'stock')
        self.load.assert_not_called()
        self.launch.assert_not_called()


if __name__ == '__main__':
    unittest.main()
