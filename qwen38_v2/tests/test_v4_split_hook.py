# SPDX-License-Identifier: Apache-2.0
"""CPU-only MRv2 hook/ABI tests. Numerical and ACLGraph tests: bench_v4_attention_split.py."""
from __future__ import annotations

import ctypes
import itertools
import os
import sys
from dataclasses import dataclass, replace
from enum import Enum
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from qwen38_v2.patches import v4_split_attn as hook


class Tensor:
    """Metadata only. Device values can never be read by the Python hook."""
    addresses = itertools.count(0x10000, 512)

    def __init__(self, shape, dtype='half', device=None, fmt=2):
        self.shape, self.ndim = shape, len(shape)
        self.device = device or NS(type='npu')
        self.dtype, self.fmt, self.contiguous = dtype, fmt, True
        self.ptr = next(self.addresses)

    def data_ptr(self):
        return self.ptr

    def is_contiguous(self):
        return self.contiguous

    def __bool__(self):
        raise AssertionError('reading a device tensor')

    __int__ = item = tolist = cpu = __bool__


class Mode(Enum):
    FULL = 2


@dataclass(frozen=True)
class Desc:
    cg_mode: Mode = Mode.FULL
    num_tokens: int = 8
    num_reqs: int = 1
    uniform_token_count: int = 8
    max_query_len: int | None = None
    num_active_loras: int = 0
    num_ubatches: int = 1


class Host(list):
    ndim, size, dtype = 1, 1, 'int32'


class SplitHook(unittest.TestCase):
    def setUp(self):
        self.launch = Mock(return_value=0)
        load = patch.object(hook, '_load', return_value=self.launch)
        load.start()
        self.addCleanup(load.stop)
        self.reset_pool = Mock()
        modules = patch.dict(sys.modules, {
            'vllm.distributed.device_communicators.pynccl_allocator': NS(set_graph_pool_id=self.reset_pool)})
        modules.start()
        self.addCleanup(modules.stop)
        self.capturing = False
        self.table, self.length = Tensor((1, 3200), 'int'), Tensor((1,), 'int')
        self.query, self.output = Tensor((8, 6, 256)), Tensor((8, 1536))
        self.meta = NS(num_actual_tokens=8, max_query_len=8, actual_seq_lengths_q=[8],
                       causal=True, uses_pcp_sharded_layout=False, model_runner_type='generate',
                       attn_state='spec', block_tables=self.table, seq_lens=self.length)
        self.torch = NS(float16='half', float32='float', int32='int', empty=Tensor, zeros=Tensor,
                        npu=NS(graph_pool_handle=lambda: (2, 0), current_stream=lambda: NS(npu_stream=4242),
                               is_current_stream_capturing=lambda: self.capturing))
        self.npu = NS(get_npu_format=lambda x: x.fmt)

        class Impl:
            num_heads, num_kv_heads, head_size, scale = 6, 1, 256, 0.0625
            sliding_window = alibi_slopes = sinks = kv_sharing_target_layer_name = None
            key_cache, value_cache = (Tensor((4096, 16, 64, 16), fmt=29) for _ in range(2))

            def forward_chunked_prefill_310(self, query, attn_metadata, output):
                return 'ATB'

        class Graph:
            cudagraph_mode = NS(name='FULL_DECODE_ONLY')
            vllm_config = NS(speculative_config=object(), use_cumem_cudagraph_pool=False)
            tp_size, dp_size, decode_query_len, varlen_decode = 4, 1, 8, False
            _capture_mem_samples = None
            pool = (1, 0)
            capture_stream = 'original'
            hidden_states, aux_hidden_states = Tensor((64, 5120)), [Tensor((64, 5120))]

            def __init__(self):
                self.graphs = {}
                self._capture_descs = {Mode.FULL: [Desc()]}

            def capture(self, forward):
                for desc in self._capture_descs[Mode.FULL]:
                    self.capture_stream = self.pool
                    assert desc not in self.graphs
                    forward(False)
                    values = [forward(True) for _ in range(16)]
                    self.graphs[desc] = (self.pool, values)
                return 'captured'

            def run_fullgraph(self, desc):
                return self.graphs[desc]

        registration = {}
        hook.install(registration.__setitem__)
        for _ in range(2):  # no stacking wrappers on repeated installation
            registration['vllm_ascend._310p.attention.attention_v1'](NS(
                AscendAttentionBackendImpl310=Impl, AscendAttentionState=NS(SpecDecoding='spec'),
                torch=self.torch, torch_npu=self.npu))
            registration['vllm_ascend._310p.worker.v2.aclgraph'](NS(ModelAclGraphManager310=Graph, torch=self.torch))
        self.impl, self.graph = Impl(), Graph()
        self.host = Host([0])
        cpu = Tensor((1,), 'int', NS(type='cpu'))
        self.host.ctypes = NS(data=cpu.ptr)
        self.graph.model_runner = NS(
            input_buffers=NS(seq_lens_np=self.host, seq_lens_cpu=cpu),
            max_model_len=204800, block_tables=NS(input_block_tables=[self.table]),
            model_state=NS(_capture_seq_lens_by_ptr={self.length.ptr: self.length}))
        self.desc = Desc()

    def forward(self, capturing):
        self.capturing = capturing
        return self.impl.forward_chunked_prefill_310(self.query, self.meta, self.output)

    def test_capture_and_replay(self):
        self.assertEqual(self.forward(False), 'ATB')  # outside the target capture
        with self.assertLogs(hook.logger, level='WARNING') as log:
            descs = self.graph._capture_descs
            self.assertEqual(self.graph.capture(self.forward), 'captured')
            state = self.graph._q38_split_state
            self.assertEqual(state.layers, 16)
            self.assertIs(self.graph._capture_descs, descs)
            self.assertEqual(self.graph.capture_stream, (1, 0))
            self.assertEqual(self.graph.pool, (1, 0))
            self.reset_pool.assert_called_once_with((1, 0))
            self.assertEqual(self.graph.graphs[self.desc], ((1, 0), ['ATB'] * 16))
            self.assertEqual(self.graph.graphs[state.split], ((2, 0), [self.output] * 16))
            self.assertEqual(state.scratch.shape, (8, 12384))
            self.assertEqual(state.zero.shape, (64, 256))
            tensors = (self.query, self.impl.key_cache, self.impl.value_cache, self.table,
                       self.length, state.scratch, self.output, state.zero)
            self.launch.assert_called_with(4242, *(t.ptr for t in tensors), 4096, 3200)
            # Full-graph replay uses the captured source, not a new live tensor.
            self.meta.seq_lens = Tensor((1,), 'int')
            other = replace(self.desc, num_reqs=2, num_tokens=16)
            self.graph.graphs[other] = 'B2 graph'
            for length in (0, 8, 2048, 2049, 100003, 73, 3000, 204800, 2055, 20):
                self.host[0] = length
                self.assertEqual(self.graph.run_fullgraph(other), 'B2 graph')
                expected = state.split if length > 2048 else self.desc
                self.assertIs(self.graph.run_fullgraph(self.desc), self.graph.graphs[expected])
            self.assertEqual(state.replayed, {self.desc, state.split})
            self.assertEqual(self.launch.call_count, 17)  # 1 warmup + 16 captured; never during replay
            self.assertEqual(len(log.output), 3)
        self.assertEqual(self.forward(True), 'ATB')  # no leaking into other captures

    def test_fallback(self):
        cases = [
            (self.meta, 'attn_state', 'chunked'), (self.meta, 'attn_state', 'cache_hit'),
            (self.meta, 'num_actual_tokens', 7), (self.meta, 'actual_seq_lengths_q', [4, 8]),
            (self.meta, 'actual_seq_lengths_q', [7]), (self.meta, 'max_query_len', 4),
            (self.meta, 'causal', False), (self.meta, 'uses_pcp_sharded_layout', True),
            (self.meta, 'seq_lens', Tensor((2,), 'int')), (self.length, 'dtype', 'long'),
            (self.table, 'shape', (2, 3200)), (self.table, 'shape', (1, 3199)),
            (self.table, 'device', NS(type='cpu')), (self.table, 'ptr', self.table.ptr + 4),
            (self.query, 'shape', (16, 6, 256)), (self.query, 'dtype', 'float'),
            (self.output, 'contiguous', False), (self.output, 'fmt', 29),
            (self.impl, 'scale', 0.1), (self.impl, 'sliding_window', 2048),
            (self.impl.key_cache, 'fmt', 2), (self.impl, 'num_kv_heads', 2),
            (self.impl.value_cache, 'shape', (4096, 16, 128, 16)),
        ]
        token = hook._active.set(hook._Capture(204800))
        try:
            for obj, name, val in cases:
                with self.subTest(name=name, value=val), patch.object(obj, name, val):
                    self.assertEqual(self.forward(False), 'ATB')
        finally:
            hook._active.reset(token)
        self.launch.assert_not_called()

    def test_throwaway_profile_and_non_target(self):
        for name, val in [('_capture_mem_samples', []), ('decode_query_len', 4)]:
            self.graph.graphs.clear()
            with patch.object(self.graph, name, val):
                self.graph.capture(self.forward)
                self.assertEqual(len(self.graph.graphs), 1)
                self.assertIsNone(self.graph._q38_split_state)
        self.launch.assert_not_called()

    def test_unsupported_manager(self):
        for obj, name, val in [
            (self.graph, 'tp_size', 2), (self.graph, 'varlen_decode', True),
            (self.graph.model_runner, 'max_model_len', 204801),
            (self.graph.cudagraph_mode, 'name', 'FULL'), (self.host.ctypes, 'data', 1),
            (self.graph, 'pool', (2, 0)), (self.graph, '_capture_descs', {Mode.FULL: []}),
            (self.graph.vllm_config, 'use_cumem_cudagraph_pool', True),
            (self.meta, 'num_actual_tokens', 7),
        ]:
            self.graph.graphs.clear()
            with self.subTest(name=name, value=val), patch.object(obj, name, val):
                with self.assertRaises(RuntimeError):
                    self.graph.capture(self.forward)
                self.assertIsNone(self.graph._q38_split_state)
        self.launch.assert_not_called()

    def test_fail_closed(self):
        self.launch.return_value = -1
        with self.assertRaisesRegex(RuntimeError, 'launch_dense'):
            self.graph.capture(self.forward)
        self.assertIsNone(hook._active.get())
        self.assertEqual(self.graph.pool, (1, 0))
        self.assertEqual(self.graph._capture_descs, {Mode.FULL: [self.desc]})
        self.launch.return_value = 0
        self.graph.graphs.clear()
        with self.assertLogs(hook.logger, level='WARNING'):
            self.graph.capture(self.forward)
        for val in (-1, 204801):
            self.host[0] = val
            with self.assertRaisesRegex(RuntimeError, 'context length'):
                self.graph.run_fullgraph(self.desc)
        self.host[0] = 3000
        with patch.object(self.graph, 'hidden_states', Tensor((64, 5120))):
            with self.assertRaisesRegex(RuntimeError, 'buffers changed'):
                self.graph.run_fullgraph(self.desc)
        self.graph.model_runner.model_state._capture_seq_lens_by_ptr.clear()
        with self.assertRaisesRegex(RuntimeError, 'cannot replay'):
            self.graph.run_fullgraph(self.desc)
        self.graph.graphs.clear()
        self.graph.model_runner.block_tables.input_block_tables.clear()
        with self.assertRaisesRegex(RuntimeError, 'cannot replay'):
            self.graph.capture(self.forward)


class Binding(unittest.TestCase):
    def test_only_v2_abi(self):
        with patch.dict(os.environ, QWEN38_SPLIT_KV_LIB='relative.so'):
            with self.assertRaises(ValueError):
                hook._load()
        with patch.dict(os.environ, QWEN38_SPLIT_KV_LIB='/tmp/v4b.so'), patch.object(ctypes, 'CDLL') as lib:
            launcher = hook._load()
            self.assertIs(launcher, lib.return_value.launch_dense_v4_split_v2)
            self.assertEqual(launcher.argtypes, [ctypes.c_void_p] * 9 + [ctypes.c_uint32] * 2)
            self.assertEqual(launcher.restype, ctypes.c_int)


if __name__ == '__main__':
    unittest.main()
