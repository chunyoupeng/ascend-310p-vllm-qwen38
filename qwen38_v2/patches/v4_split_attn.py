# SPDX-License-Identifier: Apache-2.0
"""Opt-in B1 Q8 ACLGraph attention for Qwen3.8-27B TP4 on 310P MRv2.

QWEN38_SPLIT_KV=1 and QWEN38_SPLIT_KV_LIB=/absolute/path/to/libv4_split.so.
The numerical order differs from ATB. Only the target FULL_DECODE_ONLY graph
is eligible, not prefill, a padded multi-request descriptor, or eager calls.
The stock backend still performs reshape_and_cache before this hook. Keep
ATB through 2048; beyond this point the v2 cross-page mask can leak future
keys. There is deliberately no runtime threshold override.
"""
from __future__ import annotations

import ctypes
import functools
import logging
import os
from contextvars import ContextVar
from dataclasses import replace

logger = logging.getLogger(__name__)
_active = ContextVar('qwen38_split_capture', default=None)


def _load():
    path = os.environ.get('QWEN38_SPLIT_KV_LIB', '')
    if not os.path.isabs(path):
        raise ValueError('QWEN38_SPLIT_KV=1 requires an absolute QWEN38_SPLIT_KV_LIB path')
    launch = ctypes.CDLL(path).launch_dense_v4_split_v2
    launch.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_uint32] * 2
    launch.restype = ctypes.c_int
    return launch


def _eligible(impl, query, meta, output, max_len, torch, npu):
    # actual_seq_lengths_q is a *host list* built from query_start_loc_cpu.
    # Never branch on seq_lens, the device context length (also on warmup).
    if (meta.num_actual_tokens != 8 or meta.max_query_len != 8
            or not isinstance(meta.actual_seq_lengths_q, list)
            or meta.actual_seq_lengths_q != [8] or not meta.causal
            or meta.uses_pcp_sharded_layout or meta.model_runner_type == 'pooling'):
        return 'non-uniform or non-causal metadata'
    if ((impl.num_heads, impl.num_kv_heads, impl.head_size, impl.scale) != (6, 1, 256, 0.0625)
            or impl.sliding_window is not None or impl.alibi_slopes is not None
            or impl.sinks is not None or impl.kv_sharing_target_layer_name is not None):
        return 'attention geometry or options'
    key, value = impl.key_cache, impl.value_cache
    table, length = meta.block_tables, meta.seq_lens
    tensors = (query, output, key, value, table, length)
    if query.device.type != 'npu' or any(
        t is None or t.device != query.device or not t.is_contiguous() for t in tensors
    ):
        return 'device or contiguity'
    if (tuple(query.shape) not in ((8, 6, 256), (8, 1536))
            or tuple(output.shape) not in ((8, 6, 256), (8, 1536))
            or any(t.dtype != torch.float16 for t in (query, output, key, value))
            or key.shape != value.shape or key.shape[1:] != (16, 64, 16)
            or not 1 <= key.shape[0] <= 65536):
        return 'Q/output or NZ64 cache layout'
    if (length.dtype != torch.int32 or length.shape != (1,) or table.dtype != torch.int32
            or table.ndim != 2 or table.shape[0] != 1
            or not (max_len + 63) // 64 <= table.shape[1] <= 65536):
        return 'device lengths or block table layout'
    if (any(npu.get_npu_format(t) != 29 for t in (key, value))
            or any(npu.get_npu_format(t) not in (0, 2) for t in (query, output, table, length))
            or any(t.data_ptr() % 32 for t in tensors)):
        return 'storage format or alignment'
    return None


class _Capture:
    """One manager, one serial compute stream. Keep scratch alive across replays."""

    def __init__(self, max_len):
        self.max_len = max_len
        self.launch = None
        self.layers = 0
        self.reason = 'no B1 Q8 SpecDecoding calls'
        self.replayed = set()
        self.bindings = set()

    def execute(self, impl, query, meta, output, torch, npu):
        reason = _eligible(impl, query, meta, output, self.max_len, torch, npu)
        if reason:
            self.reason = reason
            return False
        capturing = torch.npu.is_current_stream_capturing()
        if self.launch is None:
            # MRv2 runs one warmup on the capture stream before every descriptor.
            # Don't initialize a DSO or an immutable zero page inside ACLGraph.
            if capturing:
                self.reason = 'no matching eager warmup'
                return False
            self.launch = _load()
            self.scratch = torch.empty((8, 48 * 258), dtype=torch.float32, device=query.device)
            self.zero = torch.zeros((64, 256), dtype=torch.float16, device=query.device)
        table, length = meta.block_tables, meta.seq_lens
        data = (query, impl.key_cache, impl.value_cache, table, length, self.scratch, output, self.zero)
        rc = self.launch(torch.npu.current_stream().npu_stream, *(t.data_ptr() for t in data),
                         impl.key_cache.shape[0], table.shape[1])
        if rc:
            raise RuntimeError(f'launch_dense_v4_split_v2 failed: {rc}')
        if capturing:
            self.layers += 1
            self.bindings.add((table.data_ptr(), length.data_ptr()))
        return True

    def check_inputs(self, runner):
        # MRv2 dummy and live seq_lens can have DIFFERENT addresses! The 310P
        # hybrid model_state records each capture view and copies live lengths
        # to it before FULL replay. The expanded block table is updated in place.
        tables = {t.data_ptr() for t in runner.block_tables.input_block_tables}
        refreshed = runner.model_state._capture_seq_lens_by_ptr
        for table, length in self.bindings:
            if table not in tables or length not in refreshed or refreshed[length].data_ptr() != length:
                raise RuntimeError('Split-KV lost MRv2 capture-stable metadata; cannot replay')


def _patch_attention(mod):
    cls = mod.AscendAttentionBackendImpl310
    if getattr(cls, '_q38_split', False):
        return
    original = cls.forward_chunked_prefill_310

    @functools.wraps(original)
    def forward(self, query, attn_metadata, output):
        state = _active.get()
        if (state is not None and attn_metadata.attn_state == mod.AscendAttentionState.SpecDecoding
                and query.shape[0] == 8
                and state.execute(self, query, attn_metadata, output, mod.torch, mod.torch_npu)):
            return output
        return original(self, query, attn_metadata, output)

    cls.forward_chunked_prefill_310 = forward
    cls._q38_split = True


def _outputs(manager):
    return tuple(t.data_ptr() for t in (manager.hidden_states, *manager.aux_hidden_states))


def _host_lengths(runner):
    # _prepare_pos_seq_lens overwrites this exact pinned CPU buffer with the
    # rewound, post-acceptance lengths immediately before copying it to NPU.
    cpu = runner.input_buffers.seq_lens_cpu
    host = runner.input_buffers.seq_lens_np
    if (cpu.device.type != 'cpu' or host.ndim != 1 or host.dtype != 'int32'
            or not host.size or host.ctypes.data != cpu.data_ptr()):
        raise RuntimeError('Split-KV requires the MRv2 host seq_lens mirror')
    return host


def _patch_graph(mod):
    cls = mod.ModelAclGraphManager310
    if getattr(cls, '_q38_split', False):
        return
    capture, replay = cls.capture, cls.run_fullgraph

    @functools.wraps(capture)
    def guarded_capture(self, *args, **kwargs):
        # Capture the complete original descriptor set first, without any
        # attention substitution. Profiling uses a throwaway manager/pool.
        self._q38_split_state = None
        result = capture(self, *args, **kwargs)
        max_len = self.model_runner.max_model_len
        if (self._capture_mem_samples is not None or self.decode_query_len != 8
                or self.vllm_config.speculative_config is None or max_len <= 2048):
            return result
        if (self.cudagraph_mode.name != 'FULL_DECODE_ONLY' or self.varlen_decode
                or self.tp_size != 4 or self.dp_size != 1 or max_len > 204800
                or self.vllm_config.use_cumem_cudagraph_pool):
            raise RuntimeError('Split-KV requires 310P MRv2 TP4 uniform FULL_DECODE_ONLY')
        targets = [d for d in self.graphs if d.cg_mode.name == 'FULL' and d.num_tokens == 8
                   and d.num_reqs == 1 and d.uniform_token_count == 8]
        if (len(targets) != 1 or targets[0].max_query_len is not None
                or targets[0].num_active_loras or targets[0].num_ubatches != 1):
            raise RuntimeError('Split-KV requires exactly one plain B1 Q8 graph')

        state = _Capture(max_len)
        state.host = _host_lengths(self.model_runner)
        state.outputs = _outputs(self)
        state.native = targets[0]
        # BatchExecutionDescriptor is frozen. The distinct key is NOT added
        # to scheduler dispatch. cudagraph_utils.prepare_inputs_to_capture
        # gets max_query_len or uniform_token_count == 8 for both graphs.
        state.split = replace(state.native, max_query_len=8)
        original = self.graphs[state.native]
        descs, pool, stream = self._capture_descs, self.pool, self.capture_stream
        private_pool = mod.torch.npu.graph_pool_handle()
        if not private_pool or private_pool == pool:
            raise RuntimeError('Split-KV needs an independent ACLGraph pool')
        from vllm.distributed.device_communicators.pynccl_allocator import set_graph_pool_id

        token = _active.set(state)
        try:
            self._capture_descs = {state.native.cg_mode: [state.split]}
            self.pool = private_pool
            capture(self, *args, **kwargs)
        finally:
            _active.reset(token)
            self._capture_descs, self.pool, self.capture_stream = descs, pool, stream
            set_graph_pool_id(pool)
        if (self.graphs.get(state.native) is not original or state.split not in self.graphs
                or self.graphs[state.split] is original or _outputs(self) != state.outputs):
            raise RuntimeError('Split-KV graph or persistent output bindings changed')
        if state.layers != 16:
            raise RuntimeError(f'Split-KV captured {state.layers}/16 layers: {state.reason}')
        state.check_inputs(self.model_runner)
        self._q38_split_state = state
        logger.warning('[Split-KV] Captured dual B1 Q8 layers=16; ATB <=2048, split >2048')
        return result

    @functools.wraps(replay)
    def guarded_replay(self, desc):
        state = getattr(self, '_q38_split_state', None)
        if state is None or desc != state.native:
            return replay(self, desc)
        runner = self.model_runner
        if runner.input_buffers.seq_lens_np is not state.host or _outputs(self) != state.outputs:
            raise RuntimeError('Split-KV B1 replay buffers changed')
        state.check_inputs(runner)
        length = int(state.host[0])
        if not 0 <= length <= state.max_len:
            raise RuntimeError('Invalid MRv2 B1 context length')
        selected = state.split if length > 2048 else state.native
        result = replay(self, selected)
        if selected not in state.replayed:
            state.replayed.add(selected)
            logger.warning('[Split-KV] First B1 Q8 FULL replay path=%s',
                           'split' if selected == state.split else 'ATB')
        return result

    cls.capture = guarded_capture
    cls.run_fullgraph = guarded_replay
    cls._q38_split = True


def install(on_module_imported):
    on_module_imported('vllm_ascend._310p.attention.attention_v1', _patch_attention)
    on_module_imported('vllm_ascend._310p.worker.v2.aclgraph', _patch_graph)
