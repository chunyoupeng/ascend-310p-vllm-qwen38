# SPDX-License-Identifier: Apache-2.0
"""Opt-in 310P3 NZ64 prefill for Qwen3.8-27B TP4, after stock cache writes.

From isolated usercustomize after the v5 registry: v11_attn_prefill.install().
Set QWEN38_V11_ATTN_PREFILL=1 and QWEN38_V11_ATTN_PREFILL_LIB=/absolute/lib.so.
Supports arbitrary single-sequence incremental prefill (128 <= rows <= 4096,
rows <= kv_len <= 204800). The stock backend handles graph captures, decode,
small tails (<128) and mixed batches. Do not hot-toggle or replace libraries
in an existing worker.
"""
from __future__ import annotations

import ctypes
import functools
import logging
import os

logger = logging.getLogger(__name__)


def _load(path):
    launch = ctypes.CDLL(path).launch_full_attn_v11_prefill
    launch.argtypes = [ctypes.c_void_p]*6 + [ctypes.c_uint32]*3
    launch.restype = ctypes.c_int
    return launch


def _inputs(impl, query, output, meta, mod, fresh):
    # Both lists are materialized by the upstream AscendMetadata builder
    # *before* the 310P builder rebinds seq_lens to the device for SplitFuse.
    # Do not read, transfer or synchronize a device length per layer.
    torch, npu = mod.torch, mod.torch_npu
    rows = query.shape[0]
    if (not (128 <= rows <= 4096) or torch.npu.is_current_stream_capturing()
            or meta.num_actual_tokens != rows or meta.max_query_len != rows
            or meta.num_prefills != 1 or meta.num_decodes != 0 or meta.num_decode_tokens != 0
            or not isinstance(meta.actual_seq_lengths_q, list) or meta.actual_seq_lengths_q != [rows]
            or not isinstance(meta.seq_lens_list, list) or len(meta.seq_lens_list) != 1
            or not meta.causal or meta.diffusion_causal is not None or meta.uses_pcp_sharded_layout
            or meta.model_runner_type != 'generate'):
        return None
    length = meta.seq_lens_list[0]
    if (type(length) is not int or not (rows <= length <= 204800)
            or (fresh and length != rows)):
        return None
    if ((impl.num_heads, impl.num_kv_heads, impl.head_size, impl.scale) != (6, 1, 256, 0.0625)
            or impl.sliding_window is not None or impl.alibi_slopes is not None
            or impl.sinks is not None or impl.kv_sharing_target_layer_name is not None):
        return None
    key, value, table = impl.key_cache, impl.value_cache, meta.block_tables
    data = (query, key, value, table, output)
    if query.device.type != 'npu' or any(
        t is None or t.device != query.device or not t.is_contiguous() for t in data
    ):
        return None
    num_pages = (length + 63) // 64
    if (tuple(query.shape) not in ((rows, 6, 256), (rows, 1536))
            or tuple(output.shape) not in ((rows, 6, 256), (rows, 1536))
            or any(t.dtype != torch.float16 for t in (query, output, key, value))
            or key.shape != value.shape or key.shape[1:] != (16, 64, 16)
            or not (num_pages <= key.shape[0] <= 65536)
            or table.dtype != torch.int32 or tuple(table.shape) != (1, 3200)
            or any(npu.get_npu_format(t) != 29 for t in (key, value))
            or any(npu.get_npu_format(t) not in (0, 2) for t in (query, output, table))):
        return None
    ptrs = tuple(t.data_ptr() for t in data)
    if any(not ptr or ptr % 32 for ptr in ptrs) or len(set(ptrs)) != len(ptrs):
        return None
    return (*ptrs, key.shape[0], rows, length)


def _patch(mod, path):
    cls = mod.AscendAttentionBackendImpl310
    if getattr(cls, '_q38_v11_prefill', False):
        return
    original = cls.forward_impl
    states = mod.AscendAttentionState
    launch = None
    seen = set()

    @functools.wraps(original)
    def forward(self, query, key, value, kv_cache, attn_metadata, output):
        nonlocal launch
        state = attn_metadata.attn_state
        if (state in (states.PrefillNoCache, states.ChunkedPrefill)
                and key is not None and value is not None and kv_cache is not None and len(kv_cache) > 1):
            args = _inputs(self, query, output, attn_metadata, mod, state == states.PrefillNoCache)
            if args is not None:
                if launch is None:
                    launch = _load(path)
                # TASK_QUEUE_ENABLE=1: refetch .npu_stream here on every
                # layer to flush the queued ATB cache write before ctypes.
                rc = launch(int(mod.torch.npu.current_stream().npu_stream), *args)
                if rc:
                    raise RuntimeError(f'launch_full_attn_v11_prefill failed: {rc}')
                # One marker per state/shape (capped for arbitrary incremental rows).
                shape = (state, args[-2])
                if shape not in seen and len(seen) < 64:
                    seen.add(shape)
                    logger.warning('[V11-ATTN] %s rows=%d KV=%d lib=%s', *shape, args[-1], path)
                return output
        return original(self, query, key, value, kv_cache, attn_metadata, output)

    cls.forward_impl = forward
    cls._q38_v11_prefill = True


def install(on_module_imported=None):
    if os.getenv('QWEN38_V11_ATTN_PREFILL') != '1':
        return
    path = os.getenv('QWEN38_V11_ATTN_PREFILL_LIB', '')
    if not os.path.isabs(path):
        raise ValueError('QWEN38_V11_ATTN_PREFILL=1 requires absolute QWEN38_V11_ATTN_PREFILL_LIB')
    if on_module_imported is None:
        try:
            from qwen38_v2.patches.register_qwen38_27b_310p import on_module_imported
        except ImportError:
            from register_qwen38_27b_310p import on_module_imported
    on_module_imported('vllm_ascend._310p.attention.attention_v1', functools.partial(_patch, path=path))
