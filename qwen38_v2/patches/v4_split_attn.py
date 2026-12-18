# SPDX-License-Identifier: Apache-2.0
"""Opt-in ACLGraph Split-KV attention for Qwen3.8-27B TP4 on 310P MRv2.

Independent environment toggles:
  - QWEN38_SPLIT_KV=1 + QWEN38_SPLIT_KV_LIB=/abs/path/libv4_split.so (B1 Q8)
  - QWEN38_SPLIT_KV_BATCH=1 (generalizes dual FULL_DECODE_ONLY graph capture to
    M=8, 16, 32 across Q in {8, 16} and B in {1, 2, 4} + optional 16x16 DDTree mask)
  - QWEN38_SPLIT_KV_QUEST=1 (lossless Quest [K_min, K_max] page-envelope 1D DMA
    top-page selection; configurable via QWEN38_QUEST_PAGES=256,
    QWEN38_QUEST_SINK_PAGES=2, QWEN38_QUEST_LOCAL_PAGES=8)
  - QWEN38_SPLIT_KV_INT8=1 (native symmetric INT8 NZ64 KV + 16-fractal FP16
    scale UB dequantization cutting 100K KV read bandwidth by 50%)
"""
from __future__ import annotations

import ctypes
import functools
import inspect
import logging
import os
from contextvars import ContextVar
from dataclasses import replace

logger = logging.getLogger(__name__)
_active = ContextVar('qwen38_split_capture', default=None)
_mem_profiling = ContextVar('qwen38_split_mem_prof', default=False)
_QUEST_IMPLS: list = []
_INT8_IMPLS: list = []


def _batch_enabled() -> bool:
    return os.getenv('QWEN38_SPLIT_KV_BATCH') == '1'


def _quest_enabled() -> bool:
    return os.getenv('QWEN38_SPLIT_KV_QUEST') == '1'


def _int8_enabled() -> bool:
    return os.getenv('QWEN38_SPLIT_KV_INT8') == '1'


def _quest_params() -> tuple[int, int, int]:
    budget = max(16, min(512, int(os.getenv('QWEN38_QUEST_PAGES', '256'))))
    sink = max(0, min(32, int(os.getenv('QWEN38_QUEST_SINK_PAGES', '2'))))
    local = max(2, min(64, int(os.getenv('QWEN38_QUEST_LOCAL_PAGES', '8'))))
    return budget, sink, local


def _load():
    path = os.environ.get('QWEN38_SPLIT_KV_LIB', '')
    if not os.path.isabs(path):
        raise ValueError('QWEN38_SPLIT_KV=1 requires an absolute QWEN38_SPLIT_KV_LIB path')
    launch = ctypes.CDLL(path).launch_dense_v4_split_v2
    launch.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_uint32] * 2
    launch.restype = ctypes.c_int
    return launch


def _load_ext():
    path = os.environ.get('QWEN38_SPLIT_KV_LIB', '')
    if not os.path.isabs(path):
        raise ValueError('QWEN38_SPLIT_KV=1 requires an absolute QWEN38_SPLIT_KV_LIB path')
    lib = ctypes.CDLL(path)
    vp, u32 = ctypes.c_void_p, ctypes.c_uint32

    lib.launch_dense_v4_split_batch.argtypes = [vp] * 10 + [u32] * 4
    lib.launch_dense_v4_split_batch.restype = ctypes.c_int

    lib.launch_dense_v4_quest_update_slots.argtypes = [vp] * 4 + [u32] * 3
    lib.launch_dense_v4_quest_update_slots.restype = ctypes.c_int

    lib.launch_dense_v4_quest_update_decode.argtypes = [vp] * 5 + [u32] * 4
    lib.launch_dense_v4_quest_update_decode.restype = ctypes.c_int

    lib.launch_dense_v4_split_quest.argtypes = [vp] * 14 + [u32] * 8
    lib.launch_dense_v4_split_quest.restype = ctypes.c_int

    lib.launch_dense_v4_int8_kv_update_slots.argtypes = [vp] * 8 + [u32] * 3
    lib.launch_dense_v4_int8_kv_update_slots.restype = ctypes.c_int

    lib.launch_dense_v4_int8_kv_update_decode.argtypes = [vp] * 9 + [u32] * 4
    lib.launch_dense_v4_int8_kv_update_decode.restype = ctypes.c_int

    lib.launch_dense_v4_split_int8.argtypes = [vp] * 14 + [u32] * 5
    lib.launch_dense_v4_split_int8.restype = ctypes.c_int
    return lib


def _ensure_layer_aux_caches(impl, torch, key_cache=None, value_cache=None) -> bool:
    if key_cache is not None and getattr(impl, 'key_cache', None) is None:
        impl.key_cache = key_cache
    if value_cache is not None and getattr(impl, 'value_cache', None) is None:
        impl.value_cache = value_cache
    kc = key_cache if key_cache is not None else getattr(impl, 'key_cache', None)
    if kc is None or kc.ndim != 4 or tuple(kc.shape[1:]) != (16, 64, 16):
        return False
    capacity = int(kc.shape[0])
    if not (1 <= capacity <= 65536):
        return False
    device = kc.device
    capturing = bool(torch.npu.is_current_stream_capturing())
    if _quest_enabled():
        cur = getattr(impl, '_q38_quest_minmax', None)
        if cur is None or int(cur.shape[0]) != capacity or cur.device != device:
            if capturing:
                return False
            impl._q38_quest_minmax = torch.zeros((capacity, 2, 256), dtype=torch.float16, device=device)
            if impl not in _QUEST_IMPLS:
                _QUEST_IMPLS.append(impl)
    if _int8_enabled():
        cur = getattr(impl, '_q38_int8_kv', None)
        if cur is None or int(cur[0].shape[0]) != capacity or cur[0].device != device:
            if capturing:
                return False
            k_u8 = torch.full((capacity, 16, 64, 16), 128, dtype=torch.uint8, device=device)
            v_u8 = torch.full((capacity, 16, 64, 16), 128, dtype=torch.uint8, device=device)
            k_sc = torch.zeros((capacity, 16), dtype=torch.float16, device=device)
            v_sc = torch.zeros((capacity, 16), dtype=torch.float16, device=device)
            impl._q38_int8_kv = (k_u8, v_u8, k_sc, v_sc)
            if impl not in _INT8_IMPLS:
                _INT8_IMPLS.append(impl)
    return True


def _eligible(impl, query, meta, output, max_len, torch, npu, *, num_reqs=1, q_len=8):
    total_m = num_reqs * q_len
    expected_q_lens = [(i + 1) * q_len for i in range(num_reqs)]
    if (meta.num_actual_tokens != total_m or meta.max_query_len != q_len
            or not isinstance(meta.actual_seq_lengths_q, list)
            or meta.actual_seq_lengths_q != expected_q_lens or not meta.causal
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
    if (tuple(query.shape) not in ((total_m, 6, 256), (total_m, 1536))
            or tuple(output.shape) not in ((total_m, 6, 256), (total_m, 1536))
            or any(t.dtype != torch.float16 for t in (query, output, key, value))
            or key.shape != value.shape or key.shape[1:] != (16, 64, 16)
            or not 1 <= key.shape[0] <= 65536):
        return 'Q/output or NZ64 cache layout'
    if (length.dtype != torch.int32 or length.shape != (num_reqs,) or table.dtype != torch.int32
            or table.ndim != 2 or table.shape[0] != num_reqs
            or not (max_len + 63) // 64 <= table.shape[1] <= 65536):
        return 'device lengths or block table layout'
    if (any(npu.get_npu_format(t) != 29 for t in (key, value))
            or any(npu.get_npu_format(t) not in (0, 2) for t in (query, output, table, length))
            or any(t.data_ptr() % 32 for t in tensors)):
        return 'storage format or alignment'
    return None


class _Capture:
    """One manager, one serial compute stream. Keep scratch alive across replays."""

    def __init__(self, max_len, *, q_len=8, target_reqs=(1,)):
        self.max_len = max_len
        self.q_len = q_len
        self.target_reqs = tuple(target_reqs)
        self.launch = None
        self.ext_lib = None
        self.layers = 0
        self.layers_by_m = {}
        self.reason = 'no matching SpecDecoding calls'
        self.replayed = set()
        self.bindings = set()
        self.desc_map = {}  # native_desc -> (split_desc, num_reqs, q_len)
        self.native = None
        self.split = None
        self.tree_mask = None

    def execute(self, impl, query, meta, output, torch, npu):
        total_m = int(query.shape[0])
        if total_m % self.q_len != 0:
            self.reason = 'unexpected query rows'
            return False
        num_reqs = total_m // self.q_len
        if num_reqs not in self.target_reqs:
            self.reason = 'non-target batch size'
            return False
        reason = _eligible(impl, query, meta, output, self.max_len, torch, npu,
                           num_reqs=num_reqs, q_len=self.q_len)
        if reason:
            self.reason = reason
            return False
        capturing = torch.npu.is_current_stream_capturing()
        use_quest = _quest_enabled()
        use_int8 = _int8_enabled() and not use_quest
        need_ext = _batch_enabled() or use_quest or use_int8 or total_m != 8 or self.tree_mask is not None
        if self.launch is None and self.ext_lib is None:
            if capturing:
                self.reason = 'no matching eager warmup'
                return False
            max_half_jobs = max(self.target_reqs) * (self.q_len // 8)
            if need_ext:
                self.ext_lib = _load_ext()
                self.scratch = torch.empty((max_half_jobs * 8, 48 * 258), dtype=torch.float32, device=query.device)
            else:
                self.launch = _load()
                self.scratch = torch.empty((8, 48 * 258), dtype=torch.float32, device=query.device)
            self.zero = torch.zeros((64, 256), dtype=torch.float16, device=query.device)
            if use_quest:
                max_b = max(self.target_reqs)
                self.quest_scores = torch.empty((max_b, 3200), dtype=torch.float32, device=query.device)
                self.quest_sel_table = torch.zeros((max_b, 3200), dtype=torch.int32, device=query.device)
                self.quest_sel_len = torch.zeros((max(8, max_b),), dtype=torch.int32, device=query.device)
        if (use_quest or use_int8) and not capturing:
            _ensure_layer_aux_caches(impl, torch)

        table, length = meta.block_tables, meta.seq_lens
        tree_t = getattr(meta, 'tree_mask', None) or self.tree_mask
        tree_ptr = int(tree_t.data_ptr()) if tree_t is not None else 0
        # Re-fetch stream pointer immediately before ctypes launch (TASK_QUEUE_ENABLE=1 redline).
        stream = int(torch.npu.current_stream().npu_stream)

        if use_quest:
            mm_cache = getattr(impl, '_q38_quest_minmax', None)
            if mm_cache is None:
                self.reason = 'missing quest page envelope cache'
                return False
            budget, sink, local = _quest_params()
            rc = self.ext_lib.launch_dense_v4_split_quest(
                stream, query.data_ptr(), impl.key_cache.data_ptr(), impl.value_cache.data_ptr(),
                table.data_ptr(), length.data_ptr(), mm_cache.data_ptr(),
                self.quest_scores.data_ptr(), self.quest_sel_table.data_ptr(), self.quest_sel_len.data_ptr(),
                self.scratch.data_ptr(), output.data_ptr(), self.zero.data_ptr(), tree_ptr,
                impl.key_cache.shape[0], table.shape[1], self.quest_sel_table.shape[1],
                num_reqs, self.q_len, budget, sink, local,
            )
        elif use_int8:
            int8_pack = getattr(impl, '_q38_int8_kv', None)
            if int8_pack is None:
                self.reason = 'missing int8 kv cache'
                return False
            k_u8, v_u8, k_sc, v_sc = int8_pack
            rc = self.ext_lib.launch_dense_v4_split_int8(
                stream, query.data_ptr(), impl.key_cache.data_ptr(), impl.value_cache.data_ptr(),
                k_u8.data_ptr(), v_u8.data_ptr(), k_sc.data_ptr(), v_sc.data_ptr(),
                table.data_ptr(), length.data_ptr(), self.scratch.data_ptr(),
                output.data_ptr(), self.zero.data_ptr(), tree_ptr,
                impl.key_cache.shape[0], table.shape[1], num_reqs, self.q_len, 1,
            )
        elif self.ext_lib is not None:
            rc = self.ext_lib.launch_dense_v4_split_batch(
                stream, query.data_ptr(), impl.key_cache.data_ptr(), impl.value_cache.data_ptr(),
                table.data_ptr(), length.data_ptr(), self.scratch.data_ptr(),
                output.data_ptr(), self.zero.data_ptr(), tree_ptr,
                impl.key_cache.shape[0], table.shape[1], num_reqs, self.q_len,
            )
        else:
            data = (query, impl.key_cache, impl.value_cache, table, length, self.scratch, output, self.zero)
            rc = self.launch(stream, *(t.data_ptr() for t in data),
                             impl.key_cache.shape[0], table.shape[1])
        if rc:
            raise RuntimeError(f'launch_dense_v4_split failed: {rc}')
        if capturing:
            self.layers += 1
            self.layers_by_m[total_m] = self.layers_by_m.get(total_m, 0) + 1
            self.bindings.add((table.data_ptr(), length.data_ptr()))
        return True

    def check_inputs(self, runner):
        tables = {t.data_ptr() for t in runner.block_tables.input_block_tables}
        refreshed = runner.model_state._capture_seq_lens_by_ptr
        for table, length in self.bindings:
            if table not in tables or length not in refreshed or refreshed[length].data_ptr() != length:
                raise RuntimeError('Split-KV lost MRv2 capture-stable metadata; cannot replay')


_AUX_EXT_LIB = None


def _get_aux_ext_lib():
    global _AUX_EXT_LIB
    if _AUX_EXT_LIB is None:
        _AUX_EXT_LIB = _load_ext()
    return _AUX_EXT_LIB


def _sync_eager_kv_slots(impl, kv_cache, slots, num_actual, torch, *, key_rows=None):
    """Maintain Quest [K_min, K_max] and/or INT8 KV mirror on every eager KV write.

    Hooked directly onto reshape_and_cache / do_kv_cache_update so early-return
    prefill hooks (such as v11_attn_prefill / v11fa2.so on forward_impl) never
    bypass auxiliary cache synchronization.
    """
    if not (_quest_enabled() or _int8_enabled()) or _mem_profiling.get():
        return
    if torch.npu.is_current_stream_capturing() or slots is None:
        return
    if isinstance(kv_cache, (tuple, list)) and len(kv_cache) >= 2 and kv_cache[0] is not None:
        k_cache, v_cache = kv_cache[0], kv_cache[1]
    else:
        k_cache, v_cache = getattr(impl, 'key_cache', None), getattr(impl, 'value_cache', None)
    if not _ensure_layer_aux_caches(impl, torch, key_cache=k_cache, value_cache=v_cache):
        return
    n_tok = int(slots.numel()) if num_actual is None else min(int(num_actual), int(slots.numel()))
    if key_rows is not None:
        n_tok = min(n_tok, int(key_rows))
    if n_tok <= 0:
        return
    slots_1d = slots.reshape(-1)[:n_tok].contiguous()
    is_i64 = 1 if slots_1d.dtype == torch.int64 else 0
    if not is_i64 and slots_1d.dtype != torch.int32:
        slots_1d = slots_1d.to(torch.int32)
    ext = _get_aux_ext_lib()
    capacity = int(k_cache.shape[0])
    if _quest_enabled():
        mm_cache = impl._q38_quest_minmax
        stream = int(torch.npu.current_stream().npu_stream)
        rc = ext.launch_dense_v4_quest_update_slots(
            stream, k_cache.data_ptr(), slots_1d.data_ptr(),
            mm_cache.data_ptr(), int(slots_1d.numel()), capacity, is_i64,
        )
        if rc:
            raise RuntimeError(f'launch_dense_v4_quest_update_slots failed: {rc}')
    if _int8_enabled():
        if v_cache is None:
            return
        k_u8, v_u8, k_sc, v_sc = impl._q38_int8_kv
        stream = int(torch.npu.current_stream().npu_stream)
        rc = ext.launch_dense_v4_int8_kv_update_slots(
            stream, k_cache.data_ptr(), v_cache.data_ptr(), slots_1d.data_ptr(),
            k_u8.data_ptr(), v_u8.data_ptr(), k_sc.data_ptr(), v_sc.data_ptr(),
            int(slots_1d.numel()), capacity, is_i64,
        )
        if rc:
            raise RuntimeError(f'launch_dense_v4_int8_kv_update_slots failed: {rc}')


def _sync_native_decode_aux(impl, query, meta, output, torch, npu, *, eager_also=False):
    """Capture tail-page Quest/INT8 sync inside the native <=2048 ATB FULL graph.

    Preserves 100% bitwise ATB output for seq_len <= 2048 while guaranteeing that
    every decode step <= 2048 keeps _q38_quest_minmax / _q38_int8_kv populated
    before a sequence crosses 2048 -> 2049 into the Split-KV graph.
    """
    if not (_quest_enabled() or _int8_enabled()) or _mem_profiling.get():
        return
    batch_ok = _batch_enabled()
    allowed_q = (8, 16) if batch_ok else (8,)
    allowed_m = (8, 16, 32) if batch_ok else (8,)
    q_len = int(getattr(meta, 'max_query_len', 0) or 0)
    total_m = int(query.shape[0])
    if q_len not in allowed_q or total_m not in allowed_m or (total_m % q_len) != 0:
        return
    num_reqs = total_m // q_len
    if _eligible(impl, query, meta, output, 204800, torch, npu, num_reqs=num_reqs, q_len=q_len) is not None:
        return
    if not _ensure_layer_aux_caches(impl, torch):
        return
    ext = _get_aux_ext_lib()
    capturing = bool(torch.npu.is_current_stream_capturing())
    if not capturing and not eager_also:
        return
    table, length = meta.block_tables, meta.seq_lens
    capacity = int(impl.key_cache.shape[0])
    table_w = int(table.shape[1])
    if _quest_enabled():
        stream = int(torch.npu.current_stream().npu_stream)
        rc = ext.launch_dense_v4_quest_update_decode(
            stream, impl.key_cache.data_ptr(), table.data_ptr(), length.data_ptr(),
            impl._q38_quest_minmax.data_ptr(), capacity, table_w, num_reqs, q_len,
        )
        if rc:
            raise RuntimeError(f'launch_dense_v4_quest_update_decode failed: {rc}')
    if _int8_enabled():
        k_u8, v_u8, k_sc, v_sc = impl._q38_int8_kv
        stream = int(torch.npu.current_stream().npu_stream)
        rc = ext.launch_dense_v4_int8_kv_update_decode(
            stream, impl.key_cache.data_ptr(), impl.value_cache.data_ptr(),
            table.data_ptr(), length.data_ptr(),
            k_u8.data_ptr(), v_u8.data_ptr(), k_sc.data_ptr(), v_sc.data_ptr(),
            capacity, table_w, num_reqs, q_len,
        )
        if rc:
            raise RuntimeError(f'launch_dense_v4_int8_kv_update_decode failed: {rc}')


def copy_aux_kv_blocks_cow(kv_cache_block_copies):
    """Cyclic-safe CoW block copy propagation for Quest envelopes & INT8 KV caches."""
    if not kv_cache_block_copies or not (_QUEST_IMPLS or _INT8_IMPLS):
        return
    pairs = [(int(c.src_block_id), int(c.dst_block_id)) for c in kv_cache_block_copies
             if int(c.src_block_id) != int(c.dst_block_id)]
    if not pairs:
        return
    for impl in _QUEST_IMPLS:
        mm_cache = getattr(impl, '_q38_quest_minmax', None)
        if mm_cache is None:
            continue
        cap = int(mm_cache.shape[0])
        snaps = [(dst, mm_cache[src].clone()) for src, dst in pairs if 0 <= src < cap and 0 <= dst < cap]
        for dst, snap in snaps:
            mm_cache[dst].copy_(snap)
    for impl in _INT8_IMPLS:
        pack = getattr(impl, '_q38_int8_kv', None)
        if pack is None:
            continue
        cap = int(pack[0].shape[0])
        for buf in pack:
            snaps = [(dst, buf[src].clone()) for src, dst in pairs if 0 <= src < cap and 0 <= dst < cap]
            for dst, snap in snaps:
                buf[dst].copy_(snap)


def _patch_runner_cow(mod):
    cls = getattr(mod, 'NPUModelRunner310V2', None)
    if cls is None or getattr(cls, '_q38_split_cow', False):
        return
    orig_copy = getattr(cls, '_copy_kv_cache_blocks_310p', None)
    if not callable(orig_copy):
        return

    @functools.wraps(orig_copy)
    def _wrapped_copy(self, kv_cache_block_copies):
        res = orig_copy(self, kv_cache_block_copies)
        copy_aux_kv_blocks_cow(kv_cache_block_copies)
        return res

    cls._copy_kv_cache_blocks_310p = _wrapped_copy
    cls._q38_split_cow = True


def _bind_kv_args(sig, self, args, kwargs):
    bound = sig.bind_partial(self, *args, **kwargs).arguments
    key = bound.get('key')
    kv_cache = bound.get('kv_cache')
    attn_metadata = bound.get('attn_metadata')
    slots = bound.get('slot_mapping')
    if slots is None and attn_metadata is not None:
        slots = getattr(attn_metadata, 'slot_mapping', None)
    num_actual = getattr(attn_metadata, 'num_actual_tokens', None) if attn_metadata is not None else None
    return key, kv_cache, slots, num_actual


def _patch_attention(mod):
    cls = mod.AscendAttentionBackendImpl310
    if getattr(cls, '_q38_split', False):
        return
    original = cls.forward_chunked_prefill_310
    has_cache_hook = False

    orig_rac = getattr(cls, 'reshape_and_cache', None)
    if callable(orig_rac):
        has_cache_hook = True
        rac_sig = inspect.signature(orig_rac)

        @functools.wraps(orig_rac)
        def reshape_and_cache(self, *args, **kwargs):
            res = orig_rac(self, *args, **kwargs)
            if (_quest_enabled() or _int8_enabled()) and not getattr(self, '_q38_in_kv_sync', False):
                key, kv_cache, slots, num_actual = _bind_kv_args(rac_sig, self, args, kwargs)
                if key is not None:
                    _sync_eager_kv_slots(
                        self, kv_cache, slots, num_actual, mod.torch, key_rows=int(key.shape[0])
                    )
                    self._q38_did_step_sync = True
            return res

        cls.reshape_and_cache = reshape_and_cache

    orig_dkv = getattr(cls, 'do_kv_cache_update', None)
    if callable(orig_dkv):
        has_cache_hook = True
        dkv_sig = inspect.signature(orig_dkv)

        @functools.wraps(orig_dkv)
        def do_kv_cache_update(self, *args, **kwargs):
            prev = getattr(self, '_q38_in_kv_sync', False)
            self._q38_in_kv_sync = True
            try:
                res = orig_dkv(self, *args, **kwargs)
            finally:
                self._q38_in_kv_sync = prev
            if not prev and (_quest_enabled() or _int8_enabled()):
                key, kv_cache, slots, num_actual = _bind_kv_args(dkv_sig, self, args, kwargs)
                if key is not None:
                    _sync_eager_kv_slots(
                        self, kv_cache, slots, num_actual, mod.torch, key_rows=int(key.shape[0])
                    )
                    self._q38_did_step_sync = True
            return res

        cls.do_kv_cache_update = do_kv_cache_update

    orig_fwd = getattr(cls, 'forward', None)
    if callable(orig_fwd):
        has_cache_hook = True
        fwd_sig = inspect.signature(orig_fwd)

        @functools.wraps(orig_fwd)
        def wrapped_forward(self, *args, **kwargs):
            self._q38_did_step_sync = False
            res = orig_fwd(self, *args, **kwargs)
            if ((_quest_enabled() or _int8_enabled())
                    and not getattr(self, '_q38_did_step_sync', False)
                    and getattr(self, 'forward_includes_kv_cache_update', True)):
                key, kv_cache, slots, num_actual = _bind_kv_args(fwd_sig, self, args, kwargs)
                if key is not None:
                    _sync_eager_kv_slots(
                        self, kv_cache, slots, num_actual, mod.torch, key_rows=int(key.shape[0])
                    )
                    self._q38_did_step_sync = True
            return res

        cls.forward = wrapped_forward

    @functools.wraps(original)
    def forward(self, query, attn_metadata, output):
        state = _active.get()
        allowed_m = (8, 16, 32) if _batch_enabled() else (8,)
        if (state is not None and attn_metadata.attn_state == mod.AscendAttentionState.SpecDecoding
                and query.shape[0] in allowed_m
                and state.execute(self, query, attn_metadata, output, mod.torch, mod.torch_npu)):
            return output
        res = original(self, query, attn_metadata, output)
        if ((_quest_enabled() or _int8_enabled()) and state is None
                and attn_metadata.attn_state == mod.AscendAttentionState.SpecDecoding):
            _sync_native_decode_aux(
                self, query, attn_metadata, output, mod.torch, mod.torch_npu,
                eager_also=not has_cache_hook,
            )
        return res

    cls.forward_chunked_prefill_310 = forward
    cls._q38_split = True


def _outputs(manager):
    return tuple(t.data_ptr() for t in (manager.hidden_states, *manager.aux_hidden_states))


def _host_lengths(runner):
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
        self._q38_split_state = None
        prof_tok = _mem_profiling.set(self._capture_mem_samples is not None)
        try:
            result = capture(self, *args, **kwargs)
        finally:
            _mem_profiling.reset(prof_tok)
        max_len = self.model_runner.max_model_len
        batch_ok = _batch_enabled()
        allowed_q = (8, 16) if batch_ok else (8,)
        allowed_m = (8, 16, 32) if batch_ok else (8,)
        if (self._capture_mem_samples is not None or self.decode_query_len not in allowed_q
                or self.vllm_config.speculative_config is None or max_len <= 2048):
            return result
        if (self.cudagraph_mode.name != 'FULL_DECODE_ONLY' or self.varlen_decode
                or self.tp_size != 4 or self.dp_size != 1 or max_len > 204800
                or self.vllm_config.use_cumem_cudagraph_pool):
            raise RuntimeError('Split-KV requires 310P MRv2 TP4 uniform FULL_DECODE_ONLY')

        q_len = int(self.decode_query_len)
        targets = sorted(
            [d for d in self.graphs if d.cg_mode.name == 'FULL'
             and d.num_tokens in allowed_m
             and d.uniform_token_count == q_len
             and d.num_reqs * q_len == d.num_tokens
             and (batch_ok or d.num_reqs == 1)],
            key=lambda d: d.num_tokens,
        )
        if (not targets or (not batch_ok and len(targets) != 1)
                or any(d.max_query_len is not None or d.num_active_loras or d.num_ubatches != 1 for d in targets)):
            raise RuntimeError('Split-KV requires plain uniform FULL decode graph descriptor(s)')

        target_reqs = tuple(d.num_reqs for d in targets)
        state = _Capture(max_len, q_len=q_len, target_reqs=target_reqs)
        state.host = _host_lengths(self.model_runner)
        state.outputs = _outputs(self)
        originals = {}
        split_descs = []
        for native_d in targets:
            split_d = replace(native_d, max_query_len=q_len)
            state.desc_map[native_d] = (split_d, int(native_d.num_reqs), q_len)
            originals[native_d] = self.graphs[native_d]
            split_descs.append(split_d)
        state.native = targets[0]
        state.split = split_descs[0]

        descs, pool, stream = self._capture_descs, self.pool, self.capture_stream
        private_pool = mod.torch.npu.graph_pool_handle()
        if not private_pool or private_pool == pool:
            raise RuntimeError('Split-KV needs an independent ACLGraph pool')
        from vllm.distributed.device_communicators.pynccl_allocator import set_graph_pool_id

        token = _active.set(state)
        try:
            self._capture_descs = {targets[0].cg_mode: split_descs}
            self.pool = private_pool
            capture(self, *args, **kwargs)
        finally:
            _active.reset(token)
            self._capture_descs, self.pool, self.capture_stream = descs, pool, stream
            set_graph_pool_id(pool)

        for native_d in targets:
            split_d, _, _ = state.desc_map[native_d]
            orig_g = originals[native_d]
            if (self.graphs.get(native_d) is not orig_g or split_d not in self.graphs
                    or self.graphs[split_d] is orig_g):
                raise RuntimeError('Split-KV graph or persistent output bindings changed')
        if _outputs(self) != state.outputs:
            raise RuntimeError('Split-KV graph or persistent output bindings changed')
        expected_layers = 16 * len(targets)
        if state.layers != expected_layers:
            raise RuntimeError(f'Split-KV captured {state.layers}/{expected_layers} layers: {state.reason}')
        state.check_inputs(self.model_runner)
        self._q38_split_state = state
        logger.warning(
            '[Split-KV] Captured dual graphs descs=%s layers=%d (quest=%s int8=%s); ATB <=2048, split >2048',
            [(d.num_reqs, d.uniform_token_count) for d in targets],
            state.layers, _quest_enabled(), _int8_enabled(),
        )
        return result

    @functools.wraps(replay)
    def guarded_replay(self, desc):
        state = getattr(self, '_q38_split_state', None)
        if state is None or desc not in state.desc_map:
            return replay(self, desc)
        runner = self.model_runner
        if runner.input_buffers.seq_lens_np is not state.host or _outputs(self) != state.outputs:
            raise RuntimeError('Split-KV B1 replay buffers changed')
        state.check_inputs(runner)
        split_desc, num_reqs, _ = state.desc_map[desc]
        if len(state.host) < num_reqs:
            raise RuntimeError('Invalid MRv2 host seq_lens size for batch descriptor')
        max_batch_len = 0
        for idx in range(num_reqs):
            length = int(state.host[idx])
            if not 0 <= length <= state.max_len:
                raise RuntimeError('Invalid MRv2 B1 context length')
            if length > max_batch_len:
                max_batch_len = length
        force_tree = state.tree_mask is not None
        selected = split_desc if (max_batch_len > 2048 or force_tree) else desc
        result = replay(self, selected)
        if selected not in state.replayed:
            state.replayed.add(selected)
            logger.warning('[Split-KV] First B%d Q%d FULL replay path=%s',
                           num_reqs, state.q_len,
                           'split' if selected == split_desc else 'ATB')
        return result

    cls.capture = guarded_capture
    cls.run_fullgraph = guarded_replay
    cls._q38_split = True


def install(on_module_imported):
    on_module_imported('vllm_ascend._310p.attention.attention_v1', _patch_attention)
    on_module_imported('vllm_ascend._310p.worker.v2.aclgraph', _patch_graph)
    if _quest_enabled() or _int8_enabled():
        on_module_imported('vllm_ascend._310p.worker.v2.model_runner', _patch_runner_cow)
    if os.getenv('QWEN38_HICACHE') == '1':
        if __package__:
            from . import hicache_27b_310p
        else:
            import hicache_27b_310p
        hicache_27b_310p.install(on_module_imported)
