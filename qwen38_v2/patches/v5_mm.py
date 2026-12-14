# SPDX-License-Identifier: Apache-2.0
"""Q8 TP4 verification projections only. Opt in with QWEN38_V5_MM=1 and
QWEN38_V5_MM_LIB=/absolute/path/libv5_mm.so. No eager or draft substitution.
"""
from __future__ import annotations

import ctypes
import functools
import logging
import os
from collections import Counter
from contextvars import ContextVar

logger = logging.getLogger(__name__)
_active = ContextVar('q38_v5_mm_capture', default=None)
_SHAPES = {(5120, 8704): 'gate_up', (4352, 5120): 'down',
           (5120, 4096): 'qkvz', (1536, 5120): 'out'}


def _load(*, down=False):
    key = 'QWEN38_V6_DOWN_LIB' if down else 'QWEN38_V5_MM_LIB'
    path = os.environ.get(key, '')
    if not os.path.isabs(path):
        raise ValueError(f'{key} must be an absolute path')
    lib = ctypes.CDLL(path)
    fn = lib.launch_dense_v6_mm if down else lib.launch_dense_v5_mm
    fn.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_uint32] * 3
    fn.restype = ctypes.c_int
    return fn


def _patch_capture(mod):
    cls = mod.ModelAclGraphManager310
    if getattr(cls, '_q38_v5_mm', False):
        return
    orig = cls.capture

    @functools.wraps(orig)
    def capture(self, *args, **kwargs):
        # In uniform FULL_DECODE_ONLY, exactly eight rows imply B1 Q8. Both
        # the standard and private Split-KV descriptor obey this contract.
        if (self.cudagraph_mode.name != 'FULL_DECODE_ONLY' or self.varlen_decode
                or self.decode_query_len != 8 or self.tp_size != 4 or self.dp_size != 1
                or self.vllm_config.speculative_config is None):
            return orig(self, *args, **kwargs)
        descs = [d for ds in self._capture_descs.values() for d in ds if d.num_tokens == 8]
        if not descs or any(d.cg_mode.name != 'FULL' or d.num_reqs != 1
                            or d.uniform_token_count != 8 or d.num_active_loras
                            or d.num_ubatches != 1 for d in descs):
            return orig(self, *args, **kwargs)
        counts = Counter()
        token = _active.set(counts)
        try:
            result = orig(self, *args, **kwargs)
        finally:
            _active.reset(token)
        logger.warning('[V5-MM] B1 Q8 captured projections: %s', dict(counts))
        return result

    cls.capture = capture
    cls._q38_v5_mm = True


def _check(q, w, ws, xs, torch, npu):
    if q.ndim != 2 or w.ndim != 2 or q.shape[1] != w.shape[0]:
        return 'shape'
    k, n = w.shape
    if (k, n) not in _SHAPES or q.shape[0] != 8:
        return 'shape'
    if (q.device.type != 'npu' or any(t.device != q.device for t in (w, ws, xs))
            or q.dtype != torch.int8 or w.dtype != torch.int8
            or ws.dtype != torch.float32 or xs.dtype != torch.float32):
        return 'dtype/device'
    if (q.stride() != (k, 1) or w.stride() != (1, k)
            or ws.shape != (n,) or ws.stride() != (1,)
            or xs.shape != (8,) or xs.stride() != (8,)):
        return 'stride/scale shape'
    if (npu.get_npu_format(q) != 29 or npu.get_npu_format(w) != 29
            or any(npu.get_npu_format(t) not in (0, 2) for t in (ws, xs))):
        return 'format'
    # In particular q is physically padded to 16 rows and the stride-8 scale
    # must have the entire last 32-byte block, not just element 56.
    for key, t, size in (('q', q, 16*k), ('w', w, n*k), ('ws', ws, n*4), ('xs', xs, 256)):
        if (t.storage_offset() or t.data_ptr() % 32 or t.untyped_storage().nbytes() != size):
            return 'storage_' + key
    return None


def install(on_module_imported):
    """Called during linear method registration, before Dynamo compilation."""
    import torch
    import torch_npu
    from vllm.utils.torch_utils import direct_register_custom_op

    if hasattr(torch.ops.vllm, 'qwen38_v5_mm'):
        return
    globals()['torch'] = torch  # PEP 563 schema inference
    launch = _load()
    down = _load(down=True) if os.getenv('QWEN38_V6_DOWN_LIB') else None
    on_module_imported('vllm_ascend._310p.worker.v2.aclgraph', _patch_capture)

    def _op(q: torch.Tensor, w: torch.Tensor, ws: torch.Tensor, xs: torch.Tensor) -> torch.Tensor:
        counts = _active.get()
        if counts is not None and q.shape[0] == 8 and torch.npu.is_current_stream_capturing():
            reason = _check(q, w, ws, xs, torch, torch_npu)
            if reason is None:
                k, n = w.shape
                out = torch.empty((8, n), dtype=torch.float16, device=q.device)
                # Order 0 is the unique FP16 bitwise match: FP32(dot) * ws * xs.
                shape = _SHAPES[k, n]
                use_down = down is not None and shape == 'down'
                fn = down if use_down else launch
                rc = fn(torch.npu.current_stream().npu_stream, q.data_ptr(), w.data_ptr(),
                        ws.data_ptr(), xs.data_ptr(), out.data_ptr(), k, n, 0)
                if rc:
                    raise RuntimeError(f'{shape} projection failed: {rc}')
                counts['v6_down' if use_down else shape] += 1
                return out
            counts['fallback_' + reason] += 1
        return torch_npu.npu_quant_matmul(q, w, ws, pertoken_scale=xs, output_dtype=torch.float16)

    def _fake(q: torch.Tensor, w: torch.Tensor, ws: torch.Tensor, xs: torch.Tensor) -> torch.Tensor:
        return torch.empty((q.shape[0], w.shape[1]), dtype=torch.float16, device=q.device)

    direct_register_custom_op(op_name='qwen38_v5_mm', op_func=_op, mutates_args=[], fake_impl=_fake)
    logger.warning('[V5-MM] Registered Q8 projection op (order=dot*w*x)')
