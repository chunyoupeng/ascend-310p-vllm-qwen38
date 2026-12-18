# SPDX-License-Identifier: Apache-2.0
"""Q8/Q16/Q32 TP4 verification projections and Group-128 MLP W4A8 on 310P3.

Environment toggles (all independent, default off except via explicit opt-in):
  - QWEN38_V5_MM=1 + QWEN38_V5_MM_LIB=/abs/path/libv5_mm.so (B1 Q8 W8A8)
  - QWEN38_V5_MM_BATCH=1 (extends W8A8 ACLGraph capture to M=8, 16, 32:
    serving B1 Q16 DDTree and B2/B4 multi-request concurrency)
  - QWEN38_MLP_W4A8=1 (64-layer MLP gate_up + down ONLY Group-128 W4A8;
    never touches GDN in_proj_ba/qkvz, Full-Attn qkv/out, lm_head, or DFlash2)
"""
from __future__ import annotations

import ctypes
import functools
import gc
import logging
import os
from collections import Counter
from contextvars import ContextVar

logger = logging.getLogger(__name__)
_active = ContextVar('q38_v5_mm_capture', default=None)
_SHAPES = {(5120, 8704): 'gate_up', (4352, 5120): 'down',
           (5120, 4096): 'qkvz', (1536, 5120): 'out'}
_MLP_W4_SHAPES = {(5120, 8704): 'w4_gate_up', (4352, 5120): 'w4_down'}
_BATCH_M = (8, 16, 32)


def _batch_enabled() -> bool:
    return os.getenv('QWEN38_V5_MM_BATCH') == '1'


def _w4a8_enabled() -> bool:
    return os.getenv('QWEN38_MLP_W4A8') == '1'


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


def _load_ex():
    path = os.environ.get('QWEN38_V5_MM_LIB', '')
    if not os.path.isabs(path):
        raise ValueError('QWEN38_V5_MM_LIB must be an absolute path')
    fn = ctypes.CDLL(path).launch_dense_v5_mm_ex
    fn.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_uint32] * 5
    fn.restype = ctypes.c_int
    return fn


def _load_w4a8():
    path = os.environ.get('QWEN38_V5_MM_LIB', '')
    if not os.path.isabs(path):
        raise ValueError('QWEN38_V5_MM_LIB must be an absolute path')
    fn = ctypes.CDLL(path).launch_dense_v5_w4a8_mm
    fn.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_uint32] * 4
    fn.restype = ctypes.c_int
    return fn


import re

_MLP_PREFIX_RE = re.compile(
    r'^(?:model\.)?(?:language_model\.)?(?:model\.)?layers\.([0-9]+)\.mlp\.(gate_up_proj|gate_proj|up_proj|down_proj)$'
)


def _is_mlp_prefix(prefix: str) -> bool:
    # Strictly 64-layer (0..63) language-model MLP gate_up / down ONLY!
    # NEVER vision blocks, GDN in_proj_ba/qkvz/out, self_attn qkv/o, lm_head, mtp, or DFlash2.
    if 'visual' in prefix or 'dflash' in prefix or 'mtp' in prefix or 'lm_head' in prefix:
        return False
    if 'linear_attn' in prefix or 'self_attn' in prefix:
        return False
    m = _MLP_PREFIX_RE.match(prefix)
    return m is not None and 0 <= int(m.group(1)) < 64


def repack_w4a8_device_weights(w_2d, ws_2d):
    """Repack loaded [N, K//2] int8 + [N, K//128] fp32 -> [K//2, N] fractal + [K//128, N] fp32.

    Physical layout of returned 2D (K//2, N) int8/uint8 storage is [G, 2, N, 32],
    matching FetchW4Group in v5_mm.cpp while keeping ndim == 2 and shape[1] == N.
    """
    n, k_half = int(w_2d.shape[0]), int(w_2d.shape[1])
    k = k_half * 2
    if (k, n) not in _MLP_W4_SHAPES:
        raise ValueError(f'Refusing W4A8 repack on non-MLP shape (K={k}, N={n})')
    groups = k // 128
    if tuple(ws_2d.shape) != (n, groups):
        raise ValueError(f'Expected W4A8 group scales ({n}, {groups}), got {tuple(ws_2d.shape)}')
    # [N, G, 2, 32] -> [G, 2, N, 32] -> view as contiguous 2D [K//2, N]
    w_fr = w_2d.view(n, groups, 2, 32).permute(1, 2, 0, 3).contiguous().view(k_half, n)
    ws_gn = ws_2d.transpose(0, 1).contiguous()
    return w_fr, ws_gn


def _patch_capture(mod):
    cls = mod.ModelAclGraphManager310
    if getattr(cls, '_q38_v5_mm', False):
        return
    orig = cls.capture

    @functools.wraps(orig)
    def capture(self, *args, **kwargs):
        batch_ok = _batch_enabled()
        allowed_q = (8, 16) if batch_ok else (8,)
        allowed_m = _BATCH_M if batch_ok else (8,)
        if (self.cudagraph_mode.name != 'FULL_DECODE_ONLY' or self.varlen_decode
                or self.decode_query_len not in allowed_q or self.tp_size != 4 or self.dp_size != 1
                or self.vllm_config.speculative_config is None):
            return orig(self, *args, **kwargs)
        all_descs = [d for ds in self._capture_descs.values() for d in ds]
        target_m = set()
        for d in all_descs:
            if d.num_tokens not in allowed_m:
                continue
            max_reqs = (d.num_tokens // self.decode_query_len) if batch_ok else 1
            if (d.cg_mode.name != 'FULL' or not (1 <= d.num_reqs <= max_reqs)
                    or d.num_reqs * d.uniform_token_count != d.num_tokens
                    or d.uniform_token_count != self.decode_query_len
                    or d.num_active_loras or d.num_ubatches != 1):
                return orig(self, *args, **kwargs)
            target_m.add(int(d.num_tokens))
        if not target_m:
            return orig(self, *args, **kwargs)
        counts = Counter()
        token = _active.set((counts, frozenset(target_m)))
        try:
            result = orig(self, *args, **kwargs)
        finally:
            _active.reset(token)
        logger.warning('[V5-MM] Captured projections (M=%s): %s', sorted(target_m), dict(counts))
        return result

    cls.capture = capture
    cls._q38_v5_mm = True


def _check(q, w, ws, xs, torch, npu, *, allowed_m=(8,)):
    if q.ndim != 2 or w.ndim != 2 or q.shape[1] != w.shape[0]:
        return 'shape'
    m = int(q.shape[0])
    k, n = w.shape
    if (k, n) not in _SHAPES or m not in allowed_m:
        return 'shape'
    if (q.device.type != 'npu' or any(t.device != q.device for t in (w, ws, xs))
            or q.dtype != torch.int8 or w.dtype != torch.int8
            or ws.dtype != torch.float32 or xs.dtype != torch.float32):
        return 'dtype/device'
    xs_stride = xs.stride()[0] if xs.ndim == 1 and len(xs.stride()) == 1 else -1
    valid_xs_strides = (8, 1) if m > 8 else (8,)
    if (q.stride() != (k, 1) or w.stride() != (1, k)
            or ws.shape != (n,) or ws.stride() != (1,)
            or xs.shape != (m,) or xs_stride not in valid_xs_strides):
        return 'stride/scale shape'
    if (npu.get_npu_format(q) != 29 or npu.get_npu_format(w) != 29
            or any(npu.get_npu_format(t) not in (0, 2) for t in (ws, xs))):
        return 'format'
    mp = ((m + 15) // 16) * 16
    xs_bytes = (m * 8 * 4) if xs_stride == 8 else (((m + 7) // 8) * 8 * 4)
    for key, t, size in (('q', q, mp * k), ('w', w, n * k), ('ws', ws, n * 4), ('xs', xs, xs_bytes)):
        if (t.storage_offset() or t.data_ptr() % 32 or t.untyped_storage().nbytes() != size):
            return 'storage_' + key
    return None


def _check_w4a8(q, w, ws, xs, torch, npu):
    if q.ndim != 2 or w.ndim != 2 or ws.ndim != 2:
        return 'w4_ndim'
    m, k = int(q.shape[0]), int(q.shape[1])
    k_half, n = int(w.shape[0]), int(w.shape[1])
    if m <= 0 or k != k_half * 2 or (k, n) not in _MLP_W4_SHAPES:
        return 'w4_shape'
    groups = k // 128
    if tuple(ws.shape) != (groups, n):
        return 'w4_scale_shape'
    if (q.device.type != 'npu' or any(t.device != q.device for t in (w, ws, xs))
            or q.dtype != torch.int8 or w.dtype != torch.int8
            or ws.dtype != torch.float32 or xs.dtype != torch.float32):
        return 'w4_dtype_device'
    xs_stride = xs.stride()[0] if xs.ndim == 1 and len(xs.stride()) == 1 else -1
    if (w.stride() != (n, 1) or ws.stride() != (n, 1)
            or xs.shape != (m,) or xs_stride not in (1, 8)):
        return 'w4_stride'
    if (npu.get_npu_format(w) not in (0, 2)
            or any(npu.get_npu_format(t) not in (0, 2) for t in (ws, xs))):
        return 'w4_format'
    xs_min_bytes = (m * 8 * 4) if xs_stride == 8 else (m * 4)
    if (w.storage_offset() or w.data_ptr() % 32 or w.untyped_storage().nbytes() != k_half * n
            or ws.storage_offset() or ws.data_ptr() % 32 or ws.untyped_storage().nbytes() != groups * n * 4
            or xs.storage_offset() or xs.data_ptr() % 32 or xs.untyped_storage().nbytes() < xs_min_bytes):
        return 'w4_storage'
    return None


def _patch_modelslim_w4a8(mod):
    cls = getattr(mod, 'AscendModelSlimConfig310', None)
    if cls is None or getattr(cls, '_q38_mlp_w4a8', False):
        return
    orig_get = cls.get_quant_method
    create_scheme = getattr(mod, 'create_scheme_for_layer', None)
    get_quant_type = getattr(mod, 'get_quant_type_for_layer', None)
    from vllm.config import get_current_vllm_config
    from vllm.model_executor.layers.linear import LinearBase
    from vllm_ascend.quantization.method_adapters import AscendLinearMethod

    @functools.wraps(orig_get)
    def _get_quant_method(self, layer, prefix: str):
        if isinstance(layer, LinearBase) and create_scheme is not None and get_quant_type is not None:
            vllm_config = get_current_vllm_config()
            model_type = vllm_config.model_config.hf_config.model_type
            self._update_packed_modules_mapping(model_type)
            mapped_prefix = self.quant_prefix_mapper(model_type, prefix)
            qtype = get_quant_type(self.quant_description, mapped_prefix, self.packed_modules_mapping)
            if qtype == 'W4A8_DYNAMIC':
                if not _is_mlp_prefix(mapped_prefix):
                    raise RuntimeError(f'Forbidden W4A8_DYNAMIC on non-MLP layer: {mapped_prefix}')
                layer._qwen38_w4a8_mlp = True
                scheme = create_scheme('W8A8_DYNAMIC', mapped_prefix, 'linear')
                return AscendLinearMethod(scheme)
        return orig_get(self, layer, prefix)

    cls.get_quant_method = _get_quant_method
    cls._q38_mlp_w4a8 = True
    logger.warning('[V5-MM] Enabled ModelSlim Group-128 W4A8_DYNAMIC loader for 64-layer MLP only')


def _patch_w8a8_scheme_for_w4a8(mod):
    cls = getattr(mod, 'AscendW8A8DynamicLinearMethod310', None)
    if cls is None or getattr(cls, '_q38_mlp_w4a8', False):
        return
    import torch
    import torch_npu

    orig_create = getattr(cls, 'create_weights', None)
    orig_proc = getattr(cls, 'process_weights_after_loading', None)
    orig_apply = cls.apply

    if callable(orig_create):
        @functools.wraps(orig_create)
        def _create_weights(self, layer, input_size_per_partition, output_partition_sizes,
                            input_size, output_size, params_dtype, weight_loader_v2=None, **extra):
            if not getattr(layer, '_qwen38_w4a8_mlp', False):
                return orig_create(self, layer, input_size_per_partition, output_partition_sizes,
                                   input_size, output_size, params_dtype,
                                   weight_loader_v2=weight_loader_v2, **extra)
            from vllm.model_executor.parameter import ModelWeightParameter, PerTensorScaleParameter

            out_dim = int(sum(output_partition_sizes))
            in_dim = int(input_size_per_partition)
            if in_dim % 128 != 0:
                raise ValueError(f'W4A8 MLP requires K % 128 == 0, got {in_dim}')
            loader = extra.get('weight_loader', weight_loader_v2)
            w_param = ModelWeightParameter(
                data=torch.empty((out_dim, in_dim // 2), dtype=torch.int8),
                input_dim=1, output_dim=0, weight_loader=loader,
            )
            ws_param = ModelWeightParameter(
                data=torch.empty((out_dim, in_dim // 128), dtype=torch.float32),
                input_dim=1, output_dim=0, weight_loader=loader,
            )
            layer.register_parameter('weight', w_param)
            layer.register_parameter('weight_scale', ws_param)
            # Optional dummy offset if checkpoint contains weight_offset; discarded after load.
            off_param = PerTensorScaleParameter(
                data=torch.zeros((out_dim, 1), dtype=torch.float32), weight_loader=loader,
            )
            layer.register_parameter('weight_offset', off_param)
            layer._qwen38_w4a8_kn = (in_dim, out_dim)

        cls.create_weights = _create_weights

    if callable(orig_proc):
        @functools.wraps(orig_proc)
        def _process_weights(self, layer):
            if not getattr(layer, '_qwen38_w4a8_mlp', False):
                return orig_proc(self, layer)
            with torch.no_grad():
                w_fr, ws_gn = repack_w4a8_device_weights(layer.weight.data, layer.weight_scale.data)
                layer.weight = torch.nn.Parameter(w_fr, requires_grad=False)
                layer.weight_scale = torch.nn.Parameter(ws_gn, requires_grad=False)
                if hasattr(layer, 'weight_offset'):
                    delattr(layer, 'weight_offset')
            gc.collect()
            if hasattr(torch, 'npu') and hasattr(torch.npu, 'empty_cache'):
                torch.npu.empty_cache()

        cls.process_weights_after_loading = _process_weights

    @functools.wraps(orig_apply)
    def _apply_raw_w4a8(self, layer, x, bias=None, tp_rank=0):
        if (getattr(layer, '_qwen38_w4a8_mlp', False)
                and isinstance(x, torch.Tensor)
                and bias is None):
            orig_shape = x.shape
            k = int(layer.weight.shape[0]) * 2
            n = int(layer.weight.shape[1])
            flat = x.reshape(-1, k)
            if flat.shape[0] == 0:
                return torch.empty((*orig_shape[:-1], n), dtype=x.dtype, device=x.device)
            q_i8, xs = torch_npu.npu_dynamic_quant(flat)
            out = torch.ops.vllm.qwen38_v5_mm(q_i8, layer.weight.data, layer.weight_scale, xs.reshape(-1))
            return out.view(*orig_shape[:-1], n)
        return orig_apply(self, layer, x, bias=bias, tp_rank=tp_rank)

    cls.apply = _apply_raw_w4a8
    cls._q38_mlp_w4a8 = True


def _patch_v8_v11_w4a8_compat(on_module_imported):
    def _patch_v8(mod):
        if getattr(mod, '_q38_w4a8_compat', False):
            return
        orig_val = mod._validate

        @functools.wraps(orig_val)
        def _validate_w4(layer, dense, torch):
            gate, down = layer.mlp.gate_up_proj, layer.mlp.down_proj
            if not (getattr(gate, '_qwen38_w4a8_mlp', False) and getattr(down, '_qwen38_w4a8_mlp', False)):
                return orig_val(layer, dense, torch)
            saved = (gate.weight, gate.weight_scale, down.weight, down.weight_scale)
            try:
                gate.weight = torch.empty((5120, 8704), dtype=torch.int8, device='meta')
                gate.weight_scale = torch.empty((8704,), dtype=torch.float32, device='meta')
                down.weight = torch.empty((4352, 5120), dtype=torch.int8, device='meta')
                down.weight_scale = torch.empty((5120,), dtype=torch.float32, device='meta')
                orig_val(layer, dense, torch)
            finally:
                gate.weight, gate.weight_scale, down.weight, down.weight_scale = saved

        mod._validate = _validate_w4
        mod._q38_w4a8_compat = True

    def _patch_v11(mod):
        if getattr(mod, '_q38_w4a8_compat', False):
            return
        orig_mlp = mod.mlp

        @functools.wraps(orig_mlp)
        def _mlp_w4(torch, mm, x, residual, weights, dst=None, *, packed_x=False, packed_down=False):
            norm, eps, gate, gs, down, ds = weights
            if gs.ndim != 2:
                return orig_mlp(torch, mm, x, residual, weights, dst=dst,
                                packed_x=packed_x, packed_down=packed_down)
            if packed_down:
                raise ValueError('W4A8 MLP requires ND down output (QWEN38_V11_DENSE_NZ_DOWN=0)')
            r = torch.empty_like(residual) if dst is None else dst
            q, xs = mod.norm_into(torch, x, residual, norm, r, None, eps, packed=packed_x)
            gu = mm(q, gate, gs, xs)
            q_sw, xs_sw = torch.ops.vllm.qwen38_swiglu_quant_fp16(gu, 1)
            y = mm(q_sw, down, ds, xs_sw)
            m = int(residual.shape[0])
            if int(y.shape[0]) != m:
                y = y[:m]
            return y, (r if dst is None else None)

        mod.mlp = _mlp_w4
        mod._q38_w4a8_compat = True

    for name in ('qwen38_v2.patches.v8_pipeline', 'v8_pipeline'):
        on_module_imported(name, _patch_v8)
    for name in ('qwen38_v2.patches.v11_dense', 'v11_dense'):
        on_module_imported(name, _patch_v11)


def install(on_module_imported):
    """Called during linear method registration, before Dynamo compilation."""
    import torch
    import torch_npu
    from vllm.utils.torch_utils import direct_register_custom_op

    if _w4a8_enabled():
        on_module_imported('vllm_ascend._310p.quantization.modelslim_config', _patch_modelslim_w4a8)
        on_module_imported('vllm_ascend._310p.quantization.methods.w8a8_dynamic', _patch_w8a8_scheme_for_w4a8)
        _patch_v8_v11_w4a8_compat(on_module_imported)

    if hasattr(torch.ops.vllm, 'qwen38_v5_mm'):
        return
    globals()['torch'] = torch  # PEP 563 schema inference
    launch = _load()
    launch_ex = _load_ex() if _batch_enabled() else None
    launch_w4 = _load_w4a8() if _w4a8_enabled() else None
    down = _load(down=True) if os.getenv('QWEN38_V6_DOWN_LIB') else None
    on_module_imported('vllm_ascend._310p.worker.v2.aclgraph', _patch_capture)

    def _op(q: torch.Tensor, w: torch.Tensor, ws: torch.Tensor, xs: torch.Tensor) -> torch.Tensor:
        active = _active.get()
        counts = active[0] if isinstance(active, tuple) else active
        allowed_m = active[1] if isinstance(active, tuple) else (8,)

        # 1. Group-128 Symmetric W4A8 path (64-layer MLP gate_up + down ONLY, eager & ACLGraph)
        if launch_w4 is not None and ws.ndim == 2:
            reason = _check_w4a8(q, w, ws, xs, torch, torch_npu)
            if reason is not None:
                raise RuntimeError(f'Invalid W4A8 MLP operands: {reason}')
            m, k = int(q.shape[0]), int(q.shape[1])
            n = int(w.shape[1])
            q_nz = q if torch_npu.get_npu_format(q) == 29 else torch_npu.npu_format_cast(q.contiguous(), 29)
            xs_stride = int(xs.stride()[0])
            xs_in = xs
            if xs_stride == 1 and xs.untyped_storage().nbytes() < ((m + 7) // 8) * 32:
                xs_pad = torch.zeros(((m + 7) // 8) * 8, dtype=torch.float32, device=q.device)
                xs_pad[:m].copy_(xs)
                xs_in = xs_pad
            out = torch.empty((m, n), dtype=torch.float16, device=q.device)
            # Re-fetch stream pointer immediately before ctypes launch (TASK_QUEUE_ENABLE=1 redline).
            stream = int(torch.npu.current_stream().npu_stream)
            rc = launch_w4(stream, q_nz.data_ptr(), w.data_ptr(), ws.data_ptr(),
                           xs_in.data_ptr(), out.data_ptr(), m, k, n, xs_stride)
            if rc:
                raise RuntimeError(f'W4A8 {_MLP_W4_SHAPES[k, n]} M={m} failed: {rc}')
            if counts is not None and torch.npu.is_current_stream_capturing():
                counts[_MLP_W4_SHAPES[k, n]] += 1
            return out

        # 2. W8A8 ACLGraph capture path (M=8 baseline, or M in {8, 16, 32} with QWEN38_V5_MM_BATCH=1)
        m = int(q.shape[0])
        if counts is not None and m in allowed_m and torch.npu.is_current_stream_capturing():
            reason = _check(q, w, ws, xs, torch, torch_npu, allowed_m=allowed_m)
            if reason is None:
                k, n = w.shape
                out = torch.empty((m, n), dtype=torch.float16, device=q.device)
                shape = _SHAPES[k, n]
                if m == 8 and int(xs.stride()[0]) == 8:
                    use_down = down is not None and shape == 'down'
                    fn = down if use_down else launch
                    stream = int(torch.npu.current_stream().npu_stream)
                    rc = fn(stream, q.data_ptr(), w.data_ptr(),
                            ws.data_ptr(), xs.data_ptr(), out.data_ptr(), k, n, 0)
                    tag = 'v6_down' if use_down else shape
                else:
                    if launch_ex is None:
                        raise RuntimeError('M > 8 capture requires QWEN38_V5_MM_BATCH=1')
                    stream = int(torch.npu.current_stream().npu_stream)
                    rc = launch_ex(stream, q.data_ptr(), w.data_ptr(), ws.data_ptr(),
                                   xs.data_ptr(), out.data_ptr(), m, k, n, 0, int(xs.stride()[0]))
                    tag = f'{shape}_m{m}'
                if rc:
                    raise RuntimeError(f'{shape} M={m} projection failed: {rc}')
                counts[tag] += 1
                return out
            counts['fallback_' + reason] += 1
        return torch_npu.npu_quant_matmul(q, w, ws, pertoken_scale=xs, output_dtype=torch.float16)

    def _fake(q: torch.Tensor, w: torch.Tensor, ws: torch.Tensor, xs: torch.Tensor) -> torch.Tensor:
        return torch.empty((q.shape[0], w.shape[1]), dtype=torch.float16, device=q.device)

    direct_register_custom_op(op_name='qwen38_v5_mm', op_func=_op, mutates_args=[], fake_impl=_fake)
    logger.warning('[V5-MM] Registered projection op (order=dot*w*x, batch=%s, w4a8=%s)',
                   _batch_enabled(), _w4a8_enabled())
