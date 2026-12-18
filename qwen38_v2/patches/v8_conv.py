# SPDX-License-Identifier: Apache-2.0
"""Experimental B1 long GDN prefill. Not imported by the production patches.

Run bench_v8_conv.py first; then in a separate usercustomize.py:
    import v8_conv; v8_conv.install()
QWEN38_V8_CONV_LIB=/absolute/libv8_conv.so; QWEN38_V8_CONV=check|1.
'check' runs both convolutions at every hit, comparing all bits on CPU;
use only for validation. No decode, mixed, padded or captured replacements.
"""
from __future__ import annotations

import ctypes
import functools
import logging
import os
import sys

logger = logging.getLogger(__name__)
C = 2560


def load(path):
    if not os.path.isabs(path):
        raise ValueError('QWEN38_V8_CONV_LIB must be an absolute path')
    lib = ctypes.CDLL(path)
    fn = lib.launch_gdn_v8_conv
    fn.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_uint32] * 4
    fn.restype = ctypes.c_int
    ckpt = getattr(lib, 'launch_gdn_v8_conv_ckpt', None)
    if ckpt is not None:
        ckpt.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_uint32] * 5 + [ctypes.c_void_p]
        ckpt.restype = ctypes.c_int
    fn._ckpt = ckpt
    return fn


def eligible(torch, npu, x, w, state, idx, initial, cu, *, packed=False):
    if (x.ndim != 2 or not 32 <= x.shape[0] <= 4096 or x.shape[1] != (4096 if packed else C)
            or x.stride() not in ((C, 1), (4096, 1)) or w.shape != (4, C)
            or not w.is_contiguous() or state.ndim != 3 or not state.is_contiguous()
            or state.shape[0] < 1 or state.shape[1] < 3 or state.shape[2] != C
            or x.device.type != 'npu' or x.device.index != torch.npu.current_device()
            or any(a.dtype != torch.float16 or a.data_ptr() % 32 for a in (x, w, state))
            or idx is None or idx.shape != (1,) or idx.dtype != torch.int32
            or initial is None or initial.shape != (1,) or initial.dtype != torch.bool
            or cu is None or cu.shape != (2,) or cu.dtype not in (torch.int32, torch.int64)):
        return False
    if packed:
        if (not (64 <= x.shape[0] <= 2048 and x.shape[0] % 64 == 0)
                or x.stride(0) != 4096 or x.storage_offset()
                or x.untyped_storage().nbytes() != x.numel()*2 or npu.get_npu_format(x) != 29):
            return False
    elif npu.get_npu_format(x) not in (0, 2):
        return False
    return all(a.device == x.device and npu.get_npu_format(a) in (0, 2)
               for a in (w, state, idx, initial, cu))


def launch(fn, x, w, state, idx, initial, *, ckpt_row: int = 0, ckpt_slot=None):
    """Caller ensures eligible() and one unpadded sequence, cu=[0,len(x)]."""
    import torch
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    stream = int(torch.npu.current_stream().npu_stream)
    if ckpt_row:
        ckpt_fn = getattr(fn, '_ckpt', None)
        if ckpt_fn is None or ckpt_slot is None:
            raise RuntimeError('conv checkpoint requires launch_gdn_*_ckpt and ckpt_slot')
        rc = ckpt_fn(stream, x.data_ptr(), w.data_ptr(),
                     state.data_ptr(), idx.data_ptr(), initial.data_ptr(), out.data_ptr(),
                     x.shape[0], x.stride(0), state.shape[0], state.shape[1],
                     int(ckpt_row), ckpt_slot.data_ptr())
    else:
        rc = fn(stream, x.data_ptr(), w.data_ptr(),
                state.data_ptr(), idx.data_ptr(), initial.data_ptr(), out.data_ptr(),
                x.shape[0], x.stride(0), state.shape[0], state.shape[1])
    if rc:
        raise RuntimeError(f'v8_conv failed: {rc}')
    return out


def exact(name, ref, got):
    import torch
    if got.shape != ref.shape or got.dtype != ref.dtype or got.dtype != torch.float16:
        raise AssertionError(f'{name}: shape/dtype mismatch')
    # Reinterpret only after transfer; floating comparisons miss signed zero.
    a, b = (v.cpu().contiguous().view(torch.int16) for v in (ref, got))
    if not torch.equal(a, b):
        mask = a != b
        i = tuple(mask.nonzero()[0].tolist())
        raise AssertionError(f'{name}: {mask.sum().item()} bit mismatches; first {i}: '
                             f'{int(a[i]) & 65535:04x} != {int(b[i]) & 65535:04x}')


def stock(x, w, state, idx, initial, cu):
    import torch
    return torch.ops._C_ascend.npu_causal_conv1d_310(
        x, w, bias=None, conv_states=state, query_start_loc=cu, cache_indices=idx,
        initial_state_mode=initial, num_accepted_tokens=None, activation_mode=1,
        pad_slot_id=-1, run_mode=0)


def single_prefill(meta, rows):
    return (meta is not None and 32 <= rows <= 4096 and meta.num_actual_tokens == rows
            and meta.num_prefills == 1 and meta.num_decodes == 0
            and meta.spec_sequence_masks is None and not getattr(meta, 'num_spec_decodes', 0))


def _patch(mod):
    import torch
    import torch_npu
    from vllm.forward_context import get_forward_context
    from vllm.v1.attention.backends.utils import PAD_SLOT_ID
    from vllm_ascend.utils import enable_sp

    cls = mod.AscendGatedDeltaNetAttention310
    if getattr(cls, '_q38_v8_conv', False):
        return
    if PAD_SLOT_ID != -1 or not getattr(cls, '_qwen38_gdn_ascendc_patched', False):
        raise RuntimeError('Expected v5 GDN hooks and pad=-1 before v8_conv')
    fn = load(os.environ['QWEN38_V8_CONV_LIB'])
    check = os.environ['QWEN38_V8_CONV'] == 'check'
    original = cls._forward_core
    seen = set()

    @functools.wraps(original)
    def core(self, mixed_qkv, b, a, core_attn_out):
        x = mixed_qkv
        rows = x.shape[0]
        if (rows < 1024 or rows > 4096 or torch.compiler.is_compiling()
                or torch.npu.is_current_stream_capturing() or enable_sp()):
            return original(self, x, b, a, core_attn_out)
        ctx = get_forward_context()
        meta = ctx.attn_metadata.get(self.prefix) if isinstance(ctx.attn_metadata, dict) else None
        if (not single_prefill(meta, rows) or self.tp_size != 4
                or self.conv1d.bias is not None or not self.activation
                or self.conv1d.weight.shape != (C, 1, 4)):
            return original(self, x, b, a, core_attn_out)
        idx, initial = meta.non_spec_state_indices_tensor, meta.has_initial_state
        cu = meta.non_spec_query_start_loc
        state, ssm = self.kv_cache[:2]
        w = self.conv1d.weight[:, 0, :].t()
        wt = w.contiguous()
        if not eligible(torch, torch_npu, x, wt, state, idx, initial, cu):
            if 'miss' not in seen:
                logger.warning('[V8-CONV] fallback: %s', [(t.shape, t.stride(), t.dtype) if t is not None
                                                          else None for t in (x, wt, state, idx, initial, cu)])
                seen.add('miss')
            return original(self, x, b, a, core_attn_out)
        if check:
            if cu.tolist() != [0, rows] or not 0 <= idx.item() < state.shape[0]:
                raise AssertionError('invalid B1 metadata')
            ref_state = state.clone()
            ref = stock(x, w, ref_state, idx, initial, cu)
        y = launch(fn, x, wt, state, idx, initial)
        if check:
            exact('conv', ref, y)
            exact('state', ref_state, state)
        if rows not in seen:
            logger.warning('[V8-CONV] hit rows=%d stride=%d check=%s', rows, x.stride(0), check)
            seen.add(rows)

        # The non-spec, non-SP B1 tail of AscendGatedDeltaNetAttention310.
        # Use live module bindings (v5 gating and chunked WY/HO hooks).
        q, k, v = self.rearrange_mixed_qkv(y)
        g, beta = mod.fused_gdn_gating_pytorch(self.A_log, a[:rows], b[:rows], self.dt_bias)
        init = ssm[idx].contiguous()
        init.masked_fill_(~initial.view(-1, 1, 1, 1), 0)
        out, last = mod.chunk_gated_delta_rule_310(
            q=q, k=k, v=v, g=g, beta=beta, initial_state=init, output_final_state=True,
            cu_seqlens=cu, head_first=False, use_qk_l2norm_in_kernel=True)
        state_rows = ssm.view(ssm.shape[0], -1)
        state_rows.index_copy_(0, idx, last.to(ssm.dtype).view(-1, state_rows.shape[1]))
        core_attn_out[:rows] = out.squeeze(0)
        mod.maybe_save_kv_layer_to_connector('', [])

    cls._forward_core = core
    cls._q38_v8_conv = True
    logger.warning('[V8-CONV] armed check=%s', check)


def install():
    if os.getenv('QWEN38_V8_CONV') not in ('1', 'check'):
        return False
    # Reuse the exact lazy import registry already installed by v5.
    gdn = sys.modules.get('qwen38_v2.patches.gdn_ascendc_27b') or sys.modules.get('gdn_ascendc_27b')
    if not gdn or not getattr(gdn, '_INSTALLED_HOOKS', False):
        raise RuntimeError('Install v5 GDN first')
    gdn._on_module_imported('vllm_ascend._310p.attention.gdn_310', _patch)
    return True
