# SPDX-License-Identifier: Apache-2.0
"""Experimental B1 GDN core, split at a whole 64-token chunk boundary.

Only call from an opaque eager op on the original stream. The caller supplies
validated, unpadded v8 metadata and the original FP16 BA values. Keep the two
calls on the same stream; side-stream events/ARs belong to the caller.  No
hooks, cache-manager changes, or implicit fallback after a cache write.
"""
import os
from functools import lru_cache

_DEFER_MID = os.getenv('QWEN38_V10_MID_VIEW') == '1'
_PACK = bool(os.getenv('QWEN38_V10_CONV_LIB'))


@lru_cache(None)
def _load(path):
    if __package__:
        from . import v8_conv, gdn_ascendc_27b
    else:
        import v8_conv, gdn_ascendc_27b
    if _DEFER_MID:
        from inspect import signature
        if '_return_state_view' not in signature(gdn_ascendc_27b.chunk_gated_delta_rule_27b_fast).parameters:
            raise RuntimeError('QWEN38_V10_MID_VIEW requires the v10 GDN overlay')
    solve64 = os.getenv('QWEN38_V11_SOLVE64_LIB')
    solve = os.getenv('QWEN38_V11_SOLVE_LIB')
    ho = os.getenv('QWEN38_V11_HO_LIB')
    if solve64 or solve or ho:
        # A missing DSO or incompatible v10 overlay must fail before conv0
        # updates live state. As for v10, never switch paths in a running graph.
        if os.getenv('QWEN38_V9_HALF') != '1':
            raise ValueError('v11 GDN libraries require QWEN38_V9_HALF=1')
        if solve64:
            gdn_ascendc_27b._v11_solve64(solve64)
        if solve:
            gdn_ascendc_27b._v11_solve(solve)
        if ho:
            gdn_ascendc_27b._v11_ho(ho)
    return v8_conv, v8_conv.load(path), gdn_ascendc_27b


class _Unsupported(Exception):
    pass


def prepare(layer, meta, mixed_qkv, b, a, *, mod=None):
    """Return one-use .first() and .second(), each yielding [T/2,12,128]."""
    return _prepare(layer, meta, mixed_qkv, b, a, mod, late=False)


def prepare_split(layer, meta, mixed_lo, b_lo, a_lo, *, mod=None):
    """Use whole-step meta but only the first half of projected QKV and BA.

    Requires an independent bitwise gate on the actual in_proj_ba weights.
    Call .first(), then .second(mixed_hi, b_hi, a_hi) in the same opaque op.
    None means ineligible; never fall back after first() has begun.
    """
    return _prepare(layer, meta, mixed_lo, b_lo, a_lo, mod, late=True)


def _prepare(layer, meta, mixed_qkv, b, a, mod, late):
    rows = mixed_qkv.shape[0] * (2 if late else 1)
    if rows not in (4096, 3584) or not os.getenv('QWEN38_V8_CONV_LIB'):
        return None
    if mod is None:
        from vllm_ascend._310p.attention import gdn_310 as mod
    try:
        return _Core(layer, meta, mixed_qkv, b, a, mod, rows)
    except _Unsupported:
        return None


class _Core:
    def __init__(self, layer, meta, x, b, a, mod, rows):
        import torch
        import torch_npu
        cv, fn, gdn = _load(os.environ['QWEN38_V8_CONV_LIB'])
        self.late = x.shape[0] != rows
        if (not cv.single_prefill(meta, rows)
                or torch.compiler.is_compiling() or torch.npu.is_current_stream_capturing()
                or layer.tp_size != 4 or not layer.activation or layer.conv1d.bias is not None
                or layer.conv1d.weight.shape != (2560, 1, 4)
                or any(t.shape != (x.shape[0], 12) or t.device != x.device for t in (b, a))
                or self.late and any(t.dtype != torch.float16 for t in (b, a))):
            raise _Unsupported('expected uncaptured B1 TP4 prefill and matching BA inputs')
        self.idx, self.initial = meta.non_spec_state_indices_tensor, meta.has_initial_state
        self.cu = meta.non_spec_query_start_loc
        self.conv, self.ssm = layer.kv_cache[:2]
        self.w = layer.conv1d.weight[:, 0, :].t().contiguous()
        self.packed = self.late and x.shape[1] == 4096 and os.getenv('QWEN38_V11_QKVZ_NZ') == '1'
        if (not cv.eligible(torch, torch_npu, x, self.w, self.conv, self.idx, self.initial, self.cu,
                            **({'packed': True} if self.packed else {}))
                or self.ssm.shape != (self.conv.shape[0], 12, 128, 128)
                or not self.ssm.is_contiguous() or self.ssm.device != x.device
                or self.ssm.dtype not in (torch.float16, torch.float32)):
            raise _Unsupported('incompatible v8 convolution or GDN state layout')
        self.layer, self.mod, self.gdn = layer, mod, gdn
        self.cv, self.fn, self.torch = cv, fn, torch
        self.x, self.b, self.a = x, b, a
        self.half = rows // 2
        self.phase = 0

    def _start(self):
        init = self.ssm[self.idx].contiguous()
        init.masked_fill_(~self.initial.view(-1, 1, 1, 1), 0)
        return init

    def _run(self, span, warm, init, cu=None, *, middle=False):
        if self.packed:
            if __package__:
                from . import v11_gdn_nz
            else:
                import v11_gdn_nz
            # Independent halves each have zero offset. Never issue an ND
            # slice of format-29 storage or pass the full QKVZ to v10.
            q, k, v = v11_gdn_nz.conv(self.torch, self.x, self.w, self.conv, self.idx, warm)
        elif _PACK:
            if __package__:
                from . import v10_conv
            else:
                import v10_conv
            q, k, v = v10_conv.qkv(self, self.x[span], warm)
        else:
            y = self.cv.launch(self.fn, self.x[span], self.w, self.conv, self.idx, warm)
            q, k, v = self.layer.rearrange_mixed_qkv(y)
        g, beta = self.mod.fused_gdn_gating_pytorch(
            self.layer.A_log, self.a[span], self.b[span], self.layer.dt_bias)
        # A single unpadded 4-D sequence requires no cu tensor. The existing
        # WY step cache key is (B=1, T=half, ptr=0, shape=()) on both halves
        # and all layers, and a miss constructs the map on host without D2H.
        out, last = self.gdn.chunk_gated_delta_rule_27b_fast(
            q=q, k=k, v=v, g=g, beta=beta, initial_state=init, output_final_state=True,
            cu_seqlens=cu, head_first=False, use_qk_l2norm_in_kernel=True,
            **({'_return_state_view': True} if middle and _DEFER_MID else {}))
        return out.squeeze(0), last

    def _finish(self, last):
        rows = self.ssm.view(self.ssm.shape[0], -1)
        rows.index_copy_(0, self.idx, last.to(self.ssm.dtype).view(-1, rows.shape[1]))
        self.mod.maybe_save_kv_layer_to_connector('', [])

    def first(self):
        if self.phase != 0:
            raise RuntimeError('GDN core already started')
        self.phase = -1  # Do not reuse if a launch fails after changing conv state.
        # v5 returns last in *initial_state.dtype*. HO keeps the running KV
        # matrix in FP32, so explicitly widen the initial state before HO0.
        out, self.mid = self._run(slice(0, self.half), self.initial, self._start().float(), middle=True)
        if self.mid.dtype != self.torch.float32:
            raise RuntimeError('GDN middle state must remain FP32')
        self.phase = 1
        return out

    def second(self, mixed_hi=None, b_hi=None, a_hi=None):
        if self.phase != 1:
            raise RuntimeError('call first() exactly once before second()')
        self.phase = 2
        span = slice(self.half, None)
        if self.late:
            import torch_npu
            if (any(t is None or t.shape != old.shape or t.device != old.device or t.dtype != old.dtype
                    for t, old in ((mixed_hi, self.x), (b_hi, self.b), (a_hi, self.a)))
                    or not self.cv.eligible(self.torch, torch_npu, mixed_hi, self.w, self.conv,
                                            self.idx, self.initial, self.cu,
                                            **({'packed': True} if self.packed else {}))):
                raise ValueError('invalid second-half QKV or BA inputs')
            self.x, self.b, self.a = mixed_hi, b_hi, a_hi
            span = slice(None)
        elif any(t is not None for t in (mixed_hi, b_hi, a_hi)):
            raise ValueError('late inputs require prepare_split()')
        # The three newest raw rows have already been written by conv0,
        # including when the original request started from a dirty cold slot.
        warm = self.torch.ones_like(self.initial)
        out, last = self._run(span, warm, self.mid)
        self._finish(last)
        return out

    def whole(self):
        """One unsplit v8 call on *independent* caches, for validation only."""
        if self.phase != 0 or self.late:
            raise RuntimeError('whole() requires fresh full inputs')
        self.phase = 2
        out, last = self._run(slice(None), self.initial, self._start(), self.cu)
        self._finish(last)
        return out
