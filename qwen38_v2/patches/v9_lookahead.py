# SPDX-License-Identifier: Apache-2.0
"""Optional D,D,B GDN groups on top of v9_pipeline. No cross-step tensor stash.

Enable only after the TP4 BA bitwise gate and the late-input halfstate gate.
Replace v9_pipeline.install() with v9_lookahead.install() in usercustomize,
keep QWEN38_V9_PIPELINE=1 and add QWEN38_V9_LOOKAHEAD=1 on every rank.
This requires the same static TP4, no-SP DFlash2 v8 overlay and fresh cache.
QWEN38_V10_SPLIT_Z=1 additionally skips QKVZ concatenation on staged D edges.
"""
from __future__ import annotations

import logging
import os
import types

if __package__:
    from . import v9_pipeline as v9
else:
    import v9_pipeline as v9

logger = logging.getLogger(__name__)


def _legacy(methods, inputs):
    """Run only the still untouched suffix on its saved v9 bound methods."""
    if len(inputs) == 5:
        h, r = tuple(inputs[:4]), inputs[4]
    else:
        h, r = inputs[0], inputs[1] if len(inputs) > 1 else None
    result = []
    for method in methods:
        h, r = method(h, r, None)
        result.extend((h[0] if isinstance(h, tuple) else h, r))
    return tuple(result)


class _Pending:
    """One adjacent layer, owned solely by one eager group invocation."""

    def __init__(self, gdn, meta, prepare_split):
        self.gdn, self.meta, self.prepare_split = gdn, meta, prepare_split
        self.parts = None

    def stage(self, span, fp16, qkvz):
        if span.start and self.parts is None:
            return  # First-half preflight declined: old v9 will run a full BA.
        # Same unquantized K=5120 projection and split_ba as the model. Only
        # the M dimension is halved, just as in the real-weight BA gate.
        ba, _ = self.gdn.in_proj_ba(fp16[span])
        b, a = self.gdn.split_ba(ba)
        mixed = qkvz[:, :2560]
        if span.start == 0:
            self.parts = self.prepare_split(self.gdn, self.meta, mixed, b, a)
            if self.parts is not None:
                self.core0 = self.parts.first()
        else:
            self.hi = mixed, b, a

    def first(self):
        return self.core0

    def second(self):
        return self.parts.second(*self.hi)


class _SplitZ:
    """Two local [half,12,128] views, consumed by the same z[span] API as v9."""

    def __init__(self, halves, rows):
        self.half = rows // 2
        # Each view keeps its QKVZ storage alive even when second() replaces
        # the low mixed-QKV input. No copy, no device read, same 4096 stride.
        self.lo, self.hi = (t[:, 2560:].view(self.half, 12, 128) for t in halves)

    def __getitem__(self, span):
        if span == slice(0, self.half):
            return self.lo
        if span == slice(self.half, 2 * self.half):
            return self.hi
        raise ValueError('expected exactly one v9 GDN half')


def _advance(torch, dense, lib, comm, side, layer, r, z, parts, pending, split_z):
    """Advance one D layer. Its first output AR overlaps GDN1 as in v9.

    v8's last AR waits on the *prior* down1 event, so the successor's
    GDN0 enqueued by next_input(lo) can run concurrently on main.
    """
    ops = torch.ops.vllm
    mm = ops.qwen38_v5_mm
    gdn = layer.linear_attn
    act = 0 if gdn.norm.activation == 'sigmoid' else 1
    post = layer.post_attention_layernorm
    gate, down = layer.mlp.gate_up_proj, layer.mlp.down_proj
    weights = (post.weight, float(post.variance_epsilon), gate.weight, gate.weight_scale,
               down.weight, down.weight_scale)
    nw, iw, iscale, neps = layer._edge_next
    next_r, fp16 = torch.empty_like(r), torch.empty_like(r)

    def project(span):
        core = parts.first() if span.start == 0 else parts.second()
        return ops.qwen38_gdn_rmsnorm_gated_quant_matmul_310p(
            core, z[span], gdn.norm.weight, gdn.out_proj.weight,
            gdn.out_proj.weight_scale, float(gdn.norm.eps), act, 2)

    def next_input(out, residual, span):
        q, xs = v9.edges.norm_into(torch, dense, out, residual, nw, span, next_r, fp16, neps)
        qkvz = mm(q, iw, iscale, xs)
        pending.stage(span, fp16, qkvz)
        return qkvz

    opts = {'return_qkvz_halves': True} if split_z else {}
    out, post_r, qkvz = v9.edges.schedule(torch, v9.edges.pipe, lib, comm, side, mm,
                                          'D', r, weights, project, next_input, **opts)
    if split_z and pending.parts is None:
        # The original suffix consumes a full QKVZ, not the split-z adapter.
        qkvz = torch.cat(qkvz, dim=0)
    return out, next_r, fp16, qkvz, post_r


def _group(torch, npu, dense, lib, comm, side, half, layers, methods, inputs, metadata, split_z=False):
    rows = inputs[0].shape[0]
    metas = [metadata.get(ly.linear_attn.prefix) for ly in layers]
    if not all(v9.edges.pipe.eligible(rows, 2, meta) and not getattr(meta, 'num_spec_decodes', 0)
               for meta in metas):
        return _legacy(methods, inputs), 0
    r, mixed, z, b, a = v9._inputs(layers[0], inputs, dense)
    if (r.dtype != torch.float16 or not r.is_contiguous() or npu.get_npu_format(r) not in (0, 2)):
        raise RuntimeError('v9 lookahead requires an ND FP16 residual')
    parts = half.prepare(layers[0].linear_attn, metas[0], mixed, b, a)
    if parts is None:
        return _legacy(methods, inputs), 0
    result = []
    for i in (0, 1):
        future = _Pending(layers[i + 1].linear_attn, metas[i + 1], half.prepare_split)
        carrier = _advance(torch, dense, lib, comm, side, layers[i], r, z, parts, future, split_z)
        out, r, _, qkvz, post_r = carrier
        result.extend((out, post_r))
        if future.parts is None:
            # Only prepare_split may decline. No catch/replay after first().
            return tuple(result) + _legacy(methods[i + 1:], carrier), i
        parts = future
        z = _SplitZ(qkvz, rows) if split_z else qkvz[:, 2560:].reshape(rows, 12, 128)
    last = v9._run(torch, dense, lib, comm, side, layers[2], r, z, parts)
    return tuple(result) + last[:2], 2


def _attach(model, registry, split_z=False):
    import torch
    import torch_npu
    from vllm.distributed import get_tp_group
    from vllm.forward_context import get_forward_context
    from vllm.utils.torch_utils import direct_register_custom_op
    if __package__:
        from . import v9_halfstate as half
    else:
        import v9_halfstate as half

    if not callable(getattr(half, 'prepare_split', None)):
        raise RuntimeError('need v9_halfstate with late BA support')
    layers = list(getattr(model, 'language_model', model).model.layers)
    groups = {}
    for i in range(0, 64, 4):
        triple = layers[i:i + 3]
        if ([ly._edge_route for ly in triple] != ['D', 'D', 'B']
                or layers[i + 3].layer_type != 'full_attention'):
            raise RuntimeError(f'unexpected GDN group at {i}')
        groups[triple[0].linear_attn.prefix] = triple, [ly.forward for ly in triple]
    if len(groups) != 16:
        raise RuntimeError('v9 lookahead requires 16 distinct groups')
    globals()['torch'] = torch
    dense = registry._import_peer_module('dense_attn_ascendc_27b')
    lib = registry._import_peer_module('runtime_27b_310p')._SHM_LIB
    comm = get_tp_group().device_communicator.shm_comm
    side = torch.npu.Stream()
    seen = set()

    def op(inputs: list[torch.Tensor], prefix: str
           ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        triple, methods = groups[prefix]
        rows = inputs[0].shape[0]
        if rows not in (4096, 3584) or torch.npu.is_current_stream_capturing():
            return _legacy(methods, inputs)
        metadata = get_forward_context().attn_metadata
        if not isinstance(metadata, dict):
            return _legacy(methods, inputs)
        result, n = _group(torch, torch_npu, dense, lib, comm, side, half,
                           triple, methods, inputs, metadata, split_z)
        if (rows, n) not in seen:
            seen.add((rows, n))
            logger.warning('[V9-AHEAD] rows=%d staged=%d/2 split_z=%d', rows, n, int(split_z and n > 0))
        return result

    def fake(inputs, prefix):
        return tuple(torch.empty_like(inputs[0]) for _ in range(6))

    direct_register_custom_op(op_name='qwen38_v9_lookahead', op_func=op,
                              mutates_args=[], fake_impl=fake)

    def begin(self, hidden_states, residual, positions, **kwargs):
        if self._edge_receiver:
            h, next_r, fp16, qkvz = hidden_states
            inputs = [h, next_r, fp16, qkvz, residual]
        else:
            inputs = [hidden_states] if residual is None else [hidden_states, residual]
        h0, r0, h1, r1, h2, r2 = torch.ops.vllm.qwen38_v9_lookahead(
            inputs, self.linear_attn.prefix)
        # v8's Eagle/DFlash2 tap takes the first tuple member and the real
        # residual at each of the three original layer indices, never a proxy.
        return (h0, h1, r1, h2, r2), r0

    def middle(self, hidden_states, residual, positions, **kwargs):
        _, h1, r1, h2, r2 = hidden_states
        return (h1, h2, r2), r1

    def end(self, hidden_states, residual, positions, **kwargs):
        _, h2, r2 = hidden_states
        return h2, r2

    for triple, _ in groups.values():
        for layer, forward in zip(triple, (begin, middle, end)):
            layer.forward = types.MethodType(forward, layer)
    logger.warning('[V9-AHEAD] armed 16 groups, 32 late BA boundaries')


def install():
    mode = os.getenv('QWEN38_V9_LOOKAHEAD', '0')
    split_z = os.getenv('QWEN38_V10_SPLIT_Z', '0')
    if split_z not in ('0', '1') or (split_z == '1' and mode != '1'):
        raise ValueError('QWEN38_V10_SPLIT_Z=1 requires QWEN38_V9_LOOKAHEAD=1')
    if mode == '0':
        return v9.install()
    if mode != '1' or os.getenv('QWEN38_V9_PIPELINE') != '1':
        raise ValueError('QWEN38_V9_LOOKAHEAD=1 requires QWEN38_V9_PIPELINE=1')
    orig = v9._attach
    if not getattr(orig, '_v9_lookahead', False):
        def attach(model, registry):
            orig(model, registry)
            _attach(model, registry, split_z == '1')

        attach._v9_lookahead = True
        v9._attach = attach
    return v9.install()
