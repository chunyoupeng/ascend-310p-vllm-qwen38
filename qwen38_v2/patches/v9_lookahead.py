# SPDX-License-Identifier: Apache-2.0
"""Optional D,D,B GDN groups on top of v9_pipeline. No cross-step tensor stash.

Enable only after the TP4 BA bitwise gate and the late-input halfstate gate.
Replace v9_pipeline.install() with v9_lookahead.install() in usercustomize,
keep QWEN38_V9_PIPELINE=1 and add QWEN38_V9_LOOKAHEAD=1 on every rank.
This requires the same static TP4, no-SP DFlash2 v8 overlay and fresh cache.
QWEN38_V10_SPLIT_Z=1 additionally skips QKVZ concatenation on staged D edges.
Alternatively, QWEN38_V11_QKVZ_VIEWS=1 with both flags above OFF reuses the
opaque group only to carry QKVZ views, with the original whole FP16 BA and
no cross-layer lookahead. With fused BA + packed QKVZ only, enabling
V9_LOOKAHEAD on top of QKVZ_VIEWS stages the next first half directly
from the completed low BA stripe, never from uninitialized high rows.
"""
from __future__ import annotations

import logging
import os
import types

if __package__:
    from . import v9_pipeline as v9
    from . import v11_dense as _v11_dense
else:
    import v9_pipeline as v9
    import v11_dense as _v11_dense

logger = logging.getLogger(__name__)
_QKVZ_NZ = os.getenv('QWEN38_V11_QKVZ_NZ') == '1'
_FUSED_BA = os.getenv('QWEN38_V11_BA') == '1'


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


class _WholeBA(_Pending):
    """v11: hold each QKVZ separately but never split BA or start GDN early."""

    def stage(self, span, fp16, qkvz):
        if span.start == 0:
            self.lo = qkvz if _QKVZ_NZ else qkvz[:, :2560]
            return
        # Both norm launches are now ordered on the same stream. Normally
        # use v9's whole-M FP16 projection. The optional fused BA launch
        # already wrote both halves into one [M,32] FP16 carrier instead.
        if _FUSED_BA:
            ba = fp16[:, :24].contiguous()
        else:
            ba, _ = self.gdn.in_proj_ba(fp16)
        b, a = self.gdn.split_ba(ba)
        lo = slice(0, span.start)
        self.parts = self.prepare_split(self.gdn, self.meta, self.lo, b[lo], a[lo])
        if self.parts is not None:
            self.hi = (qkvz if _QKVZ_NZ else qkvz[:, :2560]), b[span], a[span]
            self.core0 = self.parts.first()


class _FusedAhead(_Pending):
    """One-use local projection staged before the previous layer's last AR."""

    def stage(self, span, fp16, qkvz):
        # Only this stripe is initialized. Slice first and materialize just
        # the 24 live columns to preserve v11-B's exact split_ba contract.
        b, a = self.gdn.split_ba(fp16[span, :24].contiguous())
        if span.start:
            self.hi = qkvz, b, a
            return
        self.parts = self.prepare_split(self.gdn, self.meta, qkvz, b, a)
        if self.parts is None:
            raise RuntimeError('fused BA lookahead preflight declined')
        core = self.parts.first()
        # Same stream, original group lifetime. The schedule still records
        # ready0 after binding high inputs. Never perform a second y0 MM.
        import torch
        import v11_dense
        g = self.gdn
        act = 0 if g.norm.activation == 'sigmoid' else 1
        self.project0 = v11_dense.gdn_out(torch, core, qkvz, g.norm.weight,
                                         g.out_proj.weight, g.out_proj.weight_scale,
                                         float(g.norm.eps), act)

    def first(self):
        raise RuntimeError('first projection already staged; need matching v9_pipeline')


class _SplitZ:
    """Two local [half,12,128] views, consumed by the same z[span] API as v9."""

    def __init__(self, halves, rows):
        self.rows = rows
        self.half, self.hi_rows = _v11_dense.split_half_rows(rows)
        # Each view keeps its QKVZ storage alive even when second() replaces
        # the low mixed-QKV input. No copy, no device read, same 4096 stride.
        if _QKVZ_NZ:
            self.lo, self.hi = halves  # quant() reads Z starting at physical slab 160
        else:
            self.lo = halves[0][:, 2560:].view(self.half, 12, 128)
            self.hi = halves[1][:, 2560:].view(self.hi_rows, 12, 128)

    def __getitem__(self, span):
        if span == slice(0, self.half):
            return self.lo
        if span == slice(self.half, self.rows):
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
    next_r = torch.empty_like(r)
    fp16 = r.new_empty((r.shape[0], 32)) if _FUSED_BA else torch.empty_like(r)

    def project(span):
        if span.start == 0 and getattr(parts, 'project0', None) is not None:
            return parts.project0
        core = parts.first() if span.start == 0 else parts.second()
        if os.getenv('QWEN38_V11_DENSE_NZ_AR') == '1':
            import v11_dense
            return v11_dense.gdn_out(torch, core, z[span], gdn.norm.weight, gdn.out_proj.weight,
                                     gdn.out_proj.weight_scale, float(gdn.norm.eps), act)
        return ops.qwen38_gdn_rmsnorm_gated_quant_matmul_310p(
            core, z[span], gdn.norm.weight, gdn.out_proj.weight,
            gdn.out_proj.weight_scale, float(gdn.norm.eps), act, 2)

    def next_input(out, residual, span):
        span_m = span.stop - span.start
        if _FUSED_BA:
            try:
                from . import v11_dense
            except ImportError:
                import v11_dense
            q, xs = v11_dense.ba_norm_into(torch, out[span], residual[span], nw, next_r[span],
                                           fp16[span], neps, pending.gdn.in_proj_ba.weight)
        else:
            q, xs = v9.edges.norm_into(torch, dense, out, residual, nw, span, next_r, fp16, neps)
        if _QKVZ_NZ:
            try:
                from . import v11_dense
            except ImportError:
                import v11_dense
            qkvz = v11_dense.qbm(torch, q, iw, iscale, xs)
        else:
            qkvz = mm(q, iw, iscale, xs)
            if qkvz.shape[0] != span_m:
                qkvz = qkvz[:span_m]
        pending.stage(span, fp16, qkvz)
        return qkvz

    opts = {'return_qkvz_halves': True} if split_z else {}
    out, post_r, qkvz = v9.edges.schedule(torch, v9.edges.pipe, lib, comm, side, mm,
                                          'D', r, weights, project, next_input,
                                          residual_dense=v9.edges.residual_target(dense), **opts)
    if _FUSED_BA and pending.parts is None:
        # There is no full normalized FP16 carrier for the old fallback.
        # Never replay a D layer after a live cache update.
        raise RuntimeError('fused BA successor rejected its split inputs')
    if split_z and pending.parts is None:
        # The original suffix consumes a full QKVZ, not the split-z adapter.
        if _QKVZ_NZ:
            import torch_npu
            lo_n, hi_n = _v11_dense.split_half_rows(r.shape[0])
            qkvz = tuple(torch_npu.npu_format_cast(t, 2)[:n] for t, n in zip(qkvz, (lo_n, hi_n)))
        qkvz = torch.cat(qkvz, dim=0)
    return out, next_r, fp16, qkvz, post_r


def _group(torch, npu, dense, lib, comm, side, half, layers, methods, inputs, metadata,
           split_z=False, whole_ba=False, full=None):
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
        factory = _WholeBA if whole_ba else (_FusedAhead if _FUSED_BA else _Pending)
        future = factory(layers[i + 1].linear_attn, metas[i + 1], half.prepare_split)
        carrier = _advance(torch, dense, lib, comm, side, layers[i], r, z, parts, future, split_z)
        out, r, _, qkvz, post_r = carrier
        result.extend((out, post_r))
        if future.parts is None:
            # Only prepare_split may decline. No catch/replay after first().
            return tuple(result) + _legacy(methods[i + 1:], carrier), i
        parts = future
        z = _SplitZ(qkvz, rows) if split_z else qkvz[:, 2560:].reshape(rows, 12, 128)
    last = v9._run(torch, dense, lib, comm, side, layers[2], r, z, parts, full=full)
    return tuple(result) + (last[:2] if full is None else last), 2


def _attach(model, registry, split_z=False, whole_ba=False):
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
    overlap = os.getenv('QWEN38_V11_B_FULL_OVERLAP') == '1'
    if overlap:
        if __package__:
            from . import v11_b_full
        else:
            import v11_b_full
    groups, fulls = {}, {}
    for i in range(0, 64, 4):
        triple = layers[i:i + 3]
        if ([ly._edge_route for ly in triple] != ['D', 'D', 'B']
                or layers[i + 3].layer_type != 'full_attention'):
            raise RuntimeError(f'unexpected GDN group at {i}')
        groups[triple[0].linear_attn.prefix] = triple, [ly.forward for ly in triple]
        if overlap:
            v11_b_full.check(torch, layers[i + 3])
            fulls[triple[0].linear_attn.prefix] = layers[i + 3]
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
        if not (512 <= rows <= 4096) or torch.npu.is_current_stream_capturing():
            return _legacy(methods, inputs)
        metadata = get_forward_context().attn_metadata
        if not isinstance(metadata, dict):
            return _legacy(methods, inputs)
        result, n = _group(torch, torch_npu, dense, lib, comm, side, half,
                           triple, methods, inputs, metadata, split_z, whole_ba, full=fulls.get(prefix))
        if (rows, n) not in seen:
            seen.add((rows, n))
            logger.warning('[V9-AHEAD] rows=%d staged=%d/2 split_z=%d', rows, n, int(split_z and n > 0))
        return result

    def fake(inputs, prefix):
        return tuple(torch.empty_like(inputs[0]) for _ in range(6))

    if overlap:
        # Fixed eight-tensor schema including the original six tap outputs.
        # Graph/decode and rejected preflights perform the original *whole*
        # input norm + QKV once, after the untouched B output is available.
        def op_full(inputs: list[torch.Tensor], prefix: str
                    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
                               torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            values = op(inputs, prefix)
            return v11_b_full.complete(values, dense, fulls[prefix])

        def fake_full(inputs, prefix):
            h = inputs[0]
            return (*fake(inputs, prefix), torch.empty_like(h), h.new_empty((h.shape[0], 3584)))

        direct_register_custom_op(op_name='qwen38_v11_b_full', op_func=op_full,
                                  mutates_args=[], fake_impl=fake_full)
        logger.warning('[V11-B-FULL] armed 16 grouped boundaries')
    else:
        direct_register_custom_op(op_name='qwen38_v9_lookahead', op_func=op,
                                  mutates_args=[], fake_impl=fake)

    def begin(self, hidden_states, residual, positions, **kwargs):
        if self._edge_receiver:
            h, next_r, fp16, qkvz = hidden_states
            inputs = [h, next_r, fp16, qkvz, residual]
        else:
            inputs = [hidden_states] if residual is None else [hidden_states, residual]
        if overlap:
            h0, r0, h1, r1, h2, r2, next_r, qkv = torch.ops.vllm.qwen38_v11_b_full(
                inputs, self.linear_attn.prefix)
            return (h0, h1, r1, h2, r2, next_r, qkv), r0
        h0, r0, h1, r1, h2, r2 = torch.ops.vllm.qwen38_v9_lookahead(
            inputs, self.linear_attn.prefix)
        # v8's Eagle/DFlash2 tap takes the first tuple member and the real
        # residual at each of the three original layer indices, never a proxy.
        return (h0, h1, r1, h2, r2), r0

    def middle(self, hidden_states, residual, positions, **kwargs):
        if overlap:
            _, h1, r1, h2, r2, next_r, qkv = hidden_states
            return (h1, h2, r2, next_r, qkv), r1
        _, h1, r1, h2, r2 = hidden_states
        return (h1, h2, r2), r1

    def end(self, hidden_states, residual, positions, **kwargs):
        if overlap:
            _, h2, r2, next_r, qkv = hidden_states
            return (h2, next_r, qkv), r2
        _, h2, r2 = hidden_states
        return h2, r2

    for triple, _ in groups.values():
        for layer, forward in zip(triple, (begin, middle, end)):
            layer.forward = types.MethodType(forward, layer)
    logger.warning('[V9-AHEAD] armed 16 groups, 32 boundaries whole_ba=%d', int(whole_ba))


def install():
    mode = os.getenv('QWEN38_V9_LOOKAHEAD', '0')
    split_z = os.getenv('QWEN38_V10_SPLIT_Z', '0')
    if split_z not in ('0', '1') or (split_z == '1' and mode != '1'):
        raise ValueError('QWEN38_V10_SPLIT_Z=1 requires QWEN38_V9_LOOKAHEAD=1')
    whole = os.getenv('QWEN38_V11_QKVZ_VIEWS', '0')
    fused_ahead = mode == whole == '1' and _FUSED_BA and _QKVZ_NZ and split_z == '0'
    if whole not in ('0', '1') or (whole == '1' and mode != '0' and not fused_ahead):
        raise ValueError('QKVZ_VIEWS + LOOKAHEAD requires fused BA, QKVZ_NZ, V10_SPLIT_Z=0')
    if _FUSED_BA and os.getenv('QWEN38_V11_DENSE_NZ_DOWN') == '1':
        raise ValueError('fused BA requires an ND down projection')
    if _FUSED_BA and (whole != '1' or os.getenv('QWEN38_V11_DENSE') != '1'):
        raise ValueError('v11 BA requires QKVZ_VIEWS=1 and DENSE=1')
    if _QKVZ_NZ:
        if whole != '1' or not all(os.getenv('QWEN38_V11_' + flag) == '1' for flag in
                                   ('DENSE', 'GDN_NZ', 'DENSE_NZ_AR')):
            raise ValueError('QKVZ_NZ requires QKVZ_VIEWS, DENSE, GDN_NZ and DENSE_NZ_AR')
        for suffix in ('CONV_NZ_LIB', 'GDN_NORM_LIB'):
            if not os.path.isabs(os.getenv('QWEN38_V11_' + suffix, '')):
                raise ValueError(f'QKVZ_NZ requires absolute {suffix}')
    if mode == whole == '0':
        if os.getenv('QWEN38_V11_B_FULL_OVERLAP') == '1':
            raise ValueError('B_FULL_OVERLAP requires grouped QKVZ_VIEWS or LOOKAHEAD')
        return v9.install()
    if mode not in ('0', '1') or os.getenv('QWEN38_V9_PIPELINE') != '1':
        raise ValueError('QWEN38_V9_LOOKAHEAD=1 requires QWEN38_V9_PIPELINE=1')
    orig = v9._attach
    if not getattr(orig, '_v9_lookahead', False):
        def attach(model, registry):
            orig(model, registry)
            _attach(model, registry, split_z == '1' or whole == '1', whole == '1' and not fused_ahead)
            if fused_ahead:
                logger.warning('[V11-AHEAD] fused BA, projected first halves on 32 D edges')

        attach._v9_lookahead = True
        v9._attach = attach
    return v9.install()
