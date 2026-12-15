# SPDX-License-Identifier: Apache-2.0
"""Optional TP4 GDN core overlap on top of v8 fullconvm.

In the isolated v8 usercustomize, replace the v8_pipeline_edges import and
install call with v9_pipeline. Keep v8_conv, v8_first_touch and the v8 env.
Set QWEN38_V9_PIPELINE=1 on all ranks and use a fresh compilation cache.
No split BA. No full-attention replacement. No inter-layer side channel.
"""
from __future__ import annotations

import logging
import os
import types

if __package__:
    from . import v8_pipeline_edges as edges
else:
    import v8_pipeline_edges as edges

logger = logging.getLogger(__name__)


def _fallback(original, inputs, route):
    # The saved v8 bound method never reads positions on a GDN layer. Reuse
    # it verbatim, including the original GDN core op, v5 MM and graph path.
    if len(inputs) == 5:
        h, residual = tuple(inputs[:4]), inputs[4]
    else:
        h = inputs[0]
        residual = inputs[1] if len(inputs) == 2 else None
    result, r = original(h, residual, None)
    if route == 'B':
        return result, r, r.new_empty((0,)), r.new_empty((0,)), r.new_empty((0,))
    out, next_r, fp16, qkvz = result
    return out, r, next_r, fp16, qkvz


def _inputs(layer, inputs, dense):
    gdn = layer.linear_attn
    if layer._edge_receiver:
        # D/C producer already ran input norm and both halves of QKVZ.
        _, r, x, qkvz, _ = inputs
    else:
        norm = layer.input_layernorm
        x, quant, r = dense.dense_add_rmsnorm_quant(
            inputs[0], inputs[1] if len(inputs) == 2 else None, norm.weight,
            float(norm.variance_epsilon), add_one=True, emit_fp16=True)
        qkvz, _ = gdn.in_proj_qkvz(quant)
    # One full, original FP16 projection before either half, never per-slice.
    ba, _ = gdn.in_proj_ba(x)
    b, a = gdn.split_ba(ba)
    mixed, z = qkvz.split((2560, 1536), dim=-1)
    return r, mixed, z.reshape(x.shape[0], 12, 128), b, a


def _run(torch, dense, lib, comm, side, layer, r, z, parts):
    ops = torch.ops.vllm
    mm = ops.qwen38_v5_mm
    gdn = layer.linear_attn
    route = layer._edge_route
    post = layer.post_attention_layernorm
    gate, down = layer.mlp.gate_up_proj, layer.mlp.down_proj
    weights = (post.weight, float(post.variance_epsilon), gate.weight, gate.weight_scale,
               down.weight, down.weight_scale)
    act = 0 if gdn.norm.activation == 'sigmoid' else 1
    if route == 'D':
        nw, iw, iscale, neps = layer._edge_next
        next_r, fp16 = torch.empty_like(r), torch.empty_like(r)

    def project(span):
        # v8 records ready0 after project(lo), then queues project(hi)
        # *before* waiting on ready0 on the SHM stream. Conv/WY/HO for hi
        # are now in this overlap window. Both halves use one compute stream.
        core = parts.first() if span.start == 0 else parts.second()
        return ops.qwen38_gdn_rmsnorm_gated_quant_matmul_310p(
            core, z[span], gdn.norm.weight, gdn.out_proj.weight,
            gdn.out_proj.weight_scale, float(gdn.norm.eps), act, 2)

    def next_input(out, residual, span):
        if route == 'B':
            return None
        q, xs = edges.norm_into(torch, dense, out, residual, nw, span, next_r, fp16, neps)
        return mm(q, iw, iscale, xs)

    out, post_r, qkvz = edges.schedule(torch, edges.pipe, lib, comm, side, mm, route,
                                      r, weights, project, next_input)
    if route == 'B':
        return out, post_r, r.new_empty((0,)), r.new_empty((0,)), r.new_empty((0,))
    return out, post_r, next_r, fp16, qkvz


def _attach(model, registry):
    import torch
    import torch_npu
    from vllm.distributed import get_tp_group
    from vllm.forward_context import get_forward_context
    from vllm.utils.torch_utils import direct_register_custom_op
    if __package__:
        from . import v9_halfstate
    else:
        import v9_halfstate

    layers = getattr(model, 'language_model', model).model.layers
    # Like the stock GDN custom op: bind the loaded layer by static prefix;
    # all tensor handoffs between layers remain explicit graph inputs/outputs.
    targets = {ly.linear_attn.prefix: (ly, ly.forward) for ly in layers
               if ly.layer_type == 'linear_attention'}
    if len(targets) != 48 or any(ly._edge_route not in ('B', 'D') for ly, _ in targets.values()):
        raise RuntimeError('v9 requires the complete v8 GDN overlay')
    dense = registry._import_peer_module('dense_attn_ascendc_27b')
    lib = registry._import_peer_module('runtime_27b_310p')._SHM_LIB
    comm = get_tp_group().device_communicator.shm_comm
    side = torch.npu.Stream()
    globals()['torch'] = torch
    seen = set()

    def op(inputs: list[torch.Tensor], prefix: str, route: str
           ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        layer, original = targets[prefix]
        rows = inputs[0].shape[0]
        if rows not in (4096, 3584) or torch.npu.is_current_stream_capturing():
            return _fallback(original, inputs, route)
        metadata = get_forward_context().attn_metadata
        meta = metadata.get(prefix) if isinstance(metadata, dict) else None
        if not edges.pipe.eligible(rows, 2, meta) or getattr(meta, 'num_spec_decodes', 0):
            return _fallback(original, inputs, route)
        r, mixed, z, b, a = _inputs(layer, inputs, dense)
        if (r.dtype != torch.float16 or not r.is_contiguous()
                or torch_npu.get_npu_format(r) not in (0, 2)):
            raise RuntimeError('v9 requires ND FP16 residual')
        parts = v9_halfstate.prepare(layer.linear_attn, meta, mixed, b, a)
        if parts is None:
            if 'miss' not in seen:
                seen.add('miss')
                logger.warning('[V9-PIPE] halfstate rejected %s rows=%d', prefix, rows)
            return _fallback(original, inputs, route)
        # No fallback once the first half starts modifying live state.
        result = _run(torch, dense, lib, comm, side, layer, r, z, parts)
        if (rows, route) not in seen:
            seen.add((rows, route))
            logger.warning('[V9-PIPE] hit route=%s rows=%d', route, rows)
        return result

    def fake(inputs, prefix, route):
        h = inputs[0]
        out = torch.empty_like(h), torch.empty_like(h)
        if route == 'B':
            return (*out, h.new_empty((0,)), h.new_empty((0,)), h.new_empty((0,)))
        return (*out, torch.empty_like(h), torch.empty_like(h), h.new_empty((h.shape[0], 4096)))

    direct_register_custom_op(op_name='qwen38_v9_pipeline', op_func=op,
                              mutates_args=[], fake_impl=fake)

    def forward(self, hidden_states, residual, positions, **kwargs):
        if self._edge_receiver:
            h, next_r, fp16, qkvz = hidden_states
            inputs = [h, next_r, fp16, qkvz, residual]
        elif residual is None:
            inputs = [hidden_states]
        else:
            inputs = [hidden_states, residual]
        out, post_r, r, x, q = torch.ops.vllm.qwen38_v9_pipeline(
            inputs, self.linear_attn.prefix, self._edge_route)
        if self._edge_route == 'B':
            return out, post_r
        return (out, r, x, q), post_r

    for layer, _ in targets.values():
        layer.forward = types.MethodType(forward, layer)
    logger.warning('[V9-PIPE] armed 48 GDN layers; full BA, split core')


def install():
    mode = os.getenv('QWEN38_V9_PIPELINE', '0')
    if mode == '0':
        return edges.install()
    if mode != '1' or os.getenv('QWEN38_V8_EDGES') != 'D' or os.getenv('QWEN38_V8_CONV') != '1':
        raise ValueError('v9 pipeline needs V8_EDGES=D and V8_CONV=1')
    orig = edges._attach
    if not getattr(orig, '_v9_pipeline', False):
        def attach(model, registry, mode):
            orig(model, registry, mode)
            _attach(model, registry)

        attach._v9_pipeline = True
        edges._attach = attach
    return edges.install()
