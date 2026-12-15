# SPDX-License-Identifier: Apache-2.0
"""Optional extension of v8_pipeline.py. Only for TP4 P2 with all 64 layers.

Use ``import v8_pipeline_edges; v8_pipeline_edges.install()`` instead of the
v8_pipeline hook. Set QWEN38_V8_EDGES=D (both boundaries), B (GDN output
only) or 0 (unchanged v8). Rebuild both Q8 graphs in an isolated cache.
"""
from __future__ import annotations

import logging
import os
import types

if __package__:
    from . import v8_pipeline as pipe
else:
    import v8_pipeline as pipe

logger = logging.getLogger(__name__)


def schedule(torch, pipe, lib, comm, side, mm, mode, residual, weights, project, next_input,
             *, return_qkvz_halves=False):
    """Eager P2 variant. The callbacks operate on complete contiguous row spans."""
    rows = residual.shape[0]
    if mode not in ('A', 'E', 'B', 'C', 'D') or rows not in (4096, 3584):
        raise ValueError('unsupported schedule or rows')
    whole, lo, hi = slice(0, rows), slice(0, rows // 2), slice(rows // 2, rows)
    if mode == 'A':
        out, r = pipe.run(torch, lib, comm, side, mm, project(whole), residual, weights, 2)
        return out, r, next_input(out, r, whole)

    main = torch.npu.current_stream()
    reduced = torch.empty_like(residual)
    out = torch.empty_like(residual)

    def record():
        event = torch.npu.Event()
        event.record(main)
        return event

    def ar(dest, source, event):
        with torch.npu.stream(side):
            if event is not None:
                side.wait_event(event)
            pipe.reduce_into(lib, comm, dest, source)

    if mode in ('B', 'D'):
        # The initial wait includes all previous collectives and earlier uses
        # of main-stream allocations. No side-stream tensor allocation.
        y0 = project(lo)
        ready0 = record()
        y1 = project(hi)
        ready1 = record()
        ar(reduced[lo], y0, ready0)
    else:
        y = project(whole)
        pipe.reduce_into(lib, comm, reduced[lo], y[lo])
        y1, ready1 = y[hi], None

    down0, r0 = pipe.mlp(torch, mm, reduced[lo], residual[lo], weights)
    done0 = record()
    ar(reduced[hi], y1, ready1)
    down1, r1 = pipe.mlp(torch, mm, reduced[hi], residual[hi], weights)
    done1 = record()
    r = torch.cat((r0, r1), dim=0)
    ar(out[lo], down0, done0)
    if mode in ('C', 'D'):
        qkvz0 = next_input(out, r, lo)
    ar(out[hi], down1, done1)
    if mode in ('C', 'D'):
        halves = qkvz0, next_input(out, r, hi)
        qkvz = halves if mode == 'D' and return_qkvz_halves else torch.cat(halves, dim=0)
    else:
        qkvz = next_input(out, r, whole)
    return out, r, qkvz


def norm_into(torch, dense, out, r, weight, span, next_r, fp16, eps=1.e-6):
    # Same v5 launch as dense_attn_ascendc_27b._op_add_rmsnorm_fp16_quant:
    # auto ND (rows>64), stride 1 scales, 16-aligned T. Write both FP16
    # tensors at their final offsets, avoiding two additional 40 MiB cats.
    rows = span.stop - span.start
    q = torch.empty((rows, 5120), dtype=torch.int8, device=out.device)
    s = torch.empty(rows, dtype=torch.float32, device=out.device)
    rc = dense._DENSE_ATTN_LIB.launch_dense_add_rmsnorm_quant_fp16(
        torch.npu.current_stream().npu_stream, out[span].data_ptr(), r[span].data_ptr(),
        weight.data_ptr(), next_r[span].data_ptr(), fp16[span].data_ptr(),
        q.data_ptr(), s.data_ptr(), rows, 5120, eps, 1, 1, 1, 1, 0, 1)
    if rc:
        raise RuntimeError(f'next input norm failed: {rc}')
    return q, s


def _routes(backbone, mode, torch):
    layers = list(backbone.layers)
    if (len(layers) != 64 or backbone.start_layer != 0 or backbone.end_layer != 64
            or backbone.use_sequence_parallel):
        raise RuntimeError('v8 edges require one complete 64-layer backbone without SP')
    linear = [layer.layer_type == 'linear_attention' for layer in layers]
    if linear != [True, True, True, False] * 16:
        raise RuntimeError('unexpected GDN/full layer sequence')
    routes = []
    for i, layer in enumerate(layers):
        src = linear[i]
        dst = mode == 'D' and i + 1 < len(layers) and linear[i + 1]
        routes.append(('D' if dst else 'B') if src else ('C' if dst else ''))
        if src:
            gdn = layer.linear_attn
            q = gdn.in_proj_qkvz
            if (gdn.gqa_interleaved_layout or gdn._fused_gdn_gated_rms_norm is not None
                    or getattr(q, 'bias', None) is not None or q.weight.shape != (5120, 4096)
                    or q.weight.dtype != torch.int8 or q.weight_scale.shape != (4096,)
                    or q.weight_scale.dtype != torch.float32 or gdn.out_proj.reduce_results):
                raise RuntimeError(f'v8 edges: incompatible v5 GDN at layer {i}')
    return routes


def _extract_pair(self, core_attn_out, z):
    # v0.34 Qwen3.5 forward_cuda ends by returning _output_projection(...).
    return core_attn_out, z


def _already_projected(self, qkvz):
    # Only for receivers. Their producer executed the same W8A8 MM explicitly.
    return qkvz, None


def _attach(model, registry, mode):
    import torch
    import torch_npu
    from vllm.distributed import get_tp_group
    from vllm.forward_context import get_forward_context
    from vllm.utils.torch_utils import direct_register_custom_op

    backbone = getattr(model, 'language_model', model).model
    routes = _routes(backbone, mode, torch)
    split_out = os.getenv('QWEN38_V10_ATTN_OUT') == '1'
    layers = list(backbone.layers)
    prefix0 = layers[0].linear_attn.prefix
    dense = registry._import_peer_module('dense_attn_ascendc_27b')
    lib = registry._import_peer_module('runtime_27b_310p')._SHM_LIB
    comm = get_tp_group().device_communicator.shm_comm
    side = torch.npu.Stream()
    seen = set()
    globals()['torch'] = torch

    def op(src: torch.Tensor, r: torch.Tensor, tensors: list[torch.Tensor], route: str,
           prefix: str, eps: float, geps: float, act: int, neps: float
           ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ops = torch.ops.vllm
        mm = ops.qwen38_v5_mm
        post, gate, gs, down, ds = tensors[:5]
        rows = r.shape[0]
        if route != 'C':
            z, gn, ow, oscale = tensors[5:9]
        if route != 'B':
            nw, iw, iscale = tensors[-3:]

        def project(span):
            if route == 'C':
                if not split_out:
                    return src
                attn_gate, weight, scale = tensors[5:8]
                x = dense.full_attn_out_gate_quant(src[span], attn_gate[span])
                return mm(x.data, weight, scale, x.scale)
            return ops.qwen38_gdn_rmsnorm_gated_quant_matmul_310p(
                src[span], z[span], gn, ow, oscale, geps, act, 2)

        eligible = False
        if rows in (4096, 3584) and not torch.npu.is_current_stream_capturing():
            meta = get_forward_context().attn_metadata
            eligible = isinstance(meta, dict) and pipe.eligible(rows, 2, meta.get(prefix or prefix0))
        if eligible:
            if (r.dtype != torch.float16 or src.dtype != torch.float16 or not r.is_contiguous()
                    or torch_npu.get_npu_format(r) not in (0, 2)
                    or torch_npu.get_npu_format(src) not in (0, 2)):
                raise RuntimeError('v8 edges require ND FP16 activations')
            if route != 'B':
                next_r, fp16 = torch.empty_like(r), torch.empty_like(r)

            def next_input(out, residual, span):
                if route == 'B':
                    return None
                q, xs = norm_into(torch, dense, out, residual, nw, span, next_r, fp16, neps)
                return mm(q, iw, iscale, xs)

            weights = post, eps, gate, gs, down, ds
            plan = route
            if route == 'C' and split_out:
                # PA and its cache write have already run exactly once. Split
                # only the independent rows of the original gate + local MM.
                if any(t.shape != (rows, 1536) or t.dtype != torch.float16
                       or not t.is_contiguous() or torch_npu.get_npu_format(t) not in (0, 2)
                       for t in (src, tensors[5])):
                    raise RuntimeError('v10 needs row-major attention output and gate')
                plan = 'D'
                if (route, rows) not in seen:
                    logger.warning('[V10-OUT] split gate/o rows=%d', rows)
            out, post_r, qkvz = schedule(torch, pipe, lib, comm, side, mm, plan,
                                         r, weights, project, next_input)
            if (route, rows) not in seen:
                seen.add((route, rows))
                logger.warning('[V8-EDGES] hit route=%s rows=%d', route, rows)
        else:
            # No split, events or custom DMA on captured Q8 and other shapes.
            local = project(slice(0, rows))
            out, post_r = ops.qwen38_v8_pipeline(local, r, post, eps, gate, gs, down, ds, prefix)
            if route != 'B':
                next_r, fp16, q, xs = ops.qwen38_add_rmsnorm_fp16_quant_fp16(
                    out, post_r, nw, neps, True, 2)
                qkvz = mm(q, iw, iscale, xs) if rows else r.new_empty((0, 4096))
        if route == 'B':
            return out, post_r, r.new_empty((0,)), r.new_empty((0,)), r.new_empty((0,))
        return out, post_r, next_r, fp16, qkvz

    def fake(src, r, tensors, route, prefix, eps, geps, act, neps):
        result = torch.empty_like(r), torch.empty_like(r)
        if route == 'B':
            return (*result, r.new_empty((0,)), r.new_empty((0,)), r.new_empty((0,)))
        return (*result, torch.empty_like(r), torch.empty_like(r), r.new_empty((r.shape[0], 4096)))

    direct_register_custom_op(op_name='qwen38_v8_edges', op_func=op,
                              mutates_args=[], fake_impl=fake)

    def forward(self, hidden_states, residual, positions, **kwargs):
        route = self._edge_route
        if self._edge_receiver:
            # The predecessor's true (out, post_r) remains available to every
            # Eagle/DFlash2 tap. Only the next layer consumes these extra values.
            _, r, x, q = hidden_states
        else:
            norm = self.input_layernorm
            x, q, r = dense.dense_add_rmsnorm_quant(
                hidden_states, residual, norm.weight, float(norm.variance_epsilon),
                add_one=True, emit_fp16=route != 'C')
        post = self.post_attention_layernorm
        gate, down = self.mlp.gate_up_proj, self.mlp.down_proj
        tensors = [post.weight, gate.weight, gate.weight_scale, down.weight, down.weight_scale]
        geps, neps, act = 0., 0., 0
        if route == 'C':
            if split_out:
                attn = self.self_attn
                qkv, _ = attn.qkv_proj(q)
                query, key, value, attn_gate = attn._project_qkv_gate(qkv, positions)
                src = attn.attn(query, key, value)
                tensors.extend([attn_gate, attn.o_proj.weight, attn.o_proj.weight_scale])
            else:
                src = pipe._full_local(self.self_attn, q, positions, dense, torch.ops.vllm.qwen38_v5_mm)
            prefix = ''
        else:
            gdn = self.linear_attn
            src, z = gdn(hidden_states=x, qkvz_input=q)
            prefix = gdn.prefix
            tensors.extend([z, gdn.norm.weight, gdn.out_proj.weight, gdn.out_proj.weight_scale])
            geps = float(gdn.norm.eps)
            act = 0 if gdn.norm.activation == 'sigmoid' else 1
        if route != 'B':
            nw, iw, iscale, neps = self._edge_next
            tensors.extend([nw, iw, iscale])
        out, post_r, next_r, fp16, qkvz = torch.ops.vllm.qwen38_v8_edges(
            src, r, tensors, route, prefix, float(post.variance_epsilon), geps, act, neps)
        if route == 'B':
            return out, post_r
        return (out, next_r, fp16, qkvz), post_r

    if mode == 'D':
        original = backbone._maybe_add_hidden_state

        def tap(self, states, index, hidden_states, residual):
            h = hidden_states[0] if isinstance(hidden_states, tuple) else hidden_states
            return original(states, index, h, residual)

        backbone._maybe_add_hidden_state = types.MethodType(tap, backbone)
    for i, (layer, route) in enumerate(zip(layers, routes)):
        if not route:
            continue
        layer._edge_route = route
        layer._edge_receiver = i > 0 and routes[i - 1] in ('C', 'D')
        if layer._edge_receiver:
            proj = layer.linear_attn.in_proj_qkvz
            proj.forward = types.MethodType(_already_projected, proj)
        if route != 'C':
            gdn = layer.linear_attn
            gdn._output_projection = types.MethodType(_extract_pair, gdn)
        if route != 'B':
            nxt = layers[i + 1]
            proj = nxt.linear_attn.in_proj_qkvz
            # A tuple of references, not another registered child/parameter.
            layer._edge_next = (nxt.input_layernorm.weight, proj.weight, proj.weight_scale,
                                float(nxt.input_layernorm.variance_epsilon))
        layer.forward = types.MethodType(forward, layer)
    logger.warning('[V8-EDGES] armed B=%d C=%d D=%d', *(routes.count(c) for c in 'BCD'))


def install():
    mode = os.environ.get('QWEN38_V8_EDGES', '0')
    if mode == '0':
        return pipe.install()
    if (mode not in ('B', 'D') or os.getenv('QWEN38_V8_PIPELINE') != '2'
            or os.getenv('QWEN38_V8_PIPELINE_FULL') != '1'):
        raise ValueError('v8 edges B/D requires PIPELINE=2 and PIPELINE_FULL=1')
    orig = pipe._attach
    if not getattr(orig, '_v8_edges', False):
        def attach(model, parts, registry, full=False):
            orig(model, parts, registry, full=full)
            _attach(model, registry, mode)

        attach._v8_edges = True
        pipe._attach = attach
    return pipe.install()
