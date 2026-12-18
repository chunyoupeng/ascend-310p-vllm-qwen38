# SPDX-License-Identifier: Apache-2.0
"""Optional extension of v8_pipeline.py. Only for TP4 P2 with all 64 layers.

Use ``import v8_pipeline_edges; v8_pipeline_edges.install()`` instead of the
v8_pipeline hook. Set QWEN38_V8_EDGES=D (both boundaries), B (GDN output
only) or 0 (unchanged v8). Rebuild both Q8 graphs in an isolated cache.
"""
from __future__ import annotations

import ctypes
import logging
import os
import types

if __package__:
    from . import v8_pipeline as pipe
    from . import v11_dense as _v11_dense
else:
    import v8_pipeline as pipe
    import v11_dense as _v11_dense

logger = logging.getLogger(__name__)
_EARLY = os.getenv('QWEN38_V11_EARLY_AR') == '1'


def bind_early(lib, comm):
    """Require the new ABI and a unanimous Y-style pipe vote before first use."""
    ptr = ctypes.c_void_p
    lib.shm_v8_lane_gather.argtypes = [ptr]
    lib.shm_v8_lane_gather.restype = ctypes.c_uint
    lib.shm_v11_kick.argtypes = [ptr, ptr, ptr, ctypes.c_size_t]
    lib.shm_v11_kick.restype = ctypes.c_int
    if not lib.shm_v8_lane_gather(comm) or os.getenv('SHM_HCCL_V8_MIN_ROWS') not in ('512', '1024'):
        raise RuntimeError('V11 needs Y lane gather, slots=1, min_rows=512 or 1024')


def _early_schedule(torch, pipe, lib, comm, side, mm, mode, residual, weights, project,
                    next_input, lo, hi, whole, return_qkvz_halves):
    """Launch 4 ordered host SUMs before queueing their independent work.

    Each input event follows all earlier uses of the main allocator's memory.
    Do not return, free a source or enqueue another collective until the last
    host callback finishes. Outputs are consumed only after their own fences.
    """
    main = torch.npu.current_stream()
    if main == side or torch.npu.is_current_stream_capturing():
        raise RuntimeError('early AR requires separate streams and eager mode')
    reduced, out = torch.empty_like(residual), torch.empty_like(residual)

    def submit(dst, src):
        if (dst.dtype != torch.float16 or src.dtype != torch.float16 or src.shape != dst.shape
                or src.shape[1] != 5120 or not dst.is_contiguous() or not src.is_contiguous()):
            raise ValueError('early AR needs a contiguous half of an FP16 hidden state')
        ready, done = torch.npu.Event(), torch.npu.Event()
        ready.record(main)
        with torch.npu.stream(side):
            side.wait_event(ready)
            if lib.shm_v11_kick(comm, dst.data_ptr(), src.data_ptr(), src.shape[0]):
                raise RuntimeError('early AR submission failed')
            done.record(side)
        return done

    try:
        y0 = project(lo)
        ar0 = submit(reduced[lo], y0)
        y1 = project(hi)
        ar1 = submit(reduced[hi], y1)
        main.wait_event(ar0)
        d0, r0 = pipe.mlp(torch, mm, reduced[lo], residual[lo], weights)
        ar2 = submit(out[lo], d0)
        main.wait_event(ar1)
        d1, r1 = pipe.mlp(torch, mm, reduced[hi], residual[hi], weights)
        submit(out[hi], d1)
        r = torch.cat((r0, r1), dim=0)
        if mode == 'D':
            main.wait_event(ar2)
            q0 = next_input(out, r, lo)
    finally:
        # Also fences ar3 before next_input(hi), and retains y0/y1/d0/d1
        # through the last potential side-stream access on an exception.
        side.synchronize()
    if mode == 'B':
        return out, r, next_input(out, r, whole)
    halves = q0, next_input(out, r, hi)
    return out, r, halves if return_qkvz_halves else torch.cat(halves, dim=0)


def schedule(torch, pipe, lib, comm, side, mm, mode, residual, weights, project, next_input,
             *, return_qkvz_halves=False, early=_EARLY, residual_dense=None):
    """Eager P2 variant. The callbacks operate on complete contiguous row spans."""
    rows = residual.shape[0]
    if mode not in ('A', 'E', 'B', 'C', 'D') or not (512 <= rows <= 4096):
        raise ValueError('unsupported schedule or rows')
    lo_n, hi_n = _v11_dense.split_half_rows(rows)
    whole, lo, hi = slice(0, rows), slice(0, lo_n), slice(lo_n, rows)
    nz_ar = os.getenv('QWEN38_V11_DENSE_NZ_AR') == '1'
    if nz_ar and (early or os.getenv('QWEN38_V11_DENSE') != '1'):
        raise ValueError('NZ AR requires V11_DENSE without EARLY_AR')
    packed_down = nz_ar and mode == 'D' and os.getenv('QWEN38_V11_DENSE_NZ_DOWN') == '1'
    if packed_down and os.getenv('QWEN38_V11_BA') == '1':
        raise ValueError('packed down and fused BA require different next_input layouts')
    if early and mode in ('B', 'D'):
        return _early_schedule(torch, pipe, lib, comm, side, mm, mode, residual, weights, project,
                               next_input, lo, hi, whole, return_qkvz_halves)
    if mode == 'A':
        out, r = pipe.run(torch, lib, comm, side, mm, project(whole), residual, weights, 2)
        return out, r, next_input(out, r, whole)

    main = torch.npu.current_stream()
    reduced = torch.empty_like(residual)
    out = torch.empty_like(residual)
    packed_x = False
    if residual_dense is not None:
        # Allocate on main, like the original cat. No writes into live input
        # storage: the residual is also visible to intermediate DFlash taps.
        r = torch.empty_like(residual)

    def mlp(span, red_slice):
        if os.getenv('QWEN38_V11_DENSE') == '1':
            try:
                from . import v11_dense
            except ImportError:
                import v11_dense
            return v11_dense.mlp(
                torch, mm, red_slice, residual[span], weights,
                r[span] if residual_dense is not None else None,
                packed_x=packed_x, packed_down=packed_down)
        if residual_dense is None:
            return pipe.mlp(torch, mm, red_slice, residual[span], weights)
        norm, eps, gate, gs, down, ds = weights
        q, xs = norm_into(torch, residual_dense, reduced, residual, norm.contiguous(), span, r, None, eps)
        gu = mm(q, gate, gs, xs)
        q, xs = torch.ops.vllm.qwen38_swiglu_quant_fp16(gu, 2)
        return mm(q, down, ds, xs), None

    def record():
        event = torch.npu.Event()
        event.record(main)
        return event

    def ar(dest, source, event):
        with torch.npu.stream(side):
            if event is not None:
                side.wait_event(event)
            pipe.reduce_into(lib, comm, dest, source)

    red_lo, red_hi = reduced[lo], reduced[hi]
    if mode in ('B', 'D'):
        # The initial wait includes all previous collectives and earlier uses
        # of main-stream allocations. No side-stream tensor allocation.
        y0 = project(lo)
        ready0 = record()
        y1 = project(hi)
        ready1 = record()
        if nz_ar:
            try:
                from . import v11_dense
            except ImportError:
                import v11_dense
            packed_x = v11_dense.verify_pair(y0, y1)
            if packed_x:
                if y0.shape[0] != lo_n:
                    red_lo = torch.empty_like(y0)
                if y1.shape[0] != hi_n:
                    red_hi = torch.empty_like(y1)
        ar(red_lo, y0, ready0)
    else:
        y = project(whole)
        pipe.reduce_into(lib, comm, red_lo, y[lo])
        y1, ready1 = y[hi], None

    down0, r0 = mlp(lo, red_lo)
    done0 = record()
    ar(red_hi, y1, ready1)
    down1, r1 = mlp(hi, red_hi)
    done1 = record()
    if residual_dense is None:
        r = torch.cat((r0, r1), dim=0)
    # No layout metadata crosses SHM. Each half owns all 320 logical slabs.
    # next_input must unpack down into out for DFlash taps (even off tap layers).
    wire = torch.empty_like(out) if packed_down else out
    carried = (wire, out) if packed_down else out
    ar(wire[lo], down0, done0)
    if mode in ('C', 'D'):
        qkvz0 = next_input(carried, r, lo)
    ar(wire[hi], down1, done1)
    if mode in ('C', 'D'):
        halves = qkvz0, next_input(carried, r, hi)
        qkvz = halves if mode == 'D' and return_qkvz_halves else torch.cat(halves, dim=0)
    else:
        qkvz = next_input(out, r, whole)
    return out, r, qkvz


def residual_target(dense):
    return dense if os.getenv('QWEN38_V11_RESIDUAL_INTO') == '1' else None


def norm_into(torch, dense, out, r, weight, span, next_r, fp16, eps=1.e-6):
    # Same v5 launch as dense_attn_ascendc_27b._op_add_rmsnorm_fp16_quant:
    # auto ND (rows>64), stride 1 scales, 16-aligned T. Write both FP16
    # tensors at their final offsets, avoiding two additional 40 MiB cats.
    if os.getenv('QWEN38_V11_DENSE') == '1' and fp16 is not None:
        import v11_dense
        return v11_dense.edge_norm_into(torch, out, r, weight, span, next_r, fp16, eps)
    rows = span.stop - span.start
    q = torch.empty((rows, 5120), dtype=torch.int8, device=out.device)
    s = torch.empty(rows, dtype=torch.float32, device=out.device)
    rc = dense._DENSE_ATTN_LIB.launch_dense_add_rmsnorm_quant_fp16(
        torch.npu.current_stream().npu_stream, out[span].data_ptr(), r[span].data_ptr(),
        weight.data_ptr(), next_r[span].data_ptr(), fp16[span].data_ptr() if fp16 is not None else 0,
        q.data_ptr(), s.data_ptr(), rows, 5120, eps, 1, 1, int(fp16 is not None), 1, 0, 1)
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
    c_ba = os.getenv('QWEN38_V11_C_BA') == '1'
    if c_ba and (not split_out or mode != 'D' or _EARLY
                 or os.getenv('QWEN38_V9_PIPELINE') != '1'
                 or os.getenv('QWEN38_V11_BA') != '1'
                 or os.getenv('QWEN38_V11_DENSE') != '1'
                 or os.getenv('QWEN38_V11_DENSE_NZ_DOWN') == '1'):
        raise ValueError('C BA requires v11-B eager D edges, split out, fused BA and ND down')
    dense = registry._import_peer_module('dense_attn_ascendc_27b')
    lib = registry._import_peer_module('runtime_27b_310p')._SHM_LIB
    comm = get_tp_group().device_communicator.shm_comm
    if _EARLY:
        bind_early(lib, comm)
        logger.warning('[V11-AR] early side-stream callbacks enabled for B/D schedules')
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
                if eligible and os.getenv('QWEN38_V11_DENSE_NZ_AR') == '1':
                    try:
                        from . import v11_dense
                    except ImportError:
                        import v11_dense
                    m = span.stop - span.start
                    m_pad = v11_dense.bucket_rows(m)
                    src_in = v11_dense._pad_nd(torch, src[span], m_pad)
                    gate_in = v11_dense._pad_nd(torch, attn_gate[span], m_pad)
                    x = dense.full_attn_out_gate_quant(src_in, gate_in, quant_nz=True)
                    return v11_dense.qbm(torch, x.data, weight, scale, x.scale)
                x = dense.full_attn_out_gate_quant(src[span], attn_gate[span])
                return mm(x.data, weight, scale, x.scale)
            return ops.qwen38_gdn_rmsnorm_gated_quant_matmul_310p(
                src[span], z[span], gn, ow, oscale, geps, act, 2)

        eligible = False
        if 512 <= rows <= 4096 and not torch.npu.is_current_stream_capturing():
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
                span_m = span.stop - span.start
                if c_ba and route == 'C':
                    try:
                        from . import v11_dense
                    except ImportError:
                        import v11_dense
                    # Use the original internal FP16 workspace ABI. Only the first
                    # M*32 halfs are live, consumed by _inputs on the next GDN.
                    carrier = v11_dense.ba_workspace(fp16)
                    q, xs = v11_dense.ba_norm_into(torch, out[span], residual[span], nw,
                                                   next_r[span], carrier[span], neps, tensors[-4])
                    if (rows, 'C_BA') not in seen:
                        seen.add((rows, 'C_BA'))
                        logger.warning('[V11-C-BA] fused rows=%d', rows)
                else:
                    q, xs = norm_into(torch, dense, out, residual, nw, span, next_r, fp16, neps)
                y = mm(q, iw, iscale, xs)
                return y[:span_m] if y.shape[0] != span_m else y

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
                                         r, weights, project, next_input,
                                         residual_dense=residual_target(dense))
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
        projected = route == 'C' and isinstance(hidden_states, tuple)
        if projected:
            # Grouped B→Full: the original h2 and residual remain available to taps.
            _, r, qkv = hidden_states
        elif self._edge_receiver:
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
                if not projected:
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
            if c_ba and route == 'C':
                tensors.extend(self._edge_ba_weight)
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
            if c_ba and route == 'C':
                ba = nxt.linear_attn.in_proj_ba
                if getattr(ba, 'bias', None) is not None:
                    raise ValueError('fused C BA does not accept bias')
                layer._edge_ba_weight = (ba.weight,)
                nxt._edge_c_ba_prefix = prefix0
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
