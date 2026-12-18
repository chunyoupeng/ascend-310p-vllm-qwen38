# SPDX-License-Identifier: Apache-2.0
"""Experimental 310P3 TP4 post-projection pipeline; inert on import.

See tests/bench_v8_pipeline.py for the required synthetic bitwise/latency gate.
Only the v5 FP32 SHM implementation is targeted: >1 MiB on the *current*
stream synchronizes that stream and completes the H2D before returning.
"""
from __future__ import annotations

import functools
import logging
import os

logger = logging.getLogger(__name__)


def eligible(rows, parts, meta):
    # All ranks use the same host metadata. Never inspect a device tensor.
    if meta is None or meta.num_prefills != 1 or meta.num_decodes != 0:
        return False
    if meta.spec_sequence_masks is not None or meta.num_actual_tokens != rows:
        return False
    if parts == 2:
        return 512 <= rows <= 4096
    if parts == 4:
        return 2048 <= rows <= 4096 and rows % 64 == 0
    return False


def mlp(torch, mm, x, residual, weights):
    if (os.getenv('QWEN38_V11_DENSE') == '1' and 64 <= x.shape[0] <= 2048
            and not torch.npu.is_current_stream_capturing()):
        try:
            from . import v11_dense
        except ImportError:
            import v11_dense
        return v11_dense.mlp(torch, mm, x, residual, weights)
    norm, eps, gate, gate_scale, down, down_scale = weights
    ops = torch.ops.vllm
    r, q, s = ops.qwen38_add_rmsnorm_quant_fp16(x, residual, norm, eps, True, 2)
    gu = mm(q, gate, gate_scale, s)
    q, s = ops.qwen38_swiglu_quant_fp16(gu, 2)
    return mm(q, down, down_scale, s), r


def reduce_into(lib, comm, dst, src):
    # No aliases: the destination was allocated on the main stream. No use of
    # .contiguous() on the side stream (that would itself need synchronization).
    if (not src.is_contiguous() or not dst.is_contiguous() or src.shape != dst.shape
            or src.numel() * 2 <= 1024 * 1024):
        raise ValueError('expected contiguous large FP16 SHM buffers')
    if lib.shm_all_reduce(comm, dst.data_ptr(), src.data_ptr(), src.numel(), 0, 0, None, 0):
        raise RuntimeError('v8 synchronous FP16 SUM failed')


def run(torch, lib, comm, side, mm, y, residual, weights, parts):
    """Eager only. parts=1 is the unfragmented reference for microbenchmarks."""
    rows = y.shape[0]
    valid_rows = (
        (parts == 1 and 512 <= rows <= 4096)
        or (parts == 2 and 512 <= rows <= 4096)
        or (parts == 4 and 2048 <= rows <= 4096 and rows % 64 == 0)
    )
    if (not valid_rows or y.shape != (rows, 5120) or residual.shape != y.shape
            or y.dtype != torch.float16 or residual.dtype != torch.float16
            or torch.npu.is_current_stream_capturing()):
        raise ValueError('expected eager aligned 27B large FP16 rows')
    reduced = torch.empty_like(y)
    output = torch.empty_like(y)
    if parts == 1:
        reduce_into(lib, comm, reduced, y)
        down, r = mlp(torch, mm, reduced, residual, weights)
        reduce_into(lib, comm, output, down)
        return output, r

    # All allocation and NPU compute stays on main. The initial AR drains main,
    # including all previous collectives and uses of recycled storage. Thereafter
    # the whole input is ready. The side stream only ever waits and runs a
    # blocking CPU/DMA AR. It leaves no outstanding uses of any tensor on return.
    if parts == 2:
        try:
            from . import v11_dense
        except ImportError:
            import v11_dense
        lo, _ = v11_dense.split_half_rows(rows)
        slices = [slice(0, lo), slice(lo, rows)]
    else:
        width = rows // parts
        slices = [slice(i * width, (i + 1) * width) for i in range(parts)]
    reduce_into(lib, comm, reduced[slices[0]], y[slices[0]])
    main = torch.npu.current_stream()
    residuals = []
    pending = None
    for i, span in enumerate(slices):
        down, r = mlp(torch, mm, reduced[span], residual[span], weights)
        residuals.append(r)
        ready = torch.npu.Event()
        ready.record(main)
        with torch.npu.stream(side):
            if pending is not None:
                last_ready, last_span, last_down = pending
                side.wait_event(last_ready)
                reduce_into(lib, comm, output[last_span], last_down)
            if i + 1 < parts:
                nxt = slices[i + 1]
                reduce_into(lib, comm, reduced[nxt], y[nxt])
            else:
                side.wait_event(ready)
                reduce_into(lib, comm, output[span], down)
        pending = ready, span, down
    return output, torch.cat(residuals, dim=0)


def _validate(layer, dense, torch):
    """Fail before moving any AR if the loaded model differs from v5 TP4."""
    name = layer.layer_type
    if name == 'linear_attention':
        gdn = layer.linear_attn
        out = gdn.out_proj
        if (not getattr(gdn, '_qwen38_norm_quant_patched', False)
                or not getattr(gdn, '_qwen38_use_forward_cuda', False)
                or not dense._is_w8a8_dynamic_310_linear(gdn.in_proj_qkvz)
                or gdn.norm.group_size is not None or not gdn.norm.norm_before_gate
                or gdn.norm.activation not in ('sigmoid', 'silu', 'swish')):
            raise RuntimeError(f'unsupported v5 GDN: {gdn.prefix}')
    else:
        attn = layer.self_attn
        out = attn.o_proj
        if (not getattr(attn, '_qwen38_ascendc_patched', False)
                or not dense._FUSE_ATTN_OUT_GATE_QUANT or not attn.attn_output_gate
                or (attn.num_heads, attn.num_kv_heads, attn.head_dim) != (6, 1, 256)
                or not dense._is_w8a8_dynamic_310_linear(attn.qkv_proj)
                or not dense._is_w8a8_dynamic_310_linear(out)):
            raise RuntimeError('unsupported v5 full attention')
    gate, down = layer.mlp.gate_up_proj, layer.mlp.down_proj
    if (not getattr(layer, '_qwen38_ascendc_patched', False)
            or getattr(layer, 'use_attn_reduce_scatter_for_moe', False)
            or getattr(layer, 'layer_scale', False)
            or layer.mlp.expert_gate is not None or not out.reduce_results
            or not down.reduce_results or out.tp_size != 4 or down.tp_size != 4
            or not dense._is_w8a8_dynamic_310_linear(gate)
            or not dense._is_w8a8_dynamic_310_linear(down)):
        raise RuntimeError(f'unsupported projection/MLP path: {name}')
    for mod, k, n in ((out, 1536, 5120), (gate, 5120, 8704), (down, 4352, 5120)):
        if (getattr(mod, 'bias', None) is not None or mod.weight.shape != (k, n)
                or mod.weight.dtype != torch.int8 or mod.weight_scale.dtype != torch.float32
                or mod.weight_scale.shape != (n,)):
            raise RuntimeError(f'not a v5 TP4 ({k}, {n}) W8A8 linear: {name}')
    for norm in (layer.input_layernorm, layer.post_attention_layernorm):
        if norm.weight.shape != (5120,) or norm.weight.dtype != torch.float16:
            raise RuntimeError(f'not a v5 FP16 norm: {name}')


def _full_local(attn, q_act, positions, dense, mm, *, qkv=None):
    # Same v5 QKV, rotary+gate and attention backend (including both Q8 graph
    # descriptors). Call the local MM directly; o_proj.forward includes an AR.
    if qkv is None:
        qkv, _ = attn.qkv_proj(q_act)
    q, k, v, gate = attn._project_qkv_gate(qkv, positions)
    x = dense.full_attn_out_gate_quant(attn.attn(q, k, v), gate)
    out = attn.o_proj
    return mm(x.data, out.weight, out.weight_scale, x.scale)


def _attach(model, parts, registry, full=False):
    import types
    import torch
    import torch_npu
    from vllm.distributed import get_tp_group
    from vllm.forward_context import get_forward_context
    from vllm.utils.torch_utils import direct_register_custom_op
    from vllm_ascend.utils import enable_sp

    dense = registry._import_peer_module('dense_attn_ascendc_27b')
    runtime = registry._import_peer_module('runtime_27b_310p')
    lib = runtime._SHM_LIB
    comm = get_tp_group().device_communicator
    if (lib is None or not getattr(comm, 'shm_comm', None) or comm.world_size != 4
            or not getattr(comm, '_shm_hccl_v034_patched', False) or enable_sp()
            or os.getenv('SHM_HCCL_FP16_REDUCE') != '0' or not dense._DENSE_ATTN_ACTIVE
            or not dense._FUSE_NORM_QUANT or not dense._FUSE_SWIGLU_QUANT
            or dense._QUANT_NZ_MODE != 2 or not hasattr(torch.ops.vllm, 'qwen38_v5_mm')):
        raise RuntimeError('v8 requires v5 TP4 SHM FP32, no SP, fused norm/SwiGLU, NZ auto, V5_MM')
    layers = [m for m in model.modules() if getattr(m, 'layer_type', None) == 'linear_attention'
              and hasattr(m, 'linear_attn') and hasattr(m, 'mlp')]
    if len(layers) != 48:
        raise RuntimeError(f'v8 expected 48 GDN layers, found {len(layers)}')
    full_layers = []
    if full:
        full_layers = [m for m in model.modules() if getattr(m, 'layer_type', None) == 'full_attention'
                       and hasattr(m, 'self_attn') and hasattr(m, 'mlp')]
        if len(full_layers) != 16:
            raise RuntimeError(f'v8 expected 16 full layers, found {len(full_layers)}')
    for layer in layers + full_layers:
        _validate(layer, dense, torch)
    # MRv2 has one batch per forward. A full-attention metadata object does
    # not expose num_prefills/num_decodes. Reuse GDN's host counters only.
    batch_prefix = layers[0].linear_attn.prefix if full else None

    globals()['torch'] = torch  # PEP 563/custom-op schema inference
    side = torch.npu.Stream()
    seen = set()

    def op(y: torch.Tensor, residual: torch.Tensor, norm: torch.Tensor, eps: float,
           gate: torch.Tensor, gate_scale: torch.Tensor, down: torch.Tensor,
           down_scale: torch.Tensor, prefix: str) -> tuple[torch.Tensor, torch.Tensor]:
        weights = norm, eps, gate, gate_scale, down, down_scale
        mm = torch.ops.vllm.qwen38_v5_mm
        rows = y.shape[0]
        if not rows:
            return torch.empty_like(y), torch.empty_like(residual)
        if 512 <= rows <= 4096 and not torch.npu.is_current_stream_capturing():
            metadata = get_forward_context().attn_metadata
            key = prefix or batch_prefix
            meta = metadata.get(key) if isinstance(metadata, dict) else None
            if eligible(rows, parts, meta):
                if (not y.is_contiguous() or torch_npu.get_npu_format(y) not in (0, 2)
                        or torch_npu.get_npu_format(residual) not in (0, 2)):
                    raise RuntimeError('v8 requires ND FP16 activations')
                result = run(torch, lib, comm.shm_comm, side, mm, y, residual, weights, parts)
                kind = 'gdn' if prefix else 'full'
                if (rows, kind) not in seen:
                    seen.add((rows, kind))
                    logger.warning('[V8-PIPE] hit rows=%d parts=%d kind=%s', rows, parts, kind)
                return result
        # Local projection has deferred its AR for *all* shapes. Restore both
        # ordinary SHM calls here including captured Q8, and retain both V5_MM
        # calls so the original B1 Q8 capture counters still apply.
        z, r = mlp(torch, mm, comm.all_reduce(y), residual, weights)
        return comm.all_reduce(z), r

    def fake(y, residual, norm, eps, gate, gate_scale, down, down_scale, prefix):
        return torch.empty_like(y), torch.empty_like(residual)

    direct_register_custom_op(op_name='qwen38_v8_pipeline', op_func=op,
                              mutates_args=[], fake_impl=fake)

    def forward(self, hidden_states, residual, positions, **kwargs):
        # Preserve v5 prequantized inputs. Only GDN consumes FP16 for BA.
        linear = self.layer_type == 'linear_attention'
        qkv = None
        if not linear and isinstance(hidden_states, tuple):
            # Last full layer (63) keeps the ordinary v8 output path.
            _, r, qkv = hidden_states
            q = None
        else:
            norm = self.input_layernorm
            x, q, r = dense.dense_add_rmsnorm_quant(
                hidden_states, residual, norm.weight, float(norm.variance_epsilon),
                add_one=True, emit_fp16=linear)
        if linear:
            y = self.linear_attn(hidden_states=x, qkvz_input=q)
            prefix = self.linear_attn.prefix
        else:
            y = _full_local(self.self_attn, q, positions, dense, torch.ops.vllm.qwen38_v5_mm, qkv=qkv)
            prefix = ''
        post = self.post_attention_layernorm
        gate, down = self.mlp.gate_up_proj, self.mlp.down_proj
        return torch.ops.vllm.qwen38_v8_pipeline(
            y, r, post.weight, float(post.variance_epsilon), gate.weight, gate.weight_scale,
            down.weight, down.weight_scale, prefix)

    # Do not modify shared classes, the full o_proj or the draft.
    for layer in layers + full_layers:
        layer.forward = types.MethodType(forward, layer)
    for layer in layers:
        layer.linear_attn.out_proj.reduce_results = False
    logger.warning('[V8-PIPE] armed 48 GDN layers, parts=%d full=%d', parts, len(full_layers))


def install():
    """Call after v5 sitecustomize, e.g. from an isolated usercustomize.py.

    Set QWEN38_V8_PIPELINE=2 or 4 on all ranks before launch, with a fresh
    compilation cache. Optionally set QWEN38_V8_PIPELINE_FULL=1 to include the
    16 full-attention layers. Verify 'armed', 'hit' for each enabled kind,
    both Q8 graph counters and replay logs on all ranks. Restart to undo.
    """
    mode = os.environ.get('QWEN38_V8_PIPELINE', '0')
    if mode == '0':
        return
    full = os.environ.get('QWEN38_V8_PIPELINE_FULL', '0')
    if full not in ('0', '1'):
        raise ValueError('QWEN38_V8_PIPELINE_FULL must be 0 or 1')
    if mode not in ('2', '4') or os.getenv('QWEN38_310P_PATCHES') != '1':
        raise ValueError('v8 requires 2 or 4 parts and v5 patches')
    try:
        from qwen38_v2.patches import register_qwen38_27b_310p as registry
    except ImportError:
        import register_qwen38_27b_310p as registry

    def hook(mod):
        cls = mod.NPUModelRunner310V2
        orig = cls.load_model
        if getattr(orig, '_v8_pipeline', False):
            return

        @functools.wraps(orig)
        def load(self, *args, **kwargs):
            result = orig(self, *args, **kwargs)
            _attach(self.model, int(mode), registry, full=full == '1')
            return result

        load._v8_pipeline = True
        cls.load_model = load

    registry.on_module_imported('vllm_ascend._310p.worker.v2.model_runner', hook)
