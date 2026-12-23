# SPDX-License-Identifier: Apache-2.0
"""TP4 Muse prefill: fuse post-norm adds; overlap SHM with MLP spans.

Keep attention and its cache writer whole. The only side-stream work is a
blocking FP32-tree SHM SUM; tensor allocation and NPU compute stay on main.
"""

import functools
import os


HIDDEN = 6656


def eligible(rows, md, *, wide=False):
    # Host metadata only. All four ranks must issue the same collectives.
    return (
        1024 <= rows <= (8192 if wide else 4096) and rows % 32 == 0
        and md is not None
        and md.attn_state.name in ('ChunkedPrefill', 'PrefillNoCache', 'PrefillCacheHit')
        and md.num_actual_tokens == md.max_query_len == rows
        and isinstance(md.actual_seq_lengths_q, list)
        and md.actual_seq_lengths_q == [rows]
        and len(md.seq_lens) == 1
    )


def _transport(torch):
    from vllm.distributed import get_tp_group
    from vllm_ascend.utils import enable_sp
    from qwen38_v2.patches import runtime_27b_310p as runtime

    comm = get_tp_group().device_communicator
    lib = runtime._SHM_LIB
    if (not getattr(comm, '_shm_hccl_v034_patched', False) or not comm.shm_comm
            or comm.world_size != 4 or lib is None or enable_sp()
            or os.environ.get('SHM_HCCL_FP16_REDUCE') != '0'
            or os.environ.get('SHM_HCCL_ASYNC_EAGER') != '0'):
        raise RuntimeError('Muse pipeline needs synchronous TP4 FP32 SHM without SP')

    def reduce(dst, src):
        if (src.shape != dst.shape or src.shape[1] != HIDDEN or src.dtype != torch.float16
                or dst.dtype != src.dtype or src.device != dst.device
                or not src.is_contiguous() or not dst.is_contiguous()):
            raise ValueError('expected contiguous half-precision TP4 row spans')
        # v8 shm_all_reduce drains the current stream and completes both DMA
        # directions before returning for these >1 MiB eager transfers.
        if lib.shm_all_reduce(comm.shm_comm, dst.data_ptr(), src.data_ptr(), src.numel(), 0, 0, None, 0):
            raise RuntimeError('Muse prefill SHM SUM failed')

    return torch.npu.Stream(), reduce


def _local(proj, x):
    # RowParallelLinear.forward would also issue a full-size all-reduce.
    return proj.quant_method.apply(proj, x, None)


def _schedule(torch, side, reduce, layer, hidden, projected, rms_add, *, three=False, project=None):
    main = torch.npu.current_stream()
    if main == side:
        raise RuntimeError('Muse pipeline requires a distinct reduction stream')
    # 4096 -> 1024/2048/1024; the 3616 tail -> 912/1792/912.
    # All spans stay aligned to 16 rows and above SHM's 512-row threshold.
    rows = len(hidden)
    three = three and rows >= 2048
    edge = ((rows + 63) // 64) * 16 if three else rows // 2
    lo, hi = slice(0, edge), slice(edge, rows - edge if three else rows)
    scratch = torch.empty_like(hidden)
    residual = torch.empty_like(hidden)
    result = torch.empty_like(hidden)

    def mlp(span):
        rms_add(layer.post_attention_layernorm, scratch[span], hidden[span], residual[span])
        x = layer.pre_feedforward_layernorm(residual[span])
        gu, _ = layer.mlp.gate_up_proj(x)
        local = _local(layer.mlp.down_proj, layer.mlp.act_fn(gu))
        ready = torch.npu.Event()
        ready.record(main)
        return local, ready

    # Stage both projections on main. Only their first rows need to be
    # ready when the side stream starts the first blocking SUM. The first
    # event also fences all previous uses of the recycled scratch storage.
    if project is not None:
        head = project(lo)
        head_ready = torch.npu.Event()
        head_ready.record(main)
        rest = project(slice(edge, rows))
        rest_ready = torch.npu.Event()
        rest_ready.record(main)
        with torch.npu.stream(side):
            side.wait_event(head_ready)
            reduce(scratch[lo], head)
        del head
    else:
        reduce(scratch[lo], projected[lo])
        rest = projected[edge:]
    first, first_ready = mlp(lo)
    with torch.npu.stream(side):
        if project is not None:
            side.wait_event(rest_ready)
        reduce(scratch[hi], rest[:hi.stop - edge])
    second, second_ready = mlp(hi)
    # Each event also fences the last read of its scratch region. The
    # middle MLP in the three-span variant hides O2 and D0 on the side.
    tail = slice(rows - edge, rows)
    with torch.npu.stream(side):
        if three:
            reduce(scratch[tail], rest[-edge:])
        side.wait_event(first_ready)
        reduce(scratch[lo], first)
    if three:
        last, last_ready = mlp(tail)
        with torch.npu.stream(side):
            side.wait_event(second_ready)
            reduce(scratch[hi], second)
    else:
        last, last_ready = second, second_ready
    prefix = slice(0, rows - edge)
    rms_add(layer.post_feedforward_layernorm, scratch[prefix], residual[prefix], result[prefix])
    with torch.npu.stream(side):
        side.wait_event(last_ready)
        reduce(scratch[tail], last)
    rms_add(layer.post_feedforward_layernorm, scratch[tail], residual[tail], result[tail])
    return result, residual


def _patch(module, mode):
    import torch
    from vllm.forward_context import get_forward_context
    from . import ops

    cls = module.MuseGlimmerDecoderLayer
    original = cls.forward
    transport = None
    announced = False

    def rms_add(norm, x, residual, out=None):
        return ops.rms(x, norm.weight, norm.eps, norm.weight_offset, residual, out=out)

    @functools.wraps(original)
    def forward(self, positions, hidden_states, residual):
        nonlocal transport, announced
        x = hidden_states
        if (x.device.type != 'npu' or x.dtype != torch.float16 or x.ndim != 2
                or x.shape[1] != HIDDEN or len(x) < 1024 or not x.is_contiguous()
                or torch.npu.is_current_stream_capturing()):
            return original(self, positions, x, residual)
        attn = self.self_attn
        metadata = get_forward_context().attn_metadata
        if not isinstance(metadata, dict) or not eligible(
                len(x), metadata.get(attn.attn.layer_name), wide=mode == 'stagger'):
            return original(self, positions, x, residual)
        if not announced:
            print(f'[Muse prefill] mode={mode} rows={len(x)}', flush=True)
            announced = True
        normed = self.input_layernorm(x)
        if mode == 'post':
            y = attn(positions=positions, hidden_states=normed)
            r = rms_add(self.post_attention_layernorm, y, x)
            y = self.mlp(self.pre_feedforward_layernorm(r))
            return rms_add(self.post_feedforward_layernorm, y, r), r

        if transport is None:
            transport = _transport(torch)
        for proj, width in ((attn.o_proj, 1024), (self.mlp.down_proj, 4992)):
            if (proj.tp_size != 4 or not proj.input_is_parallel or not proj.reduce_results
                    or proj.bias is not None or proj.weight.dtype != torch.int8
                    or proj.weight.shape != (width, HIDDEN)):
                raise RuntimeError('expected bias-free Muse W8A8 TP4 row projections')
        if mode == 'stagger':
            attended = attn.attend(positions, normed)

            def project(span, source=normed):
                y = attn.apply_output_gate(attended[span], source[span])
                return _local(attn.o_proj, y)

            return _schedule(torch, *transport, self, x, None, rms_add, three=True, project=project)
        y = attn.before_output_projection(positions, normed)
        projected = _local(attn.o_proj, y)
        del normed, y
        return _schedule(torch, *transport, self, x, projected, rms_add, three=mode == 'three')

    cls.forward = forward


def install():
    from register_muse_glimmer_310p import on_module_imported

    mode = os.environ['MUSE_PREFILL_MODE']
    if mode not in ('post', 'pipeline', 'three', 'stagger') or os.getenv('MUSE_VECTOR_POLICY') != 'norm':
        raise ValueError('Invalid Muse prefill mode or vector policy')
    on_module_imported('vllm.model_executor.models.muse_glimmer', lambda m: _patch(m, mode))
