"""Opt-in MiniCPM-o 5.5 TP4 operators. Importing never loads a DSO or opens an NPU.

Use load_ops(directory) before compiling/capturing a model. In vLLM workers
install() also redirects exactly the supported Qwen3NextAttention geometry
when O55_CANVAS_310P=1. The standalone route op is not a MoE runner patch.
"""
from __future__ import annotations

import ctypes as ct
import functools
import logging
import os
from pathlib import Path

import torch

_LOG = logging.getLogger(__name__)
_LIB = None
_DIR = None
_CANVAS = None
_MOE = None


def build_cos_sin(length: int = 262144) -> torch.Tensor:
    """[P,64] FP32 CPU table, NeoX cos[32] then sin[32]. No NPU FP32 GEMM."""
    if not 1 <= length <= 1048576:
        raise ValueError('invalid number of rotary positions')
    freq = 1.0 / (1.e7 ** (torch.arange(32, device='cpu', dtype=torch.float32) / 32))
    theta = torch.arange(length, device='cpu', dtype=torch.float32)[:, None] * freq
    return torch.cat([theta.cos(), theta.sin()], dim=1)


def _bind(dso, name, ptrs, scalars):
    fn = getattr(dso, name)
    fn.argtypes = [ct.c_void_p] * ptrs + scalars
    fn.restype = ct.c_int


def load_ops(directory=None, *, moe=True):
    """One-time DSO + opaque torch.library registration, before graph capture."""
    global _LIB, _DIR, _CANVAS, _MOE
    root = Path(directory or os.getenv('O55_KERNEL_DIR') or Path(__file__).with_name('build')).resolve()
    if _DIR is not None and root != _DIR:
        raise RuntimeError('restart the worker before changing MiniCPM kernels')
    u = ct.c_uint32
    if _CANVAS is None:
        dso = ct.CDLL(str(root / 'libo55_canvas.so'))
        _bind(dso, 'launch_o55_canvas', 10, [u]*3)
        _bind(dso, 'launch_o55_gate', 4, [u])
        _CANVAS = dso
        _DIR = root
    if moe and _MOE is None:
        dso = ct.CDLL(str(root / 'libo55_moe.so'))
        _bind(dso, 'launch_moe_routing_fused_fp16', 7, [u]*5 + [ct.c_float, u])
        _MOE = dso
    if _LIB is not None:
        return
    # Keep handles alive for the process lifetime. Meta kernels preserve
    # symbolic M. All validation/data_ptr/ctypes code runs outside Dynamo.
    lib = torch.library.Library('o55_310p', 'DEF')
    for schema, implementation, meta in (
        ('canvas_qkv(Tensor qkv, Tensor qw, Tensor kw, Tensor cs, Tensor positions)'
         ' -> (Tensor, Tensor, Tensor, Tensor)', _canvas, _canvas_empty),
        ('output_gate(Tensor attn, Tensor gate) -> Tensor', _gate, _gate_empty),
        ('route_top8(Tensor x, Tensor logits) -> (Tensor, Tensor, Tensor, Tensor)',
         _route, _route_empty),
    ):
        lib.define(schema)
        name = schema.partition('(')[0]
        lib.impl(name, implementation, 'PrivateUse1')
        lib.impl(name, meta, 'Meta')
    _LIB = lib
    _LOG.info('[O55-310P] native operators loaded from %s', root)


def _check(tensor, device, shape, dtype=torch.float16, *, position=False):
    import torch_npu
    if tensor.device != device or tensor.shape != shape or tensor.dtype != dtype:
        raise ValueError(f'expected {shape} {dtype} on {device}, got {tensor.shape} '
                         f'{tensor.dtype} on {tensor.device}')
    # A logical contiguous tensor can still have physical FRACTAL_NZ storage.
    if (not position and not tensor.is_contiguous()) or torch_npu.get_npu_format(tensor) not in (0, 2):
        raise ValueError('expected plain row-major ND allocation')
    if tensor.data_ptr() % 32:
        raise ValueError('unaligned backing storage')


def _device(x):
    if x.device.type != 'npu' or x.device.index != torch.npu.current_device():
        raise ValueError('the current stream must belong to the input NPU')
    return x.device


def _launch(fn, tensors, *scalars):
    args = [t.data_ptr() for t in tensors]
    # TASK_QUEUE_ENABLE=1: retrieving .npu_stream drains any queued Torch
    # operations. Never cache it, even inside microbenchmarks or capture.
    rc = fn(int(torch.npu.current_stream().npu_stream), *args, *scalars)
    if rc:
        raise RuntimeError(f'{fn.__name__} failed: {rc}')


def _position_stride(pos, rows):
    if pos.ndim == 1 and pos.shape[0] == rows and pos.stride(0) == 1:
        return 0
    if (pos.ndim == 2 and pos.shape == (3, rows) and pos.stride(1) == 1
            and rows <= pos.stride(0) <= 1048576):
        return pos.stride(0)
    raise ValueError('positions must be [M] or [3,M] T/H/W, with unit token stride')


def _canvas_empty(qkv, qw, kw, cs, positions):
    return tuple(qkv.new_empty((qkv.shape[0], n)) for n in (1024, 256, 256, 1024))


def _canvas(qkv, qw, kw, cs, positions):
    dev = _device(qkv)
    rows = qkv.shape[0]
    if not 1 <= rows <= 262144 or not 1 <= cs.shape[0] <= 1048576:
        raise ValueError('invalid row or rotary extent')
    _check(qkv, dev, (rows, 2560))
    for w in (qw, kw):
        _check(w, dev, (256,))
    _check(cs, dev, (cs.shape[0], 64), torch.float32)
    stride = _position_stride(positions, rows)
    _check(positions, dev, positions.shape, torch.int64, position=True)
    out = _canvas_empty(qkv, qw, kw, cs, positions)
    _launch(_CANVAS.launch_o55_canvas, (qkv, qw, kw, cs, positions, *out), rows, cs.shape[0], stride)
    return out


def _gate_empty(attn, gate):
    return attn.new_empty(attn.shape)


def _gate(attn, gate):
    dev = _device(attn)
    rows = attn.shape[0]
    if not 1 <= rows <= 262144:
        raise ValueError('invalid number of rows')
    for t in (attn, gate):
        _check(t, dev, (rows, 1024))
    out = _gate_empty(attn, gate)
    _launch(_CANVAS.launch_o55_gate, (attn, gate, out), rows)
    return out


def _route_empty(x, logits):
    m = x.shape[0]
    return (x.new_empty((m*8, 2048)), x.new_empty((m*8,), dtype=torch.int32),
            x.new_empty((256,), dtype=torch.int64), x.new_empty((m, 8)))


def _route(x, logits):
    if _MOE is None:
        raise RuntimeError('load_ops(moe=True) required')
    dev = _device(x)
    m = x.shape[0]
    if not 1 <= m <= 32:
        raise ValueError('routing is decode-only (1..32 rows)')
    _check(x, dev, (m, 2048))
    _check(logits, dev, (m, 256))
    sx = x.new_empty((m*8, 2048))
    idx = x.new_empty((m*8,), dtype=torch.int32)
    groups = x.new_empty((256,), dtype=torch.int64)
    # Odd M needs 8 extra half lanes for the final whole 32 B DMA.
    padded = ((m+1)//2)*16
    weights = x.new_empty((padded,))
    _launch(_MOE.launch_moe_routing_fused_fp16, (x, logits, sx, idx, groups, weights),
            m, 2048, 256, 8, 1, 1.0, padded)
    return sx, idx, groups, weights[:m*8].view(m, 8)


def canvas_qkv(qkv, qw, kw, cos_sin, positions):
    return torch.ops.o55_310p.canvas_qkv(qkv, qw, kw, cos_sin, positions)


def output_gate(attn, gate):
    return torch.ops.o55_310p.output_gate(attn, gate)


def route_top8(x, logits):
    return torch.ops.o55_310p.route_top8(x, logits)


def _matches(layer):
    cfg = layer.config
    rope = getattr(cfg, 'rope_parameters', None) or {}
    return (getattr(cfg, 'model_type', None) == 'qwen3_5_moe_text'
            and cfg.hidden_size == 2048 and cfg.num_hidden_layers == 40
            and cfg.num_attention_heads == 16 and cfg.num_key_value_heads == 2
            and cfg.vocab_size == 248168 and cfg.rms_norm_eps == 1.e-6
            and layer.num_heads == 4 and layer.num_kv_heads == 1 and layer.head_dim == 256
            and layer.attn_output_gate and not layer.use_fused_output_gate
            and layer.rotary_emb.is_neox_style and layer.rotary_emb.rotary_dim == 64
            and rope.get('mrope_interleaved') and list(rope.get('mrope_section', [])) == [11, 11, 10]
            and rope.get('rope_theta') == 10000000 and rope.get('rope_type') == 'default'
            and 0 < cfg.max_position_embeddings <= 1048576)


@functools.lru_cache(maxsize=4)
def _table(device, length):
    return build_cos_sin(length).to(device)


def install():
    """Call in each worker after imports but *before* constructing the model."""
    if os.getenv('O55_CANVAS_310P') != '1':
        return False
    from vllm.model_executor.models.qwen3_next import Qwen3NextAttention as cls
    if getattr(cls, '_o55_canvas_installed', False):
        return True
    load_ops(moe=False)
    original_init, original_forward = cls.__init__, cls.forward

    @functools.wraps(original_init)
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._o55_table = None
        if _matches(self):
            w = self.q_norm.weight
            if w.device.type == 'npu' and w.dtype == torch.float16:
                self._o55_table = _table(w.device, self.config.max_position_embeddings)
                _LOG.info('[O55-310P] enabled TP4 canvas projection + output gate for %s',
                          kwargs.get('prefix'))

    @functools.wraps(original_forward)
    def forward(self, positions, hidden_states):
        table = getattr(self, '_o55_table', None)
        if table is None:
            return original_forward(self, positions, hidden_states)
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v, gate = canvas_qkv(qkv, self.q_norm.weight, self.k_norm.weight, table, positions)
        y = output_gate(self.attn(q, k, v), gate)
        return self.o_proj(y)[0]

    cls.__init__, cls.forward = init, forward
    cls._o55_canvas_installed = True
    return True
