# SPDX-License-Identifier: Apache-2.0
"""Optional pure-DMA replacement for WY pack/scatter in a lab copy of v5.

Use the accompanying gdn_ascendc_27b.py in the isolated overlay and set
QWEN38_V8_MERGE_LIB to the experimental .so. Do not patch the release directory.
No torch imports or DSO load unless the fast path fires.
"""
import ctypes
import os
from functools import lru_cache

_PATH = os.getenv('QWEN38_V8_MERGE_LIB')
_HITS = set()


def enabled(batch_size, rows, num_states, num_v_heads, blocks):
    return bool(_PATH and batch_size == num_states == 1 and num_v_heads == 12
                and ((rows, blocks) in ((4096, 768), (3584, 672))
                     or (os.getenv('QWEN38_V9_HALF') == '1'
                         and (rows, blocks) in ((2048, 384), (1792, 336)))))


@lru_cache(None)
def _load(path):
    if not path or not os.path.isabs(path):
        raise ValueError('QWEN38_V8_MERGE_LIB must be an absolute path')
    launch = ctypes.CDLL(path).launch_gdn_v8_merge
    launch.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_uint32] * 2
    launch.restype = ctypes.c_int
    return launch


def merge(a, path=None, trace=None):
    """Merge an owned, freshly produced diagonal solve buffer in place."""
    import torch
    import torch_npu

    n = a.shape[0]
    if (n not in (336, 384, 672, 768) or a.shape != (n, 64, 64) or a.device.type != 'npu'
            or a.dtype != torch.float16 or a.requires_grad):
        raise ValueError('expected FP16 NPU diagonal-solve output')
    launch = _load(path or _PATH)

    def stream():
        # Resolve the raw stream after each pair of BMM submissions, as in v5.
        return int(torch.npu.current_stream().npu_stream)

    def ptr(t):
        if t is None:
            return None
        if (t.dtype != torch.float16 or not t.is_contiguous() or t.data_ptr() % 32
                or torch_npu.get_npu_format(t) not in (0, 2)):
            raise ValueError('WY merge requires aligned contiguous FP16 ND storage')
        return t.data_ptr()

    buf = ptr(a)
    merged = None
    for stage, shape in enumerate(((2*n, 16, 16), (n, 32, 32))):
        d0, d1, off = (a.new_empty(shape) for _ in range(3))
        if launch(stream(), buf, ptr(d0), ptr(d1), ptr(off), ptr(merged), n, stage):
            raise RuntimeError(f'v8 WY pack stage {stage} failed')
        # Preserve original batch order, parenthesization, FP16 rounding and shapes.
        merged = torch.bmm(torch.bmm(d1, off), d0)
        if trace is not None:
            trace.extend((d0, d1, off, merged))
    if launch(stream(), buf, None, None, None, ptr(merged), n, 2):
        raise RuntimeError('v8 WY scatter failed')
    if n not in _HITS:
        _HITS.add(n)
        print(f'[V8-MERGE] hit blocks={n}', flush=True)
    return a
