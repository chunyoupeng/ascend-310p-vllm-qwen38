# SPDX-License-Identifier: Apache-2.0
"""Opt-in, packed conv output for v9_halfstate's validated B1 TP4 halves.

Set QWEN38_V10_CONV_LIB to the absolute path of the new library before
importing v9_halfstate. Unset it to disable. Keep the v8 library for
ordinary calls, the whole() reference, and disabled mode.
"""
import ctypes
import logging
import os
from functools import lru_cache

_HITS = set()


@lru_cache(None)
def _load(path):
    if not os.path.isabs(path):
        raise ValueError('QWEN38_V10_CONV_LIB must be an absolute path')
    lib = ctypes.CDLL(path)
    fn = lib.launch_gdn_v10_conv_qkv
    fn.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_uint32] * 4
    fn.restype = ctypes.c_int
    ckpt = getattr(lib, 'launch_gdn_v10_conv_qkv_ckpt', None)
    if ckpt is not None:
        ckpt.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_uint32] * 5 + [ctypes.c_void_p]
        ckpt.restype = ctypes.c_int
    fn._ckpt = ckpt
    return fn


def qkv(core, x, warm, *, ckpt_row: int = 0, ckpt_slot=None):
    """Return the same three contiguous views as rearrange_mixed_qkv."""
    path = os.getenv('QWEN38_V10_CONV_LIB')
    n = x.shape[0]
    args = x, core.w, core.conv, core.idx, warm
    kw = {'ckpt_row': ckpt_row, 'ckpt_slot': ckpt_slot} if ckpt_row else {}
    if not path or not (128 <= n <= 2048):
        return core.layer.rearrange_mixed_qkv(core.cv.launch(core.fn, *args, **kw))
    # _Core has already checked the ABI and metadata for this view. Only
    # the destination layout changes; never replay after updating conv state.
    flat = core.cv.launch(_load(path), *args, **kw).view(-1)
    if n not in _HITS:
        logging.getLogger(__name__).warning('[V10-CONV] packed rows=%d pitch=%d', n, x.stride(0))
        _HITS.add(n)
    size = n * 512
    return (flat[:size].view(1, n, 4, 128), flat[size:2*size].view(1, n, 4, 128),
            flat[2*size:].view(1, n, 12, 128))
