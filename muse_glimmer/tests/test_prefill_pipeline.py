# SPDX-License-Identifier: Apache-2.0
from contextlib import contextmanager
from types import SimpleNamespace as NS

import pytest
import torch

from muse_glimmer.csrc import prefill_pipeline as pipe


@pytest.mark.parametrize('rows,expected', [(512, False), (1024, True), (3616, True),
                                           (4096, True), (4095, False), (4128, False),
                                           (8192, False), (8224, False)])
def test_only_single_aligned_prefill(rows, expected):
    md = NS(attn_state=NS(name='ChunkedPrefill'), num_actual_tokens=rows,
            max_query_len=rows, actual_seq_lengths_q=[rows], seq_lens=[20000])
    assert pipe.eligible(rows, md) is expected
    assert pipe.eligible(rows, md, wide=True) is (expected or 4096 < rows <= 8192)
    assert not pipe.eligible(rows, None)
    md.seq_lens = [1, 20000]
    assert not pipe.eligible(rows, md)
    md.seq_lens = [20000]
    md.attn_state.name = 'SpecDecoding'
    assert not pipe.eligible(rows, md)
    md.attn_state.name = 'PrefillNoCache'
    md.num_actual_tokens -= 1
    assert not pipe.eligible(rows, md)


@pytest.mark.parametrize('rows', [1024, 2048, 3616, 4096, 6912, 8192])
@pytest.mark.parametrize('three,stagger', [(False, False), (True, False), (True, True)])
def test_schedule_preserves_residual_and_fences(rows, three, stagger):
    # Use narrow CPU tensors as sentinels; only the real transport needs 6656 columns.
    trace = []
    main = object()
    side = NS(wait_event=lambda e: trace.append(('wait', e.index)))
    current = [main]
    events = iter([-2, -1, 0, 1, 2] if stagger else [0, 1, 2])

    class Event:
        def record(self, stream):
            assert stream is main and current[0] is main
            self.index = next(events)
            trace.append(('record', self.index))

    @contextmanager
    def stream(s):
        assert current[0] is main and s is side
        current[0] = s
        try:
            yield
        finally:
            current[0] = main

    runtime = NS(empty_like=torch.empty_like, npu=NS(current_stream=lambda: current[0],
                                                  stream=stream, Event=Event))
    x = torch.arange(rows * 2, dtype=torch.float32).view(rows, 2) / 32
    ref = x.clone()
    y = x + 1
    copies = []

    def reduce(dst, src):
        assert current[0] is (side if stagger or copies else main)
        copies.append(src.clone())
        trace.append(('reduce', len(copies)))
        dst.copy_(4 * src)

    def add(scale, src, residual, out):
        assert current[0] is main
        out.copy_(scale * src + residual)

    layer = NS(post_attention_layernorm=2, post_feedforward_layernorm=3,
               pre_feedforward_layernorm=lambda a: a + 1,
               mlp=NS(gate_up_proj=lambda a: (a * 2, None), act_fn=lambda a: a + 5,
                      down_proj=NS(quant_method=NS(apply=lambda layer, a, bias: a * 3))))
    result, residual = pipe._schedule(runtime, side, reduce, layer, x, None if stagger else y,
                                      add, three=three, project=y.__getitem__ if stagger else None)
    expected = x + 8 * y
    assert torch.equal(x, ref)
    assert torch.equal(residual, expected)
    assert torch.equal(result, expected + 36 * (2 * (expected + 1) + 5))
    assert all(512 <= len(t) <= 4096 and len(t) % 16 == 0 for t in copies)
    head = [('reduce', 1), ('record', 0), ('reduce', 2), ('record', 1)]
    if stagger:
        head = [('record', -2), ('record', -1), ('wait', -2), ('reduce', 1),
                ('record', 0), ('wait', -1), ('reduce', 2), ('record', 1)]
    if three and rows >= 2048:
        assert torch.equal(torch.cat(copies[:3]), y)
        assert trace == head + [('reduce', 3), ('wait', 0), ('reduce', 4), ('record', 2),
                                ('wait', 1), ('reduce', 5), ('wait', 2), ('reduce', 6)]
    else:
        assert torch.equal(torch.cat(copies[:2]), y)
        assert trace == head + [('wait', 0), ('reduce', 3), ('wait', 1), ('reduce', 4)]
    with pytest.raises(RuntimeError, match='distinct'):
        pipe._schedule(runtime, main, reduce, layer, x, y, add)
