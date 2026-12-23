# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest

from muse_glimmer.bench.bench_wave_20k import verify_ranks
from muse_glimmer.csrc.wave_runtime import local_batch, transfers


ROWS = (6912, 6912, 6176)


def test_only_local_queries_use_workspace():
    req = NS(req_id='q', num_computed_tokens=0, prompt_token_ids=list(range(20000)), mm_features=[])
    full = NS(scheduled_new_reqs=[req], num_scheduled_tokens={'q': 20000},
              total_num_scheduled_tokens=20000, scheduled_spec_decode_tokens={})
    local = local_batch(full, req, sum(ROWS[:2]), ROWS[-1])
    assert local.scheduled_new_reqs[0].num_computed_tokens == 13824
    assert local.scheduled_new_reqs[0].prompt_token_ids is req.prompt_token_ids
    assert local.num_scheduled_tokens == {'q': 6176}
    assert local.total_num_scheduled_tokens == 6176
    assert req.num_computed_tokens == 0
    assert full.total_num_scheduled_tokens == 20000
    assert full.num_scheduled_tokens == {'q': 20000}
    with pytest.raises(RuntimeError):
        local_batch(full, req, 13824, 6144)
    req.num_computed_tokens = 128
    with pytest.raises(RuntimeError):
        local_batch(full, req, 13824, 6176)


def test_received_ranges_exactly_cover_causal_history():
    for i in range(52):
        assert transfers('A', ROWS, i) == {}
        for rank, role in enumerate('BC', 1):
            boundary = sum(ROWS[:rank])
            packets = transfers(role, ROWS, i)
            cursor = 0 if i % 4 == 3 else boundary - 2048
            for src, (start, count) in packets.items():
                j = 'ABC'.index(src)
                assert start == cursor and sum(ROWS[:j]) <= start
                assert start + count == sum(ROWS[:j + 1])
                cursor += count
            assert cursor == boundary


def test_rank_checks_fail_closed():
    row = dict(session='test', partitions=ROWS, audit=True)
    logs = [dict(role=role, session='test', rank=rank, kv=str(rank // 2), layers=52,
                 start=sum(ROWS[:i]), rows=ROWS[i])
            for i, role in enumerate('ABC') for rank in range(4)]
    assert verify_ranks(row, logs) == logs
    for bad in (logs[:-1], logs + logs[:1], logs[1:] + [logs[-1]],
                [dict(logs[0], layers=51), *logs[1:]], [dict(logs[0], start=1), *logs[1:]],
                [dict(logs[0], kv='wrong'), *logs[1:]], [dict(r, kv='same') for r in logs]):
        with pytest.raises(ValueError):
            verify_ranks(row, bad)
