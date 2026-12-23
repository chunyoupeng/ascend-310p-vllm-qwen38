# SPDX-License-Identifier: Apache-2.0
"""Offline tests for the graph benchmark's stricter latency gate."""

from contextlib import nullcontext
from unittest.mock import Mock, patch

from muse_glimmer.tests import bench_muse_graph as graph


def _run(body, temps):
    bench = Mock()
    bench.check_npu_temperatures.return_value = temps
    bench.build_salted_prompt.return_value = "irrelevant document"
    bench.http_post.return_value = nullcontext([])
    bench.parse_sse_chat_stream.return_value = dict(
        content=body,
        completion_tokens=20,
        prompt_tokens=20001,
        ttft_first_token_s=2.0,
        ttft_first_content_s=4.0,
        cached_tokens=0,
        total_s=5.0,
    )
    bench._counter_delta.return_value = 0
    with patch.object(graph.secrets, "randbelow", return_value=619834):
        result = graph.cold(bench, 20000, 0)
    request = bench.http_post.call_args.args[2]
    assert request["temperature"] == 0.6
    assert request["top_k"] == 20 and request["top_p"] == 0.95
    assert request["stream"] and request["stream_options"]["include_usage"]
    return result


def test_no_body_means_no_body_latency():
    result = _run(" ", [53] * 4)
    assert result["ttft_delta_s"] == 2
    assert result["ttft_body_s"] is None
    assert not result["recalled"]


def test_recall_and_thermal_guard():
    result = _run("719834\n", [50, 51, 59, 50])
    assert result["cooled"] and result["recalled"]
    assert graph.cold_passed(result)
    assert not graph.cold_passed(dict(result, cached=None))
    assert not graph.cold_passed(dict(result, preemptions=None))
    assert not graph.cold_passed(dict(result, prefix_hits=None))
    assert result["ttft_body_s"] == 4
    assert not _run("719834", [50, 51, 60, 50])["cooled"]
    assert not _run("719834", [])["cooled"]


def test_profile_excludes_nested_calls():
    from muse_glimmer.csrc import profile_plugin

    timer = profile_plugin.Timings(lambda: None)
    child = timer.measure("child", lambda: 1)
    parent = timer.measure("parent", child)
    with patch.object(
        profile_plugin.time, "perf_counter", side_effect=[1.0, 2.0, 4.0, 6.0]
    ):
        assert parent() == 1
    assert timer.seconds == {"parent": 3.0, "child": 2.0}
    assert timer.calls == {"parent": 1, "child": 1}


def test_numa_layout_requires_full_local_partition():
    from muse_glimmer.csrc.numa_plugin import _cpus

    nodes = ("0-31", "32-63")
    masks = [_cpus(i, set(range(64)), nodes) for i in range(4)]
    assert masks == [set(range(x, x + 12)) for x in (2, 18, 34, 50)]
    assert _cpus(1, set(range(20)), nodes) is None
    assert _cpus(1, set(range(64)), ("0-63",)) is None
    assert _cpus(4, set(range(64)), nodes) is None
