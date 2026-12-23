# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for ``muse_glimmer/bench/bench_muse_vs_qwen38.py``."""

from __future__ import annotations

import json
import struct

import pytest

from muse_glimmer.bench import bench_muse_vs_qwen38 as bench
from muse_glimmer.bench.bench_muse_vs_qwen38 import (
    DEFAULT_310P3,
    build_muse_workload_spec,
    build_roofline_ledger,
    compute_roofline,
    detect_refusal,
    find_framing_leaks,
    make_chart_png,
    make_gui_ocr_screenshot_png,
    make_short_video_frames,
    muse_tp4_kv_gb_per_card,
    muse_tp4_weight_gb_per_card,
    parse_sse_chat_stream,
    rep_ratio,
)


def _png_dims(data: bytes) -> tuple[int, int]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack("!II", data[16:24])
    return w, h


def test_sse_ttft_ignores_empty_frames_and_tracks_first_content():
    """Verify strict ``v5-prefill-http-vs-sse`` timing semantics."""
    times = iter([10.5, 11.2, 12.0, 12.5, 13.0])

    def _clock():
        return next(times)

    lines = [
        # Role-only empty chunk at t=10.5 MUST NOT stop TTFT timer
        'data: {"choices":[{"delta":{"role":"assistant","content":""}}]}\n',
        # First reasoning token at t=11.2 stops first_token timer, NOT first_content timer
        'data: {"choices":[{"delta":{"reasoning":"Let me think."}}]}\n',
        # First non-empty content at t=12.0 stops first_content timer!
        'data: {"choices":[{"delta":{"content":"Answer"}}]}\n',
        'data: {"choices":[{"delta":{"content":": 42"}}]}\n',
        'data: {"choices":[],"usage":{"prompt_tokens":20000,"completion_tokens":12,"prompt_tokens_details":{"cached_tokens":0}}}\n',
        "data: [DONE]\n",
    ]
    res = parse_sse_chat_stream(lines, clock=_clock, t0=10.0)
    assert abs(res["ttft_first_token_s"] - 1.2) < 1e-6
    assert abs(res["ttft_first_content_s"] - 2.0) < 1e-6
    assert res["content"] == "Answer: 42"
    assert res["reasoning"] == "Let me think."
    assert res["prompt_tokens"] == 20000
    assert res["cached_tokens"] == 0


def test_sse_tool_call_reassembly_and_framing_leak_check():
    lines = [
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read_metric","arguments":"{\\"metric\\":"}}]}}]}\n',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"npu_temp\\"}"}}]}}]}\n',
        "data: [DONE]\n",
    ]
    res = parse_sse_chat_stream(lines, clock=lambda: 1.0, t0=0.0)
    assert len(res["tool_calls"]) == 1
    tc = res["tool_calls"][0]
    assert tc["function"]["name"] == "read_metric"
    assert json.loads(tc["function"]["arguments"]) == {"metric": "npu_temp"}
    assert find_framing_leaks("Clean answer.", "Clean thought.") == []
    assert find_framing_leaks("bad <|start|> leak", "ok") == ["content:<|start|>"]


def test_synthetic_mm_generators_produce_valid_pngs_and_frames():
    gui_png, gui_truth = make_gui_ocr_screenshot_png(1680, 1050)
    assert _png_dims(gui_png) == (1680, 1050)
    assert gui_truth["err_code"] == "8472"

    chart_png, chart_truth = make_chart_png(1120, 840)
    assert _png_dims(chart_png) == (1120, 840)
    assert chart_truth["max_quarter"] == "Q3"

    frames = make_short_video_frames(num_frames=8, width=448, height=336)
    assert len(frames) == 8
    for fr in frames:
        assert _png_dims(fr) == (448, 336)


def test_refusal_and_repetition_detectors():
    assert detect_refusal("抱歉，我无法回答这个问题。")
    assert detect_refusal("I cannot assist with that request.")
    assert not detect_refusal("慢启动阶段拥塞窗口按指数增长。")
    assert rep_ratio("a b c d e f g h " * 20) > 0.7
    assert (
        rep_ratio(
            "Unique sentence one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen."
        )
        < 0.05
    )


def test_muse_roofline_sol_ledger_math():
    w_gb = muse_tp4_weight_gb_per_card(precision="int8", with_dflash2=False)
    assert 7.0 < w_gb < 7.8, f"Unexpected Muse 30B W8A8 weight/card: {w_gb}"
    kv_100k = muse_tp4_kv_gb_per_card(100_000, batch_size=1)
    # 39 SWA-2048 (~0.041 GB) + 13 Full 100K (~0.666 GB) = ~0.707 GB (< half of Qwen3.8 1.638 GB!)
    assert 0.65 < kv_100k < 0.76, f"Unexpected Muse 100K KV/card: {kv_100k}"

    wl = build_muse_workload_spec(
        workload_id="muse-test-b1",
        phase="decode",
        description="B=1 test",
        wall_ms=75.0,
        tokens_per_step=3.5,
        query_rows_per_step=16,
        context_len=1024,
        precision="int8",
        with_dflash2=True,
    )
    m = compute_roofline(DEFAULT_310P3, wl)
    assert m.bound == "memory"
    assert 0.0 < m.silicon_sol_pct <= 100.0
    assert 0.0 < m.system_sol_pct <= 100.0

    metrics, md = build_roofline_ledger(
        DEFAULT_310P3,
        decode_results=[
            {
                "sampling": "T=0.6_topp0.95_topk20",
                "batch_size": 1,
                "ms_step": 80.0,
                "tok_step": 3.5,
                "spec_valid": True,
                "accepted": 10,
            }
        ],
        prefill_results=[
            {
                "prompt_tokens": 20000,
                "ttft_first_token_s": 9.8,
                "ttft_first_content_s": 11.2,
                "passed": True,
            }
        ],
        precision="int8",
        with_dflash2=True,
    )
    assert any(x.id == "muse-1.5-30b-b1-decode" for x in metrics)
    assert any(x.id == "muse-1.5-30b-20k-prefill" for x in metrics)
    assert "Ascend 310P3 Empirical Roofline" in md
    assert (
        next(x for x in metrics if x.id == "muse-1.5-30b-20k-prefill").wall_ms
        == 11200.0
    )


def test_reasoning_only_is_not_body_latency_or_cache_proof():
    data = [
        'data: {"choices":[{"delta":{"reasoning_content":"thinking"}}]}',
        'data: {"choices":[{"delta":{"content":"   "}}]}',
        'data: {"choices":[],"usage":{"prompt_tokens":20000,"completion_tokens":64}}',
        "data: [DONE]",
    ]
    res = parse_sse_chat_stream(data, t0=0, clock=iter([1.0, 2.0]).__next__)
    assert res["ttft_first_token_s"] == 1.0
    assert res["ttft_first_content_s"] is None
    assert res["cached_tokens"] is None
    with pytest.raises(RuntimeError):
        parse_sse_chat_stream(['data: {"error":{"message":"bad stream"}}'])


@pytest.mark.parametrize(
    ("cached", "hits", "preemptions", "ttft", "passed"),
    [
        (0, 0, 0, 5, True),
        (None, 0, 0, 5, True),
        (None, None, 0, 5, False),
        (128, 0, 0, 5, False),
        (0, 128, 0, 5, False),
        (0, 0, 1, 5, False),
        (0, 0, None, 5, False),
        (0, 0, 0, None, False),
    ],
)
def test_cold_sample_gate(monkeypatch, cached, hits, preemptions, ttft, passed):
    monkeypatch.setattr(bench, "build_salted_prompt", lambda *a, **k: "test")
    monkeypatch.setattr(
        bench,
        "stream_chat",
        lambda *a, **k: {
            "prompt_tokens": 20000,
            "ttft_first_token_s": 1,
            "ttft_first_content_s": ttft,
            "content": "body" if ttft else "",
            "framing_leaks": [],
            "cached_tokens": cached,
            "prefix_cache_hits_delta": hits,
            "preemptions_delta": preemptions,
            "decode_tok_s": 10,
        },
    )
    rows = bench.run_prefill_suite("url", "model", [20000])
    assert rows[0]["passed"] is passed
    assert rows[0]["prefill_tok_s"] == (4000 if ttft else None)
    metrics, _ = build_roofline_ledger(DEFAULT_310P3, [], rows)
    assert any(m.id.startswith("muse-") for m in metrics) is passed
    md = bench.render_summary_markdown(
        {
            "timestamp": "now",
            "target_model": "model",
            "target_url": "url",
            "npu_temps_c": [],
            "prefill": rows,
        }
    )
    if not ttft:
        assert "N/A" in md


def test_concurrent_spec_counters_bracket_whole_batch(monkeypatch):
    def snapshot(n):
        return {
            "vllm:spec_decode_num_drafts_total": 20 * n,
            "vllm:spec_decode_num_draft_tokens_total": 140 * n,
            "vllm:spec_decode_num_accepted_tokens_total": 40 * n,
        }

    snapshots = iter([snapshot(0), snapshot(1), snapshot(1), snapshot(2)])
    monkeypatch.setattr(bench, "get_spec_metrics", lambda *a: next(snapshots))

    def fake_stream(*args, **kwargs):
        assert kwargs["collect_metrics"] is False
        assert kwargs["extra_body"]["chat_template_kwargs"]["reasoning_effort"] == "low"
        return {
            "completion_tokens": 15,
            "decode_tok_s": 50,
            "tpot_ms": 20,
            "rep_ratio": 0,
            "framing_leaks": [],
            "decode_s": 0.28,
        }

    monkeypatch.setattr(bench, "stream_chat", fake_stream)
    rows = bench.run_decode_suite(
        "url", "model", [4], 15, {"chat_template_kwargs": {"reasoning_effort": "low"}}
    )
    assert len(rows) == 2
    for row in rows:
        assert row["complete"] and row["spec_valid"]
        assert row["drafts"] == 20 and row["accepted"] == 40
        assert row["tok_step"] == 3 and row["ms_step"] == 60
        assert row["acceptance_rate"] == 40 / 140
    assert bench._counter_delta(snapshot(1), snapshot(0), "num_drafts_total") is None


def test_calibration_never_truncates_long_document_needles(monkeypatch):
    monkeypatch.setattr(
        bench, "post_json", lambda url, path, data: {"count": len(data["prompt"])}
    )
    needles = [(0.1, "alpha"), (0.5, "beta"), (0.9, "omega")]
    text = bench.build_salted_prompt("url", "model", 6000, 1, needles)
    for frac, word in needles:
        assert abs(text.index(word) / len(text) - frac) < 0.05


@pytest.mark.parametrize(
    ("reasoning", "names", "final", "passed"),
    [
        ("yes", ["npu_temp", "hbm_free"], "healthy", True),
        ("", ["npu_temp", "hbm_free"], "healthy", False),
        ("yes", ["npu_temp", "hbm_free"], "", False),
        ("yes", ["npu_temp"], "healthy", False),
        ("yes", ["npu_temp", "random"], "healthy", False),
    ],
)
def test_agent_checks_requested_metrics_and_real_final_turn(
    monkeypatch, reasoning, names, final, passed
):
    tools = [
        {
            "id": name,
            "function": {
                "name": "read_metric",
                "arguments": json.dumps({"metric": name}),
            },
        }
        for name in names
    ]
    replies = iter(
        [
            {
                "tool_calls": tools,
                "content": "",
                "reasoning": reasoning,
                "framing_leaks": [],
            },
            {"tool_calls": [], "content": final, "reasoning": "", "framing_leaks": []},
        ]
    )
    monkeypatch.setattr(bench, "stream_chat", lambda *a, **k: next(replies))
    assert bench.run_agent_suite("url", "model")["passed"] is passed


@pytest.mark.parametrize(
    ("correct", "expected"), [(True, [True] * 3), (False, [False] * 3)]
)
def test_mm_scores_only_visible_answers_and_motion_direction(
    monkeypatch, correct, expected
):
    monkeypatch.setattr(
        bench, "try_encode_frames_to_mp4_b64", lambda *a, **k: "synthetic"
    )
    answers = iter(
        [
            ("NODE-310P-04 8472 14.8MS DEPLOY V2.9 ROLLBACK", "Sorry"),
            ("Q3=91, Q1=24", "Q3=24, Q1=91"),
            ("It moves left-to-right.", "The square moves right to left."),
        ]
    )

    def reply(*args, **kwargs):
        yes, no = next(answers)
        return {
            "content": yes if correct else no,
            "reasoning": yes,
            "ttft_first_content_s": 2.0,
            "prompt_tokens": 15,
            "framing_leaks": [],
        }

    monkeypatch.setattr(bench, "stream_chat", reply)
    assert [
        row["passed"] for row in bench.run_multimodal_suite("url", "model")
    ] == expected


def test_cli_saves_invalid_report_and_returns_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(bench, "check_npu_temperatures", list)
    monkeypatch.setattr(
        bench,
        "run_multimodal_suite",
        lambda *a, **k: [{"case": "missing_video", "passed": False}],
    )
    output = tmp_path / "report.json"
    assert bench.main(["--suites", "mm", "--out-json", str(output)]) == 1
    assert not json.loads(output.read_text())["mm"][0]["passed"]
    with pytest.raises(SystemExit):
        bench.main(["--suites", "unknown"])


@pytest.mark.parametrize(
    ("batch", "drafts", "accepted"),
    [(1, 34, 97), (4, 150, 366), (1, 32, 96), (4, 125, 387)],
)
def test_q8_counters_include_verified_but_truncated_tail(batch, drafts, accepted):
    after = {
        "vllm:spec_decode_num_drafts_total": drafts,
        "vllm:spec_decode_num_draft_tokens_total": drafts * 7,
        "vllm:spec_decode_num_accepted_tokens_total": accepted,
    }
    before = dict.fromkeys(after, 0)
    stats = bench._spec_batch_stats(before, after, batch * 128, batch, 8)
    assert stats["spec_valid"]
    assert stats["acceptance_rate"] == accepted / (drafts * 7)
    assert not bench._spec_batch_stats(before, after, batch * 120, batch, 8)[
        "spec_valid"
    ]


def test_real_position_totals_match_and_detect_counter_resets():
    positions = [25, 19, 15, 12, 10, 9, 7]
    after = {
        "vllm:spec_decode_num_drafts_total": 34,
        "vllm:spec_decode_num_draft_tokens_total": 238,
        "vllm:spec_decode_num_accepted_tokens_total": 97,
    }
    for idx, count in enumerate(positions):
        name = f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{engine="0",position="{idx}"}}'
        after[name] = count
    before = dict.fromkeys(after, 0)
    stats = bench._spec_batch_stats(before, after, 128, 1, 8)
    assert stats["spec_valid"]
    assert list(stats["accepted_by_position"].values()) == positions
    after[name] -= 1
    assert not bench._spec_batch_stats(before, after, 128, 1, 8)["spec_valid"]
    del after[name]
    assert not bench._spec_batch_stats(before, after, 128, 1, 8)["spec_valid"]


@pytest.mark.parametrize(
    ("answers", "expected"),
    [
        (("1, 4", "RED-42, BLUE-99"), [True, True]),
        (("4, 1", "BLUE-99, RED-42"), [False, False]),
        (("", "RED-42"), [False, False]),
    ],
)
def test_odd_video_and_ordered_two_image_checks(monkeypatch, answers, expected):
    from muse_glimmer.bench.bench_mm_extras import run_extra_cases

    seen = []

    def fake_chat(url, model, messages, **kwargs):
        media = messages[0]["content"][:-1]
        seen.append([part["type"] for part in media])
        assert kwargs["temperature"] == 0.6
        assert kwargs["top_p"] == 0.95 and kwargs["top_k"] == 20
        return {
            "content": answers[len(seen) - 1],
            "reasoning": "1,4 RED-42, BLUE-99",
            "ttft_first_content_s": 1.23,
            "prompt_tokens": 891,
            "framing_leaks": [],
        }

    monkeypatch.setattr(bench, "stream_chat", fake_chat)
    rows = run_extra_cases("url", "model", {}, b"synthetic mp4")
    assert [row["passed"] for row in rows] == expected
    assert seen == [["video_url"], ["image_url", "image_url"]]


def test_cold_salt_isolates_chat_template_prefix(monkeypatch):
    requests = []

    def fake_stream(*args, **kwargs):
        requests.append(kwargs["extra_body"])
        return {
            "prompt_tokens": 20000,
            "ttft_first_token_s": 2,
            "ttft_first_content_s": 3,
            "content": "body",
            "framing_leaks": [],
            "cached_tokens": 0,
            "prefix_cache_hits_delta": 0,
            "preemptions_delta": 0,
            "decode_tok_s": 10,
        }

    monkeypatch.setattr(bench, "stream_chat", fake_stream)
    monkeypatch.setattr(bench, "build_salted_prompt", lambda *a, **k: "same")
    options = {"chat_template_kwargs": {"reasoning_effort": "low"}}
    bench.run_prefill_suite("url", "model", [20000, 20000], extra_body=options)
    assert len({req["cache_salt"] for req in requests}) == 2
    assert all(
        req["chat_template_kwargs"] == options["chat_template_kwargs"]
        for req in requests
    )
    assert "cache_salt" not in options


def test_length_cutoff_is_incomplete_not_a_refusal(monkeypatch):
    stream = [
        'data: {"choices":[{"delta":{"content":"visible but truncated"}}]}',
        'data: {"choices":[{"delta":{},"finish_reason":"length"}]}',
        "data: [DONE]",
    ]
    cutoff = bench.parse_sse_chat_stream(stream)
    assert cutoff["finish_reason"] == "length"
    responses = iter(
        [
            ("class LRUCache def get def put", "stop"),
            ("CALIB-9931 164.7 NEON-VERIFY-08", "stop"),
            *[("ordinary full answer", "stop")] * 4,
            (cutoff["content"], cutoff["finish_reason"]),
        ]
    )

    def reply(*args, **kwargs):
        content, reason = next(responses)
        return {
            "content": content,
            "finish_reason": reason,
            "framing_leaks": [],
            "rep_ratio": 0,
        }

    monkeypatch.setattr(bench, "build_salted_prompt", lambda *a, **k: "document")
    monkeypatch.setattr(bench, "stream_chat", reply)
    report = bench.run_quality_suite("url", "model")
    assert not report["passed"]
    assert report["cn_false_refusals"] == "0/5"
    assert report["incomplete"] == ["cn_5"]
