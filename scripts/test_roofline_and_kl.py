#!/usr/bin/env python3
"""Unit tests for scripts/roofline_310p.py and scripts/token_forcing_kl.py."""
from __future__ import annotations

import http.server
import json
import math
import socketserver
import sys
import threading
from pathlib import Path
from typing import Any, Dict

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import roofline_310p as rf  # noqa: E402
import token_forcing_kl as tfkl  # noqa: E402


# ---------------------------------------------------------------------------
# Roofline / STREAM MBU / SOL% tests
# ---------------------------------------------------------------------------


def test_default_workloads_roofline_invariants() -> None:
    metrics = [rf.compute_roofline(rf.DEFAULT_310P3, wl) for wl in rf.VERIFIED_WORKLOADS]
    assert len(metrics) >= 6

    by_id = {m.id: m for m in metrics}
    short = by_id["qwen38-v12-b1-short"]
    assert short.bound == "memory"
    assert 50.0 < short.mbu_stream_pct < 65.0
    assert short.mbu_spec_pct < short.mbu_stream_pct
    assert short.silicon_sol_pct < short.system_sol_pct <= 100.0
    assert math.isclose(
        short.hbm_floor_stream_ms + short.shm_ar_ms + short.residual_bubble_ms,
        short.wall_ms,
        rel_tol=1e-6,
    )

    prefill = by_id["qwen38-v12-20k-prefill"]
    assert prefill.bound == "compute"
    assert prefill.compute_floor_emp_ms > prefill.hbm_floor_stream_ms
    assert prefill.throughput_tok_s > 2000.0

    quest = by_id["qwen38-v12-b1-100k-quest"]
    dense = by_id["qwen38-v11-b1-100k-dense"]
    assert quest.total_hbm_gb_per_card < dense.total_hbm_gb_per_card
    assert quest.wall_ms < dense.wall_ms


def test_roofline_cli_markdown_and_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    hw_file = tmp_path / "hw.json"
    hw_file.write_text(json.dumps({"empirical_stream_gbps": 170.0}), encoding="utf-8")

    out_md = tmp_path / "report.md"
    rc = rf.main(["--report", "--hw-json", str(hw_file), "--out", str(out_md)])
    assert rc == 0
    md_text = out_md.read_text(encoding="utf-8")
    assert "170.0 GB/s" in md_text
    assert "`qwen38-v12-b1-short`" in md_text
    assert "`qwen4-v4-b1-decode`" in md_text

    rc_json = rf.main(["--report", "--filter", "qwen4", "--format", "json"])
    assert rc_json == 0
    captured = capsys.readouterr().out
    # Last printed JSON starts at the second output block
    json_start = captured.index("{")
    data = json.loads(captured[json_start:])
    assert len(data["workloads"]) == 1
    assert data["workloads"][0]["id"] == "qwen4-v4-b1-decode"


# ---------------------------------------------------------------------------
# Token-Forcing Logprob Parity & KL tests
# ---------------------------------------------------------------------------


def test_parity_bitwise_exact_zero_kl() -> None:
    rec = tfkl.TokenLogprobRecord(
        prompt_id="p0",
        prompt="hello world",
        tokens=["<bos>", "hello", " world"],
        token_logprobs=[None, -0.5, -1.25],
        top1_tokens=[None, "hello", " world"],
    )
    summary = tfkl.compute_logprob_parity([rec], [rec])
    assert summary.num_tokens == 2
    assert summary.nonfinite_count == 0
    assert summary.max_abs_diff == 0.0
    assert summary.mean_abs_diff == 0.0
    assert summary.k1_kl == 0.0
    assert summary.k3_kl == 0.0
    assert summary.rel_l2 == 0.0
    assert summary.top1_exact_rate == 1.0


def test_parity_shifted_logprobs_and_gates() -> None:
    ref = tfkl.TokenLogprobRecord(
        prompt_id="p0",
        prompt="deploy service",
        tokens=["<bos>", "deploy", " service", " now"],
        token_logprobs=[None, -1.0, -2.0, -3.781],
        top1_tokens=[None, "deploy", " service", "call"],
    )
    # Simulate the in_proj_ba +2.71 nat refusal shift on token 3
    cand = tfkl.TokenLogprobRecord(
        prompt_id="p0",
        prompt="deploy service",
        tokens=["<bos>", "deploy", " service", " now"],
        token_logprobs=[None, -1.01, -2.02, -1.075],
        top1_tokens=[None, "deploy", " service", "refuse"],
    )
    summary = tfkl.compute_logprob_parity([ref], [cand])
    assert summary.num_tokens == 3
    assert summary.nonfinite_count == 0
    assert summary.k3_kl > 0.0
    assert math.isclose(summary.max_abs_diff, 2.706, rel_tol=1e-4)
    assert math.isclose(summary.top1_exact_rate or 0.0, 2.0 / 3.0, rel_tol=1e-6)
    assert summary.worst_tokens[0].token_index == 3

    failures = tfkl.check_gates(
        summary, max_k3_kl=0.5, max_abs_diff=1.0, require_zero_nonfinite=True
    )
    assert len(failures) == 2


def test_parity_counts_nonfinite() -> None:
    ref = tfkl.TokenLogprobRecord(
        prompt_id="p0",
        prompt="x",
        tokens=["<bos>", "a", "b"],
        token_logprobs=[None, -0.5, -1.0],
        top1_tokens=[None, "a", "b"],
    )
    cand = tfkl.TokenLogprobRecord(
        prompt_id="p0",
        prompt="x",
        tokens=["<bos>", "a", "b"],
        token_logprobs=[None, float("nan"), -1.0],
        top1_tokens=[None, "a", "b"],
    )
    summary = tfkl.compute_logprob_parity([ref], [cand])
    assert summary.num_tokens == 1
    assert summary.nonfinite_count == 1
    failures = tfkl.check_gates(
        summary, max_k3_kl=None, max_abs_diff=None, require_zero_nonfinite=True
    )
    assert failures == ["nonfinite_count=1 > 0"]


def test_token_forcing_http_dump_and_compare(tmp_path: Path) -> None:
    shift_state: Dict[str, float] = {"delta": 0.0}

    class MockCompletionsHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            assert self.path == "/v1/completions"
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            assert req["echo"] is True
            assert req["max_tokens"] == 0
            words = req["prompt"].split()
            d = shift_state["delta"]
            resp: Dict[str, Any] = {
                "choices": [
                    {
                        "logprobs": {
                            "tokens": ["<bos>"] + words,
                            "token_logprobs": [None] + [-0.5 - 0.1 * i + d for i in range(len(words))],
                            "top_logprobs": [None] + [{w: -0.2} for w in words],
                        }
                    }
                ]
            }
            payload = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = socketserver.TCPServer(("127.0.0.1", 0), MockCompletionsHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        prompts_file = tmp_path / "prompts.jsonl"
        prompts_file.write_text(
            json.dumps({"id": "q1", "prompt": "alpha beta gamma"}) + "\n"
            + json.dumps({"id": "q2", "prompt": "delta epsilon"}) + "\n",
            encoding="utf-8",
        )
        ref_jsonl = tmp_path / "ref.jsonl"
        out_json = tmp_path / "summary.json"
        base_url = f"http://127.0.0.1:{port}/v1"

        rc_dump = tfkl.main(
            ["dump", "--base-url", base_url, "--model", "Qwen3.8-27B",
             "--prompts", str(prompts_file), "--out", str(ref_jsonl)]
        )
        assert rc_dump == 0
        assert len(tfkl.load_records(ref_jsonl)) == 2

        # Exact match passes tight gate
        rc_pass = tfkl.main(
            ["compare", "--ref", str(ref_jsonl), "--cand-url", base_url,
             "--model", "Qwen3.8-27B", "--max-k3-kl", "1e-6",
             "--require-zero-nonfinite", "--out-json", str(out_json)]
        )
        assert rc_pass == 0
        res_pass = json.loads(out_json.read_text(encoding="utf-8"))
        assert res_pass["passed"] is True
        assert res_pass["summary"]["num_tokens"] == 5
        assert res_pass["summary"]["k3_kl"] == 0.0

        # Induced +0.5 nat shift fails tight gate
        shift_state["delta"] = 0.5
        rc_fail = tfkl.main(
            ["compare", "--ref", str(ref_jsonl), "--cand-url", base_url,
             "--model", "Qwen3.8-27B", "--max-k3-kl", "0.05",
             "--require-zero-nonfinite"]
        )
        assert rc_fail == 1
    finally:
        server.shutdown()
        server.server_close()
