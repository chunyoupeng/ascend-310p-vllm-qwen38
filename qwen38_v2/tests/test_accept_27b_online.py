"""Offline transport and quality checks; never make a network request."""
import io
import json
import re
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

if __package__:
    from . import accept_27b_online as runner
else:
    import accept_27b_online as runner


def response(request, timeout, *, corrupt=None):
    body = json.loads(request.data)
    history = body["messages"]
    first, last = history[0]["content"], history[-1]["content"]
    count = len(first) + 11  # fake tokenizer with template overhead
    if request.full_url.endswith("/tokenize"):
        assert body["add_generation_prompt"] and not body["chat_template_kwargs"]["enable_thinking"]
        return io.BytesIO(json.dumps({"count": count, "max_model_len": 204800}).encode())
    assert request.full_url.endswith("/v1/chat/completions") and body["stream_options"]["include_usage"]
    if history[0]["role"] == "user":
        codes = re.findall(r"核验码：(\d+)", first)
        answer = ",".join(codes if len(history) == 1 else codes[::-1])
        if corrupt == "count":
            count -= 1
        if corrupt == "needle":
            answer = answer.split(",")[0]
    elif "tools" not in body:
        order, code = re.search(r"订单(AB\d+).*取件码是(\d+)", last).groups()
        answer = order + "," + code + (",123456" if corrupt == "leak" else "")
    elif len(history) == 2:
        answer = None
        order = re.search(r"订单(AB\d+)", last)[1]
        arguments = json.dumps({"order_id": "wrong" if corrupt == "order" else order})
    else:
        assert history[2]["tool_calls"][0]["id"] == history[3]["tool_call_id"] == "c1"
        memo = re.search(r"备注号是(\d+)", history[1]["content"])[1]
        locker, code = re.findall(r"\d+", history[3]["content"])
        answer = code if len(history) == 4 else f"{memo},{locker},{code}"

    if answer is None:
        deltas = [{"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "lookup_order"}}]},
                  {"tool_calls": [{"index": 0, "function": {"arguments": arguments[:6]}}]},
                  {"tool_calls": [{"index": 0, "function": {"arguments": arguments[6:]}}]}]
    else:
        deltas = [{"content": answer[:2]}, {"content": answer[2:]}]
    events = [{"choices": [{"index": 0, "delta": delta}]} for delta in deltas]
    events[-1]["choices"][0]["finish_reason"] = "tool_calls" if answer is None else "stop"
    events.append({"choices": [], "usage": {"prompt_tokens": count, "completion_tokens": 8,
                   "prompt_tokens_details": {"cached_tokens": 0 if corrupt == "cold" else 32}}})
    wire = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    if corrupt != "truncated":
        wire += "data: [DONE]\n\n"
    stream = io.BytesIO(wire.encode())
    stream.headers = {}
    return stream


class TestAcceptance(unittest.TestCase):
    def run_case(self, case, corrupt=None):
        out = io.StringIO()
        argv = ["runner", "--base", "http://fake.invalid/", "--case", case, "--rounds", "2", "--require-cache"]
        if case == "long":
            argv.append("--followup")
        with patch("sys.argv", argv), redirect_stdout(out), patch.object(
                runner.urllib.request, "urlopen", lambda *a, **k: response(*a, **k, corrupt=corrupt)):
            status = runner.main()
        self.assertEqual(status, int(bool(corrupt)), out.getvalue())
        return [json.loads(line) for line in out.getvalue().splitlines()]

    def test_all_cases(self):
        rows = self.run_case("all")
        self.assertEqual([r["target"] for r in rows if "calibrated" in r], [20000] * 2 + [50000] * 2 + [100000] * 2)
        self.assertEqual([r["turn"] for r in rows if "turn" in r], ["lookup", "answer", "recall"])
        self.assertEqual([r["n"] for r in rows if "batch" in r], [2, 8, 10, 12, 14, 16, 32])

    def test_warm_followup(self):
        rows = self.run_case("long")
        self.assertEqual([r["target"] for r in rows if r["case"] == "long-warm"], [20000, 50000, 100000])

    def test_reject_invalid_runs(self):
        for case, error in [("long", "count"), ("long", "truncated"), ("long", "needle"),
                            ("agent", "order"), ("support", "leak"), ("support", "cold")]:
            with self.subTest(error=error):
                self.assertFalse(self.run_case(case, error)[-1]["ok"])

    def test_mixed_requires_actual_overlap(self):
        argv = ["runner", "--case", "mixed", "--base", "http://fake.invalid", "--tokens", "20k", "--batches", "4", "--timeout", "2"]
        with patch("sys.argv", argv), patch.object(runner.time, "sleep"), patch.object(
                runner.urllib.request, "urlopen", response), redirect_stdout(io.StringIO()) as out:
            original = runner.chat
            def shifted(*a, **kw):
                content, call, stats = original(*a, **kw)
                if len(a[2]) == 1:
                    stats["end"] += offset
                return content, call, stats
            with patch.object(runner, "chat", shifted):
                offset = 10
                self.assertEqual(runner.main(), 0)
                self.assertIn('"mixed-long"', out.getvalue())
                offset = -10
                self.assertEqual(runner.main(), 1)
                self.assertIn("no overlap", out.getvalue())

    def test_staggered_replay(self):
        orders = []
        def trace(request, timeout):
            orders.append(json.loads(request.data)["messages"][-1]["content"])
            return response(request, timeout)
        with patch("sys.argv", ["runner", "--case", "support", "--base", "http://fake.invalid",
                                "--batches", "4", "--seed", "42", "--stagger-ms", "10"]), \
                patch.object(runner.urllib.request, "urlopen", trace), patch.object(runner.time, "sleep") as delay, \
                redirect_stdout(io.StringIO()):
            self.assertEqual(runner.main(), 0)
            self.assertEqual(runner.main(), 0)
        self.assertEqual(sorted(orders[:5]), sorted(orders[5:]))
        self.assertEqual(sorted(c.args[0] for c in delay.call_args_list), sorted([0, .01, .02, .03] * 2))

    def test_wall_not_sum_of_latencies(self):
        rows = [dict(start=0, end=n, ttft_ms=n * 100, e2e_ms=n * 1000, prompt=64,
                     output=10, cached=None) for n in (1, 2, 3, 4)]
        with patch.object(runner, "emit") as emit:
            runner.summary("support", [rows, rows])
        stats = emit.call_args.kwargs
        self.assertEqual((stats["ttft_ms_p50"], stats["ttft_ms_p95"]), (200, 400))
        self.assertEqual((stats["wall_s"], stats["output_tok_s"], stats["cache_ratio"]), (8, 10, None))


if __name__ == "__main__":
    unittest.main()
