"""Offline deep-quality checks: no HTTP requests, Docker or generated code."""
import io
import json
import re
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

if __package__:
    from . import verify_27b_deep_quality as quality
else:
    import verify_27b_deep_quality as quality


def tool_calls():
    deploy = dict(service_name="payment-gateway", env="staging", note="修复🚀支付回调超时")
    return [dict(function=dict(name="get_weather", arguments={"city": "成都市"})),
            dict(function=dict(name="deploy_service", arguments=json.dumps(deploy)))]


def stream(text, *, prompt=26600, cached=0):
    return dict(content=text, reasoning="", bad_utf8_chunks=0, finish_reason="stop", ttft_s=1.2,
                usage=dict(prompt_tokens=prompt, prompt_tokens_details=dict(cached_tokens=cached)))


def needles(cached):
    return stream("ALPHA-8831-ZEBRA、MIDWAY-4097-ORION、OMEGA-6215-LOTUS", cached=cached)


class DeepQuality(unittest.TestCase):
    def test_tool_arguments(self):
        self.assertTrue(quality._tool_args_ok(tool_calls()))
        self.assertTrue(quality._tool_args_ok(tool_calls()[::-1]))
        weather, deploy = tool_calls()
        weather_fn, deploy_fn = weather["function"], deploy["function"]
        for bad in ([weather], [weather, deploy, deploy], [weather, weather],
                    [weather, dict(function=dict(deploy_fn, arguments="not-json"))],
                    [weather, dict(function=dict(deploy_fn, arguments="[]"))],
                    [dict(function=dict(weather_fn, arguments=deploy_fn["arguments"])),
                     dict(function=dict(deploy_fn, arguments=weather_fn["arguments"]))]):
            with self.subTest(bad=bad):
                self.assertFalse(quality._tool_args_ok(bad))
        for wrong in (dict(note="修复支付回调超时"), dict(env="prod"), dict(service_name="payment-gateway2")):
            args = dict(json.loads(deploy_fn["arguments"]), **wrong)
            self.assertFalse(quality._tool_args_ok([weather, dict(function=dict(deploy_fn, arguments=args))]))

    def test_needle_pair_rejects_partial_results(self):
        for index, change in [(0, dict(content="ALPHA-8831-ZEBRA")), (1, dict(content="")),
                              (0, dict(content=needles(0)["content"] + "9")),
                              (0, dict(usage={})), (1, dict(usage={})),
                              (0, dict(usage=needles(512)["usage"])),
                              (1, dict(usage=stream("", prompt=26601, cached=26112)["usage"])),
                              (1, dict(finish_reason="length")), (0, dict(bad_utf8_chunks=1))] + [
                                  (1, dict(usage=needles(n)["usage"])) for n in (0, True, 1, 512, 26601)]:
            pair = [needles(0), needles(26112)]
            pair[index].update(change)
            with self.subTest(index=index, change=change), patch.object(quality, "_http_stream_chat", side_effect=pair):
                self.assertFalse(quality._needle_pair("unused", {})[0])
        short = [needles(0), needles(512)]
        for row in short:
            row["usage"]["prompt_tokens"] = 800
        with patch.object(quality, "_http_stream_chat", side_effect=short):
            self.assertFalse(quality._needle_pair("unused", {})[0])

    def test_sse_transport_failures(self):
        for data in (b'data: {"error":"failed"}\n\ndata: [DONE]\n\n', b'data: {}\n\n'):
            with patch.object(quality.urllib.request, "urlopen", return_value=io.BytesIO(data)):
                with self.assertRaises(ValueError):
                    quality._http_stream_chat("http://fake.invalid", {})

    def run_cli(self, fault=None, ack_tokens=None):
        argv = ["quality"]
        if ack_tokens is not None:
            argv.extend(["--recall-ack-tokens", str(ack_tokens)])

        def post(url, payload):
            msgs = payload["messages"]
            finish = "stop"
            if "tools" in payload:
                finish = "tool_calls"
                calls = tool_calls()
                if fault == "tools":
                    calls[0]["function"]["arguments"]["city"] = "北京"
                msg = dict(tool_calls=calls)
            elif "唯一代号" in msgs[-1]["content"]:
                code, animal = re.search(r"唯一代号是 (\S+)，吉祥物是 (\w+)", msgs[-1]["content"]).groups()
                msg = dict(content=code + animal + ("RED-2208" if fault == "leak" else ""))
            elif len(msgs) == 6:
                self.assertEqual(payload["max_tokens"], 512)
                msg = dict(content="苍穹-7492 林知遥 重庆市渝中区")
            else:
                self.assertEqual(payload["max_tokens"], ack_tokens or 64)
                if fault == "truncated" and len(msgs) == 4:
                    usage = dict(stream("", cached=512)["usage"], completion_tokens=64)
                    return dict(choices=[dict(message=dict(content=None, reasoning="x" * 101),
                                              finish_reason="length")], usage=usage)
                msg = dict(content="" if fault == "empty" else "已记住")
            return dict(choices=[dict(message=msg, finish_reason=finish)], usage=stream("", cached=512)["usage"])

        responses = [stream("28 + 42 + 35 = 105\n**答案：105**"), stream(r"答案：$\boxed{105}$"),
                     stream("```python\ndef merge_intervals(intervals): pass\n```"),
                     needles(0), needles(0 if fault == "cache" else 26112)]
        if fault == "wrong":
            responses[0].update(content="答案：1050", reasoning="105")
        elif fault == "expression":
            responses[0].update(content="答案：10*5")
        elif fault == "hidden":
            responses[1].update(content="", reasoning="105")
        with patch("sys.argv", argv), redirect_stdout(io.StringIO()) as out, \
                patch.object(quality, "_http_stream_chat", side_effect=responses) as chat, \
                patch.object(quality, "_http_post_json", post), \
                patch.object(quality, "_check_generated_code", return_value=fault != "code"), \
                self.assertRaises(SystemExit) as status:
            quality.main()
        self.assertEqual(chat.call_count, 5)
        self.assertEqual(chat.call_args_list[-2], chat.call_args_list[-1])
        self.assertTrue(chat.call_args.args[1]["cache_salt"])
        self.assertEqual(status.exception.code, int(fault is not None), out.getvalue())
        self.assertIn(f"SUMMARY: {6 if fault else 7}/7", out.getvalue())
        return out.getvalue()

    def test_cli_success(self):
        output = self.run_cli()
        self.assertIn("cold: prompt_tokens=26600, cached_tokens=0", output)
        self.assertIn("warm: prompt_tokens=26600, cached_tokens=26112", output)
        self.assertEqual(output.count("hits=3/3"), 2)

    def test_recall_reports_truncation_separately_from_recall(self):
        out = self.run_cli("truncated")
        self.assertIn("turns_ok=False, recalled=True, cache_ok=True", out)
        self.assertIn("turn=2 finish=length tokens=64/64 visible_chars=0 reasoning_chars=101", out)
        self.assertNotIn("x" * 101, out)
        self.run_cli(ack_tokens=512)

    def test_cli_each_check_can_fail(self):
        for fault in ("wrong", "expression", "hidden", "code", "tools", "empty", "cache", "leak"):
            with self.subTest(fault=fault):
                self.run_cli(fault)


if __name__ == "__main__":
    unittest.main()
