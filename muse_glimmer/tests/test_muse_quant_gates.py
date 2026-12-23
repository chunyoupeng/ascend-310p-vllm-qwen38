"""Offline, dependency-free regression checks for Muse's quality and transfer gates."""

import io
import json
import math
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from muse_glimmer.eval import eval_muse_quality as quality
from muse_glimmer.eval import token_forcing_kl as kl


class TestParity(unittest.TestCase):
    def setUp(self):
        self.ref = kl.TokenLogprobRecord(
            "case", "AB", ["A", "B"], [None, -1.0], [None, "B"]
        )

    def test_alignment(self):
        for records, candidate in (
            ([], []),
            ([self.ref, self.ref], [self.ref, self.ref]),
            ([self.ref], [replace(self.ref, prompt="BA")]),
            ([self.ref], [replace(self.ref, tokens=["A", "C"])]),
            ([self.ref], [replace(self.ref, token_logprobs=[None])]),
        ):
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                kl.compute_logprob_parity(records, candidate)

    def test_missing_scores_and_threshold(self):
        for invalid in (None, math.nan, -math.inf):
            candidate = replace(self.ref, token_logprobs=[None, invalid])
            stat = kl.compute_logprob_parity([self.ref], [candidate])
            self.assertTrue(kl.check_gates(stat, 0.05, None, True))
        stat = kl.compute_logprob_parity([self.ref], [self.ref])
        self.assertFalse(kl.check_gates(stat, 0.05, None, True))
        self.assertTrue(kl.check_gates(stat, math.nan, None, True))
        missing = replace(self.ref, token_logprobs=[None, None])
        with self.assertRaises(ValueError):
            kl.compute_logprob_parity([missing], [missing])

    def test_jointly_missing_middle_is_not_bos(self):
        missing = replace(self.ref, token_logprobs=[-0.1, None])
        stat = kl.compute_logprob_parity([missing], [missing])
        self.assertEqual(stat.nonfinite_count, 1)
        self.assertTrue(kl.check_gates(stat, 0.05, None, True))

    def test_bad_dump_preserves_old_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ref"
            prompts = Path(tmp) / "prompts"
            out.write_text("previous golden")
            prompts.write_text("AB")
            with (
                patch.object(
                    kl,
                    "fetch_prompt_logprobs",
                    return_value=replace(self.ref, token_logprobs=[None, math.nan]),
                ),
                self.assertRaises(ValueError),
            ):
                kl.main(
                    [
                        "dump",
                        "--base-url",
                        "unused",
                        "--model",
                        "m",
                        "--prompts",
                        str(prompts),
                        "--out",
                        str(out),
                    ]
                )
            self.assertEqual(out.read_text(), "previous golden")


def _res(content="", finish="stop", calls=None):
    message = {
        "content": content,
        "reasoning": "def f(): import heapq\n" * 3 + "Final Answer: A",
        "tool_calls": calls,
    }
    return {
        "choices": [{"message": message, "finish_reason": finish}],
        "usage": {"completion_tokens": 128},
    }


class TestQuality(unittest.TestCase):
    def test_no_reasoning_or_truncation_credit(self):
        for response in (
            _res(),
            _res("Final Answer: A", finish="length"),
            _res("Consider A or D"),
        ):
            with patch.object(quality, "post_json", return_value=response):
                report = quality.run_gpqa_eval("unused", "m", limit=1)
                self.assertEqual(report["correct"], 0)
                self.assertIsNone(report["details"][0]["pred"])
        with patch.object(quality, "post_json", return_value=_res()):
            suite = quality.run_quality_suite("unused", "m")
            self.assertFalse(any(x["passed"] for x in suite["checks"].values()))

    def test_cli_status_and_dataset_name(self):
        for letter, code in [("A", 0), ("B", 1)]:
            output = io.StringIO()
            with (
                patch.object(
                    quality, "post_json", return_value=_res(f"Final Answer: {letter}")
                ),
                redirect_stdout(output),
            ):
                self.assertEqual(
                    quality.main(["gpqa", "--model", "m", "--limit", "1"]), code
                )
            report = json.loads(output.getvalue())
            self.assertEqual(report["stem_smoke"]["dataset"], "builtin_stem_smoke")
            self.assertNotIn("gpqa", report)
            self.assertIs(report["passed"], not code)

    def test_reasoning_effort_is_opt_in_for_all_requests(self):
        for effort in (None, "low"):
            with patch.object(quality, "post_json", return_value=_res()) as call:
                quality.run_quality_suite("unused", "m", reasoning_effort=effort)
                quality.run_gpqa_eval("unused", "m", limit=1, reasoning_effort=effort)
            self.assertEqual(len(call.call_args_list), 4)
            for request in call.call_args_list:
                body = request.args[2]
                self.assertEqual((body["temperature"], body["top_p"], body["top_k"]), (0.6, 0.95, 20))
                if effort is None:
                    self.assertNotIn("chat_template_kwargs", body)
                else:
                    self.assertEqual(body["chat_template_kwargs"], {"reasoning_effort": effort})

    def test_raw_dataset_deterministic_choices(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "questions.jsonl"
            raw = {
                "Question": "Choose the correct answer",
                "Correct Answer": "correct",
                **{f"Incorrect Answer {i}": f"wrong {i}" for i in range(1, 4)},
            }
            path.write_text(json.dumps(raw))
            item = quality.load_gpqa_items(path, None)[0]
            self.assertEqual(item["choices"][item["answer"]], "correct")
            self.assertEqual(item, quality.load_gpqa_items(path, None)[0])
            for malformed in ("", "{}", '{"question":"Q", "choices":[], "answer":"A"}'):
                path.write_text(malformed)
                with self.assertRaises(ValueError):
                    quality.load_gpqa_items(path, None)

    def test_weather_arguments_and_stop_reason(self):
        valid = {
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city":"Beijing"}'},
        }
        for args, finish, expected in (
            ('{"city":"Beijing"}', "tool_calls", True),
            ('{"city":"Beijing"}', "length", False),
            ('{"city":"Paris"}', "tool_calls", False),
            ("not-json", "tool_calls", False),
        ):
            valid["function"]["arguments"] = args
            with patch.object(
                quality, "post_json", return_value=_res(finish=finish, calls=[valid])
            ):
                suite = quality.run_quality_suite("unused", "m")
                self.assertIs(suite["checks"]["tool_calling"]["passed"], expected)


class TestDistributor(unittest.TestCase):
    def test_no_remote_process_before_allowlist(self):
        distributor = (
            Path(__file__).resolve().parents[1]
            / "scripts"
            / "distribute_muse_models.sh"
        )
        with tempfile.TemporaryDirectory() as tmp:
            for tool in ("rsync", "ssh"):
                mock = Path(tmp, tool)
                mock.write_text(
                    '#!/bin/sh\necho unexpected >> "$SRC_ROOT/network"; exit 1\n'
                )
                mock.chmod(0o755)
            env = {**os.environ, "SRC_ROOT": tmp, "PATH": f"{tmp}:/bin:/usr/bin"}
            for name in ("bad-host", "127.0.0.1", "user@192.168.1.14", "-oSomeOption"):
                run = subprocess.run(
                    ["bash", str(distributor), "192.168.1.14", name],
                    env=env,
                    capture_output=True,
                )
                self.assertNotEqual(run.returncode, 0)
                self.assertIn(b"Not a designated experiment node", run.stderr)
                self.assertFalse(Path(tmp, "network").exists())
