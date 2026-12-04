#!/usr/bin/env python3
"""Slice 4 Independent Verifier for Qwen4-35B-A3B-w8a8 on Ascend 310P3 (ljsan2:8004).

Covers:
  1. Exact Math & Logic (4 concurrent thinking=False + 2 thinking=True/low problems).
  2. Executable Python Code (LRUCache + Dijkstra with Chinese docstrings: ast.parse + subprocess exec).
  3. Strict JSON Structured Output & Native `qwen4` Tool Calling (stream=False/True x thinking=False/True,
     nested JSON with Chinese, rare CJK `饕餮`, emoji `🚀`, quotes, and file paths).
  4. Concurrent TPS Benchmark (B=1, B=4, B=8 streaming): TTFT, per-stream tok/s, aggregate tok/s,
     plus cross-request isolation & anti-gibberish/encoding checks.

Uses only Python standard library so it runs directly on `ljsan2` host Python 3.10+.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from typing import Any

LEAKED_SPECIAL_TOKENS = (
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|object_ref_start|>",
    "<|object_ref_end|>",
)


def check_text_hygiene(text: str, *, allow_empty: bool = False) -> list[str]:
    """Validate UTF-8 integrity, absence of U+FFFD, leaked control tokens, and repeat loops."""
    errs: list[str] = []
    if not text and not allow_empty:
        errs.append("empty_output")
        return errs
    if "\ufffd" in text:
        errs.append(f"contains_ufffd(count={text.count(chr(0xFFFD))})")
    try:
        text.encode("utf-8").decode("utf-8")
    except UnicodeError as e:
        errs.append(f"utf8_error({e})")
    if "\x00" in text:
        errs.append("contains_null_byte")
    for tok in LEAKED_SPECIAL_TOKENS:
        if tok in text:
            errs.append(f"leaked_special({tok})")
    if "<think>" in text or "</think>" in text:
        errs.append("leaked_think_tag_in_content")
    # 6-gram character repetition check for longer outputs (sliding 240-char window
    # avoids false-positives on step-by-step math equations while still catching loops)
    if len(text) >= 240:
        rep = max_window_ngram_repeat_rate(text, n=6, window=240)
        if rep > 0.40:
            errs.append(f"high_6gram_repeat({rep:.3f})")
        # Check tail loop (last 120 chars)
        tail = text[-120:]
        if len(set(tail)) <= 4:
            errs.append(f"tail_loop(unique_chars={len(set(tail))})")
    return errs


def max_window_ngram_repeat_rate(text: str, n: int = 6, window: int = 240) -> float:
    compact = re.sub(r"\s+", "", text)
    if len(compact) < n + 10:
        return 0.0
    if len(compact) <= window:
        return ngram_repeat_rate(compact, n=n)
    best = 0.0
    step = max(40, window // 3)
    for start in range(0, len(compact) - window + 1, step):
        r = ngram_repeat_rate(compact[start : start + window], n=n)
        if r > best:
            best = r
    r_tail = ngram_repeat_rate(compact[-window:], n=n)
    return max(best, r_tail)


def ngram_repeat_rate(text: str, n: int = 6) -> float:
    compact = re.sub(r"\s+", "", text)
    if len(compact) < n + 10:
        return 0.0
    grams = [compact[i : i + n] for i in range(len(compact) - n + 1)]
    counts = Counter(grams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return repeated / max(1, len(grams))


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 180.0) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw)


def discover_model(base_url: str) -> str:
    data = http_json(f"{base_url.rstrip('/')}/models", payload=None, timeout=15.0)
    models = data.get("data", [])
    if not models:
        raise RuntimeError(f"No models returned from {base_url}/models: {data}")
    return models[0]["id"]


def chat_complete(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 512,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = -1,
    enable_thinking: bool = False,
    reasoning_effort: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    stream: bool = False,
    timeout: float = 240.0,
) -> dict[str, Any]:
    """Call /v1/chat/completions in streaming or non-streaming mode, returning unified metrics & fields."""
    chat_kwargs: dict[str, Any] = {"enable_thinking": enable_thinking}
    if reasoning_effort is not None:
        chat_kwargs["reasoning_effort"] = reasoning_effort

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "stream": stream,
        "chat_template_kwargs": chat_kwargs,
    }
    if tools is not None:
        payload["tools"] = tools
    if tool_choice is not None:
        payload["tool_choice"] = tool_choice
    if stream:
        payload["stream_options"] = {"include_usage": True}

    url = f"{base_url.rstrip('/')}/chat/completions"
    t0 = time.perf_counter()

    if not stream:
        resp = http_json(url, payload, timeout=timeout)
        elapsed = time.perf_counter() - t0
        choice = resp["choices"][0]
        msg = choice["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
        tool_calls = msg.get("tool_calls") or []
        usage = resp.get("usage") or {}
        return {
            "content": content,
            "reasoning": reasoning,
            "tool_calls": tool_calls,
            "finish_reason": choice.get("finish_reason"),
            "token_ids": choice.get("token_ids"),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "ttft_s": None,
            "elapsed_s": elapsed,
            "chunks": 1,
        }

    # Streaming SSE path
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tc_map: dict[int, dict[str, Any]] = {}
    finish_reason = None
    usage: dict[str, Any] = {}
    ttft_s: float | None = None
    n_chunks = 0

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="strict").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            evt = json.loads(data_str)
            if evt.get("usage"):
                usage = evt["usage"]
            choices = evt.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            if ch.get("finish_reason") is not None:
                finish_reason = ch["finish_reason"]
            delta = ch.get("delta") or {}
            c_tok = delta.get("content")
            r_tok = delta.get("reasoning") or delta.get("reasoning_content")
            tc_deltas = delta.get("tool_calls")
            if (c_tok or r_tok or tc_deltas) and ttft_s is None:
                ttft_s = time.perf_counter() - t0
            if c_tok:
                content_parts.append(c_tok)
                n_chunks += 1
            if r_tok:
                reasoning_parts.append(r_tok)
                n_chunks += 1
            if tc_deltas:
                n_chunks += 1
                for tcd in tc_deltas:
                    idx = int(tcd.get("index", 0))
                    entry = tc_map.setdefault(
                        idx,
                        {
                            "id": "",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    if tcd.get("id"):
                        entry["id"] = tcd["id"]
                    if tcd.get("type"):
                        entry["type"] = tcd["type"]
                    fn = tcd.get("function") or {}
                    if fn.get("name"):
                        entry["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["function"]["arguments"] += fn["arguments"]

    elapsed = time.perf_counter() - t0
    tool_calls = [tc_map[i] for i in sorted(tc_map)]
    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "ttft_s": ttft_s if ttft_s is not None else elapsed,
        "elapsed_s": elapsed,
        "chunks": n_chunks,
    }


def extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


def extract_json_object(text: str) -> str:
    m = re.search(r"```(?:json)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    s = text.strip()
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        return s[start : end + 1]
    return s


# ---------------------------------------------------------------------------
# 1. Exact Math & Logic
# ---------------------------------------------------------------------------
def run_math_and_logic(base_url: str, model: str) -> dict[str, Any]:
    print("\n=== [1/4] Exact Math & Logic (4 thinking=False + 2 thinking=True/low, concurrent) ===", flush=True)
    cases = [
        {
            "name": "mul_5digit_nothink",
            "enable_thinking": False,
            "reasoning_effort": None,
            "max_tokens": 512,
            "prompt": (
                "请精确计算 84729 × 63917，写出清晰的分步乘法中间步骤，"
                "并在最后一行只输出 `ANSWER: <数字>`（不要加逗号）。"
            ),
            "check": lambda txt: "5415623493" in txt.replace(",", ""),
            "expected": "5415623493",
        },
        {
            "name": "crt_mod_nothink",
            "enable_thinking": False,
            "reasoning_effort": None,
            "max_tokens": 512,
            "prompt": (
                "求满足以下同余方程组的最小正整数 x：\n"
                "x ≡ 3 (mod 5)\n"
                "x ≡ 4 (mod 7)\n"
                "x ≡ 6 (mod 11)\n"
                "请给出简要推导，并在最后一行只输出 `ANSWER: <数字>`。"
            ),
            "check": lambda txt: bool(re.search(r"(?:ANSWER:\s*|x\s*=\s*)193\b", txt)),
            "expected": "193",
        },
        {
            "name": "combinatorics_nothink",
            "enable_thinking": False,
            "reasoning_effort": None,
            "max_tokens": 512,
            "prompt": (
                "从 10 名工程师中选出 3 人组成值班小组，其中甲和乙不能同时入选，"
                "共有多少种不同的选法？请写出计算过程并在最后一行只输出 `ANSWER: <数字>`。"
            ),
            "check": lambda txt: bool(re.search(r"(?:ANSWER:\s*|=\s*)112\b", txt)),
            "expected": "112",
        },
        {
            "name": "logic_deduction_nothink",
            "enable_thinking": False,
            "reasoning_effort": None,
            "max_tokens": 512,
            "prompt": (
                "甲、乙、丙三人分别来自北京、上海、广州，职业分别是医生、教师、工程师（一一对应）。已知：\n"
                "(1) 甲不是北京人，也不是医生；\n"
                "(2) 乙不是上海人，且乙是教师；\n"
                "(3) 来自上海的人是医生。\n"
                "请推理三人的城市和职业，并在最后一行用 `丙: <城市>, <职业>` 给出结论。"
            ),
            "check": lambda txt: ("上海" in txt and "医生" in txt and bool(re.search(r"丙.{0,12}上海.{0,8}医生|丙.{0,12}医生.{0,8}上海", txt))),
            "expected": "丙: 上海, 医生",
        },
        {
            "name": "mul_5digit_think_low",
            "enable_thinking": True,
            "reasoning_effort": "low",
            "max_tokens": 1536,
            "prompt": "计算 84729 × 63917 的精确整数结果，最后一行用 `ANSWER: <数字>` 输出。",
            "check": lambda txt: "5415623493" in txt.replace(",", ""),
            "expected": "5415623493",
        },
        {
            "name": "crt_mod_think_low",
            "enable_thinking": True,
            "reasoning_effort": "low",
            "max_tokens": 1536,
            "prompt": (
                "求满足 x ≡ 3 (mod 5), x ≡ 4 (mod 7), x ≡ 6 (mod 11) 的最小正整数 x，"
                "最后一行用 `ANSWER: <数字>` 输出。"
            ),
            "check": lambda txt: bool(re.search(r"(?:ANSWER:\s*|x\s*=\s*)193\b", txt)),
            "expected": "193",
        },
    ]

    def _run_case(c: dict[str, Any]) -> dict[str, Any]:
        try:
            res = chat_complete(
                base_url,
                model,
                [{"role": "user", "content": c["prompt"]}],
                max_tokens=c["max_tokens"],
                temperature=0.0,
                enable_thinking=c["enable_thinking"],
                reasoning_effort=c["reasoning_effort"],
                stream=False,
                timeout=360.0,
            )
        except Exception as e:
            print(f"  [FAIL] {c['name']:24s} exception={type(e).__name__}: {e}", flush=True)
            return {
                "name": c["name"],
                "passed": False,
                "errs": [f"exception({type(e).__name__}: {e})"],
                "completion_tokens": 0,
                "elapsed_s": 0.0,
                "content_preview": "",
                "reasoning_len": 0,
            }
        errs = check_text_hygiene(res["content"])
        if c["enable_thinking"] and res["reasoning"]:
            errs.extend(f"reasoning:{e}" for e in check_text_hygiene(res["reasoning"], allow_empty=True))
        ok_ans = c["check"](res["content"])
        if not ok_ans:
            errs.append(f"wrong_answer(expected={c['expected']})")
        passed = len(errs) == 0
        tps = res["completion_tokens"] / max(0.01, res["elapsed_s"])
        print(
            f"  [{'PASS' if passed else 'FAIL'}] {c['name']:24s} "
            f"toks={res['completion_tokens']:4d} t={res['elapsed_s']:.2f}s ({tps:.1f} tok/s) "
            f"errs={errs} tail={res['content'][-80:]!r}",
            flush=True,
        )
        return {
            "name": c["name"],
            "passed": passed,
            "errs": errs,
            "completion_tokens": res["completion_tokens"],
            "elapsed_s": round(res["elapsed_s"], 3),
            "content_preview": res["content"][-200:],
            "reasoning_len": len(res["reasoning"]),
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(cases)) as ex:
        results = list(ex.map(_run_case, cases))
    return {"passed": all(r["passed"] for r in results), "cases": results}


# ---------------------------------------------------------------------------
# 2. Executable Python Code (LRUCache + Dijkstra with Chinese docstrings)
# ---------------------------------------------------------------------------
def run_executable_code(base_url: str, model: str) -> dict[str, Any]:
    print("\n=== [2/4] Executable Python Code (LRUCache + Dijkstra w/ Chinese docstrings) ===", flush=True)
    prompt = (
        "请只输出一个完整的 ```python 代码块（不要额外解释），实现以下两个组件，并附带简洁清晰的中文 docstring：\n"
        "1. `class LRUCache:` 支持 `__init__(self, capacity: int)`、`get(self, key: int) -> int`（不存在返回 -1）、"
        "`put(self, key: int, value: int) -> None`，要求 O(1) 时间复杂度（可使用 `collections.OrderedDict` 或双向链表）。\n"
        "2. `def dijkstra(graph: dict[str, list[tuple[str, int]]], start: str) -> dict[str, int]:` "
        "计算有向非负权图从 `start` 到所有可达节点的最短距离字典（使用 `heapq`）。"
    )
    res = chat_complete(
        base_url,
        model,
        [{"role": "user", "content": prompt}],
        max_tokens=768,
        temperature=0.0,
        enable_thinking=False,
        stream=False,
    )
    errs = check_text_hygiene(res["content"])
    code = extract_python_code(res["content"])

    # AST parse check
    ast_ok = False
    try:
        ast.parse(code)
        ast_ok = True
    except SyntaxError as e:
        errs.append(f"ast_syntax_error({e})")

    # Check Chinese docstring presence
    if not re.search(r"[\u4e00-\u9fff]", code):
        errs.append("missing_chinese_docstring")

    # Subprocess execution unit tests
    exec_ok = False
    exec_out = ""
    if ast_ok:
        harness = code + "\n\n" + (
            "c = LRUCache(2)\n"
            "c.put(1, 10); c.put(2, 20)\n"
            "assert c.get(1) == 10\n"
            "c.put(3, 30)\n"
            "assert c.get(2) == -1 and c.get(3) == 30\n"
            "c.put(4, 40)\n"
            "assert c.get(1) == -1 and c.get(3) == 30 and c.get(4) == 40\n"
            "c.put(3, 300)\n"
            "assert c.get(3) == 300\n"
            "g = {'A': [('B', 4), ('C', 2)], 'B': [('C', 1), ('D', 5)], 'C': [('B', 1), ('D', 8), ('E', 10)], 'D': [('E', 2)], 'E': []}\n"
            "d = dijkstra(g, 'A')\n"
            "assert d['A'] == 0 and d['C'] == 2 and d['B'] == 3 and d['D'] == 8 and d['E'] == 10, f'bad dijkstra: {d}'\n"
            "print('CODE_UNIT_TESTS_PASSED')\n"
        )
        proc = subprocess.run([sys.executable, "-c", harness], capture_output=True, text=True, timeout=10)
        exec_out = (proc.stdout + proc.stderr).strip()
        if proc.returncode == 0 and "CODE_UNIT_TESTS_PASSED" in proc.stdout:
            exec_ok = True
        else:
            errs.append(f"exec_failed(rc={proc.returncode}, out={exec_out[:200]})")

    passed = len(errs) == 0 and ast_ok and exec_ok
    tps = res["completion_tokens"] / max(0.01, res["elapsed_s"])
    print(
        f"  [{'PASS' if passed else 'FAIL'}] lru_and_dijkstra toks={res['completion_tokens']} "
        f"t={res['elapsed_s']:.2f}s ({tps:.1f} tok/s) ast={ast_ok} exec={exec_ok} errs={errs}",
        flush=True,
    )
    return {
        "passed": passed,
        "errs": errs,
        "ast_ok": ast_ok,
        "exec_ok": exec_ok,
        "completion_tokens": res["completion_tokens"],
        "elapsed_s": round(res["elapsed_s"], 3),
        "code_len": len(code),
    }


# ---------------------------------------------------------------------------
# 3. Strict JSON Output + Native qwen4 Tool Calling (stream/non-stream x think/no-think)
# ---------------------------------------------------------------------------
def run_json_and_tools(base_url: str, model: str) -> dict[str, Any]:
    print("\n=== [3/4] Strict JSON Structured Output & Native qwen4 Tool Calling ===", flush=True)

    # 3A: Strict JSON structured output with Chinese, rare CJK, emoji, nested structure
    json_prompt = (
        "请严格只输出一个合法的 JSON 对象（不要任何解释文字），包含以下字段：\n"
        '- "cluster": "昇腾310P集群"\n'
        '- "codename": "饕餮🚀"\n'
        '- "config_path": "/home/models/Qwen4-35B-A3B-w8a8/config.json"\n'
        '- "nodes": [{"name": "ljsan2", "cards": 4, "status": "正常"}]\n'
        '- "note": "包含\\"双引号\\"的测试字符串"'
    )

    tools_schema = [
        {
            "type": "function",
            "function": {
                "name": "deploy_service",
                "description": "部署模型推理服务到指定集群节点并配置监控告警。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service_name": {"type": "string", "description": "服务名称"},
                        "model_path": {"type": "string", "description": "模型权重路径"},
                        "tags": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "标签列表",
                        },
                        "alert": {
                            "type": "object",
                            "properties": {
                                "title": {"type": "string"},
                                "message": {"type": "string"},
                                "level": {"type": "string"},
                            },
                            "required": ["title", "message", "level"],
                        },
                    },
                    "required": ["service_name", "model_path", "tags", "alert"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "query_metrics",
                "description": "查询节点 NPU 显存与吞吐指标。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "node": {"type": "string"},
                        "metrics": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["node", "metrics"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "send_alert",
                "description": "发送集群运维告警通知。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "channel": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["channel", "content"],
                },
            },
        },
    ]

    tool_prompt = (
        "请调用 `deploy_service` 工具部署服务，具体参数要求如下：\n"
        '- service_name: "昇腾310P集群监控"\n'
        '- model_path: "/home/models/Qwen4-35B-A3B-w8a8/config.json"\n'
        '- tags: ["qwen4", "饕餮", "🚀"]\n'
        '- alert: {"title": "饕餮告警🚀", "message": "节点 \\"ljsan2\\" 上线完成", "level": "info"}'
    )

    def _run_json_case() -> dict[str, Any]:
        res = chat_complete(
            base_url,
            model,
            [{"role": "user", "content": json_prompt}],
            max_tokens=384,
            temperature=0.0,
            enable_thinking=False,
            stream=False,
        )
        errs = check_text_hygiene(res["content"])
        parsed = None
        try:
            parsed = json.loads(extract_json_object(res["content"]))
            assert parsed.get("cluster") == "昇腾310P集群", f"cluster={parsed.get('cluster')}"
            assert "饕餮" in str(parsed.get("codename", "")) and "🚀" in str(parsed.get("codename", ""))
            assert parsed.get("config_path") == "/home/models/Qwen4-35B-A3B-w8a8/config.json"
            assert isinstance(parsed.get("nodes"), list) and parsed["nodes"][0]["cards"] == 4
        except Exception as e:
            errs.append(f"json_parse_or_schema_err({e})")
        passed = len(errs) == 0
        print(f"  [{'PASS' if passed else 'FAIL'}] strict_json_utf8         errs={errs}", flush=True)
        return {"name": "strict_json_utf8", "passed": passed, "errs": errs, "parsed": parsed}

    tool_combos = [
        ("tool_weather_ns_nothink", False, False, None, 256, "weather"),
        ("tool_weather_st_nothink", True, False, None, 256, "weather"),
        ("tool_nonstream_nothink", False, False, None, 512, "deploy"),
        ("tool_stream_nothink", True, False, None, 512, "deploy"),
        ("tool_nonstream_think_low", False, True, "low", 1024, "deploy"),
        ("tool_stream_think_low", True, True, "low", 1024, "deploy"),
    ]

    weather_tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City name"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["city"],
                },
            },
        }
    ]

    def _run_tool_case(cfg: tuple[str, bool, bool, str | None, int, str]) -> dict[str, Any]:
        name, stream, think, effort, max_toks, kind = cfg
        if kind == "weather":
            prompt_use = "请调用 get_weather 查询上海的天气（使用 celsius）。"
            schema_use = weather_tools
            expected_fn = "get_weather"
        else:
            prompt_use = tool_prompt
            schema_use = tools_schema
            expected_fn = "deploy_service"

        try:
            res = chat_complete(
                base_url,
                model,
                [{"role": "user", "content": prompt_use}],
                max_tokens=max_toks,
                temperature=0.0,
                enable_thinking=think,
                reasoning_effort=effort,
                tools=schema_use,
                stream=stream,
                timeout=300.0,
            )
        except Exception as e:
            print(f"  [FAIL] {name:24s} exception={type(e).__name__}: {e}", flush=True)
            return {
                "name": name,
                "passed": False,
                "errs": [f"exception({type(e).__name__}: {e})"],
                "tool_calls_count": 0,
                "parsed_args": None,
                "completion_tokens": 0,
                "elapsed_s": 0.0,
            }
        errs = check_text_hygiene(res["content"], allow_empty=True)
        if res["reasoning"]:
            errs.extend(f"reasoning:{e}" for e in check_text_hygiene(res["reasoning"], allow_empty=True))

        tcs = res["tool_calls"]
        parsed_args = None
        if not tcs:
            errs.append(
                f"no_tool_calls(finish={res['finish_reason']}, content={res['content'][:120]!r}, "
                f"toks={res['completion_tokens']})"
            )
        else:
            tc0 = tcs[0]
            fn = tc0.get("function") or {}
            fn_name = fn.get("name", "")
            raw_args = fn.get("arguments", "")
            if "\ufffd" in raw_args or "\ufffd" in fn_name:
                errs.append("ufffd_in_tool_call")
            if fn_name != expected_fn:
                errs.append(f"wrong_tool_name({fn_name}, expected={expected_fn})")
            try:
                parsed_args = json.loads(raw_args)
                s_all = json.dumps(parsed_args, ensure_ascii=False)
                if kind == "weather":
                    if "上海" not in s_all and "Shanghai" not in s_all:
                        errs.append(f"missing_city_in_args({s_all})")
                else:
                    if "昇腾310P" not in s_all:
                        errs.append("missing_chinese_in_args")
                    if "饕餮" not in s_all:
                        errs.append("missing_rare_cjk_in_args")
                    if "🚀" not in s_all:
                        errs.append("missing_emoji_in_args")
                    if "/home/models/Qwen4-35B-A3B-w8a8/config.json" not in s_all:
                        errs.append("missing_path_in_args")
                    if not isinstance(parsed_args.get("alert"), dict):
                        errs.append("alert_not_nested_object")
            except Exception as e:
                errs.append(f"invalid_tool_args_json({e}, raw={raw_args[:160]!r})")

        passed = len(errs) == 0
        print(
            f"  [{'PASS' if passed else 'FAIL'}] {name:24s} "
            f"tcs={len(tcs)} toks={res['completion_tokens']:4d} t={res['elapsed_s']:.2f}s errs={errs}",
            flush=True,
        )
        return {
            "name": name,
            "passed": passed,
            "errs": errs,
            "tool_calls_count": len(tcs),
            "parsed_args": parsed_args,
            "completion_tokens": res["completion_tokens"],
            "elapsed_s": round(res["elapsed_s"], 3),
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=7) as ex:
        f_json = ex.submit(_run_json_case)
        f_tools = [ex.submit(_run_tool_case, c) for c in tool_combos]
        results = [f_json.result()] + [f.result() for f in f_tools]

    return {"passed": all(r["passed"] for r in results), "cases": results}


# ---------------------------------------------------------------------------
# 4. Concurrent TPS Benchmark (B=1, B=4, B=8) + Cross-Request Isolation
# ---------------------------------------------------------------------------
BENCH_PROMPTS = [
    ("REQ_ALPHA", "请在开头写 `[REQ_ALPHA]`，然后用流畅中文写一段约 180 字的关于昇腾 NPU 推理优化与 KV Cache 内存管理的科普介绍。"),
    ("REQ_BETA", "请在开头写 `[REQ_BETA]`，然后用流畅中文介绍中国古代丝绸之路的历史意义与主要贸易商品（约 180 字）。"),
    ("REQ_GAMMA", "请在开头写 `[REQ_GAMMA]`，然后用流畅中文解释操作系统中虚拟内存、页表与 TLB 缓存的工作原理（约 180 字）。"),
    ("REQ_DELTA", "请在开头写 `[REQ_DELTA]`，然后用流畅中文介绍深度学习中 Mixture-of-Experts (MoE) 稀疏路由的优势与负载均衡方法（约 180 字）。"),
    ("REQ_EPSILON", "请在开头写 `[REQ_EPSILON]`，然后用流畅中文写一段关于量子计算中量子比特叠加与纠缠概念的通俗解释（约 180 字）。"),
    ("REQ_ZETA", "请在开头写 `[REQ_ZETA]`，然后用流畅中文介绍现代数据库 LSM-Tree 与 B+Tree 索引的读写权衡（约 180 字）。"),
    ("REQ_ETA", "请在开头写 `[REQ_ETA]`，然后用流畅中文写一段关于宋代苏轼诗词风格与代表作的简短赏析（约 180 字）。"),
    ("REQ_THETA", "请在开头写 `[REQ_THETA]`，然后用流畅中文介绍 HTTP/3 基于 QUIC 协议解决队头阻塞的核心机制（约 180 字）。"),
]


def run_tps_benchmark(base_url: str, model: str, max_tokens: int = 160) -> dict[str, Any]:
    print(f"\n=== [4/4] Concurrent Streaming TPS Benchmark (B=1, B=4, B=8, max_tokens={max_tokens}) ===", flush=True)
    batch_results: list[dict[str, Any]] = []
    all_tags = [tag for tag, _ in BENCH_PROMPTS]

    for batch_size in (1, 4, 8):
        reqs = BENCH_PROMPTS[:batch_size]
        t_batch_start = time.perf_counter()

        def _one(item: tuple[str, str]) -> dict[str, Any]:
            tag, prompt = item
            res = chat_complete(
                base_url,
                model,
                [{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.0,
                enable_thinking=False,
                stream=True,
            )
            errs = check_text_hygiene(res["content"])
            if f"[{tag}]" not in res["content"] and tag not in res["content"][:40]:
                errs.append(f"missing_own_tag({tag})")
            # Cross-request contamination check
            for other_tag in all_tags:
                if other_tag != tag and other_tag in res["content"]:
                    errs.append(f"cross_contamination({other_tag})")
            toks = res["completion_tokens"] or max(1, res["chunks"])
            decode_time = max(0.01, res["elapsed_s"] - (res["ttft_s"] or 0.0))
            per_stream_tps = max(0, toks - 1) / decode_time if toks > 1 else toks / max(0.01, res["elapsed_s"])
            return {
                "tag": tag,
                "passed": len(errs) == 0,
                "errs": errs,
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": toks,
                "ttft_s": round(res["ttft_s"] or 0.0, 3),
                "elapsed_s": round(res["elapsed_s"], 3),
                "per_stream_decode_tps": round(per_stream_tps, 2),
                "preview": res["content"][:80],
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as ex:
            items = list(ex.map(_one, reqs))

        wall_s = time.perf_counter() - t_batch_start
        tot_toks = sum(x["completion_tokens"] for x in items)
        avg_ttft = sum(x["ttft_s"] for x in items) / len(items)
        avg_stream_tps = sum(x["per_stream_decode_tps"] for x in items) / len(items)
        sys_tps = tot_toks / max(0.01, wall_s)
        ok_b = all(x["passed"] for x in items)
        print(
            f"  [{'PASS' if ok_b else 'FAIL'}] B={batch_size}: wall={wall_s:.2f}s, total_toks={tot_toks}, "
            f"avg_TTFT={avg_ttft:.3f}s, avg_stream={avg_stream_tps:.2f} tok/s, "
            f"system_agg={sys_tps:.2f} tok/s, bad={sum(1 for x in items if not x['passed'])}",
            flush=True,
        )
        for x in items:
            if not x["passed"]:
                print(f"    FAIL {x['tag']}: errs={x['errs']} preview={x['preview']!r}", flush=True)
        batch_results.append(
            {
                "batch_size": batch_size,
                "passed": ok_b,
                "wall_s": round(wall_s, 3),
                "total_tokens": tot_toks,
                "avg_ttft_s": round(avg_ttft, 3),
                "avg_stream_decode_tps": round(avg_stream_tps, 2),
                "system_agg_tps": round(sys_tps, 2),
                "items": items,
            }
        )

    return {"passed": all(b["passed"] for b in batch_results), "batches": batch_results}


def run_self_test() -> None:
    """Offline sanity check of hygiene, extraction, and math assertions."""
    assert check_text_hygiene("正常中文测试 🚀") == []
    assert any("ufffd" in e for e in check_text_hygiene("乱码\ufffd测试"))
    assert any("leaked_special" in e for e in check_text_hygiene("abc<|im_end|>"))
    assert any("tail_loop" in e for e in check_text_hygiene("前文正常。" + "┘──" * 100))
    assert 84729 * 63917 == 5415623493
    assert 193 % 5 == 3 and 193 % 7 == 4 and 193 % 11 == 6
    assert extract_python_code("```python\nx = 1\n```") == "x = 1"
    assert json.loads(extract_json_object('```json\n{"a": "饕餮🚀"}\n```'))["a"] == "饕餮🚀"
    print("SLICE4_SELF_TEST_PASSED")


def main() -> None:
    parser = argparse.ArgumentParser(description="Slice 4 Qwen4-35B-A3B 310P Math/Code/Tools/TPS Verifier.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8004/v1")
    parser.add_argument("--model", default="")
    parser.add_argument("--mode", default="aclgraph", help="Label for report (e.g. aclgraph, mtp)")
    parser.add_argument("--bench-max-tokens", type=int, default=160)
    parser.add_argument("--out", default="")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    model = args.model or discover_model(args.base_url)
    print(f"Slice 4 Verifier targeting {args.base_url} (model={model}, mode={args.mode})", flush=True)
    t0 = time.perf_counter()

    r_math = run_math_and_logic(args.base_url, model)
    r_code = run_executable_code(args.base_url, model)
    r_tools = run_json_and_tools(args.base_url, model)
    r_bench = run_tps_benchmark(args.base_url, model, max_tokens=args.bench_max_tokens)

    all_passed = r_math["passed"] and r_code["passed"] and r_tools["passed"] and r_bench["passed"]
    report = {
        "mode": args.mode,
        "base_url": args.base_url,
        "model": model,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "all_passed": all_passed,
        "math_and_logic": r_math,
        "executable_code": r_code,
        "json_and_tools": r_tools,
        "tps_benchmark": r_bench,
    }
    out_path = args.out or f"/tmp/qa_report_slice4_{args.mode}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(
        f"\nSLICE4_SUMMARY (mode={args.mode}, elapsed={report['elapsed_s']}s, report={out_path}):\n"
        f"  1. Math & Logic    : {'PASS' if r_math['passed'] else 'FAIL'}\n"
        f"  2. Executable Code : {'PASS' if r_code['passed'] else 'FAIL'}\n"
        f"  3. JSON & Tools    : {'PASS' if r_tools['passed'] else 'FAIL'}\n"
        f"  4. TPS Bench B=1/4/8: {'PASS' if r_bench['passed'] else 'FAIL'}\n"
        f"  OVERALL            : {'ALL_PASSED' if all_passed else 'FAILED'}",
        flush=True,
    )
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
