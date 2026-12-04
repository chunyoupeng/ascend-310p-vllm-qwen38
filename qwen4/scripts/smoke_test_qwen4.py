#!/usr/bin/env python3
"""End-to-end smoke test for Qwen4-35B-A3B running on Ascend 310P3.

Verifies:
1. ``/health`` and ``/v1/models``
2. Basic chat completion (non-streaming) + thinking/reasoning separation
3. Streaming SSE chat completion + TTFT / decode tok/s measurement
4. Thinking-disabled mode (``chat_template_kwargs={"thinking": False}``)
5. Tool calling with ``--tool-call-parser qwen4``
6. Long-context (>2400 tokens) prompt to exercise QSA sparse top-k selection
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 180.0) -> tuple[int, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return resp.status, (json.loads(raw) if raw.strip() else None)


def _check_health(base_url: str, wait_sec: int) -> None:
    deadline = time.time() + wait_sec
    last_err = ""
    while True:
        try:
            status, _ = _http_json(f"{base_url}/health", timeout=5.0)
            if status == 200:
                print("[PASS] /health -> 200")
                return
        except Exception as exc:
            last_err = str(exc)
        if time.time() >= deadline:
            raise RuntimeError(f"Server not healthy after {wait_sec}s: {last_err}")
        time.sleep(2.0)


def _check_models(base_url: str) -> str:
    status, body = _http_json(f"{base_url}/v1/models", timeout=10.0)
    assert status == 200, f"Unexpected status: {status}"
    models = [m["id"] for m in body.get("data", [])]
    assert models, f"No models returned: {body}"
    print(f"[PASS] /v1/models -> {models}")
    return models[0]


def _check_basic_chat(base_url: str, model: str) -> None:
    t0 = time.perf_counter()
    status, body = _http_json(
        f"{base_url}/v1/chat/completions",
        {
            "model": model,
            "messages": [
                {"role": "user", "content": "What is 17 * 23? Answer briefly with the final number."},
            ],
            "temperature": 0.0,
            "max_tokens": 256,
        },
    )
    dt = time.perf_counter() - t0
    assert status == 200, f"Unexpected status: {status}"
    msg = body["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    usage = body.get("usage", {})
    print(
        f"[PASS] basic chat ({dt:.2f}s, prompt={usage.get('prompt_tokens')}, "
        f"completion={usage.get('completion_tokens')})"
    )
    print(f"       reasoning={reasoning[:120]!r}")
    print(f"       content={content[:200]!r}")
    assert "391" in content or "391" in reasoning, f"Expected 391 in output: {msg}"


def _check_no_thinking(base_url: str, model: str) -> None:
    status, body = _http_json(
        f"{base_url}/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": "Reply with exactly one word: PONG"}],
            "temperature": 0.0,
            "max_tokens": 32,
            "chat_template_kwargs": {"thinking": False},
        },
    )
    assert status == 200
    msg = body["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    print(f"[PASS] thinking=False -> content={content!r}, reasoning={reasoning!r}")
    assert content, f"Empty content in thinking=False mode: {msg}"


def _check_streaming_perf(base_url: str, model: str) -> None:
    payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": "Write a concise 4-line Python function to compute Fibonacci numbers."},
        ],
        "temperature": 0.0,
        "max_tokens": 128,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"thinking": False},
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok_t = None
    chunks = 0
    text_parts: list[str] = []
    usage = None
    with urllib.request.urlopen(req, timeout=180.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    chunks += 1
                    text_parts.append(piece)
    t_end = time.perf_counter()
    assert first_tok_t is not None, "No streamed tokens received"
    ttft = first_tok_t - t0
    gen_tokens = (usage or {}).get("completion_tokens", chunks)
    decode_dt = max(t_end - first_tok_t, 1e-6)
    tps = max(gen_tokens - 1, 1) / decode_dt
    print(f"[PASS] streaming -> TTFT={ttft:.3f}s, tokens={gen_tokens}, decode={tps:.2f} tok/s")
    print(f"       sample={''.join(text_parts)[:160]!r}")


def _check_tool_calling(base_url: str, model: str) -> None:
    status, body = _http_json(
        f"{base_url}/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": "What is the current weather in Shanghai?"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get current weather for a city",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "city": {"type": "string", "description": "City name"},
                            },
                            "required": ["city"],
                        },
                    },
                }
            ],
            "tool_choice": "auto",
            "temperature": 0.0,
            "max_tokens": 256,
            "chat_template_kwargs": {"thinking": False},
        },
    )
    assert status == 200
    msg = body["choices"][0]["message"]
    tool_calls = msg.get("tool_calls") or []
    print(f"[PASS] tool calling -> tool_calls={tool_calls}, content={(msg.get('content') or '')[:100]!r}")
    assert tool_calls and tool_calls[0]["function"]["name"] == "get_weather", (
        f"Expected get_weather tool call, got: {msg}"
    )

    # 2) Complex Chinese/emoji tool schema (regression test for Qwen4 XML <invoke> fallback)
    for is_stream in (False, True):
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "请调用 deploy_service 工具，把服务部署到节点 ljsan2，端口 8004，"
                        "标签为 [\"昇腾\", \"饕餮\", \"🚀\"]。"
                    ),
                }
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "deploy_service",
                        "description": "在昇腾节点上部署大模型推理服务",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "node": {"type": "string", "description": "目标节点名"},
                                "port": {"type": "integer", "description": "服务端口"},
                                "tags": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "部署标签列表",
                                },
                            },
                            "required": ["node", "port", "tags"],
                        },
                    },
                }
            ],
            "tool_choice": "auto",
            "temperature": 0.0,
            "max_tokens": 256,
            "stream": is_stream,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if not is_stream:
            status2, body2 = _http_json(f"{base_url}/v1/chat/completions", payload)
            assert status2 == 200
            msg2 = body2["choices"][0]["message"]
            tcs2 = msg2.get("tool_calls") or []
            assert tcs2 and tcs2[0]["function"]["name"] == "deploy_service", (
                f"Expected deploy_service non-stream tool call, got: {msg2}"
            )
            parsed_args = json.loads(tcs2[0]["function"]["arguments"])
            assert parsed_args.get("node") == "ljsan2" and int(parsed_args.get("port", 0)) == 8004, (
                f"Bad deploy_service args: {parsed_args}"
            )
            print(f"[PASS] Chinese UTF-8 tool calling (non-stream) -> args={parsed_args}")
        else:
            req = urllib.request.Request(
                f"{base_url}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            calls_by_idx: dict[int, dict[str, str]] = {}
            with urllib.request.urlopen(req, timeout=180.0) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    obj = json.loads(data_str)
                    choices = obj.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        for tc in delta.get("tool_calls") or []:
                            idx = int(tc.get("index", 0))
                            entry = calls_by_idx.setdefault(idx, {"name": "", "arguments": ""})
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                entry["name"] += fn["name"]
                            if fn.get("arguments"):
                                entry["arguments"] += fn["arguments"]
            tc0 = calls_by_idx.get(0, {"name": "", "arguments": ""})
            tc_name, tc_args = tc0["name"], tc0["arguments"]
            assert tc_name == "deploy_service", f"Expected streamed deploy_service, got name={tc_name!r}, args={tc_args!r}"
            parsed_args = json.loads(tc_args)
            assert parsed_args.get("node") == "ljsan2" and int(parsed_args.get("port", 0)) == 8004, (
                f"Bad streamed deploy_service args: {parsed_args}"
            )
            print(f"[PASS] Chinese UTF-8 tool calling (stream)     -> args={parsed_args}")


def _check_long_context_qsa(base_url: str, model: str) -> None:
    """Send >2400 tokens to force QSA compressed-block top-k selection (budget=2048)."""
    needle = "AURORA-9472-DELTA"
    filler = "The quick brown fox jumps over the lazy dog near the quiet river bank. "
    prompt = (
        f"Remember this exact secret code: {needle}.\n\n"
        + (filler * 220)
        + "\n\nWhat was the exact secret code mentioned at the very beginning? Reply with only the code."
    )
    t0 = time.perf_counter()
    status, body = _http_json(
        f"{base_url}/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 64,
            "chat_template_kwargs": {"thinking": False},
        },
        timeout=300.0,
    )
    dt = time.perf_counter() - t0
    assert status == 200
    msg = body["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    usage = body.get("usage", {})
    print(
        f"[PASS] long-ctx QSA ({dt:.2f}s, prompt_tokens={usage.get('prompt_tokens')}) "
        f"-> content={content!r}"
    )
    assert usage.get("prompt_tokens", 0) > 2048, f"Prompt too short to trigger QSA sparse budget: {usage}"
    assert needle in content, f"Needle {needle!r} lost in QSA sparse retrieval! Got: {content!r}"


def main() -> int:
    parser = argparse.ArgumentParser(description="E2E smoke test for Qwen4-35B-A3B on Ascend 310P3")
    parser.add_argument("--base-url", default="http://127.0.0.1:8004", help="Server base URL")
    parser.add_argument("--model", default=None, help="Served model name (auto-detected if omitted)")
    parser.add_argument("--wait-sec", type=int, default=30, help="Seconds to wait for /health")
    parser.add_argument("--skip-long-ctx", action="store_true", help="Skip >2048 token QSA needle test")
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    _check_health(base_url, args.wait_sec)
    model = args.model or _check_models(base_url)
    _check_basic_chat(base_url, model)
    _check_no_thinking(base_url, model)
    _check_streaming_perf(base_url, model)
    _check_tool_calling(base_url, model)
    if not args.skip_long_ctx:
        _check_long_context_qsa(base_url, model)
    print("\nALL QWEN4 310P SMOKE TESTS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
