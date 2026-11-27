#!/usr/bin/env python3
"""Comprehensive quality, non-repetition, tool-calling, multi-turn, and concurrency test for Qwen3.8-27B."""

from __future__ import annotations

import concurrent.futures
import json
import sys
import time
import urllib.request

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8001
BASE = f"http://127.0.0.1:{PORT}"
MODEL = "Qwen/Qwen3.8-27B"


def post_json(path: str, payload: dict, timeout: int = 300) -> dict:
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def rep_ratio(text: str, n: int = 8) -> float:
    toks = text.split()
    if len(toks) < n * 2:
        # Also check character-level n-gram for Chinese text
        chars = [c for c in text if not c.isspace()]
        if len(chars) < 40:
            return 0.0
        grams = ["".join(chars[i : i + 12]) for i in range(len(chars) - 11)]
        return 1.0 - len(set(grams)) / max(1, len(grams))
    grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    return 1.0 - len(set(grams)) / max(1, len(grams))


def _get_reasoning(msg: dict) -> str:
    return (msg.get("reasoning") or msg.get("reasoning_content") or "")


def test_long_generation() -> None:
    print("\n[1/5] Long-generation coherence & non-repetition (600 tokens, T=1.0 & T=0.3)", flush=True)
    for temp in (1.0, 0.3):
        t0 = time.perf_counter()
        res = post_json("/v1/chat/completions", {
            "model": MODEL,
            "messages": [
                {"role": "user", "content": "请用中文详细写一份关于红黑树插入与删除平衡旋转的工程实现指南，并附上完整 Python 代码。"}
            ],
            "max_tokens": 600,
            "temperature": temp,
            "top_p": 0.95,
            "top_k": 20,
        })
        dt = time.perf_counter() - t0
        msg = res["choices"][0]["message"]
        rc = _get_reasoning(msg)
        ct = msg.get("content") or ""
        content = ct + rc
        otok = res["usage"]["completion_tokens"]
        rr = rep_ratio(content)
        print(f"  T={temp}: otok={otok} dt={dt:.2f}s ({otok/dt:.1f} tok/s) chars={len(content)} rep={rr:.3f} has_reasoning={bool(rc)} has_content={bool(ct)}", flush=True)
        assert otok >= 100 and len(content) >= 100, f"Too little output: otok={otok} chars={len(content)}"
        assert rr < 0.25, f"Excessive repetition detected: rep={rr:.3f}"


def test_tool_calling() -> None:
    print("\n[2/5] Structured tool-calling + reasoning parser", flush=True)
    res = post_json("/v1/chat/completions", {
        "model": MODEL,
        "messages": [
            {"role": "user", "content": "What is the current weather in Beijing and Shanghai? Use the get_weather tool."}
        ],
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
        "max_tokens": 400,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
    })
    msg = res["choices"][0]["message"]
    tcs = msg.get("tool_calls") or []
    print(f"  tool_calls={len(tcs)}: {[tc['function'] for tc in tcs]}", flush=True)
    assert len(tcs) >= 1, f"Expected tool call, got: {msg}"


def test_multi_turn_prefix_cache() -> None:
    print("\n[3/5] Multi-turn conversation (prefix cache + DFlash2 ring KV)", flush=True)
    shared_sys = "你是一位资深系统架构师。以下是背景资料：\n" + ("分布式一致性协议 Raft 通过领导者选举和日志复制保证状态机安全。\n" * 60)
    msgs = [
        {"role": "system", "content": shared_sys},
        {"role": "user", "content": "请简述 Raft 领导者选举的核心超时机制。"},
    ]
    for turn in range(1, 4):
        t0 = time.perf_counter()
        res = post_json("/v1/chat/completions", {
            "model": MODEL,
            "messages": msgs,
            "max_tokens": 200,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
        })
        dt = time.perf_counter() - t0
        msg = res["choices"][0]["message"]
        text = (msg.get("content") or "") + _get_reasoning(msg)
        otok = res["usage"]["completion_tokens"]
        ptok = res["usage"]["prompt_tokens"]
        cached = (res["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        rr = rep_ratio(text)
        print(f"  Turn {turn}: ptok={ptok} (cached={cached}) otok={otok} dt={dt:.2f}s ({otok/dt:.1f} tok/s) chars={len(text)} rep={rr:.3f}", flush=True)
        assert otok >= 20 and len(text) >= 20 and rr < 0.25
        msgs.append({"role": "assistant", "content": msg.get("content") or "已了解。"})
        msgs.append({"role": "user", "content": f"第{turn+1}个追问：如果发生网络分区，日志冲突如何解决？请给简要步骤。"})


def test_concurrency() -> None:
    print("\n[4/5] Concurrent batch (4 parallel requests at T=1.0)", flush=True)
    prompts = [
        "Implement a thread-safe LRU cache in Python with O(1) get and put.",
        "Derive the closed-form solution for the sum of squares 1^2 + 2^2 + ... + n^2.",
        "Explain how TCP congestion control (AIMD, Slow Start, Cubic) works.",
        "Write a concise SQL query using window functions to compute a 7-day moving average.",
    ]

    def _one(idx_prompt):
        idx, p = idx_prompt
        t0 = time.perf_counter()
        res = post_json("/v1/chat/completions", {
            "model": MODEL,
            "messages": [{"role": "user", "content": p}],
            "max_tokens": 256,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
        })
        dt = time.perf_counter() - t0
        msg = res["choices"][0]["message"]
        txt = (msg.get("content") or "") + _get_reasoning(msg)
        return idx, res["usage"]["completion_tokens"], dt, len(txt), rep_ratio(txt)

    t_all = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_one, enumerate(prompts)))
    wall = time.perf_counter() - t_all
    tot_tok = sum(r[1] for r in results)
    for idx, otok, dt, nch, rr in results:
        print(f"  req#{idx}: otok={otok} dt={dt:.2f}s ({otok/dt:.1f} tok/s) chars={nch} rep={rr:.3f}", flush=True)
        assert otok >= 50 and nch >= 50 and rr < 0.25
    print(f"  >> Aggregate throughput (B=4): {tot_tok / wall:.1f} tok/s ({tot_tok} toks in {wall:.2f}s)", flush=True)


def test_preserve_thinking_agent_loop() -> None:
    print("\n[5/5] Multi-turn agent tool-calling loop with preserve_thinking (T=1.0)", flush=True)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_metric",
                "description": "Read a system metric by name",
                "parameters": {
                    "type": "object",
                    "properties": {"metric": {"type": "string"}},
                    "required": ["metric"],
                },
            },
        }
    ]
    msgs: list[dict] = [
        {
            "role": "system",
            "content": "You are a concise diagnostics agent. Use read_metric to inspect cpu_load, mem_free, and disk_io one by one, then summarize.",
        },
        {"role": "user", "content": "Please inspect cpu_load, mem_free, and disk_io and report if healthy."},
    ]
    mock_vals = {"cpu_load": "0.42", "mem_free": "182 GiB", "disk_io": "12 MB/s"}
    prev_reasonings: list[str] = []
    for step in range(1, 5):
        t0 = time.perf_counter()
        res = post_json("/v1/chat/completions", {
            "model": MODEL,
            "messages": msgs,
            "tools": tools,
            "tool_choice": "auto",
            "max_tokens": 300,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "chat_template_kwargs": {"preserve_thinking": True},
        })
        dt = time.perf_counter() - t0
        msg = res["choices"][0]["message"]
        rc = _get_reasoning(msg)
        ct = msg.get("content") or ""
        tcs = msg.get("tool_calls") or []
        otok = res["usage"]["completion_tokens"]
        rr = rep_ratio(rc + "\n" + ct)
        # Guard against cross-turn verbatim reasoning echo
        echo = any(len(rc) > 40 and rc.strip() == pr.strip() for pr in prev_reasonings)
        print(f"  Agent step {step}: otok={otok} dt={dt:.2f}s ({otok/dt:.1f} tok/s) rc_chars={len(rc)} tool_calls={len(tcs)} rep={rr:.3f} echo={echo}", flush=True)
        assert not echo, "Cross-turn verbatim reasoning repetition detected!"
        assert rr < 0.25, f"Repetition loop detected: rep={rr:.3f}"
        if rc:
            prev_reasonings.append(rc)
        if not tcs:
            break
        msgs.append({
            "role": "assistant",
            "content": ct or None,
            "reasoning_content": rc or None,
            "tool_calls": tcs,
        })
        for tc in tcs:
            try:
                arg = json.loads(tc["function"]["arguments"]).get("metric", "cpu_load")
            except Exception:
                arg = "cpu_load"
            msgs.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": json.dumps({"metric": arg, "value": mock_vals.get(arg, "ok")}),
            })


if __name__ == "__main__":
    test_long_generation()
    test_tool_calling()
    test_multi_turn_prefix_cache()
    test_concurrency()
    test_preserve_thinking_agent_loop()
    print("\nALL QUALITY & CONCURRENCY CHECKS PASSED!")
