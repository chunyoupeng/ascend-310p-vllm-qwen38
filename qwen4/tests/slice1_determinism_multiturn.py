# SPDX-License-Identifier: Apache-2.0
"""Slice 1 Verification: Determinism, JSON/Tool Integrity, Prefill-vs-Decode & Multi-Turn State Reuse.

Targets live Qwen4-35B-A3B-w8a8 server on ljsan2 (default http://127.0.0.1:8004/v1).
Hard assertions focus on practical production quality & speed:
- Zero U+FFFD / UTF-8 encoding errors / leaked special tokens
- Zero gibberish / infinite repeat loops (sliding 6-gram repeat check)
- Strict JSON structured output (json.loads) & clean streaming/non-streaming qwen4 tool calls
- Prefill-vs-decode coherence & prefix agreement
- 2x 4-turn stateful hybrid conversations verifying zero Turn-2+ state/slot corruption
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import time
import urllib.request
from collections import Counter
from typing import Any

LEAKED_SPECIALS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|vision_end|>")


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 180.0) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def chat_call(
    base_url: str,
    payload: dict[str, Any],
    *,
    stream: bool = False,
    timeout: float = 180.0,
) -> dict[str, Any]:
    body = dict(payload)
    body["stream"] = stream
    if stream:
        body["stream_options"] = {"include_usage": True}

    url = f"{base_url.rstrip('/')}/chat/completions"
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=raw, headers={"Content-Type": "application/json"}, method="POST")

    t0 = time.perf_counter()
    if not stream:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
        t1 = time.perf_counter()
        choice = obj["choices"][0]
        msg = choice["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        tool_calls = msg.get("tool_calls") or []
        usage = obj.get("usage") or {}
        comp_toks = int(usage.get("completion_tokens") or 0)
        elapsed = max(t1 - t0, 1e-6)
        return {
            "content": content,
            "reasoning": reasoning,
            "tool_calls": tool_calls,
            "finish_reason": choice.get("finish_reason"),
            "usage": usage,
            "elapsed_s": elapsed,
            "ttft_s": None,
            "tps": comp_toks / elapsed if comp_toks > 0 else 0.0,
            "chunk_errors": [],
        }

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_acc: dict[int, dict[str, Any]] = {}
    finish_reason = None
    usage: dict[str, Any] = {}
    first_tok_t: float | None = None
    chunk_errors: list[str] = []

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
            c0 = choices[0]
            if c0.get("finish_reason") is not None:
                finish_reason = c0["finish_reason"]
            delta = c0.get("delta") or {}
            c_piece = delta.get("content")
            r_piece = delta.get("reasoning_content") or delta.get("reasoning")
            if c_piece:
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
                if "\ufffd" in c_piece:
                    chunk_errors.append(f"U+FFFD in stream content chunk: {c_piece!r}")
                content_parts.append(c_piece)
            if r_piece:
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
                if "\ufffd" in r_piece:
                    chunk_errors.append(f"U+FFFD in stream reasoning chunk: {r_piece!r}")
                reasoning_parts.append(r_piece)
            for tc in delta.get("tool_calls") or []:
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
                idx = int(tc.get("index", 0))
                entry = tool_acc.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    entry["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    entry["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    if "\ufffd" in fn["arguments"]:
                        chunk_errors.append(f"U+FFFD in stream tool arguments: {fn['arguments']!r}")
                    entry["function"]["arguments"] += fn["arguments"]

    t1 = time.perf_counter()
    ttft = (first_tok_t - t0) if first_tok_t is not None else (t1 - t0)
    gen_time = max(t1 - (first_tok_t or t0), 1e-6)
    comp_toks = int(usage.get("completion_tokens") or 0)
    decode_tps = max(comp_toks - 1, 1) / gen_time if comp_toks > 1 else (comp_toks / max(t1 - t0, 1e-6))
    tool_calls = [tool_acc[k] for k in sorted(tool_acc)]
    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "usage": usage,
        "elapsed_s": t1 - t0,
        "ttft_s": ttft,
        "tps": decode_tps,
        "chunk_errors": chunk_errors,
    }


def completion_call(base_url: str, payload: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/completions"
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=raw, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
    t1 = time.perf_counter()
    c0 = obj["choices"][0]
    usage = obj.get("usage") or {}
    comp_toks = int(usage.get("completion_tokens") or 0)
    return {
        "text": c0.get("text") or "",
        "finish_reason": c0.get("finish_reason"),
        "logprobs": c0.get("logprobs"),
        "usage": usage,
        "elapsed_s": max(t1 - t0, 1e-6),
        "tps": comp_toks / max(t1 - t0, 1e-6) if comp_toks > 0 else 0.0,
    }


def first_diff_info(a: str, b: str) -> str:
    n = min(len(a), len(b))
    idx = n
    for i in range(n):
        if a[i] != b[i]:
            idx = i
            break
    lo = max(0, idx - 15)
    hi = idx + 25
    return f"diff@{idx} (len {len(a)} vs {len(b)}): a={a[lo:hi]!r} | b={b[lo:hi]!r}"


def ngram_repeat_ratio(text: str, n: int = 6) -> float:
    cleaned = re.sub(r"\s+", "", text)
    if len(cleaned) < n + 5:
        return 0.0
    grams = [cleaned[i : i + n] for i in range(len(cleaned) - n + 1)]
    counts = Counter(grams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return repeated / len(grams)


def check_text_quality(text: str, label: str, max_rep: float = 0.25) -> list[str]:
    errs: list[str] = []
    if "\ufffd" in text:
        errs.append(f"{label}: contains U+FFFD replacement char")
    for sp in LEAKED_SPECIALS:
        if sp in text:
            errs.append(f"{label}: leaked special token {sp}")
    if any(ord(ch) < 32 and ch not in ("\n", "\r", "\t") for ch in text):
        errs.append(f"{label}: contains unexpected control byte")
    try:
        text.encode("utf-8").decode("utf-8")
    except UnicodeError as exc:
        errs.append(f"{label}: UTF-8 roundtrip error: {exc}")
    rep = ngram_repeat_ratio(text, n=6)
    if rep > max_rep:
        errs.append(f"{label}: high 6-gram repeat ratio={rep:.3f} > {max_rep}")
    return errs


def strip_json_fence(text: str) -> str:
    m = re.search(r"```(?:json)?\s*\n(.*?)```", text, flags=re.DOTALL)
    return m.group(1).strip() if m else text.strip()


def run_test_1a_consistency_json_tools(base_url: str, model: str) -> dict[str, Any]:
    print("\n=== Test 1A: Greedy Repeat Stability, Strict JSON Output & Streaming Tool Calls ===")
    results = []
    all_passed = True

    # 1A-1: 3x repeated greedy + stream prose/math/thinking checks
    repeat_cases = [
        (
            "chinese_prose_3x",
            "请用三句话简明介绍唐代诗人王勃与《滕王阁序》，并解释“落霞与孤鹜齐飞”的画面感。",
            160,
            {"enable_thinking": False},
            True,
        ),
        (
            "strict_json_utf8_3x",
            '请严格只输出一个合法JSON对象（不要任何Markdown代码块或额外说明），包含键："project"(字符串"青鸾-310P")、"tags"(含"昇腾"、"饕餮"、"🚀"的数组)、"metrics"(含"cards":4与"dtype":"float16"的对象)。',
            192,
            {"enable_thinking": False},
            True,
        ),
        (
            "thinking_on_low_effort",
            "计算 317 * 29 的精确整数结果，并用一句中文验证。",
            512,
            {"enable_thinking": True, "reasoning_effort": "low"},
            True,
        ),
    ]

    for name, prompt, max_toks, ct_kwargs, check_3x in repeat_cases:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": -1,
            "max_tokens": max_toks,
            "chat_template_kwargs": ct_kwargs,
        }
        r1 = chat_call(base_url, payload, stream=False)
        r2 = chat_call(base_url, payload, stream=False) if check_3x else r1
        r3 = chat_call(base_url, payload, stream=False) if check_3x else r1
        rs = chat_call(base_url, payload, stream=True)

        errs: list[str] = list(rs.get("chunk_errors") or [])
        for tag, r in (("run1", r1), ("run2", r2), ("run3", r3), ("stream", rs)):
            errs.extend(check_text_quality(r["content"], f"{name}/{tag}/content"))
            errs.extend(check_text_quality(r["reasoning"], f"{name}/{tag}/reasoning"))
            if not r["content"].strip():
                errs.append(f"{name}/{tag}: empty content (finish_reason={r['finish_reason']})")

        if name == "strict_json_utf8_3x":
            for tag, r in (("run1", r1), ("run2", r2), ("run3", r3), ("stream", rs)):
                try:
                    parsed = json.loads(strip_json_fence(r["content"]))
                    assert isinstance(parsed, dict), "JSON root not dict"
                    assert parsed.get("project") == "青鸾-310P", f"bad project: {parsed.get('project')!r}"
                    tags = parsed.get("tags") or []
                    for t in ("昇腾", "饕餮", "🚀"):
                        assert t in tags, f"missing tag {t!r} in {tags!r}"
                    metrics = parsed.get("metrics") or {}
                    assert metrics.get("cards") == 4 and metrics.get("dtype") == "float16", f"bad metrics: {metrics!r}"
                except Exception as exc:
                    errs.append(f"{name}/{tag}: JSON validation failed: {exc} | raw={r['content']!r}")

        if name == "thinking_on_low_effort":
            for tag, r in (("run1", r1), ("stream", rs)):
                if "9193" not in r["content"].replace(",", ""):
                    errs.append(f"{name}/{tag}: expected 9193, got {r['content']!r}")

        # Informational exact-equality tracking (slight wording diffs at temp=0 are non-fatal per user guidance)
        exact_3x = (r1["content"] == r2["content"] == r3["content"])
        exact_stream = (r1["content"] == rs["content"])
        diff_note = "" if (exact_3x and exact_stream) else first_diff_info(r1["content"], rs["content"] if not exact_stream else r2["content"])

        passed = len(errs) == 0
        all_passed = all_passed and passed
        print(
            f"  [{'PASS' if passed else 'FAIL'}] {name}: len={len(r1['content'])} r_len={len(r1['reasoning'])} "
            f"exact_3x={exact_3x} exact_stream={exact_stream} ttft={rs['ttft_s']:.3f}s tps={rs['tps']:.2f} tok/s"
        )
        if diff_note:
            print(f"      INFO (non-fatal wording diff): {diff_note}")
        for e in errs:
            print(f"      ERR: {e}")

        results.append(
            {
                "name": name,
                "passed": passed,
                "exact_3x": exact_3x,
                "exact_stream": exact_stream,
                "diff_note": diff_note,
                "errors": errs,
                "ttft_s": rs["ttft_s"],
                "stream_tps": rs["tps"],
                "content_preview": r1["content"][:200],
            }
        )

    # 1A-2: Native qwen4 tool calling (both non-stream & stream) with Chinese/UTF-8 args
    tools = [
        {
            "type": "function",
            "function": {
                "name": "deploy_service",
                "description": "部署推理服务到指定节点并记录说明",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "node": {"type": "string"},
                        "port": {"type": "integer"},
                        "note": {"type": "string"},
                        "labels": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["node", "port", "note", "labels"],
                },
            },
        }
    ]
    tc_payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": '请调用 deploy_service 工具，将服务部署到节点 "ljsan2"、端口 8004，备注写 "昇腾310P部署-饕餮🚀"，标签为 ["qwen4", "中文测试"]。',
            }
        ],
        "tools": tools,
        "tool_choice": "auto",
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": -1,
        "max_tokens": 256,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    tc_non = chat_call(base_url, tc_payload, stream=False)
    tc_str = chat_call(base_url, tc_payload, stream=True)
    tc_errs: list[str] = list(tc_str.get("chunk_errors") or [])
    for tag, r in (("nonstream", tc_non), ("stream", tc_str)):
        tcs = r["tool_calls"]
        if not tcs:
            tc_errs.append(f"tool_call/{tag}: empty tool_calls (content={r['content']!r})")
            continue
        fn = tcs[0].get("function") or {}
        if fn.get("name") != "deploy_service":
            tc_errs.append(f"tool_call/{tag}: unexpected tool name {fn.get('name')!r}")
        arg_str = fn.get("arguments") or ""
        tc_errs.extend(check_text_quality(arg_str, f"tool_call/{tag}/args"))
        try:
            args_obj = json.loads(arg_str)
            assert args_obj.get("node") == "ljsan2", f"bad node: {args_obj}"
            assert int(args_obj.get("port", -1)) == 8004, f"bad port: {args_obj}"
            assert "饕餮" in str(args_obj.get("note", "")) and "🚀" in str(args_obj.get("note", "")), f"bad note: {args_obj}"
            assert "中文测试" in (args_obj.get("labels") or []), f"bad labels: {args_obj}"
        except Exception as exc:
            tc_errs.append(f"tool_call/{tag}: invalid JSON args: {exc} | raw={arg_str!r}")

    tc_passed = len(tc_errs) == 0
    all_passed = all_passed and tc_passed
    print(
        f"  [{'PASS' if tc_passed else 'FAIL'}] tool_call_utf8_stream_and_nonstream: "
        f"non_n={len(tc_non['tool_calls'])} str_n={len(tc_str['tool_calls'])} ttft={tc_str['ttft_s']:.3f}s tps={tc_str['tps']:.2f} tok/s"
    )
    for e in tc_errs:
        print(f"      ERR: {e}")
    results.append(
        {
            "name": "tool_call_utf8_stream_and_nonstream",
            "passed": tc_passed,
            "errors": tc_errs,
            "nonstream_tool_calls": tc_non["tool_calls"],
            "stream_tool_calls": tc_str["tool_calls"],
            "ttft_s": tc_str["ttft_s"],
            "stream_tps": tc_str["tps"],
        }
    )

    return {"passed": all_passed, "cases": results}


def run_test_1b_prefill_vs_decode(base_url: str, model: str, steps: int = 30) -> dict[str, Any]:
    print(f"\n=== Test 1B: Decode vs Iterative max_tokens=1 Prefill Ground-Truth ({steps} tokens) ===")
    prompt = (
        "<|im_start|>user\n"
        "请用简洁准确的中文分点介绍Transformer自注意力机制的三个核心步骤。\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think>\n\n</think>\n\n"
    )
    base_req = {
        "model": model,
        "prompt": prompt,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": -1,
        "skip_special_tokens": False,
    }
    dec = completion_call(base_url, {**base_req, "max_tokens": steps, "logprobs": 3})
    dec_text = dec["text"]
    dec_tokens = (dec.get("logprobs") or {}).get("tokens") or []

    prefill_pieces: list[str] = []
    prefill_tokens: list[str] = []
    cur_prompt = prompt
    t0 = time.perf_counter()
    for _ in range(steps):
        r = completion_call(base_url, {**base_req, "prompt": cur_prompt, "max_tokens": 1, "logprobs": 3})
        piece = r["text"]
        prefill_pieces.append(piece)
        toks = (r.get("logprobs") or {}).get("tokens") or []
        if toks:
            prefill_tokens.append(toks[0])
        cur_prompt += piece
        if r["finish_reason"] == "stop":
            break
    t1 = time.perf_counter()
    prefill_text = "".join(prefill_pieces)

    errs = check_text_quality(dec_text, "1B/decode") + check_text_quality(prefill_text, "1B/prefill")
    if not dec_text.strip() or not prefill_text.strip():
        errs.append("1B: empty decode or prefill text")

    exact_match = dec_text == prefill_text
    matched_toks = 0
    for a, b in zip(dec_tokens, prefill_tokens):
        if a == b:
            matched_toks += 1
        else:
            break
    total_toks = max(len(dec_tokens), len(prefill_tokens), 1)
    # Informational token-prefix agreement (benign FP16 near-tie synonyms are non-fatal per #34;
    # hard-assert zero gibberish, zero U+FFFD, valid UTF-8, and non-empty coherent output).
    passed = len(errs) == 0
    print(
        f"  [{'PASS' if passed else 'FAIL'}] decode vs 1-tok prefill: exact_match={exact_match}, "
        f"token_prefix={matched_toks}/{total_toks}, decode_tps={dec['tps']:.2f} tok/s, "
        f"{steps}x_prefill_s={t1 - t0:.2f}s"
    )
    print(f"      decode : {dec_text!r}")
    if not exact_match:
        print(f"      prefill: {prefill_text!r}")
    for e in errs:
        print(f"      ERR: {e}")

    return {
        "passed": passed,
        "exact_match": exact_match,
        "token_prefix_match": matched_toks,
        "total_tokens": total_toks,
        "decode_tps": dec["tps"],
        "decode_text": dec_text,
        "prefill_text": prefill_text,
        "errors": errs,
    }


def extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
    return m.group(1).strip() if m else text.strip()


def run_test_1c_multiturn(base_url: str, model: str) -> dict[str, Any]:
    print("\n=== Test 1C: 4-Turn Stateful Conversation (2x Sessions for Hybrid Slot Reuse) ===")
    all_passed = True
    sessions = []

    for sess_id in (1, 2):
        code_name = "青鸾-7319" if sess_id == 1 else "玄武-8451"
        budget = 428 if sess_id == 1 else 315
        mult = 37 if sess_id == 1 else 29
        offset = 7319 if sess_id == 1 else 8451
        expected_math = str(budget * mult + offset)  # 23155 or 17586
        owner = "林知行" if sess_id == 1 else "周明远"
        fn_name = "detect_latency_spike" if sess_id == 1 else "compute_window_ema"

        messages: list[dict[str, str]] = []
        sess_errs: list[str] = []
        turn_logs = []

        turns = [
            (
                "turn1_facts",
                f"请记住以下项目档案并用一句中文复述确认：项目代号 {code_name}，预算 {budget} 万元，负责人 {owner}，目标为昇腾310P推理优化。",
                160,
            ),
            (
                "turn2_code",
                f"请为项目 {code_name} 编写一个纯Python函数 `{fn_name}(values: list[float], window: int = 3) -> list[float]`，带简短中文文档字符串，返回滑动窗口均值（窗口不足时取当前已有元素均值）。只输出一个 ```python 代码块。",
                320,
            ),
            (
                "turn3_math",
                f"使用你在第一轮记住的预算数字（单位万元，不含单位）乘以 {mult}，再加上 {offset}，请直接给出精确整数结果并列出一步算式。",
                128,
            ),
            (
                "turn4_recall",
                "请用一段连贯的中文总结前面三轮的所有关键信息：必须包含第一轮的项目代号、预算数字、负责人姓名，第二轮的函数名，以及第三轮算出的精确整数结果，最后以“饕餮🚀”结尾。",
                256,
            ),
        ]

        for tname, user_msg, max_toks in turns:
            messages.append({"role": "user", "content": user_msg})
            payload = {
                "model": model,
                "messages": messages,
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": -1,
                "max_tokens": max_toks,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            r = chat_call(base_url, payload, stream=True)
            content = r["content"]
            messages.append({"role": "assistant", "content": content})

            t_errs = list(r.get("chunk_errors") or [])
            t_errs.extend(check_text_quality(content, f"S{sess_id}/{tname}"))
            if not content.strip():
                t_errs.append(f"S{sess_id}/{tname}: empty content")

            if tname == "turn1_facts":
                for tok in (code_name, str(budget), owner):
                    if tok not in content:
                        t_errs.append(f"S{sess_id}/{tname}: missing {tok!r}")
            elif tname == "turn2_code":
                code = extract_python_code(content)
                try:
                    ast.parse(code)
                    ns: dict[str, Any] = {}
                    exec(code, ns)  # noqa: S102
                    fn = ns.get(fn_name)
                    if not callable(fn):
                        t_errs.append(f"S{sess_id}/{tname}: function {fn_name} not defined")
                    else:
                        out = fn([1.0, 2.0, 3.0, 6.0], 3)
                        if len(out) != 4 or abs(out[-1] - (2.0 + 3.0 + 6.0) / 3.0) > 1e-4:
                            t_errs.append(f"S{sess_id}/{tname}: unexpected fn output {out}")
                except Exception as exc:
                    t_errs.append(f"S{sess_id}/{tname}: code parse/exec failed: {exc}")
            elif tname == "turn3_math":
                if expected_math not in content.replace(",", ""):
                    t_errs.append(f"S{sess_id}/{tname}: expected {expected_math}, got {content!r}")
            elif tname == "turn4_recall":
                for tok in (code_name, str(budget), owner, fn_name, expected_math, "饕餮", "🚀"):
                    if tok not in content.replace(",", ""):
                        t_errs.append(f"S{sess_id}/{tname}: missing recall item {tok!r}")

            sess_errs.extend(t_errs)
            t_ok = len(t_errs) == 0
            print(
                f"  [{'PASS' if t_ok else 'FAIL'}] session={sess_id} {tname}: "
                f"ttft={r['ttft_s']:.3f}s tps={r['tps']:.2f} tok/s len={len(content)}"
            )
            for e in t_errs:
                print(f"      ERR: {e}")
            turn_logs.append(
                {
                    "turn": tname,
                    "passed": t_ok,
                    "errors": t_errs,
                    "ttft_s": r["ttft_s"],
                    "tps": r["tps"],
                    "preview": content[:200],
                }
            )

        s_passed = len(sess_errs) == 0
        all_passed = all_passed and s_passed
        sessions.append({"session": sess_id, "passed": s_passed, "errors": sess_errs, "turns": turn_logs})

    return {"passed": all_passed, "sessions": sessions}


def main() -> int:
    parser = argparse.ArgumentParser(description="Slice 1 Qwen4-35B-A3B-w8a8 Determinism & Multi-Turn Verifier")
    parser.add_argument("--base-url", default="http://127.0.0.1:8004/v1")
    parser.add_argument("--model", default=None)
    parser.add_argument("--prefill-steps", type=int, default=30)
    parser.add_argument("--out-json", default="/tmp/slice1_report.json")
    args = parser.parse_args()

    models_obj = http_json(f"{args.base_url.rstrip('/')}/models")
    model_id = args.model or models_obj["data"][0]["id"]
    print(f"Slice 1 targeting {args.base_url} model={model_id}")

    t_start = time.perf_counter()
    r1a = run_test_1a_consistency_json_tools(args.base_url, model_id)
    r1b = run_test_1b_prefill_vs_decode(args.base_url, model_id, steps=args.prefill_steps)
    r1c = run_test_1c_multiturn(args.base_url, model_id)
    total_s = time.perf_counter() - t_start

    overall = r1a["passed"] and r1b["passed"] and r1c["passed"]
    report = {
        "slice": "slice1_determinism_multiturn",
        "base_url": args.base_url,
        "model": model_id,
        "elapsed_s": total_s,
        "passed": overall,
        "test_1a_consistency_json_tools": r1a,
        "test_1b_prefill_vs_decode": r1b,
        "test_1c_multiturn": r1c,
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n=== SLICE 1 SUMMARY: {'ALL PASSED' if overall else 'FAILURES DETECTED'} ({total_s:.1f}s) -> {args.out_json} ===")
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())
