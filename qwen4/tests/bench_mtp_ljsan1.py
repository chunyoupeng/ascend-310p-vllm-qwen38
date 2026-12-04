#!/usr/bin/env python3
"""Benchmark & practical quality/encoding verifier for Qwen4-35B-A3B MTP on ljsan1:8005.

Checks:
1. /health, /v1/models, and /metrics MTP speculative acceptance stats (before/after delta).
2. Practical quality & encoding:
   - Exact math (84729 * 63917 = 5415623493) + Chinese bio (zero U+FFFD, zero repeat loops)
   - Strict UTF-8 nested JSON output (json.loads verified)
   - Native qwen4 tool calling (non-streaming + streaming, nested Chinese/emoji args)
   - Executable Python code (LRUCache, ast.parse + exec unit tests)
   - Long-context >3K QSA needle retrieval
3. Speed benchmarks:
   - B=1 single-stream decode tok/s & TTFT (256-token Chinese technical generation)
   - B=4 concurrent streaming aggregate tok/s, per-stream tok/s & cross-request isolation
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: int = 180) -> Any:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_text(url: str, timeout: int = 30) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def stream_chat(base_url: str, payload: dict[str, Any], timeout: int = 240) -> dict[str, Any]:
    body = dict(payload)
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_acc: dict[int, dict[str, Any]] = {}
    usage = None
    finish_reason = None
    chunks = 0

    with urllib.request.urlopen(req, timeout=timeout) as resp:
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
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            if choices[0].get("finish_reason"):
                finish_reason = choices[0]["finish_reason"]
            c = delta.get("content")
            r = delta.get("reasoning_content") or delta.get("reasoning")
            if c:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                content_parts.append(c)
                chunks += 1
            if r:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                reasoning_parts.append(r)
                chunks += 1
            for tc in delta.get("tool_calls") or []:
                idx = int(tc.get("index", 0))
                slot = tool_calls_acc.setdefault(
                    idx, {"id": tc.get("id", ""), "name": "", "arguments": ""}
                )
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["arguments"] += fn["arguments"]

    elapsed = time.perf_counter() - t0
    if ttft is None:
        ttft = elapsed
    comp_tokens = int((usage or {}).get("completion_tokens") or chunks)
    decode_time = max(elapsed - ttft, 1e-4)
    decode_tps = max(comp_tokens - 1, 1) / decode_time if comp_tokens > 1 else comp_tokens / max(elapsed, 1e-4)
    e2e_tps = comp_tokens / max(elapsed, 1e-4)
    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": [tool_calls_acc[k] for k in sorted(tool_calls_acc)],
        "usage": usage or {},
        "finish_reason": finish_reason,
        "ttft": ttft,
        "elapsed": elapsed,
        "completion_tokens": comp_tokens,
        "decode_tps": decode_tps,
        "e2e_tps": e2e_tps,
    }


def parse_spec_metrics(metrics_text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    patterns = {
        "num_drafts": r"^vllm:spec_decode_num_drafts(?:_total)?(?:\{[^}]*\})?\s+([0-9.eE+-]+)$",
        "num_draft_tokens": r"^vllm:spec_decode_num_draft_tokens(?:_total)?(?:\{[^}]*\})?\s+([0-9.eE+-]+)$",
        "num_accepted_tokens": r"^vllm:spec_decode_num_accepted_tokens(?:_total)?(?:\{[^}]*\})?\s+([0-9.eE+-]+)$",
    }
    for key, pat in patterns.items():
        vals = [float(m.group(1)) for m in re.finditer(pat, metrics_text, flags=re.M)]
        if vals:
            out[key] = sum(vals)
    for m in re.finditer(
        r'^vllm:spec_decode_num_accepted_tokens_per_pos(?:_total)?\{[^}]*position="(\d+)"[^}]*\}\s+([0-9.eE+-]+)$',
        metrics_text,
        flags=re.M,
    ):
        pos_key = f"pos_{m.group(1)}"
        out[pos_key] = out.get(pos_key, 0.0) + float(m.group(2))
    return out


def check_text_clean(text: str) -> list[str]:
    issues: list[str] = []
    if "\ufffd" in text:
        issues.append("contains_ufffd")
    for bad in ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"):
        if bad in text:
            issues.append(f"leaked_tag:{bad}")
    # Check 6-gram char repetition rate on whitespace-collapsed prose/code
    compact = re.sub(r"[\s\-─═┌┐└┘│┬┴┼|]+", " ", text).strip()
    if len(compact) >= 120:
        grams = [compact[i : i + 6] for i in range(len(compact) - 5)]
        repeat_rate = 1.0 - len(set(grams)) / max(len(grams), 1)
        if repeat_rate > 0.30:
            issues.append(f"high_repeat_rate:{repeat_rate:.3f}")
    return issues


def extract_json_block(text: str) -> str:
    s = text.strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", s)
    if m:
        return m.group(1).strip()
    start = s.find("{")
    end = s.rfind("}")
    if start >= 0 and end > start:
        return s[start : end + 1]
    return s


def extract_python_block(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n([\s\S]*?)```", text)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```(?:python)?\s*([\s\S]*)", text)
    if m2:
        return m2.group(1).strip()
    return text.strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8005/v1")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--out-json", default="/tmp/mtp_ljsan1_report.json")
    args = ap.parse_args()

    root_url = args.base_url.rsplit("/v1", 1)[0]
    report: dict[str, Any] = {"base_url": args.base_url, "model": args.model, "checks": {}}
    failures: list[str] = []

    # 0. Health + metrics baseline
    assert http_text(f"{root_url}/health") is not None
    models = [m["id"] for m in http_json(f"{args.base_url}/models").get("data", [])]
    print(f"[INFO] Models: {models}")
    m_before = parse_spec_metrics(http_text(f"{root_url}/metrics"))
    print(f"[INFO] Spec metrics before: {m_before}")

    # 1. Exact Math + Chinese UTF-8 sanity
    r_math = http_json(
        f"{args.base_url}/chat/completions",
        {
            "model": args.model,
            "messages": [
                {"role": "user", "content": "请逐步计算 84729 * 63917，并在最后一行只输出纯数字结果。"}
            ],
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": -1,
            "max_tokens": 512,
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"},
        },
    )
    msg_math = r_math["choices"][0]["message"]
    math_text = (msg_math.get("content") or "") + "\n" + (msg_math.get("reasoning_content") or msg_math.get("reasoning") or "")
    math_ok = ("5415623493" in math_text.replace(",", "")) and not check_text_clean(msg_math.get("content") or "")
    report["checks"]["exact_math"] = {"ok": math_ok, "content": (msg_math.get("content") or "")[:200]}
    print(f"[{'PASS' if math_ok else 'FAIL'}] exact_math: {(msg_math.get('content') or '')[:120]!r}")
    if not math_ok:
        failures.append("exact_math")

    # 2. Strict UTF-8 JSON (non-stream)
    r_json = http_json(
        f"{args.base_url}/chat/completions",
        {
            "model": args.model,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "只输出严格合法的 JSON 对象（不要任何解释），包含字段："
                        "node='青鸾-310P', rare='饕餮魑魅龘靐', emoji='🚀👨‍👩‍👧‍👦', "
                        "cards=[0,2,4,6], nested={'status':'正常','ok':true}。"
                    ),
                }
            ],
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": -1,
            "max_tokens": 256,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    raw_json_text = r_json["choices"][0]["message"].get("content") or ""
    json_issues = check_text_clean(raw_json_text)
    parsed_json = None
    try:
        parsed_json = json.loads(extract_json_block(raw_json_text))
        json_ok = (
            isinstance(parsed_json, dict)
            and parsed_json.get("node") == "青鸾-310P"
            and "饕餮" in str(parsed_json.get("rare", ""))
            and "🚀" in str(parsed_json.get("emoji", ""))
            and not json_issues
        )
    except Exception as exc:
        json_ok = False
        json_issues.append(f"json_err:{exc}")
    report["checks"]["strict_json"] = {"ok": json_ok, "issues": json_issues, "parsed": parsed_json}
    print(f"[{'PASS' if json_ok else 'FAIL'}] strict_json: parsed={parsed_json} issues={json_issues}")
    if not json_ok:
        failures.append("strict_json")

    # 3. Native qwen4 Tool Calling (non-stream + stream)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city",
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
    tool_prompt = "What is the current weather in Shanghai? Use celsius."
    for is_stream in (False, True):
        key = "tool_call_stream" if is_stream else "tool_call_nonstream"
        payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": tool_prompt}],
            "tools": tools,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": -1,
            "max_tokens": 256,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        tc_ok = False
        tc_parsed = None
        tc_err = ""
        try:
            if not is_stream:
                resp = http_json(f"{args.base_url}/chat/completions", payload)
                tcs = resp["choices"][0]["message"].get("tool_calls") or []
                if tcs:
                    fn = tcs[0]["function"]
                    tc_parsed = {"name": fn["name"], "arguments": json.loads(fn["arguments"])}
            else:
                res = stream_chat(args.base_url, payload)
                if res["tool_calls"]:
                    tc0 = res["tool_calls"][0]
                    tc_parsed = {"name": tc0["name"], "arguments": json.loads(tc0["arguments"])}
            if tc_parsed and tc_parsed["name"] == "get_weather":
                a = tc_parsed["arguments"]
                tc_ok = (
                    "shanghai" in str(a.get("city", "")).lower()
                    and "\ufffd" not in json.dumps(a, ensure_ascii=False)
                )
        except Exception as exc:
            tc_err = str(exc)
        report["checks"][key] = {"ok": tc_ok, "parsed": tc_parsed, "err": tc_err}
        print(f"[{'PASS' if tc_ok else 'FAIL'}] {key}: parsed={tc_parsed} err={tc_err}")
        if not tc_ok:
            failures.append(key)

    # 3b. Complex Chinese/UTF-8 Tool Calling (non-stream + stream, tests XML <invoke> fallback too)
    cn_tools = [
        {
            "type": "function",
            "function": {
                "name": "deploy_service",
                "description": "部署模型推理服务到指定节点",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "node": {"type": "string"},
                        "model_path": {"type": "string"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "note": {"type": "string"},
                    },
                    "required": ["node", "model_path", "tags", "note"],
                },
            },
        }
    ]
    cn_tool_prompt = (
        "请调用 deploy_service 工具，将 /home/models/Qwen4-35B-A3B-w8a8 部署到节点 ljsan1，"
        "tags 为 ['昇腾310P', 'MTP'], note 为 '饕餮测试🚀'。"
    )
    for is_stream in (False, True):
        key = "cn_tool_call_stream" if is_stream else "cn_tool_call_nonstream"
        payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": cn_tool_prompt}],
            "tools": cn_tools,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": -1,
            "max_tokens": 512,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        tc_ok = False
        tc_parsed = None
        tc_err = ""
        try:
            if not is_stream:
                resp = http_json(f"{args.base_url}/chat/completions", payload)
                tcs = resp["choices"][0]["message"].get("tool_calls") or []
                if tcs:
                    fn = tcs[0]["function"]
                    tc_parsed = {"name": fn["name"], "arguments": json.loads(fn["arguments"])}
            else:
                res = stream_chat(args.base_url, payload)
                if res["tool_calls"]:
                    tc0 = res["tool_calls"][0]
                    tc_parsed = {"name": tc0["name"], "arguments": json.loads(tc0["arguments"])}
            if tc_parsed and tc_parsed["name"] == "deploy_service":
                a = tc_parsed["arguments"]
                tc_ok = (
                    a.get("node") == "ljsan1"
                    and "Qwen4-35B-A3B-w8a8" in str(a.get("model_path", ""))
                    and "饕餮" in str(a.get("note", ""))
                    and "\ufffd" not in json.dumps(a, ensure_ascii=False)
                )
        except Exception as exc:
            tc_err = str(exc)
        report["checks"][key] = {"ok": tc_ok, "parsed": tc_parsed, "err": tc_err}
        print(f"[{'PASS' if tc_ok else 'FAIL'}] {key}: parsed={tc_parsed} err={tc_err}")
        if not tc_ok:
            failures.append(key)

    # 4. Executable Python LRUCache
    r_code = http_json(
        f"{args.base_url}/chat/completions",
        {
            "model": args.model,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "请只输出一个 ```python 代码块，实现类 LRUCache(capacity: int)，"
                        "包含中文文档字符串与 get(key) -> int (不存在返回 -1) 和 put(key, value) 方法。"
                    ),
                }
            ],
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": -1,
            "max_tokens": 768,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    code_raw = r_code["choices"][0]["message"].get("content") or ""
    code_src = extract_python_block(code_raw)
    code_ok = False
    code_err = ""
    try:
        ast.parse(code_src)
        harness = (
            code_src
            + "\n\nc = LRUCache(2)\nc.put(1, 10)\nc.put(2, 20)\nassert c.get(1) == 10\n"
            + "c.put(3, 30)\nassert c.get(2) == -1\nassert c.get(3) == 30\nprint('LRU_OK')\n"
        )
        proc = subprocess.run([sys.executable, "-c", harness], capture_output=True, text=True, timeout=10)
        code_ok = proc.returncode == 0 and "LRU_OK" in proc.stdout and not check_text_clean(code_raw)
        if not code_ok:
            code_err = (proc.stderr or code_raw)[:200]
    except Exception as exc:
        code_err = f"{exc} | raw={code_raw[:160]!r}"
    report["checks"]["python_lru_exec"] = {"ok": code_ok, "err": code_err}
    print(f"[{'PASS' if code_ok else 'FAIL'}] python_lru_exec: err={code_err}")
    if not code_ok:
        failures.append("python_lru_exec")

    # 5. Long-Context >3K QSA Needle Retrieval
    filler = "分布式系统在大规模异构推理集群中需要兼顾显存带宽、缓存复用与通信延迟优化。" * 180
    needle = "【核心校验密钥：KUNPENG-MTP-7391-X】"
    long_prompt = filler[: len(filler) // 2] + "\n" + needle + "\n" + filler[len(filler) // 2 :] + "\n请仅输出文本中的核心校验密钥。"
    r_qsa = stream_chat(
        args.base_url,
        {
            "model": args.model,
            "messages": [{"role": "user", "content": long_prompt}],
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": -1,
            "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    qsa_ok = ("KUNPENG-MTP-7391-X" in r_qsa["content"]) and not check_text_clean(r_qsa["content"])
    report["checks"]["qsa_long_ctx"] = {
        "ok": qsa_ok,
        "prompt_tokens": r_qsa["usage"].get("prompt_tokens"),
        "ttft": round(r_qsa["ttft"], 3),
        "content": r_qsa["content"][:120],
    }
    print(
        f"[{'PASS' if qsa_ok else 'FAIL'}] qsa_long_ctx: prompt_tok={r_qsa['usage'].get('prompt_tokens')} "
        f"ttft={r_qsa['ttft']:.2f}s content={r_qsa['content'][:80]!r}"
    )
    if not qsa_ok:
        failures.append("qsa_long_ctx")

    # 6. B=1 Streaming Speed Benchmark (256 tokens)
    r_b1 = stream_chat(
        args.base_url,
        {
            "model": args.model,
            "messages": [
                {
                    "role": "user",
                    "content": "请用中文详细阐述大模型推理中的投机解码（Speculative Decoding / MTP）原理、接受率与硬件带宽权衡，包含小标题与要点。",
                }
            ],
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": -1,
            "max_tokens": 256,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    b1_issues = check_text_clean(r_b1["content"])
    b1_ok = r_b1["completion_tokens"] >= 100 and not b1_issues
    report["checks"]["bench_b1"] = {
        "ok": b1_ok,
        "completion_tokens": r_b1["completion_tokens"],
        "ttft_s": round(r_b1["ttft"], 3),
        "elapsed_s": round(r_b1["elapsed"], 3),
        "decode_tps": round(r_b1["decode_tps"], 2),
        "e2e_tps": round(r_b1["e2e_tps"], 2),
        "issues": b1_issues,
        "sample": r_b1["content"][:160],
    }
    print(
        f"[{'PASS' if b1_ok else 'FAIL'}] bench_b1: tok={r_b1['completion_tokens']} "
        f"ttft={r_b1['ttft']:.3f}s decode={r_b1['decode_tps']:.2f} tok/s e2e={r_b1['e2e_tps']:.2f} tok/s issues={b1_issues}"
    )
    if not b1_ok:
        failures.append("bench_b1")

    # 7. B=4 Concurrent Streaming Speed Benchmark
    prompts_b4 = [
        ("TAG-A", "请以 [TAG-A] 开头，用中文介绍唐代诗人李白与杜甫的风格对比。"),
        ("TAG-B", "请以 [TAG-B] 开头，用中文解释操作系统虚拟内存分页机制与 TLB 命中率。"),
        ("TAG-C", "请以 [TAG-C] 开头，用中文介绍稀疏注意力与线性注意力在长上下文中的优势。"),
        ("TAG-D", "请以 [TAG-D] 开头，用中文介绍中国古典建筑斗拱的结构力学原理。"),
    ]
    t_b4_0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(
                stream_chat,
                args.base_url,
                {
                    "model": args.model,
                    "messages": [{"role": "user", "content": p}],
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "top_k": -1,
                    "max_tokens": 192,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            for _, p in prompts_b4
        ]
        res_b4 = [f.result() for f in futs]
    b4_wall = time.perf_counter() - t_b4_0
    b4_tot_tok = sum(r["completion_tokens"] for r in res_b4)
    b4_agg_tps = b4_tot_tok / max(b4_wall, 1e-4)
    b4_avg_stream_tps = sum(r["decode_tps"] for r in res_b4) / len(res_b4)
    b4_ok = True
    b4_issues = []
    for (tag, _), r in zip(prompts_b4, res_b4):
        iss = check_text_clean(r["content"])
        if tag not in r["content"][:40]:
            iss.append(f"missing_tag:{tag}")
        if iss:
            b4_ok = False
            b4_issues.append({tag: iss})
    report["checks"]["bench_b4"] = {
        "ok": b4_ok,
        "total_tokens": b4_tot_tok,
        "wall_s": round(b4_wall, 3),
        "aggregate_tps": round(b4_agg_tps, 2),
        "avg_stream_decode_tps": round(b4_avg_stream_tps, 2),
        "issues": b4_issues,
    }
    print(
        f"[{'PASS' if b4_ok else 'FAIL'}] bench_b4: total_tok={b4_tot_tok} wall={b4_wall:.2f}s "
        f"agg={b4_agg_tps:.2f} tok/s avg_stream={b4_avg_stream_tps:.2f} tok/s issues={b4_issues}"
    )
    if not b4_ok:
        failures.append("bench_b4")

    # 8. Prometheus MTP acceptance delta
    m_after = parse_spec_metrics(http_text(f"{root_url}/metrics"))
    d_drafts = m_after.get("num_drafts", 0.0) - m_before.get("num_drafts", 0.0)
    d_draft_tok = m_after.get("num_draft_tokens", 0.0) - m_before.get("num_draft_tokens", 0.0)
    d_acc_tok = m_after.get("num_accepted_tokens", 0.0) - m_before.get("num_accepted_tokens", 0.0)
    acc_rate = (d_acc_tok / d_draft_tok) if d_draft_tok > 0 else 0.0
    mean_acc_len = (1.0 + d_acc_tok / d_drafts) if d_drafts > 0 else 1.0
    per_pos = {}
    for k in sorted(m_after):
        if k.startswith("pos_"):
            dv = m_after[k] - m_before.get(k, 0.0)
            per_pos[k] = round(dv / d_drafts, 4) if d_drafts > 0 else 0.0
    report["mtp_metrics"] = {
        "delta_drafts": d_drafts,
        "delta_draft_tokens": d_draft_tok,
        "delta_accepted_tokens": d_acc_tok,
        "acceptance_rate": round(acc_rate, 4),
        "mean_acceptance_length": round(mean_acc_len, 3),
        "per_pos_acceptance_rate": per_pos,
    }
    print(
        f"[INFO] MTP acceptance: drafts={d_drafts:.0f} draft_tok={d_draft_tok:.0f} "
        f"accepted={d_acc_tok:.0f} acc_rate={acc_rate*100:.1f}% mean_accept_len={mean_acc_len:.3f} per_pos={per_pos}"
    )

    report["failures"] = failures
    report["all_passed"] = len(failures) == 0
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[INFO] Saved report to {args.out_json} (all_passed={report['all_passed']})")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
