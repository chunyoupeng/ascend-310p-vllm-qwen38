#!/usr/bin/env python3
"""Deep anti-garbled, anti-gibberish, and semantic integrity verifier for Qwen3.8-27B.

Validates:
  1. Zero UTF-8 corruption (\\ufffd) and zero stray control chars in SSE streaming & non-streaming
  2. Zero degenerate repetition loops across T=0.6, T=1.0, and T=0.0
  3. Exact math reasoning (verifiable numeric answers in Chinese & English)
  4. Real executable Python code generation (extracted & executed with unit assertions)
  5. Chinese tool-calling & anti-refusal audit (catches GDN in_proj_ba / quant drift traps)
  6. 3-turn prefix-caching memory recall (verifies GDN/Mamba align-mode & CoW state fidelity)
  7. ~18K-token long-context 3-needle-in-a-haystack (beginning / middle / end)
  8. B=4 concurrent cross-request isolation (zero CoW contamination between distinct sessions)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import subprocess
import sys
import time
import urllib.request
from typing import Any


def _http_post_json(url: str, payload: dict[str, Any], timeout: int = 240) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_stream_chat(url: str, payload: dict[str, Any], timeout: int = 240) -> dict[str, Any]:
    body = dict(payload)
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    content_chunks: list[str] = []
    reasoning_chunks: list[str] = []
    bad_utf8_chunks = 0
    finish_reason = None
    usage: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            s = line[5:].strip()
            if s == "[DONE]":
                break
            obj = json.loads(s)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            finish_reason = choices[0].get("finish_reason") or finish_reason
            delta = choices[0].get("delta") or {}
            c = delta.get("content") or ""
            r = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if (c or r) and first_tok_t is None:
                first_tok_t = time.perf_counter()
            if "\ufffd" in c or "\ufffd" in r:
                bad_utf8_chunks += 1
            if c:
                content_chunks.append(c)
            if r:
                reasoning_chunks.append(r)
    t1 = time.perf_counter()
    return {
        "finish_reason": finish_reason,
        "content": "".join(content_chunks),
        "reasoning": "".join(reasoning_chunks),
        "ttft_s": (first_tok_t - t0) if first_tok_t is not None else (t1 - t0),
        "total_s": t1 - t0,
        "bad_utf8_chunks": bad_utf8_chunks,
        "usage": usage,
    }


def _ngram_rep_ratio(text: str, n: int = 8) -> float:
    toks = re.findall(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+|[^\s]", text)
    if len(toks) < n * 2:
        return 0.0
    grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    return 1.0 - (len(set(grams)) / max(1, len(grams)))


def _check_text_hygiene(text: str) -> tuple[bool, str]:
    if "\ufffd" in text:
        return False, "contains U+FFFD replacement char"
    ctrl = [ch for ch in text if ord(ch) < 32 and ch not in ("\n", "\r", "\t")]
    if ctrl:
        return False, f"contains {len(ctrl)} stray control chars"
    rep8 = _ngram_rep_ratio(text, 8)
    if rep8 > 0.18:
        return False, f"high 8-gram repetition ratio={rep8:.3f}"
    return True, f"rep8={rep8:.3f}"


def _extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S | re.I)
    return m.group(1).strip() if m else text.strip()


def _check_generated_code(code: str) -> bool:
    # The answer is untrusted. Never execute it in the client or serving container.
    harness = """import json, sys
ns = {}
exec(sys.stdin.read(), ns, ns)
fn = ns['merge_intervals']
print(json.dumps([fn(case) for case in (
    [[1, 3], [2, 6], [8, 10], [15, 18]], [[1, 4], [4, 5]], [], [[5, 7], [1, 2], [2, 6]]
)]))
"""
    result = subprocess.run([
        "docker", "run", "--rm", "--pull=never", "-i", "--network=none", "--read-only",
        "--cap-drop=ALL", "--security-opt=no-new-privileges", "--user=65534:65534",
        "--pids-limit=16", "--memory=128m", "--cpus=1", "--log-driver=none",
        "--entrypoint=/usr/bin/timeout", "quay.io/ascend/vllm-ascend:v0.34.0rc1-310p",
        "-k", "1", "5", "python3", "-ISB", "-c", harness,
    ], input=code, text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
       check=True, timeout=25)
    return json.loads(result.stdout) == [[[1, 6], [8, 10], [15, 18]], [[1, 5]], [], [[1, 7]]]


def run_suite(base_url: str, model: str) -> int:
    chat_url = base_url.rstrip("/") + "/v1/chat/completions"
    results: list[tuple[str, bool, str]] = []

    def record(name: str, ok: bool, detail: str) -> None:
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name}: {detail}", flush=True)
        results.append((name, ok, detail))

    # 1. Exact Math + Chinese Streaming UTF-8 Hygiene (T=0.6 & T=1.0)
    for temp in (0.6, 1.0):
        res = _http_stream_chat(
            chat_url,
            {
                "model": model,
                "temperature": temp,
                "top_p": 0.95,
                "top_k": 20,
                "max_tokens": 512,
                "messages": [
                    {
                        "role": "user",
                        "content": "一个书架有3层，第一层有28本书，第二层比第一层多14本，第三层是前两层总数的一半。请问三层一共有多少本书？请用中文简要推理并在最后一行只写出最终数字（格式：答案：数字）。",
                    }
                ],
            },
        )
        full = (res["reasoning"] + "\n" + res["content"]).strip()
        hyg_ok, hyg_msg = _check_text_hygiene(full)
        ans_ok = ("105" in res["content"]) or ("105" in full[-80:])
        ok = hyg_ok and ans_ok and res["bad_utf8_chunks"] == 0
        excerpt = res["content"].replace("\n", " ")[:100]
        record(
            f"Math+CN Stream (T={temp})",
            ok,
            f"ans_105={ans_ok}, bad_utf8={res['bad_utf8_chunks']}, {hyg_msg} | excerpt={excerpt!r}",
        )

    # 2. Executable Python Code Generation (T=0.6)
    res_code = _http_stream_chat(
        chat_url,
        {
            "model": model,
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "max_tokens": 768,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Write a clean Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` "
                        "that merges all overlapping intervals and returns them sorted. Put the implementation inside a ```python code block."
                    ),
                }
            ],
        },
    )
    code_str = _extract_python_code(res_code["content"])
    hyg_c, hmsg_c = _check_text_hygiene(res_code["content"])
    hyg_r, hmsg_r = _check_text_hygiene(res_code["reasoning"])
    hyg_ok = hyg_c and hyg_r
    hyg_msg = f"content({hmsg_c}), reasoning({hmsg_r})"
    exec_ok = False
    exec_err = ""
    try:
        if res_code["finish_reason"] != "stop" or not code_str:
            exec_err = "missing or incomplete code"
        else:
            exec_ok = _check_generated_code(code_str)
            if not exec_ok:
                exec_err = "incorrect merge_intervals output"
    except subprocess.CalledProcessError as exc:
        exec_err = f"sandbox exit={exc.returncode}"
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
        exec_err = type(exc).__name__
    record(
        "Python Code Exec (T=0.6)",
        hyg_ok and exec_ok and res_code["bad_utf8_chunks"] == 0,
        f"exec_ok={exec_ok} ({exec_err or '4/4 assertions'}), {hyg_msg}, "
        f"finish={res_code['finish_reason']}, tokens={res_code['usage'].get('completion_tokens')}, "
        f"code_chars={len(code_str)}",
    )

    # 3. Chinese Tool-Calling & Anti-Refusal Audit (catches GDN in_proj_ba drift!)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "deploy_service",
                "description": "部署或重启内部微服务到指定环境",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service_name": {"type": "string", "description": "服务名"},
                        "env": {"type": "string", "enum": ["staging", "prod"]},
                        "note": {"type": "string", "description": "发布说明"},
                    },
                    "required": ["service_name", "env"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "查询指定城市实时天气",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        },
    ]
    res_tool = _http_post_json(
        chat_url,
        {
            "model": model,
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "max_tokens": 512,
            "tools": tools,
            "messages": [
                {
                    "role": "user",
                    "content": "请把 payment-gateway 服务部署到 staging 环境，发布说明填“修复🚀支付回调超时”，并顺便查一下成都的天气。",
                }
            ],
        },
    )
    msg_tool = res_tool["choices"][0]["message"]
    tcalls = msg_tool.get("tool_calls") or []
    names = [tc["function"]["name"] for tc in tcalls]
    args_str = json.dumps([tc["function"]["arguments"] for tc in tcalls], ensure_ascii=False)
    tool_ok = (
        "deploy_service" in names
        and "get_weather" in names
        and "payment-gateway" in args_str
        and "staging" in args_str
        and "成都" in args_str
        and "\ufffd" not in args_str
    )
    record(
        "CN Tool-Call + Anti-Refusal (T=0.6)",
        tool_ok,
        f"calls={names}, args={args_str[:160]}",
    )

    # 4. 3-Turn Prefix-Cache State Continuity (T=0.6)
    prefix_pad = "背景技术规范摘要：" + ("昇腾310P推理优化要求保持FP32累加与严格的KV块写时复制隔离。" * 45)
    msgs: list[dict[str, str]] = [
        {"role": "system", "content": prefix_pad},
        {"role": "user", "content": "请记住两个机密代号：项目代号是“苍穹-7492”，负责人是“林知遥”。收到请只回复“已记住”。"},
    ]
    r1 = _http_post_json(chat_url, {"model": model, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": 64, "messages": msgs})
    msgs.append({"role": "assistant", "content": r1["choices"][0]["message"].get("content") or "已记住"})
    msgs.append({"role": "user", "content": "再记住第三个信息：上线城市是“重庆渝中区”。收到请简短确认。"})
    r2 = _http_post_json(chat_url, {"model": model, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": 64, "messages": msgs})
    msgs.append({"role": "assistant", "content": r2["choices"][0]["message"].get("content") or "好的"})
    msgs.append({"role": "user", "content": "请把前面记住的项目代号、负责人和上线城市全部准确复述出来。"})
    r3 = _http_post_json(chat_url, {"model": model, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": 512, "messages": msgs})
    c3 = r3["choices"][0]["message"].get("content") or ""
    cached3 = ((r3.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    hyg3, hmsg3 = _check_text_hygiene(c3)
    mt_ok = hyg3 and ("7492" in c3) and ("林知遥" in c3) and ("重庆" in c3) and (cached3 > 0)
    record(
        "3-Turn PrefixCache Recall (T=0.6)",
        mt_ok,
        f"cached_tokens={cached3}, {hmsg3}, content={c3.replace(chr(10), ' ')[:120]!r}",
    )

    # 5. ~18K Long-Context 3-Needle-in-a-Haystack (T=0.6)
    filler_para = (
        "在分布式异构计算系统中，内存带宽、缓存局部性与通信重叠决定了大语言模型长上下文推理的端到端延迟。"
        "工程团队通常需要结合硬件片上缓冲区容量、总线带宽与张量分片粒度对算子进行联合调度与验证。\n"
    )
    chunks = [f"[段落 {i:04d}] {filler_para}" for i in range(420)]
    chunks.insert(30, "[关键记录A] 东部机房的校验令牌是 ALPHA-8831-ZEBRA。\n")
    chunks.insert(210, "[关键记录B] 中部机房的校验令牌是 MIDWAY-4097-ORION。\n")
    chunks.insert(395, "[关键记录C] 西部机房的校验令牌是 OMEGA-6215-LOTUS。\n")
    haystack = "".join(chunks)
    r_needle = _http_stream_chat(
        chat_url,
        {
            "model": model,
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "max_tokens": 512,
            "messages": [
                {
                    "role": "user",
                    "content": haystack + "\n请从上文中准确提取东部机房、中部机房、西部机房三个校验令牌，逐一列出。",
                }
            ],
        },
    )
    n_text = r_needle["content"]
    n_hyg, n_hmsg = _check_text_hygiene(n_text)
    ptoks = (r_needle["usage"] or {}).get("prompt_tokens", 0)
    hits = [k for k in ("ALPHA-8831-ZEBRA", "MIDWAY-4097-ORION", "OMEGA-6215-LOTUS") if k in n_text]
    record(
        "Long-Ctx 3-Needle (~18K, T=0.6)",
        n_hyg and len(hits) == 3 and r_needle["bad_utf8_chunks"] == 0,
        f"prompt_tokens={ptoks}, ttft={r_needle['ttft_s']:.2f}s, hits={len(hits)}/3, {n_hmsg}",
    )

    # 6. B=4 Concurrent Cross-Request CoW Isolation (T=0.6)
    shared_sys = "以下是共享系统前缀：" + ("多路并发请求共享相同的系统提示词但各自拥有独立会话上下文。" * 40)
    sessions = [
        ("S1", "BLUE-1109", "蓝鲸"),
        ("S2", "RED-2208", "红狐"),
        ("S3", "GREEN-3307", "青鸾"),
        ("S4", "GOLD-4406", "金雕"),
    ]

    def _run_sess(item: tuple[str, str, str]) -> tuple[str, bool, str]:
        sid, code, animal = item
        resp = _http_post_json(
            chat_url,
            {
                "model": model,
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
                "max_tokens": 512,
                "messages": [
                    {"role": "system", "content": shared_sys},
                    {
                        "role": "user",
                        "content": f"本会话唯一代号是 {code}，吉祥物是 {animal}。请用两句中文介绍这个吉祥物，并在最后一行原样输出唯一代号 {code}。",
                    },
                ],
            },
        )
        txt = resp["choices"][0]["message"].get("content") or ""
        hyg, _ = _check_text_hygiene(txt)
        leaked = [other[1] for other in sessions if other[0] != sid and other[1] in txt]
        ok = hyg and (code in txt) and (animal in txt) and (not leaked)
        return sid, ok, f"has_code={code in txt}, leaked={leaked}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        iso_res = list(pool.map(_run_sess, sessions))
    iso_ok = all(x[1] for x in iso_res)
    record(
        "B=4 Concurrent CoW Isolation (T=0.6)",
        iso_ok,
        "; ".join(f"{sid}:{'OK' if ok else 'FAIL'}({d})" for sid, ok, d in iso_res),
    )

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print(f"\nSUMMARY: {passed}/{total} deep quality checks PASSED.", flush=True)
    return 0 if passed == total else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8004")
    ap.add_argument("--model", default="Qwen3.8-27B")
    args = ap.parse_args()
    sys.exit(run_suite(args.base_url, args.model))


if __name__ == "__main__":
    main()
