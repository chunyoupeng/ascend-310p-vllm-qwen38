#!/usr/bin/env python3
"""Deep anti-garbled, anti-gibberish, and semantic integrity verifier for Qwen3.8-27B.

Seven checks: two streaming Chinese math answers, sandboxed Python, Chinese
parallel tools, three-turn prefix recall, cold + warm long-context retrieval,
and B=4 cross-request isolation. Exit nonzero unless all seven pass.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import secrets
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
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            s = line[5:].strip()
            if s == "[DONE]":
                break
            obj = json.loads(s)
            if "error" in obj:
                raise ValueError(f"SSE server error: {obj['error']}")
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
        else:
            raise ValueError("SSE ended before [DONE]")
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


def _tool_args_ok(calls: list[dict[str, Any]]) -> bool:
    if len(calls) != 2:
        return False
    by_name = {}
    for call in calls:
        fn = call.get("function") or {}
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                return False
        if not isinstance(args, dict):
            return False
        by_name[fn.get("name")] = args
    deploy = by_name.get("deploy_service", {})
    city = by_name.get("get_weather", {}).get("city")
    return (deploy.get("service_name") == "payment-gateway"
            and deploy.get("env") == "staging"
            and deploy.get("note") == "修复🚀支付回调超时"
            and city in ("成都", "成都市", "四川省成都", "四川省成都市"))


def _needle_pair(chat_url: str, payload: dict[str, Any]) -> tuple[bool, str]:
    # A fresh salt prevents previous suite runs from warming the cold request.
    payload = dict(payload, cache_salt=secrets.token_hex(24))
    cold_prompt = None
    details = []
    passed = True
    for phase in ("cold", "warm"):
        response = _http_stream_chat(chat_url, payload)
        text = response["content"]
        clean, hygiene = _check_text_hygiene(text)
        tokens = set(re.findall(r"[A-Za-z0-9_-]+", text))
        hits = len(tokens.intersection(("ALPHA-8831-ZEBRA", "MIDWAY-4097-ORION", "OMEGA-6215-LOTUS")))
        usage = response["usage"]
        prompt = usage.get("prompt_tokens")
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        valid = type(prompt) is int and prompt >= 18000 and type(cached) is int
        if phase == "cold":
            cold_prompt = prompt
            cache_ok = valid and cached == 0
        else:
            # Same prompt: require reuse up to the last draft history window,
            # not merely a hit on a short shared template.
            cache_ok = valid and prompt == cold_prompt and 0 < prompt - cached < 2048
        ok = (clean and hits == 3 and cache_ok and response["bad_utf8_chunks"] == 0
              and response["finish_reason"] == "stop")
        passed = passed and ok
        details.append(f"{phase}: prompt_tokens={prompt}, cached_tokens={cached}, "
                       f"ttft={response['ttft_s']:.2f}s, hits={hits}/3, {hygiene}, ok={ok}")
    return passed, "; ".join(details)


def run_suite(base_url: str, model: str, recall_ack_tokens: int = 64) -> int:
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
        # Only the final visible line counts, not an intermediate or hidden calculation.
        last = res["content"].strip().split("\n")[-1]
        last = last.strip("*`$ ").replace(r"\boxed{105}", "105")
        ans_ok = bool(re.fullmatch(r"(?:(?:最终)?答案[是为:：\s]*)?[*`$ ]*105[*`$ ]*(?:本书?)?[。.]?", last))
        ok = hyg_ok and ans_ok and res["bad_utf8_chunks"] == 0 and res["finish_reason"] == "stop"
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
    names = [(tc.get("function") or {}).get("name") for tc in tcalls]
    args_str = json.dumps([(tc.get("function") or {}).get("arguments") for tc in tcalls], ensure_ascii=False)
    tool_ok = (_tool_args_ok(tcalls) and "\ufffd" not in args_str
               and res_tool["choices"][0].get("finish_reason") in ("tool_calls", "stop"))
    record(
        "CN Tool-Call + Anti-Refusal (T=0.6)",
        tool_ok,
        f"calls={names}, args={args_str[:160]}",
    )

    # 4. 3-Turn Prefix-Cache State Continuity (T=0.6)
    prefix_pad = "背景技术规范摘要：" + ("昇腾310P推理优化要求保持FP32累加与严格的KV块写时复制隔离。" * 45)
    msgs: list[dict[str, str]] = [
        {"role": "system", "content": prefix_pad},
    ]
    details = []
    turns_ok = True
    for turn, (question, cap) in enumerate((
        ("请记住两个机密代号：项目代号是“苍穹-7492”，负责人是“林知遥”。收到请只回复“已记住”。", recall_ack_tokens),
        ("再记住第三个信息：上线城市是“重庆渝中区”。收到请简短确认。", recall_ack_tokens),
        ("请把前面记住的项目代号、负责人和上线城市全部准确复述出来。", 512),
    ), 1):
        msgs.append({"role": "user", "content": question})
        response = _http_post_json(chat_url, {
            "model": model, "temperature": 0.6, "top_p": 0.95, "top_k": 20,
            "max_tokens": cap, "messages": msgs,
        })
        choice = response["choices"][0]
        msg = choice["message"]
        content = msg.get("content") or ""
        usage = response.get("usage") or {}
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
        clean, hygiene = _check_text_hygiene(content)
        valid = choice.get("finish_reason") == "stop" and bool(content.strip()) and clean
        turns_ok = turns_ok and valid
        details.append(f"turn={turn} finish={choice.get('finish_reason')} "
                       f"tokens={usage.get('completion_tokens')}/{cap} visible_chars={len(content.strip())} "
                       f"reasoning_chars={len(reasoning)} cached={cached} {hygiene}")
        msgs.append({"role": "assistant", "content": content})
    recalled = all(k in content for k in ("苍穹-7492", "林知遥", "重庆", "渝中区"))
    cache_ok = type(cached) is int and 0 < cached <= usage.get("prompt_tokens", 0)
    record(
        "3-Turn PrefixCache Recall (T=0.6)",
        turns_ok and recalled and cache_ok,
        f"turns_ok={turns_ok}, recalled={recalled}, cache_ok={cache_ok} | " + "; ".join(details),
    )

    # 5. >=18K Long-Context 3-Needle-in-a-Haystack (T=0.6)
    filler_para = (
        "在分布式异构计算系统中，内存带宽、缓存局部性与通信重叠决定了大语言模型长上下文推理的端到端延迟。"
        "工程团队通常需要结合硬件片上缓冲区容量、总线带宽与张量分片粒度对算子进行联合调度与验证。\n"
    )
    chunks = [f"[段落 {i:04d}] {filler_para}" for i in range(420)]
    chunks.insert(30, "[关键记录A] 东部机房的校验令牌是 ALPHA-8831-ZEBRA。\n")
    chunks.insert(210, "[关键记录B] 中部机房的校验令牌是 MIDWAY-4097-ORION。\n")
    chunks.insert(395, "[关键记录C] 西部机房的校验令牌是 OMEGA-6215-LOTUS。\n")
    haystack = "".join(chunks)
    needle_ok, needle_detail = _needle_pair(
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
    record("Long-Ctx 3-Needle (>=18K, T=0.6)", needle_ok, needle_detail)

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
        ok = hyg and code in txt and animal in txt and not leaked and resp["choices"][0].get("finish_reason") == "stop"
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
    return 0 if passed == total == 7 else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8004")
    ap.add_argument("--model", default="Qwen3.8-27B")
    ap.add_argument("--recall-ack-tokens", type=int, default=64,
                    help="first two recall turn budgets (default 64; use 512 for a separate diagnostic)")
    args = ap.parse_args()
    if args.recall_ack_tokens < 1:
        ap.error("--recall-ack-tokens must be positive")
    sys.exit(run_suite(args.base_url, args.model, args.recall_ack_tokens))


if __name__ == "__main__":
    main()
