#!/usr/bin/env python3
"""Comprehensive Qwen3.8-27B benchmark & verification suite for Ascend 310P3.

Measures:
1. B=1 decode TPS, ms/step, tok/step across:
   - T=1.0 (top_p=0.95, top_k=20)
   - T=0.6 (top_p=0.95, top_k=20)
   - T=0.6 (plain: top_p=1.0, top_k=-1)
   - T=0.3 (top_p=0.95, top_k=20)
   - T=0.0 (greedy)
2. B=4 concurrent decode (aggregate TPS, avg per-req TPS, ms/step, tok/step)
   at T=1.0 and T=0.6.
3. 20K cold (uncached) and 20K warm (prefix-cached) prefill TTFT + decode TPS.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import time
import urllib.request
from typing import Any

DEFAULT_CASES = [
    ("coding", [{"role": "user", "content": "用 Python 实现一个高性能的无锁环形缓冲区模拟器，并加上详细的单元测试和复杂度分析。"}]),
    ("reasoning", [{"role": "user", "content": "解释一下现代 CPU 缓存一致性协议 MESI 的状态转换机制，以及它对多线程原子操作和伪共享（false sharing）的影响。"}]),
    ("math", [{"role": "user", "content": "求解方程 x^3 - 6x^2 + 11x - 6 = 0，并推广讨论三次方程求根的卡尔达诺公式及其判别式几何意义。"}]),
]

B4_PROMPTS = [
    "Implement a thread-safe LRU cache in Python with O(1) get and put and explain edge cases.",
    "Derive the closed-form solution for the sum of squares 1^2 + 2^2 + ... + n^2 and prove it by induction.",
    "Explain how TCP congestion control (AIMD, Slow Start, Cubic, BBR) works in high-BDP networks.",
    "Write a concise SQL query using window functions to compute a 7-day moving average and rank top categories.",
]

DOC_SENTENCES = [
    "在分布式大语言模型推理系统中，流水线并行与张量并行的通信开销取决于互联带宽、隐藏层维度以及批次大小的协同优化。",
    "昇腾 Ascend 310P3 采用达芬奇架构 AI Core，在执行 W8A8 动态量化矩阵乘法时可以通过 FRACTAL_NZ 格式提升访存带宽利用率。",
    "前缀缓存机制通过共享相同系统提示词与历史文档的 KV Cache 块，将多轮对话与长文档检索场景的首字延迟降低一个数量级。",
    "混合线性注意力（Gated DeltaNet）与全注意力交替堆叠，在保持长上下文检索能力的同时显著减少了 KV Cache 显存占用。",
    "投机解码技术利用轻量级草稿模型并行生成候选 token 块，并由目标模型一次前向验证，从而在无损采样分布下大幅提升解码速度。",
    "操作系统内存管理中的写时复制（Copy-on-Write）和页表隔离机制保证了多进程并发访问共享只读数据时的安全性与效率。",
]


def _post(base: str, path: str, payload: dict[str, Any], timeout: int = 600):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=timeout)


def wait_health(base: str, timeout_s: int = 360) -> None:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(base + "/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError(f"Server at {base} did not become healthy within {timeout_s}s")


def get_spec_metrics(base: str) -> dict[str, float]:
    with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
        txt = r.read().decode("utf-8")
    out: dict[str, float] = {}
    for line in txt.splitlines():
        if line.startswith("vllm:spec_decode_num_"):
            k, v = line.split("} ")
            out[k + "}"] = float(v)
    return out


def _spec_delta(m0: dict[str, float], m1: dict[str, float]) -> tuple[float, float]:
    drafts = sum(m1[k] - m0.get(k, 0.0) for k in m1 if "spec_decode_num_drafts_total" in k)
    accepted = sum(m1[k] - m0.get(k, 0.0) for k in m1 if "spec_decode_num_accepted_tokens_total" in k)
    return drafts, accepted


def rep_ratio(text: str) -> float:
    if len(text) < 120:
        return 0.0
    grams = [text[i : i + 20] for i in range(0, len(text) - 20, 5)]
    return 1.0 - (len(set(grams)) / max(1, len(grams)))


def run_chat(
    base: str,
    model: str,
    messages: list[dict[str, str]],
    temp: float,
    max_tokens: int = 256,
    top_p: float = 0.95,
    top_k: int = 20,
    ignore_eos: bool = False,
) -> dict[str, Any]:
    m0 = get_spec_metrics(base)
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": top_p if temp > 0 else 1.0,
        "top_k": top_k if temp > 0 else -1,
        "ignore_eos": ignore_eos,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    tf = tl = None
    ptok = otok = cached = 0
    chunks: list[str] = []
    with _post(base, "/v1/chat/completions", payload) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line[6:] == "[DONE]":
                continue
            obj = json.loads(line[6:])
            usage = obj.get("usage")
            if usage:
                ptok = int(usage.get("prompt_tokens", 0))
                otok = int(usage.get("completion_tokens", 0))
                details = usage.get("prompt_tokens_details") or {}
                cached = int(details.get("cached_tokens", 0) or 0)
            ch = obj.get("choices") or []
            if ch:
                delta = ch[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning") or ""
                if txt:
                    now = time.perf_counter()
                    if tf is None:
                        tf = now
                    tl = now
                    chunks.append(txt)
    m1 = get_spec_metrics(base)
    drafts, accepted = _spec_delta(m0, m1)
    ttft = (tf - t0) if tf else 0.0
    dec_s = (tl - tf) if (tl and tf and tl > tf) else 1e-6
    tps = max(1, otok - 1) / dec_s
    ms_step = dec_s * 1000.0 / max(1.0, drafts) if drafts > 0 else 0.0
    tok_step = 1.0 + (accepted / drafts) if drafts > 0 else 1.0
    full_text = "".join(chunks)
    return {
        "ptok": ptok,
        "cached": cached,
        "otok": otok,
        "ttft": ttft,
        "dec_s": dec_s,
        "tps": tps,
        "ms_step": ms_step,
        "tok_step": tok_step,
        "drafts": drafts,
        "accepted": accepted,
        "rep": rep_ratio(full_text),
        "bad_utf8": full_text.count("\ufffd"),
    }


def run_b4_concurrent(
    base: str,
    model: str,
    temp: float,
    max_tokens: int = 256,
    top_p: float = 0.95,
    top_k: int = 20,
) -> dict[str, Any]:
    m0 = get_spec_metrics(base)
    t_wall0 = time.perf_counter()

    def _one(prompt: str) -> dict[str, Any]:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temp,
            "top_p": top_p if temp > 0 else 1.0,
            "top_k": top_k if temp > 0 else -1,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        t0 = time.perf_counter()
        tf = tl = None
        otok = 0
        with _post(base, "/v1/chat/completions", payload) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: ") or line[6:] == "[DONE]":
                    continue
                obj = json.loads(line[6:])
                if obj.get("usage"):
                    otok = int(obj["usage"].get("completion_tokens", 0))
                ch = obj.get("choices") or []
                if ch:
                    delta = ch[0].get("delta") or {}
                    txt = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if txt:
                        now = time.perf_counter()
                        if tf is None:
                            tf = now
                        tl = now
        dec_s = (tl - tf) if (tl and tf and tl > tf) else 1e-6
        return {
            "otok": otok,
            "ttft": (tf - t0) if tf else 0.0,
            "dec_s": dec_s,
            "tps": max(1, otok - 1) / dec_s,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_one, B4_PROMPTS))
    wall = time.perf_counter() - t_wall0
    m1 = get_spec_metrics(base)
    drafts, accepted = _spec_delta(m0, m1)
    tot_tok = sum(r["otok"] for r in results)
    avg_req_tps = sum(r["tps"] for r in results) / len(results)
    avg_dec_s = sum(r["dec_s"] for r in results) / len(results)
    # Note: drafts counts per-request spec steps, so batch steps ~= drafts / 4
    batch_steps = max(1.0, drafts / 4.0)
    ms_batch_step = avg_dec_s * 1000.0 / batch_steps if drafts > 0 else 0.0
    tok_step = 1.0 + (accepted / drafts) if drafts > 0 else 1.0
    return {
        "tot_tok": tot_tok,
        "wall": wall,
        "agg_tps": tot_tok / max(1e-6, wall),
        "avg_req_tps": avg_req_tps,
        "ms_step": ms_batch_step,
        "tok_step": tok_step,
    }


def _tokenize_len(base: str, model: str, text: str) -> int:
    with _post(base, "/tokenize", {"model": model, "prompt": text}, timeout=60) as r:
        obj = json.loads(r.read().decode("utf-8"))
        return int(obj["count"])


def build_doc(base: str, model: str, target_tokens: int, seed: int) -> str:
    rng = random.Random(seed)
    blocks = [f"[DOC-{seed}-{rng.randint(100000, 999999)}] 系统技术架构与性能分析档案：\n"]
    est_toks = 25
    while est_toks < target_tokens * 1.15:
        s = rng.choice(DOC_SENTENCES)
        tag = rng.randint(10, 9999)
        blocks.append(f"第{tag}节：{s}\n")
        est_toks += 42
    full = "".join(blocks)
    lo, hi = int(len(full) * 0.4), len(full)
    best = full[: (lo + hi) // 2]
    for _ in range(8):
        mid = (lo + hi) // 2
        cand = full[:mid]
        c = _tokenize_len(base, model, cand)
        best = cand
        if abs(c - target_tokens) <= 24:
            break
        if c < target_tokens:
            lo = mid
        else:
            hi = mid
    return best


def run_comp(
    base: str,
    model: str,
    prompt: str,
    temp: float,
    max_tokens: int,
    top_p: float = 0.95,
    top_k: int = 20,
) -> dict[str, Any]:
    m0 = get_spec_metrics(base)
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_k": top_k if temp > 0 else -1,
        "top_p": top_p if temp > 0 else 1.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    tf = tl = None
    ptok = otok = cached = 0
    with _post(base, "/v1/completions", payload) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line[6:] == "[DONE]":
                continue
            obj = json.loads(line[6:])
            usage = obj.get("usage")
            if usage:
                ptok = int(usage.get("prompt_tokens", 0))
                otok = int(usage.get("completion_tokens", 0))
                details = usage.get("prompt_tokens_details") or {}
                cached = int(details.get("cached_tokens", 0) or 0)
            ch = obj.get("choices") or []
            if ch and ch[0].get("text"):
                now = time.perf_counter()
                if tf is None:
                    tf = now
                tl = now
    m1 = get_spec_metrics(base)
    drafts, accepted = _spec_delta(m0, m1)
    ttft = (tf - t0) if tf else 0.0
    dec_s = (tl - tf) if (tl and tf and tl > tf) else 1e-6
    tps = max(1, otok - 1) / dec_s
    ms_step = dec_s * 1000.0 / max(1.0, drafts) if drafts > 0 else 0.0
    tok_step = 1.0 + (accepted / drafts) if drafts > 0 else 1.0
    return {
        "ptok": ptok,
        "cached": cached,
        "otok": otok,
        "ttft": ttft,
        "pf_tps": ptok / max(1e-6, ttft),
        "tps": tps,
        "ms_step": ms_step,
        "tok_step": tok_step,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen3.8-27B Ascend 310P3 benchmark suite")
    parser.add_argument("--port", type=int, default=8004)
    parser.add_argument("--tag", default="run")
    parser.add_argument("--model", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--skip-20k", action="store_true")
    parser.add_argument("--skip-b4", action="store_true")
    args = parser.parse_args()

    base = f"http://127.0.0.1:{args.port}"
    wait_health(base)

    # Warmup
    _ = run_chat(base, args.model, [{"role": "user", "content": "Say hello in one sentence."}], 1.0, max_tokens=32)

    print(f"\n================ BENCH 27B [{args.tag}] port={args.port} ================", flush=True)
    b1_configs = [
        ("T=1.0 (p=0.95,k=20)", 1.0, 0.95, 20),
        ("T=0.6 (p=0.95,k=20)", 0.6, 0.95, 20),
        ("T=0.6 (plain)", 0.6, 1.0, -1),
        ("T=0.3 (p=0.95,k=20)", 0.3, 0.95, 20),
        ("T=0.0 (greedy)", 0.0, 1.0, -1),
    ]
    print("\n--- B=1 Decode & Acceptance (avg of 3 prompts: coding, reasoning, math) ---", flush=True)
    print(f"{'Setting':<22} {'TPS':>8} {'ms/step':>9} {'tok/step':>9} {'TTFT(ms)':>9} {'rep':>6} {'utf8!':>6}", flush=True)
    for label, temp, top_p, top_k in b1_configs:
        res_list = [
            run_chat(base, args.model, msgs, temp, max_tokens=args.max_tokens, top_p=top_p, top_k=top_k)
            for _, msgs in DEFAULT_CASES
        ]
        avg_tps = sum(r["tps"] for r in res_list) / len(res_list)
        avg_ms = sum(r["ms_step"] for r in res_list) / len(res_list)
        avg_acc = sum(r["tok_step"] for r in res_list) / len(res_list)
        avg_ttft = sum(r["ttft"] for r in res_list) * 1000.0 / len(res_list)
        max_rep = max(r["rep"] for r in res_list)
        tot_bad = sum(r["bad_utf8"] for r in res_list)
        print(
            f"{label:<22} {avg_tps:>8.2f} {avg_ms:>9.2f} {avg_acc:>9.2f} {avg_ttft:>9.1f} {max_rep:>6.3f} {tot_bad:>6d}",
            flush=True,
        )

    if not args.skip_b4:
        print("\n--- B=4 Concurrent Decode ---", flush=True)
        print(f"{'Setting':<22} {'Agg TPS':>9} {'Req TPS':>9} {'ms/step':>9} {'tok/step':>9}", flush=True)
        for label, temp, top_p, top_k in [
            ("B=4 T=1.0 (p=0.95,k=20)", 1.0, 0.95, 20),
            ("B=4 T=0.6 (p=0.95,k=20)", 0.6, 0.95, 20),
            ("B=4 T=0.0 (greedy)", 0.0, 1.0, -1),
        ]:
            r = run_b4_concurrent(base, args.model, temp, max_tokens=200, top_p=top_p, top_k=top_k)
            print(
                f"{label:<22} {r['agg_tps']:>9.2f} {r['avg_req_tps']:>9.2f} {r['ms_step']:>9.2f} {r['tok_step']:>9.2f}",
                flush=True,
            )

    if not args.skip_20k:
        print("\n--- 20K Prefill (Cold vs Warm Prefix-Cached) ---", flush=True)
        print(f"{'Case':<26} {'Prompt':>7} {'Cached':>7} {'TTFT(s)':>8} {'Prefill':>9} {'Decode':>9} {'ms/step':>8} {'tok/step':>9}", flush=True)
        seed_base = 202612 + (int(time.time()) % 997)
        shared_doc = build_doc(base, args.model, 20400, seed=seed_base)
        # Cold run populates prefix cache
        r_cold = run_comp(
            base, args.model, shared_doc + "\n\n问题1：请总结上述技术档案的核心优化方向。\n答：", 0.6, max_tokens=128
        )
        print(
            f"{'20K-Cold (T=0.6)':<26} {r_cold['ptok']:>7} {r_cold['cached']:>7} {r_cold['ttft']:>8.2f} {r_cold['pf_tps']:>9.1f} {r_cold['tps']:>9.2f} {r_cold['ms_step']:>8.1f} {r_cold['tok_step']:>9.2f}",
            flush=True,
        )
        # Warm run reuses prefix cache
        r_warm = run_comp(
            base, args.model, shared_doc + "\n\n问题2：请对比 GDN 与全注意力的显存与带宽收益。\n答：", 0.6, max_tokens=128
        )
        print(
            f"{'20K-Warm (T=0.6)':<26} {r_warm['ptok']:>7} {r_warm['cached']:>7} {r_warm['ttft']:>8.2f} {r_warm['pf_tps']:>9.1f} {r_warm['tps']:>9.2f} {r_warm['ms_step']:>8.1f} {r_warm['tok_step']:>9.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
