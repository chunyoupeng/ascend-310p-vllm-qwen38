#!/usr/bin/env python3
"""Reusable decode & acceptance benchmark suite across temperatures (T=1.0, 0.6, 0.3, 0.0)."""

from __future__ import annotations

import argparse
import json
import time
import urllib.request

DEFAULT_CASES = [
    ("coding", [{"role": "user", "content": "用 Python 实现一个高性能的无锁环形缓冲区模拟器，并加上详细的单元测试和复杂度分析。"}]),
    ("reasoning", [{"role": "user", "content": "解释一下现代 CPU 缓存一致性协议 MESI 的状态转换机制，以及它对多线程原子操作和伪共享（false sharing）的影响。"}]),
    ("math", [{"role": "user", "content": "求解方程 x^3 - 6x^2 + 11x - 6 = 0，并推广讨论三次方程求根的卡尔达诺公式及其判别式几何意义。"}]),
]


def get_metrics(base: str) -> dict[str, float]:
    with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
        txt = r.read().decode("utf-8")
    out: dict[str, float] = {}
    for line in txt.splitlines():
        if line.startswith("vllm:spec_decode_num_"):
            k, v = line.split("} ")
            out[k + "}"] = float(v)
    return out


def run_chat(
    base: str,
    model: str,
    messages: list[dict[str, str]],
    temp: float,
    max_tokens: int = 300,
    top_p: float = 0.95,
    top_k: int = 20,
) -> dict[str, float]:
    m0 = get_metrics(base)
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": top_p if temp > 0 else 1.0,
        "top_k": top_k if temp > 0 else -1,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    tf = tl = None
    ptok = otok = 0
    chunks_text: list[str] = []
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line[6:] == "[DONE]":
                continue
            obj = json.loads(line[6:])
            if obj.get("usage"):
                ptok = obj["usage"]["prompt_tokens"]
                otok = obj["usage"]["completion_tokens"]
            ch = obj.get("choices") or []
            if ch:
                delta = ch[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning") or ""
                if txt:
                    now = time.perf_counter()
                    if tf is None:
                        tf = now
                    tl = now
                    chunks_text.append(txt)
    m1 = get_metrics(base)
    drafts = sum(m1[k] - m0.get(k, 0.0) for k in m1 if "spec_decode_num_drafts_total" in k)
    accepted = sum(m1[k] - m0.get(k, 0.0) for k in m1 if "spec_decode_num_accepted_tokens_total" in k)
    ttft = (tf - t0) if tf else 0.0
    dec_s = (tl - tf) if (tl and tf and tl > tf) else 1e-6
    tps = max(1, otok - 1) / dec_s
    ms_step = dec_s * 1000.0 / max(1.0, drafts) if drafts > 0 else 0.0
    tok_step = 1.0 + (accepted / drafts) if drafts > 0 else 0.0
    full_text = "".join(chunks_text)
    rep_ratio = 0.0
    if len(full_text) >= 120:
        grams = [full_text[i : i + 20] for i in range(0, len(full_text) - 20, 5)]
        rep_ratio = 1.0 - (len(set(grams)) / max(1, len(grams)))
    return {
        "ptok": ptok,
        "otok": otok,
        "ttft": ttft,
        "tps": tps,
        "ms_step": ms_step,
        "tok_step": tok_step,
        "rep": rep_ratio,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark vLLM speculative decoding across temperatures.")
    parser.add_argument("port", nargs="?", type=int, default=8001)
    parser.add_argument("tag", nargs="?", default="run")
    parser.add_argument("--model", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--max-tokens", type=int, default=300)
    parser.add_argument("--temps", default="1.0,0.6,0.3,0.0")
    args = parser.parse_args()

    base = f"http://127.0.0.1:{args.port}"
    temps = [float(x) for x in args.temps.split(",") if x.strip()]

    for _ in range(180):
        try:
            with urllib.request.urlopen(base + "/health", timeout=2) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(2)

    _ = run_chat(base, args.model, [{"role": "user", "content": "Say hello in one sentence."}], 1.0, max_tokens=32)

    print(f"=== BENCH SUITE [{args.tag}] port={args.port} ===", flush=True)
    for temp in temps:
        tpss, steps, accs = [], [], []
        for name, msgs in DEFAULT_CASES:
            r = run_chat(base, args.model, msgs, temp, max_tokens=args.max_tokens)
            tpss.append(r["tps"])
            steps.append(r["ms_step"])
            accs.append(r["tok_step"])
            print(
                f"  {name:<10} T={temp:<3} | p={r['ptok']:4d} o={r['otok']:3d} | TTFT={r['ttft']:5.2f}s | Decode={r['tps']:6.2f} tok/s | Step={r['ms_step']:5.1f} ms | Acc={r['tok_step']:4.2f} | rep={r['rep']:.2f}",
                flush=True,
            )
        print(
            f"  >> AVG T={temp:<3} : Decode={sum(tpss)/len(tpss):6.2f} tok/s | Step={sum(steps)/len(steps):5.1f} ms | Acc={sum(accs)/len(accs):4.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
