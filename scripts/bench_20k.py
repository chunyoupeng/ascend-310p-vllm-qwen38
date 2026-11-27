#!/usr/bin/env python3
"""20K-context uncached & prefix-cached speculative decoding benchmark."""

from __future__ import annotations

import argparse
import json
import random
import time
import urllib.request

SENTENCES = [
    "在分布式推理系统中，跨PCIe根复合体的集合通信延迟往往由主机侧同步屏障、DMA页锁定状态以及NUMA跨片一致性流量共同决定。",
    "对于混合线性注意力（Gated DeltaNet）与全注意力（GQA）的64层架构，长序列解码阶段的KV缓存读取只发生在16层全注意力层。",
    "多步投机解码（MTP）通过单次主干前向同时验证多个候选词元，将算术强度从单步1词元提升至4至5词元，从而跨越访存带宽瓶颈。",
    "在高并发支付清算链路中，状态机流转必须保证幂等性与单调性，严禁在数据库事务内部嵌套外部RPC调用以防连接池耗尽。",
    "Ascend 310P处理器采用DaVinci V200架构，配备LPDDR4X显存与分形NZ矩阵布局，适合通过INT8量化充分发挥Cube单元吞吐。",
    "When capturing an ACL graph for speculative decoding, tensor addresses and query start locations must remain static across replays.",
    "Lock-free ring buffers aligned to 128-byte Kunpeng-920 L3 cache lines prevent false sharing between tensor-parallel worker threads.",
    "Prefix caching hashes fixed-size KV blocks with SHA-256 so multi-turn agent sessions reuse historical context without recomputing prefill.",
]

QUESTIONS = [
    "\n\n请基于以上技术材料，分五点深入总结长上下文大模型推理优化的核心原理，并推导吞吐量与延迟的定量关系：\n答：",
    "\n\n请结合上述文档内容，详细阐述分布式系统与AI推理引擎在内存管理、并发控制和延迟优化上的共通工程模式，并举例说明：\n答：",
]


def post(base: str, path: str, payload: dict, timeout: int = 900):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=timeout)


def ntok(base: str, model: str, text: str) -> int:
    with post(base, "/tokenize", {"model": model, "prompt": text}) as r:
        return json.load(r)["count"]


def build_doc(base: str, model: str, target_tokens: int, seed: int) -> str:
    rng = random.Random(seed)
    blocks = [f"[Session-{seed}-{rng.randint(100000, 999999)}] 系统技术架构与性能分析档案：\n"]
    est_toks = 25
    while est_toks < target_tokens * 1.15:
        s = rng.choice(SENTENCES)
        tag = rng.randint(10, 9999)
        blocks.append(f"第{tag}节：{s}\n")
        est_toks += 42
    full = "".join(blocks)
    lo, hi = int(len(full) * 0.4), len(full)
    best = full[: (lo + hi) // 2]
    for _ in range(8):
        mid = (lo + hi) // 2
        cand = full[:mid]
        c = ntok(base, model, cand)
        best = cand
        if abs(c - target_tokens) <= 16:
            break
        if c < target_tokens:
            lo = mid
        else:
            hi = mid
    return best


def get_metrics(base: str) -> dict[str, float]:
    with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
        txt = r.read().decode("utf-8")
    out: dict[str, float] = {}
    for line in txt.splitlines():
        if line.startswith("vllm:spec_decode_num_"):
            k, v = line.split("} ")
            out[k + "}"] = float(v)
    return out


def run_comp(base: str, model: str, prompt: str, temp: float, max_tokens: int) -> dict[str, float]:
    m0 = get_metrics(base)
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_k": 20 if temp > 0 else -1,
        "top_p": 0.95 if temp > 0 else 1.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    tf = tl = None
    chunks = ptok = otok = 0
    with post(base, "/v1/completions", payload) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line[6:] == "[DONE]":
                continue
            obj = json.loads(line[6:])
            if obj.get("usage"):
                ptok = obj["usage"]["prompt_tokens"]
                otok = obj["usage"]["completion_tokens"]
            ch = obj.get("choices") or []
            if ch and ch[0].get("text"):
                now = time.perf_counter()
                if tf is None:
                    tf = now
                tl = now
                chunks += 1
    m1 = get_metrics(base)
    drafts = sum(m1[k] - m0.get(k, 0.0) for k in m1 if "spec_decode_num_drafts_total" in k)
    accepted = sum(m1[k] - m0.get(k, 0.0) for k in m1 if "spec_decode_num_accepted_tokens_total" in k)
    ttft = (tf - t0) if tf else 0.0
    dec_s = (tl - tf) if (tl and tf and tl > tf) else 1e-6
    tps = (otok - 1) / dec_s
    tpot_ms = dec_s * 1000.0 / max(1, otok - 1)
    ms_step = dec_s * 1000.0 / max(1.0, drafts) if drafts > 0 else 0.0
    tok_step = 1.0 + (accepted / drafts) if drafts > 0 else (otok / max(1, chunks))
    return {
        "ptok": ptok, "otok": otok, "ttft": ttft,
        "pf_tps": ptok / max(1e-6, ttft), "tps": tps, "tpot_ms": tpot_ms,
        "ms_step": ms_step, "tok_step": tok_step, "drafts": int(drafts),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("port", nargs="?", type=int, default=8001)
    parser.add_argument("tag", nargs="?", default="run")
    parser.add_argument("--model", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--out-tokens", type=int, default=250)
    parser.add_argument("--target-prompt", type=int, default=20400)
    parser.add_argument("--temps", default="1.0,0.3")
    args = parser.parse_args()

    base = f"http://127.0.0.1:{args.port}"
    temps = [float(x) for x in args.temps.split(",") if x.strip()]
    _ = run_comp(base, args.model, "请简要介绍动态规划：\n答：", 1.0, max_tokens=32)

    print(f"=== 20K BENCHMARK [{args.tag}] port={args.port} (out={args.out_tokens}) ===", flush=True)
    print(f"{'Case':<26} {'Prompt':>7} {'TTFT(s)':>8} {'Prefill':>9} {'Decode(t/s)':>12} {'TPOT(ms)':>9} {'ms/step':>8} {'tok/step':>9}", flush=True)

    shared_doc = build_doc(base, args.model, args.target_prompt, seed=888800 + int(time.time()) % 10000)
    _ = run_comp(base, args.model, shared_doc + "\n\n预热问题：请用一句话概括主题。\n答：", 1.0, max_tokens=16)

    for temp in temps:
        doc = build_doc(base, args.model, args.target_prompt, seed=202611 + int(temp * 100) + int(time.time()) % 997)
        for label, prompt in [
            (f"20K-Uncached(T={temp})", doc + QUESTIONS[0]),
            (f"20K-Cached(T={temp})", shared_doc + f"\n\n[追问-{temp}]" + QUESTIONS[1]),
        ]:
            r = run_comp(base, args.model, prompt, temp, args.out_tokens)
            print(
                f"{label:<26} {r['ptok']:>7} {r['ttft']:>8.2f} {r['pf_tps']:>9.1f} {r['tps']:>12.2f} {r['tpot_ms']:>9.2f} {r['ms_step']:>8.1f} {r['tok_step']:>9.2f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
