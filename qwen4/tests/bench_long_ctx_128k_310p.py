#!/usr/bin/env python3
"""Reusable progressive long-context needle + temp=0.6 decode + HBM stress test for Qwen4 on Ascend 310P3."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.request


def get_npu_mem_mb() -> list[str]:
    try:
        out = subprocess.check_output(
            "npu-smi info | grep -E '0000:' | awk '{print $(NF-2)}'",
            shell=True,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return [x.strip() for x in out.strip().splitlines() if x.strip()]
    except Exception:
        return []


def run_long_case(base_url: str, model: str, target_k: int, needle_code: str, temp: float) -> dict[str, object]:
    unit = (
        "在分布式昇腾推理系统中，长上下文稀疏注意力与线性门控状态空间混合架构通过分块压缩和动态路由"
        "实现了低显存开销下的百K级上下文窗口与高吞吐解码性能。本段仅作长上下文压力测试背景文本。\n"
    )
    # Calibrate ~48 tokens per unit
    n_units = max(10, int(target_k * 1024 / 48))
    head_units = n_units // 3
    mid_units = n_units // 3
    tail_units = n_units - head_units - mid_units
    prompt = (
        "请仔细阅读以下超长技术文档，并在最后准确提取文中唯一的秘密校验码（只输出校验码本身和一句话总结）。\n\n"
        + (unit * head_units)
        + f"\n【关键机密校验码】：{needle_code}\n\n"
        + (unit * mid_units)
        + (unit * tail_units)
        + "\n现在请回答：文中唯一的【关键机密校验码】是什么？并用一句话确认。"
    )
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temp,
            "top_p": 0.95,
            "top_k": 20,
            "max_tokens": 128,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
    )
    t0 = time.perf_counter()
    ttft: float | None = None
    chunks: list[str] = []
    usage: dict[str, int] = {}
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or ""
                if txt:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks.append(txt)
    t_end = time.perf_counter() - t0
    content = "".join(chunks)
    pt = int(usage.get("prompt_tokens", 0))
    ct = int(usage.get("completion_tokens", 0))
    dec_dt = max(1e-3, t_end - (ttft or t_end))
    dec_tps = max(0, ct - 1) / dec_dt if ct > 1 else 0.0
    pf_tps = pt / max(1e-3, ttft or t_end)
    hit = needle_code in content
    bad_utf8 = "\ufffd" in content
    mem = get_npu_mem_mb()
    clean_reply = content.replace("\n", " ")[:180]
    print(
        f"[CASE {target_k:>3}K] prompt_tok={pt:>6} | comp_tok={ct:>3} | "
        f"TTFT={ttft or -1:>6.2f}s ({pf_tps:>6.0f} pf tok/s) | "
        f"dec={dec_tps:>5.1f} tok/s | needle_hit={hit} | bad_utf8={bad_utf8} | mem_MB={mem}",
        flush=True,
    )
    print(f"   reply: {clean_reply}", flush=True)
    if not hit or bad_utf8:
        raise AssertionError(f"FAILED {target_k}K: hit={hit} bad_utf8={bad_utf8} content={content[:200]}")
    return {
        "target_k": target_k,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "ttft_s": round(ttft or -1.0, 3),
        "prefill_tps": round(pf_tps, 1),
        "decode_tps": round(dec_tps, 2),
        "needle_hit": hit,
        "bad_utf8": bad_utf8,
        "mem_mb": mem,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8004/v1")
    parser.add_argument("--model", default="Qwen4-35B-A3B")
    parser.add_argument("--temp", type=float, default=0.6)
    parser.add_argument("--targets", default="32,64,120", help="Comma-separated target K lengths")
    args = parser.parse_args()

    results = []
    for k_str in args.targets.split(","):
        k = int(k_str.strip())
        code = f"NEEDLE-{k}K-{7000 + k * 13}"
        results.append(run_long_case(args.base_url, args.model, k, code, args.temp))
    print("ALL LONG-CONTEXT STRESS TESTS PASSED!", flush=True)
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
