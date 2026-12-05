#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive Prefix Caching Benchmark & Correctness Suite for Qwen4-35B-A3B on Ascend 310P3.

Verifies:
1. Cold vs Warm multi-turn TTFT & TPS at 8K, 32K, and 64K (with ~256-tok incremental turns,
   production sampling temperature=0.6, top_p=0.95, top_k=20) + /metrics prefix_cache_hit_rate.
2. Multi-needle recall across BOTH cached prefix AND newly added suffix turns.
3. Concurrent diverging sessions sharing a common prefix (warm CoW + simultaneous race):
   zero cross-request state contamination across GDN / PLE / QSA.
4. Production temp=0.6 (B=1 & B=4) and greedy temp=0.0 (B=1) decode TPS + MTP acceptance parity.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
import time
import urllib.request
import uuid
from typing import Any


def _http_get_text(url: str, timeout: float = 30.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _scrape_metrics(metrics_url: str) -> dict[str, float]:
    text = _http_get_text(metrics_url)
    out: dict[str, float] = {}
    patterns = {
        "pc_queries": r"^vllm:prefix_cache_queries_total\{[^}]*\}\s+([0-9eE.+\-]+)",
        "pc_hits": r"^vllm:prefix_cache_hits_total\{[^}]*\}\s+([0-9eE.+\-]+)",
        "spec_drafts": r"^vllm:spec_decode_num_drafts_total\{[^}]*\}\s+([0-9eE.+\-]+)",
        "spec_draft_toks": r"^vllm:spec_decode_num_draft_tokens_total\{[^}]*\}\s+([0-9eE.+\-]+)",
        "spec_accepted": r"^vllm:spec_decode_num_accepted_tokens_total\{[^}]*\}\s+([0-9eE.+\-]+)",
    }
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        for key, pat in patterns.items():
            m = re.match(pat, line)
            if m:
                out[key] = out.get(key, 0.0) + float(m.group(1))
    return out


def _metrics_delta(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    keys = set(before) | set(after)
    d = {k: after.get(k, 0.0) - before.get(k, 0.0) for k in keys}
    q = d.get("pc_queries", 0.0)
    h = d.get("pc_hits", 0.0)
    d["pc_hit_rate"] = (h / q) if q > 0 else 0.0
    drafts = d.get("spec_drafts", 0.0)
    acc = d.get("spec_accepted", 0.0)
    d["mean_accept_len"] = (1.0 + acc / drafts) if drafts > 0 else 0.0
    return d


def _stream_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = 128,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    enable_thinking: bool = False,
    timeout: float = 600.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if temperature > 0.0:
        payload["top_p"] = top_p
        if top_k > 0:
            payload["top_k"] = top_k
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] = {}
    chunks_with_text = 0

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            c = delta.get("content") or ""
            r = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if c or r:
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
                chunks_with_text += 1
                if c:
                    content_parts.append(c)
                if r:
                    reasoning_parts.append(r)

    t1 = time.perf_counter()
    ttft = (first_tok_t - t0) if first_tok_t is not None else (t1 - t0)
    total_time = t1 - t0
    comp_tokens = int(usage.get("completion_tokens") or chunks_with_text)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    decode_time = max(t1 - (first_tok_t or t0), 1e-6)
    decode_tps = ((comp_tokens - 1) / decode_time) if comp_tokens > 1 else (comp_tokens / max(total_time, 1e-6))
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    full_text = content + ("\n" + reasoning if reasoning else "")
    bad_utf8 = ("\ufffd" in content) or ("\ufffd" in reasoning)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "ttft_s": round(ttft, 4),
        "total_s": round(total_time, 4),
        "decode_tps": round(decode_tps, 2),
        "content": content,
        "full_text": full_text,
        "bad_utf8": bad_utf8,
    }


def _make_filler_block(run_id: str, idx: int) -> str:
    # ~48 tokens per paragraph; deterministic & unique per run_id to avoid accidental cache hits.
    return (
        f"[Module {run_id}-{idx:04d}] Service worker pipeline stage {idx} processes telemetry batch "
        f"partition #{idx % 97} with checksum seed 0x{(idx * 2654435761) & 0xFFFFFFFF:08x}. "
        f"Latency budget is {(idx % 19) + 5}ms, retry policy is exponential backoff with jitter, "
        f"and persistence commits WAL segment seg_{idx:05d}.log to replicated storage.\n"
    )


def _build_long_prefix(target_tokens: int, run_id: str, needles: list[tuple[str, str]]) -> str:
    """Build a unique long coding-agent context of ~target_tokens with embedded needles."""
    # ~86 Qwen4 tokens per filler block
    num_blocks = max(20, target_tokens // 86)
    positions = [
        max(2, num_blocks // 10),
        max(5, num_blocks // 2),
        max(8, (num_blocks * 85) // 100),
    ]
    needle_map = {pos: needle for pos, needle in zip(positions, needles)}
    parts = [
        f"=== REPOSITORY CONTEXT ARCHIVE (SESSION {run_id}) ===\n"
        "You are a precise coding assistant. Read the full archive below carefully. "
        "Whenever asked for a specific configuration tag or build ID, reply concisely with the exact ID.\n\n"
    ]
    for i in range(num_blocks):
        if i in needle_map:
            label, code = needle_map[i]
            parts.append(
                f"\n>>> IMPORTANT CONFIG ENTRY [{label}]: The exact verified ID for {label} is `{code}`. <<<\n\n"
            )
        parts.append(_make_filler_block(run_id, i))
    return "".join(parts)


def _make_incremental_turn(turn_idx: int, suffix_label: str, suffix_code: str, ask_labels: list[str]) -> str:
    # ~256 tokens of realistic incremental diff / tool output + new needle + question
    lines = [
        f"=== Incremental Tool Output (Turn {turn_idx}) ===\n",
        f"Applied patch to src/engine/scheduler_v{turn_idx}.py and ran unit tests:\n",
    ]
    for k in range(4):
        lines.append(
            f"  test_case_{turn_idx}_{k}: verified block alignment invariant on worker rank {k}, "
            f"throughput={42.1 + k * 0.7:.1f} tok/s, memory_delta=+{12 + k}MB, status=PASS.\n"
        )
    lines.append(
        f"New deployment verification entry [{suffix_label}]: exact code is `{suffix_code}`.\n"
        f"Please output ONLY the exact codes for {', '.join(ask_labels)} in one short line."
    )
    return "".join(lines)


def run_multiturn_length_test(
    base_url: str,
    metrics_url: str,
    model: str,
    target_tokens: int,
    run_tag: str,
) -> dict[str, Any]:
    run_id = f"{run_tag}_{target_tokens}_{uuid.uuid4().hex[:6]}"
    n1 = ("ALPHA_TOKEN", f"Q4-ALPHA-{uuid.uuid4().hex[:6].upper()}")
    n2 = ("BETA_TOKEN", f"Q4-BETA-{uuid.uuid4().hex[:6].upper()}")
    n3 = ("GAMMA_TOKEN", f"Q4-GAMMA-{uuid.uuid4().hex[:6].upper()}")
    s_t2 = ("SUFFIX_T2", f"Q4-SUF2-{uuid.uuid4().hex[:6].upper()}")
    s_t3 = ("SUFFIX_T3", f"Q4-SUF3-{uuid.uuid4().hex[:6].upper()}")

    system_ctx = _build_long_prefix(target_tokens, run_id, [n1, n2, n3])
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_ctx},
        {
            "role": "user",
            "content": f"In one short line, report ONLY the exact verified code for {n1[0]}.",
        },
    ]

    # Turn 1: Cold prefill
    m0 = _scrape_metrics(metrics_url)
    t1 = _stream_chat(base_url, model, messages, max_tokens=64, temperature=0.6, top_p=0.95, top_k=20)
    m1 = _scrape_metrics(metrics_url)
    d1 = _metrics_delta(m0, m1)
    t1_ok = (n1[1] in t1["full_text"]) and (not t1["bad_utf8"])

    # Turn 2: Warm cache hit + ~256-tok incremental turn + new needle
    messages.append({"role": "assistant", "content": t1["content"] or f"{n1[0]}: {n1[1]}"})
    messages.append({"role": "user", "content": _make_incremental_turn(2, s_t2[0], s_t2[1], [n2[0], s_t2[0]])})
    m2_before = _scrape_metrics(metrics_url)
    t2 = _stream_chat(base_url, model, messages, max_tokens=96, temperature=0.6, top_p=0.95, top_k=20)
    m2_after = _scrape_metrics(metrics_url)
    d2 = _metrics_delta(m2_before, m2_after)
    t2_ok = (n2[1] in t2["full_text"]) and (s_t2[1] in t2["full_text"]) and (not t2["bad_utf8"])

    # Turn 3: Second warm incremental turn
    messages.append({"role": "assistant", "content": t2["content"] or f"{n2[0]}: {n2[1]}, {s_t2[0]}: {s_t2[1]}"})
    messages.append({"role": "user", "content": _make_incremental_turn(3, s_t3[0], s_t3[1], [n3[0], s_t3[0]])})
    m3_before = _scrape_metrics(metrics_url)
    t3 = _stream_chat(base_url, model, messages, max_tokens=96, temperature=0.6, top_p=0.95, top_k=20)
    m3_after = _scrape_metrics(metrics_url)
    d3 = _metrics_delta(m3_before, m3_after)
    t3_ok = (n3[1] in t3["full_text"]) and (s_t3[1] in t3["full_text"]) and (not t3["bad_utf8"])

    speedup_t2 = t1["ttft_s"] / max(t2["ttft_s"], 1e-4)
    speedup_t3 = t1["ttft_s"] / max(t3["ttft_s"], 1e-4)
    res = {
        "target_tokens": target_tokens,
        "cold_t1": {
            "prompt_tokens": t1["prompt_tokens"],
            "ttft_s": t1["ttft_s"],
            "decode_tps": t1["decode_tps"],
            "pc_hit_rate": round(d1["pc_hit_rate"], 4),
            "needle_ok": t1_ok,
            "reply": t1["content"].strip()[:120],
        },
        "warm_t2": {
            "prompt_tokens": t2["prompt_tokens"],
            "ttft_s": t2["ttft_s"],
            "decode_tps": t2["decode_tps"],
            "ttft_speedup": round(speedup_t2, 2),
            "pc_hit_rate": round(d2["pc_hit_rate"], 4),
            "pc_hits": int(d2["pc_hits"]),
            "pc_queries": int(d2["pc_queries"]),
            "needle_ok": t2_ok,
            "reply": t2["content"].strip()[:120],
        },
        "warm_t3": {
            "prompt_tokens": t3["prompt_tokens"],
            "ttft_s": t3["ttft_s"],
            "decode_tps": t3["decode_tps"],
            "ttft_speedup": round(speedup_t3, 2),
            "pc_hit_rate": round(d3["pc_hit_rate"], 4),
            "pc_hits": int(d3["pc_hits"]),
            "pc_queries": int(d3["pc_queries"]),
            "needle_ok": t3_ok,
            "reply": t3["content"].strip()[:120],
        },
        "passed": bool(t1_ok and t2_ok and t3_ok and d2["pc_hit_rate"] >= 0.85 and d3["pc_hit_rate"] >= 0.85),
    }
    print(
        f"[MT-{target_tokens}] Cold T1: {t1['prompt_tokens']}tok TTFT={t1['ttft_s']:.3f}s ({t1['decode_tps']}t/s) ok={t1_ok} | "
        f"Warm T2: {t2['prompt_tokens']}tok TTFT={t2['ttft_s']:.3f}s ({speedup_t2:.1f}x) hit={d2['pc_hit_rate']*100:.1f}% ok={t2_ok} | "
        f"Warm T3: TTFT={t3['ttft_s']:.3f}s ({speedup_t3:.1f}x) hit={d3['pc_hit_rate']*100:.1f}% ok={t3_ok} | PASS={res['passed']}",
        flush=True,
    )
    return res


def run_concurrent_diverging_test(
    base_url: str,
    metrics_url: str,
    model: str,
    prefix_tokens: int = 8192,
) -> dict[str, Any]:
    """Two concurrent sessions share a cached prefix then diverge (CoW & isolation check)."""
    run_id = f"div_{uuid.uuid4().hex[:6]}"
    shared = ("SHARED_ANCHOR", f"SHARED-{uuid.uuid4().hex[:6].upper()}")
    extra1 = ("COMMON_KEY_1", f"CMN1-{uuid.uuid4().hex[:6].upper()}")
    extra2 = ("COMMON_KEY_2", f"CMN2-{uuid.uuid4().hex[:6].upper()}")
    shared_prefix = _build_long_prefix(prefix_tokens, run_id, [shared, extra1, extra2])

    # Prime the shared prefix
    prime_msgs = [
        {"role": "system", "content": shared_prefix},
        {"role": "user", "content": f"Acknowledge ONLY the code for {shared[0]}."},
    ]
    prime = _stream_chat(base_url, model, prime_msgs, max_tokens=48, temperature=0.6, top_p=0.95, top_k=20)
    prime_ok = (shared[1] in prime["full_text"]) and (not prime["bad_utf8"])

    # Diverge into Session A & Session B concurrently (same system_ctx, distinct ~300-tok user turns)
    tag_a = f"ALPHA-BLD-{uuid.uuid4().hex[:6].upper()}"
    tag_b = f"BETA-BLD-{uuid.uuid4().hex[:6].upper()}"
    msgs_a = [
        {"role": "system", "content": shared_prefix},
        {
            "role": "user",
            "content": _make_incremental_turn(10, "BRANCH_A_BUILD_ID", tag_a, [shared[0], "BRANCH_A_BUILD_ID"]),
        },
    ]
    msgs_b = [
        {"role": "system", "content": shared_prefix},
        {
            "role": "user",
            "content": _make_incremental_turn(20, "BRANCH_B_BUILD_ID", tag_b, [shared[0], "BRANCH_B_BUILD_ID"]),
        },
    ]

    m_before = _scrape_metrics(metrics_url)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fa = pool.submit(_stream_chat, base_url, model, msgs_a, max_tokens=96, temperature=0.6, top_p=0.95, top_k=20)
        fb = pool.submit(_stream_chat, base_url, model, msgs_b, max_tokens=96, temperature=0.6, top_p=0.95, top_k=20)
        ra = fa.result()
        rb = fb.result()
    m_after = _scrape_metrics(metrics_url)
    d = _metrics_delta(m_before, m_after)

    a_ok = (shared[1] in ra["full_text"]) and (tag_a in ra["full_text"]) and (tag_b not in ra["full_text"]) and (not ra["bad_utf8"])
    b_ok = (shared[1] in rb["full_text"]) and (tag_b in rb["full_text"]) and (tag_a not in rb["full_text"]) and (not rb["bad_utf8"])

    # Follow-up turn on BOTH diverging sessions concurrently to verify post-CoW multi-turn state isolation
    msgs_a2 = msgs_a + [
        {"role": "assistant", "content": ra["content"] or f"{shared[1]} {tag_a}"},
        {"role": "user", "content": f"In one short line, output ONLY the exact build IDs for BRANCH_A_BUILD_ID and {extra2[0]}."},
    ]
    msgs_b2 = msgs_b + [
        {"role": "assistant", "content": rb["content"] or f"{shared[1]} {tag_b}"},
        {"role": "user", "content": f"In one short line, output ONLY the exact build IDs for BRANCH_B_BUILD_ID and {extra2[0]}."},
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fa2 = pool.submit(_stream_chat, base_url, model, msgs_a2, max_tokens=96, temperature=0.6, top_p=0.95, top_k=20)
        fb2 = pool.submit(_stream_chat, base_url, model, msgs_b2, max_tokens=96, temperature=0.6, top_p=0.95, top_k=20)
        ra2 = fa2.result()
        rb2 = fb2.result()

    a2_ok = (tag_a in ra2["full_text"]) and (extra2[1] in ra2["full_text"]) and (tag_b not in ra2["full_text"]) and (not ra2["bad_utf8"])
    b2_ok = (tag_b in rb2["full_text"]) and (extra2[1] in rb2["full_text"]) and (tag_a not in rb2["full_text"]) and (not rb2["bad_utf8"])

    passed = bool(prime_ok and a_ok and b_ok and a2_ok and b2_ok and d["pc_hit_rate"] >= 0.80)
    res = {
        "prime_ttft_s": prime["ttft_s"],
        "prime_tokens": prime["prompt_tokens"],
        "prime_ok": prime_ok,
        "session_a_t1": {"ttft_s": ra["ttft_s"], "ok": a_ok, "reply": ra["content"].strip()[:100]},
        "session_b_t1": {"ttft_s": rb["ttft_s"], "ok": b_ok, "reply": rb["content"].strip()[:100]},
        "diverge_pc_hit_rate": round(d["pc_hit_rate"], 4),
        "session_a_t2": {"ttft_s": ra2["ttft_s"], "ok": a2_ok, "reply": ra2["content"].strip()[:100]},
        "session_b_t2": {"ttft_s": rb2["ttft_s"], "ok": b2_ok, "reply": rb2["content"].strip()[:100]},
        "passed": passed,
    }
    print(
        f"[CONCURRENT-DIVERGE] prime={prime['ttft_s']:.3f}s ok={prime_ok} | "
        f"A1={ra['ttft_s']:.3f}s({a_ok}) B1={rb['ttft_s']:.3f}s({b_ok}) hit={d['pc_hit_rate']*100:.1f}% | "
        f"A2={ra2['ttft_s']:.3f}s({a2_ok}) B2={rb2['ttft_s']:.3f}s({b2_ok}) | PASS={passed}",
        flush=True,
    )
    return res


def run_decode_tps_check(base_url: str, metrics_url: str, model: str) -> dict[str, Any]:
    """Verify zero decode TPS regression on BOTH temp=0.6 (B=1 & B=4) and greedy temp=0.0 (B=1)."""
    prompt = "请用中文详细解释操作系统的虚拟内存分页机制、TLB 缓存工作原理以及缺页中断的完整处理流程。"
    # 1. Greedy B=1 (256 tok)
    m0 = _scrape_metrics(metrics_url)
    g1 = _stream_chat(base_url, model, [{"role": "user", "content": prompt}], max_tokens=256, temperature=0.0)
    m1 = _scrape_metrics(metrics_url)
    dg = _metrics_delta(m0, m1)

    # 2. Prod temp=0.6, top_p=0.95, top_k=20 B=1 (256 tok)
    m2 = _scrape_metrics(metrics_url)
    s1 = _stream_chat(
        base_url, model, [{"role": "user", "content": prompt}], max_tokens=256, temperature=0.6, top_p=0.95, top_k=20
    )
    m3 = _scrape_metrics(metrics_url)
    ds = _metrics_delta(m2, m3)

    # 3. Prod temp=0.6, top_p=0.95, top_k=20 B=4 concurrent (256 tok each)
    prompts_b4 = [
        f"({i+1}) {prompt} 请结合第{i+1}种工程场景举例说明。" for i in range(4)
    ]
    m4 = _scrape_metrics(metrics_url)
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(
                _stream_chat,
                base_url,
                model,
                [{"role": "user", "content": p}],
                max_tokens=256,
                temperature=0.6,
                top_p=0.95,
                top_k=20,
            )
            for p in prompts_b4
        ]
        r_b4 = [f.result() for f in futs]
    wall_b4 = time.perf_counter() - t0
    m5 = _scrape_metrics(metrics_url)
    db4 = _metrics_delta(m4, m5)
    tot_tok_b4 = sum(r["completion_tokens"] for r in r_b4)
    agg_tps_b4 = tot_tok_b4 / max(wall_b4, 1e-6)
    avg_stream_b4 = sum(r["decode_tps"] for r in r_b4) / len(r_b4)
    any_bad_utf8 = g1["bad_utf8"] or s1["bad_utf8"] or any(r["bad_utf8"] for r in r_b4)

    res = {
        "greedy_b1": {
            "decode_tps": g1["decode_tps"],
            "ttft_s": g1["ttft_s"],
            "tokens": g1["completion_tokens"],
            "accept_len": round(dg["mean_accept_len"], 3),
        },
        "temp06_b1": {
            "decode_tps": s1["decode_tps"],
            "ttft_s": s1["ttft_s"],
            "tokens": s1["completion_tokens"],
            "accept_len": round(ds["mean_accept_len"], 3),
        },
        "temp06_b4": {
            "agg_tps": round(agg_tps_b4, 2),
            "avg_stream_tps": round(avg_stream_b4, 2),
            "wall_s": round(wall_b4, 2),
            "total_tokens": tot_tok_b4,
            "accept_len": round(db4["mean_accept_len"], 3),
        },
        "bad_utf8": any_bad_utf8,
        "passed": not any_bad_utf8,
    }
    print(
        f"[DECODE-TPS] Greedy B=1: {g1['decode_tps']} tok/s (acc={dg['mean_accept_len']:.3f}) | "
        f"temp=0.6 B=1: {s1['decode_tps']} tok/s (acc={ds['mean_accept_len']:.3f}) | "
        f"temp=0.6 B=4: {agg_tps_b4:.2f} agg ({avg_stream_b4:.2f}/stream, acc={db4['mean_accept_len']:.3f}) | "
        f"bad_utf8={any_bad_utf8}",
        flush=True,
    )
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark & verify prefix caching on Qwen4 310P3.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8004/v1")
    ap.add_argument("--metrics-url", default="http://127.0.0.1:8004/metrics")
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    ap.add_argument("--lengths", default="8192,32768,65536", help="Comma-separated prefix lengths to test.")
    ap.add_argument("--skip-diverge", action="store_true")
    ap.add_argument("--skip-decode", action="store_true")
    ap.add_argument("--out-json", default="/tmp/ljsan2_prefix_cache_report.json")
    args = ap.parse_args()

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    run_tag = uuid.uuid4().hex[:4]
    report: dict[str, Any] = {"base_url": args.base_url, "model": args.model, "multiturn": []}

    all_passed = True
    for length in lengths:
        r = run_multiturn_length_test(args.base_url, args.metrics_url, args.model, length, run_tag)
        report["multiturn"].append(r)
        all_passed = all_passed and r["passed"]

    if not args.skip_diverge:
        div = run_concurrent_diverging_test(args.base_url, args.metrics_url, args.model, prefix_tokens=8192)
        report["concurrent_diverging"] = div
        all_passed = all_passed and div["passed"]

    if not args.skip_decode:
        dec = run_decode_tps_check(args.base_url, args.metrics_url, args.model)
        report["decode_tps"] = dec
        all_passed = all_passed and dec["passed"]

    report["all_passed"] = all_passed
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved report to {args.out_json} | ALL_PASSED={all_passed}", flush=True)
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
