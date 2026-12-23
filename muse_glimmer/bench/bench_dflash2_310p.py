# SPDX-License-Identifier: Apache-2.0
"""Loopback-only isolated Muse DFlash-2 benchmark; run via ``python -m``.

Prometheus counters count draft *requests*, not global engine iterations.
Bracket the whole concurrent batch, never sum overlapping per-request deltas.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
import urllib.request

from muse_glimmer.bench.bench_muse_vs_qwen38 import stream_chat
from qwen38_v2.scripts.profile_27b_breakdown import spec_delta

BASE = "http://127.0.0.1:18004"
MODEL = "Muse-Glimmer-1.5-30B"
PROMPTS = [
    "Implement a lock-free ring buffer in C++17 with acquire-release memory ordering and explain false sharing prevention.",
    "请用中文详细设计一个支持前缀缓存与滑动窗口 KV 管理的推理调度器，并给出核心 Python 数据结构与伪代码。",
    "Derive the roofline arithmetic intensity for W8A8 batched matrix multiplication and compute the ridge point on Ascend 310P3.",
    "写一段完整的 Python 代码实现带超时淘汰和并发安全的分段 LRU 缓存，并分析时间与空间复杂度。",
]


def snapshot():
    with urllib.request.urlopen(BASE + "/metrics", timeout=10) as r:
        return r.read().decode()


def bench(batch, tokens, top_k, top_p):
    def worker(prompt):
        return stream_chat(
            BASE,
            MODEL,
            [dict(role="user", content=prompt)],
            max_tokens=tokens,
            ignore_eos=True,
            collect_metrics=False,
            temperature=0.6,
            top_k=top_k,
            top_p=top_p,
        )

    before = snapshot()
    start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=batch) as executor:
        runs = list(executor.map(worker, PROMPTS[:batch]))
    elapsed = time.perf_counter() - start
    after = snapshot()
    stats = spec_delta(before, after)
    n = stats["drafts"]
    drafted = stats["draft_tokens"]
    accepted = stats["accepted_tokens"]
    total = sum(r["completion_tokens"] for r in runs)
    if not n or not drafted or not accepted or total != batch * tokens:
        raise RuntimeError(f"invalid measurement: {total=} {stats=}")
    return dict(
        T=0.6,
        top_k=top_k,
        top_p=top_p,
        batch=batch,
        tokens=total,
        wall_s=elapsed,
        wall_tps=total / elapsed,
        decode_tps=sum(r["decode_tok_s"] for r in runs),
        acceptance=accepted / drafted,
        accepted_per_draft=accepted / n,
        step_tokens=1 + accepted / n,
        leaks=sum(len(r["framing_leaks"]) for r in runs),
        **stats,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument(
        "--batch", type=int, choices=(1, 2, 4), nargs="+", default=[1, 4]
    )
    args = parser.parse_args()
    stream_chat(
        BASE,
        MODEL,
        [dict(role="user", content="Say hello in one sentence.")],
        max_tokens=32,
    )
    for k, p in [(20, 0.95), (-1, 1.0)]:
        for b in args.batch:
            print(json.dumps(bench(b, args.tokens, k, p)), flush=True)


if __name__ == "__main__":
    main()
