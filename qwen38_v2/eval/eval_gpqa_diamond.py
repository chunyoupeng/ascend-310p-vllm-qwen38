#!/usr/bin/env python3
"""Reusable GPQA Diamond evaluator for OpenAI-compatible vLLM endpoints.

Features:
- Pure Python 3.8+ standard library (zero external dependencies)
- Auto-downloads and caches gpqa_diamond.csv (198 questions) from ModelScope
- Deterministic choice shuffling (A/B/C/D) matching simple-evals / EvalScope protocol
- Multi-endpoint per-node bounded worker pool for balanced cluster throughput
- Thread-safe resumable JSONL logging + JSON summary with Wilson 95% CI & domain breakdown
- Official Qwen3.8-27B Thinking Mode sampling defaults (temp=1.0, top_p=0.95, top_k=20)
"""

import argparse
import csv
import datetime
import io
import json
import math
import os
import queue
import random
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_DATASET_URL = (
    "https://www.modelscope.cn/datasets/modelscope/gpqa/resolve/master/gpqa_diamond.csv"
)

PROMPT_TEMPLATE = (
    "Answer the following multiple choice question. The last line of your response "
    "should be of the following format: 'Answer: $LETTER' (without quotes) where "
    "LETTER is one of ABCD. Think step by step before answering.\n\n"
    "{question}\n\n"
    "A) {A}\n"
    "B) {B}\n"
    "C) {C}\n"
    "D) {D}"
)

LETTERS = ("A", "B", "C", "D")


def download_if_needed(dataset_path: Path, dataset_url: str) -> Path:
    if dataset_path.exists() and dataset_path.stat().st_size > 1000:
        return dataset_path
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[dataset] Downloading GPQA Diamond from {dataset_url} -> {dataset_path}", flush=True)
    req = urllib.request.Request(dataset_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    dataset_path.write_bytes(data)
    print(f"[dataset] Saved {len(data)} bytes", flush=True)
    return dataset_path


def load_gpqa_diamond(dataset_path: Path, seed: int) -> List[Dict[str, Any]]:
    raw = dataset_path.read_text(encoding="utf-8")
    rows = list(csv.DictReader(io.StringIO(raw)))
    items: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        question = (row.get("Question") or "").strip()
        correct_text = (row.get("Correct Answer") or "").strip()
        incorrects = [
            (row.get("Incorrect Answer 1") or "").strip(),
            (row.get("Incorrect Answer 2") or "").strip(),
            (row.get("Incorrect Answer 3") or "").strip(),
        ]
        choices = [correct_text] + incorrects
        rng = random.Random(seed + idx)
        order = [0, 1, 2, 3]
        rng.shuffle(order)
        shuffled = [choices[i] for i in order]
        gold_letter = LETTERS[order.index(0)]
        prompt = PROMPT_TEMPLATE.format(
            question=question,
            A=shuffled[0],
            B=shuffled[1],
            C=shuffled[2],
            D=shuffled[3],
        )
        items.append(
            {
                "qid": idx,
                "domain": (row.get("High-level domain") or "Unknown").strip(),
                "subdomain": (row.get("Subdomain") or "Unknown").strip(),
                "gold": gold_letter,
                "prompt": prompt,
                "question_preview": question[:120],
            }
        )
    return items


def extract_choice(text: str) -> Tuple[Optional[str], str]:
    """Extract A/B/C/D answer from model final content with rule provenance."""
    if not text:
        return None, "empty"

    # Strip any residual <think>...</think> block if server didn't parse reasoning
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if not cleaned:
        return None, "only_think"

    # Rule 1: Official simple-evals 'Answer: $LETTER' (allow bold/parens around letter)
    m1 = re.findall(
        r"(?i)Answer\s*[:：]\s*[\*\`\$\\\(\[\s]*([A-D])(?:\b|[\*\`\)\]\.\s]|$)",
        cleaned,
    )
    if m1:
        return m1[-1].upper(), "answer_colon"

    # Rule 2: \boxed{X} or \boxed{\text{X}}
    m2 = re.findall(
        r"\\boxed\{\s*(?:\\text\{)?\s*[\(\[]?([A-D])[\)\]]?\s*\}?\s*\}",
        cleaned,
    )
    if m2:
        return m2[-1].upper(), "boxed"

    # Rule 3: Concluding phrase ("the correct answer is B", "final answer is (C)")
    m3 = re.findall(
        r"(?i)(?:final answer|correct answer|correct option|answer is|option is|choose)\s*(?:is|would be|:)?\s*[\*\`\(\[]*([A-D])(?:\b|[\*\`\)\]\.])",
        cleaned,
    )
    if m3:
        return m3[-1].upper(), "phrase"

    # Rule 4: Last non-empty line is a standalone option letter
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if lines:
        m4 = re.match(r"^[\*\`\(\[]*([A-D])[\*\`\)\]\.]*$", lines[-1])
        if m4:
            return m4.group(1).upper(), "last_line_letter"

    return None, "unparsed"


def call_chat_completion(
    endpoint: str,
    model: str,
    prompt: str,
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
    presence_penalty: float,
    repetition_penalty: float,
    max_tokens: int,
    enable_thinking: bool,
    reasoning_effort: Optional[str],
    api_key: Optional[str],
    timeout_s: float,
) -> Dict[str, Any]:
    url = endpoint.rstrip("/") + "/v1/chat/completions"
    chat_template_kwargs: Dict[str, Any] = {"enable_thinking": enable_thinking}
    if enable_thinking and reasoning_effort:
        chat_template_kwargs["reasoning_effort"] = reasoning_effort

    payload: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": min_p,
        "presence_penalty": presence_penalty,
        "repetition_penalty": repetition_penalty,
        "max_tokens": max_tokens,
        "chat_template_kwargs": chat_template_kwargs,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed_s = time.monotonic() - t0
    body["_elapsed_s"] = elapsed_s
    return body


def wilson_ci_95(correct: int, total: int) -> Tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = correct / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * pct / 100.0
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return float(s[int(k)])
    return float(s[lo] * (hi - k) + s[hi] * (k - lo))


def summarize_records(
    records: List[Dict[str, Any]],
    reference_score: float,
    wall_s: float,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    total = len(records)
    correct = sum(1 for r in records if r.get("is_correct"))
    errors = sum(1 for r in records if r.get("error"))
    acc = (100.0 * correct / total) if total else 0.0
    ci_lo, ci_hi = wilson_ci_95(correct, total)

    by_domain: Dict[str, Dict[str, Any]] = {}
    dom_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        dom_groups[r.get("domain", "Unknown")].append(r)
    for dom, grp in sorted(dom_groups.items()):
        c = sum(1 for x in grp if x.get("is_correct"))
        n = len(grp)
        by_domain[dom] = {
            "correct": c,
            "total": n,
            "accuracy_pct": round(100.0 * c / n, 2) if n else 0.0,
        }

    finish_counts = dict(Counter(r.get("finish_reason") or "error" for r in records))
    rule_counts = dict(Counter(r.get("extract_rule") or "none" for r in records))
    endpoint_counts = dict(Counter(r.get("endpoint") or "unknown" for r in records))

    comp_tokens = [r["completion_tokens"] for r in records if isinstance(r.get("completion_tokens"), int)]
    prompt_tokens = [r["prompt_tokens"] for r in records if isinstance(r.get("prompt_tokens"), int)]
    latencies = [r["elapsed_s"] for r in records if isinstance(r.get("elapsed_s"), (int, float))]

    total_comp_tokens = sum(comp_tokens)
    agg_tps = total_comp_tokens / wall_s if wall_s > 0 else 0.0

    # Also compute accuracy restricted to non-truncated (finish_reason == "stop")
    stopped = [r for r in records if r.get("finish_reason") == "stop"]
    stopped_correct = sum(1 for r in stopped if r.get("is_correct"))

    summary = {
        "benchmark": "GPQA Diamond",
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model": args.model,
        "endpoints": args.endpoints.split(","),
        "sampling": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "min_p": args.min_p,
            "presence_penalty": args.presence_penalty,
            "repetition_penalty": args.repetition_penalty,
            "max_tokens": args.max_tokens,
            "enable_thinking": not args.disable_thinking,
            "reasoning_effort": args.reasoning_effort or "default(xhigh)",
            "seed": args.seed,
        },
        "total": total,
        "correct": correct,
        "errors": errors,
        "accuracy_pct": round(acc, 2),
        "wilson_95ci_pct": [round(ci_lo * 100.0, 2), round(ci_hi * 100.0, 2)],
        "official_reference_pct": reference_score,
        "delta_vs_official_pct": round(acc - reference_score, 2),
        "stopped_only": {
            "correct": stopped_correct,
            "total": len(stopped),
            "accuracy_pct": round(100.0 * stopped_correct / len(stopped), 2) if stopped else 0.0,
        },
        "by_domain": by_domain,
        "finish_reasons": finish_counts,
        "extract_rules": rule_counts,
        "endpoint_distribution": endpoint_counts,
        "tokens": {
            "total_prompt_tokens": sum(prompt_tokens),
            "total_completion_tokens": total_comp_tokens,
            "mean_completion_tokens": round(statistics.mean(comp_tokens), 1) if comp_tokens else 0.0,
            "median_completion_tokens": round(statistics.median(comp_tokens), 1) if comp_tokens else 0.0,
            "p95_completion_tokens": round(percentile([float(x) for x in comp_tokens], 95), 1),
            "max_completion_tokens": max(comp_tokens) if comp_tokens else 0,
        },
        "performance": {
            "wall_time_s": round(wall_s, 1),
            "aggregate_decode_tps": round(agg_tps, 2),
            "mean_request_latency_s": round(statistics.mean(latencies), 2) if latencies else 0.0,
            "median_request_latency_s": round(statistics.median(latencies), 2) if latencies else 0.0,
        },
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate GPQA Diamond on OpenAI-compatible endpoints")
    parser.add_argument(
        "--endpoints",
        default="http://192.168.1.13:8000,http://192.168.1.14:8000,http://192.168.1.15:8000,http://192.168.1.16:8000",
        help="Comma-separated base URLs (without /v1)",
    )
    parser.add_argument("--model", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--dataset-url", default=DEFAULT_DATASET_URL)
    parser.add_argument("--dataset-path", default="/tmp/gpqa_diamond.csv")
    parser.add_argument("--output", default="/tmp/gpqa_diamond_results.jsonl")
    parser.add_argument("--summary-output", default="")
    parser.add_argument("--concurrency-per-endpoint", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0, help="0 = full 198 questions")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--presence-penalty", type=float, default=0.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--reasoning-effort", default="", help="Optional: xhigh, medium, low")
    parser.add_argument("--reference-score", type=float, default=89.2)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    endpoints = [e.strip().rstrip("/") for e in args.endpoints.split(",") if e.strip()]
    if not endpoints:
        print("No valid endpoints provided.", file=sys.stderr)
        return 1

    dataset_path = download_if_needed(Path(args.dataset_path), args.dataset_url)
    items = load_gpqa_diamond(dataset_path, seed=args.seed)
    if args.limit > 0:
        items = items[: args.limit]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path = Path(args.summary_output) if args.summary_output else out_path.with_suffix(".summary.json")

    completed: Dict[int, Dict[str, Any]] = {}
    if not args.no_resume and out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if not rec.get("error"):
                    completed[int(rec["qid"])] = rec
            except Exception:
                continue
        if completed:
            print(f"[resume] Loaded {len(completed)} completed records from {out_path}", flush=True)
    elif args.no_resume and out_path.exists():
        out_path.unlink()

    pending = [it for it in items if it["qid"] not in completed]
    total_target = len(items)
    print(
        f"[start] GPQA Diamond: total={total_target}, pending={len(pending)}, "
        f"endpoints={len(endpoints)}, conc/node={args.concurrency_per_endpoint} "
        f"(total_workers={len(endpoints) * args.concurrency_per_endpoint}), "
        f"temp={args.temperature}, top_p={args.top_p}, top_k={args.top_k}, "
        f"max_tokens={args.max_tokens}, thinking={not args.disable_thinking}, "
        f"effort={args.reasoning_effort or 'default(xhigh)'}",
        flush=True,
    )

    task_q: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
    for it in pending:
        task_q.put(it)

    lock = threading.Lock()
    results_map: Dict[int, Dict[str, Any]] = dict(completed)
    run_start = time.monotonic()
    new_done = 0
    new_comp_tokens = 0

    def worker(ep: str, wid: int) -> None:
        nonlocal new_done, new_comp_tokens
        while True:
            try:
                item = task_q.get_nowait()
            except queue.Empty:
                return
            if item is None:
                return

            rec: Dict[str, Any] = {
                "qid": item["qid"],
                "domain": item["domain"],
                "subdomain": item["subdomain"],
                "gold": item["gold"],
                "endpoint": ep,
                "pred": None,
                "extract_rule": "error",
                "is_correct": False,
                "finish_reason": None,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "reasoning_tokens": 0,
                "elapsed_s": 0.0,
                "reasoning_chars": 0,
                "content_tail": "",
                "error": None,
            }
            last_err = None
            for attempt in range(1, args.max_retries + 1):
                try:
                    resp = call_chat_completion(
                        endpoint=ep,
                        model=args.model,
                        prompt=item["prompt"],
                        temperature=args.temperature,
                        top_p=args.top_p,
                        top_k=args.top_k,
                        min_p=args.min_p,
                        presence_penalty=args.presence_penalty,
                        repetition_penalty=args.repetition_penalty,
                        max_tokens=args.max_tokens,
                        enable_thinking=not args.disable_thinking,
                        reasoning_effort=args.reasoning_effort or None,
                        api_key=args.api_key or None,
                        timeout_s=args.timeout,
                    )
                    c0 = resp["choices"][0]
                    msg = c0.get("message") or {}
                    content = msg.get("content") or ""
                    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                    usage = resp.get("usage") or {}
                    pred, rule = extract_choice(content)
                    # Fallback: if content empty and reasoning has explicit Answer: X near end
                    if pred is None and not content and reasoning:
                        p_fb, r_fb = extract_choice(reasoning[-800:])
                        if p_fb is not None:
                            pred, rule = p_fb, f"reasoning_{r_fb}"

                    rec.update(
                        {
                            "pred": pred,
                            "extract_rule": rule,
                            "is_correct": (pred == item["gold"]),
                            "finish_reason": c0.get("finish_reason"),
                            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                            "completion_tokens": int(usage.get("completion_tokens") or 0),
                            "reasoning_tokens": int(
                                (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
                            ),
                            "elapsed_s": round(float(resp.get("_elapsed_s", 0.0)), 2),
                            "reasoning_chars": len(reasoning),
                            "content_tail": content[-400:],
                            "error": None,
                        }
                    )
                    last_err = None
                    break
                except Exception as e:
                    last_err = f"{type(e).__name__}: {e}"
                    if attempt < args.max_retries:
                        time.sleep(min(5 * attempt, 15))
            if last_err is not None:
                rec["error"] = last_err

            with lock:
                results_map[item["qid"]] = rec
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                new_done += 1
                new_comp_tokens += rec["completion_tokens"]
                done_total = len(results_map)
                correct_so_far = sum(1 for r in results_map.values() if r.get("is_correct"))
                trunc_so_far = sum(1 for r in results_map.values() if r.get("finish_reason") == "length")
                err_so_far = sum(1 for r in results_map.values() if r.get("error"))
                elapsed_wall = time.monotonic() - run_start
                tps_now = new_comp_tokens / max(elapsed_wall, 1e-6)
                rem = len(pending) - new_done
                eta_s = (elapsed_wall / new_done) * rem if new_done > 0 else 0.0
                if done_total % 5 == 0 or done_total == total_target or rec.get("error"):
                    print(
                        f"[progress] {done_total}/{total_target} "
                        f"acc={correct_so_far}/{done_total} ({100.0 * correct_so_far / done_total:.2f}%) "
                        f"trunc={trunc_so_far} err={err_so_far} "
                        f"last_tok={rec['completion_tokens']} last_s={rec['elapsed_s']:.1f}s "
                        f"agg_tps={tps_now:.1f} eta={eta_s / 60.0:.1f}m",
                        flush=True,
                    )

    threads: List[threading.Thread] = []
    for ep in endpoints:
        for wid in range(args.concurrency_per_endpoint):
            t = threading.Thread(target=worker, args=(ep, wid), daemon=True)
            t.start()
            threads.append(t)

    for t in threads:
        t.join()

    wall_s = time.monotonic() - run_start
    ordered_records = [results_map[it["qid"]] for it in items if it["qid"] in results_map]
    summary = summarize_records(ordered_records, args.reference_score, wall_s, args)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"GPQA Diamond Result ({args.model})")
    print(
        f"  Accuracy : {summary['correct']}/{summary['total']} = {summary['accuracy_pct']:.2f}% "
        f"(95% Wilson CI: [{summary['wilson_95ci_pct'][0]:.2f}%, {summary['wilson_95ci_pct'][1]:.2f}%])"
    )
    print(
        f"  Official : {summary['official_reference_pct']:.2f}% "
        f"(Delta: {summary['delta_vs_official_pct']:+.2f} percentage points)"
    )
    print(
        f"  Stopped  : {summary['stopped_only']['correct']}/{summary['stopped_only']['total']} = "
        f"{summary['stopped_only']['accuracy_pct']:.2f}%"
    )
    print("  Domains  :")
    for dom, st in summary["by_domain"].items():
        print(f"    - {dom:10s}: {st['correct']:2d}/{st['total']:2d} = {st['accuracy_pct']:.2f}%")
    print(f"  Finish   : {summary['finish_reasons']}")
    print(f"  Extract  : {summary['extract_rules']}")
    print(
        f"  Tokens   : mean={summary['tokens']['mean_completion_tokens']}, "
        f"median={summary['tokens']['median_completion_tokens']}, "
        f"p95={summary['tokens']['p95_completion_tokens']}, "
        f"max={summary['tokens']['max_completion_tokens']}"
    )
    print(
        f"  Speed    : wall={summary['performance']['wall_time_s']}s, "
        f"agg_tps={summary['performance']['aggregate_decode_tps']} tok/s"
    )
    print(f"  Saved    : {out_path} & {summary_path}")
    print("=" * 72, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
