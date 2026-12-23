#!/usr/bin/env python3
"""End-to-end quality gate, bilingual/coding/tool-call smoke, and GPQA Diamond sample evaluator
for Muse Glimmer 1.5 30B on Ascend 310P3.

Uses production sampling parameters (`T=0.6, top_p=0.95, top_k=20`) — never greedy-only substitution.

Subcommands:
  1. suite  : Chinese + English + Coding + Structured Tool-Calling
  2. gpqa   : MCQ evaluation (supply authorized GPQA Diamond JSONL via --dataset)
     Without --dataset this is only a locally authored STEM smoke set, not GPQA.
  3. all    : Run both `suite` and `gpqa` and emit a unified JSON report
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
import urllib.request
from pathlib import Path
from typing import Any


BUILT_IN_STEM_SMOKE: list[dict[str, Any]] = [
    {
        "id": "stem_phys_1",
        "domain": "physics",
        "question": (
            "A particle of mass m moves in a 1D infinite square well of width L (0 < x < L). "
            "At t=0, its normalized wavefunction is psi(x,0) = (1/sqrt(2)) * [phi_1(x) + phi_2(x)], "
            "where phi_n are the energy eigenstates with energies E_n = n^2 * pi^2 * hbar^2 / (2 m L^2). "
            "What is the shortest positive time T at which the state returns to psi(x,0) up to a global phase?"
        ),
        "choices": {
            "A": "T = 4 m L^2 / (3 pi hbar)",
            "B": "T = 2 m L^2 / (3 pi hbar)",
            "C": "T = 4 m L^2 / (pi hbar)",
            "D": "T = m L^2 / (3 pi hbar)",
        },
        "answer": "A",
    },
    {
        "id": "stem_chem_1",
        "domain": "chemistry",
        "question": (
            "Which of the following complexes exhibits the largest crystal field splitting energy (Delta_o) "
            "in an octahedral ligand field?"
        ),
        "choices": {
            "A": "[Fe(H2O)6]2+",
            "B": "[Fe(CN)6]3-",
            "C": "[FeF6]3-",
            "D": "[Fe(H2O)6]3+",
        },
        "answer": "B",
    },
    {
        "id": "stem_bio_1",
        "domain": "biology",
        "question": (
            "During eukaryotic pre-mRNA splicing by the major spliceosome, what is the chemical "
            "nature of the intermediate formed after the first transesterification step?"
        ),
        "choices": {
            "A": "A linear intron with a 3'-5' phosphodiester branch and a free 5' exon with a 3'-OH",
            "B": "A lariat intron-3' exon with a 2'-5' phosphodiester bond at the branch-point adenosine and a free 5' exon with a 3'-OH",
            "C": "A circular intron with a 3'-5' bond and a free 3' exon with a 5'-phosphate",
            "D": "A lariat intron-5' exon with a 2'-5' phosphodiester bond at the 5' splice-site guanosine",
        },
        "answer": "B",
    },
    {
        "id": "stem_math_1",
        "domain": "math",
        "question": (
            "Let X_1, ..., X_n be i.i.d. random variables drawn uniformly from [0, 1], and let "
            "M_n = max(X_1, ..., X_n). What is the expected value E[M_n]?"
        ),
        "choices": {
            "A": "n / (n + 1)",
            "B": "(n - 1) / n",
            "C": "1 / (n + 1)",
            "D": "(n + 1) / (2 n)",
        },
        "answer": "A",
    },
    {
        "id": "stem_cs_1",
        "domain": "cs",
        "question": (
            "In a Transformer decoder with GQA using 32 query heads, 2 KV heads, head_dim=128, "
            "and FP16 KV cache (2 bytes/element) across 13 full-attention layers, approximately how "
            "much logical KV cache memory (excluding TP replication) is required for 100,000 tokens?"
        ),
        "choices": {
            "A": "~0.13 GiB",
            "B": "~1.24 GiB",
            "C": "~12.4 GiB",
            "D": "~24.8 GiB",
        },
        "answer": "B",
    },
    {
        "id": "stem_phys_2",
        "domain": "physics",
        "question": (
            "A relativistic electron has total energy E = 5 m_e c^2. What is its speed v/c "
            "(rounded to three decimal places)?"
        ),
        "choices": {
            "A": "0.800",
            "B": "0.960",
            "C": "0.980",
            "D": "0.992",
        },
        "answer": "C",
    },
    {
        "id": "stem_chem_2",
        "domain": "chemistry",
        "question": (
            "In the Woodward-Hoffmann rules for thermal electrocyclic ring closure of a "
            "conjugated (4n+2) pi-electron polyene such as (2E,4Z,6E)-octatriene, which mode of "
            "rotation is symmetry-allowed and what stereochemistry is formed in the resulting cyclohexadiene?"
        ),
        "choices": {
            "A": "Disrotatory closure yielding the cis-5,6-dimethylcyclohexa-1,3-diene",
            "B": "Conrotatory closure yielding the cis-5,6-dimethylcyclohexa-1,3-diene",
            "C": "Disrotatory closure yielding the trans-5,6-dimethylcyclohexa-1,3-diene",
            "D": "Conrotatory closure yielding the trans-5,6-dimethylcyclohexa-1,3-diene",
        },
        "answer": "A",
    },
    {
        "id": "stem_bio_2",
        "domain": "biology",
        "question": (
            "In Michaelis-Menten enzyme kinetics, an uncompetitive inhibitor binds exclusively to "
            "the enzyme-substrate (ES) complex. How does it affect the apparent V_max and apparent K_m?"
        ),
        "choices": {
            "A": "V_max is unchanged and K_m increases",
            "B": "V_max decreases and K_m is unchanged",
            "C": "Both V_max and K_m decrease by the same factor (1 + [I]/K_i')",
            "D": "V_max decreases while K_m increases by the factor (1 + [I]/K_i')",
        },
        "answer": "C",
    },
    {
        "id": "stem_math_2",
        "domain": "math",
        "question": (
            "What is the exact value of the Gaussian integral "
            "integral_{-inf}^{inf} x^2 * exp(-a * x^2) dx for real a > 0?"
        ),
        "choices": {
            "A": "sqrt(pi) / (2 * a^(3/2))",
            "B": "sqrt(pi) / (2 * a^(1/2))",
            "C": "sqrt(pi) / (4 * a^(3/2))",
            "D": "sqrt(pi) / a^(3/2)",
        },
        "answer": "A",
    },
    {
        "id": "stem_phys_3",
        "domain": "physics",
        "question": (
            "For an ideal monatomic Fermi gas at T = 0 in 3 dimensions, how does the Fermi energy "
            "E_F scale with the particle number density n = N/V?"
        ),
        "choices": {
            "A": "E_F proportional to n^(1/3)",
            "B": "E_F proportional to n^(2/3)",
            "C": "E_F proportional to n",
            "D": "E_F proportional to n^(4/3)",
        },
        "answer": "B",
    },
]


def post_json(base_url: str, path: str, payload: dict[str, Any], timeout: int = 300) -> dict[str, Any]:
    url = base_url.rstrip("/") + path
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def rep_ratio(text: str, n: int = 8) -> float:
    toks = text.split()
    if len(toks) < n * 2:
        chars = [c for c in text if not c.isspace()]
        if len(chars) < 40:
            return 0.0
        grams = ["".join(chars[i : i + 12]) for i in range(len(chars) - 11)]
        return 1.0 - len(set(grams)) / max(1, len(grams))
    grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    return 1.0 - len(set(grams)) / max(1, len(grams))


def extract_mcq_letter(text: str) -> str | None:
    """Extract final A/B/C/D choice from model output."""
    if not text:
        return None
    # Do not fish for a standalone letter mentioned during deliberation.
    text = text.strip().replace("**", "")
    match = re.search(
        r"(?:\\boxed\{\s*([A-D])\s*\}|(?:Final\s+Answer|Answer|答案)\s*[:：]\s*\(?([A-D])\)?)"
        r"[.。]?\s*$", text, flags=re.IGNORECASE,
    )
    if match:
        return (match[1] or match[2]).upper()
    match = re.fullmatch(r"\(?([A-D])\)?[.。]?", text, flags=re.IGNORECASE)
    return match[1].upper() if match else None


def _valid_weather_call(calls: list[dict[str, Any]]) -> bool:
    if len(calls) != 1 or calls[0].get("type") != "function":
        return False
    fn = calls[0].get("function") or {}
    if fn.get("name") != "get_weather":
        return False
    try:
        return json.loads(fn.get("arguments", "")) == {"city": "Beijing"}
    except (ValueError, TypeError):
        return False


def _get_reasoning(msg: dict[str, Any]) -> str:
    return msg.get("reasoning") or msg.get("reasoning_content") or ""


def run_quality_suite(
    base_url: str,
    model: str,
    *,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    max_tokens: int = 1024,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    results: dict[str, Any] = {"passed": True, "checks": {}}
    extra = {"chat_template_kwargs": {"reasoning_effort": reasoning_effort}} if reasoning_effort else {}

    # 1. Chinese technical + code generation
    zh_prompt = "请用中文清晰解释滑动窗口注意力（SWA-2048）与全局 NoPE 注意力 3:1 混合架构的优势，并给出一段 Python 伪代码说明掩码构造。"
    t0 = time.perf_counter()
    res = post_json(
        base_url,
        "/chat/completions",
        {
            "model": model,
            **extra,
            "messages": [{"role": "user", "content": zh_prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
        },
    )
    dt = time.perf_counter() - t0
    msg = res["choices"][0]["message"]
    ct = msg.get("content") or ""
    rc = _get_reasoning(msg)
    finish = res["choices"][0].get("finish_reason")
    otok = res["usage"]["completion_tokens"]
    rr = rep_ratio(ct)
    ok = bool(
        finish == "stop" and len(ct.strip()) >= 80 and rr < 0.25
        and re.search(r"[\u4e00-\u9fff]", ct) and "2048" in ct
        and ("```" in ct or "def " in ct)
    )
    results["checks"]["zh_bilingual_code"] = {
        "passed": ok,
        "finish_reason": finish,
        "completion_tokens": otok,
        "tps": round(otok / max(dt, 1e-6), 2),
        "rep_ratio": round(rr, 4),
        "has_reasoning": bool(rc),
        "has_content": bool(ct),
        "content_chars": len(ct.strip()),
        "preview": ct[:200],
    }
    results["passed"] &= ok

    # 2. English algorithm coding
    en_prompt = (
        "Write a concise, bug-free Python implementation of Dijkstra's shortest path algorithm "
        "using heapq, including type annotations and a small self-test."
    )
    t0 = time.perf_counter()
    res = post_json(
        base_url,
        "/chat/completions",
        {
            "model": model,
            **extra,
            "messages": [{"role": "user", "content": en_prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
        },
    )
    dt = time.perf_counter() - t0
    msg = res["choices"][0]["message"]
    ct = msg.get("content") or ""
    finish = res["choices"][0].get("finish_reason")
    otok = res["usage"]["completion_tokens"]
    rr = rep_ratio(ct)
    has_code = "def " in ct and "heapq" in ct
    ok = finish == "stop" and has_code and rr < 0.25
    results["checks"]["en_coding"] = {
        "passed": ok,
        "finish_reason": finish,
        "completion_tokens": otok,
        "tps": round(otok / max(dt, 1e-6), 2),
        "rep_ratio": round(rr, 4),
        "has_code": has_code,
        "content_chars": len(ct.strip()),
        "preview": ct[:200],
    }
    results["passed"] &= ok

    # 3. Structured tool calling
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string", "description": "City name"}},
                    "required": ["city"],
                },
            },
        }
    ]
    t0 = time.perf_counter()
    res = post_json(
        base_url,
        "/chat/completions",
        {
            "model": model,
            **extra,
            "messages": [
                {"role": "user", "content": "What is the current weather in Beijing? Call get_weather."}
            ],
            "tools": tools,
            "tool_choice": "auto",
            "max_tokens": 384,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
        },
    )
    dt = time.perf_counter() - t0
    msg = res["choices"][0]["message"]
    tcs = msg.get("tool_calls") or []
    finish = res["choices"][0].get("finish_reason")
    ok = finish == "tool_calls" and _valid_weather_call(tcs)
    results["checks"]["tool_calling"] = {
        "passed": ok,
        "dt_s": round(dt, 2),
        "finish_reason": finish,
        "num_tool_calls": len(tcs),
        "tool_calls": [tc.get("function") for tc in tcs],
        "has_reasoning": bool(_get_reasoning(msg)),
    }
    results["passed"] &= ok

    return results


def load_gpqa_items(dataset_path: Path | None, limit: int | None) -> list[dict[str, Any]]:
    if dataset_path is None:
        items = list(BUILT_IN_STEM_SMOKE)
    else:
        items = []
        for idx, line in enumerate(dataset_path.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            obj = json.loads(line)
            answer = obj.get("answer", obj.get("Answer", ""))
            if "Correct Answer" in obj:  # Original GPQA records exported as JSONL.
                options = [obj["Correct Answer"]] + [obj[f"Incorrect Answer {n}"] for n in (1, 2, 3)]
                order = list(range(4))
                random.Random(idx).shuffle(order)
                choices = {letter: options[i] for letter, i in zip("ABCD", order)}
                answer = "ABCD"[order.index(0)]
            elif "choices" in obj and isinstance(obj["choices"], dict):
                choices = obj["choices"]
            elif "choices" in obj and isinstance(obj["choices"], list):
                choices = {chr(65 + i): c for i, c in enumerate(obj["choices"])}
            else:
                choices = {
                    k: obj[k] for k in ("A", "B", "C", "D") if k in obj
                }
            items.append(
                {
                    "id": str(obj.get("id", f"gpqa_{idx}")),
                    "domain": str(obj.get("domain", obj.get("subdomain", "stem"))),
                    "question": str(obj.get("question", obj.get("Question", ""))),
                    "choices": choices,
                    "answer": str(answer).strip().upper(),
                }
            )
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be positive")
        items = items[:limit]
    if not items:
        raise ValueError("Empty MCQ dataset")
    for item in items:
        if (not item["question"].strip() or set(item["choices"]) != set("ABCD")
                or item["answer"] not in item["choices"]
                or not all(isinstance(v, str) and v.strip() for v in item["choices"].values())):
            raise ValueError(f"Invalid question, options or answer in {item['id']}")
    return items


def run_gpqa_eval(
    base_url: str,
    model: str,
    *,
    dataset_path: Path | None = None,
    limit: int | None = None,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    max_tokens: int = 1024,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    items = load_gpqa_items(dataset_path, limit)
    extra = {"chat_template_kwargs": {"reasoning_effort": reasoning_effort}} if reasoning_effort else {}
    correct = 0
    details: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    for item in items:
        opts = "\n".join(f"{k}. {v}" for k, v in sorted(item["choices"].items()))
        prompt = (
            "Answer the following multiple-choice question carefully. "
            "End your response with 'Final Answer: X' where X is one of A, B, C, or D.\n\n"
            f"Question:\n{item['question']}\n\nChoices:\n{opts}"
        )
        t0 = time.perf_counter()
        res = post_json(
            base_url,
            "/chat/completions",
            {
                "model": model,
                **extra,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
            },
        )
        dt = time.perf_counter() - t0
        msg = res["choices"][0]["message"]
        ct = msg.get("content") or ""
        finish = res["choices"][0].get("finish_reason")
        pred = extract_mcq_letter(ct) if finish == "stop" else None
        is_ok = pred == item["answer"]
        correct += int(is_ok)
        details.append(
            {
                "id": item["id"],
                "domain": item["domain"],
                "gold": item["answer"],
                "pred": pred,
                "finish_reason": finish,
                "correct": is_ok,
                "content_chars": len(ct.strip()),
                "completion_tokens": res["usage"]["completion_tokens"],
                "dt_s": round(dt, 2),
            }
        )

    total = len(items)
    acc = correct / total if total else 0.0
    return {
        "dataset": str(dataset_path) if dataset_path else "builtin_stem_smoke",
        "total": total,
        "correct": correct,
        "accuracy": round(acc, 4),
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "details": details,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Muse Glimmer 1.5 30B Quality & GPQA Evaluator")
    parser.add_argument("cmd", choices=("suite", "gpqa", "all"))
    parser.add_argument("--base-url", default="http://127.0.0.1:18004/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", default=None, help="Optional GPQA Diamond JSONL path")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high", "xhigh"),
                        help="Optional chat_template_kwargs.reasoning_effort (default: model template)")
    parser.add_argument("--min-accuracy", type=float, default=1.0,
                        help="Minimum MCQ accuracy for a passing gate (default: all correct)")
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args(argv)

    if not 0.0 <= args.min_accuracy <= 1.0:
        parser.error("--min-accuracy must be in [0, 1]")
    report: dict[str, Any] = {"base_url": args.base_url, "model": args.model,
                              "temperature": args.temperature, "top_p": args.top_p,
                              "top_k": args.top_k, "max_tokens": args.max_tokens,
                              "reasoning_effort": args.reasoning_effort}
    passed = True

    if args.cmd in ("suite", "all"):
        suite_res = run_quality_suite(
            args.base_url,
            args.model,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
        )
        report["suite"] = suite_res
        passed &= bool(suite_res["passed"])

    if args.cmd in ("gpqa", "all"):
        gpqa_res = run_gpqa_eval(
            args.base_url,
            args.model,
            dataset_path=Path(args.dataset) if args.dataset else None,
            limit=args.limit,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
        )
        gpqa_res["min_accuracy"] = args.min_accuracy
        gpqa_res["passed"] = gpqa_res["correct"] / gpqa_res["total"] >= args.min_accuracy
        report["gpqa" if args.dataset else "stem_smoke"] = gpqa_res
        passed &= gpqa_res["passed"]

    report["passed"] = passed
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out_json:
        Path(args.out_json).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
