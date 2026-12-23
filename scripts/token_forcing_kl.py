#!/usr/bin/env python3
"""Token-Forcing Logprob Parity & KL Divergence Verifier for vLLM / Ascend 310P3.

Measures exact prompt-token logprob divergence (k1_kl, Schulman unbiased k3_kl,
max/mean/p95/p99 abs diff, relative L2, top-1 exact match rate, nonfinite count)
across OpenAI-compatible `/v1/completions` (`echo=True, max_tokens=0, logprobs=N`)
servers or saved golden JSONL snapshots.

Examples:
  # 1. Capture golden reference logprobs from baseline server
  python3 scripts/token_forcing_kl.py dump \\
      --base-url http://127.0.0.1:18004/v1 --model Qwen3.8-27B \\
      --prompts prompts.jsonl --out ref.jsonl

  # 2. Compare candidate server against saved reference
  python3 scripts/token_forcing_kl.py compare \\
      --ref ref.jsonl --cand-url http://127.0.0.1:18004/v1 --model Qwen3.8-27B \\
      --max-k3-kl 0.05 --require-zero-nonfinite

  # 3. Compare two saved snapshots offline
  python3 scripts/token_forcing_kl.py compare --ref ref.jsonl --cand cand.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class TokenLogprobRecord:
    prompt_id: str
    prompt: str
    tokens: List[str]
    token_logprobs: List[Optional[float]]
    top1_tokens: List[Optional[str]]


@dataclass(frozen=True)
class WorstTokenDiff:
    prompt_id: str
    token_index: int
    token: str
    ref_logp: float
    cand_logp: float
    abs_diff: float
    k3_kl: float


@dataclass(frozen=True)
class ParitySummary:
    num_prompts: int
    num_tokens: int
    nonfinite_count: int
    mean_abs_diff: float
    max_abs_diff: float
    p95_abs_diff: float
    p99_abs_diff: float
    rel_l2: float
    k1_kl: float
    k3_kl: float
    top1_compared: int
    top1_exact_rate: Optional[float]
    worst_tokens: List[WorstTokenDiff]


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(q * len(sorted_vals))) - 1))
    return float(sorted_vals[idx])


def compute_logprob_parity(
    ref_records: Sequence[TokenLogprobRecord],
    cand_records: Sequence[TokenLogprobRecord],
    top_n_worst: int = 10,
) -> ParitySummary:
    """Compute Schulman k3_kl, k1_kl, abs diffs, rel L2, and top-1 parity."""
    if len(ref_records) != len(cand_records):
        raise ValueError(
            f"Record count mismatch: ref={len(ref_records)} vs cand={len(cand_records)}"
        )

    abs_diffs: List[float] = []
    k1_vals: List[float] = []
    k3_vals: List[float] = []
    worst: List[WorstTokenDiff] = []
    sq_err_sum = 0.0
    sq_ref_sum = 0.0
    nonfinite_count = 0
    top1_compared = 0
    top1_matches = 0

    for ref_rec, cand_rec in zip(ref_records, cand_records):
        if ref_rec.prompt_id != cand_rec.prompt_id:
            raise ValueError(
                f"prompt_id mismatch: {ref_rec.prompt_id!r} != {cand_rec.prompt_id!r}"
            )
        if len(ref_rec.token_logprobs) != len(cand_rec.token_logprobs):
            raise ValueError(
                f"Token length mismatch for {ref_rec.prompt_id}: "
                f"ref={len(ref_rec.token_logprobs)} vs cand={len(cand_rec.token_logprobs)}"
            )

        for idx, (r_lp, c_lp) in enumerate(zip(ref_rec.token_logprobs, cand_rec.token_logprobs)):
            if r_lp is None and c_lp is None:
                # Position 0 in echo=True completions has no conditional logprob.
                continue
            if r_lp is None or c_lp is None or not math.isfinite(r_lp) or not math.isfinite(c_lp):
                nonfinite_count += 1
                continue

            diff = c_lp - r_lp
            adiff = abs(diff)
            abs_diffs.append(adiff)
            sq_err_sum += diff * diff
            sq_ref_sum += r_lp * r_lp

            # Forward KL sample estimator: log(p_ref / p_cand) = r_lp - c_lp
            k1_vals.append(r_lp - c_lp)
            # Schulman k3 unbiased non-negative KL: (r - 1) - log(r), where log(r) = c_lp - r_lp.
            clamped_diff = max(-80.0, min(80.0, diff))
            k3_i = math.expm1(clamped_diff) - diff
            if k3_i < 0.0 and k3_i > -1e-12:
                k3_i = 0.0
            k3_vals.append(k3_i)

            tok_str = ref_rec.tokens[idx] if idx < len(ref_rec.tokens) else ""
            worst.append(
                WorstTokenDiff(
                    prompt_id=ref_rec.prompt_id,
                    token_index=idx,
                    token=tok_str,
                    ref_logp=float(r_lp),
                    cand_logp=float(c_lp),
                    abs_diff=adiff,
                    k3_kl=k3_i,
                )
            )

            if idx < len(ref_rec.top1_tokens) and idx < len(cand_rec.top1_tokens):
                rt1 = ref_rec.top1_tokens[idx]
                ct1 = cand_rec.top1_tokens[idx]
                if rt1 is not None and ct1 is not None:
                    top1_compared += 1
                    if rt1 == ct1:
                        top1_matches += 1

    n_tok = len(abs_diffs)
    sorted_diffs = sorted(abs_diffs)
    worst.sort(key=lambda x: x.abs_diff, reverse=True)
    rel_l2 = (math.sqrt(sq_err_sum) / math.sqrt(sq_ref_sum)) if sq_ref_sum > 0.0 else 0.0

    return ParitySummary(
        num_prompts=len(ref_records),
        num_tokens=n_tok,
        nonfinite_count=nonfinite_count,
        mean_abs_diff=(sum(abs_diffs) / n_tok) if n_tok else 0.0,
        max_abs_diff=sorted_diffs[-1] if sorted_diffs else 0.0,
        p95_abs_diff=_percentile(sorted_diffs, 0.95),
        p99_abs_diff=_percentile(sorted_diffs, 0.99),
        rel_l2=rel_l2,
        k1_kl=(sum(k1_vals) / n_tok) if n_tok else 0.0,
        k3_kl=(sum(k3_vals) / n_tok) if n_tok else 0.0,
        top1_compared=top1_compared,
        top1_exact_rate=(top1_matches / top1_compared) if top1_compared else None,
        worst_tokens=worst[:top_n_worst],
    )


def fetch_prompt_logprobs(
    base_url: str,
    model: str,
    prompt_id: str,
    prompt: str,
    top_logprobs: int = 1,
    timeout: float = 300.0,
    api_key: Optional[str] = None,
) -> TokenLogprobRecord:
    """Query OpenAI-compatible `/completions` with echo=True, max_tokens=0."""
    url = base_url.rstrip("/") + "/completions"
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": 0,
        "temperature": 0.0,
        "echo": True,
        "logprobs": top_logprobs,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))

    lp_obj = body["choices"][0]["logprobs"]
    tokens: List[str] = list(lp_obj.get("tokens") or [])
    token_logprobs: List[Optional[float]] = [
        None if v is None else float(v) for v in (lp_obj.get("token_logprobs") or [])
    ]
    raw_top = lp_obj.get("top_logprobs") or []
    top1_tokens: List[Optional[str]] = []
    for entry in raw_top:
        if isinstance(entry, dict) and entry:
            top1_tok = max(entry.items(), key=lambda kv: float(kv[1]))[0]
            top1_tokens.append(str(top1_tok))
        else:
            top1_tokens.append(None)

    return TokenLogprobRecord(
        prompt_id=prompt_id,
        prompt=prompt,
        tokens=tokens,
        token_logprobs=token_logprobs,
        top1_tokens=top1_tokens,
    )


def load_prompts(path: Path) -> List[Tuple[str, str]]:
    """Load prompts from JSONL ({id, prompt/text}) or plain text file (1 line/prompt)."""
    prompts: List[Tuple[str, str]] = []
    raw_lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for i, line in enumerate(raw_lines):
        if line.lstrip().startswith("{"):
            obj = json.loads(line)
            pid = str(obj.get("id", obj.get("prompt_id", f"p{i}")))
            text = str(obj.get("prompt", obj.get("text", "")))
            prompts.append((pid, text))
        else:
            prompts.append((f"p{i}", line))
    return prompts


def save_records(path: Path, records: Sequence[TokenLogprobRecord]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")


def load_records(path: Path) -> List[TokenLogprobRecord]:
    out: List[TokenLogprobRecord] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        out.append(
            TokenLogprobRecord(
                prompt_id=str(obj["prompt_id"]),
                prompt=str(obj.get("prompt", "")),
                tokens=list(obj["tokens"]),
                token_logprobs=[None if v is None else float(v) for v in obj["token_logprobs"]],
                top1_tokens=list(obj.get("top1_tokens") or []),
            )
        )
    return out


def check_gates(
    summary: ParitySummary,
    max_k3_kl: Optional[float],
    max_abs_diff: Optional[float],
    require_zero_nonfinite: bool,
) -> List[str]:
    failures: List[str] = []
    if require_zero_nonfinite and summary.nonfinite_count > 0:
        failures.append(f"nonfinite_count={summary.nonfinite_count} > 0")
    if max_k3_kl is not None and summary.k3_kl > max_k3_kl:
        failures.append(f"k3_kl={summary.k3_kl:.6f} > {max_k3_kl:.6f}")
    if max_abs_diff is not None and summary.max_abs_diff > max_abs_diff:
        failures.append(f"max_abs_diff={summary.max_abs_diff:.6f} > {max_abs_diff:.6f}")
    return failures


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Token-Forcing Logprob Parity & KL Verifier")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_dump = sub.add_parser("dump", help="Dump prompt logprobs from a server to JSONL")
    p_dump.add_argument("--base-url", required=True)
    p_dump.add_argument("--model", required=True)
    p_dump.add_argument("--prompts", required=True, help="JSONL or plain-text prompts file")
    p_dump.add_argument("--out", required=True, help="Output JSONL snapshot path")
    p_dump.add_argument("--top-logprobs", type=int, default=1)
    p_dump.add_argument("--timeout", type=float, default=300.0)
    p_dump.add_argument("--api-key", default=None)

    p_cmp = sub.add_parser("compare", help="Compare reference and candidate logprobs")
    p_cmp.add_argument("--ref", default=None, help="Reference JSONL snapshot")
    p_cmp.add_argument("--cand", default=None, help="Candidate JSONL snapshot")
    p_cmp.add_argument("--ref-url", default=None, help="Live reference OpenAI base URL")
    p_cmp.add_argument("--cand-url", default=None, help="Live candidate OpenAI base URL")
    p_cmp.add_argument("--prompts", default=None, help="Prompts file (when using --ref-url)")
    p_cmp.add_argument("--model", default=None, help="Model name for live server calls")
    p_cmp.add_argument("--top-logprobs", type=int, default=1)
    p_cmp.add_argument("--timeout", type=float, default=300.0)
    p_cmp.add_argument("--api-key", default=None)
    p_cmp.add_argument("--max-k3-kl", type=float, default=None)
    p_cmp.add_argument("--max-abs-diff", type=float, default=None)
    p_cmp.add_argument("--require-zero-nonfinite", action="store_true")
    p_cmp.add_argument("--out-json", default=None, help="Optional summary JSON output path")

    args = parser.parse_args(argv)

    if args.cmd == "dump":
        prompts = load_prompts(Path(args.prompts))
        records = [
            fetch_prompt_logprobs(
                args.base_url,
                args.model,
                pid,
                text,
                top_logprobs=args.top_logprobs,
                timeout=args.timeout,
                api_key=args.api_key,
            )
            for pid, text in prompts
        ]
        save_records(Path(args.out), records)
        total_toks = sum(sum(1 for x in r.token_logprobs if x is not None) for r in records)
        print(f"Dumped {len(records)} prompts ({total_toks} scored tokens) -> {args.out}")
        return 0

    # compare subcommand
    if args.ref:
        ref_records = load_records(Path(args.ref))
    elif args.ref_url:
        if not args.prompts or not args.model:
            parser.error("--ref-url requires --prompts and --model")
        ref_records = [
            fetch_prompt_logprobs(
                args.ref_url,
                args.model,
                pid,
                text,
                top_logprobs=args.top_logprobs,
                timeout=args.timeout,
                api_key=args.api_key,
            )
            for pid, text in load_prompts(Path(args.prompts))
        ]
    else:
        parser.error("Provide either --ref or --ref-url")

    if args.cand:
        cand_records = load_records(Path(args.cand))
    elif args.cand_url:
        if not args.model:
            parser.error("--cand-url requires --model")
        cand_records = [
            fetch_prompt_logprobs(
                args.cand_url,
                args.model,
                r.prompt_id,
                r.prompt,
                top_logprobs=args.top_logprobs,
                timeout=args.timeout,
                api_key=args.api_key,
            )
            for r in ref_records
        ]
    else:
        parser.error("Provide either --cand or --cand-url")

    summary = compute_logprob_parity(ref_records, cand_records)
    failures = check_gates(
        summary,
        max_k3_kl=args.max_k3_kl,
        max_abs_diff=args.max_abs_diff,
        require_zero_nonfinite=args.require_zero_nonfinite,
    )
    payload: Dict[str, Any] = {
        "passed": len(failures) == 0,
        "failures": failures,
        "summary": asdict(summary),
    }
    rendered = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.out_json:
        Path(args.out_json).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
