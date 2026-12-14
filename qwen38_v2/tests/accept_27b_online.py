#!/usr/bin/env python3
"""Synthetic vLLM acceptance checks. No external tools or generated code are run.

    python3 accept_27b_online.py --base http://127.0.0.1:8004 --case long --tokens 20k,50k,100k
    python3 accept_27b_online.py --base http://127.0.0.1:8004 --case agent --rounds 3
    python3 accept_27b_online.py --base http://127.0.0.1:8004 --case mixed --tokens 20k --batches 4 --lines 64
    python3 accept_27b_online.py --base http://127.0.0.1:8004 --case support --batches 1,4,8,16 --rounds 5 --require-cache

JSONL. TTFT measures the first visible content/tool delta, not a device event.
Rates use usage tokens and client wall time including prefill and queuing. Each
support burst contributes one wall interval; its primer is excluded. Percentiles
use nearest rank (check n before interpreting P95). Exit nonzero on any failure.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import secrets
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


LOOKUP = {"type": "function", "function": {
    "name": "lookup_order", "description": "查询订单的取件柜和取件码",
    "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}},
                   "required": ["order_id"]},
}}


def emit(**record):
    print(json.dumps(record, ensure_ascii=False), flush=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def post(args, sid, path, messages, **options):
    body = dict(model=args.model, messages=messages, chat_template_kwargs={"enable_thinking": False},
                add_generation_prompt=True, **options)
    request = urllib.request.Request(args.base + path, json.dumps(body, ensure_ascii=False).encode(),
                                     {"Content-Type": "application/json", "X-Session-Id": sid})
    return urllib.request.urlopen(request, timeout=args.timeout)


def chat(args, sid, messages, *, agent=False, warm=False):
    start = time.perf_counter()
    first = finish = usage = None
    content = call_id = name = arguments = ""
    with post(args, sid, "/v1/chat/completions", messages, stream=True,
              stream_options={"include_usage": True}, temperature=0, max_tokens=args.max_tokens,
              **({"tools": [LOOKUP]} if agent else {})) as response:
        backend = response.headers.get("X-Routed-Backend")
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data.decode("utf-8"))
            require("error" not in event, "SSE server error")
            usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                require(choice["index"] == 0, "multiple completions")
                delta = choice.get("delta") or {}
                finish = choice.get("finish_reason") or finish
                if first is None and (delta.get("content") or delta.get("tool_calls")):
                    first = time.perf_counter()
                content += delta.get("content") or ""
                for part in delta.get("tool_calls") or []:
                    require(part["index"] == 0 and agent, "unexpected tool call")
                    call_id += part.get("id") or ""
                    fn = part.get("function") or {}
                    name += fn.get("name") or ""
                    arguments += fn.get("arguments") or ""
        else:
            raise ValueError("SSE ended before [DONE]")
    end = time.perf_counter()
    require(first is not None and usage, "missing first token or final usage")
    require("\ufffd" not in content + arguments + name + call_id, "corrupted UTF-8")
    call = None
    if call_id or name or arguments:
        require(finish == "tool_calls" and call_id and name == "lookup_order", "invalid tool call")
        call = {"type": "function", "id": call_id, "function": {"name": name, "arguments": arguments}}
    else:
        require(finish == "stop", f"unexpected finish_reason={finish}")
    prompt, output = usage["prompt_tokens"], usage["completion_tokens"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    require(prompt > 0 and output > 0 and (cached is None or 0 <= cached <= prompt), "invalid usage")
    if warm and args.require_cache:
        require(cached, "expected positive cached_tokens on warm request")
    stats = dict(backend=backend, prompt=prompt, output=output, cached=cached,
                 ttft_ms=(first - start) * 1000, e2e_ms=(end - start) * 1000, start=start, end=end)
    return content.strip(), call, stats


def summary(case, bursts, **labels):
    rows = [row for burst in bursts for row in burst]
    wall = sum(max(r["end"] for r in burst) - min(r["start"] for r in burst) for burst in bursts)
    prompt, output = sum(r["prompt"] for r in rows), sum(r["output"] for r in rows)
    cached = None if any(r["cached"] is None for r in rows) else sum(r["cached"] for r in rows)
    latency = {}
    for key in ("ttft_ms", "e2e_ms"):
        values = sorted(r[key] for r in rows)
        for pct in (50, 95):
            latency[f"{key}_p{pct}"] = round(values[math.ceil(len(rows) * pct / 100) - 1], 2)
    emit(case=case, ok=True, n=len(rows), **labels, **latency, wall_s=round(wall, 4),
         req_s=round(len(rows) / wall, 3), prompt_tok_s=round(prompt / wall, 2),
         output_tok_s=round(output / wall, 2),
         prompt=prompt, output=output, cached=cached,
         cache_ratio=None if cached is None else round(cached / prompt, 4),
         cache_hits=sum(bool(r["cached"]) for r in rows) if cached is not None else None)


def handbook(n):
    return [f"网点{i:05d}：包裹签收异常时核对订单信息，记录处理进度，不得直接承诺退款。\n"
            for i in range(n)]


def calibrated(args, sid, target, codes):
    # Include template, question and all needles in every measurement. A fixed
    # width line count gives a stable slope; don't assume characters == tokens.
    lines = 0
    for _ in range(6):
        rows = handbook(lines)
        for label, code, pct in reversed(list(zip("东中西", codes, (5, 50, 95)))):
            rows.insert(lines * pct // 100, f"【{label}区特别记录】核验码：{code}\n")
        text = (f"物流档案版本 {sid}\n" + "".join(rows) +
                "请按东区、中区、西区的顺序给出三条特别记录的核验码。只输出三个数字串，用英文逗号分隔。")
        messages = [{"role": "user", "content": text}]
        with post(args, sid, "/tokenize", messages) as response:
            result = json.load(response)
        count = result["count"]
        limit = result.get("max_model_len")
        if abs(count - target) <= 32:
            require(not limit or count + args.max_tokens <= limit, "context plus output exceeds model limit")
            return messages, count
        if lines == 0:
            base = count
            require(target > base, "target smaller than template and needles")
            lines = 24
        else:
            require(count > base, "token count did not grow")
            lines = max(1, round(lines * (target - base) / (count - base)))
    raise ValueError(f"failed to calibrate {target}±32 tokens; last count={count}")


def run_long(args, target):
    bursts, followups = [], []
    for _ in range(args.rounds):
        sid = secrets.token_hex(8)
        codes = [str(n) for n in secrets.SystemRandom().sample(range(100000, 1000000), 3)]
        messages, count = calibrated(args, sid, target, codes)
        emit(case="long", target=target, calibrated=count)
        answer, _, stats = chat(args, sid, messages)
        require(stats["prompt"] == count, f"tokenize={count} but usage.prompt_tokens={stats['prompt']}")
        require([s.strip() for s in answer.split(",")] == codes, "three-needle mismatch")
        bursts.append([stats])
        if args.followup:
            messages.extend([{"role": "assistant", "content": answer},
                             {"role": "user", "content": "请按西区、中区、东区的顺序重新列出这三个核验码。只用英文逗号分隔。"}])
            reply, _, follow = chat(args, sid, messages, warm=True)
            require([s.strip() for s in reply.split(",")] == codes[::-1], "warm three-needle mismatch")
            require(stats["backend"] == follow["backend"], "long session changed backend")
            followups.append([follow])
    summary("long", bursts, target=target)
    if followups:
        summary("long-warm", followups, target=target)


def run_agent(args):
    turns = {"lookup": [], "answer": [], "recall": []}
    for _ in range(args.rounds):
        sid = secrets.token_hex(8)
        order = f"AB{secrets.randbelow(900000) + 100000}"
        memo, locker, code = map(str, secrets.SystemRandom().sample(range(100000, 1000000), 3))
        messages = [
            {"role": "system", "content": f"客服指南 {sid}\n" + "".join(handbook(args.lines)) +
             "仅首次查询订单时调用一次 lookup_order。已有查询结果时直接作答，严格遵守用户指定格式。"},
            {"role": "user", "content": f"请记住我的备注号是{memo}。请调用工具查询订单{order}，只回复取件码数字。"},
        ]
        text, call, lookup = chat(args, sid, messages, agent=True)
        require(call and json.loads(call["function"]["arguments"]) == {"order_id": order},
                "wrong lookup arguments or missing lookup")
        # Synthetic tool result only. Never dispatch a function requested by the model.
        messages.extend([{"role": "assistant", "content": text, "tool_calls": [call]},
                         {"role": "tool", "tool_call_id": call["id"], "content": f"取件柜号：{locker}，取件码：{code}"}])
        text, call, answer = chat(args, sid, messages, agent=True, warm=True)
        require(not call and text == code, "wrong tool result or repeated call")
        messages.extend([{"role": "assistant", "content": text},
                         {"role": "user", "content": "根据上文，依次给出我的备注号、取件柜号和取件码，只输出三个数字串，用英文逗号分隔。"}])
        text, call, recall = chat(args, sid, messages, agent=True, warm=True)
        require(not call and [s.strip() for s in text.split(",")] == [memo, locker, code], "wrong agent recall")
        require(lookup["backend"] == answer["backend"] == recall["backend"], "session changed backend")
        for turn, stats in zip(turns, (lookup, answer, recall)):
            turns[turn].append([stats])
    for turn, bursts in turns.items():
        summary("agent", bursts, turn=turn)


def run_support(args, batch, long_target=None):
    sid = secrets.token_hex(8)
    prefix = f"客服指南 {sid}\n" + "".join(handbook(args.lines)) + "按用户指定格式原样复述其取件信息。"
    size = batch * args.rounds + 1
    # Replay orders across variants, but never reuse the primer's cache namespace.
    rng = random.Random(args.seed) if args.seed is not None else secrets.SystemRandom()
    codes = rng.sample(range(10000000, 100000000), size)
    orders = [f"AB{n}" for n in rng.sample(range(100000, 1000000), size)]

    # Primer uses the same prefix but never the same user message as a measured request.
    def request(i, gate=None):
        code = str(codes[i])
        order = orders[i]
        messages = [{"role": "system", "content": prefix}, {"role": "user", "content":
                     f"我的订单{order}已到站，短信里的取件码是{code}。请只输出订单号和取件码，用英文逗号分隔。"}]
        if gate:
            gate.wait(timeout=min(10, args.timeout))
            if args.stagger_ms:
                time.sleep(((i - 1) % batch) * args.stagger_ms / 1000)
        answer, _, stats = chat(args, f"{sid}-{i}", messages, warm=bool(gate))
        if [s.strip() for s in answer.split(",")] != [order, code]:
            other = [j for j in range(size) if j != i and (orders[j] in answer or str(codes[j]) in answer)]
            raise ValueError(f"session {i}: expected {order},{code}; received {answer[:96]!r}; "
                             f"other synthetic IDs from sessions {other}")
        return stats

    request(0)
    bursts = []
    long_bursts = []
    with ThreadPoolExecutor(max_workers=batch + 1) as pool:
        for r in range(args.rounds):
            if long_target:
                run_id = secrets.token_hex(8)
                needles = [str(n) for n in rng.sample(range(100000, 1000000), 3)]
                messages, count = calibrated(args, run_id, long_target, needles)
                long_request = pool.submit(chat, args, run_id, messages)
                time.sleep(1)
            gate = threading.Barrier(batch)
            pending = [pool.submit(request, r * batch + i + 1, gate) for i in range(batch)]
            bursts.append([job.result() for job in pending])
            if long_target:
                text, _, stats = long_request.result()
                require(stats["prompt"] == count, "unexpected mixed prompt length")
                require(stats["end"] > min(s["start"] for s in bursts[-1]), "no overlap with long request")
                require([s.strip() for s in text.split(",")] == needles, f"mixed recall: {text[:96]!r} != {needles}")
                long_bursts.append([stats])
    if long_target:
        summary("mixed-long", long_bursts, target=long_target, batch=batch)
    summary("mixed-support" if long_target else "support", bursts, batch=batch,
            seed=args.seed, stagger_ms=args.stagger_ms)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True, help="vLLM server root, without /v1")
    parser.add_argument("--model", default="Qwen3.8-27B")
    parser.add_argument("--case", choices=("long", "agent", "support", "mixed", "all"), required=True)
    parser.add_argument("--tokens", default="20k,50k,100k", help="comma-separated prompt lengths; k=1000")
    parser.add_argument("--batches", default="1,4,5,6,7,8,16", help="comma-separated support burst sizes")
    parser.add_argument("--rounds", type=int, default=1, help="repetitions per target/batch")
    parser.add_argument("--lines", type=int, default=32, help="shared policy lines for agent/support")
    parser.add_argument("--seed", type=int, help="reproduce synthetic support orders and codes")
    parser.add_argument("--stagger-ms", type=int, default=0, help="gap between support arrivals in each burst")
    parser.add_argument("--timeout", type=int, default=900, help="socket timeout in seconds")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--require-cache", action="store_true", help="fail on missing/zero warm cached_tokens")
    parser.add_argument("--followup", action="store_true", help="verify a second, warm long-context turn")
    args = parser.parse_args()
    args.base = args.base.rstrip("/")
    try:
        sizes = (s.strip() for s in args.tokens.lower().split(","))
        targets = [int(s[:-1]) * 1000 if s.endswith("k") else int(s) for s in sizes]
        batches = [int(s) for s in args.batches.split(",")]
    except ValueError:
        parser.error("invalid --tokens or --batches")
    if min(args.rounds, args.timeout, args.max_tokens) < 1 or min(args.stagger_ms, args.lines) < 0:
        parser.error("rounds, timeout, max-tokens must be positive; lines and stagger-ms must be nonnegative")
    if not all(1000 <= n <= 204800 for n in targets) or not all(1 <= n <= 64 for n in batches):
        parser.error("tokens must be 1000..204800 and batches must be 1..64")
    cases = [("long", run_long, (n,)) for n in targets] + [("agent", run_agent, ())] + [
        ("support", run_support, (n,)) for n in batches]
    if args.case == "mixed":
        cases = [("mixed", run_support, (b, n)) for n in targets for b in batches]
    for case, run, params in cases:
        if args.case in (case, "all"):
            try:
                run(args, *params)
            except Exception as exc:
                emit(case=case, params=params, ok=False, error=f"{type(exc).__name__}: {exc}")
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
