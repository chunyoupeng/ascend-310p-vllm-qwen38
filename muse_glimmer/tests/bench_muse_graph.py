# SPDX-License-Identifier: Apache-2.0
"""Localhost-only ACLGraph gate. No reasoning text is printed or saved.

Run from the repo root on an isolated serving host:
python -m muse_glimmer.tests.bench_muse_graph --lengths 20000 60000 100000
The decode suite reuses the team benchmark's two T=0.6 regimes. Each cold
request is a salted retrieval with a fresh number; TTFT to actual answer
content is required separately from the first non-empty reasoning chunk.
"""

import argparse
import json
import secrets
import time

URL = "http://127.0.0.1:18004"
MODEL = "Muse-Glimmer-1.5-30B"


def cold(bench, target, cool_seconds):
    seed = secrets.randbits(31)
    code = str(secrets.randbelow(900000) + 100000)
    doc = bench.build_salted_prompt(URL, MODEL, target, seed)
    prompt = (
        f"Remember the reference number {code}.\n"
        + doc
        + "\nWhat was the reference number at the start? Output only the digits."
    )
    payload = dict(
        model=MODEL,
        messages=[dict(role="user", content=prompt)],
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        max_tokens=192,
        chat_template_kwargs={"reasoning_effort": "low"},
        stream=True,
        stream_options={"include_usage": True},
    )
    deadline = time.monotonic() + cool_seconds
    while True:
        temps = bench.check_npu_temperatures()
        cool = len(temps) == 4 and max(temps) < 60
        if cool or time.monotonic() >= deadline:
            break
        time.sleep(5)
    before = bench.get_spec_metrics(URL)
    start = time.perf_counter()
    with bench.http_post(
        URL, "/v1/chat/completions", payload, timeout=1200
    ) as response:
        result = bench.parse_sse_chat_stream(response, t0=start)
    after = bench.get_spec_metrics(URL)
    counter = bench._counter_delta
    preempts = counter(before, after, "num_preemptions_total")
    hits = counter(before, after, "prefix_cache_hits_total")
    body = result["content"].strip()
    # Older SSE parsers returned first-token time for reasoning-only output.
    # A sample without a final answer must never report a body latency.
    return dict(
        target=target,
        prompt=result["prompt_tokens"],
        completion=result["completion_tokens"],
        seed=seed,
        temperatures=temps,
        cooled=cool,
        recalled=body == code,
        cached=result["cached_tokens"],
        prefix_hits=hits,
        preemptions=preempts,
        ttft_delta_s=round(result["ttft_first_token_s"], 3),
        ttft_body_s=round(result["ttft_first_content_s"], 3) if body else None,
        total_s=round(result["total_s"], 3),
    )


def cold_passed(record):
    return bool(
        record["cooled"]
        and record["recalled"]
        and record["ttft_body_s"]
        and record["cached"] == 0
        and record["prefix_hits"] == 0
        and record["preemptions"] == 0
        and 0.96 * record["target"] <= record["prompt"] <= 1.04 * record["target"]
    )


def main():
    from muse_glimmer.bench import bench_muse_vs_qwen38 as bench

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lengths", nargs="*", type=int, default=[20000, 60000, 100000]
    )
    parser.add_argument("--decode", action="store_true", help="also run B=1,4 at T=.6")
    parser.add_argument("--out-tokens", type=int, default=128)
    parser.add_argument("--cool-seconds", type=int, default=240)
    args = parser.parse_args()
    failed = False
    if args.decode:
        for record in bench.run_decode_suite(
            URL, MODEL, batch_sizes=[1, 4], out_tokens=args.out_tokens
        ):
            print(json.dumps(record), flush=True)
            failed |= (
                bool(record["framing_leaks"])
                or not record.get("complete", True)
                or record["total_output_tokens"]
                != args.out_tokens * record["batch_size"]
            )
    for target in args.lengths:
        record = cold(bench, target, args.cool_seconds)
        print(json.dumps(record), flush=True)
        failed |= not cold_passed(record)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
