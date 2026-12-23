# SPDX-License-Identifier: Apache-2.0
"""Cold 100K needle + warm prefix branches, using only T=.6 sampling.

For a short smoke use ``--repeats 460``. The default is ~100K tokens with
Muse Glimmer's tokenizer. Require a cold prompt, real cache hits on warm
prompts and a distinct tail value in every answer. A new random prefix
avoids contamination by prior requests. No generated reasoning is logged.
"""

from __future__ import annotations

import argparse
import json
import secrets
import time
import urllib.request

from .bench_dflash2_310p import BASE, MODEL


def request(messages, salt):
    body = dict(
        model=MODEL,
        cache_salt=salt,
        messages=messages,
        max_tokens=128,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        chat_template_kwargs={"reasoning_effort": "low"},
    )
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=1200) as resp:
        out = json.load(resp)
    usage = out["usage"]
    details = usage.get("prompt_tokens_details") or {}
    summary = dict(
        prompt=usage["prompt_tokens"],
        completion=usage["completion_tokens"],
        cached=details.get("cached_tokens"),
        wall=time.monotonic() - start,
    )
    return out["choices"][0]["message"].get("content") or "", summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=11100)
    args = parser.parse_args()
    salt = secrets.token_hex(32)
    nums = secrets.SystemRandom().sample(range(100000, 1000000), 4)
    heading = f"Remember the reference number {nums[0]}.\n"
    prefix = (
        heading + "This sample does not change the reference number.\n" * args.repeats
    )
    for i, tail in enumerate(nums[1:]):
        # Diverge at the end of the shared prefix. The 2nd branch is a
        # multi-turn request, the third returns to the original shared stem.
        prompt = (
            prefix
            + f"Current ticket is {tail}. Give the original reference number and current ticket. Output only the two numbers."
        )
        messages = [dict(role="user", content=prompt)]
        if i == 1:
            messages.extend(
                [
                    dict(role="assistant", content="I understand."),
                    dict(role="user", content="Now return the two numbers."),
                ]
            )
        text, row = request(messages, salt)
        row["correct"] = (
            str(nums[0]) in text
            and str(tail) in text
            and not any(str(other) in text for other in nums[1:] if other != tail)
        )
        row["cache_ok"] = (
            row["cached"] == 0
            if i == 0
            else (row["cached"] or 0) >= row["prompt"] - 512
        )
        print(json.dumps(row), flush=True)
        if not row["correct"] or not row["cache_ok"]:
            raise RuntimeError(f"failed prefix branch {i}")


if __name__ == "__main__":
    main()
