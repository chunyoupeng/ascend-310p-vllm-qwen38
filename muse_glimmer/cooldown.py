"""Read-only TP4 temperature gate. Run on the benchmark host before each cold POST.

    python3 cooldown.py
    python3 cooldown.py --peer hw@helper --port 9221 --timeout 600

The local host is always included. Add only participating helpers; SSH requires
verified host keys and noninteractive login. Exit 0 requires all four boards on
each host below 60 C (or MUSE_LAB_MAX_C=68 or 75) in one five-second sweep.
Hot boards trigger a new sweep;
missing data, expired readings and command failures abort the trial. The UTC
sample time marks the start of the last sweep, not the start of the HTTP timer.
Record stdout with the trial. Check cache hits and preemptions separately.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Sequence


# The IDs in the summary are board IDs, not /dev/davinci device numbers.
_HEADER = re.compile(r"\|\s*NPU\s+Name\s*\|\s*Health\s*\|\s*Power\(W\)\s+Temp\(C\)")
_CARD = re.compile(
    r"\|\s*(\d+)\s+310P3\s*\|\s*OK\s*\|\s*(?:NA|\d+(?:\.\d+)?)\s+"
    r"(\d+(?:\.\d+)?)(?=\s*\||\s+(?:NA\b|\d+\s*/))"
)
_SAMPLE_WINDOW_S = 5.0


def parse_temperatures(output: str) -> dict[int, float]:
    """Parse the summary only; chip, memory and process rows are not temperatures."""
    if not _HEADER.search(output):
        raise ValueError("unrecognized npu-smi temperature header")
    cards = {}
    for line in output.splitlines():
        if not re.search(r"\b310P3\b", line):
            continue
        match = _CARD.match(line.strip())
        if not match:
            raise ValueError("unhealthy 310P3 or missing temperature")
        board, temp = int(match[1]), float(match[2])
        if board in cards or not 0 < temp < 150:
            raise ValueError(f"duplicate board or invalid temperature: {board}={temp}")
        cards[board] = temp
    if len(cards) != 4:
        raise ValueError(f"expected four 310P3 boards, got {len(cards)}")
    return cards


def _probe(host: str, port: int, deadline: float) -> dict[int, float]:
    cmd = ["npu-smi", "info"]
    if host != "local":
        cmd = ["ssh", "-n", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
               "-p", str(port), host, "timeout", "5", *cmd]
        if known_hosts := os.getenv('MUSE_LAB_KNOWN_HOSTS'):
            cmd[1:1] = ['-o', f'UserKnownHostsFile={known_hosts}']
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True,
                              timeout=max(0, deadline - time.monotonic()))
        return parse_temperatures(proc.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise RuntimeError(f"{host}: {exc}") from exc


@dataclass(frozen=True)
class CooldownResult:
    ready: bool
    sampled_at: str
    temperatures_c: dict[str, dict[int, float]]
    elapsed_s: float
    polls: int
    error: str | None
    max_c_exclusive: int = 60


def wait_until_cool(peers: Sequence[str] = (), *, timeout: float = 600,
                    interval: float = 5, port: int = 9221) -> CooldownResult:
    """Require a complete simultaneous sweep below the selected exclusive limit."""
    if not all(math.isfinite(v) and v > 0 for v in (timeout, interval)):
        raise ValueError("timeout and interval must be finite and positive")
    if not 1 <= port <= 65535:
        raise ValueError("invalid SSH port")
    limit = os.environ.get('MUSE_LAB_MAX_C', '60')
    if limit not in ('60', '68', '75'):
        raise ValueError('MUSE_LAB_MAX_C must be 60, 68 or 75')
    max_c = int(limit)
    hosts = ("local", *peers)
    if len(set(hosts)) != len(hosts) or any(
        not re.fullmatch(r"[\w.][\w.@-]*", h) for h in peers
    ):
        raise ValueError("expected unique SSH peers, excluding local")

    start = time.monotonic()
    deadline = start + timeout
    polls = 0
    sampled_at = ""
    temperatures: dict[str, dict[int, float]] = {}
    error: str | None = "cooldown timeout"
    with ThreadPoolExecutor(max_workers=len(hosts)) as pool:
        while time.monotonic() < deadline:
            polls += 1
            sampled_at = datetime.now(timezone.utc).isoformat()
            sample_end = min(deadline, time.monotonic() + _SAMPLE_WINDOW_S)
            jobs = {host: pool.submit(_probe, host, port, sample_end) for host in hosts}
            try:
                temperatures = {host: job.result() for host, job in jobs.items()}
            except RuntimeError as exc:
                temperatures = {}
                error = str(exc)
                break
            now = time.monotonic()
            if now >= sample_end:
                error = "temperature sweep expired"
                break
            peak = max(max(cards.values()) for cards in temperatures.values())
            if max_c > 60 and peak >= 80:
                error = f'lab temperature {peak} C requires inspection'
                break
            if peak < max_c:
                error = None
                break
            time.sleep(min(interval, deadline - now))
    return CooldownResult(error is None, sampled_at, temperatures,
                          round(time.monotonic() - start, 3), polls, error, max_c)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--peer", action="append", default=[], help="additional SSH host (repeatable)")
    parser.add_argument("--port", type=int, default=9221)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--interval", type=float, default=5)
    args = parser.parse_args()
    try:
        result = wait_until_cool(args.peer, timeout=args.timeout, interval=args.interval, port=args.port)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(asdict(result)))
    return 0 if result.ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
