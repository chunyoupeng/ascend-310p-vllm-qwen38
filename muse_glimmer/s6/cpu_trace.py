"""Read-only C-host counters; estimate run-queue interference, not NPU kernel time."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from time import monotonic, sleep, time_ns


def sample(group: Path) -> tuple[int, int, int, int]:
    stats = dict(line.split() for line in (group / 'cpu.stat').read_text().splitlines())
    pressure = [int(line.rsplit('total=', 1)[1]) for line in (group / 'cpu.pressure').read_text().splitlines()]
    return int(stats['usage_usec']), int(stats.get('throttled_usec', 0)), pressure[0], pressure[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('container', help='full Docker ID of the isolated Muse container')
    parser.add_argument('--seconds', type=int, default=360)
    args = parser.parse_args()
    if not re.fullmatch('[a-f0-9]{64}', args.container) or not 1 <= args.seconds <= 1800:
        parser.error('expected full container ID and 1..1800 second lease')
    system = Path('/sys/fs/cgroup/system.slice')
    muse = system / f'docker-{args.container}.scope'
    groups = {'muse': muse, 'smoke': system / 'smoke-detect.service', 'water': system / 'water-float-alert.service'}
    processes = [Path('/proc', pid) for pid in (muse / 'cgroup.procs').read_text().splitlines()]
    workers = [p for p in processes if (p / 'comm').read_text().startswith('VLLM::Worker_TP')]
    if len(workers) != 4:
        raise RuntimeError('expected four active TP workers')
    end = monotonic() + args.seconds
    while monotonic() < end:
        # CPU usage, throttling and pressure (some/full) are cumulative microseconds.
        # Linux schedstat records runtime ns, runqueue ns and timeslices for the main thread.
        ts = time_ns()
        totals = {name: sample(path) for name, path in groups.items()}
        main_threads = {p.name: list(map(int, (p / 'schedstat').read_text().split())) for p in workers}
        print(json.dumps(dict(ts_ns=ts, totals_us=totals, main=main_threads), separators=(',', ':')), flush=True)
        sleep(0.2)


if __name__ == '__main__':
    main()
