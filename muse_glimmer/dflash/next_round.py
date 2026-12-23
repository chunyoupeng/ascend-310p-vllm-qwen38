"""Explicitly resume one isolated, thermally interrupted long-answer trial after review."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket

from ..bench_decode import WIDTHS, boot_tag, calibrate, run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('width', type=int, choices=WIDTHS)
    parser.add_argument('effort', choices=('low', 'high'))
    args = parser.parse_args()
    limit = os.environ.get('MUSE_LAB_MAX_C')
    if limit not in ('60', '75') or socket.gethostname() != 'hw':
        parser.error('only after manual review on an isolated lab host, MUSE_LAB_MAX_C=60 or 75')
    body = calibrate(18004, 'Muse-Glimmer-1.5-30B', 'long', args.effort, 13849, 4096)
    signature = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest(), boot_tag(), args.width
    with args.path.open('a+') as records:
        records.seek(0)
        rows = [json.loads(line) for line in records]
        for i, row in enumerate(rows):
            if ((row['request_sha256'], row['boot_tag'], row['width']) != signature
                    or row['warmup'] != (i == 0) or row['round'] != i
                    or row['cooldown']['max_c_exclusive'] != int(limit)):
                raise ValueError('mismatched or missing preceding trial')
        n = len(rows)
        if n >= 4:
            raise ValueError('already complete')
        row = run(18004, body, 'long', 13849, args.width,
                  max_start_c=52 if os.getenv('MUSE_REVIEWED_LONG') == '1' else None)
        print(json.dumps(dict(row, warmup=n == 0, round=n), ensure_ascii=False, allow_nan=False), file=records)


if __name__ == '__main__':
    main()
