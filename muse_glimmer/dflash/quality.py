"""One functional check of real Muse draft width and output; never a long-answer TPS trial."""
import argparse
import json
import os
import socket

from .. import bench_decode as decode, bench_prefill as cold


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('k', type=int, choices=decode.WIDTHS)
    parser.add_argument('case', choices=['retrieval', 'tool', 'long'])
    parser.add_argument('effort', choices=['low', 'high'])
    args = parser.parse_args()
    if socket.gethostname() != 'hw' or os.getenv('MUSE_LAB_MAX_C', '60') not in ('60', '68'):
        parser.error('requires an isolated local TP4 and <60 or <68 C gate')
    params = (18004, 'Muse-Glimmer-1.5-30B')
    if args.case == 'retrieval':
        body, expected = cold.calibrate(*params, args.effort, 13849, 2048)
    else:
        body = decode.calibrate(*params, args.case, args.effort, 13849, 4096 if args.case == 'long' else 2048)
    row = decode.run(18004, body, args.case, 13849, args.k)
    if args.case == 'retrieval':
        cold.validate_reply(row, expected, 13849, 2048)
    print(json.dumps(dict(row, quality_only=True), ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
