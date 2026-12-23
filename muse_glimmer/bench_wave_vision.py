"""Matched single-PNG S6 wave; requires the isolated observer log on C."""
from __future__ import annotations

import argparse
import json
import secrets
from pathlib import Path
from statistics import median

from . import bench_prefill as cold
from . import bench_routes as routes
from . import bench_vision as vision
from .prefill import Segment
from .s6.layout import split


def verify_vision(lines: list[str], session: str, slot: dict) -> dict:
    images = []
    timing = []
    for line in lines:
        if '[Muse vision] ' in line:
            images.append(json.loads(line.split('[Muse vision] ', 1)[1]))
        if '[Muse ViT timing] ' in line:
            timing.append(json.loads(line.split('[Muse ViT timing] ', 1)[1]))
    expected = f"{slot['image_sha256']}:{slot['start'] - 1}:{slot['end'] + 1}"
    if (len(images) != 2 or {x['role'] for x in images} != {'B', 'C'}
            or any(x['session'] != session or x['image'] != expected for x in images)
            or images[0]['features'] != images[1]['features']
            or set(images[0]['features']) != {'pixel_values', 'image_grid_thw'}):
        raise ValueError('missing or inconsistent B/C image slots, pixels, grid or session')
    if len(timing) != 1:
        raise ValueError(f'expected exactly one TP0 image embedding, got {len(timing)}')
    obs = timing[0]
    if (obs['rank'] != 0 or obs['role'] != 'B' or obs['video'] or obs['elapsed_s'] <= 0
            or obs['shapes'] != [[slot['end'] - slot['start'], 6656]]):
        raise ValueError('unexpected ViT shape, encoder, or elapsed time')
    return dict(vit_s=obs['elapsed_s'], encoder='B', features=images[0]['features'])


def run(args: argparse.Namespace, total: int, effort: str) -> None:
    folder = Path(__file__).with_name('fixtures')
    screen = vision.Image((folder / 'screen.png').read_bytes(), '735842')
    chart = vision.Image((folder / 'chart.png').read_bytes(), 'South')
    body, answer, slots = vision.calibrate(args.port, args.model, effort, total, args.tokens,
                                          'single', screen, chart, False)
    slot, = slots
    shift = ','.join(map(str, args.helper_page_shift))
    rows = split(total, (args.max_segment,) * 3, shift)
    if not rows or not rows[0] < slot['start'] < slot['end'] < sum(rows[:2]):
        raise ValueError('complete image must fall in B')
    plan = tuple(Segment(host, sum(rows[:i]), sum(rows[:i + 1]))
                 for i, host in enumerate((*args.helper, args.isolated_host)))
    group = dict(model=args.model, case='single', effort=effort, max_tokens=args.tokens,
                 image_slots=slots, resolution=screen.size, request_sha256=cold.request_digest(body),
                 network='loopback', expect_stagger_tail=args.expect_stagger_tail,
                 expect_recv_ahead=args.expect_recv_ahead, helper_page_shift=args.helper_page_shift, **cold.SAMPLING)
    sessions = set()
    samples = []
    ports = [*args.helper_port, args.port]
    if args.quality_only:
        from .bench_session import tokenize
        from .s6.quality import compare, generate
        body.update(logprobs=True, top_logprobs=20, return_tokens_as_token_ids=True,
                    return_token_ids=True, stream=False)
        group['request_sha256'] = cold.request_digest(body)
        ids = tokenize(args.port, body, total)
        if len(ids) != total:
            raise ValueError('unexpected calibrated length')
        for part in body['messages'][0]['content']:
            if 'image_url' in part:
                part['uuid'] = secrets.token_hex(24)
        direct = generate(args.port, body, ids, answer, (Segment(args.isolated_host, 0, total),), args.log, ports)
        offset = args.log.stat().st_size
        wave = generate(args.gateway, body, ids, answer, plan, args.log, ports,
                        stagger_tail=args.expect_stagger_tail, recv_ahead=args.expect_recv_ahead)
        with args.log.open(encoding='utf-8') as logs:
            logs.seek(offset)
            proof = verify_vision(logs.readlines(), wave['session'], slot)
        print(json.dumps(dict(group, total=total, quality_only=True, direct=direct, wave=wave,
                              image_features=proof['features'], comparison=compare(direct['logprobs'], wave['logprobs'])),
                         allow_nan=False), flush=True)
        return
    for i in range(args.rounds + 1):
        # Unique processor namespace even for /tokenize inside the gateway.
        for part in body['messages'][0]['content']:
            if 'image_url' in part:
                part['uuid'] = secrets.token_hex(24)
        before = [cold.snapshot(p, extra=(vision.CACHED, vision.QUERIES)) for p in ports]
        offset = args.log.stat().st_size
        row = routes.measure(args, plan, body, answer)
        after = [cold.snapshot(p, extra=(vision.CACHED, vision.QUERIES)) for p in ports]
        if not row['session'] or row['session'] in sessions:
            raise ValueError('image fallback or duplicate wave')
        sessions.add(row['session'])
        with args.log.open(encoding='utf-8') as logs:
            logs.seek(offset)
            row.update(verify_vision(logs.readlines(), row['session'], slot))
        for role, old, new in zip('ABC', before, after):
            if (new[vision.CACHED] != old[vision.CACHED]
                    or new[vision.QUERIES] - old[vision.QUERIES] != int(role != 'A')):
                raise ValueError(f'unexpected multimodal cache activity on {role}')
        details = row['usage']['prompt_tokens_details']
        if details['multimodal_tokens'] != {'image': slot['end'] - slot['start'] + 2}:
            raise ValueError('incorrect full image length')
        row.update(mm_cache_queries=[0, 1, 1], mm_cache_hits=0, encoded_images=1,
                   lm_prefill_s=None, vit_plus_lm_s=None)
        print(json.dumps(dict(group, **row, round=i, warmup=i == 0), allow_nan=False), flush=True)
        if i:
            samples.append(row)
    medians = {k: median(s[k] for s in samples) for k in (*routes.CLOCKS, 'vit_s')}
    print(json.dumps(dict(group, total=total, median_s=medians, rounds=args.rounds), allow_nan=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--helper', required=True, action='append')
    parser.add_argument('--helper-port', required=True, action='append', type=cold.lab_port)
    parser.add_argument('--gateway', required=True, type=cold.lab_port)
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--quality-only', action='store_true', help='one direct/ABC logprob pair; no timing summary')
    parser.add_argument('--ssh-port', type=int, default=9221)
    parser.add_argument('--helper-page-shift', type=int, nargs=2, default=[], metavar=('A', 'B'))
    parser.add_argument('--expect-stagger-tail', type=int, choices=(0, 1), default=0)
    parser.add_argument('--expect-recv-ahead', type=int, choices=(0, 1), default=0)
    args = cold.parse_options(parser)
    if (len(args.helper) != 2 or len(set((*args.helper, args.isolated_host))) != 3
            or len(args.helper_port) != 2 or len(set((*args.helper_port, args.gateway, args.port))) != 4
            or not args.log.is_file() or args.page != 128 or args.boundaries):
        parser.error('requires isolated ABC helpers, ports, 128-row KV pages and a live observer log')
    for total in args.lengths:
        for effort in args.efforts:
            run(args, total, effort)


if __name__ == '__main__':
    main()
