"""Pair isolated bench_vision rows with rank-0 image-embedding times, not engine startup."""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from statistics import median


def verify(directory: Path) -> dict:
    with (directory / 'timing.jsonl').open() as f:
        *rows, summary = map(json.loads, f)
    wave = rows[0]['mode'] == 'collaborative'
    log_path = directory / ('wave.log' if wave else 'vision.log')
    lines = log_path.read_text().splitlines()
    encoded = [line for line in lines if '[Muse ViT timing] ' in line]
    if wave:
        from .bench_wave_vision import verify_vision
        from .s6.phase_report import report
        if (len({r['session'] for r in rows}) != len(rows)
                or sum(1 for _ in report(directory / 'timing.jsonl', log_path)) != 12 * len(rows)):
            raise ValueError('incomplete ABC trajectory or duplicate wave session')
    if (len(rows) < 4 or summary.get('rounds') != len(rows) - 1 or len(rows) != len(encoded)
            or summary['case'] != 'single' or not wave and summary['mode'] != 'single'):
        raise ValueError('need one complete single-image cohort and one ViT record per request')
    limit = rows[0]['cooldown'].get('max_c_exclusive', 60)
    if limit not in (60, 68, 75):
        raise ValueError('unknown thermal cohort')
    paired = []
    for i, (row, line) in enumerate(zip(rows, encoded)):
        timing = json.loads(line.split('[Muse ViT timing] ', 1)[1])
        gate = row['cooldown']
        cards = gate['temperatures_c']
        start = datetime.fromisoformat(gate['sampled_at']).timestamp()
        next_start = (datetime.fromisoformat(rows[i + 1]['cooldown']['sampled_at']).timestamp()
                      if i + 1 < len(rows) else float('inf'))
        slot, = row['image_slots']
        count = slot['end'] - slot['start']
        usage = row['usage']
        details = usage['prompt_tokens_details']
        if wave:
            tagged = [x for x in lines if row['session'] in x and '[Muse vision] ' in x]
            proof = verify_vision([*tagged, line], row['session'], slot)
            if any(row[k] != v for k, v in proof.items()) or row['encoded_images'] != 1:
                raise ValueError('mismatched visual evidence')
        if (row['round'] != i or row['warmup'] != (i == 0) or not gate['ready']
                or len(cards) != (3 if wave else 1) or gate.get('max_c_exclusive', 60) != limit
                or any(len(host) != 4 or max(host.values()) >= limit for host in cards.values())
                or not start < timing['end_ns'] / 1e9 < next_start
                or row['request_sha256'] != summary['request_sha256'] or row['effort'] != summary['effort']
                or row['finish_reason'] != 'stop' or row['new'] != summary['total']
                or usage['prompt_tokens'] != row['new'] or details['multimodal_tokens'] != {'image': count + 2}
                or row['cached'] or details['cached_tokens'] or row['preemptions'] or row['mm_cache_hits']
                or row['mm_cache_queries'] != ([0, 1, 1] if wave else 1) or timing['video'] or timing['rank'] != 0
                or timing['shapes'] != [[count, 6656]] or not 0 < timing['elapsed_s'] <= row['prefill_s']):
            raise ValueError(f'invalid rank-0 timing or cold trial {i}')
        if i:
            paired.append(dict(round=i, vit_s=timing['elapsed_s'], prefill_s=row['prefill_s'],
                               first_event_s=row['first_event_s'], first_content_s=row['first_content_s']))
            if wave:
                # The whole language prefill completes before the first output. This
                # conservative bound deliberately includes overlapping work twice.
                paired[-1]['vit_plus_lm_upper_s'] = timing['elapsed_s'] + row['first_event_s']
    medians = {k: median(row[k] for row in paired) for k in paired[0] if k != 'round'}
    if any(summary['median_s'][k] != v for k, v in medians.items()
           if k != 'vit_plus_lm_upper_s' and (wave or k != 'vit_s')):
        raise ValueError('timing summary mismatch')
    return dict(measured=paired, median_s=medians, lm_prefill_s=None, vit_plus_lm_s=None)


if __name__ == '__main__':
    print(json.dumps(verify(Path(sys.argv[1])), indent=2, allow_nan=False))
