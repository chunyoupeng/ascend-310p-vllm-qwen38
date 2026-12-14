import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from qwen38_v2.tests import bench_v6_chain as bench
from qwen38_v2.tests.bench_v6_chain import BOUNDARIES, check


def tp4(kind, h, rows):
    return [(kind, h, rows, rank) for rank in range(4)]


def samples(seed=6251):
    rows = []
    previous = 0
    for i, h in enumerate(BOUNDARIES):
        for phase, cached, seconds in [('grow', previous, i), ('repeat', h, i * 3)]:
            rows.append(dict(case=f'chain-{h}-{phase}', profile=False, seed=seed + i, temperature=0.6,
                             prompt=h + 160, cached=cached, output=192, steps=50, accepted=141,
                             accepted_per_pos=[48, 38, 24, 16, 9, 5, 1], sha256=f'{i + 1:064x}',
                             decode_s=seconds or 99, ttft=seconds / 10 or 9))
        previous = h
    return rows


class ChainBench(unittest.TestCase):
    def test_growing_and_repeating(self):
        for chain in (False, True):
            previous = 0
            for h in BOUNDARIES:
                restored = tp4('restored', previous, 2048) if previous and chain else []
                rows = 2048 if chain or not previous else h - previous
                check(dict(prompt=h + 160, cached=previous), restored + tp4('snapshot', h, rows),
                      previous, h, False, chain)
                check(dict(prompt=h + 160, cached=h), tp4('restored', h, rows),
                      previous, h, True, chain)
                previous = h

    def test_partial_window_stale_boundary_and_missing_worker(self):
        growth = tp4('restored', 6656, 2048) + tp4('snapshot', 7168, 2048)
        row = dict(prompt=7328, cached=6656)
        for bad in (growth[:-1], growth[4:], growth + growth, growth[::-1],
                    growth[:-1] + [growth[-2]],
                    growth[:4] + tp4('snapshot', 7168, 512),
                    tp4('restored', 6144, 2048) + growth[4:]):
            with self.assertRaisesRegex(ValueError, 'wrong history'):
                check(row, bad, 6656, 7168, False, True)
        with self.assertRaisesRegex(ValueError, 'wrong native'):
            check(dict(row, cached=0), growth, 6656, 7168, False, True)

    def test_online_rejects_inconsistent_pair_before_next_request(self):
        rows = samples()[:2]
        snapshot = tp4('snapshot', 6656, 2048)
        logs = [[], snapshot, snapshot + tp4('restored', 6656, 2048)]
        for field, value in [('sha256', 'f' * 64), ('steps', 51),
                             ('accepted_per_pos', [47, 39, 24, 16, 9, 5, 1])]:
            with self.subTest(field=field), patch('sys.argv', ['bench', 'exp', '--expect', 'chain']), \
                    patch.object(bench, 'tokenize', side_effect=[list(range(10000)), [1]]), \
                    patch.object(bench, 'events', side_effect=logs), \
                    patch.object(bench.decode, 'run', side_effect=[rows[0], dict(rows[1], **{field: value})]):
                with self.assertRaisesRegex(ValueError, 'mismatch.*' + field):
                    bench.main()
        for row in rows:
            del row['accepted_per_pos']
        with self.assertRaisesRegex(ValueError, 'missing accepted_per_pos'):
            bench.check_pair(*rows, 6656, 6251)

    def write_log(self, rows):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / 'chain.jsonl'
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        return path

    def test_offline_weighted_rates_exclude_initial_pair(self):
        path = self.write_log(samples(seed=123))
        out = io.StringIO()
        with patch('sys.argv', ['bench', '--offline', str(path)]), redirect_stdout(out), \
                patch.object(bench, 'tokenize', side_effect=AssertionError), \
                patch.object(bench, 'events', side_effect=AssertionError):
            bench.main()
        report = json.loads(out.getvalue())
        self.assertEqual(report['pairs'], 4)
        self.assertFalse(report['rank_events_checked'])
        for phase, seconds in [('grow', 6), ('repeat', 18)]:
            group = report[phase]
            self.assertEqual((group['count'], group['steps']), (3, 150))
            self.assertAlmostEqual(group['tps'], 3 * 191 / seconds)
            self.assertAlmostEqual(group['mean_ttft_s'], seconds / 30)
            self.assertAlmostEqual(group['mean_completion_s'], seconds * 1.1 / 3)
        with self.assertRaisesRegex(ValueError, 'seed'):
            bench.offline(path, seed=6251)

    def test_offline_rejects_bad_input_and_incomplete_or_stale_pairs(self):
        rows = samples()
        for bad in (rows[:-1], rows + rows[:1], rows[2:4] + rows[:2] + rows[4:]):
            with self.assertRaises(ValueError):
                bench.offline(self.write_log(bad))
        for index, changes in [(0, dict(cached=False)), (1, dict(sha256='f' * 64)),
                               (2, dict(cached=0)), (3, dict(prompt=7327)), (4, dict(case='wrong')),
                               (5, dict(seed=6252)), (6, dict(profile=True)), (7, dict(output=191)),
                               (7, dict(accepted_per_pos=[47, 39, 24, 16, 9, 5, 1]))]:
            bad = rows.copy()
            bad[index] = dict(rows[index], **changes)
            with self.subTest(index=index, changes=changes), self.assertRaises(ValueError):
                bench.offline(self.write_log(bad))
