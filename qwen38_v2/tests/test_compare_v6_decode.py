"""CPU-only v6 decode log tests. Fixtures are synthetic, not performance data."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from qwen38_v2.tests import compare_v6_decode as compare


def row(case='coding', seed=6251):
    long = case.startswith('100k-')
    hot = long and (case, seed) != ('100k-1', 6251)
    return dict(case=case, seed=seed, profile=False, temperature=0.6, output=192,
                prompt=99988 if long else 73, cached=99840 if hot else 0,
                steps=64, accepted=128, accepted_per_pos=[64, 64, 0, 0, 0, 0, 0],
                ttft=1 if hot else 2, decode_s=4, sha256='a' * 64)


class DecodeComparison(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name, cases, seeds in [('short', compare.SHORT, range(6251, 6253)),
                                   ('extra', compare.SHORT, range(6253, 6261)),
                                   ('after', compare.SHORT, range(6251, 6253)),
                                   ('long', compare.LONG, range(6251, 6255))]:
            rows = [row(c, s) for s in seeds for c in cases]
            self.write('ref-' + name, rows)
            # Different samplers needn't agree; pairing must not depend on file order.
            for r in rows:
                r.update(sha256='b' * 64, decode_s=2)
            self.write(name, rows if name == 'long' else reversed(rows))

    def write(self, name, rows):
        (self.root / f'{name}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))

    def test_cli(self):
        argv = ['compare', str(self.root), str(self.root), '--ref-prefix', 'ref-']
        out = io.StringIO()
        with patch('sys.argv', argv), redirect_stdout(out):
            compare.main()
        self.assertIn('6/6', out.getvalue())
        self.assertIn('30/30', out.getvalue())
        hot = next(line for line in out.getvalue().splitlines() if line.startswith('100K-hot') and 'cand' in line)
        self.assertEqual(hot.split()[2:], '7 95.500 448 31.250 2.984 0 1.000 3.000 +100.00% 7/7'.split())

    def test_one_fast_pair_can_reverse_hot_result(self):
        ref = compare.load_run(self.root, 'ref-')
        cand = compare.load_run(self.root)
        for key in cand:
            cand[key]['decode_s'] = 4.25
        cand['100k-2', 6252]['decode_s'] = 1.0
        report = compare.compare(ref, cand)
        # Hot totals: 28 vs 26.5; omit the fast pair: 24 vs 25.5, otherwise 24 vs 22.25.
        self.assertIn('Leave-one-pair-out deltaTPS: -5.88% to +7.87%; '
                      'min when omitting 100k-2 seed=6252', report)

    def test_weighted_not_mean_or_rounded_rates(self):
        samples = [dict(row(), decode_s=t, tps=40, tok_step=3) for t in (4.775, 4.77501, 1)]
        s = compare.summarize(samples)
        self.assertEqual(s['below_40'], 1)
        self.assertAlmostEqual(s['tps'], 573 / 10.55001)
        self.assertAlmostEqual(s['ms_step'], 10550.01 / 192)
        self.assertAlmostEqual(s['tok_step'], 573 / 192)

    def test_corrupt_rows(self):
        for change in (dict(profile=True), dict(prompt=0), dict(seed=6251.0), dict(cached=False),
                       dict(cached=None), dict(temperature=0), dict(output=191), dict(sha256='z' * 64),
                       dict(steps=0), dict(steps=80), dict(accepted=127), dict(decode_s=float('nan')),
                       dict(ttft=float('inf')), dict(ttft=0), dict(accepted_per_pos=[64, 64]),
                       dict(accepted_per_pos=[64, 63, 0, 1, 0, 0, 0])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare.validate_row(dict(row(), **change))

    def test_duplicate_missing_and_unexpected_seeds(self):
        rows = compare.read_rows(self.root / 'extra.jsonl')
        for bad in (rows[:-1], rows[:-1] + [rows[0]], rows[:-1] + [dict(rows[-1], seed=6251)]):
            self.write('extra', bad)
            with self.assertRaisesRegex(ValueError, 'extra.jsonl'):
                compare.load_run(self.root)

    def test_cold_must_be_first_then_seven_hits(self):
        rows = compare.read_rows(self.root / 'long.jsonl')
        for i, cache in ((0, 99840), (1, 0), (7, 99328)):
            bad = rows.copy()
            bad[i] = dict(bad[i], cached=cache)
            self.write('long', bad)
            with self.assertRaisesRegex(ValueError, 'long.jsonl'):
                compare.load_run(self.root)

    def test_wrong_prompt_on_only_one_run(self):
        rows = compare.read_rows(self.root / 'long.jsonl')
        self.write('long', [dict(r, prompt=99989) for r in rows])
        with self.assertRaisesRegex(ValueError, 'prompt mismatch'):
            compare.compare(compare.load_run(self.root, 'ref-'), compare.load_run(self.root))

    def test_short_replay_and_pairing(self):
        rows = compare.read_rows(self.root / 'after.jsonl')
        for change in (dict(sha256='c' * 64), dict(steps=65), dict(accepted_per_pos=[64, 63, 1, 0, 0, 0, 0])):
            self.write('after', [dict(rows[0], **change)] + rows[1:])
            with self.assertRaisesRegex(ValueError, 'after.jsonl'):
                compare.load_run(self.root)
        self.write('after', rows)
        extra = compare.read_rows(self.root / 'extra.jsonl')
        self.write('extra', [dict(extra[0], cached=1)] + extra[1:])
        with self.assertRaisesRegex(ValueError, 'cached mismatch'):
            compare.compare(compare.load_run(self.root, 'ref-'), compare.load_run(self.root))

    def test_cli_fails_without_partial_scores(self):
        path = self.root / 'after.jsonl'
        path.write_text(path.read_text() + '{')
        argv = ['compare', str(self.root), str(self.root), '--cand-prefix', 'ref-']
        out, err = io.StringIO(), io.StringIO()
        with patch('sys.argv', argv), redirect_stdout(out), redirect_stderr(err), self.assertRaises(SystemExit) as exc:
            compare.main()
        self.assertNotEqual(exc.exception.code, 0)
        self.assertIn('after.jsonl:7', err.getvalue())
        self.assertEqual(out.getvalue(), '')
