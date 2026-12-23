import io
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from muse_glimmer.s6.layout import incoming, packet_rows, roles, split


class LayoutTest(unittest.TestCase):
    def test_minimum_window_and_exact_tail(self):
        for n in (2, 3):
            limits = (6912,) * n
            lo, hi = (n - 1) * 2048 + 3072, sum(limits)
            for total in (*range(lo - 128, hi + 129, 32), 13849, 14000, 20080):
                rows = split(total, limits)
                if total % 32 or not lo <= total <= hi:
                    self.assertEqual(rows, ())
                    continue
                self.assertEqual(sum(rows), total)
                self.assertTrue(all(2048 <= x <= 6912 and x % 128 == 0 for x in rows[:-1]))
                self.assertTrue(3072 <= rows[-1] <= 6912)
                self.assertEqual(packet_rows(dict(wave_total=total, wave_tail=rows[-1]), limits), rows)
        for limits in [(6912,), (6912, 8192), (6912,) * 4]:
            with self.assertRaises(ValueError):
                split(8000, limits)

    @patch.dict(os.environ, MUSE_WAVE_TAIL_ALIGNMENT='1')
    def test_only_local_tail_can_be_partial(self):
        for n, limit, totals in [(2, 7168, (13849, 14000)), (3, 6912, (13849, 14000, 20080))]:
            limits = (limit,) * n
            for total in totals:
                rows = split(total, limits)
                self.assertEqual(sum(rows), total)
                self.assertTrue(all(not size % 128 for size in rows[:-1]))
                self.assertEqual(rows[-1] % 128, total % 128)
                self.assertEqual(packet_rows(dict(wave_total=total, wave_tail=rows[-1]), limits), rows)
                for layer in range(52):
                    for start, size in incoming('C', rows, layer).values():
                        self.assertEqual((start % 128, size % 128), (0, 0))
                        self.assertLessEqual(start + size, total - rows[-1])
        self.assertFalse(split(13849, (6912, 6912)))
        with patch.dict(os.environ, MUSE_WAVE_TAIL_ALIGNMENT='16'), self.assertRaises(ValueError):
            split(14000, (6912,) * 3)

    @patch.dict(os.environ, MUSE_WAVE_TAIL_ALIGNMENT='1')
    def test_shift_preserves_page_ownership_and_real_tail(self):
        caps = (6912,) * 3
        for shift, expected in [('8,0', (5760, 4608, 3632)), ('5,0', (5376, 4608, 4016)),
                                ('3,-1', (5120, 4480, 4400))]:
            self.assertEqual(split(14000, caps, shift), expected)
            self.assertEqual(packet_rows(dict(wave_total=14000, wave_shift=shift,
                                              wave_tail=expected[-1]), caps), expected)
            self.assertEqual(incoming('C', expected, 0), {'B': (sum(expected[:2]) - 2048, 2048)})
            self.assertEqual(incoming('C', expected, 3), {'A': (0, expected[0]),
                                                         'B': (expected[0], expected[1])})
        for shift in ('8', '9,8', '-22,0', '0,-22', '30,-20'):
            self.assertFalse(split(14000, caps, shift))
        for bad in ('8.0,0', None, True, '1,0,0', '5,0 '):
            with self.assertRaises(ValueError):
                packet_rows(dict(wave_total=14000, wave_shift=bad, wave_tail=4656), caps)
        self.assertFalse(split(20000, caps, '8,0'))
        with self.assertRaises(ValueError):
            packet_rows(dict(wave_total=14000, wave_shift='5,0', wave_tail=4656), caps)

    def test_full_and_swa_intervals(self):
        for n in (2, 3):
            limits = (6912,) * n
            rows = split(8000, limits)
            for i, role in enumerate(roles(limits)):
                for layer in range(52):
                    transfers = incoming(role, rows, layer)
                    start = sum(rows[:i])
                    expected = start if layer % 4 == 3 else min(2048, start)
                    self.assertEqual(sum(count for offset, count in transfers.values()), expected)
                    self.assertEqual(list(transfers), list(roles(limits)[:i]) if layer % 4 == 3
                                     else list(roles(limits)[:i][-1:]))
                    if expected:
                        self.assertEqual(min(x[0] for x in transfers.values()), start - expected)


@unittest.skipUnless(os.environ.get('MUSE_S6_ROOT'), 'requires original S6 prototype')
class PatchedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        patch_file = Path(__file__).resolve().parent / 's6/dynamic.patch'
        with TemporaryDirectory() as tmp:
            base = Path(tmp) / 'muse_glimmer'
            for f in ('csrc/wave_runtime.py', 'csrc/wave_schedule.py', 'bench/wave_gateway.py'):
                (base / f).parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(Path(os.environ['MUSE_S6_ROOT']) / 'muse_glimmer' / f, base / f)
            subprocess.run(['patch', '-f', '-F', '0', '-p1', '-i', str(patch_file)], cwd=tmp,
                           check=True, timeout=5, stdout=subprocess.DEVNULL)
            cls.schedule = runpy.run_path(str(base / 'csrc/wave_schedule.py'))
            cls.runtime = runpy.run_path(str(base / 'csrc/wave_runtime.py'))
            modules = {'muse_glimmer.csrc.wave_runtime': SimpleNamespace(**cls.runtime),
                       'muse_glimmer.csrc.wave_wire': MagicMock(),
                       'muse_glimmer.bench.bench_wave_20k': SimpleNamespace(MODEL='muse', prefix=None)}
            with patch.dict(sys.modules, modules):
                cls.gateway = runpy.run_path(str(base / 'bench/wave_gateway.py'),
                                            run_name='muse_glimmer.bench.wave_gateway')
                for name in ('vision', 'recv_ahead', 'stagger_ab', 'shift'):
                    subprocess.run(['git', 'apply', '--include=muse_glimmer/bench/wave_gateway.py',
                                    str(patch_file.with_name(name + '.patch'))], cwd=tmp, check=True, timeout=5)
                cls.shifted = runpy.run_path(str(base / 'bench/wave_gateway.py'),
                                            run_name='muse_glimmer.bench.wave_gateway')

    def prepare(self, total, limits, *, wrong_count=False, shifted=False, **overrides):
        body = dict(messages=[dict(role='user', content='test')], model='muse', max_tokens=2048,
                    reasoning_effort='high', chat_template_kwargs=dict(reasoning_effort='high'))
        response = io.StringIO(json.dumps(dict(tokens=list(range(total)), count=total + int(wrong_count),
                                               max_model_len=22048)))
        response.status = 200
        conn = MagicMock()
        conn.getresponse.return_value = response
        prepare = (self.shifted if shifted else self.gateway)['prepare']
        with patch.dict(prepare.__globals__, HTTPConnection=lambda *a, **kw: conn):
            return prepare({**body, **overrides}, limits)

    def test_real_gateway_scheduler_and_private_worker_batch(self):
        for n, total in ((2, 8000), (2, 13824), (3, 14016), (3, 20000)):
            limits = (6912,) * n
            opts, prompts = self.prepare(total, limits)
            rows = packet_rows(opts, limits)
            params = SimpleNamespace(extra_args=opts)
            self.assertEqual(len(prompts), n - 1)
            for i, role in enumerate(roles(limits)):
                end = sum(rows[:i + 1])
                ids = prompts[i] if role != 'C' else list(range(total))
                self.assertEqual(ids, list(range(end)))
                part = self.schedule['partition'](params, role, limits, end)
                self.assertEqual(part, (opts['muse_wave'], end - rows[i], rows[i]))
                req = SimpleNamespace(req_id='r', num_computed_tokens=0, prompt_token_ids=ids, mm_features=[])
                out = SimpleNamespace(scheduled_new_reqs=[req], num_scheduled_tokens={'r': end},
                                      scheduled_spec_decode_tokens={})
                batch = self.runtime['local_batch'](out, req, *part[1:])
                self.assertEqual(batch.num_scheduled_tokens['r'], rows[i])
                self.assertEqual(batch.scheduled_new_reqs[0].num_computed_tokens, end - rows[i])
                self.assertEqual(req.num_computed_tokens, 0)
                with self.assertRaises(ValueError):
                    self.schedule['partition'](params, role, limits, end - 1)
            opts['wave_tail'] += 1
            with self.assertRaises(ValueError):
                self.schedule['partition'](params, 'C', limits, total)

    @patch.dict(os.environ, MUSE_WAVE_TAIL_ALIGNMENT='1')
    def test_real_tail_through_gateway_and_scheduler(self):
        limits = (6912,) * 3
        for total in (13849, 14000, 20080):
            opts, prompts = self.prepare(total, limits, max_tokens=1024)
            params = SimpleNamespace(extra_args=opts)
            start = len(prompts[-1])
            self.assertEqual(self.schedule['partition'](params, 'C', limits, total),
                             (opts['muse_wave'], start, total - start))
            with patch.dict(os.environ, MUSE_WAVE_TAIL_ALIGNMENT='32'), self.assertRaises(ValueError):
                self.schedule['partition'](params, 'C', limits, total)

    @patch.dict(os.environ, MUSE_WAVE_TAIL_ALIGNMENT='1')
    def test_shifted_gateway_carries_same_plan_to_all_ranks(self):
        caps = (6912,) * 3
        for total, shift in ((13849, '5,0'), (14000, '8,0'), (20000, '2,2'), (20080, '2,2')):
            with patch.dict(os.environ, MUSE_WAVE_SHIFT=shift):
                opts, helpers = self.prepare(total, caps, shifted=True, max_tokens=1024)
            self.assertEqual(opts['wave_shift'], shift)
            rows = split(total, caps, shift)
            for i, role in enumerate('ABC'):
                end = sum(rows[:i + 1])
                if role != 'C':
                    self.assertEqual(helpers[i], list(range(end)))
                spec = self.schedule['partition'](SimpleNamespace(extra_args=opts), role, caps, end)
                self.assertEqual(spec, (opts['muse_wave'], end - rows[i], rows[i]))
        with patch.dict(os.environ, MUSE_WAVE_SHIFT='8,0'):
            self.assertIsNone(self.prepare(20000, caps, shifted=True))

    def test_unqualified_requests_stay_local(self):
        limits = (6912,) * 3
        for n in (13849, 14000, 20080, 30000):
            self.assertIsNone(self.prepare(n, limits))
        mixed = dict(role='assistant', content=[dict(type='image_url')], tool_calls=[dict(id='call_1')])
        for override in [dict(max_tokens=2049), dict(reasoning_effort='low'), dict(wrong_count=True),
                         dict(tool_choice='none'), dict(messages=[mixed]), dict(prompt_logprobs=1),
                         dict(messages=[dict(role='user', content=[])])]:
            self.assertIsNone(self.prepare(20000, limits, **override))


if __name__ == '__main__':
    unittest.main()
