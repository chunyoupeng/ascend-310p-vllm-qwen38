import io
import json
import unittest
from contextlib import redirect_stdout
from dataclasses import dataclass
from unittest.mock import patch

from muse_glimmer.s6 import vision_turns as vt


@dataclass
class Gate:
    ready: bool = True


class TestVisionTurns(unittest.TestCase):
    def setUp(self):
        self.expected = '137435,735842,South'
        self.call = dict(name='submit', id='real-id', arguments='{ "result": "137435,735842,South" }')
        self.row = dict(text='', tool_calls=[self.call], finish_reason='tool_calls', first_event_s=1.,
                        usage=dict(prompt_tokens=vt.TOTAL, completion_tokens=80))
        self.root = dict(messages=[dict(role='user', content=[dict(image_url='s', uuid='screen'),
                                                              dict(image_url='c', uuid='chart')])],
                         reasoning_effort='low', max_tokens=2048)

    def test_invalid_calls(self):
        for field, value in [('id', ' '), ('name', 'other'), ('arguments', '{"result":"137435,South,735842"}'),
                             ('arguments', '{"result":"137435,735842,South","result":"137435,735842,South"}')]:
            row = dict(self.row, tool_calls=[{**self.call, field: value}])
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                vt.backfill(self.root, row, self.expected, 'RC-123456')

    def test_fork_replays_exact_call_and_never_inherits_correction(self):
        calls = []
        slots = [dict(image_sha256='aa'), dict(image_sha256='bb')]
        readings = [{vt.vision.QUERIES: n * 2, vt.vision.CACHED: max(0, min(n - 1, 3)) * 2}
                    for i in range(5) for n in (i, i + 1)]

        def measure(port, body, answer, total, *, salt, phase):
            calls.append((salt, body['messages']))
            return dict(text=answer, cached=0 if phase == 'control' else 3968)

        with patch('sys.argv', ['prog', '--isolated-host', vt.socket.gethostname(), '--effort', 'low']), \
                patch.object(vt.vision, 'calibrate', return_value=(self.root, self.expected, slots)), \
                patch.object(vt.vision, 'image_slots', return_value=slots), \
                patch.object(vt.session, 'tokenize', return_value=[1] * vt.TOTAL), \
                patch.object(vt, 'stream', return_value=self.row) as opening, \
                patch.object(vt.session, 'snapshot', side_effect=readings), \
                patch.object(vt.vision, 'timings', return_value={}), \
                patch.object(vt, 'wait_until_cool', return_value=Gate()), \
                patch.object(vt.session, 'measure', side_effect=measure), redirect_stdout(io.StringIO()) as out:
            vt.main()
        self.assertEqual(len(out.getvalue().splitlines()), 5)
        self.assertEqual([salt for salt, _ in calls[:3]], [opening.call_args.args[1]['cache_salt']] * 3)
        self.assertNotEqual(calls[-1][0], calls[-2][0])
        self.assertNotEqual(calls[-1][1][0], calls[-2][1][0])
        self.assertEqual(calls[-1][1][1:], calls[-2][1][1:])
        self.assertIn('735843', calls[1][1][-1]['content'])
        self.assertNotIn('735843', json.dumps(calls[2][1][-1]))
        assistant, tool = calls[0][1][1:3]
        self.assertEqual(assistant['tool_calls'][0]['function']['arguments'], self.call['arguments'])
        self.assertEqual(assistant['tool_calls'][0]['id'], tool['tool_call_id'])
        self.assertEqual(tool['tool_call_id'], self.call['id'])
        self.assertEqual(self.root['messages'][0]['content'][0]['uuid'], 'screen')
