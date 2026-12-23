"""Opt-in text gateway: full prompt replay must not extend to untrusted inputs."""
import io
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


@unittest.skipUnless(os.environ.get('MUSE_S6_ROOT'), 'requires the clean S6 prototype')
class ReuseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            rel = 'muse_glimmer/bench/wave_gateway.py'
            path = Path(tmp) / rel
            path.parent.mkdir(parents=True)
            shutil.copyfile(Path(os.environ['MUSE_S6_ROOT']) / rel, path)
            for name in ('dynamic', 'vision', 'recv_ahead', 'stagger_ab', 'reuse_ids'):
                delta = Path(__file__).resolve().parent / 's6' / f'{name}.patch'
                subprocess.run(['git', 'apply', '--include=' + rel, str(delta)], cwd=tmp, timeout=5, check=True)
            mocks = {'muse_glimmer.csrc.wave_runtime': MagicMock(), 'muse_glimmer.csrc.wave_wire': MagicMock(),
                     'muse_glimmer.bench.bench_wave_20k': SimpleNamespace(MODEL='muse', prefix=None)}
            with patch.dict(sys.modules, mocks):
                cls.gateway = runpy.run_path(str(path), run_name='muse_glimmer.bench.wave_gateway')

    @patch.dict(os.environ, MUSE_WAVE_TAIL_ALIGNMENT='1')
    def test_replay_only_from_complete_tokenization(self):
        prepare = self.gateway['prepare']
        for n in (13849, 14000, 20000, 20080):
            ids = list(range(n))
            for effort in ('low', 'high'):
                body = dict(model='muse', messages=[dict(role='user', content='abc')], max_tokens=2048,
                            reasoning_effort=effort, chat_template_kwargs={'reasoning_effort': effort})

                def plan(payload, reuse=True):
                    resp = io.StringIO(json.dumps(dict(tokens=ids, count=n, max_model_len=150528)))
                    resp.status = 200
                    conn = MagicMock()
                    conn.getresponse.return_value = resp
                    with patch.dict(prepare.__globals__, HTTPConnection=lambda *a, **kw: conn):
                        return prepare(payload, (6912,) * 3, reuse_ids=reuse)

                control = dict(body)
                _, expected = plan(control, False)
                self.assertEqual(body, control)
                replay = dict(body)
                opts, helpers = plan(replay)
                self.assertEqual(replay.pop('kv_transfer_params'), {'prompt_token_ids': ids})
                self.assertEqual(replay, body)
                self.assertEqual((opts['wave_total'], helpers), (n, expected))
                for changes in [dict(echo=True), dict(tools=[]), dict(kv_transfer_params={'prompt_token_ids': [1]}),
                                dict(prompt_token_ids=[1]), dict(max_tokens=150528), dict(truncate_prompt_tokens=1000),
                                dict(chat_template_kwargs={'reasoning_effort': effort, 'enable_thinking': False}),
                                dict(messages=[dict(role='user', content=[])])]:
                    self.assertIsNone(plan(dict(body, **changes)))

    def test_reject_injected_fields_before_relay(self):
        for key in ('vllm_xargs', 'kv_transfer_params', 'prompt_token_ids'):
            data = json.dumps({key: {}}).encode()
            proxy = MagicMock(path='/v1/chat/completions', headers={'Content-Length': str(len(data))},
                              rfile=io.BytesIO(data))
            self.gateway['Gateway'].do_POST(proxy)
            proxy.send_error.assert_called_once_with(400)
            proxy.relay.assert_not_called()
