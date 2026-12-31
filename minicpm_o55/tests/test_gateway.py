"""Gateway contract checks; run with the base image's FastAPI + HTTPX."""
import json
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import httpx
import torch
from fastapi.testclient import TestClient

from minicpm_o55.scripts import gateway as g


class TestGateway(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(g.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

        def server(req):
            data = json.loads(req.content) if req.content else {}
            if req.url.path == '/v1/chat/completions':
                self.assertNotIn('request_id', data)
                if data.get('stream'):
                    return httpx.Response(200, content=b'data: [DONE]\n\n', headers={'content-type': 'text/event-stream'})
                return httpx.Response(200, json={'choices': [{'message': {'role': 'assistant', 'content': 'Hello'}}]})
            return httpx.Response(200, json={'data': [{'id': g.MODEL}]})
        g.app.state.client = httpx.AsyncClient(transport=httpx.MockTransport(server), base_url='http://backend')

    def test_proxy(self):
        self.assertEqual(self.client.get('/v1/models').json()['data'][0]['id'], g.MODEL)
        res = self.client.post('/v1/chat/completions', json={'stream': True, 'request_id': 'untrusted'})
        self.assertEqual(res.content, b'data: [DONE]\n\n')
        self.assertEqual(self.client.post('/v1/chat/completions', json={'prompt_logprobs': 1}).status_code, 400)
        self.assertEqual(self.client.post('/v1/chat/completions', json={'echo': True}).status_code, 400)

    def test_media(self):
        with patch.object(g, 'frontend') as f, patch.object(g, 'infer') as infer:
            f.return_value.prepare.return_value = NS()
            infer.return_value = ({'choices': [{'text': 'red'}]}, None)
            body = {'messages': [{'role': 'user', 'content': [{'type': 'image_url'}]}]}
            res = self.client.post('/v1/chat/completions', json=body)
            self.assertEqual(res.json()['choices'][0]['message']['content'], 'red')
            self.assertEqual(self.client.post('/v1/chat/completions', json=dict(body, stream=True)).status_code, 400)

    def test_speech(self):
        with patch.object(g, 'frontend') as f, patch.object(g, 'infer') as infer, patch.object(g, 'synthesize') as synth:
            prompt = NS(token_ids=[100, 2, 3, 101])
            f.return_value.prepare_speech.return_value = (prompt, 1, 3)
            hidden = torch.ones(2, 2048)
            infer.return_value = ({}, hidden)
            synth.return_value = b'RIFF...'
            res = self.client.post('/v1/audio/speech', json={'input': 'hello'})
            self.assertEqual(res.content, b'RIFF...')
            synth.assert_called_once_with([2, 3], hidden, 'en', 'wav')


if __name__ == '__main__':
    unittest.main()
