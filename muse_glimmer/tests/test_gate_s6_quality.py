# SPDX-License-Identifier: Apache-2.0
"""CPU-only gate tests; exercise the real SSE and combined OCR probe offline."""

import contextlib
import io
import json
import re
import unittest
from unittest.mock import patch

from muse_glimmer.bench import gate_s6_quality as gate


SECRET = 'PRIVATE_REASONING_MARKER'


def call_response(**overrides):
    call = dict(id='call_23', type='function', function={
        'name': 'lookup_parcel', 'arguments': '{"parcel_id":"BX-714"}'})
    call.update(overrides)
    msg = dict(content=None, role='assistant', reasoning=SECRET, tool_calls=[call])
    return dict(choices=[dict(finish_reason='tool_calls', message=msg)])


def result(**changes):
    reply = dict(finish_reason='stop', content='OK', reasoning=SECRET, tool_calls=[],
                 completion_tokens=16, ttft_first_content_s=3, prompt_tokens=20160,
                 prefix_cache_hits_delta=0, preemptions_delta=0, cached_tokens=0)
    return dict(reply, **changes)


class TestQuality(unittest.TestCase):
    def test_whole_gate(self):
        requests = []
        answers = []
        counters = {'vllm:prefix_cache_hits_total': 0, 'vllm:num_preemptions_total': 0,
                    'vllm:spec_decode_num_drafts_total': 5,
                    'vllm:spec_decode_num_draft_tokens_total': 35,
                    'vllm:spec_decode_num_accepted_tokens_total': 10}
        start = dict.fromkeys(counters, 0)

        def document(url, model, length, seed, needles):
            self.assertEqual(length, 20000)
            self.assertEqual([pos for pos, _ in needles], [0.08, 0.5, 0.92])
            return '\n'.join(fact for _, fact in needles)

        def screenshot(err_code):
            answers.append(err_code)
            return b'png', {'err_code': err_code}

        def http_post(url, path, body, timeout):
            requests.append(body)
            self.assertEqual((url, path), ('http://127.0.0.1:18004', '/v1/chat/completions'))
            self.assertEqual(body['model'], 'Muse-Glimmer-1.5-30B')
            self.assertEqual((body['temperature'], body['top_p'], body['top_k']), (0.6, 0.95, 20))
            self.assertEqual(body['chat_template_kwargs'], {'reasoning_effort': 'low'})
            messages = body['messages']
            step = len(requests)
            prompt = 80
            if step == 1:
                text = '书架上还剩28本书。'
            elif step == 2:
                text = '```python\ndef square(n):\n    return n ** 2\n```'
            elif step == 3:
                self.assertFalse(body['stream'])
                self.assertEqual(body['tool_choice'], 'auto')
                return io.BytesIO(json.dumps(call_response()).encode())
            elif step == 4:
                self.assertEqual(messages[-2]['tool_calls'][0]['id'], 'call_23')
                self.assertEqual(messages[-1]['role'], 'tool')
                self.assertEqual(messages[-1]['tool_call_id'], 'call_23')
                self.assertNotIn(SECRET, str(messages))
                text = json.loads(messages[-1]['content'])['pickup_code']
            elif step == 5:
                text = '已记录。'
            elif step == 6:
                self.assertEqual(messages[1], {'role': 'assistant', 'content': '已记录。'})
                text = ' '.join(re.search(r'\d{6}', m['content'])[0] for m in (messages[-1], messages[0]))
            elif step == 7:
                self.assertTrue(body['cache_salt'])
                prompt = 20160
                text = ' '.join(re.findall(r'\d{6}', messages[0]['content']))
            elif step == 8:
                self.assertEqual(messages[0]['content'][0]['type'], 'image_url')
                text = '91 24'
            else:
                prompt = 2415
                parts = messages[0]['content']
                self.assertEqual(parts[1]['type'], 'image_url')
                text = re.search(r'\d{6}', parts[0]['text'])[0] + ' ' + answers[0]
            frames = [{'choices': [{'delta': {'reasoning': SECRET}}]},
                      {'choices': [{'delta': {'content': text}, 'finish_reason': 'stop'}]},
                      {'usage': {'prompt_tokens': prompt, 'completion_tokens': 16}}]
            data = ''.join('data: ' + json.dumps(item) + '\n\n' for item in frames)
            return io.BytesIO((data + 'data: [DONE]\n\n').encode())

        out = io.StringIO()
        with (patch.object(gate.bench, 'http_post', side_effect=http_post),
              patch.object(gate.bench, 'get_spec_metrics', side_effect=[start, start, start, counters]),
              patch.object(gate.bench, 'build_salted_prompt', side_effect=document),
              patch.object(gate.bench, 'check_npu_temperatures', return_value=[]),
              patch.object(gate.bench, 'make_gui_ocr_screenshot_png', side_effect=screenshot),
              patch.object(gate.bench, 'make_chart_png', return_value=(b'chart', {'max_value': '91', 'min_value': '24'})),
              contextlib.redirect_stdout(out)):
            status = gate.main(['--seed', '123'])
        self.assertEqual(status, 0, out.getvalue())
        self.assertEqual(len(requests), 9)
        self.assertNotIn(SECRET, out.getvalue())
        self.assertEqual(json.loads(out.getvalue()), {'passed': True, 'checks': 7, 'failures': {}, 'seed': 123})

    def test_rejects_leak_bad_text_and_incomplete(self):
        bad = [{'content': val} for val in ('', ' ', 'bad\ufffd', '坏\x00', '锟斤拷', '<think>hi',
                                            '<|user|>', 'to=self', '</atem:invoke>', 'abc' * 40)]
        bad += [dict(reasoning='<|eom|>'), dict(tool_calls=[{}]), dict(finish_reason='length'),
                dict(finish_reason=None), dict(completion_tokens=0), dict(ttft_first_content_s=None)]
        for change in bad:
            with self.subTest(change=change), patch.object(gate.bench, 'stream_chat', return_value=result(**change)):
                with self.assertRaises(gate.Failure):
                    gate.chat([], 2)

    def test_tool_rejects_invalid_before_backfill(self):
        bad = [call_response(id=''), call_response(type='custom'), call_response(function={
            'name': 'other', 'arguments': '{"parcel_id":"BX-714"}'})]
        for args in ('not json', '{}', '{"parcel_id":1}', '{"parcel_id":"BX-719"}',
                     '{"extra":1,"parcel_id":"BX-714"}', '{"parcel_id":"X","parcel_id":"BX-714"}'):
            bad.append(call_response(function={'name': 'lookup_parcel', 'arguments': args}))
        for change in ('length', 'stop'):
            response = call_response()
            response['choices'][0]['finish_reason'] = change
            bad.append(response)
        duplicate = call_response()
        duplicate['choices'][0]['message']['tool_calls'] *= 2
        bad.append(duplicate)
        for response in bad:
            with (self.subTest(response=response), patch.object(gate.bench, 'post_json', return_value=response),
                  patch.object(gate.bench, 'stream_chat') as backfill):
                with self.assertRaises((gate.Failure, ValueError)):
                    gate.tool(1)
                backfill.assert_not_called()

    def test_bad_facts_code_and_followups(self):
        for case, answers in [(gate.coding, ['def square(n): return n+1']),
                              (gate.coding, ['def square(n): return n*n\nprint(1)']),
                              (gate.chinese, ['书架上还剩29本书。']),
                              (gate.multiturn, ['已记录', '123456 654321']), (gate.tool, ['111111'])]:
            with (self.subTest(case=case), patch.object(gate.bench, 'post_json', return_value=call_response()),
                  patch.object(gate, 'chat', side_effect=answers)):
                with self.assertRaises(gate.Failure):
                    case(1)

    def test_cold_checks_and_vision_failure(self):
        for change in [dict(prompt_tokens=12000), dict(prefix_cache_hits_delta=None),
                       dict(preemptions_delta=1), dict(cached_tokens=128)]:
            with self.subTest(change=change), patch.object(gate.bench, 'stream_chat', return_value=result(**change)):
                with self.assertRaises(gate.Failure):
                    gate.chat([], 2, cold=True)
        with patch.object(gate.vision, 'probe', return_value={'passed': False}), self.assertRaises(gate.Failure):
            gate.ocr(1)

    def test_exit_is_nonzero_without_exception_text(self):
        out = io.StringIO()
        with (patch.object(gate.bench, 'build_salted_prompt', return_value='doc'),
              patch.object(gate.bench, 'make_chart_png', return_value=(b'png', {})),
              patch.object(gate.vision, 'probe', side_effect=RuntimeError(SECRET)),
              patch.object(gate.bench, 'post_json', side_effect=ValueError(SECRET)),
              patch.object(gate.bench, 'stream_chat', side_effect=SyntaxError(SECRET)),
              contextlib.redirect_stdout(out)):
            self.assertEqual(gate.main([]), 1)
        self.assertNotIn(SECRET, out.getvalue())
        self.assertEqual(len(json.loads(out.getvalue())['failures']), 7)


if __name__ == '__main__':
    unittest.main()
