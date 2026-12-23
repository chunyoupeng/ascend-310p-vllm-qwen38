# SPDX-License-Identifier: Apache-2.0
import pytest

from muse_glimmer.bench import probe_long_vision as gate


@pytest.mark.parametrize('fault', [None, 'ocr', 'needle', 'cache', 'preempt', 'no_draft', 'short', 'cut', 'no_accept', 'width', 'partial'])
def test_gate_requires_both_modalities_and_active_draft(monkeypatch, fault):
    b = gate.bench
    monkeypatch.setattr(b, 'check_npu_temperatures', lambda: [])
    monkeypatch.setattr(b, 'make_gui_ocr_screenshot_png', lambda err_code: (b'png', {'err_code': err_code}))
    monkeypatch.setattr(b, 'build_salted_prompt', lambda *args: 'long document')
    counters = {
        'vllm:spec_decode_num_drafts_total': 0 if fault == 'no_draft' else 5,
        'vllm:spec_decode_num_draft_tokens_total': 35,
        'vllm:spec_decode_num_accepted_tokens_total': 0 if fault == 'no_accept' else 10,
        'vllm:prefix_cache_hits_total': 0,
        'vllm:num_preemptions_total': int(fault == 'preempt'),
    }
    metrics = iter([dict.fromkeys(counters, 0), counters])
    monkeypatch.setattr(b, 'get_spec_metrics', lambda url: next(metrics))

    def chat(url, model, messages, **kwargs):
        parts = messages[0]['content']
        assert '380679' in parts[0]['text'] and 'long document' in parts[0]['text']
        assert parts[1]['type'] == 'image_url' and '1857' not in str(parts)
        assert kwargs['extra_body']['cache_salt']
        return dict(content={'needle': '1857', 'ocr': '380679'}.get(fault, '380679 1857'),
                    completion_tokens=50 if fault == 'partial' else 16, prompt_tokens=1000 if fault == 'short' else 201300,
                    finish_reason='length' if fault == 'cut' else 'stop', framing_leaks=[],
                    cached_tokens=int(fault == 'cache'), ttft_first_content_s=3,
                    ttft_first_token_s=2, total_s=4)

    monkeypatch.setattr(b, 'stream_chat', chat)
    assert gate.probe(200000, 123, 16 if fault == 'width' else 8)['passed'] is (fault is None)


def test_exact_mixed_budget(monkeypatch):
    def tokenize(url, path, body):
        assert path == '/tokenize' and body['chat_template_kwargs']['reasoning_effort'] == 'low'
        parts = body['messages'][0]['content']
        assert parts[1]['type'] == 'image_url'
        return dict(count=149821 + parts[0]['text'].count(' data'), max_model_len=150528)

    monkeypatch.setattr(gate.bench, 'post_json', tokenize)
    content = [{'text': 'needle\n'}, {'type': 'image_url'}]
    gate._calibrate_total(content, 150080)
    assert content[0]['text'] == 'needle' + ' data' * 259 + '\n'
    with pytest.raises(ValueError, match='generation budget'):
        gate._calibrate_total(content, 150422)
    with pytest.raises(ValueError, match='smaller text'):
        gate._calibrate_total(content, 150000)


@pytest.mark.parametrize('completion', [256, 120])
def test_followup_reuses_salt_but_measures_actual_cached_tokens(monkeypatch, completion):
    b = gate.bench
    counters = {
        'vllm:spec_decode_num_drafts_total': 85,
        'vllm:spec_decode_num_draft_tokens_total': 595,
        'vllm:spec_decode_num_accepted_tokens_total': 170,
        'vllm:num_preemptions_total': 0,
    }
    metrics = iter([dict.fromkeys(counters, 0), counters])
    monkeypatch.setattr(b, 'get_spec_metrics', lambda url: next(metrics))

    def chat(url, model, messages, **kwargs):
        assert kwargs['extra_body']['cache_salt'] == 'same-prefix'
        assert kwargs['ignore_eos'] and kwargs['max_tokens'] == 256
        assert 'ring buffer' in messages[0]['content'][-1]['text']
        return dict(completion_tokens=completion, prompt_tokens=201300,
                    framing_leaks=[], cached_tokens=0, decode_s=10, decode_tok_s=25.5,
                    ttft_first_content_s=390, ttft_first_token_s=388, total_s=398)

    monkeypatch.setattr(b, 'stream_chat', chat)
    result = gate._decode([{'type': 'text'}], 'same-prefix', 31, 8, 256)
    assert result['passed'] is (completion == 256)
    assert result['cached'] == 0
