"""No NPU: compare the pinned image parser with its empty-header shortcut."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
from statistics import median
import sys
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

from tokenizers import Tokenizer

from .session_header import _patch, TOKENIZER_SHA256


def main():
    path = Path('/models/muse/tokenizer.json')
    assert sha256(path.read_bytes()).hexdigest() == TOKENIZER_SHA256
    tokenizer = Tokenizer.from_file(str(path))
    parser_file = Path('/vllm-workspace/vllm/vllm/reasoning/muse_reasoning_parser.py')
    lengths = []

    def decode(ids):
        lengths.append(len(ids))
        return tokenizer.decode(list(ids), skip_special_tokens=False)

    class Base:
        def __init__(self, backend):
            self.model_tokenizer = backend
            self.vocab = tokenizer.get_vocab()

    # Stub only the heavyweight external type imports and base initializer.
    modules = {'vllm.entrypoints.generate.base.protocol': SimpleNamespace(DeltaMessage=dict),
               'vllm.entrypoints.openai.chat_completion.protocol': SimpleNamespace(ChatCompletionRequest=dict),
               'vllm.entrypoints.openai.responses.protocol': SimpleNamespace(ResponsesRequest=dict),
               'vllm.reasoning.abs_reasoning_parsers': SimpleNamespace(ReasoningParser=Base)}
    with patch.dict(sys.modules, modules):
        sys.modules['vllm.reasoning.muse_reasoning_parser'] = SimpleNamespace(**runpy.run_path(str(parser_file)))
        module = SimpleNamespace(**runpy.run_path('/overlay/muse_glimmer_reasoning_parser.py'))
    parser = module.MuseGlimmerReasoningParser(SimpleNamespace(decode=decode))
    original = parser.is_reasoning_end
    _patch(module)
    print(json.dumps(dict(parser_sha256=sha256(parser_file.read_bytes()).hexdigest(), cpu_only=True)))
    header = '<|start|>assistant'
    tool = ' to=lookup_order<|message|><atem:function_calls><atem:invoke name="lookup_order">'
    thought = ' to=self<|message|><atem:invoke name="lookup_order">'
    answer = ' to=user<|message|>已签收。'
    history = '<|start|>user<|message|>原问题<|eot|>' + header + tool + '<|eom|><|start|>tool lookup_order<|message|>RX-825614<|eot|>'
    cases = dict(opening=(header, False, True), history=(history + header, False, True),
                 fork=(history + '<|start|>user<|message|>更正乙站<|eot|>' + header, False, True),
                 thinking=(header + thought, False, False), user=(header + answer, False, False),
                 tool=(header + tool, True, False), fragmented=(header + ' to=lookup_<|mess', False, False),
                 after_thinking=(header + thought + '<|eom|>' + header + tool, True, False))
    for name, (suffix, expected, fast) in cases.items():
        ids = tokenizer.encode('<|start|>system<|message|>历史工具示例' + tool + '<|eot|>' + suffix,
                               add_special_tokens=False).ids
        ids = [tokenizer.token_to_id('a')] * (13849 - len(ids)) + ids
        times = []
        for i in range(4):
            start = perf_counter_ns()
            normal = original(ids)
            full = (perf_counter_ns() - start) / 1000
            lengths.clear()
            start = perf_counter_ns()
            candidate = parser.is_reasoning_end(ids)
            short = (perf_counter_ns() - start) / 1000
            assert normal == candidate == expected and max(lengths) == (2 if fast else len(ids)), name
            if i:
                times.append((full, short))
        print(json.dumps(dict(case=name, ids=len(ids), result=normal, decode_lengths=lengths, pairs_us=times,
                              median_us=[median(t) for t in zip(*times)])), flush=True)


if __name__ == '__main__':
    main()
