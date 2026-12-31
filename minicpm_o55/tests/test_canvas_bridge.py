import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from minicpm_o55.patches import canvas_bridge as bridge


class FakeModel(torch.nn.Module):
    def embed_input_ids(self, ids):
        return ids.half()[:, None].expand(-1, 2048).clone()

    def forward(self, inputs_embeds=None, **kwargs):
        return inputs_embeds * 2


class BridgeTest(unittest.TestCase):
    def test_mixed_batch_and_capture(self):
        class State:
            def add_request(self, idx, req):
                pass

            def remove_request(self, req_id):
                pass

            def prepare_inputs(self, batch, states):
                return {'positions': 'canvas'}

        bridge.patch_state(State, rank=0)
        state = State()
        state.model = FakeModel()
        state.rope_state = NS(prefill_delta=NS(np=[0, 0]), prefill_positions=Mock())
        prompt = NS(token_ids=[1, 2, 3, 4], embeddings=torch.arange(10, 14).half()[:, None].repeat(1, 2048),
                    position_ids=torch.tensor([[0, 1, 1, 2], [0, 2, 1, 2], [0, 1, 2, 2]]), rope_delta=-1)
        with tempfile.TemporaryDirectory() as tmp, patch.object(bridge, 'ROOT', Path(tmp)):
            with bridge.publish(prompt, (1, 4)) as path:
                rid = 'cmpl-' + bridge.request_id(path) + '-0-abc12345'
                state.add_request(1, NS(req_id=rid, prompt_token_ids=prompt.token_ids,
                                        prefill_token_ids=prompt.token_ids))
                self.assertEqual(state.rope_state.prefill_delta.np[1], -1)
                state.rope_state.prefill_positions.stage_write.assert_any_call(4, 0, [0, 2, 1, 2])
                states = NS(index_to_req_id={0: 'text', 1: rid}, num_computed_tokens_np=[0, 0])
                batch = NS(input_ids=torch.tensor([7, 1, 2]), idx_mapping_np=[0, 1],
                           query_start_loc_np=[0, 1, 3])
                with self.assertRaises(RuntimeError):
                    bridge.read_result(path, tp=1)
                for offset in (0, 2):
                    states.num_computed_tokens_np[1] = offset
                    inputs = state.prepare_inputs(batch, states)
                    self.assertIsNone(inputs['input_ids'])
                    self.assertEqual(inputs['inputs_embeds'][:, 0].tolist(), [7, 10 + offset, 11 + offset])
                    state.model(**inputs)
                hidden = bridge.read_result(path, (1, 4), tp=1)
                self.assertEqual(hidden[:, 0].tolist(), [22, 24, 26])
                states.num_computed_tokens_np[1] = 4
                self.assertEqual(state.prepare_inputs(batch, states), {'positions': 'canvas'})
                state.remove_request(rid)
                self.assertEqual(state._o55_media, {})
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_canvas_verifier_keeps_mrope_only_for_canvas(self):
        import os
        import runpy
        from unittest.mock import patch
        from qwen38_v2.patches import register_qwen38_27b_310p

        # Test the exact lazy hook without importing vLLM or initializing the NPU.
        with patch.object(register_qwen38_27b_310p, 'on_module_imported'), patch.dict(
            os.environ, {'O55_WORKER_PATCHES': '1', 'O55_STAGE2': '', 'O55_CANVAS_310P': '0'}
        ):
            hooks = runpy.run_path(str(Path(bridge.__file__).with_name('sitecustomize.py')))
        text = type('Text', (), {'verify_and_update_config': staticmethod(lambda cfg: 'strip')})
        mm = type('MM', (), {'verify_and_update_config': staticmethod(lambda cfg: 'retain')})
        hooks['preserve_canvas'](NS(Qwen3_5ForCausalLMConfig=text, Qwen3_5ForConditionalGenerationConfig=mm))
        config = NS(model_config=NS(hf_text_config=NS(mrope_mode='canvas')))
        self.assertEqual(text.verify_and_update_config(config), 'retain')
        config.model_config.hf_text_config.mrope_mode = 'disabled'
        self.assertEqual(text.verify_and_update_config(config), 'strip')

    def test_non_media_ignored(self):
        self.assertIsNone(bridge._load(NS(req_id='cmpl-../../x-0')))
        self.assertIsNone(bridge._load(NS(req_id='chatcmpl-' + '0'*32)))


if __name__ == '__main__':
    unittest.main()
