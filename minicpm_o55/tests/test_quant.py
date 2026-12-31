import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from minicpm_o55.infra import quantize_minicpm_o55_w8a8 as q


class QuantTest(unittest.TestCase):
    def test_guardrails(self):
        for k in ['linear_attn.in_proj_a', 'linear_attn.in_proj_b', 'linear_attn.in_proj_ba',
                  'mlp.gate', 'mlp.shared_expert_gate', 'self_attn.q_norm']:
            self.assertFalse(q.DENSE.fullmatch('model.layers.0.' + k + '.weight'))
        self.assertTrue(q.DENSE.fullmatch('model.layers.0.linear_attn.in_proj_qkv.weight'))
        with self.assertRaises(ValueError):
            q.fp32(torch.tensor([float('nan')], dtype=torch.bfloat16))
        with self.assertRaises(ValueError):
            q.fp32(torch.tensor([65536.], dtype=torch.bfloat16))
        with self.assertRaises(ValueError):
            list(q.split_experts('bad', 'down_proj', torch.empty(2, 3, 4), (2, 4, 3)))

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dest = Path(tmp) / 'original', Path(tmp) / 'out'
            src.mkdir()
            dest.mkdir()
            for name in ('generation_config.json', 'chat_template.jinja', 'tokenizer.json',
                         'tokenizer_config.json', 'special_tokens_map.json', 'tokenization_minicpmo_fast.py'):
                (src / name).touch()
            cfg = dict(text_model_type='qwen3_5_moe_text', mrope_mode='canvas', num_hidden_layers=1,
                       mtp_num_hidden_layers=1, num_experts=2, hidden_size=4, moe_intermediate_size=3)
            q.write_json(src / 'config.json', cfg)
            base = 'llm.model.layers.0.'
            experts = base + 'mlp.experts.'
            matrices = {experts + 'gate_up_proj': torch.arange(48).reshape(2, 6, 4),
                        experts + 'down_proj': torch.zeros(2, 4, 3)}
            for key in ['llm.model.norm.weight', 'llm.lm_head.weight', 'llm.model.embed_tokens.weight',
                        base + 'linear_attn.in_proj_b.weight', 'apm.fc.weight', 'tts.emb_text.weight']:
                matrices[key] = torch.ones(4, 4)
            fn = 'model-00001-of-00001.safetensors'
            save_file({k: v.bfloat16() for k, v in matrices.items()}, src / fn)
            q.write_json(src / q.INDEX, {'weight_map': dict.fromkeys(matrices, fn)})
            q.convert(src, dest, 1, dense=True)
            self.assertEqual(json.loads((dest / 'config.json').read_text())['mtp_num_hidden_layers'], 0)
            meta = json.loads((dest / 'quant_model_description.json').read_text())
            w = load_file(dest / fn)
            self.assertEqual(set(load_file(dest / 'omni' / fn)), {'apm.fc.weight', 'tts.emb_text.weight'})
            self.assertEqual(w['model.layers.0.linear_attn.in_proj_b.weight'].dtype, torch.float16)
            self.assertEqual(meta['lm_head.weight'], 'FLOAT')
            for i in range(2):
                for proj, source in [('gate', matrices[experts+'gate_up_proj'][i, :3]),
                                     ('up', matrices[experts+'gate_up_proj'][i, 3:]),
                                     ('down', matrices[experts+'down_proj'][i])]:
                    name = f'model.layers.0.mlp.experts.{i}.{proj}_proj.weight'
                    self.assertEqual(meta[name], q.QTYPE)
                    self.assertEqual(w[name].dtype, torch.int8)
                    self.assertTrue((w[name+'_offset'] == 0).all())
                    scale = w[name + '_scale'].numpy()
                    self.assertGreater(scale.min(), 0)
                    np.testing.assert_array_less(abs(w[name].numpy() * scale - source.numpy()), scale * .501 + np.zeros_like(source.numpy()) + 1e-6)


if __name__ == '__main__':
    unittest.main()
