"""Exercise S6's real stagger row slicing; no numerical-kernel or timing claims."""
from array import array
from contextlib import nullcontext
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch


@unittest.skipUnless(os.getenv('MUSE_S6_ROOT'), 'requires original S6 prototype')
class StaggerTail(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        src = Path(os.environ['MUSE_S6_ROOT']) / 'muse_glimmer'
        diff = Path(__file__).resolve().parent / 's6/stagger_tail.patch'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'muse_glimmer'
            for rel in ('scripts/launch_prod_muse.sh', 'csrc/prefill_pipeline.py'):
                (root / rel).parent.mkdir(parents=True)
                shutil.copyfile(src / rel, root / rel)
            subprocess.run(['patch', '-f', '-F', '0', '-p1', '-i', str(diff)], cwd=tmp,
                           check=True, timeout=5, stdout=subprocess.DEVNULL)
            subprocess.run(['bash', '-n', str(root / 'scripts/launch_prod_muse.sh')], check=True, timeout=5)
            cls.pipe = {}
            for enabled in (False, True):
                with patch.dict(os.environ, MUSE_STAGGER_TAIL=str(int(enabled))):
                    cls.pipe[enabled] = runpy.run_path(str(root / 'csrc/prefill_pipeline.py'))

    def test_gate_preserves_decode_and_narrow_mode(self):
        for rows in range(3071, 8194):
            md = NS(attn_state=NS(name='ChunkedPrefill'), num_actual_tokens=rows,
                    max_query_len=rows, actual_seq_lengths_q=[rows], seq_lens=[20080])
            old, new = (self.pipe[enabled]['eligible'] for enabled in (False, True))
            self.assertEqual(old(rows, md, wide=True), rows <= 8192 and not rows % 32)
            self.assertEqual(new(rows, md, wide=True), 3072 <= rows <= 8192)
            self.assertEqual(old(rows, md), new(rows, md))
            md.attn_state.name = 'SpecDecoding'
            self.assertFalse(new(rows, md, wide=True))

    def test_real_stagger_spans_no_padding(self):
        # One integer per row, with identity projections and reductions. Check
        # every row in the six actual collectives and both output tensors.
        runtime = NS(empty_like=lambda x: memoryview(array('i', [-1]) * len(x)),
                     npu=NS(current_stream=object, stream=lambda side: nullcontext(),
                            Event=lambda: NS(record=lambda main: None)))
        layer = NS(post_attention_layernorm=None, post_feedforward_layernorm=None,
                   pre_feedforward_layernorm=lambda x: x,
                   mlp=NS(gate_up_proj=lambda x: (x, None), act_fn=lambda x: x,
                          down_proj=NS(quant_method=NS(apply=lambda layer, x, bias: x))))
        for rows in (3073, 4095, 4097, 4633, 4656, 6768, 6937, 6960, 8191, 8192):
            x = memoryview(array('i', range(rows)))
            spans = []

            def reduce(dst, src):
                self.assertTrue(512 <= len(src) <= 4096)
                spans.append(src)
                dst[:] = src

            def add(norm, src, residual, out):
                self.assertEqual(src, residual)
                out[:] = src

            result, residual = self.pipe[True]['_schedule'](
                runtime, NS(wait_event=lambda event: None), reduce, layer, x, None, add,
                three=True, project=lambda span: x[span])
            self.assertEqual(len(spans), 6)
            for group in (spans[:3], spans[3:]):
                self.assertEqual([row for span in group for row in span], list(range(rows)))
            self.assertEqual(result, x)
            self.assertEqual(residual, x)
