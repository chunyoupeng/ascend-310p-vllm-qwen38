import csv
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from qwen38_v2.scripts import v10_prefill_cycles as cycles
from qwen38_v2.tests.test_v8_prefill_trace import MM, task


WY, HO = cycles.pre.WY, cycles.pre.HO


def sample():
    tasks = [task(0, 'Cast', 5)]
    for i in range(528):
        at = 1000 * (i+1)
        tasks.extend([task(at, WY, 10), task(at+20, HO, 10)])
        if i < 480 and i % 6 == 0:
            rows = 2048 if i < 384 else 1792
            tasks.extend(task(at+100+10*j, MM, 5, f'{rows},5120;160,544,16,32;8704;{rows}')
                         for j in range(8))
    tasks.extend(task(528100+10*j, MM, 5, '160,2,16,32;160,544,16,32;8704;32') for j in range(64))
    return tasks


class Cycles(unittest.TestCase):
    def test_six_wy_coverage_boundary_and_dma_overlap(self):
        raw = sample() + [task(90998, 'Slice', 4), task(91100, 'ViewCopy'), task(91010, 'ConcatD')]
        aux = [cycles.pre.trace.Task(t*1000, e*1000, 'copy', 'dma')
               for t, e in ((1013, 1023), (1005, 1018))]
        data = cycles.report(raw[::-1], aux, cycles=True)
        self.assertTrue(data['layout_verified'])
        self.assertEqual(data['tail_gate_up_32'], 64)
        total = data['interior75']
        self.assertEqual(total['span_ms'], 450)
        self.assertEqual(total['by_kind']['w8_gate_up']['count'], 600)
        self.assertEqual(total['by_kind']['slice']['union_ms'], .002)
        self.assertNotIn('concat', total['by_kind'])
        self.assertEqual(total['dma_union_ms'], .018)
        self.assertEqual(total['dma_overlap_ms'], .008)
        self.assertEqual(total['dma_exposed_ms'], .01)
        self.assertAlmostEqual(total['kernel_union_ms'] + total['uncovered_ms'], total['span_ms'])
        span = data['leading']['span_ms'] + total['span_ms'] + data['tail']['span_ms']
        for row in data['blocks']:
            self.assertEqual(len(row['cycles']), 15)
            self.assertEqual(row['interior']['span_ms'], 90)
            span += row['transition']['span_ms']
        self.assertAlmostEqual(span, data['capture_span_ms'])
        self.assertEqual(data['blocks'][0]['transition']['by_kind']['concat']['count'], 1)

    def test_refuse_incomplete_duplicate_or_out_of_order_markers(self):
        raw = sample()
        for invalid in (raw[:-65], raw + [task(600000, WY), task(600002, HO)],
                        [task(2200, HO)] + raw[:2] + raw[3:]):
            with self.assertRaisesRegex(ValueError, '528 ordered'):
                cycles.report(invalid)
        with self.assertRaisesRegex(ValueError, 'P2 gate_up'):
            cycles.report(raw + [task(1050, MM, 5, '4096,5120;5120,8704')])
        # Same total number and shape but a projection shifted to the next cycle.
        shifted = raw[:3] + [task(7800, MM, 5, raw[3].shape)] + raw[4:]
        self.assertFalse(cycles.report(shifted)['layout_verified'])

    def test_cli_signed_delta_and_tail_guard(self):
        with TemporaryDirectory() as tmp:
            old, new = (Path(tmp) / name for name in ('old.csv', 'new.csv'))
            def save(path, tasks):
                with path.open('w', newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['Device_id', 'OP Type', 'Task Start Time(us)', 'Task Duration(us)', 'Input Shapes'])
                    for t in tasks:
                        writer.writerow([0, t.op, t.start/1000, (t.end-t.start)/1000, t.shape])
            save(old, sample() + [task(1300, 'TransData', 2)])
            save(new, sample() + [task(1300, 'ConcatD', 4)])
            out = io.StringIO()
            with patch('sys.argv', ['trace', str(new), '--baseline', str(old), '--top', '0']):
                with redirect_stdout(out):
                    cycles.main()
                data = json.loads(out.getvalue())
                self.assertNotIn('dma_union_ms', data['interior75'])
                self.assertEqual(data['delta_capture_ms'], 0)
                self.assertEqual(data['delta75']['by_kind']['transdata']['sum_ms'], -.002)
                self.assertEqual(data['delta75']['by_kind']['concat']['sum_ms'], .004)
                self.assertEqual(data['blocks'][0]['delta']['uncovered_ms'], -.002)
                save(new, sample()[:-1])
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    cycles.main()
