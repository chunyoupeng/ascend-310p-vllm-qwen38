import csv
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from qwen38_v2.scripts import v8_prefill_trace as bench


MM = 'QuantBatchMatmulV3'
OUT = '48,10,16,32;48,320,16,32;5120;154'
GATE = '160,10,16,32;160,544,16,32;8704;154'
DOWN = '136,10,16,32;136,320,16,32;5120;154'


def task(at, op, length=1, shape=''):
    return bench.trace.Task(at * 1000, (at + length) * 1000, op, bench.trace.kind(op), shape)


class PrefillTrace(unittest.TestCase):
    def test_msprof_nz_wy_bmm_projections_and_gap_sites(self):
        ops = [(0, bench.WY, ''), (1, 'BatchMatMulV2', '36,64,128;36,64,128'),
               (2, 'gdn_solve_tril_diag16_fp16_kernel', ''), (3, bench.HO, ''),
               (4, 'BatchMatMulV2', ''), (5, MM, OUT), (6, 'TransData', '320,10,16,16'),
               (10, 'dense_add_rmsnorm_quant_fp16_kernel', ''), (11, MM, GATE),
               (12, 'TransData', ''), (13, 'dense_swiglu_quant_fp16_kernel', ''),
               (14, MM, DOWN), (15, 'TransData', ''), (21, 'Add', ''), (22, 'PagedAttention', '')]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'op_summary.csv'
            with path.open('w', encoding='utf-8-sig', newline='') as stream:
                w = csv.writer(stream)
                w.writerow(['Device_id', 'Op Name', 'OP Type', 'Task Start Time(us)',
                            'Task Duration(us)', 'Input Shapes'])
                for at, name, shape in reversed(ops):
                    w.writerow([0, 'misleading_MatMul', name, f'{1812345678900000+at}.003', 1, shape])
                w.writerow([1, 'other device', 'Memcpy', 123, 700, ''])
            out = io.StringIO()
            with patch('sys.argv', ['bench', str(path)]), redirect_stdout(out):
                bench.main()
        data = {d['device']: d for d in map(json.loads, out.getvalue().splitlines())}
        self.assertEqual(data['1']['capture']['span_ms'], .7)
        self.assertFalse(data['1']['windows'])
        row = data['0']['capture']
        self.assertEqual(row['wy'], 1)
        self.assertEqual(row['ho'], 1)
        self.assertTrue(data['0']['warnings'])
        self.assertEqual(row['inferred_ar'], {'w8_out': dict(sites=1, uncovered_ms=.003),
                                             'w8_down': dict(sites=1, uncovered_ms=.005)})
        self.assertEqual(row['disjoint_ms']['uncovered'], .008)
        self.assertEqual(row['by_kind']['gdn_wy']['count'], 2)
        for kind in ('gdn_bmm', 'gdn_ho', 'attention', 'mm', 'w8_gate_up', 'w8_down', 'w8_out'):
            self.assertEqual(row['by_kind'][kind]['count'], 1)
        self.assertEqual([p['rows'] for p in row['projections']], [154] * 3)

    def test_per_kind_union_and_exposed_gaps_are_not_inclusive_sums(self):
        tasks = [task(0, MM, 10, DOWN), task(10, 'TransData', 1), task(20, 'Add', 1),
                 task(3, 'PagedAttention', 6), task(4, 'PagedAttention', 6)]
        extra = [bench.trace.Task(11000, 20000, 'wait', 'event_wait'),
                 bench.trace.Task(11000, 15000, 'copy', 'dma')]
        row = bench.report(tasks, extra=extra)['capture']
        self.assertEqual(row['by_kind']['attention'], dict(count=2, sum_ms=.012, union_ms=.007))
        self.assertEqual(row['kernel_sum_ms'], .024)
        self.assertEqual(row['kernel_union_ms'], .012)
        self.assertEqual(row['disjoint_ms']['overlap'], .007)
        self.assertAlmostEqual(sum(row['disjoint_ms'].values()), row['span_ms'])
        self.assertEqual(row['uncovered_breakdown_ms'], dict(dma=.004, wait_only=.005))
        # Unrelated interleaved kernels interrupt the inferred AR sequence.
        self.assertFalse(row['inferred_ar'])

    def test_wy_boundaries_cover_prefix_crossing_kernels_gaps_and_open_tail(self):
        tasks = [task(0, 'Add'), task(4895, 'Cast', 10)]
        for i in range(96):
            tasks.extend([task(100 + i * 100, bench.WY, 4), task(110 + i * 100, bench.HO, 4)])
        data = bench.report(tasks)
        self.assertFalse(data['warnings'])
        windows = data['windows']
        self.assertEqual([w['window'] for w in windows], ['leading', 'wy48', 'open_tail'])
        self.assertEqual([w['wy'] for w in windows], [0, 48, 48])
        self.assertEqual([w['span_ms'] for w in windows], [.1, 4.8, 4.714])
        self.assertEqual(windows[0]['disjoint_ms']['uncovered'], .099)
        for key in ('span_ms', 'kernel_union_ms', 'kernel_sum_ms'):
            self.assertAlmostEqual(sum(w[key] for w in windows), data['capture'][key])
        self.assertEqual(windows[-1]['disjoint_ms']['overlap'], .004)

    def test_nd_nz_unknown_shapes_and_mixed_tail(self):
        self.assertEqual(bench.projection('4096,5120;8704,5120;8704;4096'), ('gate_up', 4096))
        self.assertEqual(bench.projection('8192,5120;160,256,16,32'), ('qkvz', 8192))
        self.assertEqual(bench.projection('48,10,16,32;48,320,16,32'), ('out', None))
        data = bench.report([task(0, MM, 1, '8192,1536;160,320,16,32'), task(3, 'Add'),
                             task(4, 'gdn_recurrent_decode_fp16_kernel')])
        self.assertEqual(data['capture']['by_kind']['w8_unknown']['count'], 1)
        self.assertFalse(data['capture']['inferred_ar'])
        self.assertTrue(any('decode' in w for w in data['warnings']))
