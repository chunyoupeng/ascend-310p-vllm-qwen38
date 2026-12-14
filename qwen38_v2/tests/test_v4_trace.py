"""Synthetic task timings only; run python3 -m unittest qwen38_v2.tests.test_v4_trace."""
import re
import tempfile
import unittest
from pathlib import Path

from qwen38_v2.scripts.v4_trace import Task, load, summary, supplemental


class TestTrace(unittest.TestCase):
    def read(self, text):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'sample.csv'
            path.write_text(text, encoding='utf-8-sig')
            return load(path)

    def test_torch_disjoint(self):
        # Epoch-scale timestamps; the order on disk isn't chronological.
        devices = self.read(
            'Step Id,Device_id,Name,Type,Accelerator Core,Start Time(us),Duration(us),Wait Time(us)\n'
            '1,0,A,QuantBatchMatmul,AIC,1812345678900000.003,1.000,1234\n'
            '1,1,A,AllGather,HCCL,1812345678900000.003,100,1234\n'
            '1,0,B,gdn_conv1d,AIV,1812345678900003.003,2,4321\n'
            '1,0,C,MatMul,AIC,1812345678900000.504,1,6789\n'
            '1,0,D,PagedAttention,AIC,1812345678900001.003,1,20\n'
        )
        self.assertEqual(devices['0'][0].start, 1812345678900000003)
        report = summary(devices['0'], 10)
        self.assertEqual(report['span_ms'], .005)
        self.assertEqual(report['disjoint_ms'], {
            'mm': .001, 'overlap': .000501, 'attention': .000499,
            'uncovered': .001, 'gdn': .002,
        })
        self.assertEqual(report['uncovered_between'], [dict(before='PagedAttention', after='gdn_conv1d', count=1, ms=.001)])
        self.assertEqual(summary(devices['1'], 1)['disjoint_ms'], {'communication': .1})

    def test_msprof(self):
        rows = self.read(
            'Op Name,OP Type,Task Type,Task Start Time(us),Task Duration(us)\n'
            'kernel,SplitFuseV2,AICORE,1.5\t,3.5\n'
            'kernel,zero,AICORE,0,0\n'
            'kernel,Memcpy,SDMA,5,2\n'
        )
        self.assertEqual(summary(rows['?'], 2)['disjoint_ms'], {'attention': .0035, 'copy': .002})

    def test_split_kv_candidate(self):
        rows = self.read(
            'Name,Type,Start Time(us),Duration(us)\n'
            'split_q8,split_q8,0,910\nmerge_q8,merge_q8,910,8\n'
        )
        self.assertEqual(summary(rows['?'], 2)['disjoint_ms'], {'attention': .918})

    def test_anchored_clip(self):
        tasks = [Task(i * 10000, i * 10000 + 5000, 'qk', 'attention') for i in range(6)]
        tasks.extend([Task(-4000, 3000, 'cast', 'other'), Task(38000, 50000, 'cast', 'other')])
        report = summary(tasks, 5, re.compile('qk'), period=2)
        self.assertEqual(report['step_ms'], [.02, .02])
        self.assertEqual(report['disjoint_ms'], {
            'attention': .0085, 'uncovered': .009, 'overlap': .0015, 'other': .001,
        })
        self.assertEqual(report['inclusive_ops'][0]['count'], 2)
        self.assertRaises(ValueError, summary, tasks, 2, re.compile('wrong_marker'))

    def test_dma_wait_and_trailing_gap(self):
        rows = self.read(
            'Device_id,Op Name,OP Type,Task Start Time(us),Task Duration(us)\n'
            '0,aclnnQuantMatmulWeightNz_SliceAiCore_Slice,Slice,1,3\n'
            '0,aclnnQuantMatmulWeightNz_SliceAiCore_Slice,Slice,10,2\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'task_time.csv'
            path.write_text(
                'Device_id,kernel_name,kernel_type,task_start(us),task_time(us)\n'
                '0,Slice,AI_CORE,1,3\n0,Slice,AI_CORE,10,2\n'
                '0,N/A,EVENT WAIT,2,6\n0,MemcopyAsync,other,4,1\n'
                '0,N/A,MEMCPY_ASYNC,5,1\n', encoding='utf8')
            extra = supplemental(path, rows)
            self.assertRaises(ValueError, supplemental, path, {'3': rows['0']})
        report = summary(rows['0'], 3, re.compile('Slice'), extra=extra['0'])
        self.assertEqual(report['disjoint_ms'], {'other': .003, 'uncovered': .006})
        self.assertEqual(report['uncovered_breakdown_ms'], {'dma': .002, 'wait_only': .002, 'unattributed': .002})

    def test_decode_sites_and_invalid_structure(self):
        marker = 'gdn_recurrent_decode_fp16_kernel'
        mm = 'QuantBatchMatmulV3'
        names = ([marker] * 48 + [mm, 'TransData', 'Add'] * 128 + [mm] * 140
                 + ['MatMulV2', 'dflash2_grouped_conv_finish_add_norm_310p_kernel'] * 10
                 + ['dflash2_sampling_topk_reject_310p_kernel', 'dflash2_selector_walk_310p_kernel', marker])
        tasks = [Task(2000*i, 2000*i + 1000, name, 'other') for i, name in enumerate(names)]
        report = summary(tasks, 3, decode=True)
        self.assertEqual(report['uncovered_at_inferred_ar_sites_ms'], {'target': .128, 'draft': .010})
        del tasks[-2]
        self.assertRaises(ValueError, summary, tasks, 3, decode=True)

    def test_reject_bad_or_aggregated_data(self):
        for text in ['Op Name,Count,Total Time(us)\nx,1,100\n',
                     'Name,Start Time(us),Duration(us)\nx,0,N/A\n',
                     'Name,Start Time(us),Duration(us)\nx,0,-1\n']:
            with self.assertRaises(ValueError):
                self.read(text)


if __name__ == '__main__':
    unittest.main()
