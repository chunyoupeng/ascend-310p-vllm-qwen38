"""Offline synthetic samples. Run: python3 -m unittest qwen38_v2.tests.test_profile_27b_breakdown"""

import io
import unittest
from contextlib import redirect_stdout

from qwen38_v2.scripts.profile_27b_breakdown import parse_server_logs, print_report, spec_delta


TIMER = (
    "[QWEN38_STEP_TIMER ASYNC rank=0 n=20 tok=8] wall=80.00ms | exec=10.00ms | "
    "sample_tok=69.00ms (sample=0.00 post=0.90 propose=7.50) | eng_gap=0.80ms"
)
AR = (
    "[shm_hccl_v7 stats rank=0] AR calls=2000 avg_B=81920 | "
    "d2h=25.0us wait=2.0us red=10.0us h2d=23.0us tot=60.0us"
)


def counters(engine, drafts, pos0, pos1):
    labels = f'engine="{engine}",model_name="private"'
    return (
        f'vllm:spec_decode_num_drafts_total{{{labels}}} {drafts:.1e}\n'
        f'vllm:spec_decode_num_draft_tokens_total{{{labels}}} {2*drafts}\n'
        f'vllm:spec_decode_num_accepted_tokens_total{{{labels}}} {pos0+pos1}\n'
        f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{{labels},position="0"}} {pos0}\n'
        f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{position="1",{labels}}} {pos1}\n'
        f'vllm:spec_decode_num_accepted_tokens_created{{{labels}}} 1.23456e9\n'
    )


def report(logs, metrics=None):
    stream = io.StringIO()
    with redirect_stdout(stream):
        print_report(parse_server_logs(logs), metrics)
    return stream.getvalue()


class ProfileTests(unittest.TestCase):
    def test_host_windows(self):
        out = report(iter([
            'private prefix ' + TIMER,
            TIMER.replace('n=20', 'n=10').replace('80.00', '110.00'),
            TIMER.replace('ASYNC', 'SYNC').replace('80.00', '120.00'),
        ]))
        self.assertIn('ASYNC rank=0 last_tok=8 windows=2 samples=30', out)
        self.assertIn('mean=90.00 window_median=95.00', out)
        self.assertIn('mean=120.00', out)
        self.assertIn('sample_tok (incl.)', out)
        self.assertIn('mean=7.50', out)
        self.assertIn('bypass', out)
        self.assertNotIn('private', out)

    def test_actual_v23_events_and_historic_format(self):
        out = report(
            '[PROF step=40 ntok=8 cg=CUDAGraphMode.FULL] wall=90.0ms | NPU=89.0ms '
            '(prep=2.0 fwd=65.0 lm=3.0 samp=4.0 drft=11.0) | host_exec=7.0 host_st=82.0\n'
            '[PROF_DECODE] n=20 ntok=8 cg=FULL wall=66.4ms | fwd=46.1ms samp=2.3ms drft=11.2ms'
        )
        self.assertIn('NPU_EVENTS', out)
        self.assertIn('mean=89.00', out)
        self.assertIn('PROF_DECODE rank=0 ntok=8 windows=1 samples=20', out)

    def test_tp_latest_cumulative_per_rank(self):
        out = report([AR, AR.replace('rank=0', 'rank=1'), AR.replace('2000', '4000').replace('60.0', '55.0')])
        self.assertNotIn('rank=0 calls=2000', out)
        self.assertIn('rank=0 calls=4000', out)
        self.assertIn('tot=55.0', out)
        self.assertIn('rank=1 calls=2000', out)

    def test_acceptance_uses_tokens_not_mean_of_rates(self):
        out = report(['SpecDecoding metrics: ... Accepted: 1 tokens, Drafted: 2 tokens,',
                      'SpecDecoding metrics: ... Accepted: 2 tokens, Drafted: 8 tokens,'])
        self.assertIn('3/10 (30.00%)', out)

    def test_metrics_multi_engine(self):
        before = counters(0, 20, 11, 8) + counters(1, 10, 5, 4)
        after = counters(1, 12, 6, 5) + counters(0, 22, 13, 8)
        out = report('', spec_delta(before, after))
        self.assertIn('4/8 (50.00%)', out)
        self.assertIn('incl. bonus=2.000', out)
        self.assertIn('0:75.00% 1:25.00%', out)
        self.assertNotIn('private', out)
        self.assertIn('0/0 (n/a)', report('', spec_delta(before, before)))

    def test_metrics_do_not_mask_reset_or_missing_series(self):
        before = counters(0, 5, 2, 1) + counters(1, 10, 8, 5)
        for after in [counters(0, 1, 1, 0) + counters(1, 40, 35, 24),
                      counters(1, 20, 12, 6), before.replace('position="1"', 'position="2"')]:
            with self.assertRaises(ValueError):
                spec_delta(before, after)


if __name__ == '__main__':
    unittest.main()
