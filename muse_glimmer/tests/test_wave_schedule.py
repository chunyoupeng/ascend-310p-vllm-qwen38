# SPDX-License-Identifier: Apache-2.0
"""CPU only: python -B -m unittest muse_glimmer.tests.test_wave_schedule"""
import unittest
from types import SimpleNamespace as NS

from muse_glimmer.csrc.wave_schedule import install, partition

ROWS = (6912, 6912, 6912)
SESSION = '0aB3' * 8


class Waiting(list):
    def peek_request(self):
        return self[0]


def engine(role='C', n=20000):
    class Scheduler:
        def schedule(self, throttle_prefills=False):
            self.seen.append((self.budgets(), throttle_prefills))
            if self.running or not self.waiting:
                return 'decode'
            req = self.waiting.pop(0)
            self.running.append(req)
            limit, batch, threshold = self.budgets()
            count = min(req.num_prompt_tokens, limit, batch, threshold or batch)
            new = NS(req_id=req.request_id, num_computed_tokens=req.num_computed_tokens,
                     prompt_token_ids=req.prompt_token_ids, prefill_token_ids=req.prompt_token_ids,
                     mm_features=req.mm_features, sampling_params=req.sampling_params,
                     prompt_embeds=req.prompt_embeds, prompt_is_token_ids=req.prompt_is_token_ids,
                     block_ids=([1, 4], [2, 3]))
            req.num_computed_tokens += count
            self.result = NS(scheduled_new_reqs=[new], scheduled_cached_reqs=NS(req_ids=[]),
                             total_num_scheduled_tokens=count, num_scheduled_tokens={'r': count})
            if self.inject:
                self.inject(self.result, new)
            return self.result

        def budgets(self):
            return (self.max_num_scheduled_tokens, self.scheduler_config.max_num_batched_tokens,
                    self.scheduler_config.long_prefill_token_threshold)

    module = NS(Scheduler=Scheduler)
    hooks = {}
    install(hooks.__setitem__, role, ROWS)
    hooks['vllm.v1.core.sched.scheduler'](module)
    s = Scheduler()
    s.running, s.seen, s.inject = [], [], None
    s.kv_holding_waiting, s.async_kv_waiting, s.deferred_waiting = [], [], []
    s.num_waiting_for_streaming_input = 0
    s.max_num_scheduled_tokens = 4096
    s.scheduler_config = NS(max_num_batched_tokens=6912, max_num_seqs=1,
                            long_prefill_token_threshold=2048)
    s.cache_config = NS(enable_prefix_caching=False)
    req = NS(request_id='r', status=NS(name='WAITING'), num_prompt_tokens=n, num_tokens=n,
             prompt_token_ids=list(range(n)), prompt_embeds=None, prompt_is_token_ids=None,
             mm_features=[], num_computed_tokens=0, num_preemptions=0, resumable=False,
             replay_start=0, sampling_params=NS(extra_args={'muse_wave': SESSION}))
    s.waiting = Waiting([req])
    return s, req


class TestWaveSchedule(unittest.TestCase):
    def test_partition(self):
        for unmarked in (None, NS(), NS(extra_args=None), NS(extra_args={'other': SESSION})):
            self.assertIsNone(partition(unmarked, 'C', ROWS, 1))
        for session in (None, 0, SESSION[:-1], SESSION + '\n', 'z' * 32):
            with self.assertRaises(ValueError):
                partition(NS(extra_args={'muse_wave': session}), 'C', ROWS, 20000)
        marked = NS(extra_args={'muse_wave': SESSION})
        start = sum(ROWS[:2])
        for count in (3072, 3104, 6176, 6912):
            self.assertEqual(partition(marked, 'C', ROWS, start + count), (SESSION, start, count))
        for role, n in [('A', 6944), ('B', 6912), ('C', start + 3040), ('C', 19999),
                        ('C', sum(ROWS) + 32), ('D', 20000)]:
            with self.assertRaises(ValueError):
                partition(marked, role, ROWS, n)

    def test_global_counts_but_unmodified_decode(self):
        for role, n, start in [('A', 6912, 0), ('B', 13824, 6912), ('C', 20000, 13824)]:
            s, r = engine(role, n)
            before = s.budgets()
            self.assertEqual(partition(r.sampling_params, role, ROWS, n), (SESSION, start, n - start))
            self.assertIs(s.schedule(), s.result)
            self.assertEqual(s.budgets(), before)
            self.assertEqual(s.seen, [((n + 8, n + 8, 0), False)])
            self.assertEqual(r.num_computed_tokens, n)
            self.assertEqual(r.prompt_token_ids, list(range(n)))
            self.assertEqual(s.result.num_scheduled_tokens, {'r': n})
            self.assertEqual(s.schedule(throttle_prefills=True), 'decode')
            self.assertEqual(s.seen[-1], (before, True))

    def test_all_token_flags_and_already_large_budget(self):
        s, r = engine()
        r.prompt_is_token_ids = [True] * r.num_prompt_tokens
        s.max_num_scheduled_tokens = s.scheduler_config.max_num_batched_tokens = 22000
        s.scheduler_config.long_prefill_token_threshold = 0
        before = s.budgets()
        self.assertEqual(s.schedule().total_num_scheduled_tokens, 20000)
        self.assertEqual(s.seen, [(before, False)])
        self.assertEqual(s.budgets(), before)

    def test_unmarked_multimodal_untouched(self):
        s, r = engine(n=128)
        r.sampling_params.extra_args.clear()
        r.mm_features = [object()]
        s.cache_config.enable_prefix_caching = True
        self.assertEqual(s.schedule(True).num_scheduled_tokens, {'r': 128})
        self.assertEqual(s.seen, [(s.budgets(), True)])

    def test_refuse_unsafe_requests_before_call(self):
        for field, value in [('num_preemptions', 1), ('num_computed_tokens', 128),
                             ('mm_features', [object()]), ('prompt_embeds', object()),
                             ('prompt_token_ids', [0]), ('status', NS(name='PREEMPTED')),
                             ('prompt_is_token_ids', [True] * 19999 + [False]),
                             ('prompt_is_token_ids', [True]),
                             ('resumable', True), ('replay_start', 128)]:
            s, r = engine()
            setattr(r, field, value)
            with self.assertRaises(RuntimeError):
                s.schedule()
            self.assertFalse(s.seen)
        s, r = engine()
        r.sampling_params.prompt_logprobs = 0
        with self.assertRaises(ValueError):
            s.schedule()
        self.assertFalse(s.seen)

    def test_refuse_nonisolated(self):
        for q in ('waiting', 'kv_holding_waiting', 'async_kv_waiting', 'deferred_waiting'):
            s, r = engine()
            getattr(s, q).append(r)
            with self.assertRaises(RuntimeError):
                s.schedule()
            self.assertFalse(s.seen)
        for config, field, value in [('cache_config', 'enable_prefix_caching', True),
                                     ('scheduler_config', 'max_num_seqs', 2),
                                     ('scheduler_config', 'max_num_batched_tokens', 4096)]:
            s, _ = engine()
            setattr(getattr(s, config), field, value)
            with self.assertRaises(RuntimeError):
                s.schedule()
            self.assertFalse(s.seen)

    def test_restore_even_on_errors(self):
        for inject in (lambda out, new: out.scheduled_new_reqs.clear(),
                       lambda out, new: out.num_scheduled_tokens.update(r=4096),
                       lambda out, new: setattr(out, 'total_num_scheduled_tokens', 0),
                       lambda out, new: setattr(new, 'num_computed_tokens', 128),
                       lambda out, new: setattr(new, 'prefill_token_ids', [0]),
                       lambda out, new: setattr(new, 'block_ids', ([],)),
                       lambda out, new: setattr(new, 'req_id', 'other')):
            s, _ = engine()
            before = s.budgets()
            s.inject = inject
            with self.assertRaises(RuntimeError):
                s.schedule()
            self.assertEqual(s.budgets(), before)
        s, _ = engine()
        before = s.budgets()
        s.inject = lambda out, new: 1 / 0
        with self.assertRaises(ZeroDivisionError):
            s.schedule()
        self.assertEqual(s.budgets(), before)
