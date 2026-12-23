import io
import json
from contextlib import redirect_stdout
from queue import Queue
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from muse_glimmer.s6 import capacity_guard as gate


def cards(peak):
    return {0: 58, 96: peak, 32768: 57, 32896: 61}


class CapacityTest(unittest.TestCase):
    def setUp(self):
        self.now = 1000.
        self.probe = Mock(return_value=cards(67))
        self.output = io.StringIO()
        for ctx in (patch.object(gate, 'monotonic', lambda: self.now),
                    patch.object(gate, 'sleep', self.advance), patch.object(gate, '_probe', self.probe),
                    patch.dict('os.environ', MUSE_LAB_MAX_C='68', MUSE_WAVE_ROLE=''), redirect_stdout(self.output)):
            ctx.__enter__()
            self.addCleanup(ctx.__exit__, None, None, None)
        req = self.req = NS(request_id='first', num_prompt_tokens=8193, num_computed_tokens=0,
                            is_finished=lambda: False, sampling_params=NS(extra_args={'muse_capacity_guard': 1}))
        self.watchdog = Mock()
        self.aborted = Mock()
        self.calls = []

        class Core:
            def run_busy_loop(inner):
                pass

            def _process_engine_step(inner):
                self.calls.append(req.num_computed_tokens)
                n = req.num_prompt_tokens - req.num_computed_tokens
                req.num_computed_tokens += min(n, 4096) if n > 0 else 8
                return True

        def finish(ids, status):
            self.assertEqual(status, 'aborted')
            return [scheduler.requests.pop(i) for i in ids]

        scheduler = NS(requests={'first': req}, max_num_scheduled_tokens=4096,
                       scheduler_config=NS(max_num_seqs=1, max_num_batched_tokens=4096),
                       cache_config=NS(enable_prefix_caching=False), finish_requests=finish)
        gate._patch(NS(EngineCoreProc=Core, RequestStatus=NS(FINISHED_ABORTED='aborted'),
                       get_watch_dog=lambda: self.watchdog))
        core = self.core = Core()
        core.scheduler, core.batch_queue, core.async_scheduling = scheduler, None, False
        core.input_queue, core._send_abort_outputs = Queue(), self.aborted
        core.run_busy_loop()
        self.step = core._process_engine_step

    def advance(self, elapsed):
        self.now += elapsed

    def test_exact_partial_tail_and_decode_resampling(self):
        for _ in range(3):
            self.assertTrue(self.step())
        self.assertEqual(self.probe.call_count, 3)
        blocks = [json.loads(s.split('] ', 1)[1]) for s in self.output.getvalue().splitlines()
                  if s.startswith('[Muse capacity block] ')]
        self.assertEqual([(b['start'], b['end']) for b in blocks], [(0, 4096), (4096, 8192), (8192, 8193)])
        for _ in range(5):
            self.assertTrue(self.step())
        self.assertEqual(self.probe.call_count, 5)
        self.advance(2.)
        self.assertTrue(self.step())
        self.assertEqual(self.probe.call_count, 6)

    def test_hot_returns_to_input_loop_and_rechecks_before_next_dispatch(self):
        self.probe.side_effect = [cards(63), cards(68), cards(66)]
        self.assertTrue(self.step())
        self.assertFalse(self.step())
        self.assertFalse(self.step())
        self.assertEqual(self.probe.call_count, 2)
        self.assertEqual(self.calls, [0])
        self.advance(4.)
        self.assertTrue(self.step())
        self.assertEqual(self.calls, [0, 4096])
        self.assertGreaterEqual(self.watchdog.feed.call_count, 4)

    def test_cancel_during_probe_never_launches_next_block(self):
        def cancel(*_):
            self.core.input_queue.put('abort')
            return cards(67)
        self.probe.side_effect = cancel
        self.assertFalse(self.step())
        self.assertEqual(self.calls, [])
        self.core.scheduler.requests.clear()
        self.core.input_queue.get_nowait()
        self.assertTrue(self.step())  # original empty-batch cleanup
        self.assertIsNone(self.core._muse_guard.request_id)

    def test_missing_flag_aborts_but_does_not_disable_valid_smoke(self):
        self.req.sampling_params.extra_args = {}
        self.assertFalse(self.step())
        self.aborted.assert_called_once_with([self.req])
        self.assertEqual(self.calls, [])
        self.req.request_id = 'second'
        self.core.scheduler.requests['second'] = self.req
        self.req.sampling_params.extra_args = {'muse_capacity_guard': 1}
        self.assertTrue(self.step())

    def test_emergency_latches_until_restart(self):
        self.probe.return_value = cards(80)
        self.assertFalse(self.step())
        self.req.request_id = 'second'
        self.core.scheduler.requests['second'] = self.req
        self.probe.return_value = cards(60)
        self.assertFalse(self.step())
        self.assertEqual(self.aborted.call_count, 2)
        self.assertFalse(self.core.scheduler.requests)
        self.assertEqual(self.calls, [])

    def test_sensor_error_and_expired_read(self):
        self.probe.side_effect = RuntimeError('no device')
        self.assertFalse(self.step())
        self.assertTrue(self.core._muse_guard.tripped)
        def stale(*_):
            self.advance(6)
            return cards(66)
        self.probe.side_effect = stale
        self.assertEqual(gate.Guard().check(self.req), 'abort')
        self.assertIn('expired', self.output.getvalue())

    def test_step_and_cumulative_limits(self):
        self.probe.return_value = cards(73)
        self.assertFalse(self.step())
        self.advance(180)
        self.assertFalse(self.step())
        self.aborted.assert_called_once_with([self.req])
        guard = gate.Guard()
        self.assertEqual(guard.check(self.req), 'wait')
        guard.waited = 2698.
        self.advance(2.)
        self.assertEqual(guard.check(self.req), 'abort')
        self.assertTrue(guard.tripped)

    def test_rejects_unsafe_deployment(self):
        for obj, name, value in ((self.core, 'async_scheduling', True), (self.core, 'batch_queue', []),
                                 (self.core.scheduler.cache_config, 'enable_prefix_caching', True),
                                 (self.core.scheduler.scheduler_config, 'max_num_seqs', 4),
                                 (self.core.scheduler, 'max_num_scheduled_tokens', 6912)):
            with patch.object(obj, name, value), self.assertRaises(RuntimeError):
                self.core.run_busy_loop()
