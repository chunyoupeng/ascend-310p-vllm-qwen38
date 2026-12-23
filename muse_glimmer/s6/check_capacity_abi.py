"""Offline check using exact loop methods extracted from the trusted vLLM image.

Run as a module with a directory containing core.py and scheduler.py from
vllm/v1/{engine,core/sched} in the 0.34.0rc1-310p image. Model execution,
queue cleanup and temperature readings are simulated, never timed.
"""
from __future__ import annotations

import ast
from collections import defaultdict, deque
import hashlib
import os
from pathlib import Path
import queue
import sys
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from . import capacity_guard as guard


SOURCE = {'core.py': '246bfaa944c6229aa5c75a66a0cfa94152014cfc1cb696a61e4bdbb1f5ac5bae',
          'scheduler.py': '8f5bd5d0a4ee344d23466fdb842716042673f6c9a081d5c80bae565a9d514b41'}
RequestStatus = NS(FINISHED_ABORTED='abort', RUNNING='running', WAITING_FOR_REMOTE_KVS='kv',
                   is_finished=lambda s: s == 'abort')
EngineCoreRequestType = NS(WAKEUP=0, ADD=1, ABORT=2, UTILITY=3, EXECUTOR_FAILED=4)
get_watch_dog = Mock()


def remove_all(seq, which):
    return [r for r in seq if r not in which]


class Request:
    request_id, client_index, status = 'r', 9, 'running'
    num_prompt_tokens, num_computed_tokens = 8192, 0
    sampling_params = NS(extra_args={'muse_capacity_guard': 1})

    def is_finished(self):
        return self.status == 'abort'


def methods(path: Path, name: str, *names: str):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE[path.name]:
        raise ValueError(f'wrong vLLM source: {path.name}')
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == name)
    nodes = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(nodes) == len(names)
    for n in nodes:
        n.decorator_list = []
    scope = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), globals(), scope)
    return scope


def run(root: Path):
    engine = root / 'core.py'
    core_methods = methods(engine, 'EngineCoreProc', 'run_busy_loop', '_process_engine_step',
                           '_process_input_queue', '_handle_client_request', '_send_abort_outputs')
    core_methods.update(methods(engine, 'EngineCore', 'abort_requests'))
    core = type('EngineCoreProc', (), core_methods)()
    scheduler = type('Scheduler', (), methods(root / 'scheduler.py', 'Scheduler', 'finish_requests'))()
    scheduler.scheduler_config = NS(max_num_seqs=1, max_num_batched_tokens=4096)
    scheduler.max_num_scheduled_tokens = 4096
    scheduler.cache_config = NS(enable_prefix_caching=False)
    core.scheduler, core.async_scheduling, core.batch_queue = scheduler, False, None
    core.input_queue, core.output_queue, core._deferred_inputs = queue.Queue(), queue.Queue(), deque()
    core._maybe_publish_request_counts = core.post_step = Mock()
    scheduler.has_requests = lambda: bool(scheduler.requests)
    core.has_work = core._handle_shutdown = scheduler.has_requests
    core.is_running = lambda: False
    guard._patch(NS(EngineCoreProc=type(core), RequestStatus=RequestStatus, get_watch_dog=get_watch_dog))
    for case in ('cancel', 'overheat', 'complete'):
        req = Request()
        scheduler.requests, scheduler.running = {'r': req}, [req]
        scheduler._free_request = lambda r, **kw: scheduler.requests.pop(r.request_id)
        core._send_abort_outputs_to_client = Mock()
        steps = []

        def work():
            # A cancel may leave a cleanup-only engine step. The real scheduler
            # has no live sequence here, so it cannot issue any prompt rows.
            if not scheduler.requests:
                return {}, False
            steps.append(req.num_computed_tokens)
            req.num_computed_tokens += 4096
            if req.num_computed_tokens == 8192:
                scheduler.requests.clear()
            return {}, True

        def probe(*args):
            temp = 62
            if steps and case == 'cancel':
                core.input_queue.put((EngineCoreRequestType.ABORT, ['r']))
                temp = 69
            if steps and case == 'overheat':
                temp = 80
            return dict.fromkeys((0, 96, 32768, 32896), temp)

        core.step_fn = work
        with patch.object(guard, '_probe', probe), patch.dict(os.environ, MUSE_LAB_MAX_C='68'):
            try:
                core.run_busy_loop()
            except SystemExit:
                pass
        assert steps == ([0, 4096] if case == 'complete' else [0]) and not scheduler.requests
        assert core._send_abort_outputs_to_client.call_count == int(case == 'overheat')
        print('verified', case, steps)


if __name__ == '__main__':
    run(Path(sys.argv[1]))
