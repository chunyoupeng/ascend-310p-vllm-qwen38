# SPDX-License-Identifier: Apache-2.0
"""B1 DFlash2 context ACLGraph verification. Synthetic inputs, no checkpoint.

python3 tests/test_v4_draft_ctx_graph.py                        # CPU routing/staging
python3 tests/test_v4_draft_ctx_graph.py --device npu:0 --bench # idle 310P3 only

The device test includes TP4 rank-1 FP16 NZ GEMMs, actual five-layer K norm,
RoPE, live staging and all ring writes. It excludes TP communication and the
subsequent draft network. CPU simulation is NOT an ACLGraph speed test.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "patches"))
from dflash2_opt_27b import DFlash2ModelOpt310P, DFlash2Speculator310P


def _model(device):
    model = DFlash2ModelOpt310P.__new__(DFlash2ModelOpt310P)
    model.target_layer_ids = [5, 19, 33, 47, 61]
    model.num_layers, model.num_kv_heads = 5, 2
    if device.type == "cpu":
        model.hidden_size, model.head_dim = 16, 16
        model._aux_slices = [(1, 4, 16), (2, 0, 8)]

        def project(packed, pos):
            k = packed[:, :4] + packed[:, 12:16]
            k = k.repeat(1, 4) + torch.arange(10).half().reshape(5, 2, 1, 1)
            return k, k + 1

        model._project_packed_context_kv = project
        return model

    import torch_npu

    def linear(n, k, scale=1.):
        w = (torch.randn(n, k) * (k ** -0.5 / scale)).half().to(device)
        nz = torch_npu.npu_format_cast(w, 29)
        if torch_npu.get_npu_format(nz) != 29:
            raise RuntimeError("requires FRACTAL_NZ weights")

        def run(x):
            y = F.linear(x, nz)
            return y.float() * scale if scale != 1. else y

        return run

    model.hidden_size, model.head_dim = 5120, 128
    model.rms_norm_eps = 1e-6
    model._aux_slices = [(1, 1280, 5120), (2, 0, 2560)]
    model.inv_freq = (1. / (10000000. ** (torch.arange(0, 128, 2).float() / 128))).to(device)
    model.fc = linear(5120, 6400, 256.)  # no TP SUM in the single-card microbenchmark
    model.hidden_norm_w = torch.ones(5120, device=device)
    model.fused_ctx_kv_proj = linear(5 * 2 * 2 * 128, 5120)
    model.layers = [SimpleNamespace(k_norm_w=(1 + .1 * torch.randn(128)).half().to(device)) for _ in range(5)]
    return model


def _spec(model, device):
    s = DFlash2Speculator310P.__new__(DFlash2Speculator310P)
    s.model, s.device = model, device
    s.W = 2048 if device.type == "npu" else 24
    s.block_size, s.max_slots = 8, 4  # high slot crosses 65535 FP16 rows on NPU
    s._ctx_graphs = {}
    s._slot_bases = None
    s.k_ring = torch.full((s.max_slots, 5, 2, s.W, model.head_dim), -2., dtype=torch.float16, device=device)
    s.v_ring = torch.full_like(s.k_ring, -3.)
    s.ring_pos = torch.full((s.max_slots, s.W), -1, dtype=torch.int32, device=device)
    return s


def _capture(spec):
    slots = (0, spec.max_slots - 1) if spec._slot_bases is None else (None,)
    if spec.device.type == "npu":
        pool = torch.npu.graph_pool_handle()
        for slot in slots:
            spec._capture_context_graph(slot, pool)
        return

    # Simulate only static addresses and replay ordering on CPU. Exercise the
    # production warm-up / restoration code, including its real staging tensors.
    active = None
    write = spec._write_single_context

    @contextmanager
    def capture(graph, pool):
        nonlocal active
        active = graph
        yield
        active = None

    def record(*args, **kwargs):
        if active is not None:
            active.replay = lambda: write(*args, **kwargs)
        write(*args, **kwargs)

    fake = SimpleNamespace(synchronize=lambda: None, NPUGraph=SimpleNamespace, graph=capture)
    with patch.object(torch, "npu", fake, create=True), patch.object(spec, "_write_single_context", record):
        for slot in slots:
            spec._capture_context_graph(slot, None)


def _assert_equal(ref, actual):
    for name in ("k_ring", "v_ring", "ring_pos"):
        a, b = (getattr(s, name).cpu().contiguous() for s in (ref, actual))
        if not torch.isfinite(a).all() or not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
            raise AssertionError(f"{name} failed bitwise comparison")


def _exercise(device):
    model = _model(device)
    ref, static, flat, dynamic = (_spec(model, device) for _ in range(4))
    flat._init_flat_ring()
    dynamic._init_flat_ring()
    for s in (static, dynamic):
        _capture(s)
        _assert_equal(ref, s)
    # Change only aux, only position, then both. Exercise ring wrap, rollback,
    # large prefix offsets, graph-padded inputs, and alternating graph slots.
    for i, (slot, start) in enumerate(((3, 3), (3, 3), (3, ref.W - 3), (0, 99998),
                                      (3, ref.W), (0, 99999), (1, 49999), (2, 99992))):
        if i != 2:
            aux = [torch.randn(16, model.hidden_size).half().to(device) for _ in range(5)]
        pos = torch.arange(start, start + 8, dtype=torch.int32).to(device)
        ref._write_single_context(slot, aux, pos)
        flat._write_single_context(slot, aux, pos, slot_base=flat._slot_bases[slot])
        _assert_equal(ref, flat)
        for s in (static, dynamic):
            replayed = s._replay_context_graph(slot, aux, pos)
            if replayed != (s is dynamic or slot in (0, 3)):
                raise AssertionError("incorrect dynamic/fixed graph selection")
            if not replayed:
                s._write_single_context(slot, aux, pos)
            _assert_equal(ref, s)
    for s in (static, dynamic):
        assert not s._replay_context_graph(3, aux, pos[:1])
        assert not s._replay_context_graph(3, aux, pos.long())
        for bad in (aux[2].float(), aux[2][:7], aux[2][:, :1]):
            assert not s._replay_context_graph(3, [*aux[:2], bad, *aux[3:]], pos)
        _assert_equal(ref, s)
    return ref, static, flat, dynamic, aux, pos


def test_cpu_staging():
    with torch.inference_mode():
        _exercise(torch.device("cpu"))


def test_cpu_dispatch():
    # Run propose with a stub draft network; only full B1 decode should replay.
    device = torch.device("cpu")
    s = _spec(_model(device), device)
    _capture(s)
    s.enable_ctx_views = True
    s._slot_req_id = [None] * 4
    s._slot_is_prob = torch.zeros(4, 8, dtype=torch.int32)
    s._ctx_start_cpu = np.zeros(4, dtype=np.int32)
    s._meta_cpu = torch.zeros(2, 4, dtype=torch.int64)
    s._meta_gpu = torch.zeros_like(s._meta_cpu)
    s._q_offs = torch.arange(8, dtype=torch.int32)[None]
    s._q_ids_buf = torch.full((4, 8), 111)
    s.model.vocab_size = 128
    s._graphs_contig = {}
    s._graph_sizes = []
    s._sampler_ref = None
    s.enable_prob_draft = False
    s.model.forward_blocks = lambda *args: None
    s.model.compute_candidates_and_scores = lambda *args: (None, None)
    s._walk_selector_path_npu = lambda *args: (torch.zeros(1, 7, dtype=torch.int64), None, None)
    aux = [torch.randn(16, 16).half() for _ in range(5)]
    tokens = torch.arange(4)
    for slot, n, end, prompt, expect in [(3, 8, 8, 8, False), (3, 8, 16, 8, True),
                                         (1, 8, 16, 8, False), (0, 4, 12, 8, False)]:
        batch = SimpleNamespace(num_reqs=1, num_tokens=n, req_ids=[str(slot)],
                                query_start_loc_np=np.array([0, n]), query_start_loc=torch.tensor([0, n]),
                                idx_mapping=torch.tensor([slot]), idx_mapping_np=np.array([slot]),
                                positions=torch.arange(end - n, end)[None], seq_lens_np=np.array([end]),
                                prefill_len_np=np.array([prompt]))
        with patch.object(s, "_write_single_context", wraps=s._write_single_context) as eager:
            s.propose(batch, None, None, None, aux, torch.ones(1), torch.zeros(1), tokens, tokens, None, None)
            assert eager.call_count == int(not expect)


def _bench(ref, static, flat, dynamic, aux, pos, iters):
    actions = [lambda: ref._write_single_context(3, aux, pos),
               lambda: static._replay_context_graph(3, aux, pos),
               lambda: flat._write_single_context(3, aux, pos, slot_base=flat._slot_bases[3]),
               lambda: dynamic._replay_context_graph(3, aux, pos)]
    for fn in actions:
        for _ in range(5):
            fn()
    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    times = [[] for _ in actions]
    for i in (0, 1, 2, 3, 3, 2, 1, 0) * 3:
        torch.npu.synchronize()
        t0 = perf_counter()
        start.record()
        for _ in range(iters):
            actions[i]()
        end.record()
        torch.npu.synchronize()
        times[i].append(((perf_counter() - t0) * 1e6 / iters, start.elapsed_time(end) * 1000 / iters))
    for name, values in zip(("eager", "graph", "flat-eager", "flat-graph"), times):
        wall, stream = zip(*values)
        print(f"{name} median wall={median(wall):.1f} us stream={median(stream):.1f} us (B1 context only, no TP SUM)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--bench", action="store_true")
    p.add_argument("--iters", type=int, default=20)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(7825)
    if args.device == "cpu":
        test_cpu_staging()
        test_cpu_dispatch()
        print("PASS CPU context graph staging, routing, rollback, slot isolation")
    else:
        import torch_npu  # noqa: F401
        torch.npu.set_device(args.device)
        torch.npu.config.allow_internal_format = True
        torch.npu.set_compile_mode(jit_compile=False)  # vllm_ascend/_310p/worker_310p.py
        with torch.inference_mode():
            inputs = _exercise(torch.device(args.device))
            print("PASS 310P3 context graph replay and ring writes bitwise")
            if args.bench:
                _bench(*inputs, args.iters)
