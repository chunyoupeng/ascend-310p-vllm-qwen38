# SPDX-License-Identifier: Apache-2.0
"""Offline ABI verification of elastic S6 against real vLLM 0.34.0rc1-310p internals.

Run inside quay.io/ascend/vllm-ascend:v0.34.0rc1-310p with:
  docker run --rm --network none -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 ...
Verifies real Scheduler, KVCacheManager, HybridKVCacheCoordinator,
SlidingWindowManager, FullAttentionManager, and BlockPool behavior without NPUs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD', '0')
os.environ.setdefault('VLLM_PLUGINS', '')
# CPU-only offline check: prevent transformers/vllm from loading torch_npu._C without NPU driver.
sys.modules.setdefault('torch_npu', None)

import torch


C3_PATCHES = (
    'dynamic',
    'wire',
    'launcher',
    'stagger_tail',
    'wave_profile',
    'vision',
    'recv_ahead',
    'stagger_ab',
    'chunk_trace',
    'shift',
    'fence_trace',
    'elastic',
)


def _token_digest(ids: list[int]) -> str:
    return hashlib.sha256(
        json.dumps(list(ids), separators=(',', ':')).encode()
    ).hexdigest()


def _make_wave_xargs(ids: list[int], rows: tuple[int, int, int]) -> dict:
    a, b, c = rows
    return {
        'muse_wave': secrets.token_hex(16),
        'wave_total': sum(rows),
        'wave_tail': c,
        'wave_a': _token_digest(ids[:a]),
        'wave_ab': _token_digest(ids[: a + b]),
    }


def _prepare_patched_tree(base_root: Path, s6_dir: Path, work_dir: Path) -> Path:
    engine = work_dir / 'engine'
    shutil.copytree(base_root / 'muse_glimmer', engine / 'muse_glimmer')
    for name in C3_PATCHES:
        patch_path = s6_dir / f'{name}.patch'
        subprocess.run(
            ['git', 'apply', '--check', str(patch_path)],
            cwd=str(engine),
            check=True,
        )
        subprocess.run(
            ['git', 'apply', str(patch_path)],
            cwd=str(engine),
            check=True,
        )
    s6_dst = engine / 'muse_glimmer' / 's6'
    s6_dst.mkdir(parents=True, exist_ok=True)
    for fname in ('layout.py', 'wave_vision.py', 'vit_profile.py', 'elastic_gateway.py'):
        shutil.copyfile(s6_dir / fname, s6_dst / fname)
    shutil.copyfile(s6_dir.parent / 'prefill.py', engine / 'muse_glimmer' / 'prefill.py')
    subprocess.run(
        ['bash', '-n', str(engine / 'muse_glimmer' / 'scripts' / 'launch_prod_muse.sh')],
        check=True,
    )
    print('[ABI] 1. All 11 C3 patches + elastic.patch applied cleanly', flush=True)
    return engine


def _build_real_scheduler(
    role: str,
    rows: tuple[int, ...],
    wave_schedule_mod,
    *,
    max_num_seqs: int = 4,
    enable_prefix_caching: bool = True,
    num_spec_tokens: int = 7,
    num_blocks: int = 2000,
    max_model_len: int = 32768,
    max_num_batched_tokens: int = 6912,
):
    import vllm.v1.core.sched.scheduler as sched_mod
    from vllm.utils.hashing import get_hash_fn_by_name
    from vllm.v1.core.kv_cache_utils import (
        get_request_block_hasher,
        init_none_hash,
    )
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
        SlidingWindowSpec,
    )
    from vllm.v1.structured_output import StructuredOutputManager

    # Subclass real Scheduler per role so wave_schedule.install() stays isolated per test.
    role_sched_cls = type(f'ElasticTestScheduler_{role}_{num_spec_tokens}_{max_num_seqs}', (sched_mod.Scheduler,), {})
    wave_schedule_mod.install(
        lambda _mod, fn: fn(NS(Scheduler=role_sched_cls)),
        role,
        rows,
    )

    block_size = 128
    hash_fn = get_hash_fn_by_name('sha256')
    init_none_hash(hash_fn)
    block_hasher = get_request_block_hasher(block_size, hash_fn)

    full_spec = FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=2,
        head_size=128,
        dtype=torch.float16,
    )
    swa_spec = SlidingWindowSpec(
        block_size=block_size,
        num_kv_heads=2,
        head_size=128,
        dtype=torch.float16,
        sliding_window=2048,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=[f'layer_{i}' for i in range(3, 52, 4)],
                kv_cache_spec=full_spec,
            ),
            KVCacheGroupSpec(
                layer_names=[f'layer_{i}' for i in range(52) if i % 4 != 3],
                kv_cache_spec=swa_spec,
            ),
        ],
    )

    scheduler_config = NS(
        max_num_seqs=max_num_seqs,
        max_num_active_seqs=None,
        max_num_scheduled_tokens=max_num_batched_tokens,
        max_num_batched_tokens=max_num_batched_tokens,
        long_prefill_token_threshold=0,
        long_prefill_token_threshold_adaptive=False,
        policy='fcfs',
        async_scheduling=False,
        enable_chunked_prefill=True,
        max_num_partial_prefills=1,
        max_long_partial_prefills=1,
        long_prefill_token_threshold_min=0,
        stream_interval=1,
        scheduler_cls=None,
        disable_hybrid_kv_cache_manager=False,
        max_num_inflight_kv_loads=0,
        enable_cache_aware_scheduling=False,
        cache_aware_window=0,
        is_multimodal_model=False,
        disable_chunked_mm_input=False,
        delay_factor=0.0,
        preemption_mode=None,
        num_lookahead_slots=0,
        scheduler_reserve_full_isl=False,
        enable_priority_scheduling=False,
        wait_for_streaming_input_timeout=0,
        watermark=0.0,
        prefill_schedule_interval=1,
        cache_aware_admission_window=0,
        cache_aware_admission_threshold=0.0,
    )
    cache_config = NS(
        block_size=block_size,
        enable_prefix_caching=enable_prefix_caching,
        prefix_caching_hash_algo='sha256',
        num_gpu_blocks=num_blocks,
        gpu_memory_utilization=0.9,
        cache_dtype='auto',
        kv_cache_memory_bytes=None,
        mamba_cache_mode='none',
        mamba_block_size=None,
        mamba_page_size_padded=None,
        enable_mamba_shared_prefix_checkpoint=False,
        kv_sharing_fast_prefill=False,
        kv_cache_metrics=False,
        prefix_cache_watermark=0.0,
    )
    model_config = NS(
        max_model_len=max_model_len,
        uses_mrope=False,
        is_encoder_decoder=False,
        is_mm_encoder_only=False,
        runner_type='generate',
        is_diffusion=False,
        supports_multimodal_inputs=False,
        is_hybrid=True,
        return_sampling_mask=False,
        max_logprobs=0,
        enforce_eager=True,
        hf_config=NS(),
        get_sliding_window=lambda: 2048,
        get_vocab_size=lambda: 151936,
    )
    vllm_config = NS(
        scheduler_config=scheduler_config,
        cache_config=cache_config,
        model_config=model_config,
        lora_config=None,
        kv_events_config=None,
        kv_transfer_config=None,
        ec_transfer_config=None,
        ec_manager_config=NS(get_encoder_cache_manager_obj=lambda: None),
        aux_output_config=NS(enabled=False),
        parallel_config=NS(
            data_parallel_index=0,
            data_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            tensor_parallel_size=4,
            pipeline_parallel_size=1,
        ),
        observability_config=NS(
            per_request_spec_decode_metrics='none',
            kv_cache_metrics=False,
            kv_cache_metrics_sample=0.01,
            enable_mfu_metrics=False,
            enable_mm_processor_stats=False,
            enable_logging_iteration_details=False,
        ),
        speculative_config=None,
        structured_outputs_config=NS(backend='auto'),
        watermark_config=None,
        max_concurrent_batches=1,
        max_in_flight_tokens=max_num_batched_tokens,
        num_speculative_tokens=num_spec_tokens,
        num_lookahead_tokens=0,
        num_prefill_lookahead_tokens=0,
        num_hash_lookahead_tokens=0,
        is_mm_encoder_only=False,
    )

    so_mgr = MagicMock(spec=StructuredOutputManager)
    so_mgr.accept_tokens.return_value = True
    so_mgr.grammar_bitmask.return_value = None

    sched = role_sched_cls(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=so_mgr,
        block_size=block_size,
        hash_block_size=block_size,
        log_stats=True,
    )
    return sched, block_hasher


def _make_request(
    req_id: str,
    prompt_ids: list[int],
    block_hasher,
    *,
    max_tokens: int = 16,
    extra_args: dict | None = None,
    cache_salt: str | None = None,
):
    from vllm.sampling_params import SamplingParams
    from vllm.v1.request import Request

    sp = SamplingParams(
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        max_tokens=max_tokens,
        extra_args=extra_args,
    )
    return Request(
        request_id=req_id,
        prompt_token_ids=prompt_ids,
        sampling_params=sp,
        pooling_params=None,
        cache_salt=cache_salt,
        block_hasher=block_hasher,
    )


def _make_runner_output(req_ids: list[str], sampled_token_ids: list[list[int]]):
    from vllm.v1.outputs import ModelRunnerOutput

    return ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=sampled_token_ids,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[None] * len(req_ids),
    )


def run_all_checks(engine_root: Path) -> None:
    sys.path.insert(0, str(engine_root))
    os.environ['MUSE_WAVE_TAIL_ALIGNMENT'] = '1'
    os.environ['MUSE_WAVE_ELASTIC'] = '1'

    from muse_glimmer.csrc import wave_schedule
    from muse_glimmer.s6.layout import split
    from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
    from vllm.v1.request import RequestStatus

    limits = (6912, 6912, 6912)
    n_prompt = 13849
    rows = split(n_prompt, limits)  # e.g., (4608, 4608, 4633)
    assert len(rows) == 3 and sum(rows) == n_prompt, f'unexpected split: {rows}'
    a_rows, b_rows, c_rows = rows
    start_c = a_rows + b_rows
    block_size = 128
    sliding_window = 2048
    min_swa_block = (start_c - sliding_window) // block_size
    num_full_blocks = n_prompt // block_size  # 108

    base_prompt = [((i * 131 + 17) % 50000) + 10 for i in range(n_prompt)]

    # --- Suite 1 & 2: Turn 1 Wave on C -> Turn 2 full hit + Early branch 0 hit ---
    for num_spec in (7, 0):
        sched, hasher = _build_real_scheduler(
            'C', limits, wave_schedule, max_num_seqs=4, enable_prefix_caching=True,
            num_spec_tokens=num_spec,
        )
        kv_mgr = sched.kv_cache_manager
        pool = kv_mgr.block_pool

        opts = _make_wave_xargs(base_prompt, rows)
        req1 = _make_request('wave-c-1', base_prompt, hasher, max_tokens=16, extra_args=opts, cache_salt='sess-1')
        sched.add_request(req1)

        out0 = sched.schedule()
        assert out0.num_scheduled_tokens == {'wave-c-1': n_prompt}, out0.num_scheduled_tokens
        assert len(out0.scheduled_new_reqs) == 1
        assert out0.scheduled_new_reqs[0].num_computed_tokens == 0
        # Delay-cache invariant: ZERO blocks cached before execute_model / update_from_output!
        assert len(pool.cached_block_hash_to_block) == 0, (
            f'blocks leaked into prefix cache before execute_model: {len(pool.cached_block_hash_to_block)}'
        )

        # Simulate successful 52-layer execute_model -> update_from_output
        sched.update_from_output(out0, _make_runner_output(['wave-c-1'], [[42]]))

        # Verify exact block residency in BlockPool for Group 0 (FullAttention) and Group 1 (SWA)!
        for blk_idx in range(num_full_blocks):
            bh = req1.block_hashes[blk_idx]
            full_key = make_block_hash_with_group_id(bh, 0)
            swa_key = make_block_hash_with_group_id(bh, 1)
            assert pool.cached_block_hash_to_block.get_one_block(full_key) is not None, (
                f'FullAttention block {blk_idx} missing from cache'
            )
            swa_blk = pool.cached_block_hash_to_block.get_one_block(swa_key)
            if blk_idx < min_swa_block:
                assert swa_blk is None, (
                    f'POISONING: unpopulated SWA block {blk_idx} (< {min_swa_block}) was cached!'
                )
            else:
                assert swa_blk is not None, (
                    f'Populated SWA block {blk_idx} (>= {min_swa_block}) missing from cache!'
                )

        # Turn 2 sharing all n_prompt tokens + 64 new tokens -> FULL prefix cache hit!
        turn2_ids = base_prompt + [9001 + i for i in range(64)]
        turn2 = _make_request('turn-2', turn2_ids, hasher, max_tokens=16, cache_salt='sess-1')
        _, hit_tokens, _ = kv_mgr.get_computed_blocks(turn2)
        expected_hit = num_full_blocks * block_size
        assert hit_tokens == expected_hit, f'Turn 2 expected {expected_hit} hit, got {hit_tokens}'

        # Early branch sharing start_c - 4096 tokens (inside unpopulated SWA region) -> 0 hit!
        early_len = start_c - 4096
        early_ids = base_prompt[:early_len] + [88001 + i for i in range(256)]
        early_req = _make_request('branch-early', early_ids, hasher, max_tokens=16, cache_salt='sess-1')
        _, early_hit, _ = kv_mgr.get_computed_blocks(early_req)
        assert early_hit == 0, f'POISONING: early branch got {early_hit} cached tokens (expected 0)'

        # Mid branch sharing start_c - 1024 tokens (only 8 SWA blocks < 16 window) -> 0 hit!
        mid_len = start_c - 1024
        mid_ids = base_prompt[:mid_len] + [77001 + i for i in range(256)]
        mid_req = _make_request('branch-mid', mid_ids, hasher, max_tokens=16, cache_salt='sess-1')
        _, mid_hit, _ = kv_mgr.get_computed_blocks(mid_req)
        assert mid_hit == 0, f'POISONING: mid branch (<16 valid SWA blocks) got {mid_hit} (expected 0)'

        # Boundary branch sharing exact start_c tokens (16 valid SWA blocks from B) -> start_c hit!
        bnd_ids = base_prompt[:start_c] + [66001 + i for i in range(256)]
        bnd_req = _make_request('branch-boundary', bnd_ids, hasher, max_tokens=16, cache_salt='sess-1')
        _, bnd_hit, _ = kv_mgr.get_computed_blocks(bnd_req)
        assert bnd_hit == start_c, f'Boundary branch expected {start_c}, got {bnd_hit}'

        # Finish req1 so decode works cleanly and blocks remain cached in free queue
        sched.finish_requests(['wave-c-1'], RequestStatus.FINISHED_ABORTED)
        _, hit_after_free, _ = kv_mgr.get_computed_blocks(turn2)
        assert hit_after_free == expected_hit, (
            f'Turn 2 hit dropped after req1 freed: {hit_after_free} != {expected_hit}'
        )
        print(
            f'[ABI] 2. C Wave->Turn2 verified (num_spec={num_spec}): '
            f'hit={hit_tokens}/{n_prompt} ({100*hit_tokens/n_prompt:.2f}%), '
            f'early_branch=0, mid_branch=0, boundary={bnd_hit}, '
            f'SWA_masked=[0..{min_swa_block-1}], SWA_cached=[{min_swa_block}..{num_full_blocks-1}]',
            flush=True,
        )

    # --- Suite 3: Pre-cached shared system prompt does NOT break fresh Wave on C ---
    sched3, hasher3 = _build_real_scheduler(
        'C', limits, wave_schedule, max_num_seqs=4, enable_prefix_caching=True, num_spec_tokens=7
    )
    sys_prompt = base_prompt[:512] + [55555 + i for i in range(64)]
    warm_req = _make_request('warm-sys', sys_prompt, hasher3, max_tokens=1)
    sched3.add_request(warm_req)
    out_w = sched3.schedule()
    sched3.update_from_output(out_w, _make_runner_output(['warm-sys'], [[99]]))
    assert len(sched3.kv_cache_manager.block_pool.cached_block_hash_to_block) > 0

    opts3 = _make_wave_xargs(base_prompt, rows)
    wave_shared_sys = _make_request('wave-shared-sys', base_prompt, hasher3, max_tokens=16, extra_args=opts3)
    sched3.add_request(wave_shared_sys)
    out_s3 = sched3.schedule()
    assert out_s3.num_scheduled_tokens == {'wave-shared-sys': n_prompt}
    assert out_s3.scheduled_new_reqs[0].num_computed_tokens == 0
    sched3.update_from_output(out_s3, _make_runner_output(['wave-shared-sys'], [[42]]))
    print('[ABI] 3. Wave on C with pre-cached shared system prompt succeeded cleanly', flush=True)

    # --- Suite 4: Failed Wave (no update_from_output, aborted) -> 0 blocks cached ---
    sched4, hasher4 = _build_real_scheduler(
        'C', limits, wave_schedule, max_num_seqs=4, enable_prefix_caching=True, num_spec_tokens=7
    )
    opts4 = _make_wave_xargs(base_prompt, rows)
    fail_req = _make_request('wave-fail', base_prompt, hasher4, max_tokens=16, extra_args=opts4, cache_salt='fail-salt')
    sched4.add_request(fail_req)
    out_f = sched4.schedule()
    assert out_f.num_scheduled_tokens == {'wave-fail': n_prompt}
    assert 'wave-fail' in getattr(sched4, '_muse_wave_pending_cache', {})
    # Simulate execute_model raising -> finish_requests aborts without update_from_output
    sched4.finish_requests(['wave-fail'], RequestStatus.FINISHED_ABORTED)
    assert 'wave-fail' not in getattr(sched4, '_muse_wave_pending_cache', {})
    assert len(sched4.kv_cache_manager.block_pool.cached_block_hash_to_block) == 0, (
        'Failed wave leaked blocks into prefix cache!'
    )
    probe_fail = _make_request('probe-fail', base_prompt + [1, 2, 3], hasher4, max_tokens=4, cache_salt='fail-salt')
    _, fail_hit, _ = sched4.kv_cache_manager.get_computed_blocks(probe_fail)
    assert fail_hit == 0
    print('[ABI] 4. Failed Wave published 0 blocks and cleaned up pending state', flush=True)

    # --- Suite 5: Helper A and Helper B Wave -> 0 blocks cached ---
    for h_role, h_len in (('A', a_rows), ('B', a_rows + b_rows)):
        sched_h, hasher_h = _build_real_scheduler(
            h_role, limits, wave_schedule, max_num_seqs=4, enable_prefix_caching=True, num_spec_tokens=7
        )
        h_ids = base_prompt[:h_len]
        opts_h = _make_wave_xargs(base_prompt, rows)
        h_req = _make_request(
            f'wave-helper-{h_role}',
            h_ids,
            hasher_h,
            max_tokens=1,
            extra_args=opts_h,
            cache_salt=f"wave-helper-{opts_h['muse_wave']}",
        )
        sched_h.add_request(h_req)
        out_h = sched_h.schedule()
        assert out_h.num_scheduled_tokens == {f'wave-helper-{h_role}': h_len}
        sched_h.update_from_output(out_h, _make_runner_output([f'wave-helper-{h_role}'], [[77]]))
        assert len(sched_h.kv_cache_manager.block_pool.cached_block_hash_to_block) == 0, (
            f'Helper {h_role} leaked blocks into prefix cache!'
        )
    print('[ABI] 5. Helper A and Helper B published 0 blocks (zero pollution)', flush=True)

    # --- Suite 6: Multi-slot waiting isolation + concurrent race guard ---
    sched6, hasher6 = _build_real_scheduler(
        'C', limits, wave_schedule, max_num_seqs=4, enable_prefix_caching=True, num_spec_tokens=7
    )
    short_ids = [100 + i for i in range(256)]
    short_req = _make_request('short-1', short_ids, hasher6, max_tokens=16)
    opts6 = _make_wave_xargs(base_prompt, rows)
    wave_req6 = _make_request('wave-6', base_prompt, hasher6, max_tokens=16, extra_args=opts6)

    # Enqueue short BEFORE wave while running is empty -> Step 0 isolates wave alone!
    sched6.add_request(short_req)
    sched6.add_request(wave_req6)
    out_w0 = sched6.schedule()
    assert out_w0.num_scheduled_tokens == {'wave-6': n_prompt}, out_w0.num_scheduled_tokens
    assert [r.request_id for r in sched6.waiting] == ['short-1']
    sched6.update_from_output(out_w0, _make_runner_output(['wave-6'], [[42]]))

    # Step 1: wave-6 is decoding, short-1 is admitted alongside wave-6 in same batch!
    out_w1 = sched6.schedule()
    assert set(out_w1.num_scheduled_tokens) == {'wave-6', 'short-1'}, out_w1.num_scheduled_tokens
    assert len(sched6.running) == 2

    # Race guard: another wave arrives while running is non-empty -> hidden cleanly!
    opts6b = _make_wave_xargs(base_prompt, rows)
    wave_req6b = _make_request('wave-6b', base_prompt, hasher6, max_tokens=16, extra_args=opts6b)
    sched6.add_request(wave_req6b)
    sched6.update_from_output(out_w1, _make_runner_output(['wave-6', 'short-1'], [[43], [44]]))
    out_w2 = sched6.schedule()
    assert 'wave-6b' not in out_w2.num_scheduled_tokens
    assert [r.request_id for r in sched6.waiting] == ['wave-6b']
    print('[ABI] 6. Multi-slot waiting isolation and running-vs-wave race guard verified', flush=True)

    # --- Suite 7: Backward compatibility when MUSE_WAVE_ELASTIC=0 ---
    os.environ['MUSE_WAVE_ELASTIC'] = '0'
    sched7, hasher7 = _build_real_scheduler(
        'C', limits, wave_schedule, max_num_seqs=4, enable_prefix_caching=True, num_spec_tokens=7
    )
    opts7 = _make_wave_xargs(base_prompt, rows)
    wave_req7 = _make_request('wave-7', base_prompt, hasher7, max_tokens=16, extra_args=opts7)
    sched7.add_request(wave_req7)
    try:
        sched7.schedule()
    except RuntimeError as exc:
        assert 'isolation, prefix off' in str(exc), str(exc)
    else:
        raise AssertionError('Non-elastic mode unexpectedly allowed multi-slot + prefix caching!')
    print('[ABI] 7. Backward compatibility (MUSE_WAVE_ELASTIC=0) verified', flush=True)
    print('[ABI] ALL CHECKS PASSED', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-root', type=Path, help='Read-only /home/models/muse-s6-1221 directory')
    parser.add_argument('--s6-dir', type=Path, help='Directory containing C3 patches + elastic.patch')
    parser.add_argument('--patched-root', type=Path, help='Already-patched engine directory')
    args = parser.parse_args()

    if args.patched_root:
        run_all_checks(args.patched_root)
        return
    if not args.base_root or not args.s6_dir:
        parser.error('supply either --patched-root or both --base-root and --s6-dir')
    with tempfile.TemporaryDirectory() as tmp:
        engine = _prepare_patched_tree(args.base_root, args.s6_dir, Path(tmp))
        run_all_checks(engine)


if __name__ == '__main__':
    main()
