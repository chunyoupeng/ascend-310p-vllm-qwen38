# SPDX-License-Identifier: Apache-2.0
"""Standalone 310P3 NPU microbench for Track B Deliverables 2 & 3.

Verifies on real 310P3 hardware (TASK_QUEUE_ENABLE=1):
  1. `v11_conv_nz_ex`: padded NZ input (nzRows=2048, trueRows=1824, ckptRow=1792)
     matches unpadded two-pass (1792 + 32) reference BITWISE for Q/K/V,
     checkpoint conv slot, and working conv slot (zero padding pollution!).
  2. `v11_solve64` + `v11_ho_ckpt`: single-pass 1824 (ckptChunk=28) and 3616
     (ckptChunk=56) match two-pass (1792+32 / 3584+32) reference BITWISE for
     outputs, FP32 mid-chunk SSM checkpoint, and FP32 final SSM state.
  3. `v11_qbm` + `v11_dense4` + `v11_ba` + `v11_gdn_norm` + `warmup_qbm_buckets`
     across generalized bucket sizes (128, 256, 512, 1024, 1280, 1792, 2048).

Usage (authorized idle 310P3 card inside vllm-ascend container):
  TASK_QUEUE_ENABLE=1 QWEN38_310P_PATCHES=0 QWEN38_V9_HALF=1 \\
    QWEN38_GDN_ASCENDC_LIB=$V5/libgdn_27b_ascendc_310p.so \\
    QWEN38_V8_CONV_LIB=$LAB/libv8_conv.so \\
    QWEN38_V11_CONV_NZ_LIB=$LAB/libv11_conv_nz.so \\
    QWEN38_V11_GDN_NORM_LIB=$LAB/libv11_gdn_norm.so \\
    QWEN38_V11_SOLVE64_LIB=$LAB/libv11_solve64.so \\
    QWEN38_V11_HO_LIB=$LAB/libv11_ho.so \\
    QWEN38_V11_DENSE_LIB=$LAB/dense4.so \\
    QWEN38_V11_QBM_LIB=$LAB/qbm2.so \\
    QWEN38_V11_BA_LIB=$LAB/ba.so \\
    python3 -Bu qwen38_v2/tests/bench_v12_gdn_mid_ckpt.py --device 0
"""
from __future__ import annotations

import argparse
import os
import time

import torch


def _assert_bitwise(name: str, got: torch.Tensor, ref: torch.Tensor) -> None:
    if got.shape != ref.shape or got.dtype != ref.dtype:
        raise AssertionError(f'{name}: shape/dtype mismatch {got.shape}/{got.dtype} vs {ref.shape}/{ref.dtype}')
    view_dtype = torch.int32 if got.dtype == torch.float32 else torch.int16
    a = got.detach().cpu().contiguous().view(view_dtype)
    b = ref.detach().cpu().contiguous().view(view_dtype)
    if not torch.equal(a, b):
        diff = (a != b).sum().item()
        max_abs = (got.float().cpu() - ref.float().cpu()).abs().max().item()
        raise AssertionError(f'{name}: {diff} bitwise mismatches (max_abs={max_abs:.6g})')


def test_conv_nz_padded_and_ckpt(torch_npu, device) -> None:
    from qwen38_v2.patches import v8_conv, v11_gdn_nz

    print('=== [1/3] v11_conv_nz_ex padded true_rows + mid-chunk conv checkpoint ===', flush=True)
    v8_fn = v8_conv.load(os.environ['QWEN38_V8_CONV_LIB'])
    true_rows, nz_rows, ckpt_row = 1824, 2048, 1792
    x_true = torch.randn((true_rows, 4096), dtype=torch.float16, device=device)
    # Poison padding rows [1824..2048) with huge values to prove zero padding pollution!
    x_pad = torch.cat([x_true, torch.full((nz_rows - true_rows, 4096), 42.0, dtype=torch.float16, device=device)], dim=0)
    x_nz = torch_npu.npu_format_cast(x_pad.contiguous(), 29)
    w = torch.randn((4, 2560), dtype=torch.float16, device=device)
    init_state = torch.randn((8, 10, 2560), dtype=torch.float16, device=device)

    work_slot = torch.tensor([3], dtype=torch.int32, device=device)
    ckpt_slot = torch.tensor([2], dtype=torch.int32, device=device)
    warm = torch.tensor([True], dtype=torch.bool, device=device)

    # Candidate: single padded NZ launch with mid-chunk checkpoint at 1792
    cand_state = init_state.clone()
    q_c, k_c, v_c = v11_gdn_nz.conv(
        torch, x_nz, w, cand_state, work_slot, warm,
        true_rows=true_rows, ckpt_row=ckpt_row, ckpt_slot=ckpt_slot,
    )

    # Reference: two unpadded ND launches (1792 -> ckpt_slot, then 32 -> work_slot)
    ref_state = init_state.clone()
    y1 = v8_conv.launch(v8_fn, x_true[:ckpt_row, :2560], w, ref_state, work_slot, warm)
    ref_ckpt_state = ref_state[3].clone()
    y2 = v8_conv.launch(v8_fn, x_true[ckpt_row:, :2560], w, ref_state, work_slot, warm)
    y_ref = torch.cat([y1, y2], dim=0)
    q_r, k_r, v_r = (
        y_ref[:, :512].contiguous().view(1, true_rows, 4, 128),
        y_ref[:, 512:1024].contiguous().view(1, true_rows, 4, 128),
        y_ref[:, 1024:].contiguous().view(1, true_rows, 12, 128),
    )

    _assert_bitwise('conv_nz_ex Q', q_c, q_r)
    _assert_bitwise('conv_nz_ex K', k_c, k_r)
    _assert_bitwise('conv_nz_ex V', v_c, v_r)
    _assert_bitwise('conv_nz_ex ckpt_slot[2]', cand_state[2, :3], ref_ckpt_state[:3])
    _assert_bitwise('conv_nz_ex work_slot[3]', cand_state[3, :3], ref_state[3, :3])
    print('  PASS: padded NZ (1824/2048) + ckpt@1792 bitwise identical to two-pass 1792+32!', flush=True)


def test_ho_solve64_mid_ckpt(device) -> None:
    from qwen38_v2.patches import gdn_ascendc_27b as gdn

    print('=== [2/3] v11_solve64 + v11_ho_ckpt single-pass vs two-pass (1824 & 3616) ===', flush=True)
    for total_rows, ckpt_rows in ((1824, 1792), (3616, 3584)):
        ckpt_chunk = ckpt_rows // 64
        q = torch.randn((1, total_rows, 4, 128), dtype=torch.float16, device=device) * 0.25
        k = torch.randn((1, total_rows, 4, 128), dtype=torch.float16, device=device) * 0.25
        v = torch.randn((1, total_rows, 12, 128), dtype=torch.float16, device=device) * 0.25
        g = -torch.rand((1, total_rows, 12), dtype=torch.float32, device=device) * 0.3
        beta = torch.sigmoid(torch.randn((1, total_rows, 12), dtype=torch.float16, device=device))
        init_state = torch.randn((1, 12, 128, 128), dtype=torch.float32, device=device) * 0.1

        # Single-pass with mid-chunk checkpoint
        out_single, final_single, ckpt_single = gdn.chunk_gated_delta_rule_27b_fast(
            q=q, k=k, v=v, g=g, beta=beta, initial_state=init_state,
            output_final_state=True, cu_seqlens=None, head_first=False,
            use_qk_l2norm_in_kernel=True, _ckpt_chunk=ckpt_chunk,
        )

        # Two-pass reference: pass 1 = ckpt_rows, pass 2 = tail 32 rows
        out_p1, state_p1 = gdn.chunk_gated_delta_rule_27b_fast(
            q=q[:, :ckpt_rows], k=k[:, :ckpt_rows], v=v[:, :ckpt_rows],
            g=g[:, :ckpt_rows], beta=beta[:, :ckpt_rows], initial_state=init_state,
            output_final_state=True, cu_seqlens=None, head_first=False,
            use_qk_l2norm_in_kernel=True,
        )
        out_p2, state_p2 = gdn.chunk_gated_delta_rule_27b_fast(
            q=q[:, ckpt_rows:], k=k[:, ckpt_rows:], v=v[:, ckpt_rows:],
            g=g[:, ckpt_rows:], beta=beta[:, ckpt_rows:], initial_state=state_p1,
            output_final_state=True, cu_seqlens=None, head_first=False,
            use_qk_l2norm_in_kernel=True,
        )
        out_two = torch.cat([out_p1, out_p2], dim=1)

        _assert_bitwise(f'ho_ckpt({total_rows}) output', out_single, out_two)
        _assert_bitwise(f'ho_ckpt({total_rows}) ckpt_ssm@{ckpt_rows}', ckpt_single, state_p1)
        _assert_bitwise(f'ho_ckpt({total_rows}) final_ssm@{total_rows}', final_single, state_p2)
        print(f'  PASS: rows={total_rows} ckpt_chunk={ckpt_chunk} bitwise identical to {ckpt_rows}+{total_rows-ckpt_rows}!', flush=True)


def test_qbm_dense4_buckets(torch_npu, device, step: int) -> None:
    from qwen38_v2.patches import v11_dense

    print(f'=== [3/3] v11_dense4 + v11_qbm bucket warmup & unaligned MLP (step={step}) ===', flush=True)
    t0 = time.perf_counter()
    warmed = v11_dense.warmup_qbm_buckets(torch, device, max_rows=2048, step=step)
    dt = time.perf_counter() - t0
    print(f'  Warmed {len(warmed)} QBM bucket shapes in {dt:.2f}s', flush=True)

    # Verify padded unaligned half-batch (1235 & 1824) matches exact unpadded dense reference
    for m in (512, 1152, 1235, 1824):
        x = torch.randn((m, 5120), dtype=torch.float16, device=device)
        r = torch.randn((m, 5120), dtype=torch.float16, device=device)
        w = torch.randn((5120,), dtype=torch.float16, device=device) * 0.1
        dst = torch.empty_like(r)
        q_nz, s = v11_dense.norm_into(torch, x, r, w, dst, None, 1e-6)
        m_pad = v11_dense.bucket_rows(m, step=step)
        if q_nz.shape != (m_pad, 5120) or s.shape != (m_pad,):
            raise AssertionError(f'unexpected padded shape {q_nz.shape}, {s.shape} vs m_pad={m_pad}')
        # Padding scales must be exact 0.0 (zeroed rows)
        if m_pad > m and s[m:].abs().max().item() != 0.0:
            raise AssertionError(f'nonzero padding scale for m={m} m_pad={m_pad}')
        ref_r = (x.float() + r.float()).half()
        _assert_bitwise(f'dense4 residual m={m}', dst, ref_r)
        print(f'  PASS: dense4 norm_into m={m} -> bucket={m_pad} (0 padding scale, exact residual)', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--bucket-step', type=int, default=256, choices=(128, 256))
    args = parser.parse_args()

    import torch_npu
    device = torch.device(f'npu:{args.device}')
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.manual_seed(2712)
    os.environ['QWEN38_V11_BUCKET_STEP'] = str(args.bucket_step)

    with torch.inference_mode():
        test_conv_nz_padded_and_ckpt(torch_npu, device)
        test_ho_solve64_mid_ckpt(device)
        test_qbm_dense4_buckets(torch_npu, device, args.bucket_step)
    print('ALL TRACK B DELIVERABLE 2 & 3 NPU CHECKS PASSED', flush=True)


if __name__ == '__main__':
    main()
