# 02 — 256 KB UB Tiling & Verified 310P3 Hardware/CANN Pitfalls

## 1. 256 KB UB Tiling & Vector Micro-Architecture

- **Static UB arena + compile-time budget checks**: Carve a single `TBuf` with 32-byte aligned offsets and add `static_assert(...)` checks against `256 * 1024` bytes. On `dav-m200`, keeping working sets resident in UB avoids GM spill and makes 8-core fusion profitable even at small batch sizes.
- **Double-buffered MTE2/MTE3**: Ping-pong input/output tiles (`EVENT_ID0` / `EVENT_ID1`) so DMA fetches overlap Vector compute and Cube `Mmad`. Avoid `PipeBarrier<PIPE_ALL>()`; use fine-grained `PipeBarrier<PIPE_V>()` and `HardEvent` pairs (`MTE2_V`, `V_MTE3`, `V_S`, `S_V`).
- **Scalar-to-vector broadcast without bank conflicts**: Use `Brcb` with `BrcbRepeatParams` and `srcBlkStride=0` `MulAddDst` (see `gdn_27b_ascendc_310p.cpp` and `v11_attention_prefill.cpp`) instead of scalar fill loops.
- **Keep free UB for state stacks**: When UB utilization leaves headroom (e.g., `149 / 256 KiB` in GDN decode), store tree parent states (`3 × 32 KiB = 96 KiB`) directly in UB for zero extra GM traffic (`v12` DDTree).

## 2. Silent Correctness Bugs Unique to 310P3 / CANN 9.3

| Trap | Exact Failure Mode | Verified Fix |
|---|---|---|
| **Sub-32B `.copy_()` overwrite** | `torch_npu` rounds `aclrtMemcpyAsync` up to a 32-byte multiple on contiguous slices with `byte_len % 32 != 0`, silently corrupting up to **31 adjacent bytes** after the slice. | Pad destination to 32B alignment, or use `index_copy_` / `index_put_` on a 32B-aligned pre-zeroed buffer. |
| **Cube FP32 silent downgrade** | Calling Cube matmul on FP32 tensors on `dav-m200` silently executes in FP16, destroying slow-decay GDN triangular solves or high-dynamic-range projections. | Run precision-critical small triangular solves / reductions in Vector FP32 (`v11_solve64.cpp`, `gdn_27b_ascendc_310p.cpp`) or scale-absorb before FP16 Cube. |
| **Stock `npu_add_rms_norm` zeroing / missing quant op** | `npu_add_rms_norm_dynamic_quant` has **no binary on 310P3** (`EZ9999`), and stock `npu_add_rms_norm` on `[8, 5120]` silently outputs **all zeros**. | Always use native `dav-m200` Ascend C++ fused `add_rmsnorm_quant` (`dense_attn_27b_ascendc_310p.cpp`, `v11_dense4.cpp`). |
| **GDN op ignores `as_strided` `stride(0)`** | `npu_causal_conv1d_310` and `npu_recurrent_gated_delta_rule_310` ignore non-contiguous `stride(0)` on shared cache pools, producing garbage from decode step 2 onward. | Allocate dedicated contiguous per-layer GDN state tensors (`qwen4/patches/register_qwen4_310p.py`) or handle explicit `state_stride` in custom Ascend C. |
| **`profile_run` uninitialized `torch.empty` NaN (`0x26`)** | When `skip_attn_for_dummy_run=True`, attention/GDN ops skip writing `torch.empty` outputs. Recycled allocator pages under online W8A8 + ViT warmup contain FP16 NaN patterns (`0x7E00..0x7FFF`), crashing `eagle_head` `RmsNorm` with `retCode=0x26` / async `Transpose errno:361001`. | Zero dummy/profile hidden states before `eagle_head.propose` (`qwen4/patches/runtime_opt_310p.py`) and zero temporary conversion buffers + `empty_cache()`. |
| **`aclnnInplaceIndexFill` rejects `DT_INT32`** | In-place `index_fill_` on `int32` buffers fails on 310P3 CANN. | Use pre-zeroed 32B-aligned buffers with `index_copy_` (`qwen38_v2/patches/suffix_decoding_27b.py`). |

## 3. Silent Performance Killers (AICPU Fallbacks)

- **2D fancy indexing `tensor[a, b]`**: Falls back to slow AICPU `aclnnIndex` (~10× slower). Rewrite as 1D `as_strided` view + `index_select(0, flat_idx)` / `index_copy_` to hit AI Core MTE hardware DMA `GatherV2` (cut Qwen4 10-layer QSA from `51.8 -> 13.7 ms/step` in `qwen4/patches/qsa_310p.py`).
- **Fragmented per-page H2D loops**: Issuing thousands of small per-page H2D copies (e.g., 312 fragmented pages × 16 layers × K/V = `9,984` launches) triggers a host launch storm (`2,480.6 ms`). Stage into one contiguous pinned H2D transfer followed by a single 1D `index_copy_` scatter (`64.94 ms`, `38.2×` faster in `hicache_27b_310p.py`).
- **Missing `NPU_TOP_K_TOP_P` hardware flag**: `v0.34.0rc1-310p` omitted `NPU_TOP_K_TOP_P` in `hardware_profile.py`, forcing PyTorch full-vocab `248,320` FP32 sort (`+14.1 ms/step`), even though CANN 9.3.0 natively supports `torch_npu.npu_top_k_top_p` (or fuse sampling directly into Ascend C).
- **CPU offline UT environment**: When running CPU-only unit tests under `tests/ut/_310p` or local CI, set `TORCH_DEVICE_BACKEND_AUTOLOAD=0` and never mount host `driver/lib64` (HAL hangs without a physical `/dev/davinci*` device).
