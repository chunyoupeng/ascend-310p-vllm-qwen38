# 01 — Ascend C (`dav-m200`) Build & Cube+Vector (`Mmad`) Pipelines

## 1. Direct `bisheng` Compilation (No CANN Custom-Op Packaging Overhead)

On `v0.34.0rc1-310p` (CANN `9.3.0`), compile standalone `.so` libraries directly with `bisheng` and launch kernels via `ctypes` or a thin C++ wrapper on the live NPU stream:

```bash
bisheng -xcce -std=c++17 --cce-aicore-arch=dav-m200 -O2 -fPIC -shared \
  kernel.cpp \
  -I"${ASCEND_HOME_PATH}/include" \
  -L"${ASCEND_HOME_PATH}/lib64" -lruntime -lascendcl \
  -o libmy_kernel.so
```

- **Host-to-device stream rule (`TASK_QUEUE_ENABLE=1`)**: Never cache `npu_stream` across steps when mixing `torch_npu` ops and raw `ctypes` kernels. Always query `int(torch.npu.current_stream().npu_stream)` right before each launch so PyTorch's async task queue flushes pending launches in order.
- **`__aicore__` integer-to-float gotcha**: On `dav-m200`, casting `uint32_t` directly to `float` can miscompile or hit unsupported scalar conversion paths. Always cast `uint32_t -> int32_t -> float`.
- **Single-node ACLGraph capture**: Launch kernels with `kernel<<<blockDim, nullptr, stream>>>(...)` on `torch.npu.current_stream()`. Avoid host-side `aclrtSynchronizeStream` or dynamic `.item()` reads inside the forward path; handle dynamic lengths/padding on-device so the entire op records as one ACLGraph node.
- **`torch.compile(fullgraph=True, dynamic=True)` cleanliness**: Preload `.so` handles and static boolean flags in post-import hooks, wrap custom launches in opaque `PrivateUse1` custom ops (`direct_register_custom_op`), and never inspect `os.environ`, `os.path`, or branch on `SymInt` shapes inside traced Python forward methods.

## 2. Hand-Written Cube + Vector (`L1 -> L0A/L0B -> Mmad -> L0C -> UB`)

Unlike pure AIV vector kernels, `dav-m200` unifies Cube and Vector inside each of the 8 AI Cores. Writing custom Cube+Vector hybrid kernels eliminates closed-source `MatMulV2` / `aclnn` epilogue boundaries and `TransData` format conversions:

- **Buffer hierarchy & static assertions**: Assert on-chip capacities at compile time against `dav-m200` limits:
  - UB: `<= 256 KiB`
  - L1 (`TPosition::A1` / `TPosition::B1`): `<= 1,024 KiB`
  - L0A / L0B (`TPosition::A2` / `TPosition::B2`): `<= 64 KiB` each
  - L0C (`TPosition::CO1`): `<= 256 KiB`
- **Minimum hardware Cube tile**: `MP = 16` rows, `NT = 16` (FP16) or `32` (INT8) inner K-fractals. When decode runs `Q = 8` (DFlash2 `1+7`), `MP = 16` pads the bottom 8 rows; extending `M=8 -> M=16` (`B=2` or 16-node tree) adds only `~2.5 us` on `gate_up` (`265.7 -> 268.2 us`) because the Cube hardware tile is already paid for (`qwen38_v2/csrc/v5_mm.cpp`).
- **Sync sequence**: `DataCopy` (`GM -> L1`, `MTE2`) -> `LoadData` (`L1 -> L0A/L0B`, `MTE1`) -> `SetFlag/WaitFlag<MTE1_M>` -> `Mmad` (`Cube`, INT8×INT8->INT32 or FP16×FP16->FP32) -> `SetFlag/WaitFlag<M_MTE1>` / `M_V` -> `DataCopy` (`L0C -> UB`) -> Vector dequant/softmax/gate -> `MTE3` writeback.
- **Proven patterns in this repo**:
  - `qwen38_v2/csrc/v5_mm.cpp`: Direct W8A8 `FRACTAL_NZ` (fmt=29) projection (`M=[8,16,32]`) with per-row FP32 dequant and zero weight repack.
  - `qwen38_v2/csrc/v11_attention_prefill.cpp` & `v4_attention_split.cpp`: Full-custom NZ64 paged FlashAttention (prefill & split-KV decode) with FP32 online softmax, exact causal + tail-page bitmasking, and Quest Top-256 page-envelope sparsity.
  - `qwen38_v2/csrc/gdn_27b_ascendc_310p.cpp` & `v11_ho.cpp`: Fused Cube `Mmad` FwdH + FwdO keeping recurrent state `H[128,128]` resident in L1 (`184 KiB < 1 MiB`) and writing mid-chunk Mamba checkpoints without kernel interruption.
  - `qwen4/csrc/prefill_ascendc_310p.cpp` & `qsa_ascendc_310p.cpp`: QSA Cube4 prefill & compressed-block indexer kernels.

## 3. Zero-`TransData` `FRACTAL_NZ` (fmt=29) Strategy

- **Decode (`T <= 64`)**: Emit `FRACTAL_NZ` INT8 directly from fused norm/SwiGLU/attn-out Ascend C kernels into `torch_npu.empty_with_format(..., acl_format=29)`, eliminating `208` redundant `TransData` conversions per step (`-1.76 ms/step` on Qwen3.8-27B).
- **Prefill (`QuantBatchMatmulV3`)**: `aclnnQuantMatmulV4` / `aclnn` wrappers force a post-op `NZ -> ND` conversion. To keep outputs in `FRACTAL_NZ` for the next fused kernel, call `aclopCompileAndExecute("QuantBatchMatmulV3")` with `aclSetTensorStorageFormat(ACL_FORMAT_FRACTAL_NZ)` (`qwen38_v2/csrc/v11_qbm.cpp`).
- **JIT bucketing**: `aclopCompileAndExecute` JIT-compiles per distinct `M` and requires a **writable working directory** (`CWD`) for CANN JIT artifacts. Bucket arbitrary incremental prefill lengths up to multiples of `256` rows (only 16 discrete shapes up to 4096), warm them up once at startup into an isolated cache directory, and mask/truncate padding rows before GDN recurrence and KV writes so padding never contaminates state.
