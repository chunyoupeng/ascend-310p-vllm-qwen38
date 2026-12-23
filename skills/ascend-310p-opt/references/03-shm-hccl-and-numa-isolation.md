# 03 — Host-SHM HCCL Bypass, Kunpeng-920 NUMA & IRQ Isolation

## 1. Why Host-SHM Is Mandatory on 4×310P3

On Kunpeng-920 + Atlas 300I Pro (310P3), PCIe P2P BAR mapping is disabled in hardware/driver:
- Native HCCL / direct card-to-card transfers fail with `drv_devmm_host.ko ret=-14` (`207001`) or SDMA `507013`, or fall back to slow host-staged collectives (`71.47 ms` for 130× decode `all_reduce` = `0.550 ms/op`).
- `aclrtHostRegister` / `aclrtHostRegisterV2` directly on `/dev/shm` either errors (`207000`) or regresses bandwidth (`2048`-row AR regressed `3.421 -> 6.955 ms` in `V11_COMM.md` due to `165 us` vs `119 us` pinned H2D).

## 2. Production Host-SHM Architecture (`shm_hccl_v7.cpp` / `shm_hccl_v8.cpp`)

Replace HCCL inside `NPUCommunicator` with a lock-free POSIX `/dev/shm` ring library (`libcomm_v12.so` built via `bash shm_hccl/build_shm.sh shm_hccl/shm_hccl_v8.cpp "$LAB/libcomm_v12.so"`):

1. **Pinned DMA bounce buffers (`aclrtMallocHost`)**: Achieves `11.83 GiB/s` vs `8.09 GiB/s` unpinned. Keep `SHM_HCCL_PINNED_D2H=1` and raise `SMALL_SLOT_BYTES` to **512 KiB** (covering `B=1 Q=8` `80 KiB`, `B=2 / Q=16` `160 KiB`, and `B=4 M=32` `320 KiB`).
2. **128-byte cache-line alignment + NUMA first-touch**: Each rank faults its own `/dev/shm` pages on its local Kunpeng-920 NUMA node to avoid cross-socket cache-line bouncing.
3. **`V11_LOCAL` + NEON FP32 + `STNP` (`SHM_HCCL_V11_LOCAL=1`)**:
   - Skip publishing the rank's own `1/4` slice into `/dev/shm`; feed it directly from the local pinned D2H buffer into ARMv8.2-A NEON **FP32** accumulators (preserving bit-exact pairwise FP32 SUM order — always keep `SHM_HCCL_FP16_REDUCE=0`).
   - Write final reduced output into the pinned H2D buffer using ARM64 non-temporal stores (`STNP`) to avoid polluting L1/L2 caches.
   - Measured TP=4 138×/step ABBA savings: `80 KiB` `17.489 -> 15.605 ms/step` (`-10.8%`), `160 KiB` `26.45 -> 22.34 ms/step` (`-15.6%`), `320 KiB` `37.025 -> 34.451 ms/step` (`-7.0%`).
4. **Large-packet tiled pipeline (`shm_hccl_v8.cpp`)**: Set `SHM_HCCL_V8_MIN_ROWS=512` (down from 4096) so multi-turn incremental prefill chunks (`512..4096` rows) all hit double-buffered tiled DMA/CPU overlap (`2048` rows: `3.400 -> 3.189 ms/AR`; `1792` rows: `3.057 -> 2.800 ms/AR`).
5. **OpenMP thread scaling**: Keep `SHM_HCCL_OMP_MIN_ELEMS=16384`, `SHM_HCCL_OMP_MAX_ELEMS=65536`, `OMP_THREAD_LIMIT=10` (4 threads for `B=1`, 10 threads for `B=2/4` and large prefill).

## 3. `aclrtLaunchHostFunc` & ACLGraph Safety

- **No eager async raw pointers**: Keep `SHM_HCCL_ASYNC_EAGER=0` in production; raw device pointers passed to `aclrtLaunchHostFunc` in eager mode can be freed by the caching allocator before the host callback executes.
- **No `InferenceMode` TLS on callback threads**: Background `aclrtLaunchHostFunc` C++ threads do not inherit PyTorch `inference_mode` TLS. Any pinned buffer mutated in a host callback (e.g., SHM bounce or PLE `np.take` host lookup) must be allocated under `torch.inference_mode(False)` and written via raw memory / NumPy views (`qwen4/patches/ple_310p.py`).
- **Link flags**: Link `libshm_hccl_v7/v8.so` with `-ltorch_npu -lascendcl` + rpath, and validate on ARM64 with `g++ -O3 -march=armv8.2-a+fp16 -fopenmp shm_hccl/test_v7_q8_team.cpp` and `test_v8_pipe.cpp` across `OMP_THREAD_LIMIT=1,4,10`.

## 4. Kunpeng-920 Physical NPU Mapping & PCIe IRQ Isolation

- **Physical vs logical NPU ID bug**: `v0.34.0rc1` `cpu_binding.py` maps logical ranks `0..3` directly to physical IDs `0..3`, failing when cards occupy `/dev/davinci{0,2,4,6}` or `{1,3,4,6}`. Pin `TP0/1` to NUMA 0 (`CPU 0–31`) and `TP2/3` to NUMA 1 (`CPU 32–63`), and disable cross-socket `extend_numa`.
- **PCIe MSI IRQ affinity (`qwen38_v2/scripts/bind_310p_irq.sh`)**: Bind all 724 310P3 MSI interrupts to reserved cores `0-1, 16-17, 32-33, 48-49`, strictly separated from `SHM_HCCL` OpenMP reduction cores `2-13, 18-29, 34-45, 50-61`.
- **Standalone `torchrun` SHM microbenchmarks**: Inside `--network=none` containers, ensure `hostname` resolves (e.g., `/etc/hosts`) and `CWD` is writable.
