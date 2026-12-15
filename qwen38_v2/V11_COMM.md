# V11 EARLY_AR / LOCAL: opt-in TP4 experiments on isolated node 4

Starting point: [v10 Y](SPRINT_V10.md). No production deployment. Rebuild and recapture in an **authorized isolated** lab only. Leave both switches unset for Y. Neither changes 204800, block sizes, sampling, cache, BA, attention, model weights or FP32 SUM. No expected change to the Q8 graph; recheck replay and short decode before making any claim.

## Where the gaps are

`python3 -B qwen38_v2/scripts/v11_prefill_gaps.py trace/r0/op_summary*.csv` checks the Y/P layout and labels waits at actual consumers. Example: the gap *after* MLP0's down, before MLP1's norm, is at **out1**, not down0. The script also handles overlapped kernel records. Rank 0 of the **profiled P** archive, in ms (agrees to 1 ns with `cycles.json`):

| window | span | kernel union | uncovered |
|---|---:|---:|---:|
| lead | 81.550 | 8.287 | 73.263 |
| interiors ×75 | 12078.951 | 9306.125 | 2772.826 |
| cycle 16 ×5 | 1027.293 | 643.853 | 383.441 |
| tail WY32 → final norm | 429.263 | 81.978 | 347.285 |
| LM head, sampling, draft | 26.222 | 11.212 | 15.010 |
| Q8 + draft 1 | 97.197 | 57.671 | 39.526 |
| Q8 + draft 2 | 87.742 | 57.571 | 30.171 |

* Interior: GDN out0/1 709.720/248.569, down0/1 to GDN 137.683/477.348, both downs to full 402.060; full out0/1 343.675/76.560, down0/1 69.615/233.525. Remaining 74.071. Includes dispatch, profiling, skew and synchronization. `task_time` exposes **no** DMA here. Subtracting 216 ms P→G and ~50–100 ms for split output gives ~2.46–2.51 s as a profiled planning proxy, not a measurement of Y or recoverable wall time. P profiling itself added ~1.21 s to client TTFT.
* Lead includes 57.975 initial and 11.577 embedding stalls. Cycle 16: GDN out/down 57.922/66.859, full out/down 25.497/26.241, between steps 97.454, embedding 39.162, remaining 70.257. `cycles.json` does show exposed DMA in lead and transitions; don't label it all Python.
* Tail: 128 AR consumers account for only 100.520 of 347.285 ms; 85.887 before 985 Slice launches, rest scattered. The entire 640.424 ms tail is **not** removable. The last 32 tokens follow the 19,968-token 512-aligned prefix checkpoint. `v7_long_prefill.py` changes budget, not Mamba alignment. Crossing the checkpoint without recording intermediate convolution/SSM state would break prefix correctness; a 3616 block also fails the v9 half-state boundary and eligibility gates. Leave scheduler unchanged.

## Real card microbenchmarks (not TTFT)

Recommendation: try **`SHM_HCCL_V11_LOCAL=1` only** on top of Y. Keep 10 threads, 16 configured tiles, one shared slot, lane gather, 1024 minimum rows; vote 14417936 vs Y's 6029328. `/home/models/q38-v11-commpipe/run9.log`, SHA256 of `libfinal.so` `d6644a9b54a7c569385b5e59cacc558e66b14a27a546602006a10be92f4a3bd2`. Two-seed FP32 pairwise SUM reference, untouched suffix and dispatch counts passed on all ranks. Five ABBA rounds, 16 calls per timed group:

| rows | Y ms/AR | LOCAL ms/AR | change |
|---:|---:|---:|---:|
|1792|3.057|2.800|−8.39%|
|2048|3.400|3.189|−6.22%|

* Skip publishing this rank's quarter; its own SUM reads that contribution from the completed ping-pong DMA buffer. Copy other quarters in 128-byte lanes. Keep SUM and all barriers. Use non-temporal stores only for the gather into the pinned H2D buffer. With the 16-tile config, automatically choose 20 tiles at 1792, 24 at 2048. At 2048 per rank: 20 MiB D2H and 20 MiB H2D, pin→shared copy payload 20→15 MiB, SUM reads 20 and writes 5 MiB, gather copies 20 MiB. The extra SUM store to the local pinned buffer, streaming publication, larger prefetch distance, and 8/9/11 threads did not beat the selected combination. For 4 × 64 layers × 4 ARs at 2048 and 64 × 4 at 1792 the standalone delta would be ~282 ms **before** overlap; do not book that as a TTFT gain.
* Diagnostic `abtrace.log` warm rank 0 means (µs, six calls at 2048, Y): exposed D2H 163, publication copy 884, input rendezvous 110, SUM 1156, sum rendezvous 82, gather 824, exposed H2D 180, barrier 6. DMA workers already overlap CPU work. `--trace` includes only exposed DMA waits and launch, not standalone DMA times. Avoid timing with logging enabled.
* Rejected direct DMA (`run5.log`): all four ranks successfully registered the same SHM output with `aclrtHostRegisterV2` PINNED. Direct ping-pong D2H and H2D over registered SHM, no publication or gather, passed bitwise but 2048 rows regressed 3.421→6.955 ms. Native 1.25 MiB registered H2D 165 µs vs 119 µs `aclrtMallocHost`; 4 async quarter copies with stream sync 1139 µs. No machine configuration changes.
* **Keep `QWEN38_V11_EARLY_AR=0`**. The alternate schedule submits each of four side-stream host callbacks before enqueuing independent work, gates consumers on events, and drains side before return. Before final LOCAL tuning, two seeds, D→K ms/boundary at 4096 and 3584: isolated GDN projection 25.880→26.214 / 22.563→22.750; attention gate+out 25.473→26.084 / 22.387→22.629; `--gdn` including Y convolution, WY, HO and state 29.667→29.872 / 26.645→25.994. All four AR counts and five output tensors matched bitwise, plus conv and SSM state with `--gdn`. Logs `ed*.log`, `ea*.log`, `eg4096b.log`, `eg3584b.log`. The profile-based hope of 200–500 ms was not supported. Full PA still needs both K/V halves; B→full overlap would require splitting the upstream QKV/norm work.

## Isolated verification

From the repo root in the original test image, with `$V5` an absolute v5 package path and >2 GiB free `/dev/shm`, no other TP group. Do not use a live node. The helper requires the verified Kunpeng 920 CPU numbering. `--early` checks all five boundary tensors, two seeds, and actual AR count. Compare one switch at a time.

```bash
set -e
ROOT=$PWD
LAB=$(mktemp -d /tmp/v11comm.XXXXXX)
bash shm_hccl/build_shm.sh shm_hccl/shm_hccl_v8.cpp "$LAB/libcomm.so"
export QWEN38_310P_PATCHES=0 QWEN38_CSRC_DIR="$V5/qwen38_v2/csrc"
export PYTHONPATH="$ROOT/qwen38_v2/patches:$V5/qwen38_v2/patches:${PYTHONPATH:-}"
export SHM_HCCL_V8_PIPE=1 SHM_HCCL_V8_TILES=16 SHM_HCCL_V8_MIN_ROWS=1024 SHM_HCCL_V8_THREADS=10
export SHM_HCCL_V8_SLOTS=1 SHM_HCCL_V8_LANE_GATHER=1 OMP_DYNAMIC=FALSE OMP_THREAD_LIMIT=10 OMP_NUM_THREADS=1
unset SHM_HCCL_V11_LOCAL QWEN38_V11_EARLY_AR
cd "$LAB"
tp4() {
  timeout -k 10s 240s torchrun --nnodes=1 --nproc-per-node=4 --rdzv-backend=c10d \
    --rdzv-endpoint=127.0.0.1:0 --rdzv-id="$(python3 -c 'import uuid; print(uuid.uuid4())')" "$@"
}
tp4 "$ROOT/shm_hccl/bench_v8_rows.py" "$LAB/libcomm.so" --pin-920 --slots 1 --lane-gather --local --rows 1792 2048 --rounds 5 --iters 16
# Repeat separately with --trace --rounds 1 --iters 1 for phase diagnostics.
for kernel in v8_conv v8_merge v10_conv; do
  bash "$ROOT/qwen38_v2/csrc/build_gdn_27b_310p.sh" "$ROOT/qwen38_v2/csrc/$kernel.cpp" "$LAB/lib$kernel.so"
done
export QWEN38_V8_CONV_LIB="$LAB/libv8_conv.so" QWEN38_V8_MERGE_LIB="$LAB/libv8_merge.so"
export QWEN38_V10_CONV_LIB="$LAB/libv10_conv.so" QWEN38_V9_HALF=1 QWEN38_V10_MID_VIEW=1
for n in 3584 4096; do
  tp4 "$ROOT/qwen38_v2/tests/bench_v8_pipeline_edges.py" "$LAB/libcomm.so" --pin-920 --rows "$n" --early --gdn
  tp4 "$ROOT/qwen38_v2/tests/bench_v8_pipeline_edges.py" "$LAB/libcomm.so" --pin-920 --rows "$n" --early
  tp4 "$ROOT/qwen38_v2/tests/bench_v8_pipeline_edges.py" "$LAB/libcomm.so" --pin-920 --rows "$n" --early --attention
done
```

For actual TTFT use the flat v10 Y overlay (updated `v8_pipeline_edges.py`, rebuilt `SHM_HCCL_LIB_PATH`), **not** the above microbench environment. Run Y and each candidate separately with fresh caches and the original cold/QA gates. Inspect `[V11-AR]` and `[shm_v8]` logs, per-rank vote, both graph replays and raw medians. Never sum savings from overlapped windows.
