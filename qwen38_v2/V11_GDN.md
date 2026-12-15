# v11 GDN 实验门禁（1 号单卡微测，未发布）

轨迹归因仅基于 2 号 v9 P 的 rank 0 `op_summary_20261215010146.csv` 和源代码；没有 v10 Y 时间线。下表是 P 的大块算子时间，不能当成 Y 的实测值，也不能和空档直接相加。前五块 240 层次、480 半块，尾块 48 个短 WY/HO 及采样、解码另计。

| 大块算子 | 次数 | P 毫秒 | Y 的变化 |
|---|---:|---:|---|
| FP16 BA 的 ND→NZ / MatMulV2 / NZ→ND | 各 240 | 131.539 / 70.106 / 1.813 | 无，布局耗时已在 TransData 内 |
| 卷积权重转置 / 状态转置 | 240 / 960 | 1.358 / 10.347 | 中间状态去掉 480 次、5.072 ms；剩首尾 |
| v8_conv / QKV 三路 Slice / 展平 ConcatD | 480 / 1440 / 480 | 230.657 / 35.849 / 43.227 | v10_conv 换存储，后两项省掉；不是卷积本身减少 79 ms |
| BA 的 Slice / Add / SoftplusV2 / Mul / Sigmoid | 960 / 各 480 | 4.528 / 1.801 / 3.026 / 1.709 / 1.388 | 无 |
| Index / LogicalNot / MaskedFill / Fill / ScatterUpdate | 各 240 | 2.367 / 0.376 / 0.977 / 0.330 / 2.263 | 无；另有包括 BA 的 Cast 1440 次 2.685 ms |
| WY / KK / solve / merge DMA | 480 / 480 / 480 / 1440 | 128.949 / 50.573 / 328.727 / 21.113 | 无 |
| 16、32 合并乘法 / U、W 乘法 | 1920 / 960 | 28.894 / 101.925 | 无 |
| HO / gated RMSNorm quant / int8 ND→NZ | 各 480 | 395.739 / 200.730 / 13.942 | 无 |
| 跨层 QKVZ ConcatD / MLP residual ConcatD | 235 / 320 | 85.603 / 151.819 | Y 无变化，包含 full 层 |

- 3759 个 BMM = 528×7 + 63 个非 GDN。每半块已是批量：KK 为 `[384或336,64,128] × Kᵀ`；合并各两次 `[768或672,16,16]` 和 `[384或336,32,32]`；U、W 两次 `[384或336,64,64] × [同批,64,128]`。小 BMM 之间存在 FP16 舍入、数据依赖。WY 与 solve 之间隔着 KK；若合并必须自己做 Cube 且保证相同舍入。U/W 的 MTE2 比约 .86，盲拼两路矩阵会额外搬数据。
- 2048 半块的 v8_conv 492.8 µs，约 43 GB/s 最低读写量，但向量占比 .987；8 核各 320 列、32 行双缓冲、四次 FP32 MulAddDst 和 SiLU，不是纯 DMA。gated RMSNorm 428.7 µs，约 37 GB/s，V .793、scalar .945，每 4 行 4 次 ReduceMax→V/S→标量倒数；原生支持 NZ，但分散写 32 字节，全部转换只有 13.942 ms。`TensorMove` 16.232 ms 中 10.926 ms 为 attention 大输出、2.557 ms 为整块隐藏态；GDN 的 `[12,128,128]` 和 `[10,2560]` 合计 2.510 ms，不是大块 QKV 切片。
- HO 845.3/740.9 µs，`12` 头分 8 核，4 核各跑 2 头，理论均衡度 75%。每头的 32/28 个 chunk 必须串行；每 chunk 5 个 MM，MAC .077、V .531、scalar .976（计数可重叠），Q/K/W 过 UB 后分 8 路 ND→NZ 入 L1，MM 间串行事件且每次都回 UB，FP32 状态两次半幅更新。按 V 列拆头会重复 QK 和衰减，不能许诺 25% 加速。
- solve 701.9/616.8 µs，scalar .926、V .618。候选把每 64² 矩阵的 420 次标量取数和 Axpy 改成 28 次带步长的向量 MulAddDst，约 147 KiB UB。冻结系数，分奇偶累加、最后相加，保留 FP32。**不能假定** Axpy 和 MulAddDst 的舍入、步距与 CPU 模拟相同；任意位不符立即拒绝。
- 关键路径：P 第二半卷积到输出投影约 4.30/3.62 ms，扣去 Y 已省工作后约 4.11/3.46；独立 AR0 约 3.385/3.081 ms。理想同时开始时每层净收益是第一半节省 d 加 `min(d, max(0, 第二半−AR0))`。实际 host 在排完第二半后才发 AR，不能从 profiler 的尾部空档推断重叠。实际微测外推见下，和提前启动 AR 的收益不应重复计算。直接写 residual 去掉 315 次 149.497 ms（末层不动），但可被 down AR 遮住；两份 QKVZ 视图仅去掉 160 次 D→GDN 共 58.116 ms，C→GDN 75 次 27.486 ms 保留。没有 TP4 实测，不能把这两项按全额计入收益。

## 单卡结果（2026-12-15）

1 号独立容器，原 v5 GDN DSO 只读映射；CANN 9.3.0.P257，dav-m200。`bench_v11_{solve,ho}.py` 均在 device 0，先逐位比四个种子与首尾哨兵，再 ABBA 四轮，每样本 64 次同输入，含同步，两边各 8 样本的中位数。`TASK_QUEUE_ENABLE=1` 为镜像默认；这是两个 DSO 的直接调用，不包括 torch BMM 或通信。原始日志在 1 号 `/home/models/q38-v11-gdn/final-{solve,ho,half,late}.log`。这不是服务测速，也不是满长质量保证。

| 输入 | 2048 行：v5→v11 µs | 1792 行：v5→v11 µs | 按 384+96 次外推毛节省 |
|---|---:|---:|---:|
| solve：384 / 336 矩阵 | 697.44→338.74 | 612.76→296.96 | 168.06 ms |
| HO：32 / 28 chunk | 854.16→677.00 | 752.63→596.53 | 83.02 ms |

- solve 在 Brcb 系数每 8 块插一个 32B 空隙；不加空隙时为 365.84/321.02 µs。HO 只支持单序列、4/12 头、无填充、连续 FP32 初态及 FP32 末态；保留原 Cube 调用和 operand 顺序。用 241 KiB UB，FP32 state 常驻，L1 只更新 FP16 副本，流水预取 W、Q、K、U、g，向量构造因果掩码。初版（无预取、窄广播）731.60/634.95 µs，msprof 的 2048 行 scalar ratio 约 .57（v5 .975），vector .59，MAC .09。最终 SO 的 SHA256 前缀分别为 `9954bb7e`、`010d0a6d`。
- 单算子合计约 251.08 ms 毛节省：第一半约 125.54 ms，第二半另有至多 125.54 ms；后者受上文 overlap 限制，且 host 排队可吃掉两者。绝不能把 251 ms 当作已实现的 TTFT 提升。
- 同时打开新 solve 和 HO 后，`bench_v9_halfstate.py` 两模式均通过，每模式 12 组逐位比对，含 FP16/FP32 完整 SSM、卷积、4096/3584 冷暖、32 尾块。默认普通 whole/split 分别 5.9905/5.1516 ms、5.2682/5.0341 ms；late 模式 6.0317/5.5289 ms、5.2832/5.2563 ms。whole 是**旧整块**而非 Y 两半，故这组差值不计入毛收益。`TASK_QUEUE_ENABLE=0` 下也通过相同两模式逐位检查。
- 另用 `--split-baseline --iters 12 --rounds 4` 在同进程直接对照 Y 两半与新两半，ABBA，完整输出/状态逐位通过；`TASK_QUEUE_ENABLE=1` 时 4096 行 5.7626→5.2494 ms、3584 行 5.2608→5.2359 ms，`TASK_QUEUE_ENABLE=0` 时 6.9239→6.8343 ms、6.9989→7.0163 ms。前者按块数外推约 100 ms，后者约 16 ms。可见主机排队会显著削弱单项加速，不能把单卡独立循环套到服务进程。日志 `sync-y-{0,1}.log`。

`TASK_QUEUE_ENABLE=1` 下，服务与混合算子测试必须每次在 ctypes 调用前重新取 `torch.npu.current_stream().npu_stream` 让 torch_npu 先排空任务队列，不能跨 Torch 操作缓存流指针。上表独立 ABBA 的内层是无中间 Torch 操作的纯 ctypes 循环，原测量复用了流指针，后续脚本改为每次重取以贴近服务；算子间的半块测试及服务本来就每次重取。

## 获授权的隔离测试

在原容器环境的独立副本上，从仓库根执行；`LAB` 为已有 v10 Y 库目录，`QWEN38_CSRC_DIR` 为已有 v5 库目录。勿覆盖服务目录。先单卡，再空闲 TP4。

```bash
set -e
export PYTHONPATH="$PWD/qwen38_v2/patches:$PYTHONPATH" QWEN38_310P_PATCHES=0
export QWEN38_GDN_ASCENDC_LIB="$QWEN38_CSRC_DIR/libgdn_27b_ascendc_310p.so"
export ASCEND_CUSTOM_OPP_PATH=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
export LD_LIBRARY_PATH="$ASCEND_CUSTOM_OPP_PATH/op_api/lib:$LD_LIBRARY_PATH"
for k in solve ho; do
  bash qwen38_v2/csrc/build_gdn_27b_310p.sh "qwen38_v2/csrc/v11_$k.cpp" "$LAB/libv11_$k.so"
  python3 -B "qwen38_v2/tests/bench_v11_$k.py" "$LAB/libv11_$k.so"
done
# 原 Y 的 V8_CONV_LIB、V8_MERGE_LIB、V10_CONV_LIB 保持不变。
export QWEN38_V9_HALF=1 QWEN38_V10_MID_VIEW=1 QWEN38_V11_SOLVE_LIB="$LAB/libv11_solve.so"
export QWEN38_V11_HO_LIB="$LAB/libv11_ho.so"
python3 -B qwen38_v2/tests/bench_v9_halfstate.py
python3 -B qwen38_v2/tests/bench_v9_halfstate.py --late-inputs
python3 -B qwen38_v2/tests/bench_v9_halfstate.py --split-baseline --iters 12 --rounds 4
export SHM_HCCL_V8_PIPE=1 SHM_HCCL_V8_TILES=16 SHM_HCCL_V8_MIN_ROWS=1024 SHM_HCCL_V8_THREADS=10
export SHM_HCCL_V8_LANE_GATHER=1 SHM_HCCL_V8_SLOTS=1 OMP_DYNAMIC=FALSE OMP_THREAD_LIMIT=10 OMP_NUM_THREADS=1
for rows in 4096 3584; do
  timeout -k 10s 240s torchrun --nnodes=1 --nproc-per-node=4 --rdzv-backend=c10d \
    --rdzv-endpoint=127.0.0.1:0 --rdzv-id="$(python3 -c 'import uuid; print(uuid.uuid4())')" \
    qwen38_v2/tests/bench_v8_pipeline_edges.py "$LAB/libgather.so" --pin-920 --rows "$rows" --no-cat
done
```

整机仅在上述门禁通过后，按 `SPRINT_V10.md` 的 Y 和本分支补丁，每次加一项、所有 rank 一致并重新捕图：`QWEN38_V11_SOLVE_LIB` 和 `QWEN38_V11_HO_LIB` 绝对路径、`QWEN38_V11_RESIDUAL_INTO=1`、`QWEN38_V11_QKVZ_VIEWS=1`。最后一项复用三层 opaque op 传递视图，但保持 `QWEN38_V9_LOOKAHEAD=0 QWEN38_V10_SPLIT_Z=0`，完整 FP16 BA 一次，首半不提前消费；拒绝时只回退未修改状态的后缀。`RESIDUAL_INTO` 绕过 `pipe.mlp`；与其他 MLP 或 EARLY_AR 优化独立测试，不能假设可叠加。全部 unset 为基线。单卡检查不替代冷测、状态/短题一致性、召回及解码速度验证。

## v11-B：直接消费和写出 NZ（单卡门禁）

1 号 TQ1 `bench_v11_gdn_nz.py`（ABBA 三轮，每样本 32 次，含 Python 派发）：

| µs | 2048 | 1792 |
|---|---:|---:|
| 卷积：v10 ND → 新 NZ | 503.55→512.31 | 443.71→448.76 |
| 门控量化：v5 ND → v5 NZ 输出 | 431.14→449.00 | 378.52→389.74 |
| 新门控量化：ND→ND / ND→NZ / NZ→NZ | 380.10 / 383.24 / 384.40 | 335.41 / 338.47 / 338.81 |

- 卷积 Q/K/V、冷暖缓存全部逐位；门控 sigmoid / SiLU、INT8 输出与 FP32 scales 全部逐位。另用 `bench_v9_halfstate.py --late-inputs --nz-inputs` 检查主半块两份独立 QKVZ（维度 4096 时）、正常 ND（维度 2560 时），含 solve+HO、FP32 交接、尾块和所有缓存 12 组通过。未在单卡模拟 TP4 的 SHM 语义，服务集成仍须另验。
- `v11_conv_nz.cpp` 读取 `[256,M,16]` 前 160 条；`v11_gdn_norm.cpp` 读取后 96 条或普通 ND Z 视图，每组四行打包写 `[48,M,32]` INT8。保留原先的平方折叠顺序、FP32 除法、FP16 中间舍入及最终 CAST_ROUND。两个 DSO 分别 `551efd59`、`2d9638fd`。1 号日志 `gdn-nz.log`、`half-nz.log`。

```bash
# 在上述 v11 单卡隔离环境里，沿用 V8、V10、V11 两个原内核的库变量
export TASK_QUEUE_ENABLE=1 QWEN38_V11_QKVZ_NZ=1
for k in gdn_norm conv_nz; do
  bash qwen38_v2/csrc/build_gdn_27b_310p.sh "qwen38_v2/csrc/v11_$k.cpp" "$LAB/libv11_$k.so"
done
export QWEN38_V11_GDN_NORM_LIB="$LAB/libv11_gdn_norm.so" QWEN38_V11_CONV_NZ_LIB="$LAB/libv11_conv_nz.so"
python3 -B qwen38_v2/tests/bench_v11_gdn_nz.py
python3 -B qwen38_v2/tests/bench_v9_halfstate.py --late-inputs --nz-inputs
```

服务整合条件：需要同版本 `v11_dense.qbm`、`gdn_out`、`ba_norm_into`，及集成补丁对 `v9_pipeline._run` 调用 `gdn_out`、`v8_pipeline_edges.schedule` 按真实 NZ 格式匹配 AR 和 MLP；不能只开 GDN 开关。设 `QWEN38_V11_QKVZ_VIEWS=1 QWEN38_V11_DENSE=1 QWEN38_V11_DENSE_NZ_AR=1 QWEN38_V11_GDN_NZ=1 QWEN38_V11_QKVZ_NZ=1`，关闭 V9_LOOKAHEAD、V10_SPLIT_Z、EARLY_AR。仅在 32 个 D→GDN 内部边界用完整的两份 NZ 半块，其他输入仍为 ND。可选 `QWEN38_V11_BA=1 QWEN38_V11_BA_LIB=/absolute/ba.so QWEN38_V11_DENSE_NZ_DOWN=0` 用配套融合 BA 生成 `[M,32]`，取前 24 列，不再调用整块投影；此时不能向需要旧 FP16 carrier 的代码回退。

## v11-C：Fused-BA 前瞻，默认关闭

在完整 v11-B、`TASK_QUEUE_ENABLE=1`、`V10_SPLIT_Z=0`、`DENSE_NZ_DOWN=0` 与 `EARLY_AR=0` 基础上，仅加 `QWEN38_V9_LOOKAHEAD=1`。保留 `QWEN38_V11_QKVZ_VIEWS=1`、`QWEN38_V11_BA=1`、`QWEN38_V11_QKVZ_NZ=1`。必须同时更新 `v9_lookahead.py` 和合并版 `v9_pipeline._run.project` 顶部的两行 `project0` 复用逻辑，不能用未合并的 `v9_pipeline` 整份覆盖 NZ-AR 版。日志 `[V11-AHEAD]`。老的 v9 非融合前瞻路径不变。

`ba_norm_into` 已把本半块的 FP16 BA 写到 `[T,32]` 独立行区间，因此 `_FusedAhead.stage` 只读已初始化的 `ba[span,:24]`，先执行下一层的低半块和本地输出投影，前一层高半块的最后一次归约后再绑定高半块输入。跨层仅保留当前 opaque group 中的 NZ 输出，不复用旧状态、不移动任何 AR、不跳过输出。D、B 两个消费者都要复用 `project0`。拒绝时终止，不能在卷积状态已写后重放。

1 号单卡 `python3 -B qwen38_v2/tests/bench_v11_fused_ahead.py`，需与上述 v11-B 相同的库环境、`QWEN38_310P_PATCHES=0`、匹配的 `v11_dense.py`。4096/3584 两种长度、两种种子、冷热状态、计时后重复共 12 组，post residual、FP16 BA、两半 GDN 输出、FP32 中间状态、两个 NZ 投影、全卷积和全 FP32 SSM 均逐位相同。ABBA 从合成的已归约 ND MLP 输出开始，旧/新不加延迟分别 9.574/9.611 和 8.430/8.473 ms。用主机 sleep 3.189/2.800 ms 模拟阻塞时分别 14.408/14.314 和 11.647/11.733 ms；不模拟真实 SHM 和前半 MLP 排队，不能作为 TP4 加速依据。单卡日志 `ahead.log`。实际收益必须在有前序 MLP 排队、侧流通信和主机派发开销的端到端服务上另测。

## solve64：融合 FP16 block-doubling 合并（单卡门禁）

仅对 2048/1792 的无填充 B1 半块，`QWEN38_V11_SOLVE64_LIB` 设为独立库的绝对路径。保留原 `QWEN38_V11_SOLVE_LIB`、`QWEN38_V8_MERGE_LIB` 和所有 v11-C0 其它配置。检查 `[V11-SOLVE64] loaded`；此时不再期待 `V8-MERGE 384/336`。尾块等形状不变。未设置时完全沿用旧路径。

`v11_solve64.cpp` 复用原 FP32 对角解和 FP16 Cube。两个独立 K=16 的左操作数竖排、右操作数横排，以一次 M=32 N=32 K=16 乘法取得两个对角输出，丢弃交叉项；从 NZ 偏移 0、768 取值，先转回 FP16 后再做第二次乘法。K=32 合并顺序不变。一次发射写出完整逆矩阵，省去每半块 3 次 v8 pack/scatter、4 次小 BMM 和相关主机队列刷新，不能删除前面的 KK 或后面的 U/W 两次 BMM。

```bash
# 在本节前面的 v11-B 单卡环境里，使用同版本 v11_solve.cpp 与 gdn_27b_ascendc_310p.cpp
export TASK_QUEUE_ENABLE=1 QWEN38_V11_SOLVE64_LIB="$LAB/libv11_solve64.so"
bash qwen38_v2/csrc/build_gdn_27b_310p.sh qwen38_v2/csrc/v11_solve64.cpp "$QWEN38_V11_SOLVE64_LIB"
python3 -B qwen38_v2/tests/bench_v11_solve.py "$QWEN38_V11_SOLVE64_LIB" --fused64
python3 -B qwen38_v2/tests/bench_v9_halfstate.py --compare64 --iters 12 --rounds 4
python3 -B qwen38_v2/tests/bench_v9_halfstate.py --late-inputs --nz-inputs
```

1 号 TQ1，SO SHA256 前缀 `c7f77c04`。`s64.log` 384/336 各 4 种输入，完整 FP16、两端哨兵逐位；旧 solve+v8 merge → 单核融合 965.37→375.43、984.97→329.24 µs（含 Python）。`half-s64.log` 同两半、仅替换 solve+merge，4096/3584 分别 5.3393→4.4825、4.9935→3.9427 ms，折算 240 个层次约 215 ms；`half-s64-nz.log` 另过整块对照和 NZ 输入，两套各 12 组完整输出、SSM 和卷积缓存逐位通过。不是 20K 首字成绩，整机重叠和主机排队仍会影响收益。
