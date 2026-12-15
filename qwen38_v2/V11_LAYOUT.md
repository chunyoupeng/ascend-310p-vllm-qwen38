# V11：大行 W8A8 布局探针（单卡实测）

没有改生产补丁、默认环境或图捕获。以下是 **v9 P** 的单 rank 采集，不是 Y 的计时，也不是可直接相加的 TTFT 收益。复算：

```bash
python3 -B qwen38_v2/scripts/v11_transdata.py trace/r0/op_summary*.csv > layout.json
```

`transdata` 逐组保留 API、完整物理形状、类型、格式和同流相邻操作（不是张量 ID；SHM 不可见）。`qbm` 用两个操作数的形状区分投影，并核对同流同 API 相邻转换的方向。全请求 **6186 次 / 1372.880821 ms**；其中 2815 次 `aclnnQuantMatmulWeightNz` 内部 `QuantBatchMatmulV3` 共 2567.549374 ms，全部 INT8 NZ×NZ → FP16 NZ，2431 次有输入转换、全部有输出转换。384 次无输入转换的是小行 NZ 激活，不能据此证明大行行为。格式 29：[K/32,M/16,16,32] INT8、[N/16,M/16,16,16] FP16（M 对齐 16；尾行须上取整）。

|大行投影|次数|ND→NZ ms|MM ms|NZ→ND ms|数据流（不一定相邻）|
|---|---:|---:|---:|---:|---|
|gate_up|640|106.893|1131.424|313.184|post norm → SwiGLU|
|down|640|72.752|571.870|219.707|SwiGLU → SHM|
|out|560|18.768|269.391|237.414|GDN 480 / full 80 → SHM|
|qkvz|475|89.383|408.619|110.044|input norm → GDN|
|qkv_gate|80|29.653|121.921|37.104|input norm → QKV/RoPE|
|BA（FP16，非 QBM）|240|131.539|—|1.813|input norm FP16 → GDN|

大行 INT8 输入 1195 次来自 dense norm（225.929 ms），640 次 SwiGLU（72.752），480 次 GDN gated（13.942），80 次 full gate（4.826）。Y 中 15/16 full 层的 out 按行分半，五块共 75 次整行变 150 次半行，其他转换没有被 Y 的卷积/状态优化直接删除。Y 的绝对时长必须另采。切 `QWEN38_QUANT_NZ=1` 既不能控制 MM 输出，也不符合当前 v8 管线 auto 检查；旧 NZ 写回每行每条仅 32 B。

**向量核。** dense norm 共 813.946 ms（gate_up 前 396.208、qkvz 前 309.755、qkv_gate 前 98.106、其他 9.878），SwiGLU 共 463.575 ms（大行 461.608）。2048×5120 的带残差 norm 每元素至少读 4 B、写 3 B，输出 BA 再写 2 B。按 180–200 GB/s，73.4/94.4 MB 的理想下限 367–408/472–524 µs；实际中位 634/663 µs。SwiGLU 2048×4352 至少 44.6 MB，下限 223–248 µs，实际 739 µs。三个对应 vector 占比 85/85/91%，scalar 95/96/97%，MTE2 28/36/18%，MTE3 15/23/5%（计数器重叠）。老核已经用满八核、输入双缓冲、每核常驻权重；成本还包括逐行 V↔S、两次约减/rsqrt、FP32 多步 sigmoid、Cast 及屏障，不能按纯搬运估算。没有证据将差额归因于 UB bank 冲突。

`csrc/v11_dense.cpp` 保持 FP32 运算次序、FP16 残差边界、量化双限幅、FP16 中间值和 CAST_ROUND。B 限定大行，norm 需残差与 1+w；双缓冲、每 4 行打包，NZ 激活一次写 128 B 条带，SwiGLU 按 4 行读 NZ（或 ND）、2 行做 sigmoid。其 UB 253504 B / 262144 B，在 dav-m200 已编译并逐位验证。

## 2026-12-15 单卡验证（3 号机 310P3，CANN 9.3.0.P257）

1. `torch_npu.npu_quant_matmul` 支持大行 NZ INT8 激活，x1 预排布后无输入转换。**没有**控制输出格式的参数。`aclnnQuantMatmulWeightNz` 和 `aclnnQuantMatmulV5` 虽有 `aclTensor* out`，在这里会忽略 NZ 输出格式，仍做 NZ→ND，并将 ND 内容写进标称 NZ 的空间！2048 行五种投影，两个接口共十个反例，均实测 `raw_equal_nd=True`、`raw_equal_nz=False`，按 NZ 读错；不能只看 `get_npu_format`。
2. **可行**：`csrc/v11_qbm.cpp` 的 `aclopCompileAndExecute("QuantBatchMatmulV3")`。必须先建逻辑二维 ND desc，再用 `aclSetTensorStorageFormat(29)` 和 `aclSetTensorStorageShape` 声明物理四维 NZ，三矩阵均同样处理。这两个 API 在该版 CANN 已标 deprecated，但改成四维物理 desc + `aclSetTensorOrigin*` 的反向构造会额外插入两次输入转换和一次输出转换，且结果错误。W 使用物理 [N,K] 的 NZ、`transpose_x2=true`，保持原 FP32 反量化尺度、FP16 输出及算术顺序。必须对照同版 CANN 复测。
3. 单卡 msprof 矩阵测试（`TASK_QUEUE_ENABLE=0`），1792/2048 × 5 投影各 1 次 Torch ND 参考、2+9 次直调。**110/110 次候选都只有 QBM，没有前后 TransData**，每种投影最后的全部元素与参考逐位相同。全导出 50 次 TransData = 10 组 ×（准备 W、准备 X、参考输入、参考输出、验证输出）。不仅要看 `qbm` 的同 API 邻接，还要查独立 `trans_TransData_*`。下表为不同微测进程的同步 host 中位数，含 profiler 开销，不是 TTFT；NZ 数据构造和最后校验不在计时内。

|ms|2048 Torch ND→ND|2048 Torch NZ→ND|2048 aclop NZ→NZ|1792 aclop NZ→NZ|
|---|---:|---:|---:|---:|
|gate_up|2.869|2.665|2.056|1.836|
|down|1.668|1.479|1.096|0.905|
|out|1.104|1.021|0.551|0.494|
|qkvz|1.495|1.354|1.010|0.867|
|qkv_gate|1.401|1.192|0.866|0.777|

**向量核及 MLP 整链。** 参考为生产 v5 DSO 独立副本（SHA256 前缀 `28bf0bf8`），候选 dense2 `5c82892d`、qbm2 `8f9e414f`。1792/2048/3584/4096 行 × 两个种子，残差、可选 BA、INT8、scale、SwiGLU 的 ND/NZ 所有组合均逐位。`TASK_QUEUE_ENABLE=1`，每段 17 次，ABBA，含分配与 dispatch，每次同步的 host 中位数。仅 `norm → gate_up → SwiGLU → down`，最后 down 仍为 Torch ND 输出：

|M|seed 1207，v5→B ms|seed 1208，v5→B ms|
|---|---:|---:|
|2048|6.274→5.383|6.143→5.241|
|1792|5.298→4.742|5.033→4.510|

`bench_v11_mlp.py --cases down edges` 另测出入边界，含下一层 norm、QKVZ 和写回原始 ND 隐藏态，**不含 TP4 SUM**。`edges` 假设 out 上游已有零代价 NZ INT8，故为乐观局部测量。两个种子两种行数逐位通过，但 2048 行完整边界仅节约 0.933/0.797 ms，1792 行 0.567/0.178 ms；不能把 out/down 独立微测的差累加到 MLP。额外试验预取残差降低 NZ 输入 norm 的单核时长，但 TQ1 整链波动甚至负收益，不作为默认选择。仅 `packed_x`/`packed_down` 和 `norm_into(..., packed=True, spill=...)` 提供实验接口，常规返回 ND，未透传 NZ 给不知布局的下游。原始 FP16 SUM 可以按相同排列进行，但必须全 rank 一致，每个半块单独打包，且 DFlash 抽头和下一层均需逻辑 ND 或明确解包。

**TaskQueue 陷阱。** `TASK_QUEUE_ENABLE=1` 下，在 Torch 操作之前缓存 `.npu_stream` 并跨调用复用，可能使直接 ctypes launch 越过队列里的操作。初版基准复现返回张量错误；改为每次 launch 前重新取 `int(torch.npu.current_stream().npu_stream)`，包括 A 侧，再做上述测试通过。禁止为省 Python 开销缓存该值。

## 授权的独占实验环境复现

从仓库根运行；`LAB` 指向独立可写工作目录，`BASE` 是本次实验复制的只读基准库路径。JIT 首次遇到新的 M/K/N 可能花数秒，必须记录启动/预热并在换盐冷测前覆盖所有形状；不以命中缓存的请求冒充冷测。CANN 编译需要可写 cwd 和编译缓存目录。

```bash
export TASK_QUEUE_ENABLE=0
bash qwen38_v2/csrc/build_dense_attn_27b_310p.sh qwen38_v2/csrc/v11_dense.cpp "$LAB/dense2.so"
g++ -std=c++17 -O3 -fPIC -shared qwen38_v2/csrc/v11_qbm.cpp -I"$ASCEND_HOME_PATH/include" \
  -L"$ASCEND_HOME_PATH/lib64" -lacl_op_compiler -lascendcl -o "$LAB/qbm2.so"
p=qwen38_v2/tests/bench_v11_quant_layout.py
python3 -B "$p" --api torch --nz-x
python3 -B "$p" --api aclnnQuantMatmulWeightNz --nz-x
# 以下命令预期失败，用于验证“返回 NZ 标签实际 ND 字节”的反例。另测 --api aclnnQuantMatmulV5。
python3 -B "$p" --api aclnnQuantMatmulWeightNz --nz-x --nz-y
```

```bash
profile=$(mktemp -d)
msprof --output="$profile" --application="python3 -B $p --api aclop --qbm-lib $LAB/qbm2.so --nz-x --nz-y --projection gate_up --rows 2048 --warmup 2 --rounds 9"
python3 -B qwen38_v2/scripts/v11_transdata.py "$profile"/PROF_*/mindstudio_profiler_output/op_summary*.csv
# 依次替换 --rows 1792/2048 和 --projection gate_up/down/qkvz/qkv_gate/out。
python3 -B qwen38_v2/tests/bench_v11_dense.py "$LAB/dense2.so" --baseline "$BASE" --rows 2048 1792 4096 3584 --rounds 31
TASK_QUEUE_ENABLE=1 python3 -B qwen38_v2/tests/bench_v11_mlp.py "$LAB/dense2.so" --qbm-lib "$LAB/qbm2.so" --baseline "$BASE" --rounds 17
```

`patches/v11_dense.py` 只供显式启用的 eager 半块调度调用；`QWEN38_V11_DENSE_LIB`、`QWEN38_V11_QBM_LIB` 必须为上述两库的绝对路径。两种 M 的适配边界、v5 原始图捕获和完整采样质量仍需独立 TP4 回归。不要热切换已捕获的图。

## v11-B/C：BA 融合和 NZ 归约边界

以上 `dense2` 是 v11-A 的历史版本（`f5a9fb8`）。`c017f36` 起 `v11_dense.cpp` 编译为 `dense3`，复用加载 weight 的队列做下一行残差预取。`v11_ba.cpp` 包含该源文件；请将其与 `v11_dense.cpp`、`dense_attn_27b_ascendc_310p.cpp` 放在同一目录。`v11_ba.cpp` 的融合入口与 dense2/dense3 的非 BA 内核分开。试验环境沿用 v11-A 的 `qbm2.so`，**不替换原 v5 库**。

```bash
export TASK_QUEUE_ENABLE=1
bash qwen38_v2/csrc/build_dense_attn_27b_310p.sh qwen38_v2/csrc/v11_dense.cpp "$LAB/dense3.so"
bash qwen38_v2/csrc/build_dense_attn_27b_310p.sh qwen38_v2/csrc/v11_ba.cpp "$LAB/ba.so"
export QWEN38_V11_DENSE=1 QWEN38_V11_DENSE_LIB="$LAB/dense3.so" QWEN38_V11_QBM_LIB="$LAB/qbm2.so"
export QWEN38_V11_DENSE_NZ_AR=1 QWEN38_V11_DENSE_NZ_DOWN=0 QWEN38_V11_EARLY_AR=0
export QWEN38_V11_BA=1 QWEN38_V11_BA_LIB="$LAB/ba.so"
python3 -B qwen38_v2/tests/bench_v11_ba.py "$LAB/ba.so" --dense "$LAB/dense3.so" --qbm "$LAB/qbm2.so" --rounds 12
```

- `experiments/v11/v11_nz_ar.patch` 是**相对 v11-A** 的增量，如对应代码已合入，不要重复应用。B、D 以及由 C 拆分得到的 D 让 `out` 产生 NZ 半块，在同样的连续地址上执行四路同序 FP32 SUM；`verify_pair` 核验两个半块的格式，`packed_x=True` 在 UB 内解包，残差仍为 ND。不能把两半 NZ 当作一个完整 NZ 矩阵。D 路径还支持实验性的 `DENSE_NZ_DOWN`，需从归约产物另行写出真实 ND 隐藏态给 DFlash 抽头。代价高且不与融合 BA 兼容，**保持关闭**。
- `v11_ba.cpp`：把原 FP16 舍入点的归一化值直接从 UB 按 16 行转入 L1；每核常驻 [320,32,16] NZ FP16 权重。Cube 按 1024 的 K 步长累加 FP32，最后转 FP16；仅 24 个有效通道，调用 `split_ba` 前取 `[:, :24].contiguous()`。对照为两次 v11 norm + 全行 `linear`。3 号机 TQ1 两种子 residual、scale、INT8、BA 全部逐位。生产调用包装及输出连续化也计时的 ABBA（12 次）4096 为 2.722→1.871 / 2.720→1.875 ms，3584 为 2.322→1.676 / 2.319→1.684 ms。首次试验 `ba.so` SHA256 前缀 `f99e95dc` 使用了当时的 dense2 包含文件；上述复编 dense3 版本同样通过。
- `v11_c_ba.patch` 是**相对 v11-B** 的增量。`QWEN38_V11_C_BA=1` 额外覆盖 15 个 C→GDN；与组内 D→GDN 的 32 个合计 47/48。第 0 层无前驱且可能没有残差，留原路径。保持自定义算子声明的内部工作区形状：仅前 M×32 个 FP16 元素为 BA 载荷，不能将其当作常规 norm 结果。消费者按与生产者完全一致的首层 metadata 和行数条件读取；后继半块预检拒绝则用尚未变动的原 `(out, post_r)` 重建旧路径的完整输入，不重放已写入的状态。两条实际抽头数据未更改。

### 3 号机 TP4 独立边界（非 TTFT）

沿用 `bench_v8_pipeline_edges.py` 的独占节点、TQ1、`--pin-920`，`V11_BENCH_NZ=1`，V11_LOCAL、lane gather、单槽、10 线程、16 自动分块。这里 GDN 从预制 `core` 开始，使用原 GDN 量化器，不含卷积、注意力或模型。四次归约及五项结果（两个真实抽头、下一层残差、BA 输入、QKVZ）两种子逐位。每个 3 轮，每次 6 个边界；下列是对应中位数 ms：

|输入|行数|D 原布局|N 仅 out NZ 归约|P 另加 down NZ|
|---|---:|---:|---:|---:|
|GDN|4096|24.028|22.475|22.485|
|GDN|3584|21.923|20.986|21.849|
|full gate|4096|25.369|24.634|25.186|
|full gate|3584|23.349|22.041|22.823|

`experiments/v11/v11_c_ba_bench.patch` 仅用于实验目录中的上述 v11-B 基准；设 `V11_BENCH_C_BA=1`、`--attention`，把 BA 输入比对改成实际 BA 输出，固定 N，比较加融合 BA 的 F。6 轮 × 16，4096 为 27.520→25.796 ms，3584 为 23.019→21.764 ms。两种子全部逐位。短测 3 轮 × 6 则分别为 23.081→22.137 和 20.484→21.422，后者反向；不要从这一微测直接外推稳定收益。

### QBM 缓存反例

**保持 `qbm2.so`。** `experiments/v11/qbm_cache.patch` 只用于对照，应用于试验副本的 `v11_qbm.cpp`。在原编译命令上加 `-DV11_QBM_METHOD=1`（`aclopCompile` + `aclopExecuteV2`）或 `=2`（`aclopExecute`），分别输出 `newq1.so` 和 `newq2.so`。`=3` 模式 `aclopCreateHandle` 路线返回 145000，拒绝使用。

```bash
TASK_QUEUE_ENABLE=1 python3 -B qwen38_v2/tests/bench_v11_qbm_cache.py "$LAB/qbm2.so" "$LAB/newq1.so" "$LAB/newq2.so"
```

每种 API 1600 次：8 轮 × 20 批 × 10 个操作，每批末尾同步。门、out、QKVZ 4:4:2，2048 与 1792 行 4:1，轮换完全不同的输入输出地址，两套全元素在前后均逐位。每轮均值的中位数，host 提交/含排空的 wall（µs/操作）：原 155.0/2394、缓存 V2 140.9/2469、缓存 V1 139.2/2599。即使忽略抖动，缓存只少 14–16µs 的 host 开销，绝大部分还可被设备执行遮住；没有端到端收益证据。

## v11-D：dense4 同 ABI 的双行量化

只替换 `QWEN38_V11_DENSE_LIB`，生产 v5、`ba.so`、`qbm2.so`、其他 v11 库和 Python 调度均不改。新文件包含 `v11_dense.cpp`，后者仍包括 `dense_attn_27b_ascendc_310p.cpp`；从同一目录编译。半块 1792/2048 的 ND 或 NZ 隐藏输入、ND 残差、仅 INT8 NZ 激活输出，以及 NZ→NZ SwiGLU 走新核；其他模式仍用原入口。独占实验环境：

```bash
bash qwen38_v2/csrc/build_dense_attn_27b_310p.sh qwen38_v2/csrc/v11_dense4.cpp "$LAB/dense4.so"
TASK_QUEUE_ENABLE=1 python3 -B qwen38_v2/tests/bench_v11_dense4.py "$LAB/dense3.so" "$LAB/dense4.so" --rounds 4 --iters 23
export QWEN38_V11_DENSE_LIB="$LAB/dense4.so"
```

3 号单卡 310P3、TQ1。`dense4.so` SHA256 `0c143977c894b09681ee15b57d745d325eb30c3189245f741d0d07d0c241cc6f`。固定已分配张量，四轮交替 ABBA/BAAB，每次预热 3 个、连发 23 个再同步；下表是每次调用 µs 的中位数，分别列出种子 1207/1208。全部 2 行数 × 2 种子 × 5 路全元素逐位通过，含未加速的两个可选 FP16 输出模式、零行、抵消、极值和遍历所有有限半精度位模式的 gate/X。FP32 行尺度与 INT8、残差一样按原始字节核对。

|路径|2048 dense3 → dense4|1792 dense3 → dense4|
|---|---|---|
|SwiGLU NZ|732.83/742.14 → 673.23/665.87|641.50/641.64 → 561.09/561.17|
|post norm NZ|883.01/870.94 → 708.97/677.40|654.85/653.96 → 540.02/541.23|
|norm ND|664.06/676.57 → 575.60/576.81|557.74/558.23 → 475.38/475.43|

原 2048 核 msprof 的 vec/scalar/MTE2/MTE3 占比分别为 SwiGLU 92/98/52/24%、NZ norm 63/98/51/36%、ND norm 85/97/55/27%，并非单纯缺带宽。新 norm 将两行残差和隐藏值合到每个预取队列项中，减少等待；FP32 加法、FP16 残差边界、平方和归约顺序、rsqrt 和权重运算不变。量化将两行峰值以三层 `WholeReduceMax` 归并，显式跳过索引位，复用 scratch 做半精度中间值；一次 V→S 同步读两个峰值。每 4 行一条 NZ 写队列、每 8 行一次连续尺度写。16 行全宽 FP32 激活仅一份已超 256 KiB UB，不能同时保留原精度和双缓冲。

对正常有限模型值，XP 量化最大绝对值不超过 `peak`；FP32 除法及乘法的舍入不足以把 127 放大到 127.001，因此 ±127 限幅不影响最后 FP16→INT8 的舍入。保留原生 FP32 `Exp`、`Reciprocal` 和上界 40；FP32 中 `1 + exp(-40)` 与更小指数均精确舍入为 1，所以不再执行指数输入的下界裁剪。没有将 FP32 换成低精度近似。按 640/630/170 次大行调用以及 4:1 行数分布估算，分别少 45.08/106.97/15.61 ms，合计 **167.66 ms 毛差**；并行遮蔽、热状态和负载不同，不能从原 TTFT 直接扣除。
