# v11：保持 204800 上下文的 20K 冷首字破 10 秒实验

2026-12-15，单机四张昇腾 310P3 TP4，未发布上线。在 `v10 Y`（4 号机 12.101 s、2 号机 12.187 s）基础上，全程保留 204800 上下文上限、W8A8、FP16 BA 与 KV、FP32 SUM 归约、DFlash2 1+7 与 4096 批预算，未缩短输入、降精度、缓存命中、改成贪心或提前响应头。

## 端到端 20K 冷首字结果

沿用 `SPRINT_V10.md` 同一条含聊天模板 20,000 token 中文输入（消息摘要 `493484e645ce`）、T=0.6、top_p=0.95、top_k=20、seed=6251、关思考。单并发换盐冷测三次，计时从 POST 前到首个非空 `delta.content`，完整结果须为 OK，KV 实算 20,000，缓存命中与抢占均为 0。

| 节点与版本 | 三次首正文（秒） | 首正文中位 | Prefill 中位 | 6 短题解码 |
|---|---|---:|---:|---:|
| 4 / v5 历史基线 | 22.442、22.388、22.333 | 22.388 | 22.324 | 41.97 tok/s |
| 4 / v10 Y 上一轮 | 12.151、12.064、12.101 | 12.101 | 12.037 | 42.47 tok/s |
| 4 / v11-A（FA-I + MLP NZ + solve/HO + comm v11） | 10.576、10.670、10.653 | 10.653 | 10.590 | 42.33 tok/s |
| 4 / v11-B（+ 融合 BA + out/qkvz 全 NZ 链） | 10.367、10.472、10.599（复测 10.432、10.374） | 10.432 | 10.366 | 42.46 tok/s |
| 4 / v11-C0（+ rope.so + B→Full 重叠 + C→GDN BA） | 10.130、10.226、10.241 | 10.226 | 10.161 | 42.37 tok/s |
| 2 / v11-C1（v11-C0 + Fused-BA 前瞻，淘汰） | 10.528、10.629、10.688（冷态 10.483） | 10.629 | 10.566 | 42.03 tok/s |
| 4 / v11-D（+ FA2 + gate + SOLVE64 + dense4） | **9.897、9.994、10.315** | **9.994** | **9.928** | **42.80 tok/s** |
| 2 / v11-D（同配置双机复核） | 10.088、10.311、10.471（热态 10.176） | 10.311 | 10.246 | 41.95 tok/s |

4 号机 `v11-D` 官方三轮中位数 **9.994 秒**（Prefill 中位数 **9.928 秒**，最快单次 **9.897 秒**），相对 `v10 Y` 减少 **2.107 秒（-17.4%）**，相对 `v5` 基线减少 **12.394 秒（-55.4%，2.24 倍提速）**。

连续无间隔运行多轮 20K 时，由于计算密度大幅提高，4 号机 1 号卡和 2 号机 3 号卡会快速升至 80–83°C 并引发约 200–320 ms 的高温降频（体现在 4 号机第 3 轮 10.315 s 与 2 号机第 2/3 轮 10.311/10.471 s）。热态实测 4 号机 10.120 s、2 号机 10.176 s；充分冷却后 4 号机首轮稳定在 9.90 s 级。

## 完整验收与质量证据

4 号机与 2 号机的 `v11-D` 均在同一隔离实例上完整通过 `check_v9_cold.py --baseline` 全部五项验收：换盐隔离与前缀编辑、20K/30K 三点召回及倒序追问（4 号机 20K 召回 10.397 s / 追问 0.584 s，30K 召回 16.982 s / 追问 0.890 s；2 号机 20K 召回 10.366 s / 追问 0.578 s，30K 召回 16.895 s / 追问 0.934 s）、6K/20K 与 4 路客服混跑、B16 在 0/35/120 ms 错峰 96/96，以及 6 条 192 token 短题与 v5 基线 6/6 输出 SHA256、步数和逐位置接受数完全一致（4 号机 42.80 tok/s，2 号机 41.95 tok/s）。合并日志中全部 4 个 rank 均命中全套 v11 标记，零报错、零 `halfstate rejected`。

本地离线回归校验通过 178 项 Python CPU 单元测试及 `g++-16 -O3 -march=armv8.2-a+fp16 -fopenmp shm_hccl/test_v8_pipe.cpp`（1/4/10 线程全过）。

## 核心优化拆解

全注意力（`qwen38_v2/csrc/v11_attention_prefill.cpp`、`v11_rope.cpp`、`v11_attn_gate.cpp`，`qwen38_v2/patches/v11_attn_prefill.py`、`dense_attn_ascendc_27b.py`）：原厂 `PagedAttentionDecoderNzMaskKernel` 在 Block 2–5 向量占比 93.5% 且按整矩形计算，16 层耗 2.67 秒；自研直读 NZ64 分页缓存、精确因果块跳过与 FP32 online-softmax 且交错 `PV0`/`Exp1` 的 `v11fa2.so` 在 5 个形状上全量通过 FP32 参考误差门限（最大绝对误差 0.001055，零未来泄漏），单卡微测压至 1.24 秒（省 **1.43 秒**）。`rope.so` 将 `full_attn_qkv_rmsnorm_mrope` 提速 3.8 倍（省 **98.8 ms**，32/32 逐位一致），`v11gate.so` 将 `full_attn_out_gate_quant` 提速 34%（省 **16.6 ms**，16/16 逐位一致）。

零 TransData 稠密 NZ 链路与融合 BA（`qwen38_v2/csrc/v11_qbm.cpp`、`v11_dense4.cpp`、`v11_ba.cpp`，`qwen38_v2/patches/v11_dense.py`）：通过 `aclopCompileAndExecute("QuantBatchMatmulV3")` 配合 `aclSetTensorStorageFormat(ACL_FORMAT_FRACTAL_NZ)` 绕过 `aclnn` 的强制 ND 输出，在 `gate_up`、`out`、`qkvz` 上实现 12/12 零输入/输出 `TransData` 且逐位一致；`dense4.so` 在 UB 中对 `SwiGLU` 与 `add_rmsnorm_quant`（含直读 NZ 归约输出的 `packed_x`）做多行打包 DMA 与双缓冲（单卡再省 **167.7 ms**，20/20 逐位一致）；`ba.so` 将 47 个 `D→GDN` 与 `C→GDN` 边界的 `FP16 BA` 投影直接融合进 `norm_into`，省去 40 MiB 归一化 FP16 落盘与 `TransData`+`MatMulV2`。

GDN 64×64 单核全融合求逆与直通 NZ（`qwen38_v2/csrc/v11_solve64.cpp`、`v11_ho.cpp`、`v11_gdn_norm.cpp`、`v11_conv_nz.cpp`，`qwen38_v2/patches/v11_gdn_nz.py`、`gdn_ascendc_27b.py`、`v9_halfstate.py`、`v9_lookahead.py`）：`libv11_solve64.so` 在片上单核完成 4 个 16×16 对角求逆与 3 次分块合并，消灭 1,440 次 `v8_merge` 与 1,920 次小 `BatchMatMulV2` 及每半块 3 次 `TaskQueue` 刷新（`halfstate` 双半块实测省 **215 ms**，12/12 全状态逐位一致）；`libv11_ho.so` 优化状态常驻与预取；`libv11_conv_nz.so` 与 `libv11_gdn_norm.so` 打通 `qkvz NZ → conv/norm → out NZ` 无拷贝衔接。

通信与 `B→Full` 边界重叠（`shm_hccl/shm_hccl_v8.cpp`，`qwen38_v2/patches/v11_b_full.py`、`v8_pipeline*.py`、`v9_pipeline.py`）：`SHM_HCCL_V11_LOCAL=1` 保留精确 FP32 SUM 顺序，跳过本地 1/4 拷贝并启用 ARM64 `STNP` 非临时写与 20/24 tile 自动选择（2048 行 3.400→3.189 ms，1792 行 3.057→2.800 ms）；`QWEN38_V11_B_FULL_OVERLAP=1` 通过 8 输出分组算子在 16 个 `GDN→Full` 边界将全注意力前半 `input_layernorm`（NZ INT8 直出）+ `qkv_proj` 重叠进末次 AllReduce 空档（TP4 微测省 **114.7 ms**，完整保留 6 路 DFlash2 抽头）。实测淘汰了 `QWEN38_V9_LOOKAHEAD=1`（+250 ms）、`QWEN38_V11_EARLY_AR=1`、`QWEN38_V11_DENSE_NZ_DOWN=1` 与 `aclrtHostRegister` 直连 SHM。

## 隔离复现（v11-D）

构建全部 v11 库（在 `quay.io/ascend/vllm-ascend:v0.34.0rc1-310p` 镜像内，以仓库根运行）：

```bash
bash shm_hccl/build_shm.sh shm_hccl/shm_hccl_v8.cpp "$LAB/libcomm_v11.so"
bash qwen38_v2/csrc/build_dense_attn_27b_310p.sh qwen38_v2/csrc/v11_attention_prefill.cpp "$LAB/v11fa2.so"
bash qwen38_v2/csrc/build_dense_attn_27b_310p.sh qwen38_v2/csrc/v11_rope.cpp "$LAB/rope.so"
bash qwen38_v2/csrc/build_dense_attn_27b_310p.sh qwen38_v2/csrc/v11_attn_gate.cpp "$LAB/v11gate.so"
bash qwen38_v2/csrc/build_dense_attn_27b_310p.sh qwen38_v2/csrc/v11_dense4.cpp "$LAB/dense4.so"
bash qwen38_v2/csrc/build_dense_attn_27b_310p.sh qwen38_v2/csrc/v11_ba.cpp "$LAB/ba.so"
g++ -std=c++17 -O3 -fPIC -shared qwen38_v2/csrc/v11_qbm.cpp -I$ASCEND_HOME_PATH/include -L$ASCEND_HOME_PATH/lib64 -lacl_op_compiler -lascendcl -o "$LAB/qbm2.so"
bash qwen38_v2/csrc/build_gdn_27b_310p.sh qwen38_v2/csrc/v11_solve.cpp "$LAB/libv11_solve.so"
bash qwen38_v2/csrc/build_gdn_27b_310p.sh qwen38_v2/csrc/v11_solve64.cpp "$LAB/libv11_solve64.so"
bash qwen38_v2/csrc/build_gdn_27b_310p.sh qwen38_v2/csrc/v11_ho.cpp "$LAB/libv11_ho.so"
bash qwen38_v2/csrc/build_gdn_27b_310p.sh qwen38_v2/csrc/v11_gdn_norm.cpp "$LAB/libv11_gdn_norm.so"
bash qwen38_v2/csrc/build_gdn_27b_310p.sh qwen38_v2/csrc/v11_conv_nz.cpp "$LAB/libv11_conv_nz.so"
```

在 `v10 Y` 基础上叠加以下环境变量（保持 `TASK_QUEUE_ENABLE=1`，使用独立图缓存目录与可写 JIT 工作目录，正式计速前先预热一轮 20K 以编译 `2048`/`1792` 的 `QuantBatchMatmulV3` 单算子缓存）：

```bash
export SHM_HCCL_LIB_PATH="$LAB/libcomm_v11.so" SHM_HCCL_V11_LOCAL=1
export QWEN38_V9_LOOKAHEAD=0 QWEN38_V10_SPLIT_Z=0 QWEN38_V11_EARLY_AR=0
export QWEN38_V11_ATTN_PREFILL=1 QWEN38_V11_ATTN_PREFILL_LIB="$LAB/v11fa2.so"
export QWEN38_V11_ROPE_LIB="$LAB/rope.so" QWEN38_V11_ATTN_GATE_LIB="$LAB/v11gate.so"
export QWEN38_V11_SOLVE_LIB="$LAB/libv11_solve.so" QWEN38_V11_SOLVE64_LIB="$LAB/libv11_solve64.so" QWEN38_V11_HO_LIB="$LAB/libv11_ho.so"
export QWEN38_V11_RESIDUAL_INTO=1 QWEN38_V11_QKVZ_VIEWS=1 QWEN38_V11_QKVZ_NZ=1
export QWEN38_V11_GDN_NZ=1 QWEN38_V11_GDN_NORM_LIB="$LAB/libv11_gdn_norm.so" QWEN38_V11_CONV_NZ_LIB="$LAB/libv11_conv_nz.so"
export QWEN38_V11_DENSE=1 QWEN38_V11_DENSE_LIB="$LAB/dense4.so" QWEN38_V11_QBM_LIB="$LAB/qbm2.so"
export QWEN38_V11_DENSE_NZ_AR=1 QWEN38_V11_DENSE_NZ_DOWN=0
export QWEN38_V11_BA=1 QWEN38_V11_BA_LIB="$LAB/ba.so" QWEN38_V11_C_BA=1 QWEN38_V11_B_FULL_OVERLAP=1
```

4 号机与 2 号机隔离实验产物（含日志、JSONL 验收记录与预编译 `.so`）均暂存在各自 `/home/models/q38-v11-lab/`，原始生产容器 `qwen38-27b-v5` 及 `/home/models/q38-v5-prod-92d690e2/` 完整未动。
