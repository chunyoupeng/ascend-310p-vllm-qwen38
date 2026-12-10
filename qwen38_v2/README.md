# Qwen3.8-27B Ascend 310P3 Sprint v2 (`qwen38_v2`)

面向 4× Atlas 300I Pro（Ascend 310P3，21.5 GB/卡，Kunpeng-920 ARM64，无硬件 BF16/FP8/Triton/PCIe P2P）的 `Qwen3.8-27B`（64 层稠密混合架构：48 层 GDN + 16 层 Full-Attention + 5 层 DFlash2 块扩散投机）新一代全栈推理优化套件，基于 `quay.io/ascend/vllm-ascend:v0.34.0rc1-310p`（CANN 9.3.0 `bisheng` `dav-m200`）。

## 核心优化架构

1. **Runtime 与 PrefixCache 底座（`patches/register_qwen38_27b_310p.py`、`runtime_27b_310p.py`、`prefix_cache_27b_310p.py`）**
   - 迁移至 `v0.34.0rc1-310p` MRv2 引擎与 `FULL_DECODE_ONLY` ACLGraph + `--async-scheduling`，修复 `ParallelLMHead` W8A8_DYNAMIC 加载、`cpu_binding` 物理/逻辑卡号错配、`--kv-cache-memory-bytes` 生效以及 `embed_tokens` 加载期 INT8 压缩（每卡省 `~318 MB` HBM，`KV=4 GiB` 提供 `245,568` tokens 容量）。
   - 合入循环安全与偏移精确的 CoW 块拷贝、Mamba align-mode 边界修复（PR `#24705`）与合并 `aclrtMemsetAsync` 块清零（PR `#24229`）。

2. **48 层 GDN 原生 Ascend C++ 核（`csrc/gdn_27b_ascendc_310p.cpp`、`patches/gdn_ascendc_27b.py`）**
   - 8 个 `dav-m200` 核函数：`gdn_conv1d_prep_decode` 一步融合 `conv1d + SiLU + gating + FP32 L2Norm`；`gdn_recurrent_decode` 在 256 KB 片上 UB 内驻留 FP32 状态连续推进 `Q_LEN=8` 步并完整保留投机状态回滚（`max_abs=0.0`）；`gdn_rmsnorm_gated_quant_int8` 直出 `FRACTAL_NZ` INT8 喂给 `out_proj`；以及 `gdn_prefill_wy_prep` / `gdn_solve_tril_diag16` / `gdn_chunk_fwd_ho`（20K 48 层 GDN 预填充提速 `6.26×`，单算子省 `7.77 s`）。
   - 严格保持 `in_proj_ba` 为 FP16，规避 16-ch GDN 门控量化导致的拒答漂移。

3. **64 层稠密主干 + 16 层 Full-Attention 原生 Ascend C++ 核与 SHM-HCCL v7 调优（`csrc/dense_attn_27b_ascendc_310p.cpp`、`patches/dense_attn_ascendc_27b.py`、`patches/shm_hccl_27b_config.py`）**
   - 4 个 `dav-m200` 核函数：`Add + GemmaRMSNorm(1+w) + INT8 DynamicQuant`（128 次/步，规避 310P3 缺失 `npu_add_rms_norm_dynamic_quant` 二进制及原生 `npu_add_rms_norm` `[8, 5120]` 全零缺陷）、`SwiGLU + INT8 DynamicQuant`（64 次/步）、`QKV + QK-Norm + 64 维 Partial MRoPE`（16 次/步）与 `Attn Output Gate + INT8 DynamicQuant`（16 次/步）。
   - 解码路径（`T <= 64`）直出 `FRACTAL_NZ`（`acl_format=29`）INT8 激活，消除 208 次 `aclnnQuantMatmulV5` 内部 ND→NZ 转置；`auto` 判定与 `scale_stride` 提取全收敛于不透明自定义算子内部，保证 `torch.compile(fullgraph=True, dynamic=True)` 跨解码与预填充单图零重编。
   - `libshm_hccl_v7.so` 针对 27B 的 138 次 `[8..64, 5120]` 通信精调 OpenMP 阈值（`SHM_HCCL_FP16_REDUCE=0` 全程 FP32 累加，`max_err=0.0`）。

4. **DFlash2 5 层草稿与零 D2H 同步无损采样 Ascend C++ 核（`csrc/dflash2_sampling_ascendc_310p.cpp`、`patches/dflash2_opt_27b.py`、`patches/sampling_27b_310p.py`）**
   - 7 个 `dav-m200` 核函数覆盖 2-tap 分组卷积融合、单发 NPU 7 步 `CandidateSelector` 路径游走、零 D2H 同步无损 `SparseDraftProbs` 拒绝采样（覆盖 `T=0.0`、`top_k/top_p` 与纯 `T>0` 248K 全词表 Gumbel-Max）以及 PR `#23211` 异步 `postprocess_sampled()` 重叠。
   - 经真卡逐层敏感度消融确认：`qkv_proj` 与 `kernel_projection` 严禁量化；默认 `QWEN38_DFLASH2_W8A8_MODE=fp16`（`cos=0.99993`），同时支持 `QWEN38_DFLASH2_W8A8_MODE=mlp`（仅量化草稿 `gate_up/down`，经 `SparseDraftProbs` 保持目标分布数学无损，进一步降低 `2–3.7 ms/step`）。

## 实测性能对比（`ljsan2`，4× 310P3 TP=4，`bench_27b_suite.py`）

| 场景（`Qwen3.8-27B` TP=4） | 旧栈 `v0.23 + SHMv4` | 新栈 ALL-IN (`fp16`) | 新栈 ALL-IN (`mlp`) | 相对旧栈提升 |
| :--- | :---: | :---: | :---: | :---: |
| `B=1 T=0.6 (p=0.95, k=20)` | `26.32 TPS` (`115.1 ms`) | **`43.02 TPS`** (`84.3 ms`) | `40.80 TPS` (`82.7 ms`) | **`+63.4%` (`-30.8 ms`)** |
| `B=1 T=0.6 (plain)` | `24.64 TPS` (`146.7 ms`) | `38.94 TPS` (`89.0 ms`) | **`40.40 TPS`** (`87.8 ms`) | **`+64.0%` (`-58.8 ms`)** |
| `B=1 T=1.0 (p=0.95, k=20)` | `29.76 TPS` (`114.8 ms`) | `39.16 TPS` (`84.6 ms`) | **`43.04 TPS`** (`81.8 ms`) | **`+44.6%` (`-33.0 ms`)** |
| `B=1 T=0.3 (p=0.95, k=20)` | `30.18 TPS` (`115.3 ms`) | `40.85 TPS` (`84.1 ms`) | **`41.22 TPS`** (`82.4 ms`) | **`+36.6%` (`-32.8 ms`)** |
| `B=1 T=0.0 (greedy)` | `32.13 TPS` (`111.0 ms`) | **`45.62 TPS`** (`83.5 ms`) | `42.21 TPS` (`81.4 ms`) | **`+42.0%` (`-27.6 ms`)** |
| `B=4 T=0.6 (p=0.95, k=20)` | `58.19 Agg` (`169.0 ms`) | `85.53 Agg` (`123.2 ms`) | **`88.25 Agg`** (`119.5 ms`) | **`+51.7%` (`-49.5 ms`)** |
| `B=4 T=1.0 (p=0.95, k=20)` | `59.43 Agg` (`161.9 ms`) | `83.50 Agg` (`120.2 ms`) | **`91.45 Agg`** (`121.7 ms`) | **`+53.9%` (`-40.2 ms`)** |
| `B=4 T=0.0 (greedy)` | `65.84 Agg` (`153.5 ms`) | `90.97 Agg` (`123.4 ms`) | **`94.51 Agg`** (`119.7 ms`) | **`+43.5%` (`-33.8 ms`)** |
| `20K-Cold Prefill (T=0.6)` | `29.95 s` / Dec `27.21` | `23.43 s` / Dec `30.04` | **`23.04 s` / Dec `47.09`** | **`-6.91 s TTFT (-23.1%)`** |
| `20K-Warm Prefill (T=0.6)` | `1.92 s` / Dec `23.37` | **`0.99 s`** / Dec `36.38` | `1.04 s` / Dec **`40.33`** | **`-48.4% TTFT / +72.6% Dec`** |

## 质量与防乱码验证

`fp16` 与 `mlp` 两种模式均通过全部质量验收：
- `verify_27b_deep_quality.py` **7/7 全过**：`T=0.6` 与 `T=1.0` 中文数学流式零 `\ufffd` 且 `rep8=0.000`；Python 代码生成 `4/4` 断言实跑通过；中文+Emoji 并行工具调用零拒答；3 轮前缀缓存准确召回；26.6K 长上下文 3 点大海捞针冷/热缓存均 `3/3` 全中；`B=4` 并发会话零 CoW 串台。
- `verify_quality_and_perf.py` **5/5 全过**：600 token 长生成零复读、结构化工具调用、多轮前缀缓存、`B=4` 并发吞吐与 `preserve_thinking` Agent 循环全部通过。

## 一键部署与验证命令

```bash
# 单节点同步、编译全部 4 个 .so 并启动服务（默认 DFlash2 fp16，可传 DFLASH2_W8A8_MODE=mlp）
bash qwen38_v2/scripts/deploy_27b_v2_node.sh ljsan2 --port 8004 --clear-cache

# 深度防乱码与语义质量验收（7 项）
python3 /home/models/qwen38_v2_work/tests/verify_27b_deep_quality.py --base-url http://127.0.0.1:8004 --model Qwen3.8-27B

# 端到端全温度/并发/20K 测速
python3 /home/models/qwen38_v2_work/tests/bench_27b_suite.py --port 8004 --tag allin
```
