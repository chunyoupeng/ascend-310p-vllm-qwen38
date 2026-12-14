# Qwen3.8-27B Ascend 310P3 Sprint v2 (`qwen38_v2`)

面向 4× Atlas 300I Pro（Ascend 310P3，21.5 GB/卡，Kunpeng-920 ARM64，无硬件 BF16/FP8/Triton/PCIe P2P）的 `Qwen3.8-27B`（64 层稠密混合架构：48 层 GDN + 16 层 Full-Attention + 5 层 DFlash2 块扩散投机）新一代全栈推理优化套件，基于 `quay.io/ascend/vllm-ascend:v0.34.0rc1-310p`（CANN 9.3.0 `bisheng` `dav-m200`）。

## 生产版：Sprint v5

2026-12-14，四台节点均已切换到 `qwen38-27b-v5`。发布清单、还原线上 Python 补丁的方法及回退边界见 [SPRINT_V5.md](SPRINT_V5.md)。下方默认部署脚本不是本次生产发布流程，不要对在用容器或缓存直接执行。

v6 未上线，实验容器和专用目录已删除。[SPRINT_V6.md](SPRINT_V6.md) 记录了同机对照和质量验收限制，[HANDOFF_V6.md](HANDOFF_V6.md) 中的历史命令不再适用于线上。

## Sprint v5：长前缀草稿历史和 Q8 投影（生产显式启用）

3 号机重跑 v4 同一文档和四个种子，组合版 100K 八条串行解码 33.21 → 41.38 tok/s，其中七条热请求 31.83 → 40.55 tok/s。四条仍低于 40，不是逐请求下限；短题六条 40.60 → 41.26 tok/s。这是发布前单机直连对照，不是四机路由吞吐。

基于 v4 的单机隔离实验。2 号机六组 100K 同题对照，启用 `QWEN38_DFLASH2_PREFIX_HISTORY=1` 后重复请求从 30.39 提至 43.32 tok/s，平均首响应 1.16 → 1.15 s。仅保留最近的一份合格前缀快照，要求原生缓存命中同一代、同一边界并通过完整前缀校验。不是所有前缀命中都能恢复，也不替代租户隔离。

3 号机另测 `QWEN38_V5_MM=1`，六条短题 40.60 → 41.71 tok/s，仍未达 60。开关需在构建和运行同时启用。两项均依赖 v4 双图和长请求隔离，实测范围、验证及回退见 `qwen38_v2/SPRINT_V5.md`。

## Sprint v4：单请求解码

3 号机同机对照，W8A8 主模型、DFlash2 1+7、FP32 通信归约均不变。短题六条合并 39.77 → 40.60 tok/s，输出文本摘要全部相同；100K 两题合并 28.24 → 38.07 tok/s，步时 120.78 → 93.78 ms。扩大到四个种子、八次长文生成后合计 33.21 tok/s。未稳定达到 60 和 40–50 tok/s，冷预填充未提速。

`QWEN38_DFLASH2_CTX_GRAPH=1`、`QWEN38_DFLASH2_FLAT_RING=1`、`QWEN38_DFLASH2_ID_CAST=1` 优化草稿侧；`QWEN38_SPLIT_KV=1` 在 B1 完整 Q8 图中为长度超过 2048 的上下文选用独立 Split-KV 图。新增开关默认关闭，构建和部署同时启用 Split-KV 时必须保留 `QWEN38_ISOLATE_LONG_PREFILL=1`。长图计算顺序与 ATB 不同，不能承诺逐位相同；多请求和预填充不进入该内核。实测口径、设备时间线、原生因果掩码边界、验收和回滚见 `qwen38_v2/SPRINT_V4.md`。

## Sprint v3 部署基线

LJSAN 四台的 `qwen38-27b-v3-safe` 各自通过 7/7 深度验收。8080 入口使用共享前缀亲和（4096 字节）和长请求加权（16384 字节）。四机实测三组 Agent、87 条客服和两轮 20K + 16 路混跑均正确，混跑客服首响应 P95 为 3.87 秒。长短混跑在单机仍需隔离，未解决底层混批错误。具体测试、未达标项、发布路径和回滚步骤见 `qwen38_v2/EXPERIMENTS.md`。下方 v2 对照表是历史结果。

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

## Agent 和客服：长前缀复用实验

在 `scripts/vllm_router.py` 上设置 `ROUTER_SHARED_PREFIX_MIN_BYTES=4096`，让新会话在负载（含 `load_bias`）相同的健康节点间优先选择最近开始返回相同长前缀数据的节点。默认 `0` 关闭。会话粘性优先；前缀键只对开头的纯文本 system/developer 消息和工具定义取摘要，并区分模型、`cache_salt` 和 `chat_template_kwargs`。这是选路提示，不传输 KV，也不保证服务器缓存仍在。客户端应为不同会话使用不同的 `X-Session-Id`，同一工具链路保持不变。

四台 LJSAN 上保持原有 27B TP4 `mlp` 服务不变，用两个独立的回环路由比较原版和新策略。下表是固定长度随机版本号隔离冷缓存的单轮合成测试，含首次冷请求。Agent 每会话先检查 `lookup_order` 的函数和参数，再回填工具结果并检查对应取件码。首响应从发请求计到第一个非空正文或工具调用片段，不是纯解码速度。

| 负载 | 首轮有缓存的请求数（原→新） | 首轮平均首响应 | 全批完成时间 |
| :--- | :--- | :--- | :--- |
| Agent，9,541 token，串行 6 个双轮会话 | 3/6 → 5/6 | 6.161 → 2.662 s | 47.307 → 25.718 s |
| 中文客服，6,240 token，串行 6 个新会话 | 3/6 → 5/6 | 3.888 → 1.737 s | 27.647 → 15.159 s |
| 中文客服，6,240 token，4 并发共 12 个会话 | 8/12 → 8/12 | 2.908 → 2.896 s | 11.948 → 11.919 s |

收益来自少做两次相同前缀的预填充。突发并发会同时预热多台机器，本次没有明显提速。复测时分别对两个路由地址执行下列命令；每次启动会生成新版本号，不需要清服务器缓存。

```bash
python3 qwen38_v2/tests/bench_agent_support.py --base "$BASE" --case agent --lines 384 --sessions 6
python3 qwen38_v2/tests/bench_agent_support.py --base "$BASE" --case support --lines 256 --sessions 6
python3 qwen38_v2/tests/bench_agent_support.py --base "$BASE" --case support --lines 256 --sessions 12 --concurrency 4
```

推理侧的三项实验独立于路由，均在 `qwen38_v2/scripts/run_qwen38_27b_v034_310p.sh` 默认关闭。`QWEN38_DFLASH2_CTX_VIEWS=1` 用视图截取连续上下文，`QWEN38_PREFIX_COW_DIRECT=1` 对无源目标交集的连续整块直接复制，`QWEN38_MROPE_BULK_STAGE=1` 批量写入纯文本 MRoPE 位置。上表的路由对照未启用这些开关；正式 v3 容器另行显式启用三项，并开启下述长请求隔离。

`tests/test_dflash2_ctx_views_27b.py --device npu:0 --bench` 在 ljsan1 单张 310P3 上测得：仅计算上下文选取和 TP 局部拼接，`Q=8` 下 B=1/2/4/8 的中位耗时分别为 `159.7→159.4`、`414.1→168.1`、`490.2→174.5`、`611.0→167.9 µs`；B=1、Q=4096 截取窗口尾部 2048 行为 `1660.3→882.8 µs`。这些数字不含 GEMM、通信和目标模型验证。另在真卡上对 FP16 K/V、GDN conv、SSM 三种形状校验了单块、连续块、同源分叉和双向交换，开关前后与 CPU 快照结果一致。

## 整模型复测

完整对照、并发错码复现和真卡验证见 `qwen38_v2/EXPERIMENTS.md`。当前 27B 的卷积核只接收每请求首列索引，GDN 递推则保留整行检查点；两者不能共用同一块展平的二维表。构建时需要使用本版 `shm_hccl/shm_hccl_v7.cpp` 和 `qwen38_v2/csrc/dense_attn_27b_ascendc_310p.cpp`。原始 v2 表格不代表本次部署的性能。

复现组合使用 `DFLASH2_W8A8_MODE=mlp`（调用 `deploy_27b_v2_node.sh` 时）或 `QWEN38_DFLASH2_W8A8_MODE=mlp`（直接启动时），以及 `QWEN38_PREFIX_COW_DIRECT=1 QWEN38_DFLASH2_CTX_VIEWS=1 QWEN38_MROPE_BULK_STAGE=1 QWEN38_ISOLATE_LONG_PREFILL=1`。最后一个开关是长短混跑错码的保守规避策略：超过单步 token 预算的长请求独占其所在节点，短请求可能排队；不要仅根据分开跑的 Agent、客服测试判断能否上线。保留默认 7 个草稿、4096 预填充块、16 个请求槽和 65536 元素的通信阈值。只在隔离节点复测，默认部署脚本会替换同名容器。验收脚本 `verify_27b_deep_quality.py` 的生成代码用宿主 Docker 隔离执行，需要本地已有 `quay.io/ascend/vllm-ascend:v0.34.0rc1-310p`，不会自动拉取。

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
