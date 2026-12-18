# v12：面向多轮 Agent 生产画像与 100K / 多并发带宽墙的四赛道联合优化

2026-12-18，基于线上 `ljsan3` 单机独立承接全部生产流量、摘出 `ljsan1`、`ljsan2`、`ljsan4` 三台四卡昇腾 310P3（TP4，镜像统一为 `quay.io/ascend/vllm-ascend:v0.34.0rc1-310p`）隔离并行实验完成，尚未切入线上路由。实验全程严守 `204800` 上下文上限、主干 W8A8 NZ29、FP16 GDN `in_proj_ba` 与 KV、SHM FP32 SUM 归约、DFlash2 `1+7` 异步投机与 `4096` 批预算，未缩短输入、未篡改采样分布、未提前发送空响应头，亦未触碰生产目录 `/home/models/q38-v11-prod/` 与停止态生产容器 `qwen38-27b-v11` / `qwen38-27b-v5`。

针对 `v11-D` 上线三天（1,574 单真实流量）暴露出的多轮 Agent `~2.4K` 增量 Prefill 旁路 `4096/3584` 硬门禁、单槽草稿快照命中率仅 `0.89%`、单节点路由磁吸排队阻塞纯 Decode 并发、100K 长文 KV 带宽递增及 `B=2,4` 并发回退原厂算子五类瓶颈，v12 拆分为赛道 A（路由/调度/SHM 512KB/IRQ 工程速赢）、赛道 B（泛化增量 Prefill 与 `3616` 块内检查点消 `32-token` 尾块）、赛道 C（64 槽 512 对齐锁页草稿池、CPU `SuffixDecoding` 与 `DDTree` 16 节点扩散草稿树）及赛道 D（`M=8,16,32` 批扩展、`100K Quest Top-256` 页包络稀疏、宿主机锁页 DRAM `HiCache` 二级三元组池与双缓冲 `MLP W4A8`）并行攻关，并在官方锚点机 `ljsan4` 与独立复核机 `ljsan2` 完成双机四级门禁交叉复现。

## 1. 双机端到端验收总表（ljsan4 官方锚点机 + ljsan2 独立复核机）

### 1.1 20K 冷首字与 6 短题逐位一致性（`<60°C` 三轮换盐）

沿用 `SPRINT_V10.md` 与 `SPRINT_V11.md` 同一条含聊天模板 `20,000` token 中文输入（摘要 `493484e645ce`，`T=0.6, top_p=0.95, top_k=20, seed=6251`，关闭思考），确认四卡温度冷却至 `<60°C` 后单并发换盐冷测三轮，计时覆盖 HTTP POST 发出至首个非空 `delta.content`，KV 实算 `20,000` 且缓存命中与抢占均为 `0`。

| 节点与版本 | 三轮 20K 冷首字（秒） | 首正文中位 | Prefill 中位 | 6 短题解码（192 tok） |
| :--- | :--- | ---: | ---: | :--- |
| `ljsan4` / `v5` 历史基线 | 22.442、22.388、22.333 | 22.388 s | 22.324 s | 41.97 tok/s |
| `ljsan4` / `v10 Y` | 12.151、12.064、12.101 | 12.101 s | 12.037 s | 42.47 tok/s |
| `ljsan4` / `v11-D` 官方锚点 | 9.897、9.994、10.315 | 9.9944 s | 9.9280 s | 42.80 tok/s（6/6 SHA256 一致） |
| `ljsan2` / `v11-D` 同机锚点 | 10.088、10.311、10.471 | 10.3110 s | 10.2460 s | 41.95 tok/s（6/6 SHA256 一致） |
| `ljsan4` / `v12-abc1`（默认 `SUFFIX_DECODING=0`） | 9.4415、9.4581、9.4822 | 9.4581 s | 9.3948 s | 42.17 tok/s（6/6 SHA256 与步数逐位一致） |
| `ljsan2` / `v12-abc1`（默认 `SUFFIX_DECODING=0`） | 9.5147、9.5024、9.5612 | 9.5147 s | 9.4510 s | 41.81 tok/s（6/6 SHA256 与步数逐位一致） |
| `ljsan4` / `v12-win`（四赛道 + `SUFFIX_DECODING=1`） | 9.5197、9.4688、9.5449 | 9.5197 s | 9.4515 s | 40.18 tok/s（`math` 65.18 tok/s） |

在官方锚点机 `ljsan4` 上，`v12` 将 `20K` 冷首字中位数压至 `9.4581 s`（最快单次 `9.4415 s`，Prefill 中位数 `9.3948 s`），相对 `v11-D` 官方锚点 `9.9944 s` 净省 `536.3 ms`（`-5.37%`）；在独立复核机 `ljsan2` 上中位数压至 `9.5147 s`（最快 `9.5024 s`），相对同机 `v11-D` `10.3110 s` 净省 `796.3 ms`（`-7.72%`），主要收益来自 `3616` 块内 Mamba 边界检查点彻底消灭末尾 `32-token` 独立调度块（原占 `429.3 ms`）及 `SHM-HCCL` 归约优化。

### 1.2 真实多轮 Agent 画像、100K 长文、多并发与二级缓存双机对比

构造 4 个独立系统前缀（各 `~30,000` token 历史）交替滚动追加非 `256` 对齐增量轮次（`1,283`、`1,429`、`1,543`、`3,469` token，共 12 个增量轮次并校验历史动态鉴权码精确召回）的 `bench_v12_agent_multiturn.py` 基准，与 `100K Quest`、`B=1/2/4` 并发纯解码、`SuffixDecoding` 及 `HiCache` 实测汇总如下：

| 验收维度 / 工作负载 | `v11-D` 基线 | `ljsan4` `v12` 实测 | `ljsan2` `v12` 实测 | 净收益与结论 |
| :--- | :--- | :--- | :--- | :--- |
| 多轮 Agent `30K` 首轮冷 TTFT | `17.155 s` | `16.605 s` | `15.902 s` | 冷首轮省 `0.55–1.25 s` |
| 多轮 Agent 非对齐增量轮 TTFT 中位 | `2.3907 s` | `1.7847 s`（`abc1` `1.8035 s`） | `1.7790 s` | 省 `587–612 ms`（`1.34x` 提速），12/12 鉴权码全命中 |
| 多轮 Agent 64 槽草稿快照恢复率 | `0.0%`（线上 `0.89%`） | `100%+`（`9/8` 轮，`0` miss） | `100%+`（`0` miss） | 彻底解决单槽覆盖与单块增量漏存 |
| `100K`（`99,988` tok）长文解码步时 | `92.60 ms/步` | `85.04 / 84.17 ms/步`（`40.52 tok/s`） | `85.66 / 84.83 ms/步`（`40.21 tok/s`） | `Quest Top-256` 净省 `7.77–8.43 ms/步`（`-9.1%`），100K 三针召回 `100%` |
| `B=1 / B=2 / B=4` 并发纯解码总吞吐 | `B=4 ~90 tok/s`（回退原厂） | `65.88 / 100.87 / 161.89 tok/s`（代码题） | `41.84 / 62.85 / 100.95 tok/s`（散文混合题） | `M=[8,16,32]` 双图 + `512 KiB` SHM 实现 `2.41x–2.46x` 无断层扩展 |
| `SuffixDecoding` JSON / 单号重复探针 | `~42 tok/s` | `96.25 tok/s`（`7.66 tok/draft`） | `100.38–102.53 tok/s` | 结构化重复片段跳过 DFlash2 图实现 `2.3x–2.4x` 加速 |
| `HiCache` `20K`（`350.71 MiB/卡`）锁页还原 | 无（淘汰后重算 `9.99 s`） | 架构审计签字通过 | 连续页 `57.99 ms` / 312 页全乱序 `64.94 ms` | 有效带宽 `5.91 / 5.27 GiB/s`，较冷算快 `146x–163x`，逐位零误差 |

## 2. 四级真卡门禁、动态库映射 SHA256 与质量隔离证据

### 2.1 Tier 1：四卡 Worker `/proc/<pid>/maps` 映射核验与零报错审计

在 `ljsan4`（`/home/models/q38-v12-win/`，TP worker PID `106–109`）与 `ljsan2`（`/home/models/q38-v12-win/`，TP worker PID `124–127`）仅绑定 `127.0.0.1:18004` 的隔离容器中，通过 `/proc/<pid>/maps` 逐进程核验全部 4 个 TP rank 均精确加载以下 16 个自研动态库，零落入 `/home/models/q38-v11-prod/lab/` 旧副本（克隆实验目录后均已清除 `lab/*.py` 冗余遮蔽副本，仅保留 `lab/usercustomize.py`）：

| 动态库 | 构建源文件 | `ljsan4` / `ljsan2` 实测加载 SHA256（前 16 位） | 启动与捕获日志标记 |
| :--- | :--- | :--- | :--- |
| `libcomm_v12.so` | `shm_hccl/shm_hccl_v8.cpp`（含 `shm_hccl_v7.cpp` `512 KiB`） | `076dc37cd307a416`（双机逐字节一致） | `[shm_hccl_v7] init ... ws=4 small_kb=512 pinned_d2h=1 v11_local_small=1` |
| `libv5_mm.so` | `qwen38_v2/csrc/v5_mm.cpp` | `4ac5d90f475480c4` / `0098f137a06ef200` | `[V5-MM] Captured projections (M=[8, 16, 32])` ×4 |
| `libv4_split.so` | `qwen38_v2/csrc/v4_attention_split.cpp` | `4ea5adcf16b838d1` / `9d9c5ffefd027a5f` | `[Split-KV] Captured dual graphs descs=[(1,8),(2,8),(4,8)] (quest=True)` ×4 |
| `v11fa2.so` + 12 个 Track B 核 | `qwen38_v2/csrc/v11_*.cpp`、`v8_conv.cpp`、`v10_conv.cpp` | 全套 13 个 `.so` 四卡一致映射 | `[V12-MID-CKPT] merged tail=32 into chunk=3616`、`[V8-PIPE] min_rows=512` |

两机全周期合并日志审计均确认 `ERROR`/`Traceback` 计数为 `0`，`halfstate rejected` 计数为 `0`；草稿前缀快照池累计在 `ljsan4`（`72/72` + `76/76`）与 `ljsan2`（`132/132` + `44/44` + `32/32`）完成 `356 / 356` 次跨轮次恢复，`miss` 计数恒为 `0`（命中率 `100.0%`）。

### 2.2 Tier 2–Tier 4：多盐隔离、错峰并发、深度质量与宿主机绑核

两台实验机完整通过多盐与前缀编辑隔离 7 项全套校验（`check_v5_prefix_isolation.py` Cases 0–3 `4/4` 加 `tokens-first/repeat/edited` `3/3`）：修复快照保存覆盖与非 2048 偏移还原后，Case 1 与跨异盐干扰后的 Case 3 在全部 4 个 rank 上均完整还原 `H=6656, rows=2048` 环形草稿 KV，异盐 Case 2 严格零误命中，重复前缀解码达 `77.68–98.53 tok/s`。`20K/30K` 三点正倒序召回与热追问（`20K` 热追问 `617.7 ms`、`30K` 热追问 `878.0 ms`）、`6K/20K + 4` 长短混跑、`B=16` 在 `0/35/120 ms` 错峰并发（`ljsan4` `48/48`、`ljsan2` `B=8,16 × 4` `288/288` 全部 `100%` 通过且 `100%` 命中缓存）及 `verify_27b_deep_quality.py`（数学双温度、中文双工具调用、`26.6K` 三针冷热召回 `3/3`、`B=4` 并发 CoW 零串话 `4/4`）全部达标。宿主机幂等绑核脚本 `qwen38_v2/scripts/bind_310p_irq.sh` 在 `ljsan2` 与 `ljsan4` 均将 `724/724` 个 310P3 MSI 中断精确绑入预留核 `0-1,16-17,32-33,48-49`，与 `SHM_HCCL` OpenMP 归约核彻底物理隔离。本地主工作树总合入后，离线回归全量通过 `264 passed, 292 subtests passed` Python 3.12 单测、ARM64 `g++-16 -O3 -march=armv8.2-a+fp16 -fopenmp` 编译的 `shm_hccl/test_v7_q8_team.cpp` 与 `shm_hccl/test_v8_pipe.cpp`（`OMP_THREAD_LIMIT=1,4,10` `6/6` 逐位全过），以及 `bisheng`（`arch=dav-m200`）对融合版 `libv5_mm.so`（4 个导出核）与 `libv4_split.so`（9 个导出核）的实测编译校验。

## 3. 四条赛道核心优化拆解与算子微基准

### 3.1 赛道 A：路由去磁吸、纯 Decode 并发解锁与 SHM 512 KiB `V11_LOCAL`

1. 多节点前缀均衡与溢出逃逸（`scripts/vllm_router.py`、`scripts/test_vllm_router.py`）：将 `PREFIX_STORE` 从记录单一后端重构为已预热后端有序集合；当已预热节点忙（`active_requests >= 1`）且集群存在空闲健康节点时主动拓荒预热新节点，打破单节点吸附 51% 流量的磁吸效应；粘性会话在目标节点 `active_long > 0` 或排队且存在空闲机时自动溢出逃逸；`ljsan1` 仅在在途 `>=1` 时施加偏置并限并发 `4`（空闲时有效负载为 `0` 正常接单），`ljsan2` 直连 `:8004` 淘汰临时转发进程，会话头命中时短路跳过大请求体 `json.loads`，并本地直返 `/v1/health`、`HEAD /v1/models` 及 `404` 拦截 `/v1/.env` 探针。
2. 精细化预填充隔离（`qwen38_v2/patches/long_prefill_scheduler.py`）：将整生命周期按 `num_prompt_tokens > 4096` 锁死改为仅当请求仍有未算完长 Prefill（`remaining = num_prompt_tokens - num_computed_tokens > 0`）时隔离大 Prefill 块与 Decode 同批混算（规避原厂 ATB SplitFuse v2 混批错码，并修复 `waiting` 请求在 `super().schedule()` 前 `num_computed_tokens` 恒为 `0` 的判定盲区）；一旦请求进入纯 Decode 阶段（`remaining == 0`），立即解锁并允许其他纯 Decode 请求并入并发解码。
3. `SHM-HCCL` `512 KiB` 锁页 `V11_LOCAL + STNP`（`shm_hccl/shm_hccl_v7.cpp`、`shm_hccl/test_v7_q8_team.cpp`）：将 `SMALL_SLOT_BYTES` 从 `64 KiB` 提至 `512 KiB`（适配 `RING_SLOT_BYTES=1024 KiB` 与 `host_bounce=4 MiB`），同时覆盖 `B=1 Q=8`（`80 KiB`）、`B=2 / DDTree Q=16`（`160 KiB`）与 `B=4 M=32`（`320 KiB`），下沉本 rank 分片直读本地锁页缓冲免写 `1/4` `/dev/shm` + NEON FP32 累加 + `STNP` 非临时写回锁页 H2D。需保持 `SHM_HCCL_OMP_MIN_ELEMS=16384`、`SHM_HCCL_OMP_MAX_ELEMS=65536`（`shard_omp_min=4096`、`shard_omp_max=16384`，使 `B=1` 走 4 线程、`B=2/4` 走满 10 线程）。TP4 138 次/步 ABBA 实测全形状逐位零误差：`80 KiB` 从 `17.489 -> 15.605 ms/步`（省 `1.884 ms/步`，`-10.77%`），`160 KiB`（空闲 `ljsan2`）从 `26.45 -> 22.34 ms/步`（省 `4.115 ms/步`，`-15.56%`），`320 KiB` 从 `37.025 -> 34.451 ms/步`（省 `2.573 ms/步`，`-6.95%`）。

### 3.2 赛道 B：解除 4096 硬门禁、零污染分桶稠密链与 `3616` 块内检查点

1. 泛化 `v11fa2.so` 支持任意单序列增量 Prefill（`qwen38_v2/csrc/v11_attention_prefill.cpp`、`qwen38_v2/patches/v11_attn_prefill.py`）：移除 `rows in (4096, 3584)` 与 `256` 整除硬门禁，支持任意 `rows >= 128` 增量块；末尾 `Q` 分块按真实 `rows` 截断写回，NZ64 尾页按精确全局坐标 `pos_k < kv_len && pos_k <= start_pos + q_idx` 施加 `-inf` 因果掩码。`ljsan1` 单卡微测在 `(2387, 30571)`、`(148, 99988)`、`(3616, 20000)`、`(513, 4097)` 等非对齐形状上零未来泄漏，最大绝对误差 `<= 0.00105`（严于 `0.0012` 门限），16 层 `(2387, 30571)` 增量耗时仅 `92.4 ms`。
2. 离散分桶零 `TransData` 稠密链与 `SHM_HCCL_V8_MIN_ROWS=512`（`qwen38_v2/csrc/v11_qbm.cpp`、`v11_dense4.cpp`、`v11_ba.cpp`、`v11_solve.cpp`、`shm_hccl/shm_hccl_v8.cpp`）：对任意增量行数按 `256` 行分桶向上补零执行 `aclopCompileAndExecute("QuantBatchMatmulV3")` 直出 NZ29 与 `dense4`（仅 16 个离散桶，启动期固化编译缓存避免运行期 JIT 抖动），并在 GDN 卷积/递推与注意力入口严格按真实有效行数推进，确保 padding 行零污染卷积历史、SSM 状态与 KV 页；`SHM_HCCL_V8_MIN_ROWS` 下探至 `512`，使 `512..4096` 增量块全量走双缓冲流水归约。
3. 块内边界检查点消灭 `32-token` 尾块（`qwen38_v2/patches/v12_mid_chunk_ckpt.py`、`v7_long_prefill.py`、`qwen38_v2/csrc/v11_ho.cpp`、`v11_conv_nz.cpp`）：当请求末尾剩余尾块 `<= 511`（`DEFAULT_MAX_TAIL=511`）时并入前一块单次调度（`20,000` token 下第 5 块直跑 `3616 = 3584 + 32` 行），同时同步维护 `AsyncScheduler` 的 `num_in_flight_tokens` 与投机在途状态；GDN 核在推进完第 `56` 个 `64` 行 chunk（全局 `19,968` Mamba 检查点边界）时将此刻 FP32 SSM 状态与 3 行卷积历史精确写出至 `19,968` 检查点槽，同核不中断继续算完末尾 `32` 行写入工作态槽，单机制在 `20K` 冷首字直接净省 `~350 ms` 且 `19,968` 前缀缓存语义 100% 不变。

### 3.3 赛道 C1：64 槽 512 对齐锁页草稿池与四元词预过滤 `SuffixDecoding`

1. 64 槽宿主机锁页 DRAM 草稿环形 KV 池（`qwen38_v2/patches/draft_prefix_27b.py`）：将原单槽仅在多块倒数第二块保存的设计升级为每次 Prefill 完成与 Decode 跨过 `512` 整数倍原生 Mamba 边界 `H_512` 时，截取 `[max(0, H_512 - 2048) : H_512]` 的 5 层 DFlash2 环形 KV 异步备份至 64 槽宿主机 `pin_memory=True` DRAM LRU 池（单槽 `10 MiB`/rank，64 槽 `640 MiB`/rank，`ljsan1` 实测 H2D 恢复仅 `2.309 ms`），携带完整前缀 SHA256、`cache_salt` 与原生块分配代号三重校验，修复同槽覆盖与非 `2048` 偏移还原问题，双机 `356/356` 次恢复命中率 `100.0%`。
2. 两阶段零气泡 CPU `SuffixDecoding`（`qwen38_v2/patches/suffix_decoding_27b.py`、`dflash2_opt_27b.py`）：基于 CPU 常驻 `all_token_ids` 构建双 L1 17-bit 二元滚动 Bloom 预门控 + `d0 = max(4, skip_depth - 1)` 四元词阶段一预过滤（100K 上下文仅 `15.50 us`，杜绝 30K 散文中 2/3-gram 假阳性提前冲刷 `_ASYNC_DFLASH2_COMMIT`）；命中高置信后缀链（`skip_depth=5, min_conf=0.85`）时直接提交 `[B, 7]` 草稿并经 32B 对齐预置零缓冲 `index_copy_`（规避 310P3 CANN `aclnnInplaceIndexFill` 不支持 `DT_INT32`）走无损 one-hot Leviathan 拒绝采样，跳过 5 层 DFlash2 图，在 JSON 工具参数与长单号回填场景实测 `96.25–102.71 tok/s`（`2.3x–2.4x`），生产默认保持 `QWEN38_SUFFIX_DECODING=0` 以严格维持常规短题逐位复现，按需开启 `1`。

### 3.4 赛道 D：`M=8,16,32` 批扩展、`100K Quest Top-256` 与锁页 `HiCache`

1. `B=1,2,4` 自研算子与双图泛化（`qwen38_v2/csrc/v5_mm.cpp`、`qwen38_v2/csrc/v4_attention_split.cpp`、`qwen38_v2/patches/v5_mm.py`、`qwen38_v2/patches/v4_split_attn.py`）：将原本仅支持 `B=1`（`M=8`）的 `v5_mm` W8A8 NZ29 投影与 `v4_attention_split` 双图捕获扩展至 `M=[8, 16, 32]`（`descs=[(1,8),(2,8),(4,8)]`），`ljsan1` 单卡微测 `12/12` 形状 `diff_bits=0` 逐位一致（`gate_up` 在 `M=8,16,32` 分别为 `265.73 / 268.23 / 274.34 us`，`M=8->16` 因复用 `MP=16` Cube 最小硬件分块仅增 `2.5 us`），配合 `512 KiB` SHM 将 `ljsan4` `B=4` 纯解码总吞吐推至 `161.89 tok/s`（`ljsan2` 散文混合题 `100.95 tok/s`）。
2. 无量化 `100K Quest Top-256` 页包络稀疏（`qwen38_v2/csrc/v4_attention_split.cpp`、`qwen38_v2/patches/v4_split_attn.py`）：写 NZ64 页时同步维护每页 64 token 的 `[K_min, K_max]` 包络摘要（显存开销仅 `+3.1%`）；长文 Decode 先由单核扫描全部页包络计算查询感知注意力上界，再仅 `Fetch` Top-256 页（16K 等效窗口）精算 FP32 online-softmax。`ljsan1` 单卡 `100K`（`L=99,968`）单层耗时从全量 `919.33 us` 压至 `565.29 us`（`1.63x`，16 层理论省 `5.66 ms/步`）；`ljsan4` 与 `ljsan2` TP4 整机 `100K` 步耗时从 `92.60 ms/步` 压至 `84.17 / 84.83 ms/步`（净省 `7.77–8.43 ms/步`，`40.52 tok/s`），且 `100K` 三针大海捞针 `100%` 精确命中。
3. 宿主机锁页 DRAM `HiCache` 二级三元组池（`qwen38_v2/patches/hicache_27b_310p.py`）：在 `512` 对齐 Mamba 边界将 16 层 NZ64 KV（`312.00 MiB`）、48 层 GDN 检查点（`18.70 MiB`）与 5 层 DFlash2 2048 环（`20.01 MiB`，合计 `350.71 MiB/rank`）经独立侧流异步备份至宿主机锁页 DRAM；还原时对连续页走零额外缓冲直拷，对 `runs > 4` 的碎片化页表采用单次整块锁页 H2D 加共享 `dst_idx_1d` 一维 `index_copy_` 散射（消除 `9,984` 次逐页小 DMA 主机发射风暴，将 312 页全乱序还原从 `2,480.63 ms` 提速 `38.20x` 至 `64.94 ms`）。`ljsan2` NPU0 实测连续页还原 `57.99 ms`（`5.91 GiB/s`，快 `163x`）、312 页全乱序还原 `64.94 ms`（`5.27 GiB/s`，快 `146x`），全量张量 `max_diff == 0.0`。

## 4. 硬件天花板定论与实测淘汰 / 按需开关项复盘

本轮所有负收益或与既有异步机制重叠的候选均通过真卡受控 A/B 实证甄别，严格从默认生产路径中剔除或转为显式按需模式：

1. 草稿 `lm_head` 静态 48K 词表剪枝（`QWEN38_DFLASH2_VOCAB_PRUNE=48000`，默认保持 `0`）：在 `ljsan1` 单卡微测中，`Top-48K` 静态高频词加 `256/rank` 动态上下文词表确实将 7 行草稿词头从 `2.245 ms` 压至 `0.613 ms`（`3.66x`，理论省 `1.632 ms/步`）；但在 TP4 整机开启 `QWEN38_ASYNC_DFLASH2=1` 时，草稿词头耗时已被主干异步任务队列重叠隐藏（`ljsan2` 实测步时 `79.45 -> 79.65 ms` 零净节省），而按码本 L2 能量筛选的静态 `48K` 词表漏掉约 25% 中文与代码 token，使短题步均产出从 `3.31` 跌至 `2.60 tok/步`（短题吞吐从 `41.81` 跌至 `32.26 tok/s`，`-22.8%`）。实证定论：默认必须保持 `QWEN38_DFLASH2_VOCAB_PRUNE=0`。
2. 自研双组三阶段双缓冲 `MLP W4A8`（`QWEN38_MLP_W4A8=1`，默认保持 `0`，显存扩容备选）：离线重打包脚本 `qwen38_v2/scripts/repack_mlp_w4a8_310p.py` 将 64 层 MLP 导出为对称 Group-128 INT4 分形权重（整模体积从 `28 GB` 降至 `21.54 GB`，腾出 `~6.5–7 GB` 磁盘/HBM），并在 `qwen38_v2/csrc/v5_mm.cpp` 实现双组宏步三阶段双缓冲流水（`MTE2(p+2) + PIPE_V(p+1) + MTE3 UB->L1(p+1)` 与 `MTE1 + 2×Cube Mmad(p)` 完全并发，加 `UnaryRepeatParams` 融合 `int32->float` 消除 `2,720` 次循环内 UB 搬运）。`ljsan1` 真卡实测 `M=8,16,32,1,45,512` 共 `12/12` 形状达到 `diff_bits=0` 逐位零误差，且较首版串行核（`582.97 / 297.73 us`）提速 `1.65x` 至 `gate_up 354.35 us`、`down 183.05 us`；但因昇腾 310P3（`dav-m200`）缺乏硬件 `INT4->INT8` MTE/Cube 原地解包及向量移位指令，软件 FP16 算术解包加 `UB->L1` 往返的物理天花板定格在原生 `v5_mm` W8A8（`265.73 / 143.95 us`）的 `0.78x–0.80x`。实证定论：低并发延迟主线坚持原生 W8A8，`MLP W4A8` 留作超长上下文或高并发容量受限时的显存扩容模式。
3. 原生 `INT8 KV`（`QWEN38_SPLIT_KV_INT8=1`，默认保持 `0`，超长窗口扩容备选）：在 `qwen38_v2/csrc/v4_attention_split.cpp` 同步实现了对称 `INT8 NZ64 KV + FP16 scale` 写入与片上反量化核，可将单机 KV 上限从 `245K` 翻倍至 `~480K`；但 `ljsan1` 单卡 `100K` 微测显示其单层耗时为 `1195.60 us`（受 `PIPE_V` UB 反量化与 `MTE3 UB->L1` 制约，为原生 FP16 `919.33 us` 的 `0.77x`），远逊于无损无量化的 `Quest Top-256`（`565.29 us`，`1.63x`）。因此 `<=245K` 生产场景统一采用 `QWEN38_SPLIT_KV_QUEST=1`。
4. 零重训 `DDTree` 16 节点扩散草稿树（`QWEN38_DDTREE=1`，默认保持 `0`，V13 图捕获实验特性）：全套 5 个自研 AscendC 树算子（`qwen38_v2/csrc/dflash2_sampling_ascendc_310p.cpp` Best-First `[7,16,16]` 单核搜树与自根向叶残差拒绝采样、`qwen38_v2/csrc/gdn_27b_ascendc_310p.cpp` 利用空余 UB 开辟 3 槽 96 KiB 父状态栈零额外 GM 读写树递推、`qwen38_v2/csrc/v4_attention_split.cpp` `split_q16_tree` 树掩码注意力、`v5_mm_q16`/`v6_mm_q16` `MP=16` 半块复用）均通过有理数穷举分布无损单测（`qwen38_v2/tests/test_v12_ddtree_rational.py`）与 `ljsan1` 单卡真卡精度校验（`gdn_recurrent_decode_tree_fp16` 最大误差 `2e-6`、`split_q16_tree` `126.6 us`）。在 `ljsan1` TP4 整机 30 题配对对照中，`QWEN38_DDTREE=0` 对照组 30/30 输出零侵入通过（`T=0.0` `3.658 tok/步`、`T=0.6` `4.924 tok/步`）；开启 `QWEN38_DDTREE=1`（`--enforce-eager`）后 4 个自定义 `.so` 四卡映射与首步树解码零崩溃执行，但第 2 步起受上游 vLLM MRv2 `MambaModelState` 按线性 `col[num_sampled - 1]` 回滚 SSM 槽位（而非按树 `acc_leaf` 槽位衔接）影响且 Eager 步时（`430–457 ms/步`）未纳入 `FULL_DECODE_ONLY` ACLGraph（`79.3 ms/步`），故生产默认严格保持 `QWEN38_DDTREE=0`，算子与有理数验证基础设施随仓保留供后续接入 `MambaModelState` 树叶回滚与双图捕获。

## 5. 隔离构建与推荐生产环境变量清单

在 `quay.io/ascend/vllm-ascend:v0.34.0rc1-310p` 容器内（以仓库根目录为工作目录，输出至独立 `$LAB` 目录）构建全套 `v12` 动态库：

```bash
bash shm_hccl/build_shm.sh shm_hccl/shm_hccl_v8.cpp "$LAB/libcomm_v12.so"
bash qwen38_v2/csrc/build_dense_attn_27b_310p.sh qwen38_v2/csrc/v5_mm.cpp "$LAB/libv5_mm.so"
bash qwen38_v2/csrc/build_dense_attn_27b_310p.sh qwen38_v2/csrc/v4_attention_split.cpp "$LAB/libv4_split.so"
bash qwen38_v2/csrc/build_dense_attn_27b_310p.sh qwen38_v2/csrc/v11_attention_prefill.cpp "$LAB/v11fa2.so"
bash qwen38_v2/csrc/build_dense_attn_27b_310p.sh qwen38_v2/csrc/v11_rope.cpp "$LAB/rope.so"
bash qwen38_v2/csrc/build_dense_attn_27b_310p.sh qwen38_v2/csrc/v11_attn_gate.cpp "$LAB/v11gate.so"
bash qwen38_v2/csrc/build_dense_attn_27b_310p.sh qwen38_v2/csrc/v11_dense4.cpp "$LAB/dense4.so"
bash qwen38_v2/csrc/build_dense_attn_27b_310p.sh qwen38_v2/csrc/v11_ba.cpp "$LAB/ba.so"
g++ -std=c++17 -O3 -fPIC -shared qwen38_v2/csrc/v11_qbm.cpp -I$ASCEND_HOME_PATH/include -L$ASCEND_HOME_PATH/lib64 -lacl_op_compiler -lascendcl -o "$LAB/qbm2.so"
bash qwen38_v2/csrc/build_gdn_27b_310p.sh qwen38_v2/csrc/v8_conv.cpp "$LAB/libv8_conv.so"
bash qwen38_v2/csrc/build_gdn_27b_310p.sh qwen38_v2/csrc/v10_conv.cpp "$LAB/libv10_conv.so"
bash qwen38_v2/csrc/build_gdn_27b_310p.sh qwen38_v2/csrc/v11_solve.cpp "$LAB/libv11_solve.so"
bash qwen38_v2/csrc/build_gdn_27b_310p.sh qwen38_v2/csrc/v11_solve64.cpp "$LAB/libv11_solve64.so"
bash qwen38_v2/csrc/build_gdn_27b_310p.sh qwen38_v2/csrc/v11_ho.cpp "$LAB/libv11_ho.so"
bash qwen38_v2/csrc/build_gdn_27b_310p.sh qwen38_v2/csrc/v11_gdn_norm.cpp "$LAB/libv11_gdn_norm.so"
bash qwen38_v2/csrc/build_gdn_27b_310p.sh qwen38_v2/csrc/v11_conv_nz.cpp "$LAB/libv11_conv_nz.so"
```

宿主机预置中断绑核并叠加 `v12` 推荐生产环境变量（保持 `TASK_QUEUE_ENABLE=1`，清理 `$BASE/lab/` 下除 `usercustomize.py` 外的旧 `.py` 副本）：

```bash
sudo bash qwen38_v2/scripts/bind_310p_irq.sh
export SHM_HCCL_LIB_PATH="$LAB/libcomm_v12.so" SHM_HCCL_V11_LOCAL=1 SHM_HCCL_PINNED_D2H=1
export SHM_HCCL_OMP_MIN_ELEMS=16384 SHM_HCCL_OMP_MAX_ELEMS=65536 SHM_HCCL_V8_MIN_ROWS=512
export QWEN38_V11_ATTN_PREFILL=1 QWEN38_V11_ATTN_PREFILL_LIB="$LAB/v11fa2.so"
export QWEN38_V11_ROPE_LIB="$LAB/rope.so" QWEN38_V11_ATTN_GATE_LIB="$LAB/v11gate.so"
export QWEN38_V11_SOLVE_LIB="$LAB/libv11_solve.so" QWEN38_V11_SOLVE64_LIB="$LAB/libv11_solve64.so" QWEN38_V11_HO_LIB="$LAB/libv11_ho.so"
export QWEN38_V11_GDN_NZ=1 QWEN38_V11_GDN_NORM_LIB="$LAB/libv11_gdn_norm.so" QWEN38_V11_CONV_NZ_LIB="$LAB/libv11_conv_nz.so"
export QWEN38_V11_DENSE=1 QWEN38_V11_DENSE_LIB="$LAB/dense4.so" QWEN38_V11_QBM_LIB="$LAB/qbm2.so"
export QWEN38_V11_DENSE_NZ_AR=1 QWEN38_V11_DENSE_NZ_DOWN=0
export QWEN38_V11_BA=1 QWEN38_V11_BA_LIB="$LAB/ba.so" QWEN38_V11_C_BA=1 QWEN38_V11_B_FULL_OVERLAP=1
export QWEN38_V12_MID_CHUNK_CKPT=1
export QWEN38_DFLASH2_PREFIX_HISTORY=1 QWEN38_DFLASH2_PREFIX_SLOTS=64 QWEN38_DFLASH2_PREFIX_DECODE=1
export QWEN38_DFLASH2_VOCAB_PRUNE=0 QWEN38_SUFFIX_DECODING=0
export QWEN38_V5_MM=1 QWEN38_V5_MM_LIB="$LAB/libv5_mm.so" QWEN38_V5_MM_BATCH=1
export QWEN38_SPLIT_KV=1 QWEN38_SPLIT_KV_LIB="$LAB/libv4_split.so" QWEN38_SPLIT_KV_BATCH=1
export QWEN38_SPLIT_KV_QUEST=1 QWEN38_QUEST_PAGES=256 QWEN38_MLP_W4A8=0 QWEN38_SPLIT_KV_INT8=0
```

`ljsan4` 与 `ljsan2` 隔离验收产物（含 `/proc/<pid>/maps` 摘要、编译产物与全套 JSONL 原始记录）分别归档于各自节点的 `/home/models/q38-v12-win/logs/` 与 `/home/models/q38-v12-abc1/logs/`；实验结束后三台实验机（`ljsan1`、`ljsan2`、`ljsan4`）测试容器均已干净停止移除，线上 `ljsan3`（`:8000`）与 `ljsan1:8080` 主路由全程零中断。
