# Qwen3.8-27B / 昇腾 310P3 Sprint v12 大规模并行优化交接手册（Swarm 直通版）

生成时间：2026-12-18
代码仓库：`/Users/chunyoupeng/Projects/ascend-310p-vllm-qwen38`（基线提交 `1694861`，线上运行包 `/home/models/q38-v11-prod`）
集群分配：仅保留 `ljsan3` 单机承接线上全部流量（同时支撑 `:8080` 主路由与公网 `frpc` 隧道），安全排空摘出 `ljsan1`、`ljsan2`、`ljsan4` 共 3 台 4×310P3（合计 12 张卡）供 Swarm 并行编译与真卡实验。

## 章节目录

1. 集群拓扑、单机保流（`ljsan3`）与三机摘流（`ljsan1/2/4`）安全协议
2. v11 基线锚点、线上三天真实流量画像与 310P3 硬件红线/禁区
3. Swarm 编队架构（Carbon 主控 + Neon High + Astra 6.3 High）与三机租约
4. 赛道 A（P0 工程速赢）：路由重构、解锁 Decode 并发与 SHM 256KB 锁页修复
5. 赛道 B（P0/P1 增量 Prefill）：解除 v9–v11 4096 硬门禁与消 32-token 尾块
6. 赛道 C（P1 草稿与投机）：512 边界多槽草稿池、DDTree 16 节点树与词表剪枝/Suffix
7. 赛道 D（P2 带宽墙突破）：自研 MLP W4A8、原生 INT8 KV/页稀疏、B2/B4 与 HiCache
8. 离线单测、三机真卡验收门禁与执行纪律

## 1. 集群拓扑、单机保流（`ljsan3`）与三机摘流（`ljsan1/2/4`）安全协议

集群共 4 台双路 Kunpeng-920（64 核 ARM64）宿主机，每台挂载 4 张昇腾 310P3（物理设备均为 `/dev/davinci0`、`/dev/davinci2`、`/dev/davinci4`、`/dev/davinci6`，单卡 21.5 GB HBM，镜像统一为 `quay.io/ascend/vllm-ascend:v0.34.0rc1-310p`）。SSH 入口为 `ssh -S none -o BatchMode=yes ljsan` 直达 `ljsan1`（`192.168.1.13`），再经 `ssh -p 9221 hw@192.168.1.{14,15,16}` 跳至 `ljsan2/3/4`，四机均具备免密 `sudo -n`。由于 `ljsan3`（`192.168.1.15:8000`）同时承载 `ljsan1:8080` 主路由与公网 `frpc` 备用隧道，且线上 96.6% 请求到达时并发 ≤1，实验期间固定保留 `ljsan3` 的 `qwen38-27b-v11` 原样承接全部线上流量，严禁在 `ljsan3` 上重启容器、抢占 NPU 或改动生产目录。`ljsan1` 宿主机上的 `vllm-router.service`、`frpc`、`smoke-detect` 与 `water-float-alert` 常驻服务严禁停止或干扰。

在摘出 `ljsan1`、`ljsan2`、`ljsan4` 前，协调者必须先执行无损排空（注意 `total_active_requests=0` 不等于 HTTP 长连接已排空）：

```bash
ssh -S none ljsan '
  set -e
  curl -fsS --max-time 5 http://192.168.1.15:8000/health
  curl -fsS --max-time 5 http://127.0.0.1:8080/router/status
  ss -Htn state established "( sport = :8080 )"
'
```

确认 `:8080` 无活跃请求与在途流式连接后，修改 `ljsan1` 上的 `/etc/systemd/system/vllm-router.service.d/70-v4-drain.conf` 为 `Environment=ROUTER_BACKENDS=ljsan3`，执行 `sudo systemctl daemon-reload && sudo systemctl restart vllm-router`，立即复核 `curl -fsS http://127.0.0.1:8080/router/status` 确认 `healthy_nodes` 为 1 且指向 `ljsan3`。随后依次确认 `ljsan1`（`:8000`）、`ljsan2`（`:8004`）、`ljsan4`（`:8000`）无残余请求后执行 `docker stop qwen38-27b-v11` 释放设备。严禁 `docker rm` 停止态的 `qwen38-27b-v11` 与 `qwen38-27b-v5`，严禁修改 `/home/models/q38-v11-prod/` 与 `/home/models/q38-v5-prod-92d690e2/`，以便随时一键 `docker start` 秒级恢复四机生产。

310P3 驱动强制“一卡一容器”，重复挂载设备会报 `507899 EL0020`。三台实验机上的所有实验必须使用独立目录 `/home/models/q38-v12-<track>/`（含独立动态库、补丁副本与独立 `cache/` 编译缓存，勿污染 `/home/models/.vllm_cache`）、独立容器名 `q38-v12-<track>` 且仅监听回环端口 `127.0.0.1:18004`。并行 SSH 命令一律加 `-S none` 防止触发复用会话上限。

## 2. v11 基线锚点、线上三天真实流量画像与 310P3 硬件红线/禁区

模型为 64 层混合架构 `Qwen3.8-27B`（48 层 GDN + 16 层 Full-Attention，`hidden=5120`，`inter=17408`，GQA `24:4` `head_dim=256`，`vocab=248320`，204800 上下文上限，主干 W8A8 NZ29、`in_proj_ba` 与 KV 为 FP16、SHM 归约 FP32 SUM）配 5 层 `DFlash2` 块扩散草稿（`1+7`，`W=2048` 环形 KV，`CandidateSelector` `top_k=16`）。当前 `v11-D` 基线（见 `qwen38_v2/SPRINT_V11.md`）：4 号机 20K 冷首字中位 `9.994 s`（Prefill `9.928 s`：16 层 `v11fa2` `1.24 s`、INT8 Cube `~2.57 s`、GDN `~1.25 s`、归约与调度空档 `~2.1 s`、末尾 32-token 尾块占 `429 ms` 且核时仅 `82 ms`，连跑 `80–83°C` 有 `200–320 ms` 热降频）；短文 B1 Decode `80.5–82.7 ms/步`（`42.8 tok/s`，每步单卡读 `7.42 GB` 权重占 `45.2 ms`——其中 MLP `4.278 GB`、双 `lm_head` `0.636 GB`、草稿 `0.688 GB`，另有 138 次 `80 KB` SHM 归约与图切换空档占 `31–32 ms`）；100K B1 Decode `92.6 ms/步`（多读 `1.638 GB` FP16 NZ64 KV 占 `~12 ms`）。

线上近三天（`12-15` 至 `12-18`）1,574 单真实运行画像揭示了离线跑分未覆盖的核心矛盾：99.4% 请求是总长 `10K–100K`（均值 `30,870`）的多轮 Agent 会话，原生前缀命中率 `91.68%`，单轮新增 Prefill 均值仅 `~2.4K` token，DFlash2 线上步均产出达 `3.716 tok/步`（纯解码均速 `44.13 tok/s`）。但端到端 P90 达 `38.13 s`、P95 达 `65.15 s`，根因在于四处工程失衡：一是 `ljsan2` 吸附了 803 单（51%）并独占 `884.1 s` 排队（95 个 10s 周期处于 `Running:1, Waiting:1` 纯解码阻塞），而 `ljsan1` 仅跑 31 单（98% 闲置）；二是 80%+ 的 `~2.4K` 增量轮次因 `4096/3584` 硬门禁旁路了全套 v11 核，退回 `2.75 s` 慢路径；三是 `QWEN38_DFLASH2_PREFIX_HISTORY=1` 仅恢复 `14/1574` 次（`0.89%`）；四是服务端兜底 `temperature=1.0` 诱发发散思考链，产生 35 单 `length` 截断及 `280–450 s` 超长请求。

310P3（`dav-m200`，8 AICore，256 KB UB，无硬件 BF16/FP8/Triton/PCIe P2P）必守红线：
1. `TASK_QUEUE_ENABLE=1` 下混用 Torch 与裸 `ctypes` 核时，每次发射前必须实时调 `int(torch.npu.current_stream().npu_stream)` 刷新队列，严禁缓存 stream 指针。
2. `QuantBatchMatmulV3` 直出 NZ29 须走 `aclopCompileAndExecute`（`aclnn` 强插后置 NZ→ND），且 CANN JIT 要求当前工作目录可写。
3. 跨卡直传报 SDMA `507013`，`aclrtHostRegister` 报 `207000`；ACLGraph `aclrtLaunchHostFunc` 回调线程不继承 `inference_mode`。
4. Cube FP32 矩阵乘静默降为 FP16；NPU 连续子切片 `copy_` 字节非 32 倍数会向后越界覆盖至 32B 边界；二维花式索引落 AICPU 极慢，须改一维扁平 `index_select`。
5. 精度红线：严禁量化 GDN `in_proj_ba` 与草稿 `qkv_proj`、`kernel_projection`、`CandidateSelector`；严禁靠砍上下文、降采样质量或提前发空响应头刷分。
6. 已证伪禁区（勿重复尝试）：单链线性 `v6_block_verify`、`QWEN38_V9_LOOKAHEAD`、`EARLY_AR`、`DENSE_NZ_DOWN`、`SHM_HCCL_Q8_EARLY_TEAM`、原厂 `PFA`/`ATB Prefix` 替换及原厂 SplitFuse v2 量化 KV。

## 3. Swarm 编队架构（Carbon 主控 + Neon High + Astra 6.3 High）与三机租约

主控协调者运行 `antigravity-acp/gemini-4-carbon`（`thinking: high`），使用 `swarm` 与 `board` 工具组建对称双模型高思考编队：由 `N=4`（可按任务池扩至 `5–6`）个 `antigravity-acp/gemini-4-neon`（`thinkingLevel: "high"`）与 `N=4`（可扩至 `5–6`）个 `openai/gpt-6.3-astra`（`thinkingLevel: "high"`）协同作战。编码作者一律配 `workspace: "share"`（各自拥有隔离 Git worktree，互不踩踏），真卡验证官与独立审计官一律配 `workspace: "inherit"`。

推荐首轮 4 Neon High + 4 Astra 6.3 High 标准编组：

| Worker 名称 | 模型与思考等级 | Workspace | 核心职责与交付边界 |
| :--- | :--- | :--- | :--- |
| `astra-eng-a` | `openai/gpt-6.3-astra` (`high`) | `share` | 赛道 A：`vllm_router.py` 负载均衡/溢出、`LongPrefillScheduler` 解锁 Decode、`shm_hccl_v7.cpp` 256KB 锁页与小包 `V11_LOCAL` |
| `neon-prefill-b` | `antigravity-acp/gemini-4-neon` (`high`) | `share` | 赛道 B：解除 `v11fa2`/`qbm2`/`dense4`/`solve64`/`v9_pipeline` 的 `4096/3584` 硬门禁，及 `3616` 块内检查点消尾块 |
| `astra-draft-c1` | `openai/gpt-6.3-astra` (`high`) | `share` | 赛道 C1：`draft_prefix_27b.py` 512 对齐多槽 LRU 快照池、草稿 `lm_head` 词表剪枝与 CPU `SuffixDecoding` |
| `neon-ddtree-c2` | `antigravity-acp/gemini-4-neon` (`high`) | `share` | 赛道 C2：`DDTree` 16 节点扩散草稿树（`[7,16,16]` 搜树 + `MP=16` 半块 + GDN 空余 UB 父状态栈 + 树拒绝采样） |
| `astra-w4kv-d` | `openai/gpt-6.3-astra` (`high`) | `share` | 赛道 D：`v5_mm.cpp` MLP `W4A8` 片上解包、`v4_attention_split.cpp` 原生 `INT8 KV`/`Quest` 页稀疏及 `B=2,4` 扩展 |
| `neon-lab1` | `antigravity-acp/gemini-4-neon` (`high`) | `inherit` | 独占绑定 `ljsan1`：负责在 `ljsan1` 隔离目录编译 `.so`、跑单卡微基准与 `127.0.0.1:18004` 整机实验 |
| `neon-lab2` | `antigravity-acp/gemini-4-neon` (`high`) | `inherit` | 独占绑定 `ljsan2`：负责在 `ljsan2` 并行执行第二条赛道的真卡微基准与整机 A/B 对照 |
| `astra-lab4-audit` | `openai/gpt-6.3-astra` (`high`) | `inherit` | 独占绑定 `ljsan4` + 独立代码/数学审计：复核作者补丁并在 `ljsan4` 执行跨机复现与全套质量/并发门禁 |

三机硬件租约铁律：严禁编码作者（`share` worktree）自行 SSH 登录任何服务器启动容器或抢卡！所有真卡任务必须先过本地 CPU 单测，在 `board` 发帖公布 worktree 路径、改动文件 SHA256 与待测命令，由主控指派 `neon-lab1`（`ljsan1`）、`neon-lab2`（`ljsan2`）或 `astra-lab4-audit`（`ljsan4`）使用 `bg_task`（设 `lease_seconds: 600`，严禁前台阻塞等冷启动 5 分钟）在各自绑定机器执行。每台实验机同一时刻最多运行 1 个 TP4 容器（或先确认无 TP4 容器后在单卡跑算子微测）；每次新实验前用 `ps -ef` 和 `npu-smi info` 确认前序实验已退干净，且绝不触碰 `ljsan3`。

## 4. 赛道 A（P0 工程速赢）：路由重构、解锁 Decode 并发与 SHM 256KB 锁页修复

本赛道 100% 逐位无损，直接消灭线上最大排队与通信错配，包含四项改造：

1. 升级 `scripts/vllm_router.py`（同步补齐 `scripts/test_vllm_router.py` 单测）：
   - 多节点前缀分摊：改写第 238–247、371 行的 `PREFIX_STORE`，从只记单个后端改为记录“已预热该系统前缀的后端集合”，在集合内按最小负载轮询分摊；当已预热节点忙（`active_requests >= 1`）且存在空闲节点时主动拓荒预热新节点，打破 `ljsan2` 吸附 51% 流量的磁吸效应。
   - 粘性溢出逃逸与唤醒 `ljsan1`：第 231 行粘性 `hit` 分支不再只判 `active_requests < 12`；当目标节点存在 `active_long > 0` 或排队阻塞且集群有 `active_requests == 0` 的空闲健康节点时，自动溢出至空闲机。将 `ljsan1` 的 `load_bias` 改为 `active_requests == 0` 时有效负载为 `0`（空闲时正常接单，在途 `>=1` 时加偏置并限并发上限 `4`），并支持将 `ljsan2` 后端 URL 直指 `http://192.168.1.14:8004` 以淘汰 `/tmp/tcp_fwd_8000_8004.py`。
   - 大包解析短路与探针清理：第 139 行若 `header_key` 已命中 `SESSION_STORE` 立即返回 `(header_key, None)`，跳过百 KB 请求体的同步 `json.loads`；本地直接响应 `GET /v1/health`、`HEAD /v1/models`，拦截 `/v1/.env` 等非法路径直返 `404`。

2. 精细化 `qwen38_v2/patches/long_prefill_scheduler.py`（第 17–23 行）：
   - 现状按 `req.num_prompt_tokens > 4096` 锁死整个生命周期，导致热追问（实际补算 `<4096`）和已算完 Prefill 进入漫长纯 Decode 期的请求持续阻塞等待队列（`ljsan2` 出现 95 个 10s 周期 `Running:1, Waiting:1`）。
   - 改造后须同时守住“避免 ATB SplitFuse v2 长短同批混算错码”红线：仅当某请求仍有未算完的 Prefill（`remaining = num_prompt_tokens - num_computed_tokens > 0`）时，才禁止将大 Prefill 块与在途 Decode 混入同一 forward step（可单拍暂停 Decode 先排完新增 Prefill 块，或仅对多块冷 Prefill 独占预填充期）；一旦请求 `num_computed_tokens >= num_prompt_tokens` 进入纯 Decode 阶段，立即允许其他纯 Decode 请求并入并发解码，并用 B16 错峰 + `20K+4` 混跑严格回归。

3. 修复 `shm_hccl/shm_hccl_v7.cpp` 锁页阈值与小包 `V11_LOCAL`：
   - 将第 25、937、950 行的 `SMALL_SLOT_BYTES` 从 `64 KiB` 提至 `256 KiB`（覆盖 `Q=8` 的 `80 KiB` 与 `Q=16` 的 `160 KiB`），兑现 `shm_hccl_27b_config.py:55` 原本失效的 `SHM_HCCL_PINNED_D2H=1` 锁页 D2H。
   - 将 `shm_hccl_v8.cpp` 已验证的 `V11_LOCAL`（本 rank 分片直接从本地锁页缓冲喂入 NEON FP32 累加器、免写 `1/4` `/dev/shm`，结果以 `STNP` 写回锁页 H2D 缓冲）下沉到 `do_ring_all_reduce` 小包路径，过 `test_v7_q8_team.cpp` 逐位零误差校验。

4. 默认采样兜底与宿主机 IRQ 绑核：在 `qwen38_v2/scripts/run_qwen38_27b_v034_310p.sh` 中支持可选参数将默认兜底 `--override-generation-config` 设为 `'{"temperature":0.6,"top_p":0.95,"top_k":20}'`（注意冷测对比仍须保持与基线一致的显式请求采样参数），并编写幂等宿主机脚本将 4 张 310P3 的 PCIe MSI 中断绑至预留核 `0-1,16-17,32-33,48-49`，避开 `SHM_HCCL` OpenMP 归约核 `2-13,18-29,34-45,50-61`。

## 5. 赛道 B（P0/P1 增量 Prefill）：解除 v9–v11 4096 硬门禁与消 32-token 尾块

线上 91.68% 的输入命中前缀缓存，单轮实际新增 Prefill 均值约 `2.4K` token（分布在 `512..3900` 行，且总 `KV` 极少整除 `256`）。然而 `qwen38_v2/patches/v11_attn_prefill.py`（第 32、41 行）、`v11_dense.py`、`v11_gdn_nz.py`、`v9_halfstate.py` 与 `v9_pipeline.py`（第 27 行）均硬编码 `rows in (4096, 3584)`，导致线上超 80% 的增量轮次完全退回原厂慢路径（`~2.4K` 耗时 `2.75 s`）。本赛道同时打通“线上增量轮次腰斩延迟”与“20K 冷首字再破 `9.6 s`”：

1. 泛化 `v11fa2.so` 支持任意单序列增量形状（`qwen38_v2/csrc/v11_attention_prefill.cpp`、`patches/v11_attn_prefill.py`）：
   - 移除 `rows in (4096, 3584)` 与 `length % 256 == 0` 门禁，支持任意 `rows >= 128` 增量 Prefill：对最后一个 `Q` 分块按真实 `rows` 截断写回，对 NZ64 分页缓存的尾块按精确位置 `pos_k < kv_len` 且 `pos_k <= start_pos + q_idx` 施加 `-inf` 因果掩码。
   - 单卡微测须覆盖非 64/256 对齐的多种 `(rows, kv_len)`（如 `(2387, 30571)`、`(148, 99988)`、`(3616, 20000)`），验证零未来泄漏且相对 FP32 参考最大绝对误差 `<= 0.0012`。进阶可在此基础上实现混批 Attention 分流（同批内 Prefill 切片走 `v11fa2.so`，Decode `Q=8` 切片走逐请求 PA/`v4_attention_split.cpp`），从算子层根治原厂 SplitFuse v2 混批错码。

2. 泛化零 `TransData` 稠密链、GDN `solve64` 与 SHM 管道（`csrc/v11_qbm.cpp`、`v11_dense4.cpp`、`v11_ba.cpp`、`v11_solve64.cpp`、`shm_hccl/shm_hccl_v8.cpp`）：
   - 因 `aclopCompileAndExecute("QuantBatchMatmulV3")` 对每个新 `M` 触发首次 JIT 编译，采用 `256` 行（或 `128` 行）分桶向上对齐（仅 16–32 个离散形状，启动期一次预热固化进独立 `cache/`）：有效行后补零参与 `QuantBatchMatmulV3` 与 `dense4`，在 GDN 入口与注意力入口按真实行数或 `64` 行块边界推进，严防 padding 行污染 GDN 卷积/递推状态与 KV 缓存。
   - 将 `shm_hccl_v8.cpp` 的 `SHM_HCCL_V8_MIN_ROWS` 从 `4096` 下探至 `512`（对齐非整除分块 `kBlock`），让 `512..4096` 增量块全量吃上双缓冲流水归约。

3. 块内边界检查点（Mid-Chunk Checkpoint）消灭 20K 冷测 `32-token` 尾块泡沫：
   - `V11_COMM.md` 实测显示，20,000 token 因 Mamba `512` 对齐检查点被拆成 `4096×4 + 3584 + 32`，末尾 `32` 行单独跑完 64 层耗 `429.3 ms`（核时仅 `82.0 ms`，空档 `347.3 ms`）。
   - 升级分块调度器与 `v11_ho.cpp` / `v11_conv_nz.cpp`：当剩余尾块 `<= 256` 时与前一块合并为单次调度（20K 下第 5 块直跑 `3616` 行）；由于 `3584 = 56 × 64` 恰好对齐 GDN `64` 行 chunk 边界，核函数推进完第 `56` 个 chunk（全局 `19,968` 位置）时将此刻的 FP32 SSM 状态与 3 行卷积历史异步写出至 `19,968` 的 Mamba 缓存检查点槽，同核不中断继续算完末尾 `32` 行写入工作态槽。该方案保持 `19,968` 前缀缓存语义 100% 一致，预计 20K 冷首字直接净省 `250–300 ms`。在此之上可继续测试将 MLP 第二半 `down_proj` 二段切分与 `SHM_HCCL` 侧流重叠。

## 6. 赛道 C（P1 草稿与投机）：512 边界多槽草稿池、DDTree 16 节点树与词表剪枝/Suffix

本赛道聚焦拉升有效产出长度（`tok/步`）并削减草稿开销，拆为 C1 与 C2 两条可独立并行、最后正交叠加的子线：

1. 子线 C1（`astra-draft-c1`）：`512` 边界多槽 LRU 草稿池 + 草稿 `lm_head` 剪枝 + `SuffixDecoding`
   - 重构 `qwen38_v2/patches/draft_prefix_27b.py`：当前仅存单槽 `10 MiB`（第 66 行）且第 97 行只在多块 Prefill 的倒数第二块末尾保存，导致线上单块增量滚动会话恢复率仅 `0.89%`（14/1,574）。改为在每次 Prefill 完成及 Decode 结束时，定位最新跨过的 `512` 整数倍原生 Mamba 检查点 `H_512`，截取 `[max(0, H_512 - 2048) : H_512]` 的草稿环形 KV 存入 64 槽宿主机锁页 DRAM LRU 池（总占仅 `640 MiB`/rank，异步 H2D 恢复 `<1 ms`）。严格保留原生缓存代号与完整前缀 SHA256 校验，通过多盐交替隔离单测，将线上多轮草稿恢复率拉至 `85%+`。
   - 草稿侧 `lm_head` 降负（`patches/dflash2_opt_27b.py` 第 880–895 行）：每步 7 个草稿位置扫 248K 全词表读 `318 MB/卡` 仅取 `K=16`。因目标侧 `SparseDraftProbs` 拒绝采样对任意候选子集均严格保持输出分布数学无损，构建“高频 Top-48K 静态词表 + 当前请求上下文动态 token 表”紧凑投影（省去 `~75%` 草稿 `lm_head` 带宽即 `~1.6 ms/步`），或在自研 `q8_nz_mm` 片上直接归约 Top-16 免除全词表 logits 落盘。
   - CPU `SuffixDecoding` 混合草稿：对当前上下文与已生成 token 维护轻量 CPU 后缀哈希树；当 Agent 输出工具 JSON schema 或回填长订单号命中高置信后缀链时，直接提交草稿跳过当步 DFlash2 图（立省 `1.0 GB/卡` 带宽与 `8–10 ms`），或作为首分支注入 `DDTree`。

2. 子线 C2（`neon-ddtree-c2`）：零重训 `DDTree` 16 节点扩散草稿树（白嫖 `MP=16` 空转半块）
   - 核心红利：`dflash2_opt_27b.py:912` 每步已在片上算出完整的 `[B, 7, 16, 16]` 双元转移打分网格，却只抽单链 `Q=8`；同时 `csrc/v5_mm.cpp:11,34` 证实 310P3 Cube 最小硬件分块就是 `MP=16`，`Q=8` 验证时全网 64 层矩阵乘的后 8 行全部填零空转。将验证预算扩为树形 `Q=16`（1 锚点 + 15 草稿节点），`7.42 GB` 权重与 `1.64 GB` KV 读取零增加，仅 128 次归约从 `80 KB` 增至 `160 KB`（实测仅 `+6.35 ms`），却可在高分叉中文与推理上提升 `25%–40%` 接受长度。
   - 算子改造：① 在 `csrc/dflash2_sampling_ascendc_310p.cpp` 实现单核 Best-First 搜索，从 `[7,16,16]` 网格选出活跃分叉栈深 `<=3`、按 DFS 拓扑序排列的 15 个草稿节点，输出 `tokens[16]`、`parent_idx[16]`、`depths[16]` 及 `16×16` 树因果掩码；② Full-Attn（含 `v4_attention_split.cpp`）支持 `Q=16` 树掩码与逐节点 MRoPE `positions`；③ GDN 递推核 `csrc/gdn_27b_ascendc_310p.cpp` 当前单核 UB 仅占 `149 KB / 256 KB`（空余 `107 KB`，单 `64×128` FP32 状态分片仅 `32 KB`），直接在空余 UB 开辟 3 槽父状态栈按 DFS 零额外 GM 状态读写完成树递推；④ 采样核实现自根向叶的多分支残差拒绝采样（每层拒绝某分支后从 `[p - q_branch]+` 更新残差分布验证同父兄弟分支），必须先过仿 `tests/test_v6_block_verify.py` 的有理数穷举分布无损单测。

## 7. 赛道 D（P2 带宽墙突破）：自研 MLP W4A8、原生 INT8 KV/页稀疏、B2/B4 与 HiCache

本赛道直接攻击物理内存带宽上限与多并发容量瓶颈，各项均由独立环境变量控制开关：

1. 自研 AscendC 64 层 MLP Group-128 `W4A8`（`qwen38_v2/csrc/v5_mm.cpp` 扩展）：
   - 带宽账本：Decode 每步每卡 `7.42 GB` 权重读取中，64 层 MLP（`gate_up` + `down`）独占 `4.278 GB`（`57.7%`）。虽然 CANN 9.3 原厂无 310P3 稠密 `W4` 算子，但本仓 `v5_mm.cpp`（163 行）完全自研，且 Decode 期瓶颈在 `MTE2` 搬运，`PIPE_V` 向量单元大量闲置。
   - 实现路径：严守精度红线，绝不触碰 GDN `in_proj_ba`、`qkvz`、Full-Attn `qkv/out`、`lm_head` 与 DFlash2；仅对 `/home/models/Qwen3.8-27B-w8a8-310p` 的 64 层 MLP 权重做离线 Group-128 对称 `INT4` 打包（可基于 GPTQ/AWQ 激活校准导出至新目录 `/home/models/Qwen3.8-27B-mlp-w4a8-310p`，严禁覆盖原权重）。在 `v5_mm.cpp` 中由 `MTE2` 搬运减半后的 `2.14 GB` INT4 分形权重入片，`PIPE_V` 双缓冲移位解包为 `INT8` 喂入 `L1/L0B`，Cube 仍按 `KT=128` 跑原生 `INT8 × INT8 → INT32` `Mmad` 并在 UB 按组乘 FP32 `group_scale × token_scale` 归约。单步每卡少读 `2.14 GB`（理论立省 `13–15 ms/步`，短文步时压向 `66 ms`）并多腾出 `2.14 GB` HBM。该项属有损变更，必须过 `verify_27b_deep_quality.py` 7/7 与 20K/30K 三点召回门禁。

2. 自研核原生 `INT8 KV` 或 `Quest` 页包络稀疏（加速 100K 长文 Decode）：
   - 大块 Prefill（`v11_attention_prefill.cpp`）与 >2K 长文 Decode（`v4_attention_split.cpp`）现已全由自研 AscendC 核接管，不再受原厂 SplitFuse v2 无反量化接口的制约。
   - 两条子路径择优：① 原生 `INT8 KV`：写缓存时将 NZ64 页存为对称 `INT8 K/V + FP16 scale`，在 `v4_attention_split.cpp` 的 `Fetch` 入片阶段于 UB 反量化回 FP16，使 100K 每步 `1.638 GB` KV 读取减半（省 `5–7 ms/步`，单机 KV 容量从 `245K` 翻倍至 `~480K`）；② 无量化 `Quest` 页包络稀疏：迁移同仓 `qwen4/patches/qsa_310p.py` 已在 310P3 实证 3.8 倍提速的一维 DMA 选块架构，写页时记录每页 64 token 的 `[K_min, K_max]` 摘要（仅增 `3.1%` 显存），100K Decode 先扫 1,563 个页摘要求注意力上界，仅 `Fetch` Top-256 页精算。

3. `B=2, 4` 多并发内核泛化与宿主机 DRAM `HiCache` 三合一二级前缀池：
   - 将当前仅限 `B=1`（`M=8`）的 `v5_mm.cpp` 与 `v4_attention_split.cpp` 扩展支持 `M=16, 32`（同时服务 `B=1` 的 `Q=16` `DDTree` 以及 `B=2, 4` 多路并发），消除并发回退原厂算子的性能断层，将单机 `B4` 总吞吐从 `~90 tok/s` 推向 `115–130 tok/s`。
   - 宿主机 DRAM `HiCache`：单条 20K 上下文每卡全套状态仅 `356 MB`（16 层 KV `327.7 MB` + 48 层 GDN 检查点 `18.4 MB` + DFlash2 环 `10 MB`）。利用 Kunpeng-920 百 GB 空闲内存建立锁页 DRAM 二级池，在 HBM 淘汰或跨越公共长系统前缀边界时异步备份三元组；再次命中时经 `11.8 GiB/s` 锁页 H2D 仅需 `~40 ms` 即可完整还原（比 `9.99 s` 冷算快 `200+` 倍）。

## 8. 离线单测、三机真卡验收门禁与执行纪律

1. 离线 CPU 单测门禁（编码作者提请上卡前必须全过）：

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python 3.12 --with numpy --with torch --with pytest --with safetensors --with aiohttp \
  python -m pytest -q -p no:cacheprovider scripts/test_vllm_router.py qwen38_v2/tests shm_hccl/test_bench_v7_large.py shm_hccl/test_bench_v8_dma.py \
  --ignore=qwen38_v2/tests/test_gdn_27b_ascendc.py --ignore=qwen38_v2/tests/test_dense_attn_27b_ascendc.py --ignore=qwen38_v2/tests/test_dflash2_opt_27b.py
```

通信 C++ 改动另须在 ARM64 上以 `-O3 -march=armv8.2-a+fp16 -fopenmp` 编译运行 `shm_hccl/test_v7_q8_team.cpp` 与 `shm_hccl/test_v8_pipe.cpp`（覆盖 `OMP_THREAD_LIMIT=1,4,10`）。

2. 三机隔离真卡（`127.0.0.1:18004`）四级验收门禁（严禁仅凭 `/health` 200 判定成功）：
   - 映射与分支核验：核查 4 个 TP worker 的 `/proc/<pid>/maps` 确认实际加载的新 `.so` 路径及 SHA256，确认日志中 4 个 rank 均命中新图捕获与算子分支标记、零报错、零 `halfstate rejected`。
   - 冷测与基线一致性：确认卡温冷却至 `<60°C`（避开 `80°C+` 降频干扰）后，完整跑通 `check_v9_cold.py --baseline` 五项（3 轮换盐 20K 冷首字、20K/30K 三点正倒序召回与追问、`6K/20K + 4` 混跑、B16 `0/35/120 ms` 错峰 `96/96`、6 短题对照；纯算子/通信优化须 6/6 输出 SHA256 与步数一致，树投机优化须过有理数分布无损单测并在 30 题配对对照中证明净加速）。
   - 真实多轮 Agent 画像基准（新增必测）：构造 4 个不同系统前缀交替请求的 `30K` 历史 + `~2.4K` 非 256 对齐增量尾块多轮滚动基准，实测增量 Prefill TTFT（目标 `<1.3 s`）、多槽草稿快照恢复率（目标 `>85%`）与热解码吞吐。
   - 深度质量与跨机交叉复现：涉及 `DDTree`、`MLP W4A8`、`INT8 KV` 或混批调度的候选必须通过 `qwen38_v2/tests/verify_27b_deep_quality.py` `7/7` 及 `accept_27b_online.py --case support --batches 8,16 --rounds 4 --stagger-ms 0,35,120` `288/288`。最终胜出组合须在至少两台实验机（如 `ljsan2` 与 `ljsan4`）独立复现并将原始哈希与日志落盘至 `qwen38_v2/SPRINT_V12.md`。

3. 主控启动 SOP 与安全纪律：
   - 第一步：主控按第 1 章排空 `:8080`、将路由切至单节点 `ljsan3` 并停止 `ljsan1/2/4` 的 `qwen38-27b-v11`（保留原容器与 `/home/models/q38-v11-prod` 不动）。
   - 第二步：并行拉起第 3 章的 4 个 Neon High 与 4 个 Astra 6.3 High Worker，立即全速推进赛道 A/B/C/D 代码开发，分批投递至 `ljsan1`、`ljsan2`、`ljsan4` 三机并发实测。
   - 第三步：将通过独立审计与双机复现的改动合并回本地主工作树，销毁已合并的 `share` worktree 与远端临时实验容器/草稿文件，但保持本地 Git 工作区未提交（**严禁自动 `git commit` 或 `git push`**，方便用户直接审阅 `git diff`）；未经用户再次明确授权，绝不触碰线上 `ljsan3` 或将实验版切入正式路由。
