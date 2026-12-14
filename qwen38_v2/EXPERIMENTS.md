# 27B Agent 与客服实机验收

## 测量口径

LJSAN 4 节点，每节点 4×310P3 TP4，vLLM-Ascend `v0.34.0rc1-310p`，主模型 W8A8，DFlash2 MLP，KV 4 GiB/卡，204800 上下文。仅使用合成请求。正式路由与实验端口分开验收；实验均不改原容器、原库和原编译缓存。正式路由开启 `ROUTER_SHARED_PREFIX_MIN_BYTES=4096` 后，在 8080 实测两个双轮 Agent 会话与三个独立客服会话全部正确，首轮冷请求后分别命中 4096 和 3584 token。串行及并发对照见 `qwen38_v2/README.md`。

`qwen38_v2/tests/verify_27b_deep_quality.py` 检查数学、乱码、生成代码、中文工具、会话记忆、长文本召回与四路隔离；在节点宿主机执行，生成代码仅在无网络、无挂载、只读、限权的临时 Docker 容器内运行。`bench_27b_suite.py` 的 B1 为三题均值，B4 为总吞吐，20K 文本随机；不同节点的一轮采样不能证明某个开关的净收益。`profile_27b_breakdown.py --mode parse --log-file run.log --metrics before.prom after.prom` 单独统计隔离时段的投机接受率。`ASYNC` 时间包括主机提交与等待，不等同于各 NPU 核时；B4 的每步估算不作为独立的设备时钟。

## A 轮：同版本整机对照

以 `f1a6657` 加本轮补丁和修复过 OpenMP 缩组的 SHM v7 为共同基线。表中 `T=0.6, top_p=0.95, top_k=20`，B1 每题上限 192 token。节点目录 `qwen38-v3-Kf5MnyHZbRZc` 下的 `a-quality.log`、`a-perf.log`、`a-report.log` 为原始依据。

| 节点与开关 | 深度质量 | B1 tok/s | B4 总 tok/s | 20K 冷/热首响应 | 全套平均每次投机产出 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 2：三项关闭，阈值 65536 | 7/7 | 41.13 | 90.16 | 23.08 / 1.01 s | 3.408 |
| 3：上下文视图，阈值 40960 | 7/7 | 40.21 | 84.87 | 25.34 / 1.06 s | 3.422 |
| 4：视图、CoW 直接复制、MRoPE 批量写入，阈值 40960 | 7/7 | 39.59 | 93.78 | 23.45 / 1.07 s | 3.389 |

不推广 `SHM_HCCL_OMP_MAX_ELEMS=40960`。单卡 `tests/bench_w8a8_nz_scale_27b.py` 对 8/16/24/32/48 行的 gate_up 和 down 均通过位一致检查。stride 8→1 虽能缩短单独矩阵乘，8 行时两段含前置算子的总耗时却从 437.20 增至 467.45 µs；48 行合计从 505.86 降至 496.30 µs。保留原布局。

## B 轮：长文本与并发正确性

在隔离实验端口运行下列命令，不要用线上其他请求的计数器做差。首响应为客户端收到正文或工具片段的时间，热追问倒序检查三处随机核验码。缓存分子为 `usage.prompt_tokens_details.cached_tokens`。

```bash
python3 qwen38_v2/tests/accept_27b_online.py --base "$BASE" --case long --tokens 20k,50k,100k --followup --require-cache
python3 qwen38_v2/tests/accept_27b_online.py --base "$BASE" --case agent --lines 128 --rounds 3 --require-cache
python3 qwen38_v2/tests/accept_27b_online.py --base "$BASE" --case support --lines 64 --batches 1,4,8,12,16 --rounds 3 --require-cache
```

2 号机，三项开启，原阈值，最多 8 个执行槽位。`b-long-*.jsonl`，每档 1 次冷启动和 1 次追问，不能代表 P95。

| 实际 prompt token | 冷首响应 | 追问首响应 | 追问缓存 token | 正序/倒序 |
| ---: | ---: | ---: | ---: | :--- |
| 20002 | 22.52 s | 0.64 s | 19968 | 3/3、3/3 |
| 50002 | 64.82 s | 1.22 s | 49664 | 3/3、3/3 |
| 100002 | 156.75 s | 1.27 s | 99840 | 3/3、3/3 |

客服专项要求每条精确返回本请求的订单号和取件码。三个 A 轮实验实例均在 16 并发出现错位或截断，不能用原 7/7 替代并发验收。B 轮将异构 logits 的短切片写改为整行索引，负数 KV 清零块 ID 在进入原生 memset 之前报错。分别试过 8 执行槽位、扩大图至 128 token、9–16 路动态缩至 3 个草稿，仍能复现。关闭异步调度的对照也出现错误。以上均非可直接推广的解决方案。

## 复现与定位

绕过分片采样、取消共享前缀、关掉 DFlash2 延迟回写和扩大递推核使用范围后仍能复现错码。原生 `--prefill-schedule-interval=6` 通过了固定请求，但在随机请求中仍有一次截断。关闭投机的对照通过客服 B16 的 48/48，吞吐为 58.26 输出 token/s；深度套件 6/7，生成代码的隔离执行返回 1。将新预填充与在途解码完全隔离且限制 8 个槽位能通过这组测试，但长生成会阻塞新请求，未采用。

`vllm_ascend/attention/gdn_attn_builder.py:629` 可以将二维 `spec_state_indices_tensor` 用作卷积索引。镜像的 `csrc/moe/causal_conv1d_v310/op_host/causal_conv1d_v310_tiling.cpp:308-316` 给卷积传入行跨度，而本仓库 `qwen38_v2/csrc/gdn_27b_ascendc_310p.cpp:519,615` 直接读取 `cacheIdxGm.GetValue(r)`。在 `arange(32).reshape(4,8)` 上，旧版实际读取 `[0,1,2,3]` 而非 `[0,8,16,24]`。现在 `qwen38_v2/patches/gdn_ascendc_27b.py` 的 `_get_cached_decode_meta` 只给卷积传连续首列，递推仍保留每行所有回滚检查点。`tests/test_gdn_decode_slots.py` 覆盖一维、二维、非连续、填充和前步接受长度大于本步长度。

在 3 号机恢复 16 槽、原图覆盖、原异步调度和 7 个草稿后，修复版 `f-default.log` 固定 52 条、`f-support.jsonl` 随机 123 条和 `f-quality.log` 7/7 通过。额外压力测试使用 `--case support --batches 8,16 --rounds 4 --seed 1027 --lines 64 --require-cache`，分别加 `--stagger-ms 0`、`35`、`120`，每档 96 条。3 号机索引修复版和 4 号机叠加 K3 的版本在三种到达间隔下各通过 288/288；4 号机另外通过固定 52 条、随机 123 条和深度质量 7/7。不要用调度间隔掩盖索引错误。

## K3 整行读写

`qwen38_v2/csrc/dense_attn_27b_ascendc_310p.cpp` 在带门控、每行不超过 4096 个 FP16 元素且按行并行时，将 QKV+gate 整行读入片上缓存，沿用原 FP32 RMSNorm 和 NeoX 旋转，按 Q、K、V、gate 分组写回。`qwen38_v2/tests/bench_k3_rows.py BASELINE_SO CANDIDATE_SO` 对 TP4 的 6 个 Q 头、1 个 KV 头、256 维头、64 维 RoPE 比较两个独立库。4 号机 `k3-row.log` 的 9 组逐位一致，包括三轴不同与无门控；ABBA 设备计时 8 行 23.85→23.85 µs，64 行 39.09→30.15 µs，1024 行 613.65→420.67 µs，4096 行 2758.06→1728.92 µs。只覆盖投影后的拆分、归一化和旋转，不是注意力打分、KV 读取或整个模型的加速比。

## 修复版整机结果

4 号机静态 7 草稿、4096 块、原调度，`validated-perf.log`：`T=0.6, top_p=0.95, top_k=20` 单请求 43.66 tok/s、83.46 ms/step，B4 总 92.36 tok/s；20K 冷/热首响应 22.87/1.00 s。相比 A 轮单步耗时没有明显变化；A 轮与本轮接受长度不相同，且 A 轮存在并发状态错误，因此不能视为纯算子加速。

2 号机修复版 8192 块 `large-long-*.jsonl`：20K、50K、100K 首响应分别为 20.91、61.55、150.36 s，同会话倒序追问为 0.60、1.17、1.22 s，三处核验码全部正确。与 B 轮相比还改变了并发槽位和 K3 等，不能将差值全归因于块大小。

已测试的动态投机配置为 `num_speculative_tokens_per_batch_size=[[1,8,7],[9,16,3]]`，保留 DFlash2 的 8 token 双向草稿块，只在调度器选择验证长度。镜像 `vllm_ascend/_310p/worker/v2/model_runner.py:501-531` 将不等于 `decode_query_len` 的批次切到 eager，缩短验证长度不保证提高端到端吞吐。该版本 `model_runner.py:217-225` 还要求 MTP，不支持 KV transfer；当前路由只选择节点，不跨机复制缓存。

4 号机修正卷积索引后，在相同输入种子、相同图配置下，静态与动态两种方案均通过 7/7、固定和随机订单以及错峰检查。16 并发的 0、35、120 ms 三档错峰，静态总输出分别为 51.21、50.83、42.88 tok/s，动态为 44.24、42.32、37.69 tok/s（含等待、预填充）。依据 `stress-*.jsonl` 与 `dynamic-stress-*.jsonl` 保留静态 7 草稿。

## 长短请求混跑门禁

前述测试只证明各负载独立通过。合成 20K 冷输入开始 1 秒后，再向同一实例发 4 条短客服请求；要求长文三点召回正确、短请求返回自身订单和取件码。复测命令：

```bash
python3 qwen38_v2/tests/accept_27b_online.py --base "$BASE" --case mixed --tokens 20k --batches 4 --lines 64 --rounds 2 --seed 337 --require-cache
```

在 2、3 号机的 `mixed-compare.jsonl`，串行时都正确；混跑时两组都出现错码或重复数字。覆盖所有 1 至 16 请求数的捕获图后，4 号机 `g-mix20.jsonl` 仍有失败。这个问题不同于卷积首列索引错误，尚未定位到具体底层算子。

`QWEN38_ISOLATE_LONG_PREFILL=1` 将 `long_prefill_scheduler.LongPrefillScheduler` 传给 vLLM `--scheduler-cls`。在当前 TP4、单 DP、异步 FCFS、无 KV transfer 配置下，通过临时限制 `max_num_active_reqs`，对 prompt 长度超过 `max_num_scheduled_tokens` 的请求单独准入。依据为镜像 `vllm/v1/core/sched/scheduler.py:132-140,1094-1102` 和 `vllm/config/scheduler.py:266-291`。这是规避方案，不是算子修复。它按总 prompt 长度判断，包含命中缓存的长会话；同节点其他请求可能一直等到长请求生成完毕。2 号机 `mixed-check.jsonl` 两轮全部正确，短请求在单机上仍等待约 23 秒，因此应结合多节点路由。不能对单机宣称混跑延迟改善。

## 正式入口的长请求权重

`ROUTER_LONG_REQUEST_BYTES=16384` 只对 `/v1/chat/completions`、`/v1/completions` 和 `/v1/responses` 生效。对新会话选路时，每条超过阈值的活跃请求按 `ROUTER_MAX_ACTIVE_PER_NODE`（此处为 12）计入负载。请求体字节数只是提示，不等于模型 token 数；既有会话粘性优先，客户端断连和重试时也释放计数。关闭设为 `0`。它与 `ROUTER_SHARED_PREFIX_MIN_BYTES=4096` 的作用不同，后者仅在负载相同的情况下优先选有共享前缀的节点。

在同样三台后端（2、3、4 号机），两轮各一条 20K 冷请求，1 秒后插入 16 个客服请求。所有 32 个合成订单、两次长文三段召回均正确；P95 为最近秩，样本较少，仅用于这一负载的对照。首响应 P95 降低 83.7%，但中位数增加约 0.48 s；不能解读为所有请求都提速。

| 入口与日志 | 客服首响应 P50 | 客服首响应 P95 | 客服输出 tok/s（含等待） | 长文首响应 P50 |
| :--- | ---: | ---: | ---: | ---: |
| 未加权 `mixed16-before.jsonl` | 1.91 s | 24.66 s | 11.28 | 22.33 s |
| 独立候选 `mixed16-candidate.jsonl` | 2.23 s | 3.87 s | 64.31 | 22.51 s |
| 加权上线 `mixed16-live.jsonl` | 2.39 s | 4.01 s | 62.75 | 22.51 s |

```bash
python3 qwen38_v2/tests/accept_27b_online.py --case mixed --base http://127.0.0.1:8080 --tokens 20k --batches 16 --lines 64 --rounds 2 --seed 337
```

单节点直连使用 `--require-cache` 校验预热，跨节点的第一批请求不能假设每台都已命中。`--case mixed` 的短请求时间从客户端发起短请求开始算，`output_tok_s` 是短请求总输出量除以短请求批次墙钟时间，不含整组长请求独占的剩余时间。

## 四机上线与回滚

正式入口是 1 号机的 `vllm-router.service`，端口 8080。四台运行 `qwen38-27b-v3-safe`，各自通过 `safe-check.log` 的并发、工具调用、20K + 4 路混跑和 `safe-quality.log` 的 7/7 后才加入路由。先迁移 2、3、4，再迁移 1，最终已撤下临时的 `70-v3-drain.conf`。每台发布目录是 `/home/models/qwen38-v3-Kf5MnyHZbRZc`，在此目录执行 `sha256sum -c safe-manifest.sha256` 可复核 10 个补丁、3 个算子库和 1 个通信库。运行时依赖 `bulk/` 和 `shm_hccl/`，不可当作实验缓存清理。

四机正式入口的合成验收使用以下命令。首轮路由计数从 0 开始，至两轮混跑结束共 146 次转发（含 `/tokenize` 和预热等），1 至 4 号机分别为 23、44、39、40 次，`failed_requests` 均为 0。该计数不代替应用层断言。

```bash
BASE=http://127.0.0.1:8080
check=qwen38_v2/tests/accept_27b_online.py
python3 "$check" --base "$BASE" --case agent --rounds 3 --lines 256 --require-cache
python3 "$check" --base "$BASE" --case support --seed 6821 --batches 1,4,8,16 --rounds 3 --lines 64
python3 "$check" --base "$BASE" --case long --tokens 20k,50k,100k --followup --require-cache
python3 "$check" --base "$BASE" --case mixed --tokens 20k --batches 16 --lines 64 --rounds 2 --seed 337
```

三组 Agent 均正确完成工具调用、工具结果回填与追问，三阶段首响应 P50 分别是 7.54、0.66、0.69 s。纯客服通过 87/87，B16 的 48 个请求首响应 P50/P95 为 1.52/3.18 s，含等待总输出 107.49 tok/s。两轮 20K + B16 混跑长文召回及 32/32 条客服均正确，客服首响应 P50/P95 为 1.88/3.87 s，输出 85.37 tok/s。依据：1 号机 `live-route-agent.jsonl`、`live-route-support.jsonl`、`mixed16-final.jsonl`。不能把四机 B16 当单机 B4，也不能用四机与三机的差异估算加权策略的收益。

当前镜像的 `torch_npu/op_plugin/atb/_atb_ops.py` 通过 `torch.ops.atb` 导出 `_npu_paged_attention_splitfuse_v2`。核对 `torch_npu/lib/libop_plugin_atb.so` 的算子签名及 `vllm_ascend/_310p/attention/attention_v1.py:291`，此调用没有独立的 K/V 反量化系数输入。保留原 KV 格式，未验证 INT8 KV，不能据此推断其他内核或硬件也不支持。

### 正式版本的长文与单机性能

按 5%、50%、95% 三处插入合成核验码，首轮正序、追问倒序均严格匹配。下表各一组，不是分位数。日志在 1 号机 `live-route-long.jsonl` 和 `live-route-50-100.jsonl`。

| 实际输入 token | 冷首响应 | 热追问首响应 | 追问缓存 token |
| ---: | ---: | ---: | ---: |
| 20001 | 22.45 s | 0.65 s | 19968 |
| 50002 | 64.30 s | 1.17 s | 49664 |
| 100002 | 157.78 s | 1.26 s | 99840 |

单机基准沿用 `bench_27b_suite.py` 的 `DEFAULT_CASES` 和 `run_b4_concurrent`，`T=0.6, top_p=0.95, top_k=20`。4 号机正式容器直连，B1 每题上限 192 token，B4 每条 200 token；三轮各核对完成计数增量恰为 7，测量前后无运行和等待请求。每轮 B1 先对三题求平均，再求三轮均值。详见 4 号机 `safe-perf-06.jsonl`。目标不是验收实测值，以下四项均未达标。

| 指标 | 实测 | 原目标 |
| :--- | ---: | ---: |
| 短输入 B1 步时 | 83.35 ms（42.54 tok/s） | 70–75 ms |
| 100K 步时，冷/热 | 120.26 / 119.73 ms | 90–100 ms |
| 20K 冷首响应，正式入口召回题 | 22.45 s | 15–18 s |
| 单机 B4 总吞吐 | 88.96 tok/s | 110–125 tok/s |

100K 步时另测，不用仅输出 21 token 的召回题推算。通过 8080 固定同一合成会话，2 号机 `/v1/completions` 同一份技术文档两次各生成 192 token，`ignore_eos=true`。首末输出间隔除以该后端 `vllm:spec_decode_num_drafts_total` 增量，冷热分别为 6.013 s / 50、8.740 s / 73；两次均核对完成计数仅增加 1。数值是客户端估算而非 NPU 核时。见 1 号机 `live-100k-decode.jsonl`。

### 故障切换与回退

1 号机的 `router/failover.log` 对应独立回环路由，使用与正式入口字节一致的代码，只将测试进程内 2 号机的地址临时指向未监听的本地端口。`/v1/models` 在收到上游响应前连接失败，重试至 3 号机，健康探针摘除再恢复 2 号机，原会话继续命中 3 号机。没有停生产节点，也没有验证中途断开的 SSE 能续传。

只回退长请求加权时，在 1 号机将 `/etc/systemd/system/vllm-router.service.d/61-v3-long.conf` 移到配置目录外，保留 `60-v3-prefix.conf`。若需回退代码，`/opt/vllm-router/router.py.pre-long-Kf5MnyHZbRZc` 是仅前缀版，`router.py.pre-v3-Kf5MnyHZbRZc` 是本轮前的原版。每次重启前确认 `/router/status` 的 `total_active_requests=0`，执行 `systemctl daemon-reload`、`systemctl restart vllm-router` 后核对健康节点集合。重启会清空会话映射。

模型回退须逐台操作。先用临时 systemd drop-in 设置 `ROUTER_BACKENDS` 为其余健康节点，确认路由已经移出目标节点，且该节点 `/metrics` 的 running 和 waiting 都为 0。再停止 `qwen38-27b-v3-safe`，启动保留的旧容器：1、3、4 号为 `qwen38-27b-v2`（8000），2 号为 `qwen38-27b-allin`（8004，另核对 8000 转发）。不要重跑默认部署脚本覆盖旧容器。先直连检查健康、质量、并发和混跑，未通过则维持摘除；通过后再恢复路由并核对 `/router/status`、会话和失败计数。新旧容器的 Docker 重启策略均为 `no`，主机重启后需核对服务及端口转发。
