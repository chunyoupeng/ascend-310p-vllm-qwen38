# 20K 冷请求：v8 TP4 实验

2026-12-15，Qwen3.8-27B W8A8，单机四卡 310P3。目标是 20,000 个未命中 token 从发请求到首个非空正文的中位数不超过 13.000 秒。最好复测 13.906 秒，尚差 0.906 秒；不是已经达到 13 秒。所有新路径默认关闭，不是生产发布包。

## 结果

同一合成中文聊天输入（含模板，prompt_sha256=493484e645ce6a9fc48b132e33625ad2427eeb9b84e7e39613176f5a6d7166b2），单并发、T=.6 / top_p=.95 / top_k=20，seed 6251，关思考。先用 512 token 预热进程，每次全新 cache_salt。计时排除编码和 /tokenize，包含连接、发包和响应。每次返回 OK，逐条核对 usage、KV 实算均 20,000，缓存与抢占为 0，两项计数各加一，前后空闲。每个配置三次，单位为秒，Profiler 请求不计入成绩。1 号机承载其他 CPU 业务，不能用它的绝对延迟与 4 号机归因。

| 机器 / 方案 | Prefill 中位 | 首正文中位 | 三次首正文 |
|---|---:|---:|---|
| 4 / v5，前轮恢复后 | 22.324 | 22.388 | 22.442、22.388、22.333（范围见 SPRINT_V7） |
| 4 / full，首触 + 16 段 + 两段 MLP | 14.933 | 14.997 | 15.037、14.997、14.933 |
| 4 / fullconv，再加卷积 | 14.418 | 14.482 | 14.618、14.482、14.448 |
| 4 / fullconve，再重叠相邻层投影 | 13.984 | 14.049 | 14.084、14.049、13.965 |
| 4 / fullconvq，试连续 DMA 队列，不采用 | 14.089 | 14.153 | 14.209、14.129、14.153 |
| 4 / fullconvm，以 fullconve 为基础合并 WY 搬运 | 13.842 | 13.906 | 14.028、13.906、13.872 |
| 2 / fullconvm，另设 OpenMP 主动等待 | 13.899 | 13.963 | 14.011、13.963、13.933 |

本轮 4 号机原 v5 的无采集预热 20K 为 22.460 秒（一次）；表中三次 v5 来自上一轮同机同输入的回切验证，非同期随机对照。2 号机 v5 历史中位数 22.612。两机末次配置都比各自历史基线少约 38%，不据此断言线程等待策略有收益。4 号机的 HTTP 响应头约 42 ms，不代表开始出字。1 号机 40 MiB 通信单改 21.503、含 3584 尾和 NUMA 首触 19.548、再加 P2 和卷积 17.140 秒。

## 轨迹与取舍

4 号机 rank 0 原版 20K 采集到 4096×4 + 3584 + 32，不是 4096×4 + 3616。288 个 WY 标记；包含尾部解码的轨迹跨度 22.741 s，设备算子并集 10.871 s。输出投影和 down 至归一化 / Add 的空档合计约 11.13 s，包含同步、调度与通信等待，并非可全部移除的通信时间。PagedAttentionDecoderNzMaskKernel 2.54 s、TransData 1.34 s。多流组合中有 ConcatD 等打断相邻关系，不能拿同一间隙估算所有归约耗时。

v5 通信器初始化在服务 CPU 绑核之前，4 号机曾有全部 rank 的 SHM 映射都在 NUMA 0。仅在已验证的 64 核鲲鹏 920 拓扑，按 TP rank 在 CPU 2–13 / 18–29 / 34–45 / 50–61 首触，主线程随后恢复亲和。SHM 保留 FP32 两两相加，锁页双向分片，四 rank 投票统一路径。16 片时保持 10 线程不变，避免每片 10→4→10 反复重建线程。按元素数选大包，不承诺仅 B1 才命中。单机在 1023..4097 行的 11 个尺寸用两个种子校验逐位、缓冲尾部、命中计数；4096 行 13.134→8.553 ms，2048 行 6.958→4.293 ms。微测不等于整机。

MLP 将大块切成两半，计算流执行归一化和矩阵乘，侧流以事件同步串行归约；另测优先排输入和三、四段，未优于 P2。跨层 D 保留全量隐状态抽头与 FP16 BA，前置部分输出和下一层输入投影；每个 rank 的 B/C/D 路径分别覆盖 16/15/32 层，末层走原 P2。Q8 仍需重新捕获。卷积只替换符合条件的 ≥1024 行单路预填充，32 行仍走原厂；24 组 stride、初态、回滚行和跨块的输出与全部状态逐位相同。WY 限单序列 768/672 块，只改打包和回写，原四次 BMM 不变。原生切片出现 storage_offset 警告，另以 CPU 打包回写、零偏移 NPU BMM 为基准，两种形状各两种子、中间量及完整矩阵逐位通过。各微测不能相加。

## 验收

fullconvm 两机均通过换盐隔离（0/6656/0/6656）、前缀编辑、约 20K 与 30K 三点召回及倒序追问、6K/20K 各一轮加 4 路客服混跑。B16 同时到达与 35/120 ms 错峰，两台各 48/48。召回及客服用贪心检验，不与冷测速混用。4 号机 20,002 token 召回冷 13.907 s，追问命中 19,968 为 0.585 s。30,002 召回冷 22.933 s，追问命中 29,696 为 0.910 s（各一次，不是 30K 正式基准）。

双图捕获中每个 rank 看见 qkvz=96、gate_up=128、down=128、out=32。相同六个短生成各 192 token，输出哈希、步数和逐位置接受数与 4 号机恢复 v5 后的记录一致，4 号机 42.15、2 号机 41.85 tok/s。未跑完整 204800 生成或全量学术评测，不承诺长文本逐字等价，未验证多租户和长期负载。

## 隔离复现

以 `SPRINT_V5.md` 的 v5 发布包为基线，先在独立副本验证 `v5.sha256`，不要以整个当前工作树覆盖发布目录。仅在已授权、已摘流、无其他 TP4 的空闲节点操作；原容器、缓存与路由另存。复制当前仓库中下列文件到同一新目录 `$LAB`：`experiments/v8/usercustomize.py`、`patches/{v8_*.py,gdn_ascendc_27b.py}`。从仓库根目录在原 310P 镜像构建，使用绝对路径：

```bash
bash shm_hccl/build_shm.sh shm_hccl/shm_hccl_v8.cpp "$LAB/libshm_hccl_v8.so"
bash qwen38_v2/csrc/build_gdn_27b_310p.sh qwen38_v2/csrc/v8_conv.cpp "$LAB/libv8_conv.so"
bash qwen38_v2/csrc/build_gdn_27b_310p.sh qwen38_v2/csrc/v8_merge.cpp "$LAB/libv8_merge.so"
export PYTHONPATH="$LAB:$V5/qwen38_v2/patches:${PYTHONPATH:-}"
export SHM_HCCL_LIB_PATH="$LAB/libshm_hccl_v8.so" SHM_HCCL_FP16_REDUCE=0 SHM_HCCL_LARGE_OVERLAP=1
export SHM_HCCL_V8_PIPE=1 SHM_HCCL_V8_TILES=16 SHM_HCCL_V8_THREADS=10 SHM_HCCL_V8_MIN_ROWS=1024
export OMP_DYNAMIC=FALSE OMP_THREAD_LIMIT=10 QWEN38_V8_FIRST_TOUCH=1
export QWEN38_V8_PIPELINE=2 QWEN38_V8_PIPELINE_FULL=1 QWEN38_V8_EDGES=D
export QWEN38_V8_CONV=1 QWEN38_V8_CONV_LIB="$LAB/libv8_conv.so" QWEN38_V8_MERGE_LIB="$LAB/libv8_merge.so"
```

这是额外环境，不是完整部署命令。沿用 v5 的其他参数、4096 预算、204800 长度和 1+7，回环端口 18004，独立编译缓存。不要让全仓库包路径覆盖扁平补丁目录，不得用 `-s` 或 `PYTHONNOUSERSITE` 禁掉 usercustomize。2 号机另加 `OMP_WAIT_POLICY=ACTIVE GOMP_SPINCOUNT=3000000`。在宿主机跑：

```bash
python3 -B qwen38_v2/tests/bench_v7_prefill.py --port 18004 --lengths 20000 --rounds 3 > fullconvm.jsonl
```

检查四个 rank 的 V8-NUMA、V8-EDGES armed 及 B/C/D hit 4096/3584、V8-CONV hit、V8-MERGE hit 768/672、SHM 投票及 dispatch，不能仅看健康检查。实测后入口增加了失败退出与复用 v5 runtime 实例的保护；这些加载保护有 CPU 测试，未重新做整机对照。关闭时停止隔离实例，恢复原容器和原缓存，不要对已经捕获的图原地切换。

各机记录：`/home/models/q38-bench-archive-20261215/v8-2329/`，用 `sha256sum -c records.sha256` 核验。1/4 号机有 `trace/r0.json`、`trace/r0/{op_summary*,task_time*}.csv` 和原始采集，2 号机有独立微基准。可用 `python3 qwen38_v2/scripts/v8_prefill_trace.py op_summary.csv --task-time task_time.csv` 离线复核。主树保留固定线程版本（v8 C++ 源摘要 77431fbb，搭配 v7 源 baa06215），混合与连续 DMA 仅为对照，不是推荐配置。
