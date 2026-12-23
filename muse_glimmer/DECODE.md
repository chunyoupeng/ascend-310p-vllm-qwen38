# Muse Decode 四档实测与选档

`dflash/width.patch` 是 R2 的四档实验补丁，未上线。仅用于独立副本，不能把仓库里 Qwen 的 1+7 专用图当作 Muse 的 1+3 或 1+5 图。真机记录见 `EXPERIMENTS.md`。

## 隔离测量

除非用户另行批准停服，始终留一台接待；不把基准指向路由或接待机。在已摘流的单台 TP4 宿主机上运行。先确认无其他请求、目标端口仅监听回环，服务使用相同模型版本、量化、思考与工具解析器、上下文、图捕获和调度配置。需要 `/tokenize`、`/metrics`、`/v1/chat/completions` 与宿主机 `npu-smi info`。先用实际返回值确认 `reasoning_effort` 及模板参数生效、`low`/`high` 未被忽略。

每次只运行一个已验证的引擎，由启动器配置关闭投机、1+3、1+5、1+7。`--width` 只声明要核验的档位，不会切引擎。不要向现有固定 1+7 的图或核直接传更小的宽度。若服务缺少某档或指标，先补服务端支持；不得用截断七位计数来推测其耗时。

在仓库根目录执行，示例为实际关闭投机的实例；先设置 `LAB_HOST` 为已摘流实验机的准确主机名，替换模型名及隔离端口。每次安全切换引擎后改 `K` 并重新运行同一命令，四档全部完成再对照：

```bash
K=0
python3 -B -m muse_glimmer.bench_decode --isolated-host "$LAB_HOST" --port 18005 --model "$SERVED_MODEL" \
  --width "$K" --prompt 13849 --tokens 4096 --rounds 3 > "decode-$K.jsonl"

python3 -B -m muse_glimmer.bench_decode --compare \
  decode-0.jsonl decode-3.jsonl decode-5.jsonl decode-7.jsonl
```

默认中文、代码、长文和工具四题，`low`、`high` 分开；可先用 `--cases long --efforts low` 验证一组。每组先预热一次，再三轮独立冷测。所有轮次使用同一合成背景并按聊天模板精确校准输入，不是 Pi 会话回放。`temperature=0.6, top_p=0.95, top_k=20, seed=6251`，每次更换 `cache_salt`。若超出预算或回答被截断，排查原因、必要时统一加大输出预算重跑四档，不能只保留较短的成功样本。

## 12 月 23 日 R2 隔离副本

3 号机 `.15` 独占，原 3 号 Qwen 停止，主路由停止；恢复及授权记录见 `HANDOFF.md`。实验根 `/home/models/muse-r2-lab1223`，`engine/` 是 2 号 `/home/models/muse-vision-tp4-r2/` 下 `muse_glimmer/`、`qwen38_v2/`、`shm_hccl/` 的未改动副本，不含原生产日志。1 号的 `Muse-Glimmer-1.5-30B-{w8a8,assistant-w8a8}-310p` 两个完整目录复制到实验根，`bench/` 下放仓库的 `muse_glimmer/{bench_decode,decode,cooldown,client}.py` 和 `muse_glimmer/dflash/`。仅可在确认旧实例退出、四卡无进程、无入口或在途连接后执行：

```bash
cd /home/models/muse-r2-lab1223/bench
K=7  # 7 / 5 / 3 / 0 各一次，顺序切换，不同时启用
bash muse_glimmer/dflash/launch.sh "$K"
# 调用方应把长任务放入有租期的后台作业，失败不自动重试或替换样本
MUSE_LAB_MAX_C=75 timeout 5400 bash muse_glimmer/dflash/measure.sh "$K" > "k$K-long.jsonl" 2> "k$K-long.err"
```

启动器只新建 `engine-k$K`、`cache-k$K` 和 `muse-r2-dflash-k$K`，默认拒绝已存在的实验副本；停止后保留目录。切换前检查全部试验已结束、无连接、`/metrics` 中 running/waiting 都为 0，核对容器 ID 后仅 `docker stop -t 60 <该实验容器 ID>`，复核四卡已释放。不要改原容器参数、原模型文件和共享缓存。`measure.sh` 使用回环 18004，逐组 warmup+3，`low` 后 `high`；第一档健康等待原设 600 秒，因 3 号机械盘冷装较慢，后续上限 1080 秒，温度阈值和每轮冷却超时不变。

`dflash/width.patch` 仅适配原 R2。宽度 `Q=K+1` 同时决定真实草稿层、选择器、采样器、验证行数和目标图 `[Q,2Q,4Q]`；0 档移除 `--speculative-config` 和草稿模型目录，不停用目标前缀与思考。Q4/Q6 的每槽标量 token、有效位及偏移表按 8 个 int32 对齐，单独处理稀疏索引；物理存储的额外列不进目标验证。Q4/Q6 的投影不支持旧 `csrc/mm.cpp` 快路径，走现有 `npu_quant_matmul`，因此不能从七位接受计数推断短图成本。原文件 SHA-256：

```text
ba07758ae5950dacb84906e1a4b59d5dafbf0ea7aaa8fa6e3c887e3b6c557a24  muse_glimmer/patches/dflash2/dflash2_muse_310p.py
5edfab34581091b5a6ce41991753b2879a3c41f46288cf06236740e8d833dd31  qwen38_v2/patches/dflash2_opt_27b.py
43eb00cac3baa4c40b10a73865272297a4377f6a31242244431e44c0049e60ce  muse_glimmer/scripts/launch_prod_muse.sh
```

在另一个 R2 副本应用 `width.patch` 和 `test_width.patch` 后，用同版 `quay.io/ascend/vllm-ascend:v0.34.0rc1-310p` 无 NPU 映射容器运行 `TORCH_DEVICE_BACKEND_AUTOLOAD=0 MUSE_GLIMMER_310P_PATCHES=0 python3 -B -m pytest -p no:cacheprovider -q muse_glimmer/tests/test_dflash2_muse.py -k 'slots_and_sparse_walk or accept_identical or rejection_distribution'`。CPU 回归涵盖 Q4/6/8/16、相邻/非连续槽位、混合尾轮、相同概率与拒绝分布。证据均保存在 `muse_glimmer/evidence/1223/decode/`；构建结果和 CPU 校验不是推理性能。

## 高温与独立诊断

本轮用户白板 #133 允许温控放宽。默认门限仍为 `<60°C`，设置 `MUSE_LAB_MAX_C=75` 后须 `<75°C`，测前检测到 `≥80°C` 则立即停下人工复核。两档不混算。3 号的实验文件 `k7-lab75.jsonl` 于 04:25:23 UTC 完成首个 `low` 请求的起测，收尾 84°C，下一次请求被拦；不要自动循环重启。复核物理身份、上次请求状态、各板 `npu-smi info -t health -i <板号> -c 0`、温降、客户端已退出和回环端口空闲后，才可用 `timeout 850 bash muse_glimmer/dflash/isolated_round.sh 7 low k7-lab75.jsonl >k7-low-r1.log 2>&1` 接续一轮。该入口追加检查最高起始温度 ≤63°C、各卡 `health`、实验实例和监听状态，记录每约 11 秒的温度以及请求结束后逐卡健康状态，再由人工复核，不自动启动下一轮。要求同一次引擎启动、同一温度组、每个文件仅一种 effort，按已存在的预热和轮次递增，不能删除不利样本；换引擎必须另起新组。脚本校验主机启动摘要、请求 SHA-256、档位和样本顺序；引擎实例身份另查容器 ID。不可与其他客户端并行。

3 号首次长文预热的分时日志在 `evidence/1223/decode/k7-warmup-intervals.log`。检查逐窗口 `Drafted` 与 `Accepted` 汇总和响应计数一致后，排除含 Prefill 和结束空闲的首尾窗口，按 `7000 / Drafted throughput` 换算 Q8 每步毫秒。14 个完整窗口为 88.51–90.10 ms，前后七窗均值 89.07、89.53，平均推进量却在 1.46–2.18 间波动。未见步时骤变不等于没有降频，不能用这些窗口代替三轮速度。末卡温降见 `thermal-check.log`。

3 号恢复到与预热相同的 55/56/54/63°C 后，04:44:52 UTC 人工单发第 1 轮，`evidence/1223/decode/k7-low-r1.{jsonl,log}` 留有完整结果。输入 13849、零缓存/抢占、输出 3043（思考 31）正常停止；预热和实测正文、步数 1681、接受位置 `[741,308,137,74,46,33,22]` 均相同。实测 Prefill 8.144 秒，首事件 8.295、首正文 9.094、服务端 Decode 151.053 秒，`3042 / 151.053 = 20.139 tok/s`，89.859 ms/步。相比 45 tok/s 仍低约 55%。回复覆盖性能、可靠性和评估，63 个段落互不重复，但正文 5006 字符、其中 3747 个基本中文汉字，显著超出“约一千五百字”，不认定通过全部质量要求。从 63°C 起末卡 44 秒到 80°C、约 110 秒到 84°C，连续五次采样 84°C，四卡前后 `health=OK`、无错误码。确认空闲后停止 3 号实验容器。仅一轮，不给中位数、无四档结论、不可与另一台机器的样本拼组。后续用更冷机器独立建组，优先 `MUSE_LAB_MAX_C=68`，与 75 组分开。

三个候选均独立于首轮测量，不默认启用：

1. `dflash/block_build.patch` 在原始 R2 的单独副本上启用已有整块验证分支，用 `bash muse_glimmer/csrc/build_dflash2_muse_310p.sh` 编译到独立的 `libdflash2_muse_block_310p.so`，原库保持不变。`evidence/1223/decode/build-block.log` 仅证明构建成功。先在空闲卡运行 `python3 -B qwen38_v2/tests/check_v6_block_kernel.py <原库> <新库> --device 0` 对照十对确定性用例，之后才考虑在独占 R2 引擎透传 `MUSE_DFLASH2_ASCENDC_LIB` 指向候选并检查各 rank 实际加载路径。只有对照的目标分布、输出质量和端到端吞吐均满足要求才保留，不因抽样文本变化判定一定退化或一定改进。
2. `dflash/overlap.patch` 在 `width.patch` 之后应用，另将 `dflash/overlap.py` 复制到实验副本 `muse_glimmer/patches/dflash2/`。仅在诊断容器里创建 `/tmp/muse-overlap.start`，对独立 B1 合成题采集 rank 0 的 256 个完整验证步，`/tmp/muse-overlap.jsonl` 只记录概率和接受数，不记录 token ID；拷回项目并移除标志后再测。它会同步拷回 CPU，绝不可计入性能对照。由每分片 20 个已缩放 logits 重建目标条件分布 p，q 用真实草稿概率；`coverage` 是草稿 16 个候选覆盖的目标质量，`agreement` 为两者交叠概率。`untruncated_q_overlap` 只在相同的实际候选前缀下重算草稿温度曲线，既不改目标温度也不能预测线上吞吐。仅 Q8 独立记录可用 `python3 qwen38_v2/tests/v6_block_verify.py < trace.jsonl` 比较串行与整块理论推进量。
3. `dflash/mm_short.patch` 是独立窄行投影候选。应用到单独 R2 副本并运行 `bash muse_glimmer/csrc/build.sh mm`，保留 M=8/16/32，新增 M=1/4/6。M<8 且标量 stride=1 时只按元素读取实际缩放值，不从不足 32 字节的有效张量读取完整块。先在释放的卡上运行 `MUSE_TEST_NPU=1 python3 -B -m pytest -q muse_glimmer/tests/test_muse_kernels.py -k test_mm`，须核对 ND/NZ、逐元素结果和替换缩放值后的图重放；通过后仍须单独对照整机测量。

3 号两个候选已分别在 `/home/models/muse-r2-lab1223/{block,mm-short}` 下编译，不改原库。实际功能校验入口为 `cd /home/models/muse-r2-lab1223/bench && timeout 240 bash muse_glimmer/dflash/check_kernels.sh`；需先确认四卡完全释放。只映射设备 0，不加载模型，使用复制的仓库 `qwen38_v2/tests/check_v6_block_kernel.py` 和带 `mm_short.patch` 的 R2 测试。构建证据为 `evidence/1223/decode/{build-block,build-mm-short}.log`。`kernel-pairs-v1.log`：只读工作目录使 CANN 无法创建 `/lab/kernel_meta`，第一个 `Identity` 失败，此后同一进程的数值输出不可信。`kernel-pairs-v2.log`：改到容器私有 `/tmp`，但直接覆盖 `PYTHONPATH` 使 CANN 导入 `tbe` 失败。正确做法是 `/lab` 仍只读，工作目录 `/tmp`，容器内在原 `PYTHONPATH` 之前加 `/lab`。这两次都不能据以评价 MM 性能或质量。

05:06:50 UTC，3 号单卡 NPU0 起测时四卡 56/54/52/59°C，`evidence/1223/decode/kernel-pairs-v3.log` 确认串行/整块 10 对全部通过，MM 的 5 组 `(K,N)` 与插件检查合计 6 项通过。`mm_short.patch` 中每组行数 M=1/4/6/8/16/32，ND/NZ 两种输入均对 CPU 参考值零误差，M<8 替换 token 缩放值后两次图重放均正确；未获得候选性能或启动后的整机质量证据。此后 3 号交给 ABC 作 A，1 号 `.13` 的 `muse-s6-1223b` 停止后改作短答诊断。1 号实验根与 3 号同名，仅复制 `engine`、`mm-short` 和 `bench/muse_glimmer`；权重和助手直接使用原有 `/home/models/Muse-Glimmer-1.5-30B-{w8a8,assistant-w8a8}-310p`，不能把 3 号的 1+7 温度组和 1 号的数据拼成档位对照。

短答诊断：仅在通过相应算子检查、实验副本尚未启动且四卡空闲时，`MUSE_DIAG_SESSION=1 MUSE_DIAG_OVERLAP=1 MUSE_SHORT_MM=1 bash muse_glimmer/dflash/launch.sh 5` 选择 1 号 Q6 的独立副本。三个选项均默认关闭；分别安装 `s6/session_tokens.py`（需另外放到 `bench/muse_glimmer/s6/`，仅容器内 `/tmp/muse-session-tokens` 标记存在时复用）、概率诊断与各 rank 捕获图键日志、窄行投影库。`timeout 1200 bash muse_glimmer/dflash/diagnose.sh 5` 用独立短答收集概率，完成后复核 `/tmp/muse-overlap.start` 已不存在，结果用 `python3 -B -m muse_glimmer.dflash.overlap_report <路径>` 在本机复算。核验 `127.0.0.1:18004` 独占、健康和实际宽度后，`MUSE_LAB_MAX_C=68 python3 -B -m muse_glimmer.dflash.quality 5 retrieval low` 单发一次完整 13849 三项检索；`tool` 则检查调用 ID、名称和参数。`quality_only=true` 的短答不参与长文吞吐对照，也不代表四档 A/B 已完成。

1 号 Q6 真实短答功能记录 `evidence/1223/decode/k5-{capture.log,retrieval.jsonl,retrieval.err,overlap.jsonl,overlap-report.json}`：目标图日志见 `3/3`，四个 rank 各自报告宽度 6、连续槽位 4 图、索引 3 图和通用的上下文图。05:23:10 UTC 起测 57/64/56/60°C，低思考 13849、73 输出含 55 思考，正常结束，答案 `933933,564245,942183`，14 步实提 70 个草稿，逐位接受 13/12/12/11/10。同步诊断的 14 步只说明短检索题易提议，不是长文达标证据。首位候选覆盖 99.36%，概率交叠 95.19%，四次首次拒绝中三次目标端概率为零，已有整块验证算法无法追回这三次；串行和整块估计均约 4.932 个 token/步，未启用整块候选。

1 号完整长文概率诊断另用 `MUSE_LONG_DIAG=1 timeout 1600 bash muse_glimmer/dflash/isolated_round.sh 5 low k5-long-diagnostic.jsonl`；必须先复核没有会话分词标记及其他请求，仍同一 `13849+4096` 请求，起测 `<60°C`、只发一次，不进入中位数。下一档可选 `MUSE_DIAG_PHASES=1` 安装 `dflash/phases.py`，仅在独立诊断容器内创建 `/tmp/muse-decode-phases` 后的新请求激活，最多 32 个 B1 完整投机步。四个 rank 的 `[Muse decode phase]` 记录分别分析，不能累加为用户时间。`execute` 是同步的目标前向（含准备），`target_sample` 包含 LM head 和验收，`context` 为上下文图，`selector` 为候选走查，`store` 为概率保存，`proposal_other` 含草稿图、元数据和延迟提交，另记 `post` 与 `finish_other`；均为含同步开销的互斥诊断值，不应当作无扰动核耗时。

05:53:50 UTC，1 号从 51/59/50/55°C 单发上述同步长文诊断。`evidence/1223/decode/k5-{long-diagnostic.jsonl,long-diagnostic.log,overlap-long.jsonl,overlap-long-report.json}`：`request_sha256=618bc1…` 与 3 号 K7 同题，2136 输出含 66 思考，正常停止，2641 个基本汉字仍超篇幅。1166 轮提议共接受 545/232/99/55/39，实际推进 2135，即 1.831 token/步。仅首 256 步同步抓取 p、q，不能将耗时当作正式测量。首位 118 次接受、113 次提议在目标裁剪后支持集外；第 1–5 位首次拒绝共 242 次，其中 202 次 p(d)=0。串行与整块的条件期望估算分别 1.95773 和 1.96156（+0.20%），不启用整块。首位 16 候选覆盖目标概率 0.7959、实际交叠 0.4920；仅去掉草稿 top-p 并调整草稿温度的六档固定前缀估计都不超过 0.493，不能推出在线收益。板 96 峰值 81°C，四卡前后健康，后续组暂停复核，Q6 于 05:58:27 空闲后停止，未达三轮证据要求。

2、4 号独立复现会话时使用新根 `/home/models/muse-r2-session1223`，其下 `engine` 须为干净的 `/home/models/muse-vision-tp4-r2` 副本，`mm-short/muse_glimmer/csrc/build/libmuse_mm.so` 取 1 号同一通过验证的 `6165b36a…` 版，权重仍取本机 `/home/models`。`launch.sh` 按物理地址区分目录，禁止在原先实验的 ViT 插件副本上复用。2 号若保留 8000 监听，仅容许 PID 对应 `python3 /tmp/tcp_fwd_8000_8004.py` 的单个原转发器，三端口均须无连接、8004/18004 空闲。`MUSE_DIAG_QK=1` 仅安装热后缀审计依赖和插件，实际调用约束见 `s6/HOT_QK.md`。

## 1 号 1+3 实际执行与耗时分解

`MUSE_DIAG_PHASES=1 MUSE_DIAG_OVERLAP=1 MUSE_SHORT_MM=1 bash muse_glimmer/dflash/launch.sh 3` 捕获 `[4,8,16]`，分别 `bash muse_glimmer/dflash/diagnose.sh 3` 和 `bash muse_glimmer/dflash/diagnose.sh 3 phases`。`evidence/1223/decode/k3-{capture.log,retrieval.jsonl,overlap.jsonl,phases.jsonl,phases.log}` 记录完整 13849 三段检索。low：78 输出含 60 思考，20 步实提 60、接受 20/19/18。high：378 输出含 360 思考，130 步实提 390、接受 108/77/63，扣除末轮额外验证 1 个，实际推进 377。两次均正常结束、答案 `933933,564245,942183`、无抢占或 KV 命中，低思考同步采概率，高思考同步测阶段，均不计长文速度。

high 的 128 条阶段记录覆盖四个 rank 各 32 个完整验证步，每步 8 个互斥计时各一次。rank 0 先按步加总后取中位为 91.871 ms；按阶段分别取中位：目标执行 66.815、目标头和采样 5.378、post 0.292、context 1.701、selector 0.848、store 0.684、草稿图及其余 14.970、finish 1.220 ms。四个 rank 的单步目标执行占比中位 72.6–72.8%。计时包含同步，不按单次测量倒推无同步吞吐。

无同步长文预热：`timeout 1100 bash muse_glimmer/dflash/isolated_round.sh 3 low k3-low60.jsonl`，起测 48/54/47/50°C。`k3-low60-r0.log` 记录 70/80/71/74°C 峰值；96 号连续四次 80°C，结束 77°C，各卡健康，但必须暂停复核。输出 2566 含 32 思考，正文 3091 个基本汉字，1402 步接受 682/322/160，85.882 ms/步、21.303 tok/s，仅预热。复核后单轮追加需显式 `MUSE_REVIEWED_LONG=1`，要求预检和实际 POST 前最高 ≤52°C，各卡无告警，测中约 3 秒采样，超过 80°C 或状态异常则中断此单客户端，检查运行和排队是否清空，不能自动续发。所有测量以实际起测记录为准。首次正式轮在 47/52/46/50°C 通过预检，06:58:49 UTC 读到 70/81/71/74°C，触发自动关闭本条客户端，随后确认运行和等待均为 0，07:02:25 四卡健康无错码，温度回落 52/60/51/56°C。`k3-low60-r1.log`、`k3-low60-r1-health.log` 记录了这次中止；未取到完整回复，不计入任何成绩。没有完成四档长文 A/B，勿将不同主机、诊断、预热或短答合并。

## 读数与选档

每行包含实际回答、工具调用、`usage`、门禁温度、请求摘要、服务端 `queue_s`、`prefill_s`、`cached/new`、抢占和实际 `draft_tokens`。先检查正常结束和内容质量；脚本能核对工具名称、ID 非空及参数，不能证明代码可执行、思考等级已生效或回答等质。`first_event_s` 从 POST 前到首个生成事件（可含思考），`first_content_s` 到非空正文，纯工具调用另看 `first_tool_s`。空角色帧只记 `first_sse_s`。

仅接受独占实例上一次成功请求的指标差，校验实际输入、零缓存、零抢占和各位置接受总数。`decode_s` 取服务端 `request_decode_time_seconds_sum` 差；`advanced = completion_tokens - 1` 扣除预填充产出的第一个 token，包含实际生成的思考与工具 token，不凭客户端 SSE 分包推算。无投机每步一个 token；有投机要求 `draft_tokens = steps × K`，每位置接受率为该位置接受数除以 `steps`，不是给定前一位已接受的条件概率。`ms_per_step` 是整轮草稿及验证等开销，并非单个核耗时；`decode_tps` 用实际推进量除以服务端 Decode 时长，避免把末轮多验而未返回的 token 算入吞吐。

`--compare` 在每个题型与思考等级内检查四档主机、Linux 本次启动标识摘要 `boot_tag`、起测温控组与请求摘要一致（所有实验机均同名 `hw`）、每档都有第 0 轮预热，随后至少三轮实测且连续、数量相等。输出各档速度中位数和相对原始 1+7 的建议档位，不修改服务。`decode.DraftPolicy` 每个同质工作负载独立使用一个实例，`observe(Sample(...))` 记录各已支持档位最近的观测，`choose(current)` 在各档窗口已满且中位数优势超过 3% 时才换档。窗口和阈值为可配置策略，不是实测定论。仅在请求边界选择已就绪并通过质量校验的图，不为换档迁移会话或丢弃前缀；没有等价执行路径时保留原档。短工具题速度不能替代长文目标，三轮不能支持稳定性或 P95 结论。
