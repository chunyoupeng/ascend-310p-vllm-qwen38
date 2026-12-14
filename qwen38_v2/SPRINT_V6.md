# Sprint v6：310P3 TP4 真卡对照

基线是 `45a1b25` 加 `SPRINT_V5.md` 的组合版。2026-12-14 在路由外的 2、3 号机使用 `v0.34.0rc1-310p` 原镜像，独立目录 `/home/models/q38-v6-0927/`、回环端口 18004。两机分别用 CANN 编译 8 个库，`build.sha256` 文件摘要均为 `566f297ffa826a6568182a8cf7c9973d4243e6aedddddfac4e3f7861f4e3f2c5`。不改 8080 路由。

首轮 2 号机 `combo` 开整块验证与链式恢复，3 号机 `base` 关闭这两项；两机均启用 v5 投影和历史恢复，均关闭提前建组。各自 `logs/q38-v6-{combo,base}-maps.txt` 中四个 TP 进程分别映射 `libv6_block_verify.so` 和 `libdflash2_sampling_ascendc_310p.so`。两台四个 rank 都捕获了 16 层双图，投影各为 gate_up=128、down=128、qkvz=96、out=32。

## 首轮结果：不同机器，不能直接归因

3 号机对照的原六题为 41.275 tok/s，历史 v5 为 41.263，六条摘要、步数、逐位置接受数均相同。2 号机候选为 41.984 tok/s，只有 3/6 比本轮对照快。扩展到 6251–6260 每种子三题、每题 192 个输出 token，按 case、种子、温度、提示长度、命中量、输出长度配对。见两机 `logs/{base,combo}-{short,extra}.jsonl`。下面每格为整组 tok/s 和总验证步数。

| 负载 | 3 号机 base | 2 号机 combo |
| :--- | ---: | ---: |
| 编码 | 41.39 / 576 | 44.77 / 535 |
| 推理 | 31.91 / 746 | 30.40 / 791 |
| 数学 | 58.19 / 408 | 59.65 / 402 |
| 合并 30 条 | 41.27 / 1730 | 41.67 / 1728 |

候选 18/30 更快，低于 40 的次数从 13 到 10。加权步时 80.251→79.585 ms，有效产出 3.312→3.316 token/步。按种子把三题共同重采样 10000 次（Python random，种子 6251），整组 TPS 相对差的第 2.5/97.5 百分位为 −5.90%/+7.53%。仅三道不同题，不能据此认定整块验证稳定有益。

100K 文档种子 6251、请求种子 6251–6254。原题 1 冷 7 热，七次均命中 99840，四个 rank 各有七条 2048 行恢复记录，随后重跑六道短题，两个版本各自前后摘要、步数、逐位置接受数 6/6 相同。3 号机本轮基线与同机 v5 历史八条摘要、步数及接受数 8/8 相同。

| 100K 负载 | 3 号机 base | 2 号机 combo |
| :--- | ---: | ---: |
| 8 条解码 tok/s | 41.446 | 42.233 |
| 7 条热请求 tok/s | 40.608 | 43.248 |
| 热请求步数 | 356 | 336 |
| 热请求平均 TTFT | 1.154 s | 1.142 s |
| 热请求平均完成时间 | 5.857 s | 5.559 s |
| 低于 40 tok/s | 4/8 | 3/8 |

候选 8 条分别为 36.277、35.626、41.118、51.736、33.625、50.869、46.425、52.078 tok/s。只有 4/8 更快。单独第 4 条从 65 步降至 40 步，已经超过热请求净节省的 20 步；第 1 条冷请求从 43 步增至 57 步。这不是普遍加速的证据。原始测量见 `logs/{base,combo}-long.jsonl`。

## 短题：整块验证

3 号机 `/home/models/Qwen3.8-27B-DFlash2/config.json:10,15` 为 block_size 8、selector_top_k 16。`/home/models/q38-v5-45a1b25/logs/combo-short.jsonl` 六题共 345 步，七位累计接受数为 244、173、123、92、71、57、45。只有累计计数，无法还原被拒后各位置的概率。以 80.50 ms/步计算，60 tok/s 需要 4.83 个有效 token/步，比现有 1146/345 多约 45%。

原版首次拒绝就停止。候选按 Sun 等人的《Block Verification Accelerates Speculative Decoding》使用已计算的后续目标行。令 p、q 为裁剪后的目标和草稿条件分布，d 为该行提议。初值 w=1，每行更新为 `min(1,w*p(d)/q(d))`。当 w 部分下降且后续 p(d)>q(d)>0 时可能追回长度；若 p(d)=0，后续不能恢复。用更新前的 w 计算 `r=[w*p-q]+`、R 为 r 的总质量，在没有更长前缀胜出时以 `R/(1-w+R)` 停止并从 r 归一化采样。实现从前向后保留最深的成功位置，最终以最后一个 w 决定是否接受全部草稿并采样奖励位。沿用原来的两组随机数以及 packed 输出协议，采样文本不要求与 v5 同种子逐字一致。

`csrc/dflash2_sampling_ascendc_310p.cpp` 仅对 TP4、B1、完整 1+7、随机 top-k 20、K16 稀疏草稿生效。七行有效位、token 对齐和正概率支持在接受判断前一次核对，任一失败整块走原版。默认构建不编译该分支。实验库单独命名，不应覆盖基线。额外扫描及更多行的概率处理可能抵消步数收益。

`tests/test_v6_block_verify.py` 对 10 棵非平稳条件树穷举草稿、停点和多块拼接，用有理数核对联合分布与期望长度。临时 CPU 适配层将同一 C++ top-k 内核的张量和向量 Exp 换成宿主实现；9 对确定性用例通过，另以种子 144 的 4096 条四符号随机轨迹对照反向停点计算，八种输出长度均覆盖，token、计数及打包结果一致。2 号机真卡 `logs/block.log` 原夹具 9 对通过；`logs/block10.log` 改成独立 anchor=79、七个不同提议 ID，加入在第 5 行补采另一个分片 ID 40，10 对全部通过，包括贪心、概率失效回退、奖励位及 packed 输出检查。复测命令：

```bash
# 工作目录 qwen38_v2，使用 v5 原版镜像
QWEN38_V6_BLOCK_VERIFY=0 bash csrc/build_dflash2_sampling_310p.sh
QWEN38_V6_BLOCK_VERIFY=1 bash csrc/build_dflash2_sampling_310p.sh
python3 -Bu tests/check_v6_block_kernel.py csrc/libdflash2_sampling_ascendc_310p.so csrc/libv6_block_verify.so --device 0
```

仅在通过后，给独立启动器传入容器内挂载的绝对路径 `QWEN38_DFLASH2_ASCENDC_LIB=/.../libv6_block_verify.so`，逐 rank 核对实际加载路径。加载器会搜索其他库，不能仅凭启动成功判定。对照组可显式指向同目录原版采样库。若已有完整七位概率轨迹，可用 `python3 tests/v6_block_verify.py < trace.jsonl` 估同上下文期望；格式见文件头，不能用已截断的接受数替代。

## 多轮：从 H 恢复再保存 H′

`patches/draft_prefix_27b.py` 将同一次调度的恢复凭证与保存凭证分开。新请求非末块先验证 H 的原生缓存插入代，清槽后还要核对双向槽位、长度和完整前缀 SHA256；仅将本轮实际投影得到的新行接到窗口上，再为 H′ 保存独立快照。没有 H 凭证时最多保存新算出的部分；没有 H′ 凭证时不能覆盖旧快照。仍只保留一个快照，不缓存上次末段、拒绝草稿或 RNG。仅适用 v5 已允许的普通长文本；起点必须准确命中且 prompt−H<2048，不能跨缺口或绕过缓存盐。

在同一源码上保持 `QWEN38_DFLASH2_PREFIX_HISTORY=1`，仅切换 `QWEN38_DFLASH2_PREFIX_CHAIN=0/1`，分别新建隔离实例。CPU 路径 98304→98816→99840 每次保存完整 2048 行，覆盖旧代重插、换盐、错误 token、槽位及缺失凭证。实机用下列宿主命令分别匹配关闭/开启状态。两组都需要新版带 rank 的日志，不能直接用旧镜像的无 rank 日志。

```bash
python3 -Bu tests/bench_v6_chain.py "$BASE_CONTAINER" --expect v5
python3 -Bu tests/bench_v6_chain.py "$CHAIN_CONTAINER" --expect chain
python3 -Bu tests/check_v5_prefix_isolation.py "$CHAIN_CONTAINER"
```

合成工单文档在 6656、7168、8192、9728 四个检查点各扩展、重复一次。逐轮核对原生 cached、四个不同 rank 各自的恢复/保存顺序和行数。关闭时后三轮预期 512/1024/1536，开启时均为 2048。它不是实际 Agent 的工具回填验收。

首轮 `logs/{base,combo}-chain.jsonl` 两边都通过四个 rank 的边界和事件顺序断言。后三次增长从 512/1024/1536 行恢复至每次 2048 行；该值是逻辑跨度，不是设备 K/V 全量读回。各版内部每次扩展与其重复请求的文本 SHA256、步数、逐位置接受数 4/4 相同。后三次扩展合并 31.29→39.53 tok/s，225→180 步，平均 TTFT 1.968→1.941 s；对应三次重复合并 31.34→39.57 tok/s，TTFT 0.579→0.581 s。两边采样算法和机器均不同，不能将差值全部归于历史恢复。

## 步时：投影与通信独立微测

v5 down/out 已输出连续 ND FP16，没有额外布局拷贝可消除。本轮没有实现矩阵乘与跨卡归约融合。`csrc/v6_mm.cpp` 只实验 K512×N128 权重双缓冲和跨步转换解包，保持 INT32 点积、FP32 先乘权重尺度再乘 token 尺度。3 号机 `logs/mm.log`，按 `tests/bench_v6_mm.py` 文件头构建。四形状通过原生、v5、v6 的 eager 与换输入图回放逐位比较。下表为三组 ABBA，12 次回放×4 展开，同一权重热测，不能直接累加成服务收益。

| 投影 | v5 中位数 µs | v6 中位数 µs | 处理 |
| :--- | ---: | ---: | :--- |
| Down | 143.10 | 139.10 | 仅此形状允许通过 `QWEN38_V6_DOWN_LIB` 试用 |
| Out | 29.58 | 29.12 | 单组有反向，维持 v5 |
| Gate Up | 266.62 | 272.19 | 变慢，维持 v5 |
| QKVZ | 103.79 | 136.45 | 变慢，维持 v5 |

3 号机 `logs/repeat-mm.log` 将计时改为 5 组 ABBA，`--unroll 1 --iters 5`，Down 206.32→207.20 µs、Out 66.06→65.88 µs，仍逐位一致。短图中提交开销占比不同，不能与前面的绝对耗时混算；Down 未在两种计时方式下都占优。

`../shm_hccl/shm_hccl_v7.cpp` 新增默认关闭的 `SHM_HCCL_Q8_EARLY_TEAM=1`。只有 ARM TP4 非分片、FP16 输入 FP32 SUM、40960 元素且 OpenMP 阈值匹配时，在本 rank 发布 D2H 完成后提前建组，各线程读取前 acquire 对端，归约结束再 H2D。相同形状的 eager 也能命中；自旋可能增加 NUMA 竞争。ARM 本地真实 NEON/OpenMP、模拟分段 DMA，线程限额 1/2/4 和动态缩组各 137 轮逐位通过。3 号机 `logs/comm.log` 用同一重编库和 `../shm_hccl/bench_v7_q8_team.py`，固定 loopback rendezvous、`OMP_DYNAMIC=FALSE OMP_THREAD_LIMIT=4 OMP_NUM_THREADS=1`、`--pin-920`。换输入回放逐位通过，检查时 A=0、B=138 次命中；三轮 ABBA 中位数 14.164→13.481 ms（−4.83%）。138 次连续归约不等于模型一步。

## 验收边界

第二轮 `ref`、`fast` 在冷启动期间主动中止，未产生第二轮服务成绩。实验容器、原始记录、后续对照方法与回退步骤见 `qwen38_v2/HANDOFF_V6.md`。

本地主树 64 项 CPU 单测、6 项路由测试通过；开启历史和链式开关后重跑 19 项前缀相关测试通过，另通过上下文选择、图暂存和 ID 转换专项。未执行 v6 真卡深度质量、Agent、并发、20K 混跑或换盐验收。

在获准使用的已摘流空闲节点，单机一次只运行一个 TP4 实例，独立代码、编译缓存和回环端口。不对在用目录执行部署器。先对单项复测 `tests/bench_v4_decode.py --case short --rounds 2` 和 `--case long --rounds 4`，再扩种子、做同机交叉对照；报告 Σ(output−1)/Σdecode_s、步时、每步有效产出、热请求 TTFT 及低于 40 的次数。先过正确性与回退，再谈组合收益。保留原 v4 容器，回退按 `SPRINT_V5.md` 核对健康、摘要及双图回放；不改 8080。
