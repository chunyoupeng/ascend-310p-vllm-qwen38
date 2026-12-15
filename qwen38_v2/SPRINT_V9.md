# 20K 冷首字：单槽归约与 GDN 双半流水

2026-12-15。Qwen3.8-27B W8A8，单机 TP4，昇腾 310P3。目标是客户端从发起请求到首个非空正文的三次中位数 ≤13.000 秒。实验使用与生产分离的回环端口 18004，不是生产发布包。

## 同输入复测

沿用 `SPRINT_V8.md` 的合成中文消息，含聊天模板精确 20,000 token，消息摘要 `493484e645ce6a9fc48b132e33625ad2427eeb9b84e7e39613176f5a6d7166b2`。单并发，关思考，T=.6、top_p=.95、top_k=20、seed=6251。每次启动先跑 512 token，再测三条，每条随机换盐。只计首个非空 `delta.content`，不取响应头、SSE 空角色或服务端计时。完整响应须为 OK。每条使用量与 KV 实算均为 20,000，缓存命中与抢占均为 0，TTFT 和 Prefill 计数各增加 1。

| 机器 / 方案 | 三次首正文（秒） | 首正文中位 | Prefill 中位 |
|---|---|---:|---:|
| 4 / v8 fullconvm | 14.028、13.906、13.872 | 13.906 | 13.842 |
| 4 / fullconvh，拆 GDN，v8 通信库 | 13.631、13.512、13.479 | 13.512 | 13.449 |
| 4 / fullconvs，拆 GDN + 单槽 | 12.518、12.452、12.424 | 12.452 | 12.387 |
| 2 / v8 fullconvm | 14.011、13.963、13.933 | 13.963 | 13.899 |
| 2 / fullconvs，拆 GDN + 单槽 | 12.561、12.492、12.516 | 12.516 | 12.452 |

两机合计六次正式冷请求均低于 13 秒。4 号同机先拆 GDN 减少 0.393 秒，叠加单槽再减少 1.061 秒。相比 `SPRINT_V7.md` 中的同机 v5 历史中位数（4 号 22.388 秒、2 号 22.612 秒），首正文延迟分别下降 44.4% 和 44.7%。这些数据来自依次运行的版本，不是随机交叉实验。

v8 是上一轮同机结果；2 号当时另设了 OpenMP 主动等待。本轮两机均用 v5 环境加下述相同优化开关。2 号额外在模型加载时核验 BA 权重，不在计时路径。不要用不同机器的时差估算单项收益。

## 改了什么

`v9_pipeline.py` 在原 v8 的 48 层 GDN 上运行。单序列未填充的 4096/3584 行保留完整 FP16 BA 投影，按 2048/1792 行拆分。主流完成前半输出投影后记录事件，再排后半卷积、门控、WY、HO 和投影，侧流等待前半事件，归约前半输出。两半都在同一计算流中，4 次通信的次序不变。其余形状、图捕获及非目标元数据走原 v8，不切分注意力或跳过历史。

`v9_halfstate.py` 只在 64 行递推块边界分割。第一半的末状态直接用 FP32 传给第二半，不能通过 FP16 缓存中转。卷积沿用前半末尾的原始行。仅在后半结束时按原类型写回 SSM。WY 搬运核新增 384/336 块，仍用原 BMM。保留完整 residual、DFlash2 抽头、204800 上下文及 1+7。

`shm_hccl_v8.cpp` 在 PIPE=1 下可选循环复用共享中转区。锁页 DMA 仍双缓冲，SUM 仍以原顺序 FP32 运算。前一片各 rank 发布 SUM 后已读完上一片输入；各 rank 发布下一片输入时也已读完前一片结果，故输入与结果区分别只需一槽。此开关按通信量触发，不限于 B1。四 rank 需一致投票，默认不复用。2 号独立 TP4 对照 2048 行单次 4.280→3.780 ms，4096 行 8.541→6.984 ms；双槽 2048 行只改善 3.26%。未启用跳过本地分片拷贝、提前计算下一层 GDN 或跨机并行。

## 隔离复现

这里的源码和二进制摘要对应 v9 实测时的版本。v10 已扩展通信库和流水入口；要精确复测历史 v9，请先按文末路径校验归档，使用其中的 `fullconvs/` 补丁与库及 `slots/libslots.so`。使用当前工作树验证 v9 默认路径时，另用独立缓存，先取消 `QWEN38_V9_LOOKAHEAD`、`QWEN38_V10_*` 和 `SHM_HCCL_V8_LANE_GATHER`，不要把重新编译的库当成原二进制。

先按 `SPRINT_V5.md` 取得完整 v5 独立副本，验证发布清单 `v5.sha256` 的摘要 `92d690e22dd7b1d4f8b2003d45ec4a33cefa55567ff4be77855d04d2df190ca0` 及内容。仅在已摘流的空闲 TP4、独立编译缓存运行，不能覆盖生产目录。按 `SPRINT_V8.md` 构建三个实验库和设置全部 v8 开关，使用当前工作树的 C++ 文件重编，旧版通信库不支持槽，旧 WY 库会拒绝半块。用以下扁平目录替代 v8 的实验入口，`$LAB`、`$V5` 均为绝对路径：

```bash
cp qwen38_v2/experiments/v9/usercustomize.py "$LAB/"
cp qwen38_v2/patches/{v8_*.py,v9_pipeline.py,v9_halfstate.py,gdn_ascendc_27b.py} "$LAB/"
export PYTHONPATH="$LAB:$V5/qwen38_v2/patches:${PYTHONPATH:-}"
export QWEN38_V9_PIPELINE=1 QWEN38_V9_HALF=1 SHM_HCCL_V8_SLOTS=1
```

按 v5 参数运行，维持 4096 预算与 204800 上限。实测通信库 `e645d94f`、卷积 `8627f2fe`、WY `23802eca`；`v9_pipeline.py` `778f203b`、`v9_halfstate.py` `5749e63c`。确认四票均为 1835024，首次大包 `tiles=16 direct=0 requested_threads=10 slots=1`。确认 `[V9-PIPE] armed 48`，B/D 两路与 `[V8-EDGES]` C 路各有 4096、3584 命中，`[V8-MERGE]` 命中 384/336，无 `halfstate rejected`。V9 直接调用卷积核，不要求另有 V8-CONV hit。核对四个工作进程 `/proc/<pid>/maps` 的 5 个 v5 算子库和 3 个实验库路径与 inode。核对双图合计 `qkvz=96,gate_up=128,down=128,out=32`，以及短 ATB 和长 split 两条回放记录。

```bash
python3 -B qwen38_v2/tests/bench_v7_prefill.py --port 18004 --lengths 20000 --rounds 3 > fullconvs.jsonl
python3 -B qwen38_v2/tests/check_v9_cold.py fullconvs
```

`check_v9_cold.py` 额外限制排队 <10 ms，按未舍入值判定。加 `--baseline /path/to/after-short.jsonl` 时还要求同目录同前缀的 `-salt`、`-long`、`-mixed`、`-short`、`-b16` 五份 JSONL。短题按题型和种子配对，比较温度、输入长度、缓存、输出长度、输出摘要、步数和逐位置接受数。用 4 号机回切 v5 后的六题作统一参照，文件 SHA256 为 `e66ba9197b03ba7b11acadbf4b6795a70de74997f1c5c57e42a88d90a28a51d9`。

在同一隔离实例上，确认没有其他请求后顺序执行验收。`$CONTAINER` 是当前实验容器名，`$V5_SHORT` 是上述 v5 短题基线的绝对路径。不要并发运行这些脚本，避免污染单请求计数。

```bash
set -e
base=http://127.0.0.1:18004
accept="$V5/tests/accept_27b_online.py"
python3 -B "$V5/tests/check_v5_prefix_isolation.py" "$CONTAINER" > fullconvs-salt.jsonl
python3 -B "$accept" --base "$base" --case long --tokens 20k,30k --followup --require-cache > fullconvs-long.jsonl
python3 -B "$accept" --base "$base" --case mixed --tokens 6k,20k --batches 4 --lines 64 --rounds 1 --seed 337 --require-cache > fullconvs-mixed.jsonl
python3 -B "$V5/tests/bench_v4_decode.py" --case short --rounds 2 > fullconvs-short.jsonl
for ms in 0 35 120; do
    python3 -B "$accept" --base "$base" --case support --batches 16 --lines 64 --rounds 1 --seed 337 --stagger-ms "$ms" --require-cache
done > fullconvs-b16.jsonl
python3 -B qwen38_v2/tests/check_v9_cold.py fullconvs --baseline "$V5_SHORT"
```

## 验证范围

两机各自通过换盐隔离（0/6656/0/6656）和前缀编辑、20K/30K 三点召回与倒序追问、6K/20K 各加 4 路客服混跑。B16 同时到达和 35/120 ms 错峰合计 96/96。两机各六条 192 token 短生成与 v5 参照的输出摘要、步数、逐位置接受数一致；串行解码 4 号 42.58、2 号 42.27 token/s。另测的 20K 召回题首字分别为 12.542、12.462 秒，追问命中 19,968 token 后分别为 0.567、0.582 秒；这些贪心验收请求不计入冷测三次。

两台机器都核对了四个进程各 8 个库的实际加载路径及 inode。合并日志中 14 类命中标记各出现四次，日志未逐行标明 rank，不据次数单独证明每个 rank 的执行路径。

2 号机额外在模型加载时用 `check_v9_ba.py` 对原始 FP16 BA 做了逐位对照，48 层、4096/3584 行、两种子、四 rank 均通过。最终方案仍保留整块 BA，不需要在推理时执行该测试。

2 号机 `bench_v9_halfstate.py` 对比整块与两半：两种行距、冷/热初态、连续块和 32 行尾块，输出、完整卷积状态与 SSM 逐位通过。4096 行独立计算 5.9964→6.0318 ms，单独拆分并不更快，收益来自并行。4 号机 `bench_v8_merge.py --half` 的 768、672、384、336 四种块数均通过双种子中间矩阵、完整结果及独立主机布局对照。独立运行须先加载原厂 custom_transformer 算子路径；设 `QWEN38_310P_PATCHES=0`，保留卷积与合并库路径和 `QWEN38_V9_HALF=1`。

记录目录为 2、4 号机各自的 `/home/models/q38-bench-archive-20261215/v9-0049/`。`sha256sum -c records.sha256` 核验归档，`sha256sum -c sources.log` 另验与本地逐项比过的 15 个文件。`fullconvs.jsonl` 是正式成绩，`fullconvs-maps.log` 是库映射。2 号同目录有 `after-short.jsonl`，4 号使用 `/home/models/q38-bench-archive-20261214/v7-2252/after-short.jsonl`。

本地 CPU 回归 158 项通过，另有 207 个子测试通过；AArch64 OpenMP 模拟 DMA 在 1、4、10 线程上均通过。未跑 204800 全长生成或完整学术评测，未验证长期多租户负载，不能据此承诺任意长文逐字等价。
