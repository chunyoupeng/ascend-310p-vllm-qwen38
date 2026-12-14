# Qwen3.8-27B：310P3 TP4 的 B1 解码实测

主模型仍为 W8A8，GDN BA 和 KV 仍为 FP16，SHM 归约仍用 FP32。未改 DFlash2 1+7、草稿 MLP 量化选择、拒绝采样或会话隔离。两项 TPS 目标没有稳定达到。以下均为合成数据，不用在线请求做 profile。

## 发布状态（2026-12-14 UTC）

四台均已预置并校验同一发布包。2、3 号机直连运行 `qwen38-27b-v4`，各自 `logs/live-pass`、`logs/live-quality.log` 7/7、两套图四 rank、2,028→2,081 token 跨阈值追问、长短交替和 20K 混跑通过。1、4 号机运行 `qwen38-27b-v3-safe`，v4 容器仅创建。四台直连健康，但正式 8080 仍由 1、4 号机接流，不是四机 v4 上线。两次切流等待都未获得空闲窗口，后续自动任务已停止。

1 号机 `/etc/systemd/system/vllm-router.service.d/70-v4-drain.conf` 是临时后端名单。继续时先复查在途请求和连接；将 2、3 号机接入并验证后，再逐台摘除并更新 1、4 号机。四台通过各自质量和双图验收后再撤下临时名单，保留 `60-v3-prefix.conf` 和 `61-v3-long.conf`，通过 8080 执行 `EXPERIMENTS.md` 的四机入口验收。未经切流验证不可把下列直连数据当生产入口结果。

## 同机对照

3 号机每次只运行一个 TP4 容器，v3-safe 原配置与 v4 双图均在回环端口 18004 测试。`tests/bench_v4_decode.py` 使用相同问题、种子、温度 0.6、top-k 20、top-p 0.95，每条输出 192 token。短题是 `tests/bench_27b_suite.py` 的编码、推理、数学，种子 6251 和 6252；长题是固定技术文档的总结与对比，种子 6251。首问和追问的问题不同，不能把两题差异直接归为缓存效应。

| 负载 | v3 步时 | v4 步时 | v3 整组 tok/s | v4 整组 tok/s | 逐题算术平均 tok/s，v3 → v4 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 短输入，6 条 | 83.52 ms | 81.82 ms | 39.77 | 40.60 | 44.54 → 45.45 |
| 100K，2 条 | 120.78 ms | 93.78 ms | 28.24 | 38.07 | 29.33 → 39.63 |

整组速度是 `Σ(output−1) / Σ(decode_s)`，步时是 `1000 × Σ(decode_s) / Σ(steps)`。`decode_s` 为首末非空 SSE 文本片段间隔，不含预填充；片段可能合并多个 token，故为客户端估算。旧记录可用 `ms_step × steps / 1000` 还原时间。`tok_step = 1 + accepted / steps` 可能含末步被长度上限截掉的候选，不能替代实际输出数。测前测后都要求无运行和排队请求，完成计数恰好增加一，禁止混入带 profiler 的请求。

短题 6/6 的输出文本摘要、接受数、步数均一致，长文跑完再次执行六题仍与原版一致。100K 的两次输出摘要均变化：浮点运算顺序不同，不能声称与原版逐位等价。首题从 34.997 到 47.492 tok/s，追问从 23.670 到 31.764 tok/s。合计从 112 步变为 107 步，因此吞吐改善既包含步时降低也包含接受数变化。冷首响应 157.60 → 158.96 s，无改善；新内核不接管预填充。

再用种子 6251–6254 做四轮长文，两题共 8 条，首条 `cached=0`，另 7 条各复用 99,840 token。每步平均 94.30 ms，整组 33.21 tok/s；其中 7 条缓存请求合计 31.83 tok/s。不能把第一次冷请求的 47.61 tok/s 当成稳定吞吐。按实测步时，短题要达到 60 tok/s 需要每步输出约 4.91 个有效 token；100K 要达到 40–50 tok/s 需要约 3.77–4.71 个，实测八条合计约 3.13 个。不同内容的可预测程度仍是限制因素。

复测目录为 3 号机 `/home/models/q38-v4-6050/logs/`。两版分别见 `ref-{short,long}.jsonl`、`dual-{short,long}.jsonl`，多轮和长短交替见 `dual-hot.jsonl`、`dual-back.jsonl`。文件名 hot 不代表每条请求都命中；按实际 `cached` 分类。每次更换版本先暖机，冷文档必须检查 `cached=0`，否则更换文档种子并对两版重测。以下命令只在摘流、空闲、单副本上运行：

```bash
python3 -Bu tests/bench_v4_decode.py --case trace --tokens 64 --temperature 0
python3 -Bu tests/bench_v4_decode.py --case short --rounds 2
python3 -Bu tests/bench_v4_decode.py --case long --rounds 1
python3 -Bu tests/bench_v4_decode.py --case long --rounds 4 --doc-seed 6251
python3 -Bu tests/bench_v4_decode.py --case short --rounds 2
```

2 号机另用正式端口 8004（加入路由前）复测，`logs/live-{short,long,100-recall}.jsonl`：短题 6/6 文本摘要匹配 v3，步时 81.32 ms、整组 40.85 tok/s。两种种子的 4 次 100K 生成合计 35.17 tok/s、93.24 ms/步，首条冷输入 47.80 tok/s，三条热输入 31.88–32.91 tok/s。另用独立文档做正序和倒序召回，100,001 个输入 token 冷首响应 156.76 s，追问复用 99,840 个 token，首响应 1.26 s。召回题不是解码跑分。

## 从时间线到改动

2 号机 v3 参考的 rank 0 在 `csv/{short,long}/op_summary_*.csv`、`task_time_*.csv`。按 `scripts/v4_trace.py --decode` 每 48 个递推核划分一个完整周期；短输入 8 个周期，100K 17 个。带 profiler 的时间与不带 profiler 的基准不能直接比较。

| 每个完整周期 | 短输入 | 100K |
| :--- | ---: | ---: |
| 设备时间线跨度 | 90.55 ms | 128.37 ms |
| 矩阵乘 | 45.22 ms | 45.17 ms |
| Attention 类别合计 | 0.34 ms | 38.75 ms |
| GDN 专用内核 | 4.01 ms | 4.01 ms |
| 无已记录计算核覆盖 | 32.64 ms | 32.11 ms |

主模型 `paged_attention_decoder_mask_0` 16 层差约 38.41 ms，解释了长文的绝大部分增量。未覆盖时段中，按相邻算子位置估算的 128+10 处归约间隙约 18.6 ms，包含等待和调度，不能与前表相加，更不是可全部移除的时间。逐步解析须区分 AI CPU、设备和主机时钟；`scripts/v4_trace.py --help` 给出抓取和导出命令。

`patches/dflash2_opt_27b.py`：通过 CPU 已知的槽号选取设备侧 32 字节偏移行，扁平化 `[slot,layer,head,window,D]` 的前四维，按 128 个 FP16 一整行写入当步的 8 个位置，避免 K/V 各两次整窗转置。只在 B1、完整 Q8 解码时用子图；不捕获会触发 aclop Slice 的非连续列拼接。每个新请求仍清空自身位置标记。草稿 top-k ID 经 int32 中转，整数范围先检查，不改概率、候选顺序或传输类型。3 号机 `draft/compare.log` 中单卡上下文更新约 2119 → 782 µs，不含 TP SUM；2 号机 `logs/id-micro.log` 中 B1 模拟 gather 的 top-k 约 628 → 419 µs，均不是整机节省时间。

`csrc/v4_attention_split.cpp`：8 个 AICore 按 128 个 token 的条带轮转读取 NZ64 页，6 个 Q 头 × 8 个 query 共享一组历史 K/V。Cube 输入 FP16；局部最大值、指数和、输出累加以及合并用 FP32。概率转为 Cube 操作数前，分子与分母同时乘以 `2^15`，降低很小的指数项先转 FP16 变零带来的偏差。最后一页只搬运有效行，避免 `0 × NaN`。`patches/v4_split_attn.py` 只额外捕获一张 B1、Q8、TP4、单 DP 的完整图；校验 16 层和持久化页表、长度、输出地址。使用现有 CPU 长度镜像选择：≤2048 保留原图，>2048 使用独立池的 Split-KV 图。非统一长度、多请求、预填充、eager 路径没有替换。

最初对所有 B1 长度都换核的 `split` 方案，短题整组速度反降至 37.95 tok/s，三题贪心输出也改变，故未采用。只捕获两个固定草稿槽并合并采样元数据的 `exp1` 实测约 84.01 ms/步，未优于参考，未引入采样改动。GDN QK 复用单层 65.77 → 65.34 µs、TP4 80KiB 分片归约结果波动，均未替换原库。不要叠加上述微基准收益。

## 距离目标的差距

短题合计实际输出量按 `(192−1) × 6` 估算，345 步，约 3.32 token/步。保持这个产出要达到 60 tok/s，必须降到 55.36 ms/步，比现有 81.82 ms 再减少约 26.46 ms。即使把 profiler 标出的 18.6 ms 归约相关间隔全部消掉也不够；这个反事实只为说明量级，并非可兑现的收益。

同一文档反复请求时，7 个热样本的实际产出约 3.00 token/步，40 tok/s 对应 75 ms/步，50 tok/s 对应 60 ms/步。单纯降低长 Attention 耗时不够。`patches/dflash2_opt_27b.py` 在收到新的请求 ID 后清空草稿环形位置，命中前缀时仅投影当前实际调度到的尾段。100K 第一题的热输入只有 `99988−99840=148` 个未命中 token，远小于草稿窗口 2048。该现象值得单独做多种子同题对照；还不能据此断言它造成全部差异。不得按复用槽位跳过清空或拼接其他会话的草稿状态。

## 因果边界与验收

镜像 `vllm_ascend/_310p/attention/attention_v1.py:288–305` 与 `attention_mask.py:24–25,102–120` 使用固定 2048×2048 ND FP16 上三角掩码、−10000、mask_type=5。`tests/bench_v4_attention_boundary.py` 独立调用原生 ATB，不加载自研库、不用图，在最后 8 个 V 写入单位阵标记。早期 query 不应读到同一序列的后续位置。3 号机 `attn/1797227692.log` 在 2049–2055、2113、3073、4097、8193 观察到原生 v2 未来位置非零；2048 和 2056 正常，逐 token PA 和显式掩码对照正常。`attn/split-b2.log` 在 99969、99975、100033 也复现。它不是跨用户泄漏的证据，不证明 v3 混跑错误的根因，更不证明其他几何都受影响或已修复。

原生诊断会因断言失败而非零退出，不能用来替代候选正确性验证。`attn/split-c-strict.log` 的独立门禁覆盖 18 个长度 × 两组输入，以及 100003 和 204800 的两个下溢样例；FP32 最大绝对误差和相对 L2 均须 ≤0.003，未来位置严格为零，eager 与变化输入的图回放逐位一致，未用尾槽注入 NaN 后结果不变。下溢测试按 FP64 闭式解另验可见标记。仅在独占空闲卡执行：

```bash
bash csrc/build_dense_attn_27b_310p.sh csrc/v4_attention_split.cpp /tmp/libv4_split.so
python3 -Bu tests/bench_v4_attention_split.py /tmp/libv4_split.so --device 0 --split-only \
  --lengths 8 9 65 129 257 1024 2048 2049 2055 2056 50000 99968 99969 99975 99976 100003 100033 204800
python3 -Bu tests/bench_v4_attention_boundary.py --device 0
```

## 开关

在 v3-safe 的 `mlp`、固定 7 个草稿、异步调度、长请求隔离和 4096 预算基础上，新增的四个开关默认关闭。`QWEN38_SPLIT_KV=1` 既用于构建也用于启动；`csrc/build_all_27b_310p.sh` 在该开关打开时构建 `libv4_split.so`。`QWEN38_DFLASH2_CTX_GRAPH=1` 与 `QWEN38_DFLASH2_FLAT_RING=1` 配套使用，`QWEN38_DFLASH2_ID_CAST=1` 启用候选 ID 转换。部署时必须检查四个 rank 各有 16 层双图捕获记录和 `path=ATB`、`path=split` 两种首次回放，不能只看健康检查。仓库的默认部署器会覆盖同名容器，不用于直接覆盖现有回退版本。

本轮使用独立目录 `/home/models/q38-v4-6050/release/`，执行 `sha256sum -c release.sha256` 可复核 11 个 Python 补丁、4 个计算库和 1 个通信库。清单 SHA256 为 `1c953ce407612769d184f74aa4b108f241a09c5eb3f11e91f2a3c947a7f610ea`，`libv4_split.so` 为 `03fa5f819ae5c7455272a2ec98e5b918588bd324ab174d5e141f8a483fa5c00b`。不使用早期无防下溢改动的 `v4b.so`，两者 ABI 相同，不能仅按导出符号区分。

回滚单位是单台实例。先在 1 号机路由排除目标节点，确认目标端口的 running、waiting 均为 0，再停止 `qwen38-27b-v4`，启动保留的 `qwen38-27b-v3-safe`。2 号机还需核实 8000 到 8004 的转发，其他节点为 8000。核对健康、Agent、订单、混跑和 7/7 质量，再恢复该节点。不要删除 `/home/models/qwen38-v3-Kf5MnyHZbRZc` 下旧版运行文件或 v4 的 `cache/release`。原路由从环境变量读取后端，重启会清空会话映射。首次摘流时即使请求数为 0，systemd 从停止到重新启动仍用了 60 s；后续切换还要检查 8080 上的已建立连接。
