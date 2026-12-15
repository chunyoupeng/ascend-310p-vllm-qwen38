# v10：保持 204800 上下文的 20K 冷首字实验

2026-12-15，单机四张 310P3，未发布。沿用 `SPRINT_V9.md` 的 W8A8、FP16 BA 和 KV、FP32 SUM、DFlash2 1+7、4096 批预算。所有实例从 `/v1/models` 核验上限 204800，未缩短历史、切 KV 或修改原厂因果掩码。

## 同机结果

同一条含模板 20,000 token 中文输入（消息 SHA256 前缀 `493484e645ce`），T=.6，top_p=.95，top_k=20，seed=6251，关思考。每次启动先跑 512 token，随后单并发换盐冷测三次。计时从 POST 前到首个非空正文，完整结果须为 OK。每条 KV 实算 20,000，缓存命中和抢占为零，两项计数各加一。秒数四舍五入到毫秒。

| 节点与配置 | 三次首正文 | 中位 | Prefill 中位 |
|---|---|---:|---:|
| 2 / P，v9 复测 | 12.575、12.527、12.497 | 12.527 | 12.463 |
| 2 / G，v9 + 分条收集 | 12.311、12.250、12.426 | 12.311 | 12.244 |
| 2 / Y，G + 卷积直写、状态视图与注意力输出分片 | 12.206、12.112、12.187 | 12.187 | 12.123 |
| 4 / v9，上一轮 | 12.518、12.452、12.424 | 12.452 | 12.387 |
| 4 / A，v9 + 跨层前瞻 | 12.423、12.376、12.404 | 12.404 | 12.339 |
| 4 / Z，A + 分片 Z 视图 | 12.596、12.418、12.447 | 12.447 | 12.384 |
| 4 / X，Z + Y 的全部优化 | 12.072、11.941、12.143 | 12.072 | 12.005 |
| 4 / Y，无前瞻的简化版 | 12.151、12.064、12.101 | 12.101 | 12.037 |

优先选择 Y：4 号相对上一轮 v9 减少 0.351 秒（2.8%），2 号相对本轮 P 减少 0.340 秒（2.7%）。4 号 X 比 Y 的中位数快 29 毫秒，低于两组三次样本各自的极差；没有足够证据证明增加跨层前瞻能稳定提速。X 只有一次低于 12 秒。

P 在同一进程内配置了采集器，三次正式测量均在调用 `/start_profile` 之前完成。开启采集的另一次请求首字 13.737 秒，排除在成绩之外。2 号上一轮无采集器 v9 是 12.516 秒。表中是顺序实验，不是随机交叉对照；不能将 4 号 X 与 2 号 Y 的差归因于前瞻，也不能把最快单次当成稳定成绩。

## 质量与证据

Y 在 2、4 号都通过换盐、编辑前缀、20K/30K 三点召回及倒序追问、6K/20K 与 4 路客服混跑，B16 在 0/35/120 ms 到达间隔合计 96/96。两台各六条 192 token 采样短题的输出摘要、步数和逐位置接受数均与同一份 v5 基线一致。Y 串行解码分别为 41.88、42.47 token/s；4 号 A、X 也通过同套验收，分别为 42.54、42.09 token/s。P、G、Z 为分项测速，不作为独立发布候选。

Y 在另一套贪心召回题上，2/4 号 20K 冷首字分别为 12.261/12.169 秒，追问命中 19,968 token 时为 0.704/0.558 秒；30K 冷首字 20.247/20.237 秒，追问命中 29,696 token 时 0.942/0.880 秒。每项一次，仅做质量与缓存检查，不混入上表。

Y 两机各 4 个工作进程均核对了 9 个库的映射路径和 inode，合并日志中 18 类图和分支标记各出现 4 次。日志未在每行区分 rank，不能只看计数证明每个 rank 的执行路径。原始记录在 2、4 号各自的 `/home/models/q38-bench-archive-20261215/v10-0853/`，用 `sha256sum -c records.sha256 sources.log` 复核。2 号有 `trace/cycles.json` 与 rank 0 CSV。短题基线保持 4 号 `/home/models/q38-bench-archive-20261214/v7-2252/after-short.jsonl`，2 号使用 `v9-0049/after-short.jsonl` 的同摘要副本；不能用本轮目录名替换历史路径。

## 哪些工作被省掉

G：保留 v9 的单槽、双缓冲和跨 rank 屏障。SUM 后每个线程从四个 rank 轮流收集同一段，而不是给部分线程分配整段远端读取。按实际线程数对齐到 128 字节，保留原 FP32 计算顺序。2 号同库 A/B 逐位、命中和边界哨兵检查通过；1792 行 3.535→3.081 ms、2048 行 3.766→3.385 ms。整机 P→G 少 0.216 秒，不能把独立归约的约 10% 改善直接套到整机。

Y：卷积在最后一次 DMA 时写入三个连续区域，替换原厂 Q/K/V 展平和拼接，不改 FP16 舍入或卷积历史。第一半 HO 仅返回 FP32 转置视图，在第二半逆转置时直接复用原连续存储；只有最后状态按原类型落盘。15 个通向下一层 GDN 的 full 层保持一次完整的 QKV、RoPE、PA 和缓存写入，随后对 gate 及本地输出投影按行分半，让第二半与第一半的归约重叠。末层不变，非目标行和图捕获不拆输出。关掉所有 v10 开关时仍应使用匹配的 v9 文件和库。

A/Z：把 16 组三个连续 GDN 的计算放进组内算子，保留每层真实输出和残差供 DFlash2 抽头。仅在 32 个 D→GDN 边界把下一层第一半 norm、QKVZ、原 FP16 BA 与 GDN 排在当前层末归约前；后半延迟绑定。Z 可省去成功前瞻时的 QKVZ 拼接；预检拒绝时只对尚未写状态的后缀回退。A、Z 单测结果接近 v9 且 Z 未显示额外收益，暂不把前瞻视为必要条件。

## 轨迹与独立门禁

2 号 P 的 rank 0 轨迹验证 `4096×4 + 3584 + 32`，共 `5×96 + 48 = 528` 对 WY/HO。旧脚本按 48 个 WY 定位大块会静默误分。新脚本按每 6 个 WY 定位一组 GDN/GDN/GDN/full，每块取前 15 组，第 16 组跨调度边界单列。75 组共 12.079 秒，算子并集 9.306 秒，空档 2.773 秒；其中 Attention 类 2.639 秒、TransData 1.283 秒、Concat 0.265 秒。`task_time` 未暴露可识别的 DMA，空档不等于纯通信。整个请求 gate_up→SwiGLU 的 NZ→ND 转换约 313 ms；当前 SwiGLU 按 ND 读取，量化 NZ 输出开关不会改变该输入布局。

2 号空闲 TP4 上 `bench_v8_pipeline_edges.py --attention` 对全块 C 和拆分 D 比对双种子 gate int8、FP32 scale、本地 FP16 投影和四次归约后的输出、残差及下一层三个输入。4096 行边界 26.099→25.145 ms、3584 行 22.437→22.092 ms，不含 PA 本身。`bench_v10_conv.py` 用镜像 `QwenGatedDeltaNetAttention.rearrange_mixed_qkv` 为参考，双行距、冷暖状态、后半非零偏移、全部状态逐位通过；2048 行 0.696→0.515 ms、1792 行 0.604→0.454 ms。`bench_v9_halfstate.py` 普通及 `--late-inputs` 均逐位通过，含完整 SSM、卷积和 32 行尾块。所有微测与端到端成绩分开。

## 隔离复现

仅在获授权且已摘流的独占节点运行。按 `SPRINT_V9.md` 建立经清单校验的 v5 副本、v8/v9 开关和独立缓存，不对运行中的服务热替换。保留 v9 卷积 `8627f2fe` 和支持半块的 WY `23802eca`，重编当前通信库和独立的 v10 卷积。先从仓库根运行：

```bash
cp qwen38_v2/experiments/v10/usercustomize.py "$LAB/"
cp qwen38_v2/patches/{v8_*.py,v9_*.py,v10_conv.py,gdn_ascendc_27b.py} "$LAB/"
bash shm_hccl/build_shm.sh shm_hccl/shm_hccl_v8.cpp "$LAB/libgather.so"
bash qwen38_v2/csrc/build_gdn_27b_310p.sh qwen38_v2/csrc/v10_conv.cpp "$LAB/libv10_conv.so"
export SHM_HCCL_LIB_PATH="$LAB/libgather.so" SHM_HCCL_V8_SLOTS=1 SHM_HCCL_V8_LANE_GATHER=1
export QWEN38_V9_HALF=1 QWEN38_V9_PIPELINE=1 QWEN38_V10_CONV_LIB="$LAB/libv10_conv.so"
export QWEN38_V10_MID_VIEW=1 QWEN38_V10_ATTN_OUT=1
export QWEN38_V9_LOOKAHEAD=0 QWEN38_V10_SPLIT_Z=0  # Y
```

X 另开 `QWEN38_V9_LOOKAHEAD=1 QWEN38_V10_SPLIT_Z=1`，需先过 `check_v9_ba.py` 真实权重逐位检查和 `--late-inputs` 对照。若关闭卷积直写，请 unset `QWEN38_V10_CONV_LIB`，不要填字符串 0。G 用原 v9 补丁只换通信库和收集开关。每种配置重新捕获两张 Q8 图，核实 `qkvz=96,gate_up=128,down=128,out=32` 与 ATB、split 均回放。通信投票均为 6029328，首包 `slots=1 lane_gather=1`。Y 查 B/D 两路，X 查 `staged=2/2 split_z=1`；二者均查 C、`V10-OUT` 4096/3584、`V10-CONV` 2048/1792、WY 384/336。实测通信库 `c63057b6`、新卷积 `75512288`。X 是在给 Y 增加中间视图接口加载检查之前跑的；两者启用中间视图时算术相同，旧版本接口若不支持中间视图，Y 会在写卷积状态之前报错。归档中的源文件分别保留。

```bash
python3 -B qwen38_v2/tests/bench_v7_prefill.py --port 18004 --lengths 20000 --rounds 3 > fullconvy.jsonl
python3 -B qwen38_v2/tests/check_v9_cold.py fullconvy
python3 -B qwen38_v2/scripts/v10_prefill_cycles.py trace/r0/op_summary*.csv --task-time trace/r0/task_time*.csv --cycles
```

验收沿用 `SPRINT_V9.md` 的五份 QA 日志，更换为对应的 `fullconv` 加小写配置字母前缀，再跑 `check_v9_cold.py <前缀> --baseline <4号v5短题>`。本地 CPU 回归 174 项、224 个子测试通过；ARM64 OpenMP 模拟 1/4/10 线程均通过。未验证 204800 满长输出和持续多租户负载，不据此宣称所有文本逐字相同。
