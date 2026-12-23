# R2 热后缀的 Q/K 联合计算

适用范围：隔离 TP4、单个新进入 worker 的纯文本请求、已有整 128 页前缀、33–64 个新增位置。只试验目标模型每层的 Q/K 预处理，不替换原生 KV 写入、SWA、全局 Attention、输出门、TP 归约、草稿或采样。默认不加载；即使安装，未显式标记的请求沿用原路径。

## 原因与假设

`muse_glimmer/patches/muse_glimmer_310p.py:233–250` 为每个位置投影出 8 个 Q 头、1 个 K 头和 1 个 V 头，每头 128 维。参考实现先分别对 Q/K 做逐头 FP32 RMS，再对 Q 乘预缩放因子，39 个滑窗层对 Q/K 分别做 NeoX 旋转，13 个全局层无旋转。`csrc/prefill_pipeline.py:18` 不处理不足 1024 行的短后缀；`MUSE_VECTOR_POLICY=norm` 下 eager 的 Q/K 也不走图内向量融合。原型 `csrc/RESULTS.md:36` 的全向量替换曾未过 K3 精度门槛，不能直接开启。

`bench_hot_qk.joint` 把 9 个头合为一次逐头归一化，仍只对 Q 预缩放，再以每位置 9 头执行一次旋转，最后恢复连续的 Q 和 K 并保留原始 V 视图。只改变独立行的批量形状，不把 Q 和 K 混在一行做归一化。后端仍有可能因形状改变浮点归约顺序，因此必须单独核对逐位结果。

## 单卡微测与失败记录

2026-12-23，`.13` NPU 0，四卡释放并核验健康后在无网络、无权重容器中执行。原始文件在 `muse_glimmer/evidence/1223/session/qk-graph/`、`qk-eager/`。`qk.out` 是原始 JSONL，`qk.err`、`qk.status`、`preflight.log` 记录异常与版本。参考 overlay SHA-256 `e3d55e7e569d0f102d7ced2dd76b2f29fca0a31b17408b2ec95990fdb8b1c389`。`bench_hot_qk.py` 从该源的 AST 取 `attend`、RMS 和旋转逻辑；以固定种子变化的 FP16 输入及合成 cos/sin 覆盖零值、极小/大值、位置变化。投影和读写 KV 的 Attention 以恒等函数替代。每次仅在全 4 卡健康、低于 68°C 后运行，计时从设备同步后开始、到最后一次设备同步，52 次 eager 调用（39 次旋转、13 次无旋转）；不含模型、通信、前缀恢复或 CANN 冷编译。

| 52 行 × 52 层，毫秒 | 正式 1 | 正式 2 | 正式 3 | 中位 |
| --- | ---: | ---: | ---: | ---: |
| 原分离 Q/K | 81.732 | 79.142 | 73.216 | 79.142 |
| 联合 Q/K | 53.077 | 55.335 | 54.545 | 54.545 |

每组一次预热另列在原日志，正式轮次交替顺序，起测最高均 62°C；每次 RoPE/NoPE 的 Q、K、V 逐位差均为零。52 行微测中位减少 24.597ms（31.08%）。同一进程随后处理 60 行，原生预热后即到 300 秒容器时限（状态 124，TBE 子线程 EOF），没有 60 行正式对照，不能外推到纠正分支。较早的图候选运行在 `q.reshape` 捕获时因不支持 `aclop Slice` 退出 1，未产生性能结果。没有为了捕获而变更引擎的格式策略。

仅当 `.13` 单独批准释放、无其他容器且 R2 原型在启动脚本指定位置，才可将本项目 `muse_glimmer/cooldown.py` 与 `muse_glimmer/s6/{hot_qk.sh,bench_hot_qk.py}` 按原相对路径传入独立 `/tmp/muse-hot-qk-*` 目录执行 `bash muse_glimmer/s6/hot_qk.sh`；`--capture` 对应早期失败路径，默认关闭。复现环境要为首次编译保留足够时间，本轮时限不足以拿到完整 60 行结果。

## 实际引擎与审计

`dflash/launch.sh` 的 `MUSE_DIAG_QK=1` 仅在新副本中安装 `s6/session_qk.py`、`s6/bench_hot_qk.py` 和 `cooldown.py`。只有 `vllm_xargs.muse_hot_qk` 内明确标记的热后缀触发，不能在线改已加载的引擎。脚本不读启动 marker，也不切换精度或思考等级。

在独占的 `.14` 实验机上，`s6/session_lab.sh` 只允许已经核验过的物理主机与新实验副本。照 `SESSION.md` 先完成资源隔离和客户端封存。`engine` 只在全机无 NPU 进程且原实验未运行时执行一次，不要针对原服务使用；后两步都要核对当前 12 位容器 ID，并实际等待前一步完整退出后再独占执行。

```bash
cd /home/models/muse-r2-session1223/bench
bash muse_glimmer/s6/session_lab.sh engine
# 引擎健康、独占且温控通过后
bash muse_glimmer/s6/session_lab.sh measure "$CID" low
bash muse_glimmer/s6/session_lab.sh qk "$CID" low
```

`measure` 运行原分词与增量分词对照，不开联合 QK。`qk` 使用 `session_qk_run.py`，只对同一容器、同温控、相同输入和相同增量分词行为做后续比较；先在同一实验实例执行 `audit`。每层仅做一次真实 QKV 投影，将同一张量分别交给原版预处理和候选，逐个张量以 FP16 位模式比较；只让原结果进入该层 Attention 与 KV 一次。CPU 回读会同步，审计请求不作计时证据。每个 TP worker 仅对成功的形状保留最新一次完整 prompt ID 摘要。日志 `[Muse hot QK] ` 应逐 rank 检查 `start`、`rows`、`mode`、`digest`、`complete=true`、`layers=52`、`rope=39`、`mismatches=0`；冷首轮不应有该标志。任一缺失或失败不得进入候选实验。

52/60 两个真实形状都经四 rank 核验后，才用相同引擎、相同模板输入和前缀位置发送 `joint`。每个 worker 检查先前的审核摘要，未验证输入保持原路径且无成功标志；客户端仍需核对所有 rank 的实际日志。性能对照应另起独立 1+3 轮、按会话保持 salt，并分别核对新算、命中、服务端 Prefill、首事件、首正文、回答与思考质量。微测收益不等于端到端缩短相同时间。插件仅供离线实验，不是任意输入的自动调度方案。
