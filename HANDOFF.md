# Qwen3.8-27B / 310P3 交接 · 2026-12-15

## 从这里接手

本轮已暂停。生产仍是四机 v5，v10 仅在隔离实例中验证，未上线。没有待续跑的任务、临时路由或实验容器。下一步从 **v10 Y** 复现，不必重做 v7–v9，也不需要原电脑的 swarm 工作树。

用户明确要求：保留 204800 上下文上限和完整历史，不通过缩短实际输入、降精度、缓存命中、改成贪心或提前响应头提速。目标是 20K 冷缓存首个非空正文。生产切换、重启或再次占用服务节点前重新确认授权；本次 push 不是发布授权。

新电脑使用完整 Git 历史（回溯 v5 需要 `ec4687b`）：

```bash
git clone git@github.com:chunyoupeng/ascend-310p-vllm-qwen38.git
cd ascend-310p-vllm-qwen38
git status -sb
git log -1 --oneline
```

已有副本请先确认没有本地冲突，再在 `main` 上 `git pull --ff-only origin main`。SSH 别名和密钥不在仓库，需要另行配置；无服务器权限也能跑离线测试。Git 不含模型、动态库、生产容器配置、编译缓存和原始轨迹。

## 结果与选择

| 单机 TP4，首正文中位数 | 2 号 | 4 号 |
|---|---:|---:|
| v5 历史基线 | 22.612 s | 22.388 s |
| v9 上一轮 | 12.516 s | 12.452 s |
| v10 Y，推荐继续优化的基线 | 12.187 s | 12.101 s |
| v10 X，额外跨层前瞻和拆分 Z | 未测 | 12.072 s |

Y 的六次冷首字在 12.064–12.206 秒。X 最快单次 11.941 秒，但同机中位数只领先 Y 29 毫秒，尚未证明稳定低于 12 秒。Y 保留整块 FP16 BA，不需要在三个连续 GDN 层间提前传状态；两台各 6 条短题的输出摘要、步数、逐位置接受数与 v5 一致，解码分别 41.88、42.47 token/s。20K/30K 召回、追问、换盐和混跑通过，B16 合计 96/96。没有验证满 204800 输出或长期多租户负载。

先读 [v10 实验记录](qwen38_v2/SPRINT_V10.md)，再看 [v9 验收与复测](qwen38_v2/SPRINT_V9.md)、[v8 隔离环境](qwen38_v2/SPRINT_V8.md) 和 [v5 发布基线](qwen38_v2/SPRINT_V5.md)。`qwen38_v2/HANDOFF_V6.md` 仅为历史记录，不要照它恢复旧容器。之前临时使用的 `/home/models/q38-v10-0853` 已删除。

## 先做只读核验

最后复核时间 2026-12-15 09:35 +0800：`ljsan1`–`ljsan4` 均为原 `qwen38-27b-v5`，容器 ID 和发布清单一致，路由与主入口均 4/4，主备健康检查 HTTP 200。该状态是交接时快照，操作前重新查。

```bash
for h in ljsan1 ljsan2 ljsan3 ljsan4; do
  ssh "$h" 'set -e; cd /home/models/q38-v5-prod-92d690e2; sha256sum --quiet -c v5.sha256; test "$(docker inspect -f "{{.Id}}" qwen38-27b-v5)" = "$(<v5.id)"; curl -fsS --max-time 5 127.0.0.1:8000/health -w "%{http_code}\n"'
done
ssh ljsan1 'curl -fsS --max-time 5 127.0.0.1:8080/router/status'
ssh ali-server 'curl -fsS --max-time 5 127.0.0.1:18000/router/status; curl -fsS --max-time 5 127.0.0.1:18003/health -w "%{http_code}\n"'
```

原始数据在 2、4 号各自的 `/home/models/q38-bench-archive-20261215/v10-0853/`。无需启动模型即可复算：

```bash
ssh ljsan2 'cd /home/models/q38-bench-archive-20261215/v10-0853 && sha256sum --quiet -c records.sha256 sources.log && python3 -B check_v9_cold.py fullconvy --baseline ../v9-0049/after-short.jsonl'
ssh ljsan4 'cd /home/models/q38-bench-archive-20261215/v10-0853 && sha256sum --quiet -c records.sha256 sources.log && python3 -B check_v9_cold.py fullconvy --baseline /home/models/q38-bench-archive-20261214/v7-2252/after-short.jsonl'
```

两份短题基线摘要相同，目录不同。不要批量替换历史路径。2 号的 `trace/r0/` 是本轮采集的 **v9** 对照，不是 Y 轨迹；`trace/cycles.json` 已从原 CSV 复算。v9 起每个大块 GDN 分两半，20K 有 528 对 WY/HO，旧脚本按 48 个标记分块会错分。使用 `qwen38_v2/scripts/v10_prefill_cycles.py`，先检查 `layout_verified=true`。归档脚本在 `src/scripts/`。

## 本地检查与真机复现

在仓库根目录运行下列命令。首次运行需要 uv 能获取依赖，缓存就绪后可用 `--offline`。从 Git 暂存区导出的干净副本实测 165 项、224 个子测试通过。v10 报告的 174 项包含本机原有未提交的 `test_gdn_mixed_cpu.py`，不需要它也可以运行下面的回归。ARM64 通信模拟仅适用于支持 FP16 的 AArch64 + OpenMP GCC；macOS Homebrew 可把 `g++` 换成对应的 `g++-16`。

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python 3.12 --with numpy --with torch --with pytest --with safetensors \
  python -m pytest -q -p no:cacheprovider qwen38_v2/tests shm_hccl/test_bench_v7_large.py shm_hccl/test_bench_v8_dma.py \
  --ignore=qwen38_v2/tests/test_gdn_27b_ascendc.py --ignore=qwen38_v2/tests/test_dense_attn_27b_ascendc.py \
  --ignore=qwen38_v2/tests/test_dflash2_opt_27b.py
```

```bash
set -e
bin=$(mktemp /tmp/test-v10.XXXXXX)
trap 'unlink "$bin"' EXIT
g++ -O3 -march=armv8.2-a+fp16 -fopenmp shm_hccl/test_v8_pipe.cpp -o "$bin"
for n in 1 4 10; do OMP_THREAD_LIMIT=$n "$bin"; done
```

真机上使用原 v5 独立副本，按 v8 → v9 → v10 的顺序叠加环境，最后以 v10 的 `usercustomize.py` 和 `SHM_HCCL_LIB_PATH` 为准。不要直接部署整仓。Y 的额外开关为 `SHM_HCCL_V8_LANE_GATHER=1`、`QWEN38_V10_CONV_LIB` 绝对路径、`QWEN38_V10_MID_VIEW=1`、`QWEN38_V10_ATTN_OUT=1`，`QWEN38_V9_LOOKAHEAD=0 QWEN38_V10_SPLIT_Z=0`。旧卷积库不能移除。原镜像 `quay.io/ascend/vllm-ascend:v0.34.0rc1-310p`，新编译缓存，回环端口 18004，TP4、4096 预算、204800 上限、1+7，核验双图、各进程 9 库路径及 inode。每次独立变更后重新捕获，不在已有图上热切换。

同机跑 `python3 -B qwen38_v2/tests/bench_v7_prefill.py --port 18004 --lengths 20000 --rounds 3 > fullconvy.jsonl`。默认 512 预热、T=.6、top_p=.95、top_k=20、seed=6251，换盐、零命中、KV 实算 20K。`check_v9_cold.py` 的 13 秒是历史合格线，不是新优化目标。与 Y 比较时必须看未舍入的三次中位数，采集请求另跑。

## 下一步

先在同一台机器抓 Y 的时间线，与 2 号 v9 对照的 75 个块内周期比较。v9 可见 TransData 合计约 1.28 秒，空档约 2.77 秒，二者都不是可以直接消去的耗时。优先核实大行 `npu_quant_matmul` 能否真正返回 NZ，再考虑改 SwiGLU 输入布局。当前内核按 ND 读，不能只改输出开关。不要拆 KV 分别 softmax 后相加，也不要把 29 毫秒差当作必须启用 X 的理由。

运维边界：同一张卡不能并跑两个容器。2 号 8000 转 8004，不能拿 8004 做实验。3 号还接公网备用，摘掉 8080 不等于摘出公网。1 号的 `smoke-detect`、`water-float-alert`、`frpc` 不要碰。路由无在线摘流，不能只看 active=0；授权后仍需核对已建立连接、备用、负载和回退计时器。先恢复原容器并验证配置和采样，再在空闲窗口还原路由。不要沿用旧实验的定时器或目录名。
