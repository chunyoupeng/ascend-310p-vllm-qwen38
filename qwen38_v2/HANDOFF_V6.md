# Qwen3.8-27B / Ascend 310P3：Sprint v6 交接

交接日期：2026-12-14。回家后在仓库根目录执行 `git pull --ff-only origin main`。先读本文，再查 `qwen38_v2/SPRINT_V6.md` 的真卡数据和 `qwen38_v2/SPRINT_V5.md` 的基线。不要只取 `ea086a3`：它缺少投影源码、历史补丁和测试。Git 不含模型、编译产物、原始运行日志或 SSH 配置。

## 停在哪里

首轮跑完，第二轮在冷启动时按要求中止，未产生第二轮性能和质量结果。实验容器均已停止，保留在原机器；等待脚本和自动切换任务已取消。2、3 号机重新启动原 `qwen38-27b-v4`，未改 8080 路由。正式流量仍由 1、4 号机承担，v5/v6 均未上线。3 号机 `q38-v6-fast` 停止等待 45 秒后退出 137，Docker 记录 `OOMKilled=false`，最后日志是 torch.compile；不是一次推理失败。

在原实验机执行命令。2 号机 v4 端口 8004、3 号机 8000，实验容器都只监听 `127.0.0.1:18004`。每台只有一套 TP4 设备，不能同时启动两个实例。原始资料根目录为 `/home/models/q38-v6-0927`，下表所有相对路径从这里算。

| 机器 | 保留容器 | 配置（均基于 v5 组合版） | 进度 |
| :--- | :--- | :--- | :--- |
| 2 | `q38-v6-combo` | 链式恢复 + 整块验证 | 完成，`logs/combo-*` |
| 3 | `q38-v6-base` | 原采样，关闭链式恢复 | 完成，`logs/base-*` |
| 2 | `q38-v6-ref` | 链式恢复 + 原采样 | 未跑，复用 `cache/` |
| 3 | `q38-v6-fast` | 链式恢复 + 整块验证 + 仅 Down 新投影 + 提前建组 | 未跑，`stage2/qwen38_v2/patches`、`cache-stage2/` |

## 已有结论和下一步

首轮是跨机对照。30 条短题 41.27→41.67 tok/s，1730→1728 步，不能证明稳定提速。100K 共 8 条 41.45→42.23，热请求 40.61→43.25；其中一条少了 25 步，超过七条热请求净节省的 20 步。短题未达 60，100K 仍有 3/8 低于 40。首轮两版短→长→短各自 6/6 摘要、步数和逐位置接受数一致。

最值得先测多轮。跨 512、1024、1536 个 token 时，四个 rank 日志均显示候选恢复 2048 行，基线分别只有 512、1024、1536 行。三次扩展 31.29→39.53 tok/s，但机器和采样器也变了。优先在 2 号机跑 `ref`，与同机 `combo` 比较可单独观察整块验证；要单独测链式恢复，还需同机同采样器、只切 `QWEN38_DFLASH2_PREFIX_CHAIN` 的对照。3 号机 `base` 对 `fast` 只说明整套组合的净效果。

`logs/block10.log` 是 2 号机 10 对采样内核真卡检查。3 号机 `logs/mm.log`、`logs/repeat-mm.log` 中 Down 两种计时方向相反，Gate Up、QKVZ 变慢，不要全量替换。`logs/comm.log` 是 138 次归约微测 14.164→13.481 ms，不是每步收益。

## 续跑前只读核查

下列 Bash 片段按单机执行。先确认当前机器和路由状态，不能沿用交接时的空闲判断。不要直接运行默认部署脚本，它会替换同名容器并清理共享内存。

```bash
ROOT=/home/models/q38-v6-0927
cd "$ROOT" || exit 1
# 2 号机使用下一行；3 号机改为 TAG=fast V4_PORT=8000
TAG=ref V4_PORT=8004
EXP=q38-v6-$TAG
V4=qwen38-27b-v4
BASE=http://127.0.0.1:18004
docker ps --format '{{.Names}} {{.Status}}'
docker inspect -f '{{.Name}} {{.State.Status}} {{json .Config.Cmd}}' "$V4" "$EXP"
sha256sum -c --quiet build.sha256
sha256sum -c --quiet logs/first-patches.sha256
if [ "$TAG" = fast ]; then (cd stage2 && sha256sum -c --quiet stage2.sha256); fi
(cd /home/models/q38-v4-6050/release && sha256sum -c --quiet release.sha256)
curl -fsS --max-time 5 "http://127.0.0.1:$V4_PORT/health"
curl -fsS --max-time 5 "http://127.0.0.1:$V4_PORT/metrics" | grep -E '^vllm:num_requests_(running|waiting)\{'
ss -Htn state established '( sport = :8000 or sport = :8004 or sport = :18004 )'
ss -Hlt sport = :18004
```

在路由机查 `curl -fsS --max-time 5 http://127.0.0.1:8080/router/status`。仅在获得新的停机授权、目标已摘流、running/waiting 均为零、无残余连接、18004 空闲且校验全部成功后，才可执行 `docker stop -t 90 "$V4" && docker start "$EXP"`。如果启动失败，立即按下文回退。不要删除原容器或清理共用缓存。改动本地补丁不会自动同步到保留容器。

等 `curl -fsS --max-time 5 "$BASE/health"` 成功再发请求。用 `docker logs --since "$(docker inspect -f '{{.State.StartedAt}}' "$EXP")" "$EXP" 2>&1` 只核查本次启动：四个 rank 均有双图 16 层和投影捕获，`fast` 应看到 `v6_down=128`（日志字典键）及 `Q8 early team enabled`。核对 worker 的 `/proc/<pid>/maps`：`ref` 应映射原版采样库，`fast` 应映射 `libv6_block_verify.so` 和 `libv6_mm.so`。不能只看开关。

## 第二轮命令

在同一个宿主机 Bash 会话执行；新建日志目录，不覆盖首轮。首个贪心摘要应为 `ad08b594baeddeea97f04a33dcf81edd57433bf3fdea8afe435826c73e8dc5b9`，15 步。测量期间不发其他请求；失败先查日志，异常数据不并入成绩。

```bash
(
  set -eo pipefail
  T="$ROOT/qwen38_v2/tests"
  D=$(mktemp -d "$ROOT/logs/$TAG-XXXXXXXX")
  echo "$D"
  python3 -Bu "$T/bench_v4_decode.py" --case trace --temperature 0 --tokens 64 > "$D/greedy.jsonl"
  grep -q 'ad08b594baeddeea97f04a33dcf81edd57433bf3fdea8afe435826c73e8dc5b9' "$D/greedy.jsonl"
  python3 -Bu "$T/bench_v4_decode.py" --case short --rounds 2 > "$D/short.jsonl"
  python3 -Bu "$T/bench_v6_chain.py" "$EXP" --expect chain > "$D/chain.jsonl"
  python3 -Bu "$T/bench_v4_decode.py" --case short --rounds 8 --seed 6253 > "$D/extra.jsonl"
  python3 -Bu "$T/bench_v4_decode.py" --case long --rounds 4 > "$D/long.jsonl"
  python3 -Bu "$T/bench_v4_decode.py" --case short --rounds 2 > "$D/after.jsonl"
  python3 -Bu "$T/check_v5_prefix_isolation.py" "$EXP" > "$D/isolation.jsonl"
  python3 -Bu "$T/accept_27b_online.py" --base "$BASE" --case agent --rounds 2 --require-cache > "$D/agent.jsonl"
  for gap in 0 35 120; do
    python3 -Bu "$T/accept_27b_online.py" --base "$BASE" --case support --batches 8,16 --rounds 2 --seed 6251 --stagger-ms "$gap" > "$D/support-$gap.jsonl"
  done
  python3 -Bu "$T/accept_27b_online.py" --base "$BASE" --case mixed --tokens 20k --batches 4 --rounds 2 --seed 6251 > "$D/mixed.jsonl"
  python3 -Bu "$T/verify_27b_deep_quality.py" --base-url "$BASE" > "$D/quality.log" 2>&1
)
```

比对 `short` 与 `after` 六条 SHA256、steps、accepted_per_pos。合并 `short` 和 `extra` 得 30 条，100K 须为 1 冷 7 热且热命中均为 99840。按题目、种子、温度、提示长度、缓存量和输出长度配对，使用 `Σ(output−1)/Σdecode_s`，不要平均每条 TPS；单列热请求 TTFT、完成时间和低于 40 的次数。换盐、Agent、144 条客服、20K 混跑、深度质量 7/7 都是待验收项，不能引用 v5 的通过记录替代。

## 回退

无论验收是否通过，都要停止实验。先停止自己的压测客户端并确认空闲，执行 `docker stop -t 90 "$EXP"`，确认没有其他 TP4 实例，再执行 `docker start "$V4"`。如果实验容器已经退出，不必再次停止。等待原端口健康，确认 18004 不监听，正式路由未变化。获得验证许可后可再跑以下两项，对比上面的贪心摘要并核对四个 rank 都有 `path=ATB`、`path=split` 回放。

```bash
python3 -Bu "$ROOT/qwen38_v2/tests/bench_v4_decode.py" --port "$V4_PORT" --case trace --temperature 0 --tokens 64
python3 -Bu "$ROOT/qwen38_v2/tests/accept_27b_online.py" --base "http://127.0.0.1:$V4_PORT" --case long --tokens 3000 --followup --require-cache
```
