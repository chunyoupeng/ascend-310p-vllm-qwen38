# Muse 310P3 实验交接 · 2026-12-23（UTC）

## 现状与接手入口

截至 07:22:45，1、2、3 号本轮实验均已结束，四卡各自无进程；4 号保留仅回环的 204800 窗保护实例，无自动客户端，未发起 200K。1、2 号末次退出记录为 `evidence/1223/decode/k3-exit.log`、`evidence/1223/session/q6-14/k5-low.close.log`。自 04:11:53 起主路由临时停止，四机原推理容器均正常退出（退出码 0），未删除。公网主备推理均暂停，FRP/SSH 和其他业务未变更。实验版不得对外接流。开始下一步前重新核实路由与四机状态，不能把本文当作后续停机授权。当前实验与证据见 [EXPERIMENTS.md](EXPERIMENTS.md)，目标与计时见 [ROADMAP.md](ROADMAP.md)。

可恢复单机 `muse-glimmer-tp4-r2`：172032 总窗、TP4、4096 batch、4 槽、前缀缓存、ViT、DFlash2 1+7。S6 原型在 1/2/4 的 `/home/models/muse-s6-1221/`；摘要及入口见 [S6.md](S6.md)。S6 使用单槽、禁用前缀，不能替代 R2 的连续会话路径。原始证据放在 `muse_glimmer/evidence/1223/`，禁止存放认证材料或用户会话。

| 原始目标 | 本轮真机结果与缺口（秒，除另注） | 记录 |
| --- | --- | --- |
| 14000 Prefill ≤4 | C3 18011 `<68°C`，5376/4608/4016，low 和 high 中位 3.234 / 3.255，六个正式样本全过；首正文 4.390 / 9.440。 | E01、E06–09、E24 |
| 20000 纯文本 Prefill ≤5.5、首正文 ≤6 | C3 18013 低思考 `<68°C`，真实 6912/6912/6176：4.628 / 5.738，正式三轮均达标。C3 均分 4.722 / 5.832；B 版同提示 6.901 / 8.050。high 4.633 / 12.711，首正文未达。 | E10、E13、E17–18、E25 |
| 20000 单图 ViT+LM ≤8 | C3 18014 低思考 `<68°C`：C 整体 5.205、B ViT 0.565；同轮 ViT+首事件保守上界中位 6.062，三轮均 ≤8。仍未测分离 LM 精确值。 | E02、E12、E21 |
| 高命中首事件 ≤0.5 | 1 号 Q6 低思考短纠正/分叉中位 0.529 / 0.523，首正文 1.574 / 1.491。增量分词与原版共 12 个正式续轮均未达标；分词插件关、保留原通信库。 | E04、E11、E19 |
| 14K 长输出 Decode ≥45 tok/s | 3 号 K7 仅一次正式长文，20.139 tok/s；两次末卡 84°C。1 号 K5 单次同步诊断非性能；K3 长文预热 21.303 tok/s、峰值 80°C，正式单次因 81°C 中止。均超出约 1500 字要求。 | E05、E15–16、E20、E26 |
| 150K 图文正常输出，探索 200K | 2 号 B3 一次完整 150000 输入，预留 2048、输出 214 含思考 197，正常结束，三项正确。峰值 87°C；不得连续压测。200K 专用温控实例已验证缺标拒绝、断开及 8192 单图跨块，不能代替 200K。 | E22、E27–28 |
| 质量、思考、工具及跨模态不退化 | C1 短题 6/6。B 版三组低思考概率配对：14K、20K 文本与 20K 单图分别 72、76、176 步返回候选及分值完全相同；非全词表等价。13849 跨段工具 → 20080 真实 ID 回填均 12×52 层、参数与答案正确。C3 两个文本最优布局也与 B 版返回候选完全一致；high 短检索正确。单机双图工具与冷热分叉答案正确，思考长度不同。长文篇幅与稳定性仍需验证。 | E03、E09、E12–14、E18、E21–22、E24–26、E29 |

05:09:06 B 版全部质量组收口后释放互斥锁，05:17:32–37 C3 启动。B 版 A/B/C 为 2/4/1；C3 改为 3/2/4，以减少 1 号常驻 CPU 突发干扰。不可将两套物理拓扑合并报配对中位数。旧命令按各节拓扑使用。

06:43:49–53，`evidence/1223/s6/c-shutdown-abc.log` 确认 C3 三机 `exited 0`、12 卡无进程、相关回环和转发端口均已释放。此后各实验曾独占：1 号 Q4 Decode `5c089481e370`；2 号 Q6 会话对照 `b30977c6522a`；3 号仅短算子研究，不接公网；4 号 `/home/models/muse-vision-long1223/engine/` 是独立 R2 长窗副本 `b4142c1e0898`。`launch_long_vision.sh prepare` 和 `install` 只对未创建过的专用目录各运行一次，确认专用机空闲安全后才用 `engine`；不得重用 C3 直接长压。200K 之前必须 `MUSE_LAB_MAX_C=68`，依次验证 `s6.capacity_check`、`s6.capacity_probe`、8192 单图跨块与 4 卡日志，细节与当前验证结果见 E27–28。所有实验按实际容器和本机标识再次核实，不允许操作旧 ID 以外的业务。

## 部署、身份与恢复锚点

[现场摘要](evidence/1223/inventory.jsonl) 中 `dmi_sha256_12` 为 `sudo -n sha256sum /sys/class/dmi/id/product_uuid` 前 12 位。四机 hostname 都是 `hw`，网卡 `enp125s0f3` 均为 1000 Mbit/s 全双工。SSH 从本机 `ssh -o BatchMode=yes ljsan` 到 1 号，再 `ssh -p 9221 -o BatchMode=yes -o StrictHostKeyChecking=yes hw@192.168.1.14` 到 2 号，3/4 类推。镜像均为 `quay.io/ascend/vllm-ascend:v0.34.0rc1-310p`。

| 主机 | 原推理地址 | 原容器（必须按本机 ID 复核） | 原服务附属入口 |
| --- | --- | --- | --- |
| ljsan1 | 192.168.1.13:8000 | `54acbed6634c` qwen38-27b-v12 | 主路由 8080，FRP 18000→8080 |
| ljsan2 | 192.168.1.14:8004 | `7b999f29f8d8` muse-glimmer-tp4-r2 | Python 转发 8000→8004，不要占用任一端口 |
| ljsan3 | 192.168.1.15:8000 | `b21060c4d240` qwen38-27b-v12 | FRP 备用 18003→8000，绕过主路由 |
| ljsan4 | 192.168.1.16:8000 | `927208ce2642` muse-glimmer-tp4-r2 | 主路由直连 |

1 号 `/opt/vllm-router/router.py:184–215` 按 `ROUTER_BACKENDS` 初始化，不支持在线改列表。原始服务及 `/etc` 下两个 drop-in 未改动；仅加本轮 `/run/systemd/system/vllm-router.service.d/95-muse-lab-1223.conf`，两行内容 `[Service]` 与 `Environment=ROUTER_BACKENDS=ljsan3`。重启路由会丢内存粘性映射，重启宿主机将丢失该临时文件。FRP、SSH、监控服务、其他停止态容器均应保留。

## 本轮隔离实验入口

04:06 起首批：1 号 C 的 `muse-s6-1223a`（`ccfba3734f00`）用 `/home/models/muse-s6-1223a/engine`，单机 `127.0.0.1:18004`，ABC 角色按 2/4/1，网关 `127.0.0.1:18005`。`MUSE_WAVE_TAIL_ALIGNMENT=1`、`MUSE_STAGGER_TAIL=0`。按 [S6.md](S6.md) 的 12 月 23 日小节在独占机器的新副本启动。2 号仍有旧 8000→8004 转发，必须确认其身份、无连接和目标无监听，不能直接忽略端口冲突。实验计时前先停止占用同一 1 Gbit/s 网口的传输。

04:25:16 C1 短题已收口；2/4 首批 R2 已分别于 04:27:49、04:24:43 复核正常退出，2/4/1 交由 ABC 第二版。3 号 04:12:25 起使用 `muse-r2-dflash-k7`（`fd5fc2621da2`）进行独立 Decode 试验，长输出时第四卡曾至 84°C，需先复核散热与健康再发下一请求。

3 号独立 Decode：原来没有 S6 或单独的权重目录，已从 1 号通过内网复制至 3 号 `/home/models/muse-r2-lab1223/`。3 号另有历史 `/home/models/muse-lab-1221`，不作为此次实验目录。禁用 8000、18003 对外入口，只可在回环实验端口运行。

2/4 首轮单机 `muse-r2-lab1223`（分别 `f32f9f0b8e7e`、`3848f39aa1c1`），回环 18004。取本机 `/home/models/muse-vision-tp4-r2/` 的独立完整副本为 `/home/models/muse-r2-lab1223/engine/`，在副本 `muse_glimmer/s6/` 放入本轮对应插件，独立缓存为同级 `cache/`。确认原容器已停、无其他引擎或卡上进程后，从上传的项目覆盖层执行 `LAB_ROOT=/home/models/muse-r2-lab1223 bash muse_glimmer/launch_r2_lab.sh session_profile`（2 号）或最后一个参数改为 `vit_profile`（4 号）。启动器会修改新副本中的启动脚本，不要重复运行或指向原目录。

从用户本轮 #133 起，性能实验分为原 `<60°C`、新 `<75°C` 与更保守的 `<68°C` 门限。3 号第四卡曾到 84°C，1 号 96 板也曾到 81°C，后续优先 `export MUSE_LAB_MAX_C=68`，严格复验用 60。所有参与卡须健康、逐轮保存温度，≥80°C 终止复核，仍保留预热一次、三次实测和相同采样质量要求。不能跨门限合并。

C2 九补丁顺序：`dynamic+wire+launcher+stagger_tail` → `wave_profile` → `vision` → `recv_ahead` → `stagger_ab` → `chunk_trace`。三台使用 `/home/models/muse-s6-1223b/engine`（A/B/C 对应容器 ID 前缀 `af7ded7a6b8c` / `028d0ad4aa5e` / `fc33de2e992a`），每台只运行一个 TP4。助手指标经 19004、19005 转发，`WAVE_LOG=/home/models/muse-s6-1223b/evidence/wave.log`。C 回环普通 18005、仅 stagger 18006、stagger+预收 18007、仅预收 18008、仅图文 18009；同一时刻只测一个入口。`s6/chunk_trace.patch` 仅在直连 C 的 `vllm_xargs.muse_chunk_trace=1` 时同步采集 `[Muse chunk]`，仅用作诊断；`vllm_xargs.muse_chunk_cap` 可独立限制单机 Prefill 每步上限为 128 整页，默认不改工作区或调度。不得把同步诊断与无诊断性能组混算。

概率对照专用：在 C 主机上独占同一组三机，用项目副本及 `s6/observe.sh` 的实时合并日志，按指定 `WAVE_LOG` 运行，不放在计时组内：

```bash
export WAVE_LOG=/home/models/muse-s6-1223b/evidence/wave.log MUSE_LAB_MAX_C=60
flock -n "${WAVE_LOG%/*}/routes.lock" python3 -B -m muse_glimmer.s6.quality \
  --isolated-host hw --reserved 192.168.1.15 \
  --helper 192.168.1.14 --helper-port 19004 --helper 192.168.1.16 --helper-port 19005 \
  --gateway 18006 --expect-stagger-tail 1 --expect-recv-ahead 0 \
  --log "$WAVE_LOG" --lengths 14000 --effort low --trace-direct
```

该检查用生成端 `top_logprobs=20`，请求包含原始 token ID，核验逐 token 输入、三站正确回答、三机指标和真实 rank 覆盖。仅对共同生成历史的下一 token 分布比较，包含首次不同采样的位置，不比较分叉之后的分布。概率交集之外合为一桶求总变差下界，按交集外完全无重合求上界。S6 原型 `muse_glimmer/patches/dflash2/sampling_muse_310p.py:979–1013` 在请求 logprobs 时切换到全词表路径，不能用该请求推断常规采样速度。

## C3 转场与复现

`evidence/1223/s6/{c.sha256,c-startup-abc.log}`：C3 `muse-s6-1223c` 按 A/B/C = 3/2/4，容器 ID 前缀分别 `13d1e276580e`、`cc166d800b7f`、`bef7a0d2bcba`。KV 容量分别为 157355/157839/157355，四组页均 128。1 号另起 Q6 `muse-r2-dflash-k5`（`99e9689266cc`），`MUSE_DIAG_SESSION=1 MUSE_SHORT_MM=1 MUSE_DIAG_OVERLAP=1 bash muse_glimmer/dflash/launch.sh 5`，图形宽度 6/12/24，串行拒绝采样，与 ABC 互不共用 NPU。

`s6/lab.sh` 的 `LAB_RELOCATED=1` 切换到新地址，`LAB_PROFILE=1 LAB_SHIFT=1` 在原九补丁后依次应用 `s6/shift.patch`、`s6/fence_trace.patch`。3 号从上传覆盖层旁的 `baseline/` 读取原版 S6，并指向 `/home/models/muse-r2-lab1223/` 下原封复制的 W8A8 主模、草稿；B 独自改为 153600 总窗，A/C 仍 150528。上下文预算包括输出，不能用这个共同拓扑直接测 200K。按 [S6.md](S6.md) 创建独立副本与受限密钥，每次启动前确认设备无进程，`ISOLATED_ROLE` 按物理机显式赋值。不要绕过 SSH 身份校验、把私钥或认证材料写入项目。

```bash
export LAB_ROOT=/home/models/muse-s6-1223c LAB_RELOCATED=1 LAB_PROFILE=1 LAB_SHIFT=1
# 各角色在本机启动自己的独占实验副本，先 prepare、再核验摘要和密钥
ISOLATED_ROLE="$ROLE" MUSE_STAGGER_TAIL=0 bash muse_glimmer/s6/lab.sh engine
# 仅在 C 的探测客户端，助手入口和日志采集已就绪后使用
export MUSE_LAB_KNOWN_HOSTS="$LAB_ROOT/helper-hosts" MUSE_LAB_MAX_C=68
bash muse_glimmer/s6/run_abc.sh wave 18005 low 20000
```

以上基准需在已明确分配的窗口内以有时限的后台任务运行。18005 是均分对照，18011 与 18012 为 14K 候选（开启 C 非整尾错峰，分别向 A 移 5、8 页），18013 为当前 20K low 纯文候选（向 A/B 各移 2 页），18014 为同布局图文。启用方式见 `s6/lab.sh` 与 `s6/run_abc.sh`，客户端参数本身不会启用网关功能。概率客户端在 4 号 `/home/models/muse-qa-1223c`，上文的质量命令需改 `--reserved 192.168.1.13 --helper 192.168.1.15 --helper-port 19004 --helper 192.168.1.14 --helper-port 19005` 和实际 `WAVE_LOG`；传对应的 `--helper-page-shift 2 2` 等，默认不移。`--tool-roundtrip` 一次验证 13849→20080 两步，必须两种布局均可用，不与 `--trace-direct` 同开。所有客户端共用 `LAB_ROOT/evidence/routes.lock`。

## 复核与恢复顺序

1. 停止提交新实验；核对 `ss -Hntp state established` 的 8080、8000、8004 以及实验端口；对运行中的服务逐台核对 `curl -fsS --max-time 3 127.0.0.1:$PORT/metrics | grep -E '^vllm:num_requests_(running|waiting)\{'`。关闭本轮实验专属的网关、日志采集与转发，等在途请求和已建连接归零。不要按泛匹配杀进程。
2. 每台按物理身份、`docker ps --no-trunc` 和挂载确认实验容器，只对本轮实验实例 `docker stop -t 90 "$LAB_CONTAINER"`。`npu-smi info` 必须四卡均无进程，再 `docker inspect "$ORIGINAL_ID"` 核对表中本机原 ID 和绑定，按需 `docker start "$ORIGINAL_ID"`，不重建、不清缓存。3 号若一直在线不要重启，若已停请先恢复其备用入口。
3. 逐台核对 `/health`、`/v1/models`、`/metrics`、四个 TP worker、原参数与挂载；核对 2 号双端口，3 号本机备用映射，再做原服务质量验收。任何后端恢复失败先隔离，不能通过实验端口顶替。
4. 1 号仅当路由无在途和入站连接，且临时文件内容与上文完全一致时，`sudo -n unlink /run/systemd/system/vllm-router.service.d/95-muse-lab-1223.conf`，`sudo -n systemctl daemon-reload`，若路由在运行则 `sudo -n systemctl restart --no-block vllm-router`，否则用 `start --no-block`。`curl -fsS --max-time 3 127.0.0.1:8080/router/status` 复核四台健康、各地址和模型与上表一致；内网链路恢复不等于公网验收。
