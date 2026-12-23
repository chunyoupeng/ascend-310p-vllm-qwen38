# Muse 图文输入、占位符与分阶段冷测

2026-12-23：20,000 token 中置单图 `low` 的 R2 单机、S6 B2 及换机移页后的 C3 均完成一轮预热和三轮冷测。服务端整体 Prefill 中位为 11.920、7.090、5.205 秒；拓扑、布局和部分实验条件同时改变，不是同机单因素对照。C3 只有 B 编码，ViT 与语言模型阶段合计的保守上界中位 6.062 秒，三轮均低于 8 秒，不是独立 LM 计时或 `high` 达标证明。单机 150,000 图文容量已实测正常结束，但末卡峰值 87°C，禁止无逐块温控重复长压。

## 20K 单机基线

`evidence/1223/vision/r2-20k/` 保存请求记录、独立 TP0 日志、机器标识和 `verified.json`。`s6/vit_profile.py` 在 `MuseGlimmerForCausalLM.embed_multimodal` 两端同步，计时包含视觉编码、适配、投影和归一化，不含图片上传与 CPU 预处理；同步本身有成本。仅记录 TP0，不累计四个 rank。`vision_evidence.py` 按独占顺序、门禁时间及 640×6656 输出形状复核，不纳入启动时的 4,096 位置伪输入。

| 轮次 | 起测最高 °C | ViT 秒 | 整体 Prefill 秒 | 首事件秒 | 首正文秒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 预热 | 59 | 0.598327 | 12.002577 | 12.201868 | 17.936365 |
| 1 | 59 | 0.583837 | 11.936950 | 12.132080 | 17.861335 |
| 2 | 59 | 0.584086 | 11.919528 | 12.114162 | 17.843822 |
| 3 | 59 | 0.588904 | 11.912821 | 12.105093 | 17.833747 |
| 中位 | 59 | 0.584086 | 11.919528 | 12.114162 | 17.843822 |

均严格低于 60°C，零 KV 命中、零图像缓存命中、零抢占，完整计算 20,000，输出 244（思考 227），`stop`，文首批号、图中验证码、末条文字均正确。首正文包含思考时间。预热后只统计 `low`；为交还机器，`high` 在分词后首个生成前取消，无 `high` 结果。后续使用 `MUSE_LAB_MAX_C` 明确选择的温控组与此分开。复现（已按 `launch_r2_lab.sh vit_profile` 在独立副本启动，机器和端口已隔离）：

```bash
LAB_CONTAINER=muse-r2-lab1223 LAB_IP=192.168.1.16 \
  bash muse_glimmer/run_vision_lab.sh r2-20k --lengths 20000 --cases single --efforts low
python3 -B -m muse_glimmer.vision_evidence muse_glimmer/evidence/1223/vision/r2-20k
```

## ABC 中置单图

`vision.patch` 在 `dynamic+wire+launcher+stagger_tail` 和 `wave_profile` 后单独应用，复制 `s6/wave_vision.py` 和 `s6/vit_profile.py`，`wave_runtime.install` 注册插件。仅当三个网关都带 `--vision`（`WAVE_VISION=1`）才做协同实验。限单条用户消息、单张有界内嵌 PNG 且完整图片包含首尾标记均在 B；其他图文不强制协同。图像 URL、任意模板和用户 `vllm_xargs` 不是助手协议。20K 单图视觉嵌入 `[9714,10354)`，完整占位 `[9713,10355)`，B 查询 `[6656,13312)`。

C 按真实完整模板分词。B 只收认证的前缀和同一 PNG，通过原处理器取得视觉输入；`InputProcessor` 在页分配前将 B 的运输模板换成认证前缀 ID，校验开始和结束标记、图像 SHA-256、会话 UUID、嵌入掩码和绝对位置。C 调度器校验后移除已完全归 B 的编码任务，保留完整 ID；模型以正常绝对位置读 B 的 KV。B/C 各有一次 CPU 图片处理，只有 B 执行 ViT。`bench_wave_vision.py` 要求真实 12 rank×52 层、B/C 像素与网格摘要一致、一次 B TP0 编码及零缓存命中。需要结合日志验收，不能只凭网关响应认定成功。

C2 实际 `qwen38_v2/patches/dflash2_opt_27b.py` SHA-256 为 `5edfab34581091b5a6ce41991753b2879a3c41f46288cf06236740e8d833dd31`。该文件 `2034–2113` 在新请求清空 ring，前缀关闭时只投影末 W 行，`1664–1690` 以绝对位置取模写入。原型 `muse_glimmer/patches/dflash2/dflash2_muse_310p.py:31–52` 强制五层滑窗均为 2048；C 保留的 `[13312,20000)` 覆盖完整草稿上下文 `[17952,20000)`，无需传助手的草稿 KV。这不是单机与协同概率分布相同的证明。

```bash
MUSE_LAB_MAX_C=68 flock -n /home/models/muse-s6-1223b/evidence/routes.lock \
  python3 -B -m muse_glimmer.bench_wave_vision --isolated-host hw \
  --port 18004 --gateway 18009 --helper 192.168.1.14 --helper-port 19004 \
  --helper 192.168.1.16 --helper-port 19005 --log /home/models/muse-s6-1223b/evidence/wave.log \
  --model Muse-Glimmer-1.5-30B --page 128 --lengths 20000 --efforts low --rounds 3
```

可在相同命令后加 `--quality-only`，单独比较直连和 ABC 的完整模板 IDs、可见答案及分叉前 top-20 概率边界，不作计时。`s6/check_vision_render.py` 在 `.15` 仅用 `/tokenize` 核对：完整 C 输入和 B 运输消息分别为 20000 和 794，两边包含标记的 642 个位置逐 ID 相同（`evidence/1223/vision/helper-tokenize.jsonl`），不等于处理器 UUID、预处理像素或 NPU 特征一致的证明。

## ABC 实测与质量对照

从 C 的独立客户端目录执行 `bash muse_glimmer/s6/run_wave_vision.sh timing low abc-20k`，另起 `bash muse_glimmer/s6/run_wave_vision.sh quality low abc-20k-quality`。两者使用同一 `routes.lock`，原始记录在 `evidence/1223/vision/` 下的同名目录。`python3 -B -m muse_glimmer.vision_evidence muse_glimmer/evidence/1223/vision/abc-20k` 复算层数、时间守恒、温控、像素一致性、编码次数及逐轮上界。将来在分段移页版上可用 `bench_wave_vision --helper-page-shift 2 2` 验证真实 `6912+6912+6176`，不能与本轮 `6656+6656+6688` 混统计。

| 轮次 | 起测最高 °C | B ViT 秒 | C 整体 Prefill 秒 | 首事件秒 | 首正文秒 | ViT + LM 保守上界秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 预热 | 65 | 0.589734 | 7.351712 | 7.666800 | 13.468415 | 8.256534 |
| 1 | 67 | 0.583793 | 7.751481 | 8.062335 | 13.853470 | 8.646129 |
| 2 | 66 | 0.580077 | 5.638044 | 5.969157 | 11.852084 | 6.549234 |
| 3 | 67 | 0.581767 | 7.089522 | 7.393897 | 13.212260 | 7.975664 |
| 中位 | 67 | 0.581767 | 7.089522 | 7.393897 | 13.212260 | 7.975664 |

三轮输入和流式输出与单机基线一致，每轮 12 个 rank 均 52 层、真实分段无重叠，零抢占、零 KV 和视觉缓存命中，B/C 的 FP16 `[2560,1176]` 像素和网格摘要相同。每次只有一条 B 的 TP0 `[640,6656]` 计时。网关在两助手确认完整计算并收到 C 输出后才转发首事件，因此语言模型墙钟时间不超过 POST 到首事件；将该耗时与实测 ViT 逐轮相加给出故意重复计入部分重叠的上界，不能说精确的 LM+ViT 就是这个数。全局排队与 rank 暴露等待中位分别 0.005968 和 1.405332 秒；等待已在整体 Prefill 内。C 第 1 轮第 23 层后四 rank 同时停顿约 0.76 秒，下一轮同位置没有异常；而 B 的 ViT 三轮波动不足 4 毫秒。优先调查 C 的层间停顿而不是牺牲图像质量。

非流式 `logprobs` 对照另计。直连 C 与 ABC 均返回 20,000 个提示 ID，实测与模板的紧凑 JSON SHA-256 同为 `7ec5160d…`，输出 176 含 159 思考，两个可见回答均为 `558233,735842,South`。176 步的采样 ID 和各步 20 个候选 ID、logprob 完全一致；按返回候选计算的最坏 TV 下界 0、上界 0.027330，不宣称全词表一致。本组的全词表采样路径不能与性能组的 244 输出混用。

## C3 换机及移页实测

物理机从 `.14/.16/.13` 改为 `.15/.14/.16`，同时给 A/B 各多两个 128 位置的页。`evidence/1223/vision/c-20k/{timing.jsonl,wave.log,verified.json}` 中，4 个 session 共 48 个 rank 全程执行 6912+6912+6176、52 层 stagger、两个可选开关均关闭。四轮流式回答均 `558233,735842,South`，244 输出含 227 思考，`stop`，零抢占、零缓存命中，三轮正式起测最高均 67°C。复核命令同 B2，目录改为 `c-20k`。

| 轮次 | B ViT 秒 | C 整体 Prefill 秒 | 首事件秒 | 首正文秒 | ViT + LM 保守上界秒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 预热 | 0.575648 | 5.336182 | 5.630368 | 11.338556 | 6.206016 |
| 1 | 0.558642 | 5.192267 | 5.483624 | 11.198008 | 6.042266 |
| 2 | 0.565298 | 5.204994 | 5.497183 | 11.205049 | 6.062481 |
| 3 | 0.565737 | 5.217368 | 5.509866 | 11.216502 | 6.075603 |
| 中位 | 0.565298 | 5.204994 | 5.497183 | 11.205049 | 6.062481 |

C 的整体 Prefill 中位相对 B2 减少约 26.6%，但峰值 rank 等待中位增加到 1.609 秒。`phase_report` 复算 C0 层后间隔总和中位从约 5.45 秒降为 3.45 秒，B0 首层前间隔约 617 ms，C0 暴露传输等待 1.428 秒。不能把同步等待再加到整体 Prefill。`c-20k-quality/quality.jsonl` 保存另一对非流式质量请求，起测最高 61/67°C；与 B2 的两条记录对照，四路模板和返回 ID 摘要均相同，每路 176 输出含 159 思考，每步 20 个候选及采样结构逐项一致。

## 长上下文预算

按当前 TP4、单 KV 头、13 层一组、同步调度和 128 页计算。镜像 `vllm/v1/core/kv_cache_utils.py:1082,1141` 的容量是 `floor(max_len × pool_blocks / blocks_per_request)`；`vllm/v1/kv_cache_interface.py:915–960` 为每个滑窗组额外计入一个错页。此处 `blocks_per_request = ceil(max_len / 128) + 3 × (ceil((2047 + batch)/128) + 1)`。`muse_kv_310p` 的请求字节在当前四组上缩放 1/4，故 `pool_blocks = floor(physical_bytes / (4 × 13 × 128 × 512))`。

| 总窗口 | batch | 实际物理预算 B/卡 | 请求页数 | 池页数 | 规划容量 | 状态 |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 150528 | 6912 | 4950000000 | 1389 | 1452 | 157355 | S6 已启动，窗口不足 150K + 2048 |
| 153600 | 6912 | 4950000000 | 1413 | 1452 | 157839 | S6 C3 的 B 节点已启动，保持物理 KV 预算不变 |
| 172032 | 4096 | 5200000000 | 1491 | 1525 | 175954 | R2 已启动，足以安排 150K + 2048 |
| 204800 | 4096 | 6100000000 | 1747 | 1789 | 209723 | 独立实例已验证显存和 8192 跨块图文，未发送 200K |

`evidence/1223/vision/r2-k7-kv.log` 记录当前 3 号 R2 的四个 `max`，最小值约合 6,770,953,376 物理字节；图捕获另占约 0.22 GiB。204800 窗的独立副本已完成显存 profiling，保留 ViT、1+7 和原始精度，单序列冷容量诊断明确关闭前缀。直接设置 `MAX_LEN` 不能扩池；`scripts/launch_stagger_r2.sh` 固定旧窗，需在隔离的 `127.0.0.1:18004` 直接调用原型 `scripts/launch_prod_muse.sh`。不能用历史 `--language-model-only` 的 200K 作为图文证据。

C3 新拓扑 A/B/C = `.15/.14/.16`，记录见 `evidence/1223/s6/c-startup-abc.log`。实机主模型与助手均支持 1048576 位置、滑窗 2048，见 `evidence/1223/vision/s6-{14,16}-limits.log`。把 B 单独加到 153600 总窗只需再划出 24 个全局页。`ops.py:159` 的 131072 限制的是页容量，不是 token 数；最大 1200 列的实际表宽低于 `csrc/attention_overlap.cpp:10` 的 8192 列上限。窗口和容量不替代实际检索与输出验证。

在独占 C3 的 `.16` 客户端目录：`LAB_RELOCATED=1 GATEWAY_PORT=18014 bash muse_glimmer/s6/run_wave_vision.sh timing low c-20k`，另以 `quality low c-20k-quality` 做独立概率检查。此端口使用 `+2/+2`，ABC 仅 B 编码。长文入口与波形入口共用 C3 的 `routes.lock`；`bash muse_glimmer/s6/run_capacity.sh "$B_CLIENT"` 经已核实的 SSH 主机表到 `.14` 上的独立客户端目录，直接请求 B 的回环 18004。只发一次 `--capacity-only` 单图低思考请求，起测要求 <60°C，输出预算 2048；不是多机执行或正式性能组。

`evidence/1223/vision/s6c-150k/` 记录这次直接请求：2026-12-23 06:00:09 UTC 起测 51/54/50/59°C，实际新计算 150000，图片嵌入 `[74713,75353)`，`usage` 含图像起止符共 642，唯一 B TP0 输出 `[640,6656]`。`stop` 输出 214（思考 197），总共 150214，文首批号、截图验证码和最后一条文字 `917992,735842,South` 全对；0 命中/抢占。22 次温度扫描峰值分别为 74/76/73/87°C，约第 32 秒起末卡连续 12 次 ≥80°C。没有追加任何请求；06:04:18 已降为 54/56/53/65°C，四卡健康且无错误码。该次证明完整容量和这道检索题的正确性，不证明持续可靠性。为防复发，现在 `bench_vision` 拒绝无分块保护的 ≥150000 生成，旧命令仅记录历史，不应重跑。

## 200K 隔离门禁

`evidence/1223/vision/longguard/` 记录 4 号隔离实例 `b4142c1e0898`，KV 规划器每卡最小上限 1,703,451,350 字节、实际 1,525,000,000，实报 209723。无标志的 153 token 诊断 HTTP 200，但真实状态 `missing-flag`，无计算块、无生成；中断已放行的 8192 请求，只有 `[0,4096)` 完成，之后队列归零、未派第二块。`evidence/1223/vision/smoke8192/` 为随后独立的真实单图：`[0,4096)` 和 `[4096,8192)` 两块覆盖跨界 `[3805,4445)`，ViT 只运行一次，另有七次 Decode 门禁；最高 63°C，单次正常输出 222 含 205 思考，`657446,735842,South` 正确，零命中抢占。可用 `python3 -B -m muse_glimmer.s6.capacity_check muse_glimmer/evidence/1223/vision/smoke8192` 重放。没有实际 200K 推理；等待用户选择恢复服务或保留一次容量试验，不自动启动。

仅在 `.16` 的 `/home/models/muse-vision-long1223/` 新副本使用 `launch_long_vision.sh prepare`、`install`；原 R2 目录只读。确认四卡已释放、原服务已停、冷机且实验窗口明确后方可 `bash muse_glimmer/launch_long_vision.sh engine`。单序列、4096 分块、204800 窗口、物理 KV 6100000000 字节/卡、前缀及异步关闭；保留 ViT、1+7 助手和全部输出预算。核验实际规划器上限、图捕获、健康、温度、`[Muse capacity guard] installed` 及容器内传感器，再按以下顺序分步执行，不串成自动连发：

```bash
export MUSE_LAB_MAX_C=68 LAB_IP=192.168.1.16 LAB_CONTAINER=muse-r2-lab-long204800
timeout 300 python3 -B -u -m muse_glimmer.s6.capacity_probe > guard-probe.jsonl
# 确认无标记即拒绝、断开后不发新块、队列清空，再单发短图 smoke
timeout 3900 bash muse_glimmer/run_vision_lab.sh smoke8192 --lengths 8192 --cases single --efforts low --tokens 2048 --capacity-only --capacity-guard
python3 -B -m muse_glimmer.s6.capacity_check smoke8192
```

长文必须在真实短请求通过、温度和故障恢复经独立核验后再决定。若放行，则换全新目录 `long200` 和 `--lengths 200000`，其余参数不变。只有带 guard 的容量诊断将 HTTP 超时从 600 秒调至 3600 秒，外层 3900 秒，冷却计入原请求墙钟；不发布吞吐或性能中位数。每个实际 Prefill 分块前检查四卡，≥68°C 等冷、≥80°C 或异常中止并锁停，单次等待 180 秒、全程等待 2700 秒上限。不得在高温或异常中止后原机自动重试。

## 上一轮实机分词核对

在 `ljsan4` 的 Muse-Glimmer-1.5-30B、172,032 窗口上，只请求 `/tokenize` 与 `/metrics`。使用本目录两份合成素材转成 896×560 PNG，`low`、`high` 各运行下表六组，12/12 组的 `count` 和 `len(tokens)` 精确等于目标，均另留 2,048 输出位置。`request_success_total` 合计前后均 26，图像缓存查询均 2、命中均 0，前后 `running/waiting=0`。这不是冷测或输出质量证据。

| 输入 | 实际 token 数 | 按资料顺序的图像占位符 `[start,end)` |
| --- | ---: | --- |
| 文字两项 | 20,000 | 无 |
| 界面 + 文字 | 20,000 | `[9714,10354)` |
| 界面 + 柱状图 | 20,000 | `[9391,10031)`、`[19297,19937)` |
| 柱状图 + 界面 | 20,000 | `[9391,10031)`、`[19297,19937)` |
| 界面 + 柱状图，工具题 | 20,000 | `[9648,10288)`、`[19295,19935)` |
| 长文档 + 界面 | 150,000 | `[74713,75353)` |

`Muse-Glimmer-1.5-30B-w8a8-310p/config.json:6` 的 `image_token_id=200092`。每张测试图实际有 640 个连续占位符。正序和倒序的 20K 双图得到完全相同的 token 序列（`low` 的 `sha256(json.dumps(ids).encode())` 前 16 位均为 `86623aaf84007de1`），但图像次序和期望输出不一样。`image_slots` 因此逐项记录绝对区间与有序 PNG SHA-256，而不只记录长度。转图环境可能改变 PNG 摘要，本轮界面、图表的前十位分别为 `aa91f1c27b`、`83422f9eb7`。这是模板映射，不是 worker 位置编码、特征写入或只编码一次的证明。未校验特征、图序及位置编码前不跨机分发。

## 复测

先按 `README.md` 检查隔离、主机身份和端口。两份 SVG 是合成验证码界面与单峰柱状图，不代表真实业务截图。可用 `rsvg-convert` 在本地转图，将同一对 PNG 用于所有对照，也可以替换成有权限使用、同分辨率的两份脱敏 PNG 并同步更换答案。命令在仓库根目录执行：

```bash
IMG=$(mktemp -d)
rsvg-convert muse_glimmer/fixtures/screen.svg -o "$IMG/screen.png"
rsvg-convert muse_glimmer/fixtures/chart.svg -o "$IMG/chart.png"
vision() {
  python3 -B -m muse_glimmer.bench_vision --isolated-host "$LAB_HOST" --port 18004 \
    --model "$SERVED_MODEL" --screenshot "$IMG/screen.png" --ocr 735842 \
    --chart "$IMG/chart.png" --label South "$@"
}
vision --tokenize-only --lengths 20000
vision --tokenize-only --lengths 20000 --cases multi --tool
vision --tokenize-only --lengths 150000 --cases single
# 以下命令发起真实生成，仅用于已摘流、无其他连接的专用单机实例
vision --lengths 20000 > vision.jsonl
vision --lengths 20000 --cases multi --tool > vision-tool.jsonl
```

`--tokenize-only` 不生成，不能据此宣布检索/工具题通过。普通模式默认文字、单图、双图、倒序双图，分别预热一次、独立三轮，按思考等级分组，使用统一采样参数。每次生成前检查温度，独立 `cache_salt` 隔离 KV，并为每个图片槽生成新 `uuid`；同一图片字节保持不变。要求引擎支持 vLLM 的 `image_url` 字符串加同级 `uuid` 格式。每轮核验零 KV 命中、零抢占、全部新计算、`mm_cache_queries_total` 增量等于图片数、`mm_cache_hits_total` 增量为 0；这些指标不能证明 ViT 实际执行次数。`/tokenize` 返回窗口不足、图片槽数不符、模板长度与响应 `usage` 不一致、生成截断或答案错误均中止。工具题另查调用 ID、函数名和精确参数；只有 `first_tool_s` 能代表纯工具调用到达，不把它当作首正文。

## 计时证据

默认 `network=loopback`，仅报告本机 POST 至首事件/首正文，以及独占实例的队列、服务端整体 Prefill、Decode。标准 Prefill 可能包含视觉阶段，不直接当作纯语言模型耗时。没有公网计时，不能将本地与公网、文字与图文的首正文差当作编码成本。

`--stages` 只供额外埋点的实验引擎使用，当前 `ljsan4` 未提供。要求 `/metrics` 中有 `vllm:mm_images_encoded_total` 和 `vllm:request_<stage>_time_seconds_{sum,count}`。每个请求、每个阶段恰好一条观测（未执行记 0），同一请求多图按阶段聚合，由单一计时方记录互斥墙钟时间，不累加四个 rank。阶段为 `body_receive`（服务端接收整个 POST 请求体，不是独立公网图片上传）、`mm_preprocess`、`vit`、`feature_transfer`、`lm_prefill`。缺指标、编码总数不等于图片数、阶段和加队列超过首事件均拒绝；仍需服务端校验逐图编码和特征映射。未启用时各阶段及 `vit_plus_lm_s` 为 `null`。仅独立阶段可信时，按轮取 `vit_s + lm_prefill_s` 后计算中位数，与 20K 单图目标比较；不加上传、思考和 Decode，也不把两个单独中位数相加。
