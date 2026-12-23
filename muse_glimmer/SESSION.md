# Muse 连续会话冷/热配对

针对 [路线图](ROADMAP.md) 第 2 项，在同一台 TP4 上测“已有会话”相对于“相同请求、没有缓存”少算多少 token、提前多久看到事件与正文。合成会话不是实际 Pi 用户记录，不测多机调度、跨机 KV 及草稿状态恢复。

## 2026-12-23 R2 真机诊断（未满三轮）

2 号 `.14` 单机 TP4，`launch_r2_lab.sh session_profile`，172032 窗口、128 token 页、DFlash2 1+7、目标和草稿前缀开；客户端 `--cases text --hot-only --efforts low`，其余同下。`evidence/1223/session/r2-low-warmup.jsonl` 仅为 `<60°C` 预热，短纠正、分叉分别等待 190.078、141.223 秒才降到 59°C。随后授权放宽温度，新起独立组 `evidence/1223/session/r2-low-partial75.jsonl`（当时仅在现场临时副本将起测门限改为 `<75°C`，现在用 `MUSE_LAB_MAX_C=75`）。新组完整留下预热和 1 个实测轮；第 2 轮进行中，卡温回升至 78°C，等待回落时为切 ABC 交机，未在途取消。两份数据均无 `summary`，不合并、不报中位数、不是验收结论。未触发同步 profiling，也未取得四个 rank 的草稿恢复日志。

| `<75°C` 第 1 轮 | 实际输入 | 缓存 / 新增 | 起测最高 °C | Prefill s | 首 SSE s | 首事件 s | 首正文 s | 正文 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 新会话 | 13849 | 0 / 13849 | 70 | 7.8570 | 7.9188 | 8.0004 | 8.9687 | `933933,564245,942183` |
| 短纠正 | 13884 | 13824 / 60 | 74 | 0.3643 | 0.4351 | 0.5125 | 1.1289 | `564246` |
| 回到同一首轮分叉 | 13876 | 13824 / 52 | 74 | 0.3460 | 0.4182 | 0.4946 | 1.4627 | `564245` |

短纠正和分叉都正常结束、无抢占。Prefill→首 SSE 有 71/72 ms，首 SSE→有效事件另有 77/76 ms。不能将思考前的空角色帧报成事件；两段差值不能直接归因给分词或 Decode。后续应同一物理机、同门限重跑完整 `low/high` 和工具配对，另开诊断定位这些阶段。

### 3 号 R2 1+7 复测：高温中断

`evidence/1223/session/k7-low.{host,jsonl,err,final}` 是 `ljsan3` 独立组，启动 `muse-r2-dflash-k7`，`MUSE_LAB_MAX_C=75`、`--cases text --hot-only --efforts low --rounds 3`。每个通过质量、计数和前缀检查的请求立即写一行，仍须全组结束才写 `summary`。预热后第 1 轮：

| 轮内请求 | 总量 / 缓存 / 新增 | 等冷 s | 最高 °C | Prefill s | 服务端 TTFT s | 首 SSE s | 首事件 s | 首正文 s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 首轮 | 13849 / 0 / 13849 | 1.038 | 71 | 7.89374 | 7.94585 | 7.96144 | 8.04137 | 9.01925 |
| 纠正 | 13884 / 13824 / 60 | 43.565 | 74 | 0.37438 | 0.42656 | 0.44371 | 0.52183 | 1.14610 |
| 分叉 | 13876 / 13824 / 52 | 55.850 | 74 | 0.35796 | 0.41104 | 0.42578 | 0.50432 | 1.48784 |

第 2 轮完整首问从 74°C 开始，之后采样 71/70/69/82°C，04:37:45 UTC 门禁拦截下一次请求。7 个已完成的 POST 与前后 `/metrics` 差完全一致：7 成功，0 抢占，55296 缓存、41771 新增，TTFT 累计 26.191499s、Prefill 累计 25.818040s。不能和 2 号混合凑足三轮。后续冷首问应留足温升余量，优先 `MUSE_LAB_MAX_C=68` 或更低，不上调 80°C 拦截线。

`server_ttft_s` 是 vLLM `time_to_first_token_seconds_sum` 在本次请求的增量。镜像 `renderers/base.py:1382–1417` 于渲染前取 `arrival_time`，`v1/engine/input_processor.py:390–395` 沿用该时间，`v1/metrics/stats.py:521–527,600–609` 区分前端首 token 与引擎调度到首 token 的 Prefill。`entrypoints/openai/chat_completion/serving.py:576–638` 明确先发空角色帧。因而不能用 TTFT 或首 SSE 替代首事件；短纠正的约 52 ms、17 ms、78 ms 三段差值分别是观测到的范围，不是某个 kernel 或分词器的独立计时。

## 已核对的真实模板

2026-12-23 在 `ljsan2` 的 `Muse-Glimmer-1.5-30B`（窗口 172032）上仅使用 `/tokenize` 和只读指标核对输入。文本历史采用预期的正确答案，工具历史用模拟 ID `call-tokenize-001`。两个思考等级的同题 token 摘要不同；对于各自等级，每种续轮与其首轮的输入 token ID 从开头连续相同 13849 个。

| 合成输入（含模板） | low | high |
| --- | ---: | ---: |
| 文本或工具首轮 | 13849 | 13849 |
| 短纠正 | 13884 | 13884 |
| 回到同一首轮分叉追问 | 13876 | 13876 |
| 粘贴 512 行赋值代码 | 18505 | 18505 |
| 工具回填及新问题 | 20080 | 20080 |

分词前后 `request_success_total` 均为 21，运行和等待请求数均为 0。该检查没有发起生成；公共前缀不是缓存命中证明，不代表首事件达到 0.5 秒。正式测量使用实际首轮回答和工具 ID 重新分词，不假设上表的追问长度固定。

## 隔离测量

先按 [README.md](README.md) 确认实验机已摘流、无连接、无其他请求。`hostname` 可能在不同物理机上重复，不能只靠 `--isolated-host` 判断身份；必须另核对机器地址、服务、回环监听与路由。仅直连启用了前缀缓存、工具解析和 `cache_salt` 的独占单机引擎。不要把接待端口转发到实验端口。需要 `/tokenize` 返回 `tokens`、`count` 和 `max_model_len`，并提供 `/metrics`、流式聊天和 `npu-smi info`。

```bash
python3 -B -m muse_glimmer.bench_session --isolated-host "$LAB_HOST" \
  --port 18004 --model "$SERVED_MODEL" --prompt 13849 --tool-total 20080 \
  --cases text tool --efforts low high --rounds 3 --tokens 2048 > session.jsonl
```

先用 `--cases text --efforts low` 跑一组也可。`--cases text --hot-only` 专测短纠正与分叉，仍每轮先按相同条件发完整的 13849 token 冷首轮，保留真实回答。该模式不跑代码和后续换盐冷对照，只判定绝对首事件/首正文，不估算 `median_saved_s`，不可将首轮与不同内容的追问相减当作收益。每组先预热一轮，再至少三轮；每次生成前重新检查所有卡，默认低于 60°C。按授权设置 `MUSE_LAB_MAX_C=68` 或 `75` 为独立探索门限，不混合统计；两种探索模式采样到 ≥80°C 均停止复查。`temperature=0.6, top_p=0.95, top_k=20, seed=6251` 固定。每轮 `opening` 使用全新 `cache_salt`，同一组内的 `session` 续轮沿用它。文本的三条分支共享真实首轮回答，不互相拼接；分别校验纠正值、原值、代码和首尾事实。工具首轮只接受 `lookup_order` 和准确订单号，保留模型发出的 ID 与原始参数，将合成查询结果回填并校准总长，再核对签收码，不访问外部订单系统。

所有续轮完成后，逐条重复同一请求，仅换独立新盐做 `control` 冷对照，以免冷请求提前挤掉前缀。每对 `request_sha256` 相同；工具 ID 可能跨轮变化，因此按轮配对，不把不同请求摘要当作字节相同。每个 POST 前后核实服务空闲，指标差必须只有一次成功、一次 Prefill、零抢占。冷请求必须零命中，所有请求必须满足 `cached + new = total = usage.prompt_tokens`，响应若提供命中量也需一致。续轮的 `prefix_bound` 是与历史请求逐 token 比对得到的最大可能复用量；只有完整匹配某次输入，才额外允许该次实际生成长度作为上界。超过上界时拒绝样本，不据此发布任何缓存。

## 判读 JSONL

`first_event_s` 从 POST 前到首次生成事件，可含思考或工具；`first_content_s` 到非空正文，纯工具调用不虚构正文时间。`queue_s`、`prefill_s` 为服务端差值，`kv_wait_s=0` 仅指无跨机传输。失败或截断会终止该次执行，没有 `summary` 的组不能使用。

`summary` 排除预热，按分支列出耗时中位数、命中和新增计算量中位数。`median_saved_s` 先对同轮的冷对照减去续轮耗时，再取中位数，负值为变慢。零命中和部分命中照实保留。这里事先定义命中率 ≥95% 为高命中，`high_hit_rounds` 列出实际轮数；只有所有实测轮均达到该门槛才用首事件中位数 ≤0.5 秒判断 `event_goal_met`，否则为 `null`。该比例是本实验定义，不是引擎参数。三轮不能推断 P95，串行结果不能说明并发取消、其他会话排队或故障后的缓存隔离。

镜像 `v0.34.0rc1-310p` 中 `vllm/v1/metrics/loggers.py:1312–1316` 的 `request_prefill_kv_computed_tokens_sum` 来自 `num_prompt_tokens - max(num_cached_tokens, 0)`。`new` 是引擎报告的新增量，不能独立证明所有层都只计算了后缀，也不能证明 DFlash2 已恢复草稿。应另查同一独占时间窗内四个 worker 的 `[MuseDraftPrefix] restored` 记录；缺记录或有 miss 时不声称草稿命中。

## 复用已渲染文本的分词结果

R2 的热追问仍会在 API 进程中重分几乎完整的 14K 提示。候选 `s6/session_tokens.py` 只拦截 vLLM `BaseRenderer` 的异步文本分词步骤：照常先渲染全部消息与思考参数，再按当前会话 `cache_salt` 和完整字符串前缀匹配。仅在已验证的 Muse tokenizer（`tokenizer.json` SHA-256 `c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d`）启用。其 `<|start|>` 为 ID 200022 的未归一化独立特殊符号，不吸附前后空格；已渲染提示以 `<|start|>assistant` 结尾。匹配要求含分隔符，重分也从分隔符开始，以免普通 BPE 在接缝处合并。使用同一个原始 tokenizer 重新处理后缀，原长校验、完整位置及生成消息不变。不碰模型 KV、草稿、推理策略或任何外部端点。无盐、图文、工具调用、偏移量、截断或自动 BOS 时走原分词。每个 renderer 最多保留 8 条文本前缀和 ID，仅限隔离的合成实验；不是面向生产的多租户缓存。

`evidence/1223/session/token-cpu.jsonl` 为 `.13` 单 CPU 实验。真实 tokenizer、模板（SHA-256 `ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3`），固定模板日期 2026-12-23，轻量模拟 renderer 外壳，非 vLLM 生成。low/high 各 7 组的完整 ID 均逐位一致，改早期字符与换盐均未复用。low 短纠正重分 139/26123 个字符、分叉 125/26109；1+3 轮单 CPU 分词中位分别 34.326→1.437、34.212→1.476 ms，low 冷首轮反增 34.552→35.711 ms。这个 CPU 时间不计聊天渲染、NPU、实验标记或运行日志，不可从实际首事件直接相减。复测在单机无卡隔离容器内运行：

```bash
docker run --rm --network none --cpus 1 --cpuset-cpus 1 \
  -e USE_TORCH=0 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e HF_HUB_OFFLINE=1 \
  -v "$MODEL/tokenizer.json:/models/muse/tokenizer.json:ro" \
  -v "$MODEL/chat_template.jinja:/models/muse/chat_template.jinja:ro" \
  -v "$PWD:/lab:ro" -w /lab quay.io/ascend/vllm-ascend:v0.34.0rc1-310p \
  python3 -B -m muse_glimmer.s6.check_session_tokens
```

`.13` 隔离 R2 Q6 由 `MUSE_DIAG_SESSION=1 MUSE_SHORT_MM=1 MUSE_DIAG_OVERLAP=1 bash muse_glimmer/dflash/launch.sh 5` 装载，`session_tokens` 默认关；只在实验容器的 `/tmp/muse-session-tokens` 标记存在时启用，`/tmp/muse-overlap.start` 必须不存在。确认客户端独占、回环监听、实际容器 ID、四卡健康后使用：

```bash
MUSE_LAB_MAX_C=68 python3 -B -u -m muse_glimmer.s6.session_ab \
  --isolated-host hw --container-id "$LAB_CID" --effort low > session-ab.jsonl
```

启用→关闭为预热，第 1–3 轮按关闭→启用、启用→关闭、关闭→启用交替。同一物理机、模型、档位与温控，新盐开场，核对新算量、命中、正文、请求和模板摘要；开启后另查 `[Muse session tokens]` 数量、命中路径及其摘要是否和独立完整 `/tokenize` 相同。每条 POST 按原始事件计时，切换和日志采集在计时外。任一请求失败或记录不齐时不能报告中位数。

### 2026-12-23 05:26–05:51 UTC，Q6 真机 A/B：不启用为默认

`.13` 实验容器 `99e9689266cc`，`low`、四卡 `<68°C`。原始 `evidence/1223/session/k5-ab.{host,gate,jsonl,final}`。共 24 个 POST，分别预热，正文、输入 ID、缓存、正常结束均通过；对照和候选各三轮都从新的 13849 token 冷首问开始，同一轮的两条分支共享自己的首问，不互相拼接。API 候选对两条续轮均复用 **13847 个分词 ID**，完整 ID 摘要与独立 `/tokenize` 以及 CPU 模板对照逐一相同；NPU 两组都命中 **13824 个 KV 位置**。服务前后计数差 24 成功、0 抢占、221184 缓存、111688 新算，与逐请求和一致。总计等冷 1282.878 秒，在 POST 计时外。实测短纠正和分叉每轮起测最高 67°C，冷首问为 66–67°C。

| 请求 / 分词 | 输入 / 新算 | Prefill 三轮 ms（中位） | 首事件三轮 ms（中位） | 首正文三轮 ms（中位） |
| --- | --- | --- | --- | --- |
| 冷首问 / 原版 | 13849 / 13849 | 12314.186 / 14725.020 / 8812.442（12314.186） | 12466.618 / 14884.324 / 8963.697（12466.618） | 13504.722 / 15932.114 / 9995.284（13504.722） |
| 冷首问 / 候选 | 13849 / 13849 | 9831.935 / 11832.269 / 10107.010（10107.010） | 9994.831 / 11986.188 / 10273.340（10273.340） | 11027.195 / 13034.829 / 11387.512（11387.512） |
| 纠正 / 原版 | 13884 / 60 | 368.888 / 380.238 / 376.955（376.955） | 528.775 / 547.798 / 527.609（528.775） | 1573.849 / 1587.369 / 1560.540（1573.849） |
| 纠正 / 候选 | 13884 / 60 | 398.507 / 405.137 / 392.564（398.507） | 535.716 / 537.659 / 509.919（535.716） | 1588.265 / 1598.005 / 1536.916（1588.265） |
| 分叉 / 原版 | 13876 / 52 | 370.430 / 387.112 / 365.587（370.430） | 519.219 / 546.086 / 523.233（523.233） | 1471.911 / 1491.034 / 1491.734（1491.034） |
| 分叉 / 候选 | 13876 / 52 | 473.273 / 426.795 / 412.440（426.795） | 599.613 / 566.042 / 532.832（566.042） | 1593.638 / 1526.829 / 1480.990（1526.829） |

短纠正输出 `564246`（58 token 含思考 46），回到首问分叉为 `564245`（41 含思考 29），每轮均与对照一致。`server_ttft_s − queue_s − prefill_s` 逐轮对照减候选，中位分别节省 31.427、31.091 ms；该差值包含渲染、分词、入队前后及进程间开销，不是纯分词时间。服务端 Prefill 波动抵消收益；开关对模型的直接因果效应没有证明，尤其不能把两组冷首问耗时差归给从未命中的增量分词。

12 次正式高命中续轮均未在 0.5 秒内见到有效事件。纠正的组中位差为候选慢 6.941 ms，逐对节省的中位却为 10.139 ms；分叉的组中位差为候选慢 42.809 ms，逐对节省中位为 −19.956 ms。三对不足以支持稳定性、P95 或端到端提速。维持原版默认，优先研究短后缀 eager Attention / QK / 残差和同机 CPU 干扰；`high`、代码与工具增量尚未完成，不外推。

### Q6 异机复测入口

`ljsan2` 只测短答，不重试长文。`s6/session_lab.sh` 对 IP 和物理主机摘要双重核验；必须在白板确认当前独占，`prepare` 可以先建私有目录，`engine` 只能在旧服务摘流、原实验已停、四卡无进程后执行。2 号保留既有 `8000→8004` 转发，启动器要求转发进程身份匹配、8004 和 18004 无监听且三端口无已建连接。普通短答组只安装 QK 插件、不传开关。先从仓库向实验机的全新 `/home/models/muse-r2-session1223/bench/` 复制 `muse_glimmer/`，从已核验 R2 实验副本复制 `mm-short/muse_glimmer/csrc/build/libmuse_mm.so` 到同根 `mm-short/` 对应路径，不复制权重。

```bash
cd /home/models/muse-r2-session1223/bench
bash muse_glimmer/s6/session_lab.sh prepare
# 仅当尚未启动、候选源码/客户端有更新时，按最终版本重新封存
bash muse_glimmer/s6/session_lab.sh seal
# 明确交还，原容器已退出，空闲、健康和温度复核后
bash muse_glimmer/s6/session_lab.sh engine
# 等 /health 成功，先取本机实际 12 位实验容器 ID，再依次执行
bash muse_glimmer/s6/session_lab.sh measure "$LAB_CID" low
bash muse_glimmer/s6/session_lab.sh qk "$LAB_CID" low
```

`measure` 在重新核对七个关键 SHA、四个 rank 的 Q6 图捕获与两个诊断标记后，按首条 ≤63°C、各次严格低于 68°C、≥80°C 拒启运行。`qk` 要求同一容器中 `measure` 完整通过；先运行不计时的三次 `audit` POST（首轮加两个热后缀），只在同一真实投影的原始与候选路径全数逐位一致后启动 `joint` 的预热与后续三轮。每次热后缀要求四个 rank，各 52 层、39 层 RoPE、Q/K/V 零位差的审核记录、正确位置和输入摘要；实测 `joint` 的 `mismatches=0` 是执行计数，位差只在 `audit` 里真实计算。相对常规启用分词组，`joint` 只增加独立的模型侧 QK 请求标记，比较同一输入、缓存、答案及完整 usage。逐轮与层级轨迹在该机 `evidence/k5-low*.jsonl`；若未集齐或发生热拦截，不能用受影响组作正式性能结论。

2026-12-23 2 号实际收口：`evidence/1223/session/q6-14/` 保存了 `b30977c6522a` 的预检、封存清单、四 rank Q6 捕图、17 个完整 POST、前后计数和停机记录。按用户收口要求撤掉尚未触发的 QK 任务，未进入 `audit` 或 `joint`；没有完整的两组各 1+3，不与 1 号混报，不计中位。首次结束外层 `timeout` 时，嵌套 `timeout` 已另建进程组，仍有两个 POST 随原测量完成，客户端存活检查阻止了提前停容器。07:20:31 UTC 确认无在途后，按客户端 PID、完整命令和工作目录核实，在 `cooldown.sleep` 等待中终止；17 成功、0 抢占、0 运行和等待、KV 152064 命中、83714 新算，与 JSONL 逐项累加相符。07:20:34 实验实例正常 `exited 0`，四卡无进程，原转发未动。取消时不能仅检查父进程，需同时确认实际 `session_ab`、`session_qk_run` 客户端及后续等待进程均已退出、服务端空闲且无连接。

## 只检查标准助手头的独立解析器候选

镜像 `vllm/reasoning/muse_reasoning_parser.py:113–123,176–190,230–258` 先解码全部 ID，但兼容模式只对最后一个 `<|start|>assistant` 后的文本搜索工具通道。`s6/session_header.py` 仅在同一词表、最后两个 ID 及其解码字符串都校验命中这个完整空助手头时，把这两个 ID 交还原解析器；非空生成、工具通道、半截头等仍交原解析器完整处理。该候选和异步分词缓存相互独立，未加到 Q6 A/B 引擎，也未改动模型模板。

`check_session_header.py` 读取镜像本体和 R2 兼容层的真实 Python 解析方法，只模拟重型外部类型和基类初始化，使用实际 `tokenizers` 后端、13,849 个合成 ID（非真实业务请求）。这不是模型生成，也不是实际聊天 TTFT。由宿主机运行时 `OVERLAY` 指 R2 的 `muse_glimmer/patches/muse_glimmer_reasoning_parser.py`：

```bash
docker run --rm --network none --cpus 1 --cpuset-cpus 1 \
  -e USE_TORCH=0 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e HF_HUB_OFFLINE=1 \
  -v "$MODEL/tokenizer.json:/models/muse/tokenizer.json:ro" \
  -v "$OVERLAY:/overlay/muse_glimmer_reasoning_parser.py:ro" \
  -v "$PWD:/lab:ro" -w /lab quay.io/ascend/vllm-ascend:v0.34.0rc1-310p \
  timeout 12 python3 -B -u -m muse_glimmer.s6.check_session_header
```

`evidence/1223/session/header-cpu.log`：同版本解析器 SHA-256 `72fc8cc75a0e1f9ca725231ab2581cb2d5b2a102d3488461732ef342bcf96c10`，8 组结果完全一致。1+3 轮 CPU 诊断中，标准空头、带历史工具的空头、分叉空头三组中位 3904.833 / 3798.921 / 3842.631 µs 降至 24.960 / 22.981 / 23.620 µs。非空思考、给用户的回复、工具、半截头和思考后工具仍解析完整 13849 个 ID；后两条完整工具通道均正确进入工具判断。测试只覆盖这个判断函数，不是整个流式工具链，更不是端到端收益。

## 隔离短后缀诊断

在 R2 的独立副本中复制 `s6/session_profile.py` 至 `muse_glimmer/s6/`，按 `launch_r2_lab.sh session_profile` 启动。仅在正常基准结束后，且仍独占同一台实验机时，用以下命令触发一次独立诊断。需已使用上述完整文本组预热，目录中包含 `bench_session.py` 及其依赖。每个 worker 只采集首个起点 13824、33–128 个位置的 eager 前向；未触发、维度不同或未集齐四个 rank 则不作归因。

```bash
set -eu
lab=muse-r2-lab1223
docker exec "$lab" touch /tmp/muse-profile-session
trap 'docker exec "$lab" unlink /tmp/muse-profile-session' EXIT
python3 -B - <<'PY'
import json, secrets
from muse_glimmer import bench_session as b
port, salt = 18004, secrets.token_hex(24)
root, answer = b.text_prompt(port, 'Muse-Glimmer-1.5-30B', 'low', 13849, 2048)
opening = b.measure(port, root, answer, 13849, salt=salt, phase='opening')
body, expected = b.text_branches(root, opening['text'], answer)['short']
hot = b.measure(port, body, expected, len(b.tokenize(port, body)), salt=salt, phase='session')
print(json.dumps(dict(diagnostic=True, opening=opening, short=hot)))
PY
docker logs "$lab" 2>&1 | grep -F '[Muse session profile] '
```

此诊断复用原型 `csrc/profile_plugin.py` 的 `_profile`，在每个计时区域两端同步 NPU，会人为放大延迟、破坏正常重叠。仅参考每个 rank 的互斥耗时和调用数，不跨 rank 相加，不混入 `summary`，不替代正常计时。

## S6 文本网关可选的分词复用

`/v1/chat/completions/render` 在当前 3 号 R2 返回 HTTP 403，不应为了此实验给推理服务打开额外端点。探测脚本 `s6/check_render.py`、错误摘录 `evidence/1223/session/k7-render.jsonl`。独立候选 `s6/reuse_ids.patch` 不调用该端点：继续用已存在的 `/tokenize`，仅在完整分词、预算检查和布局都通过后，在发给 C 的普通聊天请求中带上服务端本次计算的 `kv_transfer_params.prompt_token_ids`。镜像 `vllm/renderers/online_renderer.py:113–161,821–843` 校验后移除该字段，保留 `cache_salt` 和原始采样、思考、解析逻辑。客户端传入的 `vllm_xargs`、`kv_transfer_params`、`prompt_token_ids` 一律拒绝。只对纯文本、无工具、顶层与模板思考等级明确相符的实验请求开放；不适配时走 C 常规渲染。

仅在独立九补丁副本上另行 `git apply` 此补丁，沿用 C 的 `wave_gateway C` 启动参数并指定 `--reuse-ids --port 18010`，不能加 `--vision`，不要改原网关和运行中的副本。先对照 `s6/quality.py --gateway 18010`：真正的直连与网关生成所返回的 `prompt_token_ids` 必须和 `/tokenize` 逐个相同，同时核对 `[Muse rendered]` 日志中 session、完整 token JSON 的 SHA-256，以及相同的思考、输出和概率回归。仅在这些检查通过后才允许另起 1+3 性能组，计时仍从原始 POST 开始。本地补丁测试不证明真机确实使用复用通路或有收益。

## R2 短后缀 SHM 候选实验

`csrc/build/shm/shm_hccl_v7.cpp:1021–1048,1465` 中，52/60 行 × 6656 × FP16 分别为 676/780 KiB，介于小块 512 KiB 和环形 1 MiB 上限之间。原路径不用小块的 pinned D2H 和 V11_LOCAL。`s6/session_ring.patch` 仅在四个 rank 一致同意 V11、FP16 输入且 FP32 树形 SUM 的前提下，复用现有 4 MiB 固定内存的两个独立 1 MiB 区间，不改变环形区布局或读写边界。补丁指向 R2 已生成的 `csrc/build/shm/`，不能对原服务源码或 `.so` 就地应用。

在已隔离的空闲 TP4 宿主机上，从含有本轮 `muse_glimmer/` 的目录执行；`build` 只编译私有副本，`bench` 需独占四卡且无在运行的容器、已另行核实无 NPU 进程：

```bash
lab=$(mktemp -d /tmp/muse-session-ring-XXXXXX)
tar cf - muse_glimmer/cooldown.py muse_glimmer/s6/session_{ring.sh,ring.patch,comm_bench.patch} | (cd "$lab" && tar xf -)
cd "$lab"
R2=/home/models/muse-r2-lab1223/engine bash muse_glimmer/s6/session_ring.sh build >build.log 2>&1
MUSE_LAB_MAX_C=68 bash muse_glimmer/s6/session_ring.sh bench >bench.log 2>&1
```

`session_comm_bench.patch` 复用 R2 的 `tests/bench_muse_comm.py`，先对 39/40、78/79 和 52/60 行校验四卡 FP32 SUM 后 FP16 逐位结果、输出哨兵及实际 V11 计数。52/60 各按每轮 104 次归约（52 层 × 2）测 1+3 轮，报告每次微秒，门禁放在计时之外。它只验证通信原语，不代替真实 POST、热缓存或模型质量。

### 2026-12-23 04:55 UTC 实测：不采用新路径

`ljsan3` 在 R2 停止、所有卡无进程后独占 TP4，原库和候选库顺序测量。原始证据 `evidence/1223/session/`：`preflight.log`、`gate.log`、`ring-build.log`、`bench-static.log`、`bench-static.rc`。首次无网络 `torchrun --standalone` 因容器名无法解析，建组前超时（`ring-rendezvous-fail.log`），未产生样本；重试只改启动器为 `--hostname localhost` 和静态 `--master-addr=127.0.0.1`，保留 `--network none`，成功退出 0。`ring-build.log` 中的脚本哈希为首次版本；修正后脚本 SHA-256 `b07bd3176497bf83e05a44b9b437ef5b9ff17c1a982ebd3993bbff28757a85cb`，两库和计时代码不变。

| 行数 | 库 | 预热 µs/次 | 实测三轮 µs/次 | 中位 µs/次 | 实测起点最高 °C |
| ---: | --- | ---: | --- | ---: | --- |
| 52 | 原版 | 434.495 | 434.329 / 421.550 / 434.833 | 434.329 | 63 / 63 / 63 |
| 52 | 候选 | 497.953 | 518.953 / 495.537 / 496.036 | 496.036 | 65 / 65 / 65 |
| 60 | 原版 | 539.791 | 533.689 / 542.910 / 542.743 | 542.743 | 64 / 64 / 64 |
| 60 | 候选 | 558.596 | 579.728 / 571.522 / 563.392 | 571.522 | 66 / 66 / 66 |

每个库的六种形状均通过逐位、尾部哨兵和实际分支检查。52/60 行的 V11 计数从每轮 0 变成 104，但中位分别慢 14.21% 和 5.30%。候选路径从固定内存另复制约 3/4 输入到共享槽，相比原版 D2H 直达共享槽多一道 CPU 复制；这是可解释额外开销的代码差别，并未分项计时证实因果。先后顺序和约 2°C 温差也未排除。不替换 `libcomm_muse.so`，不把微基准折算为首事件收益。
