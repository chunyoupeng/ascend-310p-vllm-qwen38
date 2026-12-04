# Qwen4-35B-A3B on Ascend 310P3 (4x Atlas 300I Pro, TP=4)

完整的 `Qwen/Qwen4-35B-A3B`（`Qwen4MoeForConditionalGeneration` / `qwen4_exp` 混合架构）在 4 张昇腾 310P3（Kunpeng-920 ARM64，无硬件 BF16、无 FP8、无 Triton、无 PCIe P2P）上的量化、算子移植、`FULL_DECODE_ONLY` ACLGraph、原生 `MTP` 投机解码与全维度防乱码验证套件。

## 目录结构

- `infra/`
  - `pull_image_310p.sh`：拉取并校验 `quay.io/ascend/vllm-ascend:v0.34.0rc1-310p` 镜像。
  - `fast_dl_qwen4.py`：断点续传拉取 `Qwen/Qwen4-35B-A3B-FP8` 源权重。
  - `quantize_qwen4_w8a8.py`：离线转换为 310P3 专用选择性 `W8A8_DYNAMIC` 权重（路由与 MTP 专家 INT8 对称逐通道 `W8A8_DYNAMIC`，稠密/视觉/GDN/QSA/HC 保持 FP16，128 分片 20.5B `PLE` 词表保持 FP16 主机内存卸载）。
- `patches/`
  - `sitecustomize.py` / `register_qwen4_310p.py`：对 `multiprocessing.spawn` 安全的 `sys.meta_path` 延迟补丁加载器（含 GDN 连续状态分配、QSA 多视图块清零、Triton 桩替换）。
  - `shm_hccl_v034_patch.py`：适配 `v0.34.0rc1` `NPUCommunicator` 的共享内存 `libshm_hccl_v4.so` 通信补丁。
  - `hc_310p.py`：4 分支超连接（Hyper-Connection）算子组，采用硬件 `torch_npu.npu_rms_norm`（预缓存 `1 + weight`）与编译期自定义算子透传。
  - `ple_310p.py`：第 1 层 20.5B 3-gram 主机异步查表（`aclrtLaunchHostFunc` 固定内存 + 纯 NumPy `np.take` `0.021 ms` 零拷贝提取，规避后台回调线程 `InferenceMode` TLS 异常）及一维 DMA `index_select` 短卷积。
  - `qsa_310p.py`：Qwen 稀疏注意力（QSA）与压缩块索引器，含 **单遍 8,192 压缩块快速选块** 与 **全路径一维 `as_strided + index_select/index_copy_` MTE 硬件 DMA**（10 层总耗时从 `51.8 ms/step` 降至 **`13.7 ms/step`**，MTP 验证从 `61.8 ms/step` 降至 **`19.9 ms/step`**，逐位零误差）。
  - `qwen4_frontend_310p.py`：`Qwen4Tokenizer`（248K `tiktoken` + 944 个不完整 UTF-8 字节词元缓冲解码）、`Qwen4Renderer`（`TokenizerPool` 参数透传修复）及支持 `<function=...>` / `<invoke name=...>` / 裸 `<function_call>` 的流式与非流式工具调用解析器。
  - `mtp_qwen4_310p.py`：310P3 原生 `MTP`（`AscendQwen4ExpMTP`）全套补丁，打通目标模型、草稿 `prefill` 与草稿 `per-step decode` 三阶段 `ACLGraph` 重放。
- `csrc/`
  - `hc_ascendc_310p.cpp` / `build_hc_310p.sh`：针对 310P3（`dav-m200`，256 KB 片上 UB）编写的 `Hyper-Connection` 片上 UB 融合 Ascend C++ 核函数源码与 `bisheng` 直编 `.so` 脚本（待在家上机编译接入测速）。
- `scripts/`
  - `run_qwen4_35b_a3b_310p.sh`：`ljsan2:8004` 标准启动脚本（支持 `ENFORCE_EAGER=1`、`ENFORCE_EAGER=0`、`ENABLE_MTP=1 NUM_SPEC=2/3`）。
  - `run_qwen4_mtp_ljsan1.sh`：`ljsan1:8005` 独立端口 `MTP` 实验启动脚本。
  - `smoke_test_qwen4.py`：8 项端到端快速冒烟验收（基础对话、`thinking=False`、流式 TPS、普通与中文生僻字/Emoji 流式及非流式工具调用、3.3K QSA 大海捞针）。
- `tests/`
  - `test_hc_ple_310p.py` / `test_qsa_310p.py`：HC/PLE 与 QSA 单算子真卡精度（`cos >= 0.99999`）+ `NPUGraph` 微基准。
  - `audit_tokenizer_utf8_310p.py`：离线全词表 944 个拆分字节词元 UTF-8 流式边界严苛审计。
  - `verify_qwen4_quality_and_encoding.py`、`slice1_determinism_multiturn.py`、`slice2_longctx_and_longgen.py`、`slice4_math_code_tools_bench.py`、`bench_mtp_ljsan1.py`：多轮状态、8.2K 长上下文、2,300 词连续长生成、精确数学、Python 代码 `exec`、工具调用与多模态视觉全套质检套件。

## 集群节点上已就绪的产物

- 镜像：`quay.io/ascend/vllm-ascend:v0.34.0rc1-310p`（`ljsan2` 与 `ljsan1` 均已拉取）
- 转换后权重：`/home/models/Qwen4-35B-A3B-w8a8`（`80.89 GB`，33 分片，`ljsan2` 与 `ljsan1` 均已就绪；每卡显存占用约 `16.0 GiB / 21.5 GiB`，主机内存占用约 `76~80 GiB / 250 GiB`）
- 共享内存通信库：`/home/models/shm_hccl/libshm_hccl_v4.so`
- 补丁挂载路径：`/home/models/qwen4_work/`

## 快速启动与验证命令

同步本地最新 `qwen4/` 到 `ljsan2:/home/models/qwen4_work/`（禁传 macOS `._*` 文件）：

```bash
COPYFILE_DISABLE=1 tar -C qwen4 -czf - csrc infra patches scripts tests README.md | \
  ssh ljsan 'ssh -p 9221 hw@192.168.1.14 "mkdir -p /home/models/qwen4_work && tar -C /home/models/qwen4_work -xzf -"'
```

在 `ljsan2:8004` 启动 `FULL_DECODE_ONLY` ACLGraph + `MTP=2`（包含最新 `29657fc` 单步减 `38~42ms` 的 `qsa_310p.py`）：

```bash
# 换算子后建议先清理旧的 torch_compile 缓存以重新编译新图
ssh ljsan 'ssh -p 9221 hw@192.168.1.14 "rm -rf /home/models/.vllm_cache/torch_compile_cache && ENFORCE_EAGER=0 ENABLE_MTP=1 NUM_SPEC=2 PORT=8004 bash /home/models/qwen4_work/scripts/run_qwen4_35b_a3b_310p.sh"'

# 跑 8 项冒烟与 MTP 综合测速验收
ssh ljsan 'ssh -p 9221 hw@192.168.1.14 "python3 /home/models/qwen4_work/scripts/smoke_test_qwen4.py --base-url http://127.0.0.1:8004 && python3 /home/models/qwen4_work/tests/bench_mtp_ljsan1.py --base-url http://127.0.0.1:8004/v1"'
```

## 已验证性能与质量基线

| 阶段 | 模式 | 单路 `B=1` 速度 | 并发总吞吐 | 质量与编码结论 |
|---|---|---|---|---|
| Stage 1 | `ENFORCE_EAGER=1` (`MTP=0`) | `1.46 tok/s` | `6.0 tok/s` (`B=4`) | 6/6 冒烟通过，3.3K 捞针准确 |
| Stage 2 (初版) | `FULL_DECODE_ONLY` ACLGraph | `5.25 tok/s` | `21~31.5 tok/s` | 4 大切片零 `\ufffd`、8.2K 捞针 8/8、2300 词零复读 |
| Stage 2 (首轮融合) | ACLGraph + HC/PLE/QSA 融合 | `7.18~7.3 tok/s` | `22.2 tok/s` (`B=4`) / `39.6 tok/s` (`B=9`) | **8/8 冒烟 + 17/17 切片 4 + 维度 A/C/G 全绿** |
| Stage 3 (MTP 初测) | ACLGraph + `MTP=2 / MTP=3`（合入 `29657fc` 前） | `11.1~14.1 tok/s` | `28.5~34.3 tok/s` (`B=4`) | 接受均长 `2.37~3.07`，流式/非流式工具调用与代码实跑全过 |
| **待重启实测** | **合入 `qsa_310p` `29657fc`（QSA 3.8x 提速，单步减 `38~42ms`）** | **预计显著跃升** | **预计显著跃升** | `test_qsa_310p.py` 8/8 真卡逐位 `0.0` 误差已验过 |

## 已排雷的昇腾 310P3 关键陷阱

1. **连续子切片 `.copy_()` 32 字节向上取整越界覆写**：`torch_npu` 对 `byte_len % 32 != 0` 的连续子切片执行 `aclrtMemcpyAsync` 时会向上取整到 32B，静默踩坏切片末尾最多 31 字节相邻显存；窄切片统一改用 32B 对齐缓冲或 `index_copy_` / `index_put_`。
2. **GDN 算子忽略 `as_strided` 共享缓存池 `stride(0)`**：`npu_causal_conv1d_310` 与 `npu_recurrent_gated_delta_rule_310` 在混合 `r1/r2` 非连续视图上忽略第 0 维步长导致第 2 步起吐乱码；在 `register_qwen4_310p.py` 中为 30 层 GDN 分配独立连续状态张量（约 `1.74 GiB`）彻底根治。
3. **`aclrtLaunchHostFunc` 后台 C++ 回调线程无 `InferenceMode` TLS**：捕获期创建的固定内存张量带 `inference` 标记，重放回调线程原地 `.copy_()` 会抛异常；改在 `torch.inference_mode(False)` 下分配缓冲并用纯 NumPy `np.take(..., out=...)` 直写内存视图（`21 µs`）。
4. **二维花式索引 `tensor[a, b]` 退化 `aclnnIndex`（AICPU）**：310P3 上多维张量索引比一维 `as_strided + index_select(0, flat_idx)`（走 AI Core MTE 硬件 DMA `GatherV2`）慢近一个数量级；已在 `qsa_310p.py`（`29657fc`）和 `ple_310p.py`（`9b4db09`）中全面替换。

## 在家继续推进的下一步（Next Steps）

1. **立即重启兑现 `29657fc` + `9b4db09` + `5bc8282` 组合收益**：把当前 `qwen4/` 同步到 `ljsan2:/home/models/qwen4_work/`，清掉 `/home/models/.vllm_cache/torch_compile_cache` 后以 `ENABLE_MTP=1 NUM_SPEC=2`（及 `NUM_SPEC=3`）重启 `ljsan2:8004`，实测减去 `~40 ms/step` QSA 耗时后的全新单路与并发 TPS。
2. **编译并接入 `qwen4/csrc/hc_ascendc_310p.cpp`（`dav-m200` 片上 UB 融合 C++ 核）**：在 `v0.34.0rc1-310p` 容器内执行 `bash /home/models/qwen4_work/csrc/build_hc_310p.sh` 生成 `libhc_ascendc_310p.so`，用 `test_hc_ple_310p.py` 对拍 `cos >= 0.99999` 与 `NPUGraph` 100 次重放后挂入 `hc_310p.py`，将每步 80 次超连接的多轮显存读写压成单核片上 `256 KB` UB 一次直通。
3. **`QSA` 投机验证跨词元共享 Gather 与 Ascend C++ 融合**：`MTP=2/3` 验证阶段同一请求的 `q_len=3..4` 个词元共享同一份分页索引表与前序 KV，可在 `qsa_310p.py`（或 `qwen4/csrc/` C++ 算子）中按请求只做一次 `8,192` 压缩块索引读取并共享 KV 块，把 `MTP` 验证开销再砍一半。
