# SPDX-License-Identifier: Apache-2.0
"""Slice 2 Verifier: Long-Context 3.5K/7K Multi-Needle QSA & 1,800-Token Boundary Generation.

Targets live Qwen4-35B-A3B-w8a8 server on ljsan2 (default http://127.0.0.1:8004/v1).
Tests:
  - Test 2A-3.5K: 4-needle Chinese+alphanumeric retrieval at 10%/40%/70%/95% depth (~3.5K prompt tokens)
                  + coherent 200-word Chinese summary.
  - Test 2A-7K:   4-needle Chinese+alphanumeric retrieval at 10%/40%/70%/95% depth (~7.0K prompt tokens)
                  + coherent 200-word Chinese summary.
  - Test 2B-Greedy:  1,800+ token continuous generation (temp=0, top_p=1.0, top_k=-1) crossing 128/512/2048.
  - Test 2B-Sampled: 1,800+ token continuous generation (temp=0.6, top_p=0.95) crossing 128/512/2048.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import math
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any

FORBIDDEN_MARKERS = (
    "\ufffd",
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<think>",
    "</think>",
    "<|tool_call|>",
)

# Diverse Chinese technical paragraphs so QSA compressed-block indexer operates
# over realistic non-repetitive semantic content rather than identical filler.
_TECH_TOPICS = [
    (
        "分布式推理引擎的调度架构",
        "在现代大语言模型在线服务系统中，持续批处理（Continuous Batching）与分块预填充（Chunked Prefill）"
        "共同决定了系统的吞吐与尾延迟边界。调度器需要在每个解码步动态权衡新到达长提示词的计算密集型预填充"
        "与既有活跃请求的访存密集型自回归解码。当混合批次中同时存在数千词元长度的上下文与单步解码请求时，"
        "合理设置单步最大批次词元上限能够避免首字延迟出现尖峰抖动。此外，显存块管理器通过虚拟页表将逻辑序列"
        "映射到离散物理显存块，使得不同长度的请求可以在零外部碎片的前提下共享统一显存池。",
    ),
    (
        "稀疏注意力与分层索引压缩机制",
        "面对数万乃至数十万长度的长文本上下文，标准稠密自注意力的键值缓存读取带宽会迅速成为硬件瓶颈。"
        "分组压缩稀疏注意力通过引入轻量级多查询索引器，在推理前向中将连续四个词元的原始索引键求平均后归一化，"
        "并沿用分组首词元的旋转位置编码生成压缩键表。检索阶段仅需对压缩块计算激活求和得分并选取最高分的前五百一十二个"
        "完整分组，再拼接末尾尚未凑满四词元的残余尾部词元，即可将主注意力每步实际访问的上下文预算稳定控制在两千零四十八词元以内。",
    ),
    (
        "混合专家路由与低比特量化部署",
        "稀疏激活的混合专家网络在保持数百亿总参数容量的同时，将每个词元的实际前向激活参数压缩至数十亿量级。"
        "在面向推理加速卡部署时，将路由专家的前馈投影矩阵离线量化为按输出通道对称的八比特整型权重，并配合逐词元动态激活量化，"
        "可将模型权重显存占用削减近一半，同时保持余弦相似度在零点九九九八以上。而对于门控投影、归一化层与注意力投影等敏感算子，"
        "保留半精度浮点表示并在归约阶段提升至单精度累加，能够有效杜绝半精度动态范围不足引发的数值溢出或精度漂移。",
    ),
    (
        "主机内存卸载与多阶词元嵌入查表",
        "超大规模词元级邻域嵌入表往往包含两百亿以上的参数，远超单机加速卡的高带宽显存容量。"
        "利用主机端数百吉字节的动态随机存取内存存放半精度嵌入分片，并按词元三元组哈希在多卡间以共享只读页映射方式复用同一份物理内存，"
        "既避免了多进程四倍内存冗余，又仅需在每步计算时将当前批次命中的数千行极小向量通过异步主机到设备通道拷贝至加速卡。"
        "配合轻量级短卷积门控融合路径，系统能够在几乎不增加显存压力的情况下显著增强长尾知识与专业术语的表达精度。",
    ),
    (
        "多卡张量并行通信与共享内存集合原语",
        "在部分未开启点对点直连的服务器主板上，依赖设备间直接总线的传统集合通信原语往往会退化为低效的跨根节点转发路径。"
        "通过在主机共享内存区域建立无锁环形缓冲区与分阶段归约流水线，多张加速卡可以利用高带宽系统总线完成规约求和与全收集操作。"
        "为确保半精度累加过程中不丢失有效尾数，归约阶段在主机侧统一转换为单精度浮点累加后再写回半精度结果，"
        "并关闭可能破坏计算流时序一致性的激进异步预取，从而兼顾通信吞吐与数值确定性。",
    ),
    (
        "计算图捕获与静态形状内存对齐约束",
        "在自回归解码阶段，模型每步仅处理少量词元，宿主机侧逐算子下发开销极易掩盖加速卡的实际算力。"
        "引入解码专用计算图捕获机制后，运行时为预设的若干固定批次规模预先录制完整算子依赖图，并在后续推理中通过原地更新输入张量"
        "直接重放整张计算图，从而将每步调度延迟从数十毫秒压低至数毫秒级别。在录制阶段必须严禁任何隐式设备到主机同步标量读取，"
        "同时需留意部分硬件拷贝引擎对三十二字节内存边界的对齐要求，避免对非对齐连续切片执行原地拷贝而污染邻近缓冲区。",
    ),
    (
        "线性门控状态空间与短卷积缓存管理",
        "混合注意力架构将大多数常规层替换为线性复杂度的门控增量规则层，仅每隔四层保留一层全注意力层负责全局精确信息汇聚。"
        "每个门控线性层在解码时只需维护固定大小的递归状态矩阵与短窗口一维卷积状态，其显存占用与序列长度无关。"
        "在多请求并发与槽位回收场景中，必须保证非连续步长视图不会误导底层内核越界覆写相邻请求的状态切片，"
        "为每个线性状态分配独立连续缓冲区并在请求初始化时清零，能够从根本上消除多轮对话与并发请求间的状态串扰。",
    ),
    (
        "流式增量解码与多字节字符边界保护",
        "面向中文、生僻汉字以及复合表情符号的在线流式输出对分词器与增量反分词器提出了严苛要求。"
        "由于字节级字节对编码词表中的部分词元仅包含多字节编码序列的前缀或中间字节，若服务端在收到单个词元后直接强行解码输出，"
        "便会在流式分片边界产生不可逆的替换占位符。可靠的增量解码状态机必须暂存尚未凑齐完整码点的残余字节缓冲，"
        "直至后续词元补全合法字节序列后再一次性刷出，并在达到最大生成长度截断时安静丢弃不完整尾部而非输出乱码。",
    ),
    (
        "超连接多分支残差混合与数值稳定性",
        "多流超连接架构通过将隐藏状态扩展为四路并行残差流，并利用低秩投影动态生成分支混合权重与注入门控，"
        "在不显著增加主干投影计算量的前提下大幅拓宽了深层网络的信息通路。在半精度推理设备上执行分支归一化与门控混合时，"
        "必须将均方根方差归约、逻辑斯蒂激活以及四路加权求和全部置于单精度浮点下完成，最后再回写为半精度输出，"
        "以此保证即便在高幅值激活脉冲下依然不会出现非数或无穷大异常。",
    ),
    (
        "端到端质量评估与长序列退化检测",
        "衡量大语言模型推理部署是否真正可用，绝不能仅凭吞吐指标一叶障目，而必须建立涵盖编码完整性、数学逻辑准确性、"
        "代码可执行性、工具调用格式严格性以及超长生成防退化的多维验证体系。通过对滑动窗口内的六元组重复率、"
        "尾部字符信息熵以及多深度大海捞针检索召回率进行自动化断言，能够在上线前精准暴露量化误差累积、状态缓存污染或计算图重放偏差等隐蔽缺陷。",
    ),
]


def _build_needle_document(
    target_chars: int,
    needles: list[tuple[float, str, str]],
    doc_title: str,
) -> str:
    """Build a diverse Chinese technical document of ~target_chars with 4 embedded needles."""
    paragraphs: list[str] = []
    cur_chars = 0
    section_id = 1
    while cur_chars < target_chars:
        topic, body = _TECH_TOPICS[(section_id - 1) % len(_TECH_TOPICS)]
        # Add unique section metadata so blocks differ semantically across depth
        para = (
            f"### 第{section_id}节：{topic}（实验批次 B-{section_id:03d}，模块编号 M{(section_id * 17) % 97:02d}）\n"
            f"在{doc_title}的第{section_id}阶段工程评测中，团队针对节点集群第{(section_id % 8) + 1}号机柜进行了详尽剖析。"
            f"{body}"
            f"根据第{section_id}轮基准记录，该子系统在窗口大小 {64 * ((section_id % 7) + 1)} 与并发度 {(section_id % 12) + 1} 条件下"
            f"表现稳定，关键监控指标偏差低于 0.{10 + (section_id % 89)}%，为后续大规模部署提供了可靠依据。\n\n"
        )
        paragraphs.append(para)
        cur_chars += len(para)
        section_id += 1

    # Insert each needle at its target relative paragraph index
    n_paras = len(paragraphs)
    for depth, label, code in sorted(needles, key=lambda x: x[0], reverse=True):
        idx = min(max(int(round(depth * n_paras)), 1), n_paras - 1)
        needle_para = (
            f"【机密校验记录 - {label}】本技术文档在深度 {int(depth * 100)}% 处登记的"
            f"{label}核心口令为：{code} 。请务必精确记录该口令字符，不得遗漏或修改。\n\n"
        )
        paragraphs.insert(idx, needle_para)

    return "".join(paragraphs)


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = collections.Counter(text)
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _cjk_ratio(text: str) -> float:
    if not text:
        return 0.0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return cjk / len(text)


def _ngram_repeat_rate(text: str, n: int = 6) -> float:
    # Strip whitespace so indentation doesn't inflate repetition artificially
    clean = re.sub(r"\s+", "", text)
    if len(clean) < n + 1:
        return 0.0
    total = len(clean) - n + 1
    grams = [clean[i : i + n] for i in range(total)]
    unique = len(set(grams))
    return 1.0 - (unique / total)


def _max_sliding_window_repeat_rate(text: str, window: int = 300, step: int = 100, n: int = 6) -> float:
    clean = re.sub(r"\s+", "", text)
    if len(clean) <= window:
        return _ngram_repeat_rate(clean, n=n)
    worst = 0.0
    for start in range(0, len(clean) - window + 1, step):
        worst = max(worst, _ngram_repeat_rate(clean[start : start + window], n=n))
    worst = max(worst, _ngram_repeat_rate(clean[-window:], n=n))
    return worst


def _max_consecutive_repeat_pattern(text: str) -> tuple[int, str]:
    """Detect degenerate trailing/local repeat loops like '┘──┘──┘──'."""
    worst_reps = 1
    worst_pat = ""
    for pat_len in range(1, 9):
        i = 0
        n = len(text)
        while i + pat_len <= n:
            pat = text[i : i + pat_len]
            if pat.strip() == "":
                i += 1
                continue
            reps = 1
            while i + (reps + 1) * pat_len <= n and text[i + reps * pat_len : i + (reps + 1) * pat_len] == pat:
                reps += 1
            if reps > worst_reps:
                worst_reps = reps
                worst_pat = pat
            i += reps * pat_len if reps > 1 else 1
    return worst_reps, worst_pat


def _check_encoding_clean(text: str, reasoning: str = "") -> list[str]:
    issues: list[str] = []
    combined = text + reasoning
    try:
        combined.encode("utf-8").decode("utf-8")
    except UnicodeError as e:
        issues.append(f"utf8_error:{e}")
    for marker in FORBIDDEN_MARKERS:
        if marker in combined:
            issues.append(f"forbidden_marker:{marker!r}")
    ctrl = [ch for ch in combined if ord(ch) < 32 and ch not in ("\n", "\r", "\t")]
    if ctrl:
        issues.append(f"control_chars:{len(ctrl)}")
    return issues


def _get_model_id(base_url: str) -> str:
    url = base_url.rstrip("/") + "/models"
    with urllib.request.urlopen(url, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    models = data.get("data", [])
    if not models:
        raise RuntimeError(f"No models returned from {url}")
    return str(models[0]["id"])


def _stream_chat(
    base_url: str,
    model_id: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int | None = None,
    enable_thinking: bool = False,
    timeout: int = 600,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if top_k is not None:
        payload["top_k"] = top_k

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    chunk_count = 0
    finish_reason: str | None = None
    usage: dict[str, Any] = {}

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="strict").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            if choice.get("finish_reason") is not None:
                finish_reason = choice["finish_reason"]
            delta = choice.get("delta") or {}
            c = delta.get("content")
            r = delta.get("reasoning_content") or delta.get("reasoning")
            if c:
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
                content_parts.append(c)
                chunk_count += 1
            if r:
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
                reasoning_parts.append(r)
                chunk_count += 1

    t1 = time.perf_counter()
    total_s = t1 - t0
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else total_s
    decode_s = max(t1 - (first_tok_t or t0), 1e-6)
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    completion_tokens = int(usage.get("completion_tokens", chunk_count))
    prefill_tps = (prompt_tokens / ttft_s) if (prompt_tokens > 0 and ttft_s > 0) else 0.0
    decode_tps = ((completion_tokens - 1) / decode_s) if completion_tokens > 1 else (completion_tokens / decode_s)

    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_s": round(ttft_s, 3),
        "total_s": round(total_s, 3),
        "prefill_tps": round(prefill_tps, 2),
        "decode_tps": round(decode_tps, 2),
    }


def run_test_2a_needle(
    base_url: str,
    model_id: str,
    name: str,
    target_chars: int,
    min_prompt_tokens: int,
    needles: list[tuple[float, str, str]],
    doc_title: str,
) -> dict[str, Any]:
    doc = _build_needle_document(target_chars, needles, doc_title)
    prompt = (
        f"下面是一份长篇中文技术报告（{doc_title}），文中不同深度位置埋入了 4 条【机密校验记录】。\n"
        f"请完成以下两项任务：\n"
        f"1. 按出现顺序列出全部 4 个核心口令（逐字精确抄录，不要遗漏或改写）；\n"
        f"2. 用约 200 字流畅的中文总结该报告涵盖的核心系统架构与关键技术要点。\n\n"
        f"=== 技术报告正文开始 ===\n{doc}=== 技术报告正文结束 ===\n\n"
        f"请直接作答："
    )
    res = _stream_chat(
        base_url,
        model_id,
        [{"role": "user", "content": prompt}],
        max_tokens=512,
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        enable_thinking=False,
    )
    content = res["content"]
    enc_issues = _check_encoding_clean(content, res["reasoning"])
    found = [code for _, _, code in needles if code in content]
    missing = [code for _, _, code in needles if code not in content]
    rep6 = _ngram_repeat_rate(content, n=6)
    cjk_r = _cjk_ratio(content)
    tail_ent = _shannon_entropy(content[-200:])

    failures: list[str] = list(enc_issues)
    if res["prompt_tokens"] < min_prompt_tokens:
        failures.append(f"prompt_tokens_too_small:{res['prompt_tokens']}<{min_prompt_tokens}")
    if missing:
        failures.append(f"missing_needles:{missing}")
    if len(content) < 150:
        failures.append(f"summary_too_short:{len(content)}")
    if cjk_r < 0.35:
        failures.append(f"low_cjk_ratio:{cjk_r:.3f}")
    if rep6 >= 0.12:
        failures.append(f"high_6gram_repeat:{rep6:.4f}")

    passed = len(failures) == 0
    return {
        "name": name,
        "passed": passed,
        "failures": failures,
        "prompt_tokens": res["prompt_tokens"],
        "completion_tokens": res["completion_tokens"],
        "ttft_s": res["ttft_s"],
        "total_s": res["total_s"],
        "prefill_tps": res["prefill_tps"],
        "decode_tps": res["decode_tps"],
        "needles_found": f"{len(found)}/{len(needles)}",
        "missing_needles": missing,
        "content_chars": len(content),
        "cjk_ratio": round(cjk_r, 3),
        "repeat_6gram": round(rep6, 4),
        "tail_entropy": round(tail_ent, 3),
        "finish_reason": res["finish_reason"],
        "preview_head": content[:160].replace("\n", " "),
        "preview_tail": content[-160:].replace("\n", " "),
    }


def run_test_2b_longgen(
    base_url: str,
    model_id: str,
    name: str,
    prompt: str,
    *,
    temperature: float,
    top_p: float,
    top_k: int | None,
    max_tokens: int = 2300,
    min_completion_tokens: int = 1800,
) -> dict[str, Any]:
    res = _stream_chat(
        base_url,
        model_id,
        [{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        enable_thinking=False,
    )
    content = res["content"]
    enc_issues = _check_encoding_clean(content, res["reasoning"])
    full_rep6 = _ngram_repeat_rate(content, n=6)
    win_rep6 = _max_sliding_window_repeat_rate(content, window=300, step=100, n=6)
    tail = content[-300:]
    tail_ent = _shannon_entropy(tail)
    tail_cjk = _cjk_ratio(tail)
    tail_uniq_ratio = len(set(tail)) / max(len(tail), 1)
    tail_max_reps, tail_rep_pat = _max_consecutive_repeat_pattern(tail)

    failures: list[str] = list(enc_issues)
    if res["completion_tokens"] < min_completion_tokens:
        failures.append(f"completion_tokens_short:{res['completion_tokens']}<{min_completion_tokens}")
    if full_rep6 >= 0.12:
        failures.append(f"full_6gram_repeat_high:{full_rep6:.4f}")
    if win_rep6 >= 0.12:
        failures.append(f"sliding_6gram_repeat_high:{win_rep6:.4f}")
    if tail_ent < 3.2:
        failures.append(f"low_tail_entropy:{tail_ent:.3f}")
    if tail_cjk < 0.35:
        failures.append(f"low_tail_cjk:{tail_cjk:.3f}")
    if tail_max_reps > 8:
        failures.append(f"tail_repeat_loop:{tail_max_reps}x{tail_rep_pat!r}")

    passed = len(failures) == 0
    return {
        "name": name,
        "passed": passed,
        "failures": failures,
        "prompt_tokens": res["prompt_tokens"],
        "completion_tokens": res["completion_tokens"],
        "ttft_s": res["ttft_s"],
        "total_s": res["total_s"],
        "prefill_tps": res["prefill_tps"],
        "decode_tps": res["decode_tps"],
        "content_chars": len(content),
        "full_repeat_6gram": round(full_rep6, 4),
        "max_window_repeat_6gram": round(win_rep6, 4),
        "tail_entropy": round(tail_ent, 3),
        "tail_cjk_ratio": round(tail_cjk, 3),
        "tail_unique_ratio": round(tail_uniq_ratio, 3),
        "tail_max_consec_repeat": f"{tail_max_reps}x{tail_rep_pat!r}",
        "finish_reason": res["finish_reason"],
        "tail_300_preview": tail.replace("\n", " "),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Slice 2: QSA Long-Context & 1800+ Token Boundary Verifier")
    parser.add_argument("--base-url", default="http://127.0.0.1:8004/v1")
    parser.add_argument("--report", default="/tmp/qa_slice2_report.json")
    parser.add_argument("--mode", default="aclgraph")
    args = parser.parse_args()

    model_id = _get_model_id(args.base_url)
    print(f"[Slice2] mode={args.mode} base_url={args.base_url} model={model_id}", flush=True)

    results: list[dict[str, Any]] = []
    t_suite = time.perf_counter()

    # --- Test 2A: 3.5K & 7K 4-Needle QSA Sparse Retrieval (sequential for clean prefill TPS) ---
    needles_35k = [
        (0.10, "一号锚点", "青鸾-7391-甲"),
        (0.40, "二号锚点", "玄武-4826-乙"),
        (0.70, "三号锚点", "白虎-9154-丙"),
        (0.95, "四号锚点", "朱雀-2608-丁"),
    ]
    needles_7k = [
        (0.10, "北斗一枢", "天枢-3184-ALPHA"),
        (0.40, "北斗二衡", "玉衡-6529-BETA"),
        (0.70, "北斗三阳", "开阳-8472-GAMMA"),
        (0.95, "北斗四光", "摇光-1905-DELTA"),
    ]

    # ~1.7-1.9 Chinese chars per token on Qwen4 tiktoken -> 6200 chars ~= 3.5K tok, 12600 chars ~= 7.0K tok
    print("[Slice2] Running Test 2A-3.5K (4-needle QSA sparse retrieval)...", flush=True)
    r_35k = run_test_2a_needle(
        args.base_url, model_id, "test_2a_qsa_needle_3.5k", 6200, 3000, needles_35k, "异构智算集群推理系统工程白皮书"
    )
    results.append(r_35k)
    print(
        f"  -> [{'PASS' if r_35k['passed'] else 'FAIL'}] prompt_tok={r_35k['prompt_tokens']} "
        f"out_tok={r_35k['completion_tokens']} needles={r_35k['needles_found']} "
        f"prefill={r_35k['prefill_tps']} tok/s decode={r_35k['decode_tps']} tok/s "
        f"rep6={r_35k['repeat_6gram']} failures={r_35k['failures']}",
        flush=True,
    )

    print("[Slice2] Running Test 2A-7K (4-needle QSA sparse retrieval)...", flush=True)
    r_7k = run_test_2a_needle(
        args.base_url, model_id, "test_2a_qsa_needle_7k", 12600, 6000, needles_7k, "超长上下文稀疏注意力与混合专家系统架构年报"
    )
    results.append(r_7k)
    print(
        f"  -> [{'PASS' if r_7k['passed'] else 'FAIL'}] prompt_tok={r_7k['prompt_tokens']} "
        f"out_tok={r_7k['completion_tokens']} needles={r_7k['needles_found']} "
        f"prefill={r_7k['prefill_tps']} tok/s decode={r_7k['decode_tps']} tok/s "
        f"rep6={r_7k['repeat_6gram']} failures={r_7k['failures']}",
        flush=True,
    )

    # --- Test 2B: 1,800+ Token Continuous Generation (Greedy & Sampled in parallel!) ---
    prompt_greedy = (
        "请撰写一份极为详尽的中文工程设计手册，题目为《面向万卡集群的分布式事务存储与大语言模型推理协同架构设计》。\n"
        "严格要求：\n"
        "1. 必须完整包含十个编号章节（第一章至第十章），涵盖：总体拓扑与物理网络、共识协议与元数据分片、"
        "多级缓存与冷热数据迁移、显存池化与分页键值缓存管理、稀疏检索索引算法、低比特量化误差控制、"
        "计算图静态编排与流水线并行、故障检测与秒级主备切换、多租户隔离与服务质量保障、线上压测与演进路线。\n"
        "2. 每一章必须写满 350 到 450 个汉字，内容充实、逻辑递进、术语准确、每章观点与案例互不重复，"
        "严禁省略、严禁使用“略”或“同上”，总字数请务必超过 3600 个汉字。\n"
        "请直接从第一章开始撰写正文："
    )
    prompt_sampled = (
        "请用流畅优美的中文撰写一篇十章长篇硬科幻科普随笔，题目为《穿越柯伊伯带：深空激光通信与星际自治计算网》。\n"
        "严格要求：\n"
        "1. 必须包含十个独立编号章节（第一回至第十回），依次讲述：木星引力弹弓与星载能源、"
        "深空激光链路瞄准与多普勒补偿、光子计数接收机与前向纠错编码、抗辐射宇航级芯片容错设计、"
        "延迟容忍网络路由协议、星上自主异常诊断与推理、奥尔特云中继站布设、冰封小行星原位制造、"
        "跨越光时尺度的时钟同步、以及百年任务周期的软件在线热更新。\n"
        "2. 每一章必须写满 350 到 450 个汉字，包含具体的物理原理、工程权衡与生动场景描写，严禁重复段落或提前收尾，"
        "总字数请务必超过 3600 个汉字。\n"
        "请直接从第一回开始撰写正文："
    )

    print("[Slice2] Running Test 2B (Greedy + Sampled 1800+ tok generations in parallel)...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f_greedy = pool.submit(
            run_test_2b_longgen,
            args.base_url,
            model_id,
            "test_2b_longgen_greedy_1800+",
            prompt_greedy,
            temperature=0.0,
            top_p=1.0,
            top_k=-1,
            max_tokens=2300,
            min_completion_tokens=1800,
        )
        f_sampled = pool.submit(
            run_test_2b_longgen,
            args.base_url,
            model_id,
            "test_2b_longgen_sampled_1800+",
            prompt_sampled,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            max_tokens=2300,
            min_completion_tokens=1800,
        )
        r_greedy = f_greedy.result()
        r_sampled = f_sampled.result()

    for r in (r_greedy, r_sampled):
        results.append(r)
        print(
            f"  -> [{'PASS' if r['passed'] else 'FAIL'}] {r['name']}: out_tok={r['completion_tokens']} "
            f"chars={r['content_chars']} decode={r['decode_tps']} tok/s "
            f"full_rep6={r['full_repeat_6gram']} win_rep6={r['max_window_repeat_6gram']} "
            f"tail_ent={r['tail_entropy']} tail_rep={r['tail_max_consec_repeat']} "
            f"failures={r['failures']}",
            flush=True,
        )

    total_elapsed = round(time.perf_counter() - t_suite, 2)
    all_passed = all(r["passed"] for r in results)
    report = {
        "slice": "slice2_longctx_and_longgen",
        "mode": args.mode,
        "base_url": args.base_url,
        "model": model_id,
        "all_passed": all_passed,
        "elapsed_s": total_elapsed,
        "results": results,
    }
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(
        f"[Slice2] DONE in {total_elapsed}s: {sum(r['passed'] for r in results)}/{len(results)} PASSED "
        f"(report saved to {args.report})",
        flush=True,
    )
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
