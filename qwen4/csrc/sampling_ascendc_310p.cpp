// SPDX-License-Identifier: Apache-2.0
// Native Ascend C (dav-m200 / Atlas 300I Pro 310P3) zero-D2H-sync kernels
// for TP-sharded non-greedy sampling, MTP Leviathan probabilistic rejection,
// and async MTP step-0 input preparation.
//
// Kernels:
//   1. sampling_topk_reject_310p_kernel
//      Regime 1 (bounded top_k <= 256, incl. Qwen4 prod temp=0.6/top_p=0.95/top_k=20):
//      K-way merges TP-gathered sorted top-k candidates in UB, applies exact
//      temperature -> min_p -> tie-inclusive top_k -> softmax -> top_p, and
//      executes Leviathan probabilistic rejection sampling on NPU using
//      rank-identical uniform draws H2D'd async from CPU. Writes (sampled,
//      num_sampled, num_rejected) AND packs rs._packed_dev directly on NPU.
//   2. sampling_gumbel_reject_310p_kernel
//      Regime 2B (plain temp > 0 distributed Gumbel-Max + topk(2) residual):
//      Combines TP-gathered [TP, M, 8] shard summaries, computes exact global Z
//      and p_target(draft_token) on NPU, executes Leviathan rejection, and
//      writes (sampled, num_sampled, num_rejected, _packed_dev) directly on NPU.
//   3. update_last_sampled_tokens_310p_kernel
//      Single-launch async NPU update of req_states.last_sampled_tokens for
//      deferred postprocess_sampled (PR #23211).
//   4. prepare_prefill_inputs_310p_kernel
//      Single-launch async NPU draft-prefill input builder for async MTP step 0
//      (PR #23211), zero 32B sub-slice copy spill.

#include "kernel_operator.h"

namespace {

constexpr uint32_t MAX_TP_SIZE = 8U;
constexpr uint32_t MAX_TOPK_CAND = 2048U;
constexpr uint32_t SCALAR_FLOATS = 8U;  // 32B aligned

template <typename T>
__aicore__ inline void FlushScalarRange(AscendC::GlobalTensor<T>& gm, uint32_t count) {
    if (count == 0U) return;
    constexpr uint32_t ELEMS_PER_LINE = 64U / static_cast<uint32_t>(sizeof(T));
    for (uint32_t i = 0U; i < count; i += ELEMS_PER_LINE) {
        AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::SINGLE_CACHE_LINE>(gm[i]);
    }
    AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::SINGLE_CACHE_LINE>(gm[count - 1U]);
}

__aicore__ inline int32_t FloatToTokenId(float v) {
    if (v <= 0.0f) return 0;
    return static_cast<int32_t>(v + 0.5f);
}

__aicore__ inline float ComputeScalarExpF32(
    float x,
    AscendC::LocalTensor<float>& scalarBuf) {
    if (x < -80.0f) return 0.0f;
    if (x > 80.0f) x = 80.0f;
    scalarBuf.SetValue(0, x);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
    AscendC::Exp(scalarBuf, scalarBuf, SCALAR_FLOATS);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    return scalarBuf.GetValue(0);
}

__aicore__ inline int32_t SampleDiscreteFromUB(
    const AscendC::LocalTensor<int32_t>& idsBuf,
    const AscendC::LocalTensor<float>& probsBuf,
    uint32_t count,
    int32_t skipIdx,
    float uSample) {
    if (count == 0U) return 0;
    if (count == 1U) return idsBuf.GetValue(0);

    float total = 0.0f;
    for (uint32_t i = 0U; i < count; ++i) {
        if (static_cast<int32_t>(i) == skipIdx) continue;
        total += probsBuf.GetValue(i);
    }
    if (!(total > 0.0f)) {
        return idsBuf.GetValue(0);
    }

    float target = uSample * total;
    float cdf = 0.0f;
    int32_t lastValid = idsBuf.GetValue(0);
    for (uint32_t i = 0U; i < count; ++i) {
        if (static_cast<int32_t>(i) == skipIdx) continue;
        int32_t tok = idsBuf.GetValue(i);
        lastValid = tok;
        cdf += probsBuf.GetValue(i);
        if (target < cdf) {
            return tok;
        }
    }
    return lastValid;
}

}  // namespace

// ---------------------------------------------------------------------------
// Kernel 1: Regime 1 Bounded Top-K Exact Merge + Filter + Leviathan Rejection
//
// intMeta layout (int32):
//   [0 .. numReqs]                         : cu_num_logits[numReqs + 1]
//   [numReqs + 1 .. 2*numReqs]             : top_k[numReqs]
//   [2*numReqs + 1 .. 3*numReqs]           : is_chunked_prefill[numReqs] (0/1)
//
// floatMeta layout (float32):
//   [0 .. numReqs - 1]                     : inv_temp[numReqs] (0.0 => greedy)
//   [numReqs .. 2*numReqs - 1]             : top_p[numReqs]
//   [2*numReqs .. 3*numReqs - 1]           : log_min_p[numReqs] (<-1e20 => off)
//   [3*numReqs .. 3*numReqs + U - 1]       : u_accept[numReqs * maxTokens]
//   [3*numReqs + U .. 3*numReqs + 2*U - 1] : u_sample[numReqs * maxTokens]
//   where U = numReqs * maxTokens, maxTokens = width.
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void sampling_topk_reject_310p_kernel(
    __gm__ uint8_t* gatheredPtr,
    __gm__ uint8_t* sampledInputsPtr,
    __gm__ uint8_t* intMetaPtr,
    __gm__ uint8_t* floatMetaPtr,
    __gm__ uint8_t* sampledOutPtr,
    __gm__ uint8_t* numSampledOutPtr,
    __gm__ uint8_t* numRejectedOutPtr,
    __gm__ uint8_t* packedDevOutPtr,
    uint32_t tpSize,
    uint32_t numRows,
    uint32_t kEff,
    uint32_t numReqs,
    uint32_t numSpecSteps,
    uint32_t hasSpec,
    uint32_t vocabSize) {
    if (AscendC::GetBlockIdx() != 0U) return;
    if (numReqs == 0U || tpSize == 0U || tpSize > MAX_TP_SIZE || kEff == 0U) return;

    const uint32_t width = (hasSpec != 0U) ? (numSpecSteps + 1U) : 1U;
    const uint32_t totalCand = tpSize * kEff;
    const uint32_t maxCand = (totalCand < MAX_TOPK_CAND) ? totalCand : MAX_TOPK_CAND;
    const uint32_t uTotal = numReqs * width;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scaledTBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> shiftedTBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> probsTBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> idsTBuf;
    pipe.InitBuffer(scaledTBuf, MAX_TOPK_CAND * sizeof(float));
    pipe.InitBuffer(shiftedTBuf, MAX_TOPK_CAND * sizeof(float));
    pipe.InitBuffer(probsTBuf, MAX_TOPK_CAND * sizeof(float));
    pipe.InitBuffer(idsTBuf, MAX_TOPK_CAND * sizeof(int32_t));

    AscendC::LocalTensor<float> scaledBuf = scaledTBuf.Get<float>();
    AscendC::LocalTensor<float> shiftedBuf = shiftedTBuf.Get<float>();
    AscendC::LocalTensor<float> probsBuf = probsTBuf.Get<float>();
    AscendC::LocalTensor<int32_t> idsBuf = idsTBuf.Get<int32_t>();

    AscendC::GlobalTensor<float> gatheredGm;
    AscendC::GlobalTensor<int32_t> sampledInputsGm;
    AscendC::GlobalTensor<int32_t> intMetaGm;
    AscendC::GlobalTensor<float> floatMetaGm;
    AscendC::GlobalTensor<int32_t> sampledOutGm;
    AscendC::GlobalTensor<int32_t> numSampledOutGm;
    AscendC::GlobalTensor<int32_t> numRejectedOutGm;
    AscendC::GlobalTensor<int32_t> packedDevGm;

    gatheredGm.SetGlobalBuffer((__gm__ float*)gatheredPtr,
                               static_cast<uint64_t>(tpSize) * numRows * kEff * 2U);
    if (hasSpec != 0U && sampledInputsPtr != nullptr) {
        sampledInputsGm.SetGlobalBuffer((__gm__ int32_t*)sampledInputsPtr, numRows);
    }
    intMetaGm.SetGlobalBuffer((__gm__ int32_t*)intMetaPtr, 3U * numReqs + 1U);
    floatMetaGm.SetGlobalBuffer((__gm__ float*)floatMetaPtr, 3U * numReqs + 2U * uTotal);
    sampledOutGm.SetGlobalBuffer((__gm__ int32_t*)sampledOutPtr,
                                 static_cast<uint64_t>(numReqs) * width);
    numSampledOutGm.SetGlobalBuffer((__gm__ int32_t*)numSampledOutPtr, numReqs);
    numRejectedOutGm.SetGlobalBuffer((__gm__ int32_t*)numRejectedOutPtr, numReqs);
    const bool writePacked = (packedDevOutPtr != nullptr);
    const uint32_t packedHead = numReqs * width;
    if (writePacked) {
        packedDevGm.SetGlobalBuffer((__gm__ int32_t*)packedDevOutPtr,
                                    packedHead + 2U * numReqs);
    }

    const uint32_t topKOff = numReqs + 1U;
    const uint32_t chunkedOff = 2U * numReqs + 1U;
    const uint32_t topPOff = numReqs;
    const uint32_t logMinPOff = 2U * numReqs;
    const uint32_t uAccBase = 3U * numReqs;
    const uint32_t uSampBase = 3U * numReqs + uTotal;

    for (uint32_t b = 0U; b < numReqs; ++b) {
        // Initialize output row to -1 (placeholder)
        for (uint32_t j = 0U; j < width; ++j) {
            sampledOutGm.SetValue(b * width + j, -1);
            if (writePacked) {
                packedDevGm.SetValue(b * width + j, -1);
            }
        }

        const int32_t startI = intMetaGm.GetValue(b);
        const int32_t endI = intMetaGm.GetValue(b + 1U);
        const int32_t isChunked = intMetaGm.GetValue(chunkedOff + b);
        if (endI <= startI || startI < 0) {
            numSampledOutGm.SetValue(b, 0);
            numRejectedOutGm.SetValue(b, 0);
            if (writePacked) {
                packedDevGm.SetValue(packedHead + b, 0);
                packedDevGm.SetValue(packedHead + numReqs + b, 0);
            }
            continue;
        }

        const uint32_t start = static_cast<uint32_t>(startI);
        const uint32_t end = static_cast<uint32_t>(endI);
        const uint32_t numLogitsB = end - start;
        const float invTemp = floatMetaGm.GetValue(b);
        const bool isGreedy = !(invTemp > 0.0f);
        const int32_t reqTopKI = intMetaGm.GetValue(topKOff + b);
        const bool hasTopK = (reqTopKI > 0) && (static_cast<uint32_t>(reqTopKI) < vocabSize);
        const uint32_t reqTopK = hasTopK ? static_cast<uint32_t>(reqTopKI) : vocabSize;
        const float reqTopP = floatMetaGm.GetValue(topPOff + b);
        const float reqLogMinP = floatMetaGm.GetValue(logMinPOff + b);
        const bool hasMinP = (reqLogMinP > -1e20f);

        uint32_t accepted = 0U;
        uint32_t loopEnd = (hasSpec != 0U) ? end : (start + 1U);
        if (loopEnd > numRows) loopEnd = numRows;

        int32_t fallbackFirstTok = 0;

        for (uint32_t row = start; row < loopEnd; ++row) {
            const bool isBonus = (hasSpec == 0U) || (row + 1U >= end);
            uint32_t pos = row - start;
            if (pos >= width) pos = width - 1U;
            const uint32_t uIdx = b * width + pos;

            // Initialize K-way merge heads from each TP shard (each shard is sorted desc).
            uint32_t rPtr[MAX_TP_SIZE];
            float rVal[MAX_TP_SIZE];
            int32_t rId[MAX_TP_SIZE];
            uint64_t rBase[MAX_TP_SIZE];

            for (uint32_t r = 0U; r < tpSize; ++r) {
                uint64_t base = (static_cast<uint64_t>(r) * numRows + row) * kEff * 2U;
                rBase[r] = base;
                rPtr[r] = 0U;
                rVal[r] = gatheredGm.GetValue(base);
                rId[r] = FloatToTokenId(gatheredGm.GetValue(base + 1U));
            }

            if (isGreedy) {
                uint32_t bestR = 0U;
                float bestV = rVal[0];
                for (uint32_t r = 1U; r < tpSize; ++r) {
                    if (rVal[r] > bestV) {
                        bestV = rVal[r];
                        bestR = r;
                    }
                }
                int32_t targetTok = rId[bestR];
                if (row == start) fallbackFirstTok = targetTok;

                if (hasSpec != 0U && accepted < numSpecSteps && !isBonus) {
                    int32_t draftTok = sampledInputsGm.GetValue(row + 1U);
                    if (draftTok == targetTok) {
                        sampledOutGm.SetValue(b * width + accepted, targetTok);
                        if (writePacked) packedDevGm.SetValue(b * width + accepted, targetTok);
                        accepted += 1U;
                        continue;
                    }
                }
                sampledOutGm.SetValue(b * width + accepted, targetTok);
                if (writePacked) packedDevGm.SetValue(b * width + accepted, targetTok);
                accepted += 1U;
                break;
            }

            // Random row: K-way merge with early exit after min_p + tie-inclusive top_k.
            uint32_t count = 0U;
            float maxScaled = 0.0f;
            float minPThresh = -1e30f;
            float kthScaled = -1e30f;

            for (uint32_t mIdx = 0U; mIdx < maxCand; ++mIdx) {
                uint32_t bestR = MAX_TP_SIZE;
                float bestV = -1e38f;
                for (uint32_t r = 0U; r < tpSize; ++r) {
                    if (rPtr[r] < kEff) {
                        if (bestR == MAX_TP_SIZE || rVal[r] > bestV) {
                            bestV = rVal[r];
                            bestR = r;
                        }
                    }
                }
                if (bestR == MAX_TP_SIZE) break;

                int32_t bestId = rId[bestR];
                rPtr[bestR] += 1U;
                if (rPtr[bestR] < kEff) {
                    uint64_t off = rBase[bestR] + static_cast<uint64_t>(rPtr[bestR]) * 2U;
                    rVal[bestR] = gatheredGm.GetValue(off);
                    rId[bestR] = FloatToTokenId(gatheredGm.GetValue(off + 1U));
                }

                float sc = bestV * invTemp;
                if (mIdx == 0U) {
                    maxScaled = sc;
                    if (hasMinP) {
                        minPThresh = maxScaled + reqLogMinP;
                    }
                } else {
                    if (hasMinP && sc < minPThresh) {
                        break;
                    }
                    if (hasTopK && mIdx >= reqTopK && sc < kthScaled) {
                        break;
                    }
                }

                scaledBuf.SetValue(mIdx, sc);
                idsBuf.SetValue(mIdx, bestId);
                if (hasTopK && (mIdx + 1U) == reqTopK) {
                    kthScaled = sc;
                }
                count = mIdx + 1U;
            }

            if (count == 0U) {
                count = 1U;
                idsBuf.SetValue(0, rId[0]);
                probsBuf.SetValue(0, 1.0f);
            } else {
                if (row == start) fallbackFirstTok = idsBuf.GetValue(0);

                // Vector Exp in UB on shifted logits (padded to multiple of 8).
                uint32_t countAligned = (count + 7U) & ~7U;
                for (uint32_t i = 0U; i < count; ++i) {
                    float d = scaledBuf.GetValue(i) - maxScaled;
                    if (d < -80.0f) d = -80.0f;
                    shiftedBuf.SetValue(i, d);
                }
                for (uint32_t i = count; i < countAligned; ++i) {
                    shiftedBuf.SetValue(i, -80.0f);
                }
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::Exp(probsBuf, shiftedBuf, countAligned);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

                float z = 0.0f;
                for (uint32_t i = 0U; i < count; ++i) {
                    z += probsBuf.GetValue(i);
                }
                if (z > 0.0f) {
                    float invZ = 1.0f / z;
                    for (uint32_t i = 0U; i < count; ++i) {
                        probsBuf.SetValue(i, probsBuf.GetValue(i) * invZ);
                    }
                } else {
                    float unif = 1.0f / static_cast<float>(static_cast<int32_t>(count));
                    for (uint32_t i = 0U; i < count; ++i) {
                        probsBuf.SetValue(i, unif);
                    }
                }

                // Exact top_p filter matching apply_top_k_top_p_pytorch (ascending cumsum <= 1 - top_p).
                if (reqTopP < 1.0f - 1e-6f && count > 1U) {
                    float thresh = 1.0f - reqTopP;
                    float cumAsc = 0.0f;
                    uint32_t keepCount = count;
                    for (uint32_t rev = count - 1U; rev >= 1U; --rev) {
                        cumAsc += probsBuf.GetValue(rev);
                        if (cumAsc <= thresh) {
                            keepCount = rev;
                        } else {
                            break;
                        }
                    }
                    if (keepCount < count) {
                        count = keepCount;
                        float ps = 0.0f;
                        for (uint32_t i = 0U; i < count; ++i) {
                            ps += probsBuf.GetValue(i);
                        }
                        if (ps > 0.0f) {
                            float invPs = 1.0f / ps;
                            for (uint32_t i = 0U; i < count; ++i) {
                                probsBuf.SetValue(i, probsBuf.GetValue(i) * invPs);
                            }
                        }
                    }
                }
            }

            float uSamp = floatMetaGm.GetValue(uSampBase + uIdx);

            if (hasSpec != 0U && accepted < numSpecSteps && !isBonus) {
                int32_t draftTok = sampledInputsGm.GetValue(row + 1U);
                if (draftTok < 0) {
                    int32_t chosen = SampleDiscreteFromUB(idsBuf, probsBuf, count, -1, uSamp);
                    sampledOutGm.SetValue(b * width + accepted, chosen);
                    if (writePacked) packedDevGm.SetValue(b * width + accepted, chosen);
                    accepted += 1U;
                    break;
                }
                int32_t matchIdx = -1;
                for (uint32_t i = 0U; i < count; ++i) {
                    if (idsBuf.GetValue(i) == draftTok) {
                        matchIdx = static_cast<int32_t>(i);
                        break;
                    }
                }
                float pDraft = (matchIdx >= 0) ? probsBuf.GetValue(static_cast<uint32_t>(matchIdx)) : 0.0f;
                float uAcc = floatMetaGm.GetValue(uAccBase + uIdx);
                if (uAcc < pDraft) {
                    sampledOutGm.SetValue(b * width + accepted, draftTok);
                    if (writePacked) packedDevGm.SetValue(b * width + accepted, draftTok);
                    accepted += 1U;
                    continue;
                }
                // Reject: exact residual with draftTok zeroed out.
                int32_t chosen = SampleDiscreteFromUB(idsBuf, probsBuf, count, matchIdx, uSamp);
                sampledOutGm.SetValue(b * width + accepted, chosen);
                if (writePacked) packedDevGm.SetValue(b * width + accepted, chosen);
                accepted += 1U;
                break;
            }

            // Bonus or non-spec sample.
            int32_t chosen = SampleDiscreteFromUB(idsBuf, probsBuf, count, -1, uSamp);
            sampledOutGm.SetValue(b * width + accepted, chosen);
            if (writePacked) packedDevGm.SetValue(b * width + accepted, chosen);
            accepted += 1U;
            break;
        }

        if (accepted == 0U) {
            sampledOutGm.SetValue(b * width, fallbackFirstTok);
            if (writePacked) packedDevGm.SetValue(b * width, fallbackFirstTok);
            accepted = 1U;
        }

        int32_t nsVal = (isChunked != 0) ? 0 : static_cast<int32_t>(accepted);
        int32_t nrVal = (isChunked != 0 || hasSpec == 0U)
                            ? 0
                            : (static_cast<int32_t>(numLogitsB) - nsVal);
        numSampledOutGm.SetValue(b, nsVal);
        numRejectedOutGm.SetValue(b, nrVal);
        if (writePacked) {
            packedDevGm.SetValue(packedHead + b, nsVal);
            packedDevGm.SetValue(packedHead + numReqs + b, nrVal);
        }
    }

    FlushScalarRange(sampledOutGm, numReqs * width);
    FlushScalarRange(numSampledOutGm, numReqs);
    FlushScalarRange(numRejectedOutGm, numReqs);
    if (writePacked) {
        FlushScalarRange(packedDevGm, packedHead + 2U * numReqs);
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Regime 2B Plain Temperature Gumbel-Max + Leviathan Rejection
//
// gathered[r, row, 0..7]:
//   0: local_max (scaled)
//   1: local_sum_exp
//   2: local_draft_logit (scaled, -inf if draft not in shard)
//   3: best1_val
//   4: best1_gidx
//   5: best2_val
//   6: best2_gidx
//   7: greedy_gidx
//
// intMeta layout (int32):
//   [0 .. numReqs]                 : cu_num_logits[numReqs + 1]
//   [numReqs + 1 .. 2*numReqs]     : is_greedy[numReqs] (0/1)
//   [2*numReqs + 1 .. 3*numReqs]   : is_chunked_prefill[numReqs] (0/1)
//
// floatMeta layout (float32):
//   [0 .. numReqs * width - 1]     : u_accept[numReqs * width]
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void sampling_gumbel_reject_310p_kernel(
    __gm__ uint8_t* gatheredPtr,
    __gm__ uint8_t* sampledInputsPtr,
    __gm__ uint8_t* intMetaPtr,
    __gm__ uint8_t* floatMetaPtr,
    __gm__ uint8_t* sampledOutPtr,
    __gm__ uint8_t* numSampledOutPtr,
    __gm__ uint8_t* numRejectedOutPtr,
    __gm__ uint8_t* packedDevOutPtr,
    uint32_t tpSize,
    uint32_t numRows,
    uint32_t numReqs,
    uint32_t numSpecSteps,
    uint32_t hasSpec) {
    if (AscendC::GetBlockIdx() != 0U) return;
    if (numReqs == 0U || tpSize == 0U || tpSize > MAX_TP_SIZE) return;

    const uint32_t width = (hasSpec != 0U) ? (numSpecSteps + 1U) : 1U;
    const uint32_t uTotal = numReqs * width;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scalarTBuf;
    pipe.InitBuffer(scalarTBuf, SCALAR_FLOATS * sizeof(float));
    AscendC::LocalTensor<float> scalarBuf = scalarTBuf.Get<float>();

    AscendC::GlobalTensor<float> gatheredGm;
    AscendC::GlobalTensor<int32_t> sampledInputsGm;
    AscendC::GlobalTensor<int32_t> intMetaGm;
    AscendC::GlobalTensor<float> uAcceptGm;
    AscendC::GlobalTensor<int32_t> sampledOutGm;
    AscendC::GlobalTensor<int32_t> numSampledOutGm;
    AscendC::GlobalTensor<int32_t> numRejectedOutGm;
    AscendC::GlobalTensor<int32_t> packedDevGm;

    gatheredGm.SetGlobalBuffer((__gm__ float*)gatheredPtr,
                               static_cast<uint64_t>(tpSize) * numRows * 8U);
    if (hasSpec != 0U && sampledInputsPtr != nullptr) {
        sampledInputsGm.SetGlobalBuffer((__gm__ int32_t*)sampledInputsPtr, numRows);
    }
    intMetaGm.SetGlobalBuffer((__gm__ int32_t*)intMetaPtr, 3U * numReqs + 1U);
    uAcceptGm.SetGlobalBuffer((__gm__ float*)floatMetaPtr, uTotal);
    sampledOutGm.SetGlobalBuffer((__gm__ int32_t*)sampledOutPtr,
                                 static_cast<uint64_t>(numReqs) * width);
    numSampledOutGm.SetGlobalBuffer((__gm__ int32_t*)numSampledOutPtr, numReqs);
    numRejectedOutGm.SetGlobalBuffer((__gm__ int32_t*)numRejectedOutPtr, numReqs);
    const bool writePacked = (packedDevOutPtr != nullptr);
    const uint32_t packedHead = numReqs * width;
    if (writePacked) {
        packedDevGm.SetGlobalBuffer((__gm__ int32_t*)packedDevOutPtr,
                                    packedHead + 2U * numReqs);
    }

    const uint32_t greedyOff = numReqs + 1U;
    const uint32_t chunkedOff = 2U * numReqs + 1U;

    for (uint32_t b = 0U; b < numReqs; ++b) {
        for (uint32_t j = 0U; j < width; ++j) {
            sampledOutGm.SetValue(b * width + j, -1);
            if (writePacked) {
                packedDevGm.SetValue(b * width + j, -1);
            }
        }

        const int32_t startI = intMetaGm.GetValue(b);
        const int32_t endI = intMetaGm.GetValue(b + 1U);
        const int32_t isGreedyI = intMetaGm.GetValue(greedyOff + b);
        const int32_t isChunked = intMetaGm.GetValue(chunkedOff + b);
        if (endI <= startI || startI < 0) {
            numSampledOutGm.SetValue(b, 0);
            numRejectedOutGm.SetValue(b, 0);
            if (writePacked) {
                packedDevGm.SetValue(packedHead + b, 0);
                packedDevGm.SetValue(packedHead + numReqs + b, 0);
            }
            continue;
        }

        const uint32_t start = static_cast<uint32_t>(startI);
        const uint32_t end = static_cast<uint32_t>(endI);
        const uint32_t numLogitsB = end - start;
        const bool isGreedy = (isGreedyI != 0);

        uint32_t accepted = 0U;
        uint32_t loopEnd = (hasSpec != 0U) ? end : (start + 1U);
        if (loopEnd > numRows) loopEnd = numRows;

        int32_t fallbackGreedyTok = 0;

        for (uint32_t row = start; row < loopEnd; ++row) {
            const bool isBonus = (hasSpec == 0U) || (row + 1U >= end);
            uint32_t pos = row - start;
            if (pos >= width) pos = width - 1U;

            float rMax[MAX_TP_SIZE];
            float rSum[MAX_TP_SIZE];

            float gMax = -1e38f;
            int32_t greedyId = 0;
            float best1V = -1e38f;
            int32_t sample1Id = 0;
            float best2V = -1e38f;
            int32_t sample2Id = 0;
            float draftLogit = -1e38f;

            for (uint32_t r = 0U; r < tpSize; ++r) {
                uint64_t base = (static_cast<uint64_t>(r) * numRows + row) * 8U;
                float lm = gatheredGm.GetValue(base + 0U);
                float ls = gatheredGm.GetValue(base + 1U);
                float dl = gatheredGm.GetValue(base + 2U);
                float b1v = gatheredGm.GetValue(base + 3U);
                float b1i = gatheredGm.GetValue(base + 4U);
                float b2v = gatheredGm.GetValue(base + 5U);
                float b2i = gatheredGm.GetValue(base + 6U);
                float gi = gatheredGm.GetValue(base + 7U);

                rMax[r] = lm;
                rSum[r] = ls;

                if (r == 0U || lm > gMax) {
                    gMax = lm;
                    greedyId = FloatToTokenId(gi);
                }
                if (r == 0U || b1v > best1V) {
                    best1V = b1v;
                    sample1Id = FloatToTokenId(b1i);
                }
                if (r == 0U || b2v > best2V) {
                    best2V = b2v;
                    sample2Id = FloatToTokenId(b2i);
                }
                if (r == 0U || dl > draftLogit) {
                    draftLogit = dl;
                }
            }

            if (row == start) fallbackGreedyTok = greedyId;

            if (isGreedy) {
                if (hasSpec != 0U && accepted < numSpecSteps && !isBonus) {
                    int32_t draftTok = sampledInputsGm.GetValue(row + 1U);
                    if (draftTok == greedyId) {
                        sampledOutGm.SetValue(b * width + accepted, greedyId);
                        if (writePacked) packedDevGm.SetValue(b * width + accepted, greedyId);
                        accepted += 1U;
                        continue;
                    }
                }
                sampledOutGm.SetValue(b * width + accepted, greedyId);
                if (writePacked) packedDevGm.SetValue(b * width + accepted, greedyId);
                accepted += 1U;
                break;
            }

            if (hasSpec != 0U && accepted < numSpecSteps && !isBonus) {
                int32_t draftTok = sampledInputsGm.GetValue(row + 1U);
                if (draftTok < 0) {
                    sampledOutGm.SetValue(b * width + accepted, sample1Id);
                    if (writePacked) packedDevGm.SetValue(b * width + accepted, sample1Id);
                    accepted += 1U;
                    break;
                }

                // Compute exact global_z across TP shards using UB Exp.
                for (uint32_t r = 0U; r < SCALAR_FLOATS; ++r) {
                    if (r < tpSize) {
                        float diff = rMax[r] - gMax;
                        if (diff < -80.0f) diff = -80.0f;
                        scalarBuf.SetValue(r, diff);
                    } else {
                        scalarBuf.SetValue(r, -80.0f);
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::Exp(scalarBuf, scalarBuf, SCALAR_FLOATS);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

                float globalZ = 0.0f;
                for (uint32_t r = 0U; r < tpSize; ++r) {
                    globalZ += rSum[r] * scalarBuf.GetValue(r);
                }

                float pDraft = 0.0f;
                if (draftLogit > -1e30f && draftLogit < 1e30f && globalZ > 0.0f) {
                    float num = ComputeScalarExpF32(draftLogit - gMax, scalarBuf);
                    pDraft = num / globalZ;
                }
                float uAcc = uAcceptGm.GetValue(b * width + pos);
                if (uAcc < pDraft) {
                    sampledOutGm.SetValue(b * width + accepted, draftTok);
                    if (writePacked) packedDevGm.SetValue(b * width + accepted, draftTok);
                    accepted += 1U;
                    continue;
                }
                sampledOutGm.SetValue(b * width + accepted, sample2Id);
                if (writePacked) packedDevGm.SetValue(b * width + accepted, sample2Id);
                accepted += 1U;
                break;
            }

            // Bonus or non-spec draw.
            sampledOutGm.SetValue(b * width + accepted, sample1Id);
            if (writePacked) packedDevGm.SetValue(b * width + accepted, sample1Id);
            accepted += 1U;
            break;
        }

        if (accepted == 0U) {
            sampledOutGm.SetValue(b * width, fallbackGreedyTok);
            if (writePacked) packedDevGm.SetValue(b * width, fallbackGreedyTok);
            accepted = 1U;
        }

        int32_t nsVal = (isChunked != 0) ? 0 : static_cast<int32_t>(accepted);
        int32_t nrVal = (isChunked != 0 || hasSpec == 0U)
                            ? 0
                            : (static_cast<int32_t>(numLogitsB) - nsVal);
        numSampledOutGm.SetValue(b, nsVal);
        numRejectedOutGm.SetValue(b, nrVal);
        if (writePacked) {
            packedDevGm.SetValue(packedHead + b, nsVal);
            packedDevGm.SetValue(packedHead + numReqs + b, nrVal);
        }
    }

    FlushScalarRange(sampledOutGm, numReqs * width);
    FlushScalarRange(numSampledOutGm, numReqs);
    FlushScalarRange(numRejectedOutGm, numReqs);
    if (writePacked) {
        FlushScalarRange(packedDevGm, packedHead + 2U * numReqs);
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Single-launch NPU update of req_states.last_sampled_tokens
//   Replaces 6 eager ops in deferred postprocess_sampled (PR #23211).
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void update_last_sampled_tokens_310p_kernel(
    __gm__ uint8_t* idxMappingPtr,
    __gm__ uint8_t* sampledTokensPtr,
    __gm__ uint8_t* numSampledPtr,
    __gm__ uint8_t* lastSampledOutPtr,
    uint32_t numReqs,
    uint32_t sampledStride0,
    uint32_t lastSampledStride0,
    uint32_t maxReqSlots,
    uint32_t lastSampledIsInt64) {
    if (AscendC::GetBlockIdx() != 0U) return;
    if (numReqs == 0U) return;

    AscendC::GlobalTensor<int32_t> idxGm;
    AscendC::GlobalTensor<int32_t> sampGm;
    AscendC::GlobalTensor<int32_t> nsGm;
    idxGm.SetGlobalBuffer((__gm__ int32_t*)idxMappingPtr, numReqs);
    sampGm.SetGlobalBuffer((__gm__ int32_t*)sampledTokensPtr,
                           static_cast<uint64_t>(numReqs) * sampledStride0);
    nsGm.SetGlobalBuffer((__gm__ int32_t*)numSampledPtr, numReqs);

    if (lastSampledIsInt64 != 0U) {
        AscendC::GlobalTensor<int64_t> outGm;
        outGm.SetGlobalBuffer((__gm__ int64_t*)lastSampledOutPtr,
                              static_cast<uint64_t>(maxReqSlots) * lastSampledStride0);
        for (uint32_t b = 0U; b < numReqs; ++b) {
            int32_t ns = nsGm.GetValue(b);
            if (ns <= 0) continue;
            int32_t reqIdx = idxGm.GetValue(b);
            if (reqIdx < 0 || static_cast<uint32_t>(reqIdx) >= maxReqSlots) continue;
            uint32_t col = static_cast<uint32_t>(ns - 1);
            if (col >= sampledStride0) col = sampledStride0 - 1U;
            int32_t tok = sampGm.GetValue(static_cast<uint64_t>(b) * sampledStride0 + col);
            uint64_t dstOff = static_cast<uint64_t>(reqIdx) * lastSampledStride0;
            outGm.SetValue(dstOff, static_cast<int64_t>(tok));
            AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(outGm[dstOff]);
        }
    } else {
        AscendC::GlobalTensor<int32_t> outGm;
        outGm.SetGlobalBuffer((__gm__ int32_t*)lastSampledOutPtr,
                              static_cast<uint64_t>(maxReqSlots) * lastSampledStride0);
        for (uint32_t b = 0U; b < numReqs; ++b) {
            int32_t ns = nsGm.GetValue(b);
            if (ns <= 0) continue;
            int32_t reqIdx = idxGm.GetValue(b);
            if (reqIdx < 0 || static_cast<uint32_t>(reqIdx) >= maxReqSlots) continue;
            uint32_t col = static_cast<uint32_t>(ns - 1);
            if (col >= sampledStride0) col = sampledStride0 - 1U;
            int32_t tok = sampGm.GetValue(static_cast<uint64_t>(b) * sampledStride0 + col);
            uint64_t dstOff = static_cast<uint64_t>(reqIdx) * lastSampledStride0;
            outGm.SetValue(dstOff, tok);
            AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(outGm[dstOff]);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 4: Single-launch NPU async MTP step-0 prepare_prefill_inputs
//   Replaces ~25 eager PyTorch ops in async prepare_prefill_inputs_cpu.
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void prepare_prefill_inputs_310p_kernel(
    __gm__ uint8_t* targetIdsPtr,
    __gm__ uint8_t* targetPosPtr,
    __gm__ uint8_t* targetQslPtr,
    __gm__ uint8_t* targetSeqLensPtr,
    __gm__ uint8_t* idxMappingPtr,
    __gm__ uint8_t* numSampledPtr,
    __gm__ uint8_t* numRejectedPtr,
    __gm__ uint8_t* lastSampledPtr,
    __gm__ uint8_t* nextPrefillPtr,
    __gm__ uint8_t* draftIdsOutPtr,
    __gm__ uint8_t* draftPosOutPtr,
    __gm__ uint8_t* draftQslOutPtr,
    __gm__ uint8_t* draftSeqLensOutPtr,
    __gm__ uint8_t* lastTokIdxOutPtr,
    __gm__ uint8_t* curStepOutPtr,
    uint32_t numReqs,
    uint32_t numTokens,
    uint32_t draftQslLen,
    uint32_t draftSeqLen,
    uint32_t lastTokIdxLen,
    uint32_t lastSampledStride0,
    uint32_t lastSampledIsInt64,
    uint32_t nextPrefillIsInt64) {
    if (AscendC::GetBlockIdx() != 0U) return;

    if (curStepOutPtr != nullptr) {
        AscendC::GlobalTensor<int64_t> stepGm;
        stepGm.SetGlobalBuffer((__gm__ int64_t*)curStepOutPtr, 1U);
        stepGm.SetValue(0U, 0);
        FlushScalarRange(stepGm, 1U);
    }

    AscendC::GlobalTensor<int32_t> draftQslGm;
    AscendC::GlobalTensor<int32_t> draftSeqGm;
    AscendC::GlobalTensor<int64_t> lastTokIdxGm;
    if (draftQslLen > 0U) draftQslGm.SetGlobalBuffer((__gm__ int32_t*)draftQslOutPtr, draftQslLen);
    if (draftSeqLen > 0U) draftSeqGm.SetGlobalBuffer((__gm__ int32_t*)draftSeqLensOutPtr, draftSeqLen);
    if (lastTokIdxLen > 0U) lastTokIdxGm.SetGlobalBuffer((__gm__ int64_t*)lastTokIdxOutPtr, lastTokIdxLen);

    if (numReqs == 0U || numTokens == 0U) {
        for (uint32_t i = 0U; i < draftQslLen; ++i) draftQslGm.SetValue(i, 0);
        for (uint32_t i = 0U; i < draftSeqLen; ++i) draftSeqGm.SetValue(i, 0);
        for (uint32_t i = 0U; i < lastTokIdxLen; ++i) lastTokIdxGm.SetValue(i, 0);
        if (draftQslLen > 0U) FlushScalarRange(draftQslGm, draftQslLen);
        if (draftSeqLen > 0U) FlushScalarRange(draftSeqGm, draftSeqLen);
        if (lastTokIdxLen > 0U) FlushScalarRange(lastTokIdxGm, lastTokIdxLen);
        return;
    }

    AscendC::GlobalTensor<int32_t> tgtIdsGm;
    AscendC::GlobalTensor<int64_t> tgtPosGm;
    AscendC::GlobalTensor<int32_t> tgtQslGm;
    AscendC::GlobalTensor<int32_t> tgtSeqGm;
    AscendC::GlobalTensor<int32_t> idxMapGm;
    AscendC::GlobalTensor<int32_t> nsGm;
    AscendC::GlobalTensor<int32_t> nrGm;
    AscendC::GlobalTensor<int32_t> draftIdsGm;
    AscendC::GlobalTensor<int64_t> draftPosGm;

    tgtIdsGm.SetGlobalBuffer((__gm__ int32_t*)targetIdsPtr, numTokens);
    tgtPosGm.SetGlobalBuffer((__gm__ int64_t*)targetPosPtr, numTokens);
    tgtQslGm.SetGlobalBuffer((__gm__ int32_t*)targetQslPtr, numReqs + 1U);
    tgtSeqGm.SetGlobalBuffer((__gm__ int32_t*)targetSeqLensPtr, numReqs);
    idxMapGm.SetGlobalBuffer((__gm__ int32_t*)idxMappingPtr, numReqs);
    nsGm.SetGlobalBuffer((__gm__ int32_t*)numSampledPtr, numReqs);
    nrGm.SetGlobalBuffer((__gm__ int32_t*)numRejectedPtr, numReqs);
    draftIdsGm.SetGlobalBuffer((__gm__ int32_t*)draftIdsOutPtr, numTokens);
    draftPosGm.SetGlobalBuffer((__gm__ int64_t*)draftPosOutPtr, numTokens);

    AscendC::GlobalTensor<int32_t> lastS32Gm;
    AscendC::GlobalTensor<int64_t> lastS64Gm;
    AscendC::GlobalTensor<int32_t> nextP32Gm;
    AscendC::GlobalTensor<int64_t> nextP64Gm;
    if (lastSampledIsInt64 != 0U) {
        lastS64Gm.SetGlobalBuffer((__gm__ int64_t*)lastSampledPtr, 1U);
    } else {
        lastS32Gm.SetGlobalBuffer((__gm__ int32_t*)lastSampledPtr, 1U);
    }
    if (nextPrefillIsInt64 != 0U) {
        nextP64Gm.SetGlobalBuffer((__gm__ int64_t*)nextPrefillPtr, 1U);
    } else {
        nextP32Gm.SetGlobalBuffer((__gm__ int32_t*)nextPrefillPtr, 1U);
    }

    for (uint32_t b = 0U; b < numReqs; ++b) {
        int32_t start = tgtQslGm.GetValue(b);
        int32_t end = tgtQslGm.GetValue(b + 1U);
        int32_t rej = nrGm.GetValue(b);
        int32_t keptEnd = end - rej;
        int32_t keptLen = keptEnd - start;
        if (keptLen < 0) keptLen = 0;
        int32_t keptLast = keptEnd - 1;
        if (keptLast < 0) keptLast = 0;

        int32_t reqIdx = idxMapGm.GetValue(b);
        int32_t ns = nsGm.GetValue(b);
        int32_t nextTok = 0;
        if (reqIdx >= 0) {
            if (ns > 0) {
                uint64_t off = static_cast<uint64_t>(reqIdx) * lastSampledStride0;
                nextTok = (lastSampledIsInt64 != 0U)
                              ? static_cast<int32_t>(lastS64Gm.GetValue(off))
                              : lastS32Gm.GetValue(off);
            } else {
                uint64_t off = static_cast<uint64_t>(reqIdx);
                nextTok = (nextPrefillIsInt64 != 0U)
                              ? static_cast<int32_t>(nextP64Gm.GetValue(off))
                              : nextP32Gm.GetValue(off);
            }
        }

        if (keptLen > 0) {
            for (int32_t pos = start; pos < keptEnd; ++pos) {
                if (pos < 0 || static_cast<uint32_t>(pos) >= numTokens) continue;
                uint32_t uPos = static_cast<uint32_t>(pos);
                if (pos < keptEnd - 1) {
                    uint32_t srcPos = (uPos + 1U < numTokens) ? (uPos + 1U) : (numTokens - 1U);
                    draftIdsGm.SetValue(uPos, tgtIdsGm.GetValue(srcPos));
                } else {
                    draftIdsGm.SetValue(uPos, nextTok);
                }
                draftPosGm.SetValue(uPos, tgtPosGm.GetValue(uPos));
            }
        }

        if (b < draftQslLen) draftQslGm.SetValue(b, start);
        if (b < draftSeqLen) draftSeqGm.SetValue(b, tgtSeqGm.GetValue(b));
        if (b < lastTokIdxLen) lastTokIdxGm.SetValue(b, static_cast<int64_t>(keptLast));
    }

    if (numReqs < draftQslLen) {
        draftQslGm.SetValue(numReqs, tgtQslGm.GetValue(numReqs));
    }
    for (uint32_t i = numReqs + 1U; i < draftQslLen; ++i) {
        draftQslGm.SetValue(i, static_cast<int32_t>(numTokens));
    }
    for (uint32_t i = numReqs; i < draftSeqLen; ++i) {
        draftSeqGm.SetValue(i, 0);
    }
    for (uint32_t i = numReqs; i < lastTokIdxLen; ++i) {
        lastTokIdxGm.SetValue(i, 0);
    }

    FlushScalarRange(draftIdsGm, numTokens);
    FlushScalarRange(draftPosGm, numTokens);
    if (draftQslLen > 0U) FlushScalarRange(draftQslGm, draftQslLen);
    if (draftSeqLen > 0U) FlushScalarRange(draftSeqGm, draftSeqLen);
    if (lastTokIdxLen > 0U) FlushScalarRange(lastTokIdxGm, lastTokIdxLen);
}

// ===========================================================================
// C Launch Wrappers
// ===========================================================================

extern "C" int launch_sampling_topk_reject_310p(
    void* stream,
    void* gathered,
    void* sampled_inputs,
    void* int_meta,
    void* float_meta,
    void* sampled_out,
    void* num_sampled_out,
    void* num_rejected_out,
    void* packed_dev_out,
    uint32_t tp_size,
    uint32_t num_rows,
    uint32_t k_eff,
    uint32_t num_reqs,
    uint32_t num_spec_steps,
    uint32_t has_spec,
    uint32_t vocab_size) {
    if (num_reqs == 0U) return 0;
    if (tp_size == 0U || tp_size > MAX_TP_SIZE || k_eff == 0U || tp_size * k_eff > MAX_TOPK_CAND) {
        return -1;
    }
    if (gathered == nullptr || int_meta == nullptr || float_meta == nullptr ||
        sampled_out == nullptr || num_sampled_out == nullptr || num_rejected_out == nullptr) {
        return -1;
    }
    if (has_spec != 0U && sampled_inputs == nullptr) {
        return -1;
    }
    sampling_topk_reject_310p_kernel<<<1, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(gathered),
        reinterpret_cast<uint8_t*>(sampled_inputs),
        reinterpret_cast<uint8_t*>(int_meta),
        reinterpret_cast<uint8_t*>(float_meta),
        reinterpret_cast<uint8_t*>(sampled_out),
        reinterpret_cast<uint8_t*>(num_sampled_out),
        reinterpret_cast<uint8_t*>(num_rejected_out),
        reinterpret_cast<uint8_t*>(packed_dev_out),
        tp_size,
        num_rows,
        k_eff,
        num_reqs,
        num_spec_steps,
        has_spec,
        vocab_size);
    return 0;
}

extern "C" int launch_sampling_gumbel_reject_310p(
    void* stream,
    void* gathered,
    void* sampled_inputs,
    void* int_meta,
    void* float_meta,
    void* sampled_out,
    void* num_sampled_out,
    void* num_rejected_out,
    void* packed_dev_out,
    uint32_t tp_size,
    uint32_t num_rows,
    uint32_t num_reqs,
    uint32_t num_spec_steps,
    uint32_t has_spec) {
    if (num_reqs == 0U) return 0;
    if (tp_size == 0U || tp_size > MAX_TP_SIZE) {
        return -1;
    }
    if (gathered == nullptr || int_meta == nullptr || float_meta == nullptr ||
        sampled_out == nullptr || num_sampled_out == nullptr || num_rejected_out == nullptr) {
        return -1;
    }
    if (has_spec != 0U && sampled_inputs == nullptr) {
        return -1;
    }
    sampling_gumbel_reject_310p_kernel<<<1, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(gathered),
        reinterpret_cast<uint8_t*>(sampled_inputs),
        reinterpret_cast<uint8_t*>(int_meta),
        reinterpret_cast<uint8_t*>(float_meta),
        reinterpret_cast<uint8_t*>(sampled_out),
        reinterpret_cast<uint8_t*>(num_sampled_out),
        reinterpret_cast<uint8_t*>(num_rejected_out),
        reinterpret_cast<uint8_t*>(packed_dev_out),
        tp_size,
        num_rows,
        num_reqs,
        num_spec_steps,
        has_spec);
    return 0;
}

extern "C" int launch_update_last_sampled_tokens_310p(
    void* stream,
    void* idx_mapping,
    void* sampled_tokens,
    void* num_sampled,
    void* last_sampled_out,
    uint32_t num_reqs,
    uint32_t sampled_stride0,
    uint32_t last_sampled_stride0,
    uint32_t max_req_slots,
    uint32_t last_sampled_is_int64) {
    if (num_reqs == 0U) return 0;
    if (idx_mapping == nullptr || sampled_tokens == nullptr ||
        num_sampled == nullptr || last_sampled_out == nullptr ||
        sampled_stride0 == 0U || last_sampled_stride0 == 0U) {
        return -1;
    }
    update_last_sampled_tokens_310p_kernel<<<1, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(idx_mapping),
        reinterpret_cast<uint8_t*>(sampled_tokens),
        reinterpret_cast<uint8_t*>(num_sampled),
        reinterpret_cast<uint8_t*>(last_sampled_out),
        num_reqs,
        sampled_stride0,
        last_sampled_stride0,
        max_req_slots,
        last_sampled_is_int64);
    return 0;
}

extern "C" int launch_prepare_prefill_inputs_310p(
    void* stream,
    void* target_ids,
    void* target_pos,
    void* target_qsl,
    void* target_seq_lens,
    void* idx_mapping,
    void* num_sampled,
    void* num_rejected,
    void* last_sampled,
    void* next_prefill,
    void* draft_ids_out,
    void* draft_pos_out,
    void* draft_qsl_out,
    void* draft_seq_lens_out,
    void* last_tok_idx_out,
    void* cur_step_out,
    uint32_t num_reqs,
    uint32_t num_tokens,
    uint32_t draft_qsl_len,
    uint32_t draft_seq_len,
    uint32_t last_tok_idx_len,
    uint32_t last_sampled_stride0,
    uint32_t last_sampled_is_int64,
    uint32_t next_prefill_is_int64) {
    if (num_reqs > 0U && num_tokens > 0U) {
        if (target_ids == nullptr || target_pos == nullptr || target_qsl == nullptr ||
            target_seq_lens == nullptr || idx_mapping == nullptr || num_sampled == nullptr ||
            num_rejected == nullptr || last_sampled == nullptr || next_prefill == nullptr ||
            draft_ids_out == nullptr || draft_pos_out == nullptr) {
            return -1;
        }
    }
    prepare_prefill_inputs_310p_kernel<<<1, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(target_ids),
        reinterpret_cast<uint8_t*>(target_pos),
        reinterpret_cast<uint8_t*>(target_qsl),
        reinterpret_cast<uint8_t*>(target_seq_lens),
        reinterpret_cast<uint8_t*>(idx_mapping),
        reinterpret_cast<uint8_t*>(num_sampled),
        reinterpret_cast<uint8_t*>(num_rejected),
        reinterpret_cast<uint8_t*>(last_sampled),
        reinterpret_cast<uint8_t*>(next_prefill),
        reinterpret_cast<uint8_t*>(draft_ids_out),
        reinterpret_cast<uint8_t*>(draft_pos_out),
        reinterpret_cast<uint8_t*>(draft_qsl_out),
        reinterpret_cast<uint8_t*>(draft_seq_lens_out),
        reinterpret_cast<uint8_t*>(last_tok_idx_out),
        reinterpret_cast<uint8_t*>(cur_step_out),
        num_reqs,
        num_tokens,
        draft_qsl_len,
        draft_seq_len,
        last_tok_idx_len,
        last_sampled_stride0,
        last_sampled_is_int64,
        next_prefill_is_int64);
    return 0;
}
