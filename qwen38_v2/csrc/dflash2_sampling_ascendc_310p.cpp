// SPDX-License-Identifier: Apache-2.0
// Native Ascend C++ (dav-m200 / Atlas 300I Pro 310P3) kernels for Qwen3.8-27B
// DFlash2 5-layer block-diffusion drafter and zero-D2H-sync lossless
// SparseDraftProbs rejection sampling.
//
// Kernels:
//   1. dflash2_grouped_conv_prepare_310p_kernel
//      8-core UB-resident 2-tap causal intra-block grouped depthwise conv
//      (block_size=8, group_size=16, H=5120) computed in FP32, reading side=0
//      directly from kernel_projection output [N, 2, 2, G] FP16, with optional
//      fused per-token symmetric INT8 DynamicQuant directly in UB.
//   2. dflash2_grouped_conv_finish_add_norm_310p_kernel
//      8-core UB-resident fused in_scale * x + 2-tap grouped conv (side=1, FP32)
//      + FP32 residual add + FP32 RMSNorm -> FP16 normed output.
//   3. dflash2_swiglu_quant_310p_kernel
//      8-core UB-resident FP32 SwiGLU (silu(gate) * up) + direct per-token
//      symmetric INT8 DynamicQuant (or scaled FP16 output).
//   4. dflash2_selector_walk_310p_kernel
//      Single-launch NPU 7-step DFlash2 CandidateSelector bigram path walk
//      (greedy + exact temp/top_k/top_p probabilistic walk emitting
//      draft_tokens [B, S], draft_probs [B, S, K], is_prob [B]).
//   5. dflash2_sampling_topk_reject_310p_kernel
//      Zero-D2H-sync Regime 1 (bounded top_k <= 256) & Regime 2A (top_p probe
//      with exact global Z tail-mass certificate) TP-sharded merge + filter +
//      lossless SparseDraftProbs (or one-hot fallback) rejection sampling +
//      rs._packed_dev packing directly on NPU.
//   6. dflash2_sampling_gumbel_reject_310p_kernel
//      Zero-D2H-sync Regime 2B (plain temp > 0) exact S_in / S_out distributed
//      Gumbel-Max + lossless SparseDraftProbs rejection sampling over full
//      248,320 vocabulary directly on NPU.
//   7. dflash2_update_last_sampled_tokens_310p_kernel
//      Single-launch async NPU update of req_states.last_sampled_tokens for
//      deferred postprocess_sampled (PR #23211).

#include "kernel_operator.h"

namespace {

constexpr uint32_t MAX_310P_CORES = 8U;
constexpr uint32_t MAX_TP_SIZE = 8U;
constexpr uint32_t MAX_TOPK_CAND = 2048U;
constexpr uint32_t MAX_SPARSE_K = 32U;
constexpr uint32_t SCALAR_FLOATS = 8U;   // 32B aligned
constexpr uint32_t WORK_FLOATS = 256U;
constexpr uint32_t CONV_GROUP_SIZE = 16U;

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

__aicore__ inline float ComputeScalarRsqrtF32(
    float x,
    AscendC::LocalTensor<float>& scalarBuf) {
    scalarBuf.SetValue(0, x);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
    AscendC::Rsqrt(scalarBuf, scalarBuf, SCALAR_FLOATS);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    return scalarBuf.GetValue(0);
}

// Broadcast numGroups FP32 values in src[0..numGroups-1] by 16x into dst[0..numGroups*16-1].
// Requires numGroups % 8 == 0 and numGroups / 8 <= 255 (e.g. 320 / 8 = 40).
__aicore__ inline void BroadcastGroups16F32(
    AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& src,
    uint32_t numGroups) {
    AscendC::BrcbRepeatParams params;
    params.dstBlkStride = 2;   // 64B = 16 floats between adjacent broadcasted groups
    params.dstRepStride = 16;  // 8 groups * 64B = 512B = 16 * 32B per repeat
    uint8_t reps = static_cast<uint8_t>(numGroups / 8U);
    AscendC::Brcb(dst[0], src, reps, params);
    AscendC::Brcb(dst[8], src, reps, params);
    AscendC::PipeBarrier<PIPE_V>();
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

__aicore__ inline int32_t SampleDiscreteWeightedUB(
    const AscendC::LocalTensor<int32_t>& idsBuf,
    const AscendC::LocalTensor<float>& weightsBuf,
    uint32_t count,
    float totalWeight,
    float uSample) {
    if (count == 0U) return 0;
    if (count == 1U || !(totalWeight > 0.0f)) return idsBuf.GetValue(0);
    float target = uSample * totalWeight;
    float cdf = 0.0f;
    int32_t lastValid = idsBuf.GetValue(0);
    for (uint32_t i = 0U; i < count; ++i) {
        float w = weightsBuf.GetValue(i);
        if (w <= 0.0f) continue;
        int32_t tok = idsBuf.GetValue(i);
        lastValid = tok;
        cdf += w;
        if (target < cdf) {
            return tok;
        }
    }
    return lastValid;
}

}  // namespace

// ===========================================================================
// Kernel 1: dflash2_grouped_conv_prepare_310p_kernel
//   Inputs:
//     xPtr       : [numRows, H] FP16
//     coeffsPtr  : [numRows, 4, G] FP16 (direct kernel_projection output;
//                  side=0 tap0 is [row, 0, :], side=0 tap1 is [row, 1, :])
//     base0Ptr   : [H] FP32
//     base1Ptr   : [H] FP32
//   Outputs:
//     outPtr     : [numRows, H] FP16 (emitQuant==0) OR [numRows, H] INT8 (emitQuant==1)
//     scalePtr   : [numRows] FP32 (written only if emitQuant==1)
// ===========================================================================
extern "C" __global__ __aicore__ void dflash2_grouped_conv_prepare_310p_kernel(
    __gm__ uint8_t* xPtr,
    __gm__ uint8_t* coeffsPtr,
    __gm__ uint8_t* base0Ptr,
    __gm__ uint8_t* base1Ptr,
    __gm__ uint8_t* outPtr,
    __gm__ uint8_t* scalePtr,
    uint32_t numRows,
    uint32_t hiddenSize,
    uint32_t blockSize,
    uint32_t emitQuant) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    if (blockIdx >= numRows || hiddenSize == 0U || (hiddenSize % 128U) != 0U) {
        return;
    }

    const uint32_t numGroups = hiddenSize / CONV_GROUP_SIZE;
    const uint32_t bytesH16 = hiddenSize * sizeof(half);
    const uint32_t bytesH32 = hiddenSize * sizeof(float);
    const uint32_t bytesG16 = numGroups * sizeof(half);
    const uint32_t bytesG32 = numGroups * sizeof(float);

    const uint32_t numChunks8 = (numRows + SCALAR_FLOATS - 1U) / SCALAR_FLOATS;
    if (emitQuant != 0U && blockIdx >= numChunks8) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inXQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inCoeffQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inBaseQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQ;

    AscendC::TBuf<AscendC::TPosition::VECCALC> b0TBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b1TBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> xF32TBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> coeffF32TBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> accF32TBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> dGrpF32TBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workTBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maxTBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scaleOutTBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> qHalfTBuf;

    pipe.InitBuffer(inXQ, 1, bytesH16);
    pipe.InitBuffer(inCoeffQ, 1, 2U * bytesG16);
    pipe.InitBuffer(inBaseQ, 1, bytesH32);
    pipe.InitBuffer(outQ, 1, (emitQuant != 0U) ? (hiddenSize * sizeof(int8_t)) : bytesH16);

    pipe.InitBuffer(b0TBuf, bytesH32);
    pipe.InitBuffer(b1TBuf, bytesH32);
    pipe.InitBuffer(xF32TBuf, bytesH32);
    pipe.InitBuffer(coeffF32TBuf, bytesH32);
    pipe.InitBuffer(accF32TBuf, bytesH32);
    pipe.InitBuffer(dGrpF32TBuf, 2U * bytesG32);
    if (emitQuant != 0U) {
        pipe.InitBuffer(workTBuf, WORK_FLOATS * sizeof(float));
        pipe.InitBuffer(maxTBuf, SCALAR_FLOATS * sizeof(float));
        pipe.InitBuffer(scaleOutTBuf, SCALAR_FLOATS * sizeof(float));
        pipe.InitBuffer(qHalfTBuf, bytesH16);
    }

    AscendC::LocalTensor<float> b0L = b0TBuf.Get<float>();
    AscendC::LocalTensor<float> b1L = b1TBuf.Get<float>();
    AscendC::LocalTensor<float> xF32 = xF32TBuf.Get<float>();
    AscendC::LocalTensor<float> coeffF32 = coeffF32TBuf.Get<float>();
    AscendC::LocalTensor<float> accF32 = accF32TBuf.Get<float>();
    AscendC::LocalTensor<float> dGrpF32 = dGrpF32TBuf.Get<float>();

    AscendC::GlobalTensor<half> xGm;
    AscendC::GlobalTensor<half> coeffsGm;
    AscendC::GlobalTensor<float> base0Gm;
    AscendC::GlobalTensor<float> base1Gm;
    AscendC::GlobalTensor<half> outH16Gm;
    AscendC::GlobalTensor<int8_t> outI8Gm;
    AscendC::GlobalTensor<float> scaleGm;

    xGm.SetGlobalBuffer((__gm__ half*)xPtr, static_cast<uint64_t>(numRows) * hiddenSize);
    coeffsGm.SetGlobalBuffer((__gm__ half*)coeffsPtr, static_cast<uint64_t>(numRows) * 4U * numGroups);
    base0Gm.SetGlobalBuffer((__gm__ float*)base0Ptr, hiddenSize);
    base1Gm.SetGlobalBuffer((__gm__ float*)base1Ptr, hiddenSize);
    if (emitQuant != 0U) {
        outI8Gm.SetGlobalBuffer((__gm__ int8_t*)outPtr, static_cast<uint64_t>(numRows) * hiddenSize);
        scaleGm.SetGlobalBuffer((__gm__ float*)scalePtr, static_cast<uint64_t>(numChunks8) * SCALAR_FLOATS);
    } else {
        outH16Gm.SetGlobalBuffer((__gm__ half*)outPtr, static_cast<uint64_t>(numRows) * hiddenSize);
    }

    {
        AscendC::LocalTensor<float> tmp = inBaseQ.AllocTensor<float>();
        AscendC::DataCopy(tmp, base0Gm, hiddenSize);
        inBaseQ.EnQue(tmp);
        tmp = inBaseQ.DeQue<float>();
        AscendC::Adds(b0L, tmp, 0.0f, hiddenSize);
        AscendC::PipeBarrier<PIPE_V>();
        inBaseQ.FreeTensor(tmp);

        tmp = inBaseQ.AllocTensor<float>();
        AscendC::DataCopy(tmp, base1Gm, hiddenSize);
        inBaseQ.EnQue(tmp);
        tmp = inBaseQ.DeQue<float>();
        AscendC::Adds(b1L, tmp, 0.0f, hiddenSize);
        AscendC::PipeBarrier<PIPE_V>();
        inBaseQ.FreeTensor(tmp);
    }

    if (emitQuant == 0U) {
        for (uint32_t row = blockIdx; row < numRows; row += blockNum) {
            const uint32_t posInBlock = row % blockSize;
            const uint64_t rowOff = static_cast<uint64_t>(row) * hiddenSize;
            const uint64_t coeffOff = static_cast<uint64_t>(row) * 4U * numGroups;

            AscendC::LocalTensor<half> cH = inCoeffQ.AllocTensor<half>();
            AscendC::DataCopy(cH, coeffsGm[coeffOff], 2U * numGroups);
            inCoeffQ.EnQue(cH);
            cH = inCoeffQ.DeQue<half>();
            AscendC::Cast(dGrpF32, cH, AscendC::RoundMode::CAST_NONE, 2U * numGroups);
            AscendC::PipeBarrier<PIPE_V>();
            inCoeffQ.FreeTensor(cH);

            AscendC::LocalTensor<half> xH = inXQ.AllocTensor<half>();
            AscendC::DataCopy(xH, xGm[rowOff], hiddenSize);
            inXQ.EnQue(xH);
            xH = inXQ.DeQue<half>();
            AscendC::Cast(xF32, xH, AscendC::RoundMode::CAST_NONE, hiddenSize);
            AscendC::PipeBarrier<PIPE_V>();
            inXQ.FreeTensor(xH);

            BroadcastGroups16F32(coeffF32, dGrpF32[0], numGroups);
            AscendC::Add(coeffF32, coeffF32, b0L, hiddenSize);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(accF32, coeffF32, xF32, hiddenSize);
            AscendC::PipeBarrier<PIPE_V>();

            if (posInBlock > 0U) {
                const uint64_t prevOff = static_cast<uint64_t>(row - 1U) * hiddenSize;
                AscendC::LocalTensor<half> xpH = inXQ.AllocTensor<half>();
                AscendC::DataCopy(xpH, xGm[prevOff], hiddenSize);
                inXQ.EnQue(xpH);
                xpH = inXQ.DeQue<half>();
                AscendC::Cast(xF32, xpH, AscendC::RoundMode::CAST_NONE, hiddenSize);
                AscendC::PipeBarrier<PIPE_V>();
                inXQ.FreeTensor(xpH);

                BroadcastGroups16F32(coeffF32, dGrpF32[numGroups], numGroups);
                AscendC::Add(coeffF32, coeffF32, b1L, hiddenSize);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(coeffF32, coeffF32, xF32, hiddenSize);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(accF32, accF32, coeffF32, hiddenSize);
                AscendC::PipeBarrier<PIPE_V>();
            }

            AscendC::LocalTensor<half> oH = outQ.AllocTensor<half>();
            AscendC::Cast(oH, accF32, AscendC::RoundMode::CAST_NONE, hiddenSize);
            AscendC::PipeBarrier<PIPE_V>();
            outQ.EnQue(oH);
            oH = outQ.DeQue<half>();
            AscendC::DataCopy(outH16Gm[rowOff], oH, hiddenSize);
            outQ.FreeTensor(oH);
        }
    } else {
        AscendC::LocalTensor<float> workL = workTBuf.Get<float>();
        AscendC::LocalTensor<float> maxL = maxTBuf.Get<float>();
        AscendC::LocalTensor<float> scaleOutL = scaleOutTBuf.Get<float>();
        AscendC::LocalTensor<half> qHalfL = qHalfTBuf.Get<half>();

        for (uint32_t g = blockIdx; g < numChunks8; g += blockNum) {
            const uint32_t rowStart = g * SCALAR_FLOATS;
            const uint32_t rowEnd = (rowStart + SCALAR_FLOATS < numRows) ? (rowStart + SCALAR_FLOATS) : numRows;
            AscendC::Duplicate<float>(scaleOutL, 0.0f, SCALAR_FLOATS);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);

            for (uint32_t row = rowStart; row < rowEnd; ++row) {
                const uint32_t posInBlock = row % blockSize;
                const uint64_t rowOff = static_cast<uint64_t>(row) * hiddenSize;
                const uint64_t coeffOff = static_cast<uint64_t>(row) * 4U * numGroups;

                AscendC::LocalTensor<half> cH = inCoeffQ.AllocTensor<half>();
                AscendC::DataCopy(cH, coeffsGm[coeffOff], 2U * numGroups);
                inCoeffQ.EnQue(cH);
                cH = inCoeffQ.DeQue<half>();
                AscendC::Cast(dGrpF32, cH, AscendC::RoundMode::CAST_NONE, 2U * numGroups);
                AscendC::PipeBarrier<PIPE_V>();
                inCoeffQ.FreeTensor(cH);

                AscendC::LocalTensor<half> xH = inXQ.AllocTensor<half>();
                AscendC::DataCopy(xH, xGm[rowOff], hiddenSize);
                inXQ.EnQue(xH);
                xH = inXQ.DeQue<half>();
                AscendC::Cast(xF32, xH, AscendC::RoundMode::CAST_NONE, hiddenSize);
                AscendC::PipeBarrier<PIPE_V>();
                inXQ.FreeTensor(xH);

                BroadcastGroups16F32(coeffF32, dGrpF32[0], numGroups);
                AscendC::Add(coeffF32, coeffF32, b0L, hiddenSize);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(accF32, coeffF32, xF32, hiddenSize);
                AscendC::PipeBarrier<PIPE_V>();

                if (posInBlock > 0U) {
                    const uint64_t prevOff = static_cast<uint64_t>(row - 1U) * hiddenSize;
                    AscendC::LocalTensor<half> xpH = inXQ.AllocTensor<half>();
                    AscendC::DataCopy(xpH, xGm[prevOff], hiddenSize);
                    inXQ.EnQue(xpH);
                    xpH = inXQ.DeQue<half>();
                    AscendC::Cast(xF32, xpH, AscendC::RoundMode::CAST_NONE, hiddenSize);
                    AscendC::PipeBarrier<PIPE_V>();
                    inXQ.FreeTensor(xpH);

                    BroadcastGroups16F32(coeffF32, dGrpF32[numGroups], numGroups);
                    AscendC::Add(coeffF32, coeffF32, b1L, hiddenSize);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(coeffF32, coeffF32, xF32, hiddenSize);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(accF32, accF32, coeffF32, hiddenSize);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                AscendC::Abs(xF32, accF32, hiddenSize);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceMax<float>(maxL, xF32, workL, hiddenSize, false);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);

                float amax = maxL.GetValue(0);
                float clampedMax = (amax > 1e-8f) ? amax : 1e-8f;
                float qScale = clampedMax * (1.0f / 127.0f);
                float invQScale = 127.0f / clampedMax;
                scaleOutL.SetValue(row - rowStart, qScale);

                AscendC::Muls(accF32, accF32, invQScale, hiddenSize);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mins(accF32, accF32, 127.0f, hiddenSize);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Maxs(accF32, accF32, -127.0f, hiddenSize);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(qHalfL, accF32, AscendC::RoundMode::CAST_NONE, hiddenSize);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::LocalTensor<int8_t> oI8 = outQ.AllocTensor<int8_t>();
                AscendC::Cast(oI8, qHalfL, AscendC::RoundMode::CAST_ROUND, hiddenSize);
                AscendC::PipeBarrier<PIPE_V>();
                outQ.EnQue(oI8);
                oI8 = outQ.DeQue<int8_t>();
                AscendC::DataCopy(outI8Gm[rowOff], oI8, hiddenSize);
                outQ.FreeTensor(oI8);
            }

            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
            AscendC::DataCopy(scaleGm[static_cast<uint64_t>(g) * SCALAR_FLOATS], scaleOutL, SCALAR_FLOATS);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
        }
    }
}

// ===========================================================================
// Kernel 2: dflash2_grouped_conv_finish_add_norm_310p_kernel
//   Fuses:
//     conv_in[row] = x[row] * inScale   (x is FP16 from o_proj/down_proj AR)
//     conv_out = 2-tap grouped conv (side=1 from coeffs[row, 2..3, :]) in FP32
//     residual_out = residual_in + conv_out (FP32)
//     if doNorm: normed_out = RMSNorm(residual_out, normW, eps) -> FP16
// ===========================================================================
extern "C" __global__ __aicore__ void dflash2_grouped_conv_finish_add_norm_310p_kernel(
    __gm__ uint8_t* xPtr,
    __gm__ uint8_t* coeffsPtr,
    __gm__ uint8_t* base0Ptr,
    __gm__ uint8_t* base1Ptr,
    __gm__ uint8_t* resInPtr,
    __gm__ uint8_t* normWPtr,
    __gm__ uint8_t* resOutPtr,
    __gm__ uint8_t* normOutPtr,
    uint32_t numRows,
    uint32_t hiddenSize,
    uint32_t blockSize,
    float inScale,
    float eps,
    uint32_t doNorm) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    if (blockIdx >= numRows || hiddenSize == 0U || (hiddenSize % 128U) != 0U) {
        return;
    }

    const uint32_t numGroups = hiddenSize / CONV_GROUP_SIZE;
    const uint32_t bytesH16 = hiddenSize * sizeof(half);
    const uint32_t bytesH32 = hiddenSize * sizeof(float);
    const uint32_t bytesG16 = numGroups * sizeof(half);
    const uint32_t bytesG32 = numGroups * sizeof(float);
    const float invH = 1.0f / static_cast<float>(static_cast<int32_t>(hiddenSize));

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inXQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inCoeffQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inF32Q;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outResQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outNormQ;

    AscendC::TBuf<AscendC::TPosition::VECCALC> b0TBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b1TBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> nwTBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> xF32TBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> coeffF32TBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> accF32TBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> dGrpF32TBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workTBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sumTBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scalarTBuf;

    pipe.InitBuffer(inXQ, 1, bytesH16);
    pipe.InitBuffer(inCoeffQ, 1, 2U * bytesG16);
    pipe.InitBuffer(inF32Q, 1, bytesH32);
    pipe.InitBuffer(outResQ, 1, bytesH32);
    if (doNorm != 0U) {
        pipe.InitBuffer(outNormQ, 1, bytesH16);
        pipe.InitBuffer(nwTBuf, bytesH32);
        pipe.InitBuffer(workTBuf, WORK_FLOATS * sizeof(float));
        pipe.InitBuffer(sumTBuf, SCALAR_FLOATS * sizeof(float));
        pipe.InitBuffer(scalarTBuf, SCALAR_FLOATS * sizeof(float));
    }
    pipe.InitBuffer(b0TBuf, bytesH32);
    pipe.InitBuffer(b1TBuf, bytesH32);
    pipe.InitBuffer(xF32TBuf, bytesH32);
    pipe.InitBuffer(coeffF32TBuf, bytesH32);
    pipe.InitBuffer(accF32TBuf, bytesH32);
    pipe.InitBuffer(dGrpF32TBuf, 2U * bytesG32);

    AscendC::LocalTensor<float> b0L = b0TBuf.Get<float>();
    AscendC::LocalTensor<float> b1L = b1TBuf.Get<float>();
    AscendC::LocalTensor<float> xF32 = xF32TBuf.Get<float>();
    AscendC::LocalTensor<float> coeffF32 = coeffF32TBuf.Get<float>();
    AscendC::LocalTensor<float> accF32 = accF32TBuf.Get<float>();
    AscendC::LocalTensor<float> dGrpF32 = dGrpF32TBuf.Get<float>();

    AscendC::GlobalTensor<half> xGm;
    AscendC::GlobalTensor<half> coeffsGm;
    AscendC::GlobalTensor<float> base0Gm;
    AscendC::GlobalTensor<float> base1Gm;
    AscendC::GlobalTensor<float> resInGm;
    AscendC::GlobalTensor<float> normWGm;
    AscendC::GlobalTensor<float> resOutGm;
    AscendC::GlobalTensor<half> normOutGm;

    xGm.SetGlobalBuffer((__gm__ half*)xPtr, static_cast<uint64_t>(numRows) * hiddenSize);
    coeffsGm.SetGlobalBuffer((__gm__ half*)coeffsPtr, static_cast<uint64_t>(numRows) * 4U * numGroups);
    base0Gm.SetGlobalBuffer((__gm__ float*)base0Ptr, hiddenSize);
    base1Gm.SetGlobalBuffer((__gm__ float*)base1Ptr, hiddenSize);
    resInGm.SetGlobalBuffer((__gm__ float*)resInPtr, static_cast<uint64_t>(numRows) * hiddenSize);
    resOutGm.SetGlobalBuffer((__gm__ float*)resOutPtr, static_cast<uint64_t>(numRows) * hiddenSize);
    if (doNorm != 0U) {
        normWGm.SetGlobalBuffer((__gm__ float*)normWPtr, hiddenSize);
        normOutGm.SetGlobalBuffer((__gm__ half*)normOutPtr, static_cast<uint64_t>(numRows) * hiddenSize);
    }

    // Load base0, base1, and normW ONCE per core.
    {
        AscendC::LocalTensor<float> tmp = inF32Q.AllocTensor<float>();
        AscendC::DataCopy(tmp, base0Gm, hiddenSize);
        inF32Q.EnQue(tmp);
        tmp = inF32Q.DeQue<float>();
        AscendC::Adds(b0L, tmp, 0.0f, hiddenSize);
        AscendC::PipeBarrier<PIPE_V>();
        inF32Q.FreeTensor(tmp);

        tmp = inF32Q.AllocTensor<float>();
        AscendC::DataCopy(tmp, base1Gm, hiddenSize);
        inF32Q.EnQue(tmp);
        tmp = inF32Q.DeQue<float>();
        AscendC::Adds(b1L, tmp, 0.0f, hiddenSize);
        AscendC::PipeBarrier<PIPE_V>();
        inF32Q.FreeTensor(tmp);

        if (doNorm != 0U) {
            AscendC::LocalTensor<float> nwL = nwTBuf.Get<float>();
            tmp = inF32Q.AllocTensor<float>();
            AscendC::DataCopy(tmp, normWGm, hiddenSize);
            inF32Q.EnQue(tmp);
            tmp = inF32Q.DeQue<float>();
            AscendC::Adds(nwL, tmp, 0.0f, hiddenSize);
            AscendC::PipeBarrier<PIPE_V>();
            inF32Q.FreeTensor(tmp);
        }
    }

    for (uint32_t row = blockIdx; row < numRows; row += blockNum) {
        const uint32_t posInBlock = row % blockSize;
        const uint64_t rowOff = static_cast<uint64_t>(row) * hiddenSize;
        // side=1 starts at offset +2*numGroups inside [row, 4, numGroups]
        const uint64_t coeffOff = (static_cast<uint64_t>(row) * 4U + 2U) * numGroups;

        AscendC::LocalTensor<half> cH = inCoeffQ.AllocTensor<half>();
        AscendC::DataCopy(cH, coeffsGm[coeffOff], 2U * numGroups);
        inCoeffQ.EnQue(cH);
        cH = inCoeffQ.DeQue<half>();
        AscendC::Cast(dGrpF32, cH, AscendC::RoundMode::CAST_NONE, 2U * numGroups);
        AscendC::PipeBarrier<PIPE_V>();
        inCoeffQ.FreeTensor(cH);

        // Tap 0: (b0 + delta0) * (x[row] * inScale)
        AscendC::LocalTensor<half> xH = inXQ.AllocTensor<half>();
        AscendC::DataCopy(xH, xGm[rowOff], hiddenSize);
        inXQ.EnQue(xH);
        xH = inXQ.DeQue<half>();
        AscendC::Cast(xF32, xH, AscendC::RoundMode::CAST_NONE, hiddenSize);
        AscendC::PipeBarrier<PIPE_V>();
        inXQ.FreeTensor(xH);
        if (inScale != 1.0f) {
            AscendC::Muls(xF32, xF32, inScale, hiddenSize);
            AscendC::PipeBarrier<PIPE_V>();
        }

        BroadcastGroups16F32(coeffF32, dGrpF32[0], numGroups);
        AscendC::Add(coeffF32, coeffF32, b0L, hiddenSize);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(accF32, coeffF32, xF32, hiddenSize);
        AscendC::PipeBarrier<PIPE_V>();

        // Tap 1: += (b1 + delta1) * (x[row - 1] * inScale)
        if (posInBlock > 0U) {
            const uint64_t prevOff = static_cast<uint64_t>(row - 1U) * hiddenSize;
            AscendC::LocalTensor<half> xpH = inXQ.AllocTensor<half>();
            AscendC::DataCopy(xpH, xGm[prevOff], hiddenSize);
            inXQ.EnQue(xpH);
            xpH = inXQ.DeQue<half>();
            AscendC::Cast(xF32, xpH, AscendC::RoundMode::CAST_NONE, hiddenSize);
            AscendC::PipeBarrier<PIPE_V>();
            inXQ.FreeTensor(xpH);
            if (inScale != 1.0f) {
                AscendC::Muls(xF32, xF32, inScale, hiddenSize);
                AscendC::PipeBarrier<PIPE_V>();
            }

            BroadcastGroups16F32(coeffF32, dGrpF32[numGroups], numGroups);
            AscendC::Add(coeffF32, coeffF32, b1L, hiddenSize);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(coeffF32, coeffF32, xF32, hiddenSize);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(accF32, accF32, coeffF32, hiddenSize);
            AscendC::PipeBarrier<PIPE_V>();
        }

        // Residual add in FP32: accF32 = residual_in + conv_out
        AscendC::LocalTensor<float> rIn = inF32Q.AllocTensor<float>();
        AscendC::DataCopy(rIn, resInGm[rowOff], hiddenSize);
        inF32Q.EnQue(rIn);
        rIn = inF32Q.DeQue<float>();
        AscendC::Add(accF32, accF32, rIn, hiddenSize);
        AscendC::PipeBarrier<PIPE_V>();
        inF32Q.FreeTensor(rIn);

        // Write updated FP32 residual
        AscendC::LocalTensor<float> rOut = outResQ.AllocTensor<float>();
        AscendC::Adds(rOut, accF32, 0.0f, hiddenSize);
        AscendC::PipeBarrier<PIPE_V>();
        outResQ.EnQue(rOut);
        rOut = outResQ.DeQue<float>();
        AscendC::DataCopy(resOutGm[rowOff], rOut, hiddenSize);
        outResQ.FreeTensor(rOut);

        if (doNorm != 0U) {
            AscendC::LocalTensor<float> nwL = nwTBuf.Get<float>();
            AscendC::LocalTensor<float> workL = workTBuf.Get<float>();
            AscendC::LocalTensor<float> sumL = sumTBuf.Get<float>();
            AscendC::LocalTensor<float> scalarL = scalarTBuf.Get<float>();

            AscendC::Mul(xF32, accF32, accF32, hiddenSize);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceSum<float>(sumL, xF32, workL, hiddenSize);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            float meanSq = sumL.GetValue(0) * invH;
            float invRms = ComputeScalarRsqrtF32(meanSq + eps, scalarL);

            AscendC::Muls(accF32, accF32, invRms, hiddenSize);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(accF32, accF32, nwL, hiddenSize);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::LocalTensor<half> nOut = outNormQ.AllocTensor<half>();
            AscendC::Cast(nOut, accF32, AscendC::RoundMode::CAST_NONE, hiddenSize);
            AscendC::PipeBarrier<PIPE_V>();
            outNormQ.EnQue(nOut);
            nOut = outNormQ.DeQue<half>();
            AscendC::DataCopy(normOutGm[rowOff], nOut, hiddenSize);
            outNormQ.FreeTensor(nOut);
        }
    }
}

// ===========================================================================
// Kernel 3: dflash2_swiglu_quant_310p_kernel
//   Input : guPtr [numRows, 2 * interDim] FP16 (gate = [:, :M], up = [:, M:])
//   Output:
//     emitQuant == 1: outPtr [numRows, M] INT8 + scalePtr [numRows] FP32
//                     (exact FP32 silu(gate)*up -> dynamic INT8, full FP32 range!)
//     emitQuant == 0: outPtr [numRows, M] FP16 = (silu(gate)*up * invMidScale).fp16
// ===========================================================================
extern "C" __global__ __aicore__ void dflash2_swiglu_quant_310p_kernel(
    __gm__ uint8_t* guPtr,
    __gm__ uint8_t* outPtr,
    __gm__ uint8_t* scalePtr,
    uint32_t numRows,
    uint32_t interDim,
    float invMidScale,
    uint32_t emitQuant) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    if (blockIdx >= numRows || interDim == 0U || (interDim % 64U) != 0U) {
        return;
    }

    const uint32_t bytesM16 = interDim * sizeof(half);
    const uint32_t bytesM32 = interDim * sizeof(float);
    const uint32_t numChunks8 = (numRows + SCALAR_FLOATS - 1U) / SCALAR_FLOATS;
    if (emitQuant != 0U && blockIdx >= numChunks8) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gateTBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> upTBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpTBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workTBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maxTBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scaleOutTBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> qHalfTBuf;

    pipe.InitBuffer(inQ, 1, bytesM16);
    pipe.InitBuffer(outQ, 1, (emitQuant != 0U) ? (interDim * sizeof(int8_t)) : bytesM16);
    pipe.InitBuffer(gateTBuf, bytesM32);
    pipe.InitBuffer(upTBuf, bytesM32);
    pipe.InitBuffer(tmpTBuf, bytesM32);
    if (emitQuant != 0U) {
        pipe.InitBuffer(workTBuf, WORK_FLOATS * sizeof(float));
        pipe.InitBuffer(maxTBuf, SCALAR_FLOATS * sizeof(float));
        pipe.InitBuffer(scaleOutTBuf, SCALAR_FLOATS * sizeof(float));
        pipe.InitBuffer(qHalfTBuf, bytesM16);
    }

    AscendC::LocalTensor<float> gateF32 = gateTBuf.Get<float>();
    AscendC::LocalTensor<float> upF32 = upTBuf.Get<float>();
    AscendC::LocalTensor<float> tmpF32 = tmpTBuf.Get<float>();

    AscendC::GlobalTensor<half> guGm;
    AscendC::GlobalTensor<half> outH16Gm;
    AscendC::GlobalTensor<int8_t> outI8Gm;
    AscendC::GlobalTensor<float> scaleGm;

    guGm.SetGlobalBuffer((__gm__ half*)guPtr, static_cast<uint64_t>(numRows) * 2U * interDim);
    if (emitQuant != 0U) {
        outI8Gm.SetGlobalBuffer((__gm__ int8_t*)outPtr, static_cast<uint64_t>(numRows) * interDim);
        scaleGm.SetGlobalBuffer((__gm__ float*)scalePtr, static_cast<uint64_t>(numChunks8) * SCALAR_FLOATS);
    } else {
        outH16Gm.SetGlobalBuffer((__gm__ half*)outPtr, static_cast<uint64_t>(numRows) * interDim);
    }

    if (emitQuant == 0U) {
        for (uint32_t row = blockIdx; row < numRows; row += blockNum) {
            const uint64_t gateOff = static_cast<uint64_t>(row) * 2U * interDim;
            const uint64_t upOff = gateOff + interDim;
            const uint64_t outOff = static_cast<uint64_t>(row) * interDim;

            AscendC::LocalTensor<half> gH = inQ.AllocTensor<half>();
            AscendC::DataCopy(gH, guGm[gateOff], interDim);
            inQ.EnQue(gH);
            gH = inQ.DeQue<half>();
            AscendC::Cast(gateF32, gH, AscendC::RoundMode::CAST_NONE, interDim);
            AscendC::PipeBarrier<PIPE_V>();
            inQ.FreeTensor(gH);

            AscendC::LocalTensor<half> uH = inQ.AllocTensor<half>();
            AscendC::DataCopy(uH, guGm[upOff], interDim);
            inQ.EnQue(uH);
            uH = inQ.DeQue<half>();
            AscendC::Cast(upF32, uH, AscendC::RoundMode::CAST_NONE, interDim);
            AscendC::PipeBarrier<PIPE_V>();
            inQ.FreeTensor(uH);

            AscendC::Muls(tmpF32, gateF32, -1.0f, interDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(tmpF32, tmpF32, 40.0f, interDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(tmpF32, tmpF32, -40.0f, interDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(tmpF32, tmpF32, interDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(tmpF32, tmpF32, 1.0f, interDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Reciprocal(tmpF32, tmpF32, interDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(gateF32, gateF32, tmpF32, interDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(gateF32, gateF32, upF32, interDim);
            AscendC::PipeBarrier<PIPE_V>();

            if (invMidScale != 1.0f) {
                AscendC::Muls(gateF32, gateF32, invMidScale, interDim);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::LocalTensor<half> oH = outQ.AllocTensor<half>();
            AscendC::Cast(oH, gateF32, AscendC::RoundMode::CAST_NONE, interDim);
            AscendC::PipeBarrier<PIPE_V>();
            outQ.EnQue(oH);
            oH = outQ.DeQue<half>();
            AscendC::DataCopy(outH16Gm[outOff], oH, interDim);
            outQ.FreeTensor(oH);
        }
    } else {
        AscendC::LocalTensor<float> workL = workTBuf.Get<float>();
        AscendC::LocalTensor<float> maxL = maxTBuf.Get<float>();
        AscendC::LocalTensor<float> scaleOutL = scaleOutTBuf.Get<float>();
        AscendC::LocalTensor<half> qHalfL = qHalfTBuf.Get<half>();

        for (uint32_t g = blockIdx; g < numChunks8; g += blockNum) {
            const uint32_t rowStart = g * SCALAR_FLOATS;
            const uint32_t rowEnd = (rowStart + SCALAR_FLOATS < numRows) ? (rowStart + SCALAR_FLOATS) : numRows;
            AscendC::Duplicate<float>(scaleOutL, 0.0f, SCALAR_FLOATS);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);

            for (uint32_t row = rowStart; row < rowEnd; ++row) {
                const uint64_t gateOff = static_cast<uint64_t>(row) * 2U * interDim;
                const uint64_t upOff = gateOff + interDim;
                const uint64_t outOff = static_cast<uint64_t>(row) * interDim;

                AscendC::LocalTensor<half> gH = inQ.AllocTensor<half>();
                AscendC::DataCopy(gH, guGm[gateOff], interDim);
                inQ.EnQue(gH);
                gH = inQ.DeQue<half>();
                AscendC::Cast(gateF32, gH, AscendC::RoundMode::CAST_NONE, interDim);
                AscendC::PipeBarrier<PIPE_V>();
                inQ.FreeTensor(gH);

                AscendC::LocalTensor<half> uH = inQ.AllocTensor<half>();
                AscendC::DataCopy(uH, guGm[upOff], interDim);
                inQ.EnQue(uH);
                uH = inQ.DeQue<half>();
                AscendC::Cast(upF32, uH, AscendC::RoundMode::CAST_NONE, interDim);
                AscendC::PipeBarrier<PIPE_V>();
                inQ.FreeTensor(uH);

                AscendC::Muls(tmpF32, gateF32, -1.0f, interDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mins(tmpF32, tmpF32, 40.0f, interDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Maxs(tmpF32, tmpF32, -40.0f, interDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(tmpF32, tmpF32, interDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(tmpF32, tmpF32, 1.0f, interDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Reciprocal(tmpF32, tmpF32, interDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(gateF32, gateF32, tmpF32, interDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(gateF32, gateF32, upF32, interDim);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Abs(tmpF32, gateF32, interDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceMax<float>(maxL, tmpF32, workL, interDim, false);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);

                float amax = maxL.GetValue(0);
                float clampedMax = (amax > 1e-8f) ? amax : 1e-8f;
                float qScale = clampedMax * (1.0f / 127.0f);
                float invQScale = 127.0f / clampedMax;
                scaleOutL.SetValue(row - rowStart, qScale);

                AscendC::Muls(gateF32, gateF32, invQScale, interDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mins(gateF32, gateF32, 127.0f, interDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Maxs(gateF32, gateF32, -127.0f, interDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(qHalfL, gateF32, AscendC::RoundMode::CAST_NONE, interDim);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::LocalTensor<int8_t> oI8 = outQ.AllocTensor<int8_t>();
                AscendC::Cast(oI8, qHalfL, AscendC::RoundMode::CAST_ROUND, interDim);
                AscendC::PipeBarrier<PIPE_V>();
                outQ.EnQue(oI8);
                oI8 = outQ.DeQue<int8_t>();
                AscendC::DataCopy(outI8Gm[outOff], oI8, interDim);
                outQ.FreeTensor(oI8);
            }

            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
            AscendC::DataCopy(scaleGm[static_cast<uint64_t>(g) * SCALAR_FLOATS], scaleOutL, SCALAR_FLOATS);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
        }
    }
}

// ===========================================================================
// Kernel 4: dflash2_selector_walk_310p_kernel
//   Single-launch NPU 7-step DFlash2 CandidateSelector bigram path walk.
//   Inputs:
//     candIdsPtr : [B, S, K] int32
//     scoresPtr  : [B, S, K, K] float32
//     topKPtr    : [B] int32 (<=0 or >=K => no top_k)
//     floatMeta  : [0..B-1]: invTemp (0.0 => greedy)
//                  [B..2B-1]: topP (1.0 => no top_p)
//                  [2B..2B+B*S-1]: uWalk [B, S] uniform in [0, 1)
//   Outputs:
//     draftToksOut  : [B, S] int32
//     draftProbsOut : [B, S, K] float32
//     isProbOut     : [B] int32 (0 or 1)
// ===========================================================================
extern "C" __global__ __aicore__ void dflash2_selector_walk_310p_kernel(
    __gm__ uint8_t* candIdsPtr,
    __gm__ uint8_t* scoresPtr,
    __gm__ uint8_t* topKPtr,
    __gm__ uint8_t* floatMetaPtr,
    __gm__ uint8_t* draftToksOutPtr,
    __gm__ uint8_t* draftProbsOutPtr,
    __gm__ uint8_t* isProbOutPtr,
    uint32_t batchSize,
    uint32_t numSteps,
    uint32_t topKWidth) {
    if (AscendC::GetBlockIdx() != 0U) return;
    if (batchSize == 0U || numSteps == 0U || topKWidth == 0U || topKWidth > MAX_SPARSE_K) return;

    const uint32_t K = topKWidth;
    const uint32_t kAligned = (K + 7U) & ~7U;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> shiftTBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> expTBuf;
    pipe.InitBuffer(shiftTBuf, MAX_SPARSE_K * sizeof(float));
    pipe.InitBuffer(expTBuf, MAX_SPARSE_K * sizeof(float));
    AscendC::LocalTensor<float> shiftBuf = shiftTBuf.Get<float>();
    AscendC::LocalTensor<float> expBuf = expTBuf.Get<float>();

    AscendC::GlobalTensor<int32_t> candIdsGm;
    AscendC::GlobalTensor<float> scoresGm;
    AscendC::GlobalTensor<int32_t> topKGm;
    AscendC::GlobalTensor<float> floatMetaGm;
    AscendC::GlobalTensor<int32_t> draftToksGm;
    AscendC::GlobalTensor<float> draftProbsGm;
    AscendC::GlobalTensor<int32_t> isProbGm;

    candIdsGm.SetGlobalBuffer((__gm__ int32_t*)candIdsPtr, static_cast<uint64_t>(batchSize) * numSteps * K);
    scoresGm.SetGlobalBuffer((__gm__ float*)scoresPtr, static_cast<uint64_t>(batchSize) * numSteps * K * K);
    topKGm.SetGlobalBuffer((__gm__ int32_t*)topKPtr, batchSize);
    floatMetaGm.SetGlobalBuffer((__gm__ float*)floatMetaPtr, 2U * batchSize + batchSize * numSteps);
    draftToksGm.SetGlobalBuffer((__gm__ int32_t*)draftToksOutPtr, static_cast<uint64_t>(batchSize) * numSteps);
    draftProbsGm.SetGlobalBuffer((__gm__ float*)draftProbsOutPtr, static_cast<uint64_t>(batchSize) * numSteps * K);
    isProbGm.SetGlobalBuffer((__gm__ int32_t*)isProbOutPtr, batchSize);

    const uint32_t topPOff = batchSize;
    const uint32_t uBase = 2U * batchSize;

    for (uint32_t b = 0U; b < batchSize; ++b) {
        const float invTemp = floatMetaGm.GetValue(b);
        const bool isProb = (invTemp > 0.0f);
        const int32_t reqK = topKGm.GetValue(b);
        const float reqTopP = floatMetaGm.GetValue(topPOff + b);
        isProbGm.SetValue(b, isProb ? 1 : 0);

        uint32_t prev = 0U;
        for (uint32_t s = 0U; s < numSteps; ++s) {
            const uint64_t scoreBase = ((static_cast<uint64_t>(b) * numSteps + s) * K + prev) * K;
            const uint64_t candBase = (static_cast<uint64_t>(b) * numSteps + s) * K;
            const uint64_t outTokOff = static_cast<uint64_t>(b) * numSteps + s;

            float rowSc[MAX_SPARSE_K];
            float maxVal = -1e38f;
            uint32_t bestCol = 0U;
            for (uint32_t c = 0U; c < K; ++c) {
                float v = scoresGm.GetValue(scoreBase + c);
                rowSc[c] = v;
                if (c == 0U || v > maxVal) {
                    maxVal = v;
                    bestCol = c;
                }
            }

            if (!isProb) {
                for (uint32_t c = 0U; c < K; ++c) {
                    draftProbsGm.SetValue(candBase + c, 0.0f);
                }
                draftToksGm.SetValue(outTokOff, candIdsGm.GetValue(candBase + bestCol));
                prev = bestCol;
                continue;
            }

            // Probabilistic path: scale by invTemp -> UB Exp -> softmax -> top_k/top_p -> sample
            float maxScaled = maxVal * invTemp;
            for (uint32_t c = 0U; c < K; ++c) {
                float d = rowSc[c] * invTemp - maxScaled;
                if (d < -80.0f) d = -80.0f;
                shiftBuf.SetValue(c, d);
            }
            for (uint32_t c = K; c < kAligned; ++c) {
                shiftBuf.SetValue(c, -80.0f);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::Exp(expBuf, shiftBuf, kAligned);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

            float probs[MAX_SPARSE_K];
            float z = 0.0f;
            for (uint32_t c = 0U; c < K; ++c) {
                float e = expBuf.GetValue(c);
                probs[c] = e;
                z += e;
            }
            if (z > 0.0f) {
                float invZ = 1.0f / z;
                for (uint32_t c = 0U; c < K; ++c) probs[c] *= invZ;
            } else {
                float unif = 1.0f / static_cast<float>(static_cast<int32_t>(K));
                for (uint32_t c = 0U; c < K; ++c) probs[c] = unif;
            }

            const bool needTopK = (reqK > 0) && (static_cast<uint32_t>(reqK) < K);
            const bool needTopP = (reqTopP < 1.0f - 1e-6f) && (K > 1U);
            if (needTopK || needTopP) {
                // Insertion sort indices by ascending probs (matches filter_and_sample_candidates_310p)
                uint32_t ord[MAX_SPARSE_K];
                for (uint32_t c = 0U; c < K; ++c) ord[c] = c;
                for (uint32_t i = 1U; i < K; ++i) {
                    uint32_t key = ord[i];
                    float pv = probs[key];
                    int32_t j = static_cast<int32_t>(i) - 1;
                    while (j >= 0 && probs[ord[j]] > pv) {
                        ord[j + 1] = ord[j];
                        --j;
                    }
                    ord[j + 1] = key;
                }
                float cutoff = -1.0f;
                if (needTopK) {
                    uint32_t kk = static_cast<uint32_t>(reqK);
                    float tkCut = probs[ord[K - kk]];
                    if (tkCut > cutoff) cutoff = tkCut;
                }
                if (needTopP) {
                    float thresh = 1.0f - reqTopP;
                    float cum = 0.0f;
                    uint32_t dropCnt = 0U;
                    for (uint32_t i = 0U; i < K - 1U; ++i) {
                        cum += probs[ord[i]];
                        if (cum <= thresh) {
                            dropCnt = i + 1U;
                        } else {
                            break;
                        }
                    }
                    float tpCut = probs[ord[dropCnt]];
                    if (tpCut > cutoff) cutoff = tpCut;
                }
                if (cutoff > 0.0f) {
                    float keptSum = 0.0f;
                    for (uint32_t c = 0U; c < K; ++c) {
                        if (probs[c] < cutoff) {
                            probs[c] = 0.0f;
                        } else {
                            keptSum += probs[c];
                        }
                    }
                    if (keptSum > 0.0f) {
                        float invKs = 1.0f / keptSum;
                        for (uint32_t c = 0U; c < K; ++c) probs[c] *= invKs;
                    }
                }
            }

            // Write normalized draft_probs[b, s, :] and sample col via uWalk[b, s]
            float u = floatMetaGm.GetValue(uBase + outTokOff);
            float cdf = 0.0f;
            uint32_t chosenCol = bestCol;
            bool picked = false;
            for (uint32_t c = 0U; c < K; ++c) {
                float p = probs[c];
                draftProbsGm.SetValue(candBase + c, p);
                if (!picked && p > 0.0f) {
                    chosenCol = c;
                    cdf += p;
                    if (u < cdf) {
                        picked = true;
                    }
                }
            }
            draftToksGm.SetValue(outTokOff, candIdsGm.GetValue(candBase + chosenCol));
            prev = chosenCol;
        }
    }

    FlushScalarRange(draftToksGm, batchSize * numSteps);
    FlushScalarRange(draftProbsGm, batchSize * numSteps * K);
    FlushScalarRange(isProbGm, batchSize);
}

// ===========================================================================
// Kernel 5: dflash2_sampling_topk_reject_310p_kernel
//   Supports:
//     - Regime 1 (useTopPProbe==0): bounded top_k <= 256 (exact K-way merge)
//     - Regime 2A (useTopPProbe==1): unbounded top_k + top_p/min_p with exact
//       global Z tail-mass certificate (writes fallbackFlag[0]=1 if uncovered)
//     - Lossless SparseDraftProbs (hasSparseDraft==1, sparseK <= 32):
//       accept iff u_acc * q_draft < p_target, residual max(0, p_target - q_draft)
//     - Automatic per-row fallback to one-hot Leviathan if !sparseValid or
//       sparseDraftTok != draftTok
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
//   [3*numReqs .. 3*numReqs + U - 1]       : u_accept[numReqs * width]
//   [3*numReqs + U .. 3*numReqs + 2*U - 1] : u_sample[numReqs * width]
// ===========================================================================
extern "C" __global__ __aicore__ void dflash2_sampling_topk_reject_310p_kernel(
    __gm__ uint8_t* gatheredPtr,
    __gm__ uint8_t* sampledInputsPtr,
    __gm__ uint8_t* intMetaPtr,
    __gm__ uint8_t* floatMetaPtr,
    __gm__ uint8_t* sparseCandIdsPtr,
    __gm__ uint8_t* sparseCandProbsPtr,
    __gm__ uint8_t* sparseDraftToksPtr,
    __gm__ uint8_t* sparseValidPtr,
    __gm__ uint8_t* rankStatsPtr,
    __gm__ uint8_t* sampledOutPtr,
    __gm__ uint8_t* numSampledOutPtr,
    __gm__ uint8_t* numRejectedOutPtr,
    __gm__ uint8_t* packedDevOutPtr,
    __gm__ uint8_t* fallbackFlagOutPtr,
    uint32_t tpSize,
    uint32_t numRows,
    uint32_t kEff,
    uint32_t numReqs,
    uint32_t numSpecSteps,
    uint32_t hasSpec,
    uint32_t vocabSize,
    uint32_t hasSparseDraft,
    uint32_t sparseK,
    uint32_t useTopPProbe) {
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
    AscendC::TBuf<AscendC::TPosition::VECCALC> resTBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> idsTBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scalarTBuf;
    pipe.InitBuffer(scaledTBuf, MAX_TOPK_CAND * sizeof(float));
    pipe.InitBuffer(shiftedTBuf, MAX_TOPK_CAND * sizeof(float));
    pipe.InitBuffer(probsTBuf, MAX_TOPK_CAND * sizeof(float));
    pipe.InitBuffer(resTBuf, MAX_TOPK_CAND * sizeof(float));
    pipe.InitBuffer(idsTBuf, MAX_TOPK_CAND * sizeof(int32_t));
    pipe.InitBuffer(scalarTBuf, SCALAR_FLOATS * sizeof(float));

    AscendC::LocalTensor<float> scaledBuf = scaledTBuf.Get<float>();
    AscendC::LocalTensor<float> shiftedBuf = shiftedTBuf.Get<float>();
    AscendC::LocalTensor<float> probsBuf = probsTBuf.Get<float>();
    AscendC::LocalTensor<float> resBuf = resTBuf.Get<float>();
    AscendC::LocalTensor<int32_t> idsBuf = idsTBuf.Get<int32_t>();
    AscendC::LocalTensor<float> scalarBuf = scalarTBuf.Get<float>();

    AscendC::GlobalTensor<float> gatheredGm;
    AscendC::GlobalTensor<int32_t> sampledInputsGm;
    AscendC::GlobalTensor<int32_t> intMetaGm;
    AscendC::GlobalTensor<float> floatMetaGm;
    AscendC::GlobalTensor<int32_t> sparseCandIdsGm;
    AscendC::GlobalTensor<float> sparseCandProbsGm;
    AscendC::GlobalTensor<int32_t> sparseDraftToksGm;
    AscendC::GlobalTensor<int32_t> sparseValidGm;
    AscendC::GlobalTensor<float> rankStatsGm;
    AscendC::GlobalTensor<int32_t> sampledOutGm;
    AscendC::GlobalTensor<int32_t> numSampledOutGm;
    AscendC::GlobalTensor<int32_t> numRejectedOutGm;
    AscendC::GlobalTensor<int32_t> packedDevGm;
    AscendC::GlobalTensor<int32_t> fallbackFlagGm;

    gatheredGm.SetGlobalBuffer((__gm__ float*)gatheredPtr,
                               static_cast<uint64_t>(tpSize) * numRows * kEff * 2U);
    if (hasSpec != 0U && sampledInputsPtr != nullptr) {
        sampledInputsGm.SetGlobalBuffer((__gm__ int32_t*)sampledInputsPtr, numRows);
    }
    intMetaGm.SetGlobalBuffer((__gm__ int32_t*)intMetaPtr, 3U * numReqs + 1U);
    floatMetaGm.SetGlobalBuffer((__gm__ float*)floatMetaPtr, 3U * numReqs + 2U * uTotal);
    const bool sparseEnabled =
        (hasSparseDraft != 0U && sparseK > 0U && sparseK <= MAX_SPARSE_K &&
         sparseCandIdsPtr != nullptr && sparseCandProbsPtr != nullptr &&
         sparseDraftToksPtr != nullptr && sparseValidPtr != nullptr);
    if (sparseEnabled) {
        sparseCandIdsGm.SetGlobalBuffer((__gm__ int32_t*)sparseCandIdsPtr, static_cast<uint64_t>(numRows) * sparseK);
        sparseCandProbsGm.SetGlobalBuffer((__gm__ float*)sparseCandProbsPtr, static_cast<uint64_t>(numRows) * sparseK);
        sparseDraftToksGm.SetGlobalBuffer((__gm__ int32_t*)sparseDraftToksPtr, numRows);
        sparseValidGm.SetGlobalBuffer((__gm__ int32_t*)sparseValidPtr, numRows);
    }
    if (useTopPProbe != 0U && rankStatsPtr != nullptr) {
        rankStatsGm.SetGlobalBuffer((__gm__ float*)rankStatsPtr, static_cast<uint64_t>(tpSize) * numRows * 2U);
    }
    sampledOutGm.SetGlobalBuffer((__gm__ int32_t*)sampledOutPtr, static_cast<uint64_t>(numReqs) * width);
    numSampledOutGm.SetGlobalBuffer((__gm__ int32_t*)numSampledOutPtr, numReqs);
    numRejectedOutGm.SetGlobalBuffer((__gm__ int32_t*)numRejectedOutPtr, numReqs);
    const bool writePacked = (packedDevOutPtr != nullptr);
    const uint32_t packedHead = numReqs * width;
    if (writePacked) {
        packedDevGm.SetGlobalBuffer((__gm__ int32_t*)packedDevOutPtr, packedHead + 2U * numReqs);
    }
    const bool hasFallbackFlag = (fallbackFlagOutPtr != nullptr);
    if (hasFallbackFlag) {
        fallbackFlagGm.SetGlobalBuffer((__gm__ int32_t*)fallbackFlagOutPtr, 1U);
        fallbackFlagGm.SetValue(0U, 0);
    }

    const uint32_t topKOff = numReqs + 1U;
    const uint32_t chunkedOff = 2U * numReqs + 1U;
    const uint32_t topPOff = numReqs;
    const uint32_t logMinPOff = 2U * numReqs;
    const uint32_t uAccBase = 3U * numReqs;
    const uint32_t uSampBase = 3U * numReqs + uTotal;

    int32_t needFallback = 0;

    for (uint32_t b = 0U; b < numReqs; ++b) {
        for (uint32_t j = 0U; j < width; ++j) {
            sampledOutGm.SetValue(b * width + j, -1);
            if (writePacked) packedDevGm.SetValue(b * width + j, -1);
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
#if QWEN38_V6_BLOCK_VERIFY
        // Decide before any acceptance decisions. Partial or stale probability
        // slots must take the original path for the entire block.
        bool blockVerify = tpSize == 4U && numReqs == 1U && numRows == 8U &&
            start == 0U && end == 8U && width == 8U && isChunked == 0 &&
            !isGreedy && useTopPProbe == 0U && reqTopK == 20U && kEff == 20U &&
            sparseEnabled && sparseK == 16U;
        for (uint32_t i = 0U; blockVerify && i < 7U; ++i) {
            int32_t d = sampledInputsGm.GetValue(i + 1U);
            if (d < 0 || !sparseValidGm.GetValue(i) || sparseDraftToksGm.GetValue(i) != d) {
                blockVerify = false;
                break;
            }
            blockVerify = false;
            for (uint32_t c = i * sparseK; c < (i + 1U) * sparseK; ++c) {
                if (sparseCandIdsGm.GetValue(c) == d && sparseCandProbsGm.GetValue(c) > 0.0f) {
                    blockVerify = true;
                    break;
                }
            }
        }
        float survival = 1.0f;
        uint32_t stop = 0U;
        int32_t correction = -1;
#endif

        for (uint32_t row = start; row < loopEnd; ++row) {
            const bool isBonus = (hasSpec == 0U) || (row + 1U >= end);
            uint32_t pos = row - start;
            if (pos >= width) pos = width - 1U;
            const uint32_t uIdx = b * width + pos;
#if QWEN38_V6_BLOCK_VERIFY
            if (blockVerify && isBonus && survival < 1.0f &&
                floatMetaGm.GetValue(uAccBase + uIdx) >= survival) break;
#endif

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

            // K-way merge across TP shards.
            // In Regime 2A (useTopPProbe!=0), gathered values are already temperature-scaled,
            // and only the top-kEff elements are guaranteed to be the exact global top-kEff.
            const uint32_t mergeCap = (useTopPProbe != 0U) ? ((kEff < maxCand) ? kEff : maxCand) : maxCand;
            const float scaleFactor = (useTopPProbe != 0U) ? 1.0f : invTemp;
            uint32_t count = 0U;
            float maxScaled = 0.0f;
            float minPThresh = -1e30f;
            float kthScaled = -1e30f;

            for (uint32_t mIdx = 0U; mIdx < mergeCap; ++mIdx) {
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

                float sc = bestV * scaleFactor;
                if (mIdx == 0U) {
                    maxScaled = sc;
                    if (hasMinP) minPThresh = maxScaled + reqLogMinP;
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

                // Check Regime 2A tail-mass coverage when unbounded top_k
                float globalZ = 0.0f;
                bool useProbeZ = false;
                if (useTopPProbe != 0U && !hasTopK) {
                    if (hasMinP) {
                        // If even the smallest probed element >= minPThresh, tail might pass min_p
                        if (count == mergeCap && scaledBuf.GetValue(count - 1U) >= minPThresh) {
                            needFallback = 1;
                        }
                    } else if (reqTopP < 1.0f - 1e-6f) {
                        useProbeZ = true;
                        float rMax[MAX_TP_SIZE];
                        float rSum[MAX_TP_SIZE];
                        float gMax = -1e38f;
                        for (uint32_t r = 0U; r < tpSize; ++r) {
                            uint64_t sb = (static_cast<uint64_t>(r) * numRows + row) * 2U;
                            rMax[r] = rankStatsGm.GetValue(sb);
                            rSum[r] = rankStatsGm.GetValue(sb + 1U);
                            if (r == 0U || rMax[r] > gMax) gMax = rMax[r];
                        }
                        maxScaled = gMax;
                        for (uint32_t r = 0U; r < SCALAR_FLOATS; ++r) {
                            float d = (r < tpSize) ? (rMax[r] - gMax) : -80.0f;
                            if (d < -80.0f) d = -80.0f;
                            scalarBuf.SetValue(r, d);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                        AscendC::Exp(scalarBuf, scalarBuf, SCALAR_FLOATS);
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                        for (uint32_t r = 0U; r < tpSize; ++r) {
                            globalZ += rSum[r] * scalarBuf.GetValue(r);
                        }
                        if (!(globalZ > 0.0f)) needFallback = 1;
                    } else {
                        needFallback = 1;
                    }
                }

                // Vector Exp in UB on shifted logits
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

                float tailMass = 0.0f;
                if (useProbeZ && globalZ > 0.0f) {
                    float invZ = 1.0f / globalZ;
                    float cov = 0.0f;
                    for (uint32_t i = 0U; i < count; ++i) {
                        float p = probsBuf.GetValue(i) * invZ;
                        probsBuf.SetValue(i, p);
                        cov += p;
                    }
                    if (cov < reqTopP + 1e-5f) {
                        needFallback = 1;
                    }
                    tailMass = (cov < 1.0f) ? (1.0f - cov) : 0.0f;
                } else {
                    float z = 0.0f;
                    for (uint32_t i = 0U; i < count; ++i) z += probsBuf.GetValue(i);
                    if (z > 0.0f) {
                        float invZ = 1.0f / z;
                        for (uint32_t i = 0U; i < count; ++i) {
                            probsBuf.SetValue(i, probsBuf.GetValue(i) * invZ);
                        }
                    } else {
                        float unif = 1.0f / static_cast<float>(static_cast<int32_t>(count));
                        for (uint32_t i = 0U; i < count; ++i) probsBuf.SetValue(i, unif);
                    }
                }

                // Exact top_p filter (ascending cumsum starting at tailMass <= 1 - top_p)
                if (reqTopP < 1.0f - 1e-6f && count > 1U) {
                    float thresh = 1.0f - reqTopP;
                    float cumAsc = tailMass;
                    uint32_t keepCount = count;
                    for (uint32_t rev = count - 1U; rev >= 1U; --rev) {
                        cumAsc += probsBuf.GetValue(rev);
                        if (cumAsc <= thresh) {
                            keepCount = rev;
                        } else {
                            break;
                        }
                    }
                    if (keepCount < count || useProbeZ) {
                        count = keepCount;
                        float ps = 0.0f;
                        for (uint32_t i = 0U; i < count; ++i) ps += probsBuf.GetValue(i);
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

                bool useSparseRow = false;
                float qDraft = 0.0f;
                int32_t sIds[MAX_SPARSE_K];
                float sProbs[MAX_SPARSE_K];
                if (sparseEnabled) {
                    int32_t sValid = sparseValidGm.GetValue(row);
                    int32_t sTok = sparseDraftToksGm.GetValue(row);
                    if (sValid != 0 && sTok == draftTok) {
                        useSparseRow = true;
                        uint64_t sb = static_cast<uint64_t>(row) * sparseK;
                        for (uint32_t c = 0U; c < sparseK; ++c) {
                            int32_t cid = sparseCandIdsGm.GetValue(sb + c);
                            float cp = sparseCandProbsGm.GetValue(sb + c);
                            sIds[c] = cid;
                            sProbs[c] = cp;
                            if (cid == draftTok) {
                                qDraft += cp;
                            }
                        }
                    }
                }

                bool doAccept = useSparseRow ? ((qDraft > 0.0f) && (uAcc * qDraft < pDraft))
                                             : (uAcc < pDraft);
#if QWEN38_V6_BLOCK_VERIFY
                // Block verification (Sun et al.): w' = min(1, w*p(d)/q(d)).
                // With w' == 1 a longer prefix is certain; skip this residual.
                if (blockVerify && survival * pDraft >= qDraft) {
                    survival = 1.0f;
                    continue;
                }
                if (blockVerify) doAccept = false;
#endif
                if (doAccept) {
                    sampledOutGm.SetValue(b * width + accepted, draftTok);
                    if (writePacked) packedDevGm.SetValue(b * width + accepted, draftTok);
                    accepted += 1U;
                    continue;
                }

                // Rejected: sample from exact residual distribution!
                int32_t chosen = 0;
                if (useSparseRow) {
                    float resTotal = 0.0f;
                    for (uint32_t i = 0U; i < count; ++i) {
                        int32_t tid = idsBuf.GetValue(i);
                        float qAtT = 0.0f;
                        for (uint32_t c = 0U; c < sparseK; ++c) {
                            if (sIds[c] == tid) qAtT += sProbs[c];
                        }
#if QWEN38_V6_BLOCK_VERIFY
                        float rv = survival * probsBuf.GetValue(i) - qAtT;
#else
                        float rv = probsBuf.GetValue(i) - qAtT;
#endif
                        if (rv < 0.0f) rv = 0.0f;
                        resBuf.SetValue(i, rv);
                        resTotal += rv;
                    }
#if QWEN38_V6_BLOCK_VERIFY
                    // Retain the deepest successful stop. Given no longer stop,
                    // this one has probability R/(1-w+R), R = sum [w*p-q]+.
                    if (blockVerify) {
                        if (survival == 1.0f || uAcc * ((1.0f - survival) + resTotal) < resTotal) {
                            stop = pos;
                            correction = SampleDiscreteWeightedUB(idsBuf, resBuf, count, resTotal, uSamp);
                        }
                        survival = (survival * pDraft) / qDraft;
                        if (survival == 0.0f) break;
                        continue;
                    }
#endif
                    if (resTotal > 1e-12f) {
                        chosen = SampleDiscreteWeightedUB(idsBuf, resBuf, count, resTotal, uSamp);
                    } else {
                        chosen = SampleDiscreteFromUB(idsBuf, probsBuf, count, -1, uSamp);
                    }
                } else {
                    chosen = SampleDiscreteFromUB(idsBuf, probsBuf, count, matchIdx, uSamp);
                }

                sampledOutGm.SetValue(b * width + accepted, chosen);
                if (writePacked) packedDevGm.SetValue(b * width + accepted, chosen);
                accepted += 1U;
                break;
            }

            // Bonus or non-spec sample.
            int32_t chosen = SampleDiscreteFromUB(idsBuf, probsBuf, count, -1, uSamp);
#if QWEN38_V6_BLOCK_VERIFY
            if (blockVerify) {
                stop = pos;
                correction = chosen;
                break;
            }
#endif
            sampledOutGm.SetValue(b * width + accepted, chosen);
            if (writePacked) packedDevGm.SetValue(b * width + accepted, chosen);
            accepted += 1U;
            break;
        }

#if QWEN38_V6_BLOCK_VERIFY
        if (blockVerify) {
            for (uint32_t i = 0U; i <= stop; ++i) {
                int32_t tok = i < stop ? sampledInputsGm.GetValue(i + 1U) : correction;
                sampledOutGm.SetValue(i, tok);
                if (writePacked) packedDevGm.SetValue(i, tok);
            }
            accepted = stop + 1U;
        }
#endif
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

    if (hasFallbackFlag) {
        fallbackFlagGm.SetValue(0U, needFallback);
        FlushScalarRange(fallbackFlagGm, 1U);
    }
    FlushScalarRange(sampledOutGm, numReqs * width);
    FlushScalarRange(numSampledOutGm, numReqs);
    FlushScalarRange(numRejectedOutGm, numReqs);
    if (writePacked) {
        FlushScalarRange(packedDevGm, packedHead + 2U * numReqs);
    }
}

// ===========================================================================
// Kernel 6: dflash2_sampling_gumbel_reject_310p_kernel
//   Exact Regime 2B (plain temp > 0, top_p=1, top_k=unset) with 100% exact
//   S_in / S_out lossless SparseDraftProbs decomposition over all 248K vocab!
//
// gathered[r, row, 0 .. stride-1] where stride = 8 + (hasSparseDraft ? sparseK : 0):
//   0: local_max (scaled)
//   1: local_sum_exp
//   2: local_draft_logit (scaled, -inf if draft not in shard)
//   3: best1_val (unmasked Gumbel-Max)
//   4: best1_gidx
//   5: best_out_val (Gumbel-Max excluding S_in if sparse row else excluding draft_tok)
//   6: best_out_gidx
//   7: greedy_gidx
//   8 .. 8+sparseK-1: local scaled logit of sparseCandIds[row, c] (-inf if not in shard)
//
// floatMeta layout:
//   [0 .. U-1]     : u_accept [numReqs * width]
//   [U .. 2*U - 1] : u_sample [numReqs * width]
// ===========================================================================
extern "C" __global__ __aicore__ void dflash2_sampling_gumbel_reject_310p_kernel(
    __gm__ uint8_t* gatheredPtr,
    __gm__ uint8_t* sampledInputsPtr,
    __gm__ uint8_t* intMetaPtr,
    __gm__ uint8_t* floatMetaPtr,
    __gm__ uint8_t* sparseCandIdsPtr,
    __gm__ uint8_t* sparseCandProbsPtr,
    __gm__ uint8_t* sparseDraftToksPtr,
    __gm__ uint8_t* sparseValidPtr,
    __gm__ uint8_t* sampledOutPtr,
    __gm__ uint8_t* numSampledOutPtr,
    __gm__ uint8_t* numRejectedOutPtr,
    __gm__ uint8_t* packedDevOutPtr,
    uint32_t tpSize,
    uint32_t numRows,
    uint32_t numReqs,
    uint32_t numSpecSteps,
    uint32_t hasSpec,
    uint32_t hasSparseDraft,
    uint32_t sparseK) {
    if (AscendC::GetBlockIdx() != 0U) return;
    if (numReqs == 0U || tpSize == 0U || tpSize > MAX_TP_SIZE) return;

    const uint32_t width = (hasSpec != 0U) ? (numSpecSteps + 1U) : 1U;
    const uint32_t uTotal = numReqs * width;
    const bool sparseEnabled =
        (hasSparseDraft != 0U && sparseK > 0U && sparseK <= MAX_SPARSE_K &&
         sparseCandIdsPtr != nullptr && sparseCandProbsPtr != nullptr &&
         sparseDraftToksPtr != nullptr && sparseValidPtr != nullptr);
    const uint32_t rowStride = 8U + (sparseEnabled ? sparseK : 0U);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scalarTBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> candExpTBuf;
    pipe.InitBuffer(scalarTBuf, SCALAR_FLOATS * sizeof(float));
    pipe.InitBuffer(candExpTBuf, MAX_SPARSE_K * sizeof(float));
    AscendC::LocalTensor<float> scalarBuf = scalarTBuf.Get<float>();
    AscendC::LocalTensor<float> candExpBuf = candExpTBuf.Get<float>();

    AscendC::GlobalTensor<float> gatheredGm;
    AscendC::GlobalTensor<int32_t> sampledInputsGm;
    AscendC::GlobalTensor<int32_t> intMetaGm;
    AscendC::GlobalTensor<float> floatMetaGm;
    AscendC::GlobalTensor<int32_t> sparseCandIdsGm;
    AscendC::GlobalTensor<float> sparseCandProbsGm;
    AscendC::GlobalTensor<int32_t> sparseDraftToksGm;
    AscendC::GlobalTensor<int32_t> sparseValidGm;
    AscendC::GlobalTensor<int32_t> sampledOutGm;
    AscendC::GlobalTensor<int32_t> numSampledOutGm;
    AscendC::GlobalTensor<int32_t> numRejectedOutGm;
    AscendC::GlobalTensor<int32_t> packedDevGm;

    gatheredGm.SetGlobalBuffer((__gm__ float*)gatheredPtr,
                               static_cast<uint64_t>(tpSize) * numRows * rowStride);
    if (hasSpec != 0U && sampledInputsPtr != nullptr) {
        sampledInputsGm.SetGlobalBuffer((__gm__ int32_t*)sampledInputsPtr, numRows);
    }
    intMetaGm.SetGlobalBuffer((__gm__ int32_t*)intMetaPtr, 3U * numReqs + 1U);
    floatMetaGm.SetGlobalBuffer((__gm__ float*)floatMetaPtr, 2U * uTotal);
    if (sparseEnabled) {
        sparseCandIdsGm.SetGlobalBuffer((__gm__ int32_t*)sparseCandIdsPtr, static_cast<uint64_t>(numRows) * sparseK);
        sparseCandProbsGm.SetGlobalBuffer((__gm__ float*)sparseCandProbsPtr, static_cast<uint64_t>(numRows) * sparseK);
        sparseDraftToksGm.SetGlobalBuffer((__gm__ int32_t*)sparseDraftToksPtr, numRows);
        sparseValidGm.SetGlobalBuffer((__gm__ int32_t*)sparseValidPtr, numRows);
    }
    sampledOutGm.SetGlobalBuffer((__gm__ int32_t*)sampledOutPtr, static_cast<uint64_t>(numReqs) * width);
    numSampledOutGm.SetGlobalBuffer((__gm__ int32_t*)numSampledOutPtr, numReqs);
    numRejectedOutGm.SetGlobalBuffer((__gm__ int32_t*)numRejectedOutPtr, numReqs);
    const bool writePacked = (packedDevOutPtr != nullptr);
    const uint32_t packedHead = numReqs * width;
    if (writePacked) {
        packedDevGm.SetGlobalBuffer((__gm__ int32_t*)packedDevOutPtr, packedHead + 2U * numReqs);
    }

    const uint32_t greedyOff = numReqs + 1U;
    const uint32_t chunkedOff = 2U * numReqs + 1U;

    for (uint32_t b = 0U; b < numReqs; ++b) {
        for (uint32_t j = 0U; j < width; ++j) {
            sampledOutGm.SetValue(b * width + j, -1);
            if (writePacked) packedDevGm.SetValue(b * width + j, -1);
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
            const uint32_t uIdx = b * width + pos;

            float rMax[MAX_TP_SIZE];
            float rSum[MAX_TP_SIZE];
            float gMax = -1e38f;
            int32_t greedyId = 0;
            float best1V = -1e38f;
            int32_t sample1Id = 0;
            float bestOutV = -1e38f;
            int32_t sampleOutId = 0;
            float draftLogit = -1e38f;

            for (uint32_t r = 0U; r < tpSize; ++r) {
                uint64_t base = (static_cast<uint64_t>(r) * numRows + row) * rowStride;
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
                if (r == 0U || b2v > bestOutV) {
                    bestOutV = b2v;
                    sampleOutId = FloatToTokenId(b2i);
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

                // Compute exact globalZ across TP shards
                for (uint32_t r = 0U; r < SCALAR_FLOATS; ++r) {
                    float diff = (r < tpSize) ? (rMax[r] - gMax) : -80.0f;
                    if (diff < -80.0f) diff = -80.0f;
                    scalarBuf.SetValue(r, diff);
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
                    pDraft = ComputeScalarExpF32(draftLogit - gMax, scalarBuf) / globalZ;
                }

                bool useSparseRow = false;
                float qDraft = 0.0f;
                int32_t sIds[MAX_SPARSE_K];
                float sProbs[MAX_SPARSE_K];
                if (sparseEnabled) {
                    int32_t sValid = sparseValidGm.GetValue(row);
                    int32_t sTok = sparseDraftToksGm.GetValue(row);
                    if (sValid != 0 && sTok == draftTok) {
                        useSparseRow = true;
                        uint64_t sb = static_cast<uint64_t>(row) * sparseK;
                        for (uint32_t c = 0U; c < sparseK; ++c) {
                            int32_t cid = sparseCandIdsGm.GetValue(sb + c);
                            float cp = sparseCandProbsGm.GetValue(sb + c);
                            sIds[c] = cid;
                            sProbs[c] = cp;
                            if (cid == draftTok) qDraft += cp;
                        }
                    }
                }

                float uAcc = floatMetaGm.GetValue(uIdx);
                bool doAccept = useSparseRow ? ((qDraft > 0.0f) && (uAcc * qDraft < pDraft))
                                             : (uAcc < pDraft);
                if (doAccept) {
                    sampledOutGm.SetValue(b * width + accepted, draftTok);
                    if (writePacked) packedDevGm.SetValue(b * width + accepted, draftTok);
                    accepted += 1U;
                    continue;
                }

                // Rejected:
                int32_t chosen = sampleOutId;
                if (useSparseRow && globalZ > 0.0f) {
                    // Exact S_in / S_out residual decomposition over all 248,320 tokens!
                    const uint32_t skAligned = (sparseK + 7U) & ~7U;
                    for (uint32_t c = 0U; c < sparseK; ++c) {
                        float maxL = -1e38f;
                        for (uint32_t r = 0U; r < tpSize; ++r) {
                            uint64_t base = (static_cast<uint64_t>(r) * numRows + row) * rowStride;
                            float lv = gatheredGm.GetValue(base + 8U + c);
                            if (r == 0U || lv > maxL) maxL = lv;
                        }
                        float d = (maxL > -1e30f && maxL < 1e30f) ? (maxL - gMax) : -80.0f;
                        if (d < -80.0f) d = -80.0f;
                        candExpBuf.SetValue(c, d);
                    }
                    for (uint32_t c = sparseK; c < skAligned; ++c) {
                        candExpBuf.SetValue(c, -80.0f);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                    AscendC::Exp(candExpBuf, candExpBuf, skAligned);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

                    // Deduplicate sIds so duplicate candidate IDs are never double-counted
                    int32_t uIds[MAX_SPARSE_K];
                    float uRes[MAX_SPARSE_K];
                    uint32_t uCount = 0U;
                    float sumPIn = 0.0f;
                    float wIn = 0.0f;
                    float invZ = 1.0f / globalZ;
                    for (uint32_t c = 0U; c < sparseK; ++c) {
                        int32_t cid = sIds[c];
                        bool seen = false;
                        for (uint32_t j = 0U; j < uCount; ++j) {
                            if (uIds[j] == cid) {
                                seen = true;
                                break;
                            }
                        }
                        if (seen) continue;
                        float pC = candExpBuf.GetValue(c) * invZ;
                        float qC = 0.0f;
                        for (uint32_t k = c; k < sparseK; ++k) {
                            if (sIds[k] == cid) qC += sProbs[k];
                        }
                        sumPIn += pC;
                        float rv = pC - qC;
                        if (rv < 0.0f) rv = 0.0f;
                        uIds[uCount] = cid;
                        uRes[uCount] = rv;
                        wIn += rv;
                        uCount += 1U;
                    }
                    float wOut = 1.0f - sumPIn;
                    if (wOut < 0.0f) wOut = 0.0f;
                    float wTot = wIn + wOut;
                    if (wTot > 1e-12f) {
                        float uSamp = floatMetaGm.GetValue(uTotal + uIdx);
                        if (uSamp * wTot < wIn && wIn > 0.0f) {
                            // Sample exact discrete token inside S_in
                            float target = uSamp * wTot;
                            float cdf = 0.0f;
                            chosen = uIds[0];
                            for (uint32_t j = 0U; j < uCount; ++j) {
                                if (uRes[j] <= 0.0f) continue;
                                chosen = uIds[j];
                                cdf += uRes[j];
                                if (target < cdf) break;
                            }
                        } else {
                            chosen = sampleOutId;
                        }
                    } else {
                        chosen = sample1Id;
                    }
                }

                sampledOutGm.SetValue(b * width + accepted, chosen);
                if (writePacked) packedDevGm.SetValue(b * width + accepted, chosen);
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

// ===========================================================================
// Kernel 7: dflash2_update_last_sampled_tokens_310p_kernel
//   Single-launch async NPU update of req_states.last_sampled_tokens for
//   deferred postprocess_sampled (PR #23211).
// ===========================================================================
extern "C" __global__ __aicore__ void dflash2_update_last_sampled_tokens_310p_kernel(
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

// ===========================================================================
// C Launch Wrappers
// ===========================================================================

extern "C" int launch_dflash2_grouped_conv_prepare_310p(
    void* stream,
    void* x,
    void* coeffs,
    void* base0,
    void* base1,
    void* out,
    void* scale,
    uint32_t num_rows,
    uint32_t hidden_size,
    uint32_t block_size,
    uint32_t emit_quant) {
    if (num_rows == 0U) return 0;
    if (x == nullptr || coeffs == nullptr || base0 == nullptr || base1 == nullptr || out == nullptr) return -1;
    if (emit_quant != 0U && scale == nullptr) return -1;
    if (hidden_size == 0U || (hidden_size % 128U) != 0U || block_size == 0U) return -1;
    uint32_t tasks = (emit_quant != 0U) ? ((num_rows + SCALAR_FLOATS - 1U) / SCALAR_FLOATS) : num_rows;
    uint32_t blockDim = (tasks < MAX_310P_CORES) ? tasks : MAX_310P_CORES;
    dflash2_grouped_conv_prepare_310p_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x),
        reinterpret_cast<uint8_t*>(coeffs),
        reinterpret_cast<uint8_t*>(base0),
        reinterpret_cast<uint8_t*>(base1),
        reinterpret_cast<uint8_t*>(out),
        reinterpret_cast<uint8_t*>(scale),
        num_rows,
        hidden_size,
        block_size,
        emit_quant);
    return 0;
}

extern "C" int launch_dflash2_grouped_conv_finish_add_norm_310p(
    void* stream,
    void* x,
    void* coeffs,
    void* base0,
    void* base1,
    void* res_in,
    void* norm_w,
    void* res_out,
    void* norm_out,
    uint32_t num_rows,
    uint32_t hidden_size,
    uint32_t block_size,
    float in_scale,
    float eps,
    uint32_t do_norm) {
    if (num_rows == 0U) return 0;
    if (x == nullptr || coeffs == nullptr || base0 == nullptr || base1 == nullptr ||
        res_in == nullptr || res_out == nullptr) return -1;
    if (do_norm != 0U && (norm_w == nullptr || norm_out == nullptr)) return -1;
    if (hidden_size == 0U || (hidden_size % 128U) != 0U || block_size == 0U) return -1;
    uint32_t blockDim = (num_rows < MAX_310P_CORES) ? num_rows : MAX_310P_CORES;
    dflash2_grouped_conv_finish_add_norm_310p_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x),
        reinterpret_cast<uint8_t*>(coeffs),
        reinterpret_cast<uint8_t*>(base0),
        reinterpret_cast<uint8_t*>(base1),
        reinterpret_cast<uint8_t*>(res_in),
        reinterpret_cast<uint8_t*>(norm_w),
        reinterpret_cast<uint8_t*>(res_out),
        reinterpret_cast<uint8_t*>(norm_out),
        num_rows,
        hidden_size,
        block_size,
        in_scale,
        eps,
        do_norm);
    return 0;
}

extern "C" int launch_dflash2_swiglu_quant_310p(
    void* stream,
    void* gu,
    void* out,
    void* scale,
    uint32_t num_rows,
    uint32_t inter_dim,
    float inv_mid_scale,
    uint32_t emit_quant) {
    if (num_rows == 0U) return 0;
    if (gu == nullptr || out == nullptr) return -1;
    if (emit_quant != 0U && scale == nullptr) return -1;
    if (inter_dim == 0U || (inter_dim % 64U) != 0U) return -1;
    uint32_t tasks = (emit_quant != 0U) ? ((num_rows + SCALAR_FLOATS - 1U) / SCALAR_FLOATS) : num_rows;
    uint32_t blockDim = (tasks < MAX_310P_CORES) ? tasks : MAX_310P_CORES;
    dflash2_swiglu_quant_310p_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(gu),
        reinterpret_cast<uint8_t*>(out),
        reinterpret_cast<uint8_t*>(scale),
        num_rows,
        inter_dim,
        inv_mid_scale,
        emit_quant);
    return 0;
}

extern "C" int launch_dflash2_selector_walk_310p(
    void* stream,
    void* cand_ids,
    void* scores,
    void* top_k,
    void* float_meta,
    void* draft_toks_out,
    void* draft_probs_out,
    void* is_prob_out,
    uint32_t batch_size,
    uint32_t num_steps,
    uint32_t top_k_width) {
    if (batch_size == 0U || num_steps == 0U) return 0;
    if (top_k_width == 0U || top_k_width > MAX_SPARSE_K) return -1;
    if (cand_ids == nullptr || scores == nullptr || top_k == nullptr || float_meta == nullptr ||
        draft_toks_out == nullptr || draft_probs_out == nullptr || is_prob_out == nullptr) return -1;
    dflash2_selector_walk_310p_kernel<<<1, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(cand_ids),
        reinterpret_cast<uint8_t*>(scores),
        reinterpret_cast<uint8_t*>(top_k),
        reinterpret_cast<uint8_t*>(float_meta),
        reinterpret_cast<uint8_t*>(draft_toks_out),
        reinterpret_cast<uint8_t*>(draft_probs_out),
        reinterpret_cast<uint8_t*>(is_prob_out),
        batch_size,
        num_steps,
        top_k_width);
    return 0;
}

extern "C" int launch_dflash2_sampling_topk_reject_310p(
    void* stream,
    void* gathered,
    void* sampled_inputs,
    void* int_meta,
    void* float_meta,
    void* sparse_cand_ids,
    void* sparse_cand_probs,
    void* sparse_draft_toks,
    void* sparse_valid,
    void* rank_stats,
    void* sampled_out,
    void* num_sampled_out,
    void* num_rejected_out,
    void* packed_dev_out,
    void* fallback_flag_out,
    uint32_t tp_size,
    uint32_t num_rows,
    uint32_t k_eff,
    uint32_t num_reqs,
    uint32_t num_spec_steps,
    uint32_t has_spec,
    uint32_t vocab_size,
    uint32_t has_sparse_draft,
    uint32_t sparse_k,
    uint32_t use_topp_probe) {
    if (num_reqs == 0U) return 0;
    if (tp_size == 0U || tp_size > MAX_TP_SIZE || k_eff == 0U || tp_size * k_eff > MAX_TOPK_CAND) return -1;
    if (gathered == nullptr || int_meta == nullptr || float_meta == nullptr ||
        sampled_out == nullptr || num_sampled_out == nullptr || num_rejected_out == nullptr) return -1;
    if (has_spec != 0U && sampled_inputs == nullptr) return -1;
    if (use_topp_probe != 0U && rank_stats == nullptr) return -1;
    dflash2_sampling_topk_reject_310p_kernel<<<1, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(gathered),
        reinterpret_cast<uint8_t*>(sampled_inputs),
        reinterpret_cast<uint8_t*>(int_meta),
        reinterpret_cast<uint8_t*>(float_meta),
        reinterpret_cast<uint8_t*>(sparse_cand_ids),
        reinterpret_cast<uint8_t*>(sparse_cand_probs),
        reinterpret_cast<uint8_t*>(sparse_draft_toks),
        reinterpret_cast<uint8_t*>(sparse_valid),
        reinterpret_cast<uint8_t*>(rank_stats),
        reinterpret_cast<uint8_t*>(sampled_out),
        reinterpret_cast<uint8_t*>(num_sampled_out),
        reinterpret_cast<uint8_t*>(num_rejected_out),
        reinterpret_cast<uint8_t*>(packed_dev_out),
        reinterpret_cast<uint8_t*>(fallback_flag_out),
        tp_size,
        num_rows,
        k_eff,
        num_reqs,
        num_spec_steps,
        has_spec,
        vocab_size,
        has_sparse_draft,
        sparse_k,
        use_topp_probe);
    return 0;
}

extern "C" int launch_dflash2_sampling_gumbel_reject_310p(
    void* stream,
    void* gathered,
    void* sampled_inputs,
    void* int_meta,
    void* float_meta,
    void* sparse_cand_ids,
    void* sparse_cand_probs,
    void* sparse_draft_toks,
    void* sparse_valid,
    void* sampled_out,
    void* num_sampled_out,
    void* num_rejected_out,
    void* packed_dev_out,
    uint32_t tp_size,
    uint32_t num_rows,
    uint32_t num_reqs,
    uint32_t num_spec_steps,
    uint32_t has_spec,
    uint32_t has_sparse_draft,
    uint32_t sparse_k) {
    if (num_reqs == 0U) return 0;
    if (tp_size == 0U || tp_size > MAX_TP_SIZE) return -1;
    if (gathered == nullptr || int_meta == nullptr || float_meta == nullptr ||
        sampled_out == nullptr || num_sampled_out == nullptr || num_rejected_out == nullptr) return -1;
    if (has_spec != 0U && sampled_inputs == nullptr) return -1;
    dflash2_sampling_gumbel_reject_310p_kernel<<<1, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(gathered),
        reinterpret_cast<uint8_t*>(sampled_inputs),
        reinterpret_cast<uint8_t*>(int_meta),
        reinterpret_cast<uint8_t*>(float_meta),
        reinterpret_cast<uint8_t*>(sparse_cand_ids),
        reinterpret_cast<uint8_t*>(sparse_cand_probs),
        reinterpret_cast<uint8_t*>(sparse_draft_toks),
        reinterpret_cast<uint8_t*>(sparse_valid),
        reinterpret_cast<uint8_t*>(sampled_out),
        reinterpret_cast<uint8_t*>(num_sampled_out),
        reinterpret_cast<uint8_t*>(num_rejected_out),
        reinterpret_cast<uint8_t*>(packed_dev_out),
        tp_size,
        num_rows,
        num_reqs,
        num_spec_steps,
        has_spec,
        has_sparse_draft,
        sparse_k);
    return 0;
}

extern "C" int launch_dflash2_update_last_sampled_tokens_310p(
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
        sampled_stride0 == 0U || last_sampled_stride0 == 0U) return -1;
    dflash2_update_last_sampled_tokens_310p_kernel<<<1, nullptr, stream>>>(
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

// ===========================================================================
// Kernel 8: dflash2_ddtree_search_310p_kernel
//   Single-core Best-First search over [B, S<=7, K<=16, K<=16] transition
//   scores selecting 1 anchor + 15 draft nodes in DFS topological order with
//   active branch stack depth <= 3.
// ===========================================================================
constexpr uint32_t DDTREE_MAX_N = 16U;
constexpr uint32_t DDTREE_MAX_K = 16U;
constexpr uint32_t DDTREE_MAX_STACK = 3U;
constexpr uint32_t DDTREE_MAX_FRONTIER = 256U;

__aicore__ inline bool DDTreeCanAddChild(
    int32_t pid,
    const int32_t* bfParent,
    const uint32_t* bfChildCnt,
    const int32_t bfChildren[DDTREE_MAX_N][DDTREE_MAX_N],
    uint32_t maxStack) {
    if (bfChildCnt[pid] != 1U) return true;
    uint32_t ancBranches = 0U;
    int32_t cur = bfParent[pid];
    while (cur >= 0) {
        if (bfChildCnt[cur] >= 2U) ++ancBranches;
        cur = bfParent[cur];
    }
    if (ancBranches + 1U > maxStack) return false;
    int32_t stkNode[DDTREE_MAX_N];
    uint32_t stkB[DDTREE_MAX_N];
    uint32_t sp = 0U;
    stkNode[sp] = bfChildren[pid][0];
    stkB[sp] = ancBranches + 1U;
    ++sp;
    while (sp > 0U) {
        --sp;
        int32_t u = stkNode[sp];
        uint32_t bCnt = stkB[sp];
        if (bCnt > maxStack) return false;
        uint32_t nextB = bCnt + ((bfChildCnt[u] >= 2U) ? 1U : 0U);
        if (nextB > maxStack && bfChildCnt[u] > 0U) return false;
        for (uint32_t i = 0U; i < bfChildCnt[u]; ++i) {
            stkNode[sp] = bfChildren[u][i];
            stkB[sp] = nextB;
            ++sp;
        }
    }
    return true;
}

extern "C" __global__ __aicore__ void dflash2_ddtree_search_310p_kernel(
    __gm__ uint8_t* anchorToksPtr,
    __gm__ uint8_t* candIdsPtr,
    __gm__ uint8_t* scoresPtr,
    __gm__ uint8_t* invTempPtr,
    __gm__ uint8_t* tokensOutPtr,
    __gm__ uint8_t* parentOutPtr,
    __gm__ uint8_t* depthsOutPtr,
    __gm__ uint8_t* candColOutPtr,
    __gm__ uint8_t* treeMaskOutPtr,
    __gm__ uint8_t* treeMaskBitsOutPtr,
    __gm__ uint8_t* nodeProbsOutPtr,
    uint32_t batchSize,
    uint32_t numSteps,
    uint32_t topKWidth,
    uint32_t maxNodes,
    uint32_t maxStack,
    uint32_t emitNodeProbs) {
    if (AscendC::GetBlockIdx() != 0U) return;
    if (batchSize == 0U || numSteps == 0U || topKWidth == 0U || topKWidth > DDTREE_MAX_K) return;
    const uint32_t K = topKWidth;
    const uint32_t cap = (maxNodes == 0U || maxNodes > DDTREE_MAX_N) ? DDTREE_MAX_N : maxNodes;
    const uint32_t stackLim = (maxStack == 0U || maxStack > DDTREE_MAX_STACK) ? DDTREE_MAX_STACK : maxStack;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> shiftTBuf, expTBuf, lnTBuf;
    pipe.InitBuffer(shiftTBuf, DDTREE_MAX_K * sizeof(float));
    pipe.InitBuffer(expTBuf, DDTREE_MAX_K * sizeof(float));
    pipe.InitBuffer(lnTBuf, SCALAR_FLOATS * sizeof(float));
    AscendC::LocalTensor<float> shiftBuf = shiftTBuf.Get<float>();
    AscendC::LocalTensor<float> expBuf = expTBuf.Get<float>();
    AscendC::LocalTensor<float> lnBuf = lnTBuf.Get<float>();

    AscendC::GlobalTensor<int32_t> anchorGm, candIdsGm, toksOutGm, parentOutGm, depthsOutGm, colOutGm, maskOutGm;
    AscendC::GlobalTensor<float> scoresGm, invTempGm, nodeProbsGm;
    AscendC::GlobalTensor<uint16_t> maskBitsGm;
    anchorGm.SetGlobalBuffer((__gm__ int32_t*)anchorToksPtr, batchSize);
    candIdsGm.SetGlobalBuffer((__gm__ int32_t*)candIdsPtr, static_cast<uint64_t>(batchSize) * numSteps * K);
    scoresGm.SetGlobalBuffer((__gm__ float*)scoresPtr, static_cast<uint64_t>(batchSize) * numSteps * K * K);
    invTempGm.SetGlobalBuffer((__gm__ float*)invTempPtr, batchSize);
    toksOutGm.SetGlobalBuffer((__gm__ int32_t*)tokensOutPtr, static_cast<uint64_t>(batchSize) * DDTREE_MAX_N);
    parentOutGm.SetGlobalBuffer((__gm__ int32_t*)parentOutPtr, static_cast<uint64_t>(batchSize) * DDTREE_MAX_N);
    depthsOutGm.SetGlobalBuffer((__gm__ int32_t*)depthsOutPtr, static_cast<uint64_t>(batchSize) * DDTREE_MAX_N);
    colOutGm.SetGlobalBuffer((__gm__ int32_t*)candColOutPtr, static_cast<uint64_t>(batchSize) * DDTREE_MAX_N);
    maskOutGm.SetGlobalBuffer((__gm__ int32_t*)treeMaskOutPtr,
                              static_cast<uint64_t>(batchSize) * DDTREE_MAX_N * DDTREE_MAX_N);
    maskBitsGm.SetGlobalBuffer((__gm__ uint16_t*)treeMaskBitsOutPtr, static_cast<uint64_t>(batchSize) * DDTREE_MAX_N);
    if (emitNodeProbs != 0U) {
        nodeProbsGm.SetGlobalBuffer((__gm__ float*)nodeProbsOutPtr,
                                    static_cast<uint64_t>(batchSize) * DDTREE_MAX_N * K);
    }

    const uint32_t kAligned = (K + 7U) & ~7U;
    for (uint32_t b = 0U; b < batchSize; ++b) {
        float invT = invTempGm.GetValue(b);
        if (!(invT > 0.0f)) invT = 1.0f;

        int32_t bfTok[DDTREE_MAX_N];
        int32_t bfParent[DDTREE_MAX_N];
        int32_t bfDepth[DDTREE_MAX_N];
        int32_t bfCol[DDTREE_MAX_N];
        float bfScore[DDTREE_MAX_N];
        uint32_t bfChildCnt[DDTREE_MAX_N];
        int32_t bfChildren[DDTREE_MAX_N][DDTREE_MAX_N];
        float bfNodeProbs[DDTREE_MAX_N][DDTREE_MAX_K];

        uint32_t numNodes = 1U;
        bfTok[0] = anchorGm.GetValue(b);
        bfParent[0] = -1;
        bfDepth[0] = 0;
        bfCol[0] = 0;
        bfScore[0] = 0.0f;
        bfChildCnt[0] = 0U;
        for (uint32_t c = 0U; c < K; ++c) bfNodeProbs[0][c] = 0.0f;

        float fScore[DDTREE_MAX_FRONTIER];
        int32_t fParent[DDTREE_MAX_FRONTIER];
        int32_t fStep[DDTREE_MAX_FRONTIER];
        int32_t fCol[DDTREE_MAX_FRONTIER];
        int32_t fTok[DDTREE_MAX_FRONTIER];
        uint8_t fUsed[DDTREE_MAX_FRONTIER];
        uint32_t fCount = 0U;

        uint32_t curExpand = 0U;
        for (uint32_t iter = 0U; iter < cap; ++iter) {
            uint32_t step = static_cast<uint32_t>(bfDepth[curExpand]);
            if (step < numSteps) {
                uint32_t prevC = static_cast<uint32_t>(bfCol[curExpand]);
                uint64_t scBase = ((static_cast<uint64_t>(b) * numSteps + step) * K + prevC) * K;
                uint64_t cidBase = (static_cast<uint64_t>(b) * numSteps + step) * K;

                float scaled[DDTREE_MAX_K];
                float maxS = -1e38f;
                for (uint32_t c = 0U; c < K; ++c) {
                    float v = scoresGm.GetValue(scBase + c) * invT;
                    scaled[c] = v;
                    if (c == 0U || v > maxS) maxS = v;
                }
                for (uint32_t c = 0U; c < K; ++c) {
                    float d = scaled[c] - maxS;
                    if (d < -80.0f) d = -80.0f;
                    shiftBuf.SetValue(c, d);
                }
                for (uint32_t c = K; c < kAligned; ++c) shiftBuf.SetValue(c, -80.0f);
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::Exp(expBuf, shiftBuf, kAligned);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

                float z = 0.0f;
                for (uint32_t c = 0U; c < K; ++c) z += expBuf.GetValue(c);
                if (!(z > 0.0f)) z = 1.0f;
                for (uint32_t i = 0U; i < SCALAR_FLOATS; ++i) lnBuf.SetValue(i, z);
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                AscendC::Ln(lnBuf, lnBuf, SCALAR_FLOATS);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                float logZ = lnBuf.GetValue(0);
                float invZ = 1.0f / z;

                for (uint32_t c = 0U; c < K && fCount < DDTREE_MAX_FRONTIER; ++c) {
                    float d = scaled[c] - maxS;
                    if (d < -80.0f) d = -80.0f;
                    fScore[fCount] = bfScore[curExpand] + (d - logZ);
                    fParent[fCount] = static_cast<int32_t>(curExpand);
                    fStep[fCount] = static_cast<int32_t>(step);
                    fCol[fCount] = static_cast<int32_t>(c);
                    fTok[fCount] = candIdsGm.GetValue(cidBase + c);
                    fUsed[fCount] = 0U;
                    ++fCount;
                    bfNodeProbs[curExpand][c] = expBuf.GetValue(c) * invZ;
                }
            }
            if (numNodes >= cap) break;
            int32_t bestIdx = -1;
            float bestSc = -1e38f;
            for (uint32_t i = 0U; i < fCount; ++i) {
                if (fUsed[i] != 0U) continue;
                int32_t pid = fParent[i];
                int32_t tok = fTok[i];
                bool dup = false;
                for (uint32_t k = 0U; k < bfChildCnt[pid]; ++k) {
                    if (bfTok[bfChildren[pid][k]] == tok) {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;
                if (!DDTreeCanAddChild(pid, bfParent, bfChildCnt, bfChildren, stackLim)) continue;
                if (bestIdx < 0 || fScore[i] > bestSc) {
                    bestIdx = static_cast<int32_t>(i);
                    bestSc = fScore[i];
                }
            }
            if (bestIdx < 0) break;
            fUsed[bestIdx] = 1U;
            uint32_t nid = numNodes++;
            int32_t pid = fParent[bestIdx];
            bfTok[nid] = fTok[bestIdx];
            bfParent[nid] = pid;
            bfDepth[nid] = fStep[bestIdx] + 1;
            bfCol[nid] = fCol[bestIdx];
            bfScore[nid] = fScore[bestIdx];
            bfChildCnt[nid] = 0U;
            for (uint32_t c = 0U; c < K; ++c) bfNodeProbs[nid][c] = 0.0f;
            bfChildren[pid][bfChildCnt[pid]++] = static_cast<int32_t>(nid);
            curExpand = nid;
        }

        // Sort children of each node by descending bfScore (tie-break: lower bfCol)
        for (uint32_t u = 0U; u < numNodes; ++u) {
            for (uint32_t i = 1U; i < bfChildCnt[u]; ++i) {
                int32_t key = bfChildren[u][i];
                int32_t j = static_cast<int32_t>(i) - 1;
                while (j >= 0) {
                    int32_t prev = bfChildren[u][j];
                    if (bfScore[prev] < bfScore[key] ||
                        (bfScore[prev] == bfScore[key] && bfCol[prev] > bfCol[key])) {
                        bfChildren[u][j + 1] = prev;
                        --j;
                    } else {
                        break;
                    }
                }
                bfChildren[u][j + 1] = key;
            }
        }

        // DFS pre-order traversal
        int32_t dfsOrder[DDTREE_MAX_N];
        int32_t oldToNew[DDTREE_MAX_N];
        int32_t dfsStk[DDTREE_MAX_N];
        uint32_t sp = 0U, outCnt = 0U;
        dfsStk[sp++] = 0;
        while (sp > 0U) {
            int32_t u = dfsStk[--sp];
            oldToNew[u] = static_cast<int32_t>(outCnt);
            dfsOrder[outCnt++] = u;
            for (int32_t k = static_cast<int32_t>(bfChildCnt[u]) - 1; k >= 0; --k) {
                dfsStk[sp++] = bfChildren[u][k];
            }
        }

        uint64_t nodeBase = static_cast<uint64_t>(b) * DDTREE_MAX_N;
        uint64_t maskBase = nodeBase * DDTREE_MAX_N;
        int32_t newParent[DDTREE_MAX_N];
        for (uint32_t i = 0U; i < DDTREE_MAX_N; ++i) {
            if (i < outCnt) {
                int32_t u = dfsOrder[i];
                int32_t np = (bfParent[u] < 0) ? -1 : oldToNew[bfParent[u]];
                newParent[i] = np;
                toksOutGm.SetValue(nodeBase + i, bfTok[u]);
                parentOutGm.SetValue(nodeBase + i, np);
                depthsOutGm.SetValue(nodeBase + i, bfDepth[u]);
                colOutGm.SetValue(nodeBase + i, bfCol[u]);
                if (emitNodeProbs != 0U) {
                    uint64_t npOff = (nodeBase + i) * K;
                    for (uint32_t c = 0U; c < K; ++c) {
                        nodeProbsGm.SetValue(npOff + c, bfNodeProbs[u][c]);
                    }
                }
            } else {
                newParent[i] = 0;
                toksOutGm.SetValue(nodeBase + i, bfTok[0]);
                parentOutGm.SetValue(nodeBase + i, 0);
                depthsOutGm.SetValue(nodeBase + i, 1);
                colOutGm.SetValue(nodeBase + i, 0);
                if (emitNodeProbs != 0U) {
                    uint64_t npOff = (nodeBase + i) * K;
                    for (uint32_t c = 0U; c < K; ++c) nodeProbsGm.SetValue(npOff + c, 0.0f);
                }
            }
        }
        for (uint32_t i = 0U; i < DDTREE_MAX_N; ++i) {
            uint16_t bits = 0U;
            for (uint32_t j = 0U; j < DDTREE_MAX_N; ++j) {
                maskOutGm.SetValue(maskBase + i * DDTREE_MAX_N + j, 0);
            }
            int32_t cur = static_cast<int32_t>(i);
            while (cur >= 0) {
                maskOutGm.SetValue(maskBase + i * DDTREE_MAX_N + static_cast<uint32_t>(cur), 1);
                bits = static_cast<uint16_t>(bits | (1U << static_cast<uint32_t>(cur)));
                cur = newParent[cur];
            }
            maskBitsGm.SetValue(nodeBase + i, bits);
        }
    }

    FlushScalarRange(toksOutGm, batchSize * DDTREE_MAX_N);
    FlushScalarRange(parentOutGm, batchSize * DDTREE_MAX_N);
    FlushScalarRange(depthsOutGm, batchSize * DDTREE_MAX_N);
    FlushScalarRange(colOutGm, batchSize * DDTREE_MAX_N);
    FlushScalarRange(maskOutGm, batchSize * DDTREE_MAX_N * DDTREE_MAX_N);
    FlushScalarRange(maskBitsGm, batchSize * DDTREE_MAX_N);
    if (emitNodeProbs != 0U) FlushScalarRange(nodeProbsGm, batchSize * DDTREE_MAX_N * K);
}

extern "C" int launch_dflash2_ddtree_search_310p(
    void* stream,
    void* anchor_toks,
    void* cand_ids,
    void* scores,
    void* inv_temp,
    void* tokens_out,
    void* parent_out,
    void* depths_out,
    void* cand_col_out,
    void* tree_mask_out,
    void* tree_mask_bits_out,
    void* node_probs_out,
    uint32_t batch_size,
    uint32_t num_steps,
    uint32_t top_k_width,
    uint32_t max_nodes,
    uint32_t max_stack) {
    if (batch_size == 0U || num_steps == 0U) return 0;
    if (top_k_width == 0U || top_k_width > DDTREE_MAX_K) return -1;
    if (anchor_toks == nullptr || cand_ids == nullptr || scores == nullptr || inv_temp == nullptr ||
        tokens_out == nullptr || parent_out == nullptr || depths_out == nullptr ||
        cand_col_out == nullptr || tree_mask_out == nullptr || tree_mask_bits_out == nullptr) {
        return -1;
    }
    dflash2_ddtree_search_310p_kernel<<<1, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(anchor_toks),
        reinterpret_cast<uint8_t*>(cand_ids),
        reinterpret_cast<uint8_t*>(scores),
        reinterpret_cast<uint8_t*>(inv_temp),
        reinterpret_cast<uint8_t*>(tokens_out),
        reinterpret_cast<uint8_t*>(parent_out),
        reinterpret_cast<uint8_t*>(depths_out),
        reinterpret_cast<uint8_t*>(cand_col_out),
        reinterpret_cast<uint8_t*>(tree_mask_out),
        reinterpret_cast<uint8_t*>(tree_mask_bits_out),
        reinterpret_cast<uint8_t*>(node_probs_out),
        batch_size, num_steps, top_k_width, max_nodes, max_stack,
        node_probs_out != nullptr ? 1U : 0U);
    return 0;
}

// ===========================================================================
// Kernel 9: dflash2_ddtree_reject_310p_kernel
//   Single-core root-to-leaf multi-branch residual rejection sampling over a
//   16-node DFS tree ([p - q_branch]+ update across siblings).
//   Supports greedy mode, deterministic point-mass siblings (q = delta_t),
//   and general SparseDraftProbs siblings (q over K<=16 candidates).
// ===========================================================================
extern "C" __global__ __aicore__ void dflash2_ddtree_reject_310p_kernel(
    __gm__ uint8_t* targetIdsPtr,
    __gm__ uint8_t* targetProbsPtr,
    __gm__ uint8_t* treeToksPtr,
    __gm__ uint8_t* parentIdxPtr,
    __gm__ uint8_t* draftPropIdsPtr,
    __gm__ uint8_t* draftPropProbsPtr,
    __gm__ uint8_t* draftPropMaskPtr,
    __gm__ uint8_t* uRandPtr,
    __gm__ uint8_t* greedyPtr,
    __gm__ uint8_t* sampledOutPtr,
    __gm__ uint8_t* numSampledOutPtr,
    __gm__ uint8_t* acceptedPathOutPtr,
    __gm__ uint8_t* acceptedLeafOutPtr,
    uint32_t batchSize,
    uint32_t numNodes,
    uint32_t candWidth,
    uint32_t sparseK,
    uint32_t maxOutStride,
    uint32_t hasSparseProp) {
    if (AscendC::GetBlockIdx() != 0U) return;
    if (batchSize == 0U || numNodes == 0U || numNodes > DDTREE_MAX_N ||
        candWidth == 0U || candWidth > MAX_TOPK_CAND || maxOutStride == 0U) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> resIdsTBuf, resProbsTBuf;
    pipe.InitBuffer(resIdsTBuf, MAX_TOPK_CAND * sizeof(int32_t));
    pipe.InitBuffer(resProbsTBuf, MAX_TOPK_CAND * sizeof(float));
    AscendC::LocalTensor<int32_t> resIds = resIdsTBuf.Get<int32_t>();
    AscendC::LocalTensor<float> resProbs = resProbsTBuf.Get<float>();

    AscendC::GlobalTensor<int32_t> tgtIdsGm, treeToksGm, parentGm, propIdsGm, propMaskGm;
    AscendC::GlobalTensor<int32_t> greedyGm, sampledOutGm, numSampledGm, pathOutGm, leafOutGm;
    AscendC::GlobalTensor<float> tgtProbsGm, propProbsGm, uRandGm;

    tgtIdsGm.SetGlobalBuffer((__gm__ int32_t*)targetIdsPtr,
                             static_cast<uint64_t>(batchSize) * numNodes * candWidth);
    tgtProbsGm.SetGlobalBuffer((__gm__ float*)targetProbsPtr,
                               static_cast<uint64_t>(batchSize) * numNodes * candWidth);
    treeToksGm.SetGlobalBuffer((__gm__ int32_t*)treeToksPtr, static_cast<uint64_t>(batchSize) * numNodes);
    parentGm.SetGlobalBuffer((__gm__ int32_t*)parentIdxPtr, static_cast<uint64_t>(batchSize) * numNodes);
    if (hasSparseProp != 0U && sparseK > 0U && sparseK <= MAX_SPARSE_K) {
        propIdsGm.SetGlobalBuffer((__gm__ int32_t*)draftPropIdsPtr,
                                  static_cast<uint64_t>(batchSize) * numNodes * sparseK);
        propProbsGm.SetGlobalBuffer((__gm__ float*)draftPropProbsPtr,
                                    static_cast<uint64_t>(batchSize) * numNodes * sparseK);
        propMaskGm.SetGlobalBuffer((__gm__ int32_t*)draftPropMaskPtr,
                                   static_cast<uint64_t>(batchSize) * numNodes);
    }
    uRandGm.SetGlobalBuffer((__gm__ float*)uRandPtr, static_cast<uint64_t>(batchSize) * (numNodes + 1U));
    greedyGm.SetGlobalBuffer((__gm__ int32_t*)greedyPtr, batchSize);
    sampledOutGm.SetGlobalBuffer((__gm__ int32_t*)sampledOutPtr,
                                 static_cast<uint64_t>(batchSize) * maxOutStride);
    numSampledGm.SetGlobalBuffer((__gm__ int32_t*)numSampledOutPtr, batchSize);
    pathOutGm.SetGlobalBuffer((__gm__ int32_t*)acceptedPathOutPtr,
                              static_cast<uint64_t>(batchSize) * maxOutStride);
    leafOutGm.SetGlobalBuffer((__gm__ int32_t*)acceptedLeafOutPtr, batchSize);

    for (uint32_t b = 0U; b < batchSize; ++b) {
        const uint64_t nBase = static_cast<uint64_t>(b) * numNodes;
        const uint64_t oBase = static_cast<uint64_t>(b) * maxOutStride;
        const uint64_t uBase = static_cast<uint64_t>(b) * (numNodes + 1U);
        const bool isGreedy = (greedyGm.GetValue(b) != 0);

        int32_t tTok[DDTREE_MAX_N];
        int32_t tPar[DDTREE_MAX_N];
        uint32_t childCnt[DDTREE_MAX_N];
        uint32_t children[DDTREE_MAX_N][DDTREE_MAX_N];
        for (uint32_t i = 0U; i < numNodes; ++i) {
            tTok[i] = treeToksGm.GetValue(nBase + i);
            tPar[i] = parentGm.GetValue(nBase + i);
            childCnt[i] = 0U;
        }
        for (uint32_t i = 1U; i < numNodes; ++i) {
            int32_t p = tPar[i];
            if (p >= 0 && p < static_cast<int32_t>(i)) {
                children[p][childCnt[p]++] = i;
            }
        }
        for (uint32_t i = 0U; i < maxOutStride; ++i) {
            sampledOutGm.SetValue(oBase + i, -1);
            pathOutGm.SetValue(oBase + i, -1);
        }

        uint32_t curU = 0U;
        uint32_t numEmitted = 0U;
        pathOutGm.SetValue(oBase + 0U, 0);

        for (uint32_t depthIter = 0U; depthIter < maxOutStride; ++depthIter) {
            const uint64_t rowOff = (nBase + curU) * candWidth;
            float zT = 0.0f;
            float maxP = -1.0f;
            int32_t argmaxTok = 0;
            for (uint32_t j = 0U; j < candWidth; ++j) {
                int32_t tid = tgtIdsGm.GetValue(rowOff + j);
                float pv = tgtProbsGm.GetValue(rowOff + j);
                if (!(pv > 0.0f)) pv = 0.0f;
                resIds.SetValue(j, tid);
                resProbs.SetValue(j, pv);
                zT += pv;
                if (j == 0U || pv > maxP) {
                    maxP = pv;
                    argmaxTok = tid;
                }
            }
            if (zT > 0.0f) {
                float invZ = 1.0f / zT;
                for (uint32_t j = 0U; j < candWidth; ++j) {
                    resProbs.SetValue(j, resProbs.GetValue(j) * invZ);
                }
            }

            if (isGreedy) {
                int32_t hitChild = -1;
                if (numEmitted + 1U < maxOutStride) {
                    for (uint32_t k = 0U; k < childCnt[curU]; ++k) {
                        uint32_t v = children[curU][k];
                        if (tTok[v] == argmaxTok) {
                            hitChild = static_cast<int32_t>(v);
                            break;
                        }
                    }
                }
                sampledOutGm.SetValue(oBase + numEmitted, argmaxTok);
                ++numEmitted;
                if (hitChild >= 0) {
                    curU = static_cast<uint32_t>(hitChild);
                    pathOutGm.SetValue(oBase + numEmitted, hitChild);
                    continue;
                }
                break;
            }

            int32_t accChild = -1;
            if (numEmitted + 1U < maxOutStride) {
                for (uint32_t k = 0U; k < childCnt[curU]; ++k) {
                    uint32_t v = children[curU][k];
                    int32_t tokV = tTok[v];
                    float rt = 0.0f;
                    for (uint32_t j = 0U; j < candWidth; ++j) {
                        if (resIds.GetValue(j) == tokV) {
                            rt += resProbs.GetValue(j);
                        }
                    }
                    bool useSp = (hasSparseProp != 0U && sparseK > 0U && sparseK <= MAX_SPARSE_K &&
                                  propMaskGm.GetValue(nBase + v) != 0);
                    float qt = 1.0f;
                    int32_t spIds[MAX_SPARSE_K];
                    float spProbs[MAX_SPARSE_K];
                    if (useSp) {
                        uint64_t spOff = (nBase + v) * sparseK;
                        float zq = 0.0f;
                        for (uint32_t c = 0U; c < sparseK; ++c) {
                            spIds[c] = propIdsGm.GetValue(spOff + c);
                            float qv = propProbsGm.GetValue(spOff + c);
                            if (!(qv > 0.0f)) qv = 0.0f;
                            spProbs[c] = qv;
                            zq += qv;
                        }
                        qt = 0.0f;
                        if (zq > 0.0f) {
                            float invZq = 1.0f / zq;
                            for (uint32_t c = 0U; c < sparseK; ++c) {
                                spProbs[c] *= invZq;
                                if (spIds[c] == tokV) qt += spProbs[c];
                            }
                        }
                    }
                    float alpha = 0.0f;
                    if (qt > 0.0f) {
                        alpha = rt / qt;
                        if (alpha > 1.0f) alpha = 1.0f;
                    } else if (rt > 0.0f) {
                        alpha = 1.0f;
                    }
                    float uAcc = uRandGm.GetValue(uBase + v);
                    if (uAcc < alpha) {
                        accChild = static_cast<int32_t>(v);
                        sampledOutGm.SetValue(oBase + numEmitted, tokV);
                        ++numEmitted;
                        pathOutGm.SetValue(oBase + numEmitted, accChild);
                        break;
                    }
                    // Residual update: resProbs <- normalize([resProbs - q_branch]+)
                    float zRes = 0.0f;
                    for (uint32_t j = 0U; j < candWidth; ++j) {
                        int32_t tid = resIds.GetValue(j);
                        float qv = 0.0f;
                        if (useSp) {
                            for (uint32_t c = 0U; c < sparseK; ++c) {
                                if (spIds[c] == tid) qv += spProbs[c];
                            }
                        } else if (tid == tokV) {
                            qv = 1.0f;
                        }
                        float diff = resProbs.GetValue(j) - qv;
                        if (diff < 0.0f) diff = 0.0f;
                        resProbs.SetValue(j, diff);
                        zRes += diff;
                    }
                    if (zRes > 0.0f) {
                        float invZr = 1.0f / zRes;
                        for (uint32_t j = 0U; j < candWidth; ++j) {
                            resProbs.SetValue(j, resProbs.GetValue(j) * invZr);
                        }
                    } else {
                        break;
                    }
                }
            }
            if (accChild >= 0) {
                curU = static_cast<uint32_t>(accChild);
                continue;
            }
            float zFinal = 0.0f;
            for (uint32_t j = 0U; j < candWidth; ++j) zFinal += resProbs.GetValue(j);
            float uBonus = uRandGm.GetValue(uBase + numNodes);
            int32_t bonusTok = SampleDiscreteWeightedUB(resIds, resProbs, candWidth, zFinal, uBonus);
            sampledOutGm.SetValue(oBase + numEmitted, bonusTok);
            ++numEmitted;
            break;
        }

        numSampledGm.SetValue(b, static_cast<int32_t>(numEmitted));
        leafOutGm.SetValue(b, static_cast<int32_t>(curU));
    }

    FlushScalarRange(sampledOutGm, batchSize * maxOutStride);
    FlushScalarRange(numSampledGm, batchSize);
    FlushScalarRange(pathOutGm, batchSize * maxOutStride);
    FlushScalarRange(leafOutGm, batchSize);
}

extern "C" int launch_dflash2_ddtree_reject_310p(
    void* stream,
    void* target_ids,
    void* target_probs,
    void* tree_toks,
    void* parent_idx,
    void* draft_prop_ids,
    void* draft_prop_probs,
    void* draft_prop_mask,
    void* u_rand,
    void* greedy,
    void* sampled_out,
    void* num_sampled_out,
    void* accepted_path_out,
    void* accepted_leaf_out,
    uint32_t batch_size,
    uint32_t num_nodes,
    uint32_t cand_width,
    uint32_t sparse_k,
    uint32_t max_out_stride) {
    if (batch_size == 0U) return 0;
    if (num_nodes == 0U || num_nodes > DDTREE_MAX_N ||
        cand_width == 0U || cand_width > MAX_TOPK_CAND || max_out_stride == 0U) {
        return -1;
    }
    if (target_ids == nullptr || target_probs == nullptr || tree_toks == nullptr ||
        parent_idx == nullptr || u_rand == nullptr || greedy == nullptr ||
        sampled_out == nullptr || num_sampled_out == nullptr ||
        accepted_path_out == nullptr || accepted_leaf_out == nullptr) {
        return -1;
    }
    uint32_t hasSparse = (draft_prop_ids != nullptr && draft_prop_probs != nullptr &&
                          draft_prop_mask != nullptr && sparse_k > 0U && sparse_k <= MAX_SPARSE_K)
                             ? 1U
                             : 0U;
    dflash2_ddtree_reject_310p_kernel<<<1, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(target_ids),
        reinterpret_cast<uint8_t*>(target_probs),
        reinterpret_cast<uint8_t*>(tree_toks),
        reinterpret_cast<uint8_t*>(parent_idx),
        reinterpret_cast<uint8_t*>(draft_prop_ids),
        reinterpret_cast<uint8_t*>(draft_prop_probs),
        reinterpret_cast<uint8_t*>(draft_prop_mask),
        reinterpret_cast<uint8_t*>(u_rand),
        reinterpret_cast<uint8_t*>(greedy),
        reinterpret_cast<uint8_t*>(sampled_out),
        reinterpret_cast<uint8_t*>(num_sampled_out),
        reinterpret_cast<uint8_t*>(accepted_path_out),
        reinterpret_cast<uint8_t*>(accepted_leaf_out),
        batch_size, num_nodes, cand_width, sparse_k, max_out_stride, hasSparse);
    return 0;
}
