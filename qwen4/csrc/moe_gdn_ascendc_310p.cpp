// SPDX-License-Identifier: Apache-2.0
// Native Ascend C (dav-m200 / Atlas 300I Pro 310P3) UB-resident fused kernels
// for Qwen4-35B-A3B GDN (linear_attn), MoE (256-expert top-8 + shared_expert),
// and PLE gating.
//
// Fused kernels exported with C ABI host launch wrappers (<<<blockDim, nullptr, stream>>>)
// so every call records cleanly as ONE single task node inside ACLGraph / NPUGraph:
//   1. gdn_post_conv_prep_fp16      : split mixed_qkv -> FP32 L2Norm(Q,K) + copy V +
//                                     fused GDN gating (softplus+mul(-exp(A_log)) & sigmoid(b))
//   2. gdn_rmsnorm_gated_fp16       : optional valid-token zeroing + FP32 RMSNorm +
//                                     sigmoid/silu gate (supports zero-copy strided Z)
//   3. moe_routing_fused_fp16       : top-K softmax + renorm + token-expert counting sort +
//                                     sorted_hidden_states scatter + int64 cumsum group_list
//   4. moe_unpermute_shared_add_fp16: weighted MoE token unpermute + shared_expert_gate
//                                     dot/sigmoid + shared_down mul + routed+shared add
//   5. ple_gate_fp16                : fused PLE grouped Gemma RMSNorm(K, Q) + scaled dot +
//                                     signed-sqrt sigmoid gate + V mul + conv Gemma RMSNorm

#include "kernel_operator.h"

namespace {

constexpr uint32_t MAX_310P_CORES = 8;
constexpr uint32_t SCALAR_FLOATS = 8;  // 32B aligned
constexpr uint32_t WORK_FLOATS = 256;
constexpr uint32_t MAX_MOE_SMALL_T = 32;
constexpr uint32_t MAX_MOE_TOPK = 8;
constexpr uint32_t MAX_MOE_EXPERTS = 256;

__aicore__ inline float ComputeScalarSigmoidF32(
    float x,
    AscendC::LocalTensor<float>& scalarBuf) {
    if (x > 40.0f) {
        return 1.0f;
    }
    if (x < -40.0f) {
        return 0.0f;
    }
    scalarBuf.SetValue(0, -x);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
    AscendC::Exp(scalarBuf, scalarBuf, SCALAR_FLOATS);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    float e = scalarBuf.GetValue(0);
    return 1.0f / (1.0f + e);
}

__aicore__ inline float ComputeScalarInvRmsF32(
    float val,
    AscendC::LocalTensor<float>& scalarBuf) {
    scalarBuf.SetValue(0, val);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
    AscendC::Rsqrt(scalarBuf, scalarBuf, SCALAR_FLOATS);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    return scalarBuf.GetValue(0);
}

__aicore__ inline float ComputeScalarExpF32(
    float x,
    AscendC::LocalTensor<float>& scalarBuf) {
    if (x < -80.0f) {
        return 0.0f;
    }
    scalarBuf.SetValue(0, x);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
    AscendC::Exp(scalarBuf, scalarBuf, SCALAR_FLOATS);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
    return scalarBuf.GetValue(0);
}

__aicore__ inline void VectorSigmoidF32(
    AscendC::LocalTensor<float>& dst,
    AscendC::LocalTensor<float>& src,
    uint32_t len) {
    AscendC::Mins(dst, src, 40.0f, len);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Maxs(dst, dst, -40.0f, len);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(dst, dst, -1.0f, len);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(dst, dst, len);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(dst, dst, 1.0f, len);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Reciprocal(dst, dst, len);
    AscendC::PipeBarrier<PIPE_V>();
}

}  // namespace

// ===========================================================================
// 1. GDN Post-Conv Prep + Q/K FP32 L2Norm + GDN Gating (30 layers/step)
//    Inputs:
//      mixedQkv : [T, 2*Hk*D + Hv*D] FP16 (contiguous)
//      ba       : [T, 2*Hv] FP16 (b = ba[:, 0:Hv], a = ba[:, Hv:2*Hv])
//      negExpA  : [Hv] FP32 (precomputed -exp(A_log.float()))
//      dtBias   : [Hv] FP32 (precast dt_bias.float())
//    Outputs:
//      qOut     : [T, Hk, D] FP16 (L2-normalized per head in FP32)
//      kOut     : [T, Hk, D] FP16 (L2-normalized per head in FP32)
//      vOut     : [T, Hv, D] FP16 (contiguous copy)
//      gOut     : [T, Hv] FP32 (g = negExpA * softplus(a + dtBias))
//      betaOut  : [betaAlignedElems] FP16 (first T*Hv elems = sigmoid(b))
// ===========================================================================
extern "C" __global__ __aicore__ void gdn_post_conv_prep_fp16_kernel(
    __gm__ uint8_t* mixedQkvPtr,
    __gm__ uint8_t* baPtr,
    __gm__ uint8_t* negExpAPtr,
    __gm__ uint8_t* dtBiasPtr,
    __gm__ uint8_t* qOutPtr,
    __gm__ uint8_t* kOutPtr,
    __gm__ uint8_t* vOutPtr,
    __gm__ uint8_t* gOutPtr,
    __gm__ uint8_t* betaOutPtr,
    uint32_t numTokens,
    uint32_t numKHeads,
    uint32_t numVHeads,
    uint32_t headDim,
    uint32_t betaAlignedElems,
    float eps,
    float softplusBeta,
    float invSoftplusBeta,
    float softplusThreshold) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();

    uint32_t qDim = numKHeads * headDim;
    uint32_t kDim = numKHeads * headDim;
    uint32_t vDim = numVHeads * headDim;
    uint32_t qkvDim = qDim + kDim + vDim;
    uint32_t qkHeadsPerTok = numKHeads * 2;
    uint32_t totalQkTasks = numTokens * qkHeadsPerTok;
    uint32_t totalVTasks = numTokens * numVHeads;
    uint32_t totalHeadTasks = totalQkTasks > totalVTasks ? totalQkTasks : totalVTasks;

    if (blockIdx >= totalHeadTasks && blockIdx > 0) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inHeadQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outHeadQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> f32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> f32SqBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sumBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scalarBuf;

    // For core 0 gating buffer (supports up to T*Hv <= 4096 easily; chunked by 128)
    constexpr uint32_t GATE_CHUNK = 128;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outGQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outBetaQ;

    uint32_t headBytes16 = headDim * sizeof(half);
    uint32_t headBytes32 = headDim * sizeof(float);

    pipe.InitBuffer(inHeadQ, 1, headBytes16);
    pipe.InitBuffer(outHeadQ, 1, headBytes16);
    pipe.InitBuffer(f32Buf, headBytes32);
    pipe.InitBuffer(f32SqBuf, headBytes32);
    pipe.InitBuffer(workBuf, WORK_FLOATS * sizeof(float));
    pipe.InitBuffer(sumBuf, SCALAR_FLOATS * sizeof(float));
    pipe.InitBuffer(scalarBuf, SCALAR_FLOATS * sizeof(float));
    if (blockIdx == 0) {
        pipe.InitBuffer(outGQ, 1, GATE_CHUNK * sizeof(float));
        pipe.InitBuffer(outBetaQ, 1, GATE_CHUNK * sizeof(half));
    }

    AscendC::GlobalTensor<half> mqkvGm;
    AscendC::GlobalTensor<half> baGm;
    AscendC::GlobalTensor<float> negExpAGm;
    AscendC::GlobalTensor<float> dtBiasGm;
    AscendC::GlobalTensor<half> qOutGm;
    AscendC::GlobalTensor<half> kOutGm;
    AscendC::GlobalTensor<half> vOutGm;
    AscendC::GlobalTensor<float> gOutGm;
    AscendC::GlobalTensor<half> betaOutGm;

    mqkvGm.SetGlobalBuffer((__gm__ half*)mixedQkvPtr, static_cast<uint64_t>(numTokens) * qkvDim);
    baGm.SetGlobalBuffer((__gm__ half*)baPtr, static_cast<uint64_t>(numTokens) * numVHeads * 2);
    negExpAGm.SetGlobalBuffer((__gm__ float*)negExpAPtr, numVHeads);
    dtBiasGm.SetGlobalBuffer((__gm__ float*)dtBiasPtr, numVHeads);
    qOutGm.SetGlobalBuffer((__gm__ half*)qOutPtr, static_cast<uint64_t>(numTokens) * qDim);
    kOutGm.SetGlobalBuffer((__gm__ half*)kOutPtr, static_cast<uint64_t>(numTokens) * kDim);
    vOutGm.SetGlobalBuffer((__gm__ half*)vOutPtr, static_cast<uint64_t>(numTokens) * vDim);
    gOutGm.SetGlobalBuffer((__gm__ float*)gOutPtr, static_cast<uint64_t>(numTokens) * numVHeads);
    betaOutGm.SetGlobalBuffer((__gm__ half*)betaOutPtr, betaAlignedElems);

    AscendC::LocalTensor<float> f32L = f32Buf.Get<float>();
    AscendC::LocalTensor<float> f32SqL = f32SqBuf.Get<float>();
    AscendC::LocalTensor<float> workL = workBuf.Get<float>();
    AscendC::LocalTensor<float> sumL = sumBuf.Get<float>();
    AscendC::LocalTensor<float> scalarL = scalarBuf.Get<float>();
    AscendC::Duplicate<float>(scalarL, 1.0f, SCALAR_FLOATS);
    AscendC::PipeBarrier<PIPE_V>();

    // Part A: Parallel Q/K L2Norm + V contiguous copy across all 8 AI Cores
    for (uint32_t task = blockIdx; task < totalHeadTasks; task += blockNum) {
        if (task < totalQkTasks) {
            uint32_t t = task / qkHeadsPerTok;
            uint32_t localH = task % qkHeadsPerTok;
            bool isK = (localH >= numKHeads);
            uint32_t h = isK ? (localH - numKHeads) : localH;
            uint64_t srcOff = static_cast<uint64_t>(t) * qkvDim + (isK ? qDim : 0U) + static_cast<uint64_t>(h) * headDim;
            uint64_t dstOff = (static_cast<uint64_t>(t) * numKHeads + h) * headDim;

            AscendC::LocalTensor<half> inL = inHeadQ.AllocTensor<half>();
            AscendC::DataCopy(inL, mqkvGm[srcOff], headDim);
            inHeadQ.EnQue(inL);

            inL = inHeadQ.DeQue<half>();
            AscendC::Cast(f32L, inL, AscendC::RoundMode::CAST_NONE, headDim);
            inHeadQ.FreeTensor(inL);
            AscendC::PipeBarrier<PIPE_V>();

            // L2 norm: y = x / sqrt(sum(x^2) + eps)
            AscendC::Mul(f32SqL, f32L, f32L, headDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceSum<float>(sumL, f32SqL, workL, headDim);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            float invNorm = ComputeScalarInvRmsF32(sumL.GetValue(0) + eps, scalarL);

            AscendC::Muls(f32L, f32L, invNorm, headDim);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::LocalTensor<half> outL = outHeadQ.AllocTensor<half>();
            AscendC::Cast(outL, f32L, AscendC::RoundMode::CAST_NONE, headDim);
            outHeadQ.EnQue(outL);
            outL = outHeadQ.DeQue<half>();
            if (isK) {
                AscendC::DataCopy(kOutGm[dstOff], outL, headDim);
            } else {
                AscendC::DataCopy(qOutGm[dstOff], outL, headDim);
            }
            outHeadQ.FreeTensor(outL);
        }

        if (task < totalVTasks) {
            uint32_t t = task / numVHeads;
            uint32_t hv = task % numVHeads;
            uint64_t srcOff = static_cast<uint64_t>(t) * qkvDim + qDim + kDim + static_cast<uint64_t>(hv) * headDim;
            uint64_t dstOff = (static_cast<uint64_t>(t) * numVHeads + hv) * headDim;

            AscendC::LocalTensor<half> inL = inHeadQ.AllocTensor<half>();
            AscendC::DataCopy(inL, mqkvGm[srcOff], headDim);
            inHeadQ.EnQue(inL);
            inL = inHeadQ.DeQue<half>();
            AscendC::LocalTensor<half> outL = outHeadQ.AllocTensor<half>();
            AscendC::DataCopy(outL, inL, headDim);
            inHeadQ.FreeTensor(inL);
            outHeadQ.EnQue(outL);
            outL = outHeadQ.DeQue<half>();
            AscendC::DataCopy(vOutGm[dstOff], outL, headDim);
            outHeadQ.FreeTensor(outL);
        }
    }

    // Part B: Core 0 computes fused GDN gating FULLY VECTORIZED (zero per-element S_V/V_S!)
    // Uses f32L (headDim>=128 floats) and f32SqL (headDim>=128 floats) as vector scratch for chunks of <=128 elems.
    if (blockIdx == 0) {
        // Explicit V->S fence before scalar reuses f32L/f32SqL/workL touched by Part A!
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID4);

        uint32_t totalGateElems = numTokens * numVHeads;
        // Cache negExpA and dtBias on stack (Hv <= 32, validated by host wrapper)
        float negA[32];
        float dtB[32];
        for (uint32_t h = 0; h < numVHeads; ++h) {
            negA[h] = negExpAGm.GetValue(h);
            dtB[h] = dtBiasGm.GetValue(h);
        }

        for (uint32_t base = 0; base < totalGateElems; base += GATE_CHUNK) {
            uint32_t rem = totalGateElems - base;
            uint32_t chunkElems = rem < GATE_CHUNK ? rem : GATE_CHUNK;
            uint32_t gCopyLen = ((chunkElems + 7U) / 8U) * 8U;
            uint32_t bCopyLen = ((chunkElems + 15U) / 16U) * 16U;

            AscendC::LocalTensor<float> gL = outGQ.AllocTensor<float>();
            AscendC::LocalTensor<half> bOutL = outBetaQ.AllocTensor<half>();
            // workL[0..127] = negExpA_exp, workL[128..255] = x_raw (for softplus linear tail)
            for (uint32_t i = 0; i < bCopyLen; ++i) {
                if (i < chunkElems) {
                    uint32_t idx = base + i;
                    uint32_t t = idx / numVHeads;
                    uint32_t h = idx % numVHeads;
                    uint64_t baRow = static_cast<uint64_t>(t) * (numVHeads * 2U);
                    float bVal = static_cast<float>(baGm.GetValue(baRow + h));
                    float aVal = static_cast<float>(baGm.GetValue(baRow + numVHeads + h));
                    float xVal = aVal + dtB[h];
                    f32L.SetValue(i, bVal);
                    f32SqL.SetValue(i, xVal * softplusBeta);
                    workL.SetValue(i, negA[h]);
                    workL.SetValue(GATE_CHUNK + i, xVal);
                } else {
                    f32L.SetValue(i, 0.0f);
                    f32SqL.SetValue(i, 0.0f);
                    workL.SetValue(i, 0.0f);
                    workL.SetValue(GATE_CHUNK + i, 0.0f);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID4);

            // 1. Vector sigmoid(b) -> bOutL (single vector chain for all bCopyLen elems!)
            VectorSigmoidF32(f32L, f32L, bCopyLen);
            AscendC::Cast(bOutL, f32L, AscendC::RoundMode::CAST_NONE, bCopyLen);

            // 2. Vector softplus: clamp bx <= threshold -> exp -> +1 -> ln * invBeta,
            //    with exact scalar fixup for BOTH upper tail (bx > threshold) AND
            //    negative tail (bx < -10 where log1p(exp(bx)) == exp(bx) without FP32 cancellation!)
            AscendC::Mins(gL, f32SqL, softplusThreshold, gCopyLen);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(gL, gL, -40.0f, gCopyLen);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(gL, gL, gCopyLen);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(gL, gL, 1.0f, gCopyLen);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Ln(gL, gL, gCopyLen);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(gL, gL, invSoftplusBeta, gCopyLen);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(gL, gL, workL, gCopyLen);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID4);

            for (uint32_t i = 0; i < chunkElems; ++i) {
                float bx = f32SqL.GetValue(i);
                if (bx > softplusThreshold) {
                    gL.SetValue(i, workL.GetValue(i) * workL.GetValue(GATE_CHUNK + i));
                } else if (bx < -10.0f) {
                    float spNeg = ComputeScalarExpF32(bx, scalarL) * invSoftplusBeta;
                    gL.SetValue(i, workL.GetValue(i) * spNeg);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID4);

            outGQ.EnQue(gL);
            outBetaQ.EnQue(bOutL);
            gL = outGQ.DeQue<float>();
            bOutL = outBetaQ.DeQue<half>();
            AscendC::DataCopy(gOutGm[base], gL, gCopyLen);
            AscendC::DataCopy(betaOutGm[base], bOutL, bCopyLen);
            outGQ.FreeTensor(gL);
            outBetaQ.FreeTensor(bOutL);
        }
    }
}

// ===========================================================================
// 2. GDN Output RMSNorm + Sigmoid/SiLU Gate (30 layers/step)
//    Supports zero-copy strided Z (e.g., directly from mixed_qkvz[:, 2048:3072])
//    AND optional spec valid_tokens masking (eliminates _zero_padded_tokens!).
//    out[t, h, d] = (t < validTokens ? rmsnorm(x[t,h,:], w, eps) * act(z[t, zOff + h*D + d]) : 0)
// ===========================================================================
extern "C" __global__ __aicore__ void gdn_rmsnorm_gated_fp16_kernel(
    __gm__ uint8_t* xPtr,
    __gm__ uint8_t* zPtr,
    __gm__ uint8_t* wPtr,
    __gm__ uint8_t* validTokensPtr,
    __gm__ uint8_t* outPtr,
    uint32_t numTokens,
    uint32_t numHeads,
    uint32_t headDim,
    uint32_t zRowStride,
    uint32_t zColOffset,
    float eps,
    float invHeadDim,
    uint32_t actMode,
    uint32_t useValidMask) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint32_t totalTasks = numTokens * numHeads;
    if (blockIdx >= totalTasks) {
        return;
    }

    uint32_t bytes16 = headDim * sizeof(half);
    uint32_t bytes32 = headDim * sizeof(float);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inXQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inZQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inWQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> xF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> zF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> wF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sumBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scalarBuf;

    pipe.InitBuffer(inXQ, 1, bytes16);
    pipe.InitBuffer(inZQ, 1, bytes16);
    pipe.InitBuffer(inWQ, 1, bytes16);
    pipe.InitBuffer(outQ, 1, bytes16);
    pipe.InitBuffer(xF32Buf, bytes32);
    pipe.InitBuffer(zF32Buf, bytes32);
    pipe.InitBuffer(wF32Buf, bytes32);
    pipe.InitBuffer(tmpBuf, bytes32);
    pipe.InitBuffer(workBuf, WORK_FLOATS * sizeof(float));
    pipe.InitBuffer(sumBuf, SCALAR_FLOATS * sizeof(float));
    pipe.InitBuffer(scalarBuf, SCALAR_FLOATS * sizeof(float));

    AscendC::GlobalTensor<half> xGm;
    AscendC::GlobalTensor<half> zGm;
    AscendC::GlobalTensor<half> wGm;
    AscendC::GlobalTensor<half> outGm;
    AscendC::GlobalTensor<int32_t> validGm;

    uint64_t totalElems = static_cast<uint64_t>(numTokens) * numHeads * headDim;
    xGm.SetGlobalBuffer((__gm__ half*)xPtr, totalElems);
    zGm.SetGlobalBuffer((__gm__ half*)zPtr, static_cast<uint64_t>(numTokens) * zRowStride);
    wGm.SetGlobalBuffer((__gm__ half*)wPtr, headDim);
    outGm.SetGlobalBuffer((__gm__ half*)outPtr, totalElems);

    int32_t validTokens = static_cast<int32_t>(numTokens);
    if (useValidMask != 0) {
        validGm.SetGlobalBuffer((__gm__ int32_t*)validTokensPtr, 1);
        validTokens = validGm.GetValue(0);
    }

    AscendC::LocalTensor<float> xF32 = xF32Buf.Get<float>();
    AscendC::LocalTensor<float> zF32 = zF32Buf.Get<float>();
    AscendC::LocalTensor<float> wF32 = wF32Buf.Get<float>();
    AscendC::LocalTensor<float> tmpF32 = tmpBuf.Get<float>();
    AscendC::LocalTensor<float> workL = workBuf.Get<float>();
    AscendC::LocalTensor<float> sumL = sumBuf.Get<float>();
    AscendC::LocalTensor<float> scalarL = scalarBuf.Get<float>();
    AscendC::Duplicate<float>(scalarL, 1.0f, SCALAR_FLOATS);
    AscendC::PipeBarrier<PIPE_V>();

    // Load shared norm weight [headDim] ONCE per core
    AscendC::LocalTensor<half> wL = inWQ.AllocTensor<half>();
    AscendC::DataCopy(wL, wGm[0], headDim);
    inWQ.EnQue(wL);
    wL = inWQ.DeQue<half>();
    AscendC::Cast(wF32, wL, AscendC::RoundMode::CAST_NONE, headDim);
    inWQ.FreeTensor(wL);
    AscendC::PipeBarrier<PIPE_V>();

    for (uint32_t task = blockIdx; task < totalTasks; task += blockNum) {
        uint32_t t = task / numHeads;
        uint32_t h = task % numHeads;
        uint64_t xOff = static_cast<uint64_t>(task) * headDim;

        if (static_cast<int32_t>(t) >= validTokens) {
            AscendC::LocalTensor<half> outL = outQ.AllocTensor<half>();
            AscendC::Duplicate<half>(outL, static_cast<half>(0.0f), headDim);
            outQ.EnQue(outL);
            outL = outQ.DeQue<half>();
            AscendC::DataCopy(outGm[xOff], outL, headDim);
            outQ.FreeTensor(outL);
            continue;
        }

        uint64_t zOff = static_cast<uint64_t>(t) * zRowStride + zColOffset + static_cast<uint64_t>(h) * headDim;

        AscendC::LocalTensor<half> xL = inXQ.AllocTensor<half>();
        AscendC::LocalTensor<half> zL = inZQ.AllocTensor<half>();
        AscendC::DataCopy(xL, xGm[xOff], headDim);
        AscendC::DataCopy(zL, zGm[zOff], headDim);
        inXQ.EnQue(xL);
        inZQ.EnQue(zL);

        xL = inXQ.DeQue<half>();
        zL = inZQ.DeQue<half>();
        AscendC::Cast(xF32, xL, AscendC::RoundMode::CAST_NONE, headDim);
        AscendC::Cast(zF32, zL, AscendC::RoundMode::CAST_NONE, headDim);
        inXQ.FreeTensor(xL);
        inZQ.FreeTensor(zL);
        AscendC::PipeBarrier<PIPE_V>();

        // RMSNorm(x, w, eps) in FP32
        AscendC::Mul(tmpF32, xF32, xF32, headDim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceSum<float>(sumL, tmpF32, workL, headDim);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        float invRms = ComputeScalarInvRmsF32(sumL.GetValue(0) * invHeadDim + eps, scalarL);

        AscendC::Muls(xF32, xF32, invRms, headDim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(xF32, xF32, wF32, headDim);
        AscendC::PipeBarrier<PIPE_V>();

        // Gate activation: actMode==0 -> sigmoid(z), actMode==1 -> silu(z) = z * sigmoid(z)
        VectorSigmoidF32(tmpF32, zF32, headDim);
        if (actMode == 1) {
            AscendC::Mul(tmpF32, zF32, tmpF32, headDim);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Mul(xF32, xF32, tmpF32, headDim);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::LocalTensor<half> outL = outQ.AllocTensor<half>();
        AscendC::Cast(outL, xF32, AscendC::RoundMode::CAST_NONE, headDim);
        outQ.EnQue(outL);
        outL = outQ.DeQue<half>();
        AscendC::DataCopy(outGm[xOff], outL, headDim);
        outQ.FreeTensor(outL);
    }
}

// ===========================================================================
// 3. Fused MoE Router Top-K Softmax + Renorm + Token-Expert Sort/Scatter +
//    Int64 Cumsum group_list (40+1 layers/step, for T <= 32, E <= 256, K <= 8)
//    Replaces:
//      npu_moe_gating_top_k_softmax + renorm/cast + npu_moe_init_routing_v2 + .to(int64)
//    Outputs:
//      sortedHidden   : [T * K, H] FP16 (rows ordered by ascending expert id)
//      expandedRowIdx : [T * K] int32   (expandedRowIdx[t*K + k] = pos in sortedHidden)
//      groupList      : [E] int64       (cumulative sum of token counts per expert)
//      topkWeights    : [wAligned] FP16 (first T*K elems = normalized top-K weights * scale)
// ===========================================================================
extern "C" __global__ __aicore__ void moe_routing_fused_fp16_kernel(
    __gm__ uint8_t* hiddenPtr,
    __gm__ uint8_t* routerLogitsPtr,
    __gm__ uint8_t* sortedHiddenPtr,
    __gm__ uint8_t* expandedRowIdxPtr,
    __gm__ uint8_t* groupListPtr,
    __gm__ uint8_t* topkWeightsPtr,
    uint32_t numTokens,
    uint32_t hiddenSize,
    uint32_t numExperts,
    uint32_t topK,
    uint32_t renormalize,
    float routedScale,
    uint32_t weightsAlignedElems) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint32_t totalRows = numTokens * topK;
    if (blockIdx >= totalRows && blockIdx > 0) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inLogitsQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inHidQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outHidQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outIdxQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outGlQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outWQ;

    AscendC::TBuf<AscendC::TPosition::VECCALC> logitsF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maxBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scalarBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> wF32Buf;

    uint32_t idxAligned = ((totalRows + 7U) / 8U) * 8U;

    pipe.InitBuffer(inLogitsQ, 1, numExperts * sizeof(half));
    pipe.InitBuffer(inHidQ, 1, hiddenSize * sizeof(half));
    pipe.InitBuffer(outHidQ, 1, hiddenSize * sizeof(half));
    pipe.InitBuffer(logitsF32Buf, numExperts * sizeof(float));
    pipe.InitBuffer(tmpF32Buf, numExperts * sizeof(float));
    pipe.InitBuffer(workBuf, WORK_FLOATS * sizeof(float));
    pipe.InitBuffer(maxBuf, SCALAR_FLOATS * sizeof(float));
    pipe.InitBuffer(scalarBuf, SCALAR_FLOATS * sizeof(float));
    if (blockIdx == 0) {
        pipe.InitBuffer(outIdxQ, 1, idxAligned * sizeof(int32_t));
        pipe.InitBuffer(outGlQ, 1, numExperts * sizeof(int64_t));
        pipe.InitBuffer(outWQ, 1, weightsAlignedElems * sizeof(half));
        pipe.InitBuffer(wF32Buf, weightsAlignedElems * sizeof(float));
    }

    AscendC::GlobalTensor<half> hidGm;
    AscendC::GlobalTensor<half> logitsGm;
    AscendC::GlobalTensor<half> sortedHidGm;
    AscendC::GlobalTensor<int32_t> rowIdxGm;
    AscendC::GlobalTensor<int64_t> glGm;
    AscendC::GlobalTensor<half> wGm;

    hidGm.SetGlobalBuffer((__gm__ half*)hiddenPtr, static_cast<uint64_t>(numTokens) * hiddenSize);
    logitsGm.SetGlobalBuffer((__gm__ half*)routerLogitsPtr, static_cast<uint64_t>(numTokens) * numExperts);
    sortedHidGm.SetGlobalBuffer((__gm__ half*)sortedHiddenPtr, static_cast<uint64_t>(totalRows) * hiddenSize);
    rowIdxGm.SetGlobalBuffer((__gm__ int32_t*)expandedRowIdxPtr, idxAligned);
    glGm.SetGlobalBuffer((__gm__ int64_t*)groupListPtr, numExperts);
    wGm.SetGlobalBuffer((__gm__ half*)topkWeightsPtr, weightsAlignedElems);

    AscendC::LocalTensor<float> logitsF32 = logitsF32Buf.Get<float>();
    AscendC::LocalTensor<float> tmpF32 = tmpF32Buf.Get<float>();
    AscendC::LocalTensor<float> workL = workBuf.Get<float>();
    AscendC::LocalTensor<float> maxL = maxBuf.Get<float>();
    AscendC::LocalTensor<float> scalarL = scalarBuf.Get<float>();
    AscendC::Duplicate<float>(scalarL, 1.0f, SCALAR_FLOATS);
    AscendC::PipeBarrier<PIPE_V>();

    // Fast-path for T=1 on cores 1..7: all topK rows copy hidden_states[0] directly
    // without repeating top-K routing on non-zero cores!
    if (numTokens == 1 && blockIdx > 0) {
        AscendC::LocalTensor<half> inL = inHidQ.AllocTensor<half>();
        AscendC::DataCopy(inL, hidGm[0], hiddenSize);
        inHidQ.EnQue(inL);
        inL = inHidQ.DeQue<half>();
        AscendC::LocalTensor<half> outL = outHidQ.AllocTensor<half>();
        AscendC::DataCopy(outL, inL, hiddenSize);
        inHidQ.FreeTensor(inL);
        outHidQ.EnQue(outL);
        outL = outHidQ.DeQue<half>();
        for (uint32_t pos = blockIdx; pos < totalRows; pos += blockNum) {
            AscendC::DataCopy(sortedHidGm[static_cast<uint64_t>(pos) * hiddenSize], outL, hiddenSize);
        }
        outHidQ.FreeTensor(outL);
        return;
    }

    // Stack-resident routing tables (tiny: T<=32, K<=8, E<=256 -> ~3 KB stack)
    uint32_t topIds[MAX_MOE_SMALL_T * MAX_MOE_TOPK];
    float topWeights[MAX_MOE_SMALL_T * MAX_MOE_TOPK];
    uint32_t counts[MAX_MOE_EXPERTS];
    uint32_t offsets[MAX_MOE_EXPERTS];
    uint32_t sortedTok[MAX_MOE_SMALL_T * MAX_MOE_TOPK];
    int32_t rowIdxMap[MAX_MOE_SMALL_T * MAX_MOE_TOPK];

    for (uint32_t e = 0; e < numExperts; ++e) {
        counts[e] = 0;
    }

    // Step 1: Deterministic top-K + softmax per token (non-zero cores skip exp/weights!)
    for (uint32_t t = 0; t < numTokens; ++t) {
        AscendC::LocalTensor<half> lgL = inLogitsQ.AllocTensor<half>();
        AscendC::DataCopy(lgL, logitsGm[static_cast<uint64_t>(t) * numExperts], numExperts);
        inLogitsQ.EnQue(lgL);
        lgL = inLogitsQ.DeQue<half>();
        AscendC::Cast(logitsF32, lgL, AscendC::RoundMode::CAST_NONE, numExperts);
        inLogitsQ.FreeTensor(lgL);
        AscendC::PipeBarrier<PIPE_V>();

        float fullDenom = 1.0f;
        float globalMax = 0.0f;
        if (blockIdx == 0 && renormalize == 0) {
            AscendC::ReduceMax<float>(maxL, logitsF32, workL, numExperts, false);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            globalMax = maxL.GetValue(0);
            AscendC::Adds(tmpF32, logitsF32, -globalMax, numExperts);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(tmpF32, tmpF32, numExperts);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceSum<float>(maxL, tmpF32, workL, numExperts);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            fullDenom = maxL.GetValue(0);
        }

        // Vector ReduceMax(calIndex=true) x topK to pick exact top-K indices & logits
        float kLogits[MAX_MOE_TOPK];
        for (uint32_t k = 0; k < topK; ++k) {
            AscendC::ReduceMax<float>(maxL, logitsF32, workL, numExperts, true);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            float mv = maxL.GetValue(0);
            uint32_t mi = maxL.ReinterpretCast<uint32_t>().GetValue(1);
            if (mi >= numExperts) {
                mi = 0;
            }
            kLogits[k] = mv;
            topIds[t * topK + k] = mi;
            counts[mi] += 1;
            if (k + 1 < topK) {
                logitsF32.SetValue(mi, -3.4028234e38f);
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            }
        }

        // Only Core 0 needs softmax weights!
        if (blockIdx == 0) {
            float refMax = (renormalize != 0) ? kLogits[0] : globalMax;
            AscendC::Duplicate<float>(scalarL, -80.0f, SCALAR_FLOATS);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            for (uint32_t k = 0; k < topK; ++k) {
                scalarL.SetValue(k, kLogits[k] - refMax);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::Exp(scalarL, scalarL, SCALAR_FLOATS);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

            float sumExp = 0.0f;
            for (uint32_t k = 0; k < topK; ++k) {
                float ev = scalarL.GetValue(k);
                topWeights[t * topK + k] = ev;
                sumExp += ev;
            }
            float invDenom = routedScale / ((renormalize != 0) ? sumExp : fullDenom);
            for (uint32_t k = 0; k < topK; ++k) {
                topWeights[t * topK + k] *= invDenom;
            }
        }
    }

    // Step 2: Prefix sum over experts -> offsets & counting sort scatter map
    uint32_t running = 0;
    for (uint32_t e = 0; e < numExperts; ++e) {
        offsets[e] = running;
        running += counts[e];
    }
    for (uint32_t t = 0; t < numTokens; ++t) {
        for (uint32_t k = 0; k < topK; ++k) {
            uint32_t slot = t * topK + k;
            uint32_t e = topIds[slot];
            uint32_t pos = offsets[e]++;
            sortedTok[pos] = t;
            rowIdxMap[slot] = static_cast<int32_t>(pos);
        }
    }

    // Step 3: Core 0 writes groupList [E] int64, expandedRowIdx [T*K] int32, topkWeights [T*K] FP16
    if (blockIdx == 0) {
        AscendC::LocalTensor<int64_t> glL = outGlQ.AllocTensor<int64_t>();
        AscendC::LocalTensor<int32_t> idxL = outIdxQ.AllocTensor<int32_t>();
        AscendC::LocalTensor<float> wF32 = wF32Buf.Get<float>();
        AscendC::LocalTensor<half> wOutL = outWQ.AllocTensor<half>();

        // After counting sort, offsets[e] holds the EXACT cumulative sum for expert e!
        for (uint32_t e = 0; e < numExperts; ++e) {
            glL.SetValue(e, static_cast<int64_t>(offsets[e]));
        }
        for (uint32_t i = 0; i < idxAligned; ++i) {
            idxL.SetValue(i, i < totalRows ? rowIdxMap[i] : 0);
        }
        for (uint32_t i = 0; i < weightsAlignedElems; ++i) {
            wF32.SetValue(i, i < totalRows ? topWeights[i] : 0.0f);
        }
        // Explicit S->V for wF32 cast AND explicit S->MTE3 for scalar-written glL/idxL!
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
        AscendC::Cast(wOutL, wF32, AscendC::RoundMode::CAST_NONE, weightsAlignedElems);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);

        outGlQ.EnQue(glL);
        outIdxQ.EnQue(idxL);
        outWQ.EnQue(wOutL);

        glL = outGlQ.DeQue<int64_t>();
        idxL = outIdxQ.DeQue<int32_t>();
        wOutL = outWQ.DeQue<half>();
        AscendC::DataCopy(glGm[0], glL, numExperts);
        AscendC::DataCopy(rowIdxGm[0], idxL, idxAligned);
        AscendC::DataCopy(wGm[0], wOutL, weightsAlignedElems);
        outGlQ.FreeTensor(glL);
        outIdxQ.FreeTensor(idxL);
        outWQ.FreeTensor(wOutL);
    }

    // Step 4: All 8 AI Cores scatter sorted_hidden_states[pos] = hidden_states[sortedTok[pos]]
    for (uint32_t pos = blockIdx; pos < totalRows; pos += blockNum) {
        uint32_t srcTok = sortedTok[pos];
        AscendC::LocalTensor<half> inL = inHidQ.AllocTensor<half>();
        AscendC::DataCopy(inL, hidGm[static_cast<uint64_t>(srcTok) * hiddenSize], hiddenSize);
        inHidQ.EnQue(inL);
        inL = inHidQ.DeQue<half>();
        AscendC::LocalTensor<half> outL = outHidQ.AllocTensor<half>();
        AscendC::DataCopy(outL, inL, hiddenSize);
        inHidQ.FreeTensor(inL);
        outHidQ.EnQue(outL);
        outL = outHidQ.DeQue<half>();
        AscendC::DataCopy(sortedHidGm[static_cast<uint64_t>(pos) * hiddenSize], outL, hiddenSize);
        outHidQ.FreeTensor(outL);
    }
}

// ===========================================================================
// 4. Fused MoE Token Unpermute + Shared Expert Gate (dot+sigmoid) + Shared Add
//    Replaces:
//      npu_moe_token_unpermute + shared_expert_gate(x) + sigmoid + mul + add
//    out[t, c] = sigmoid(dot(x[t], wSharedGate)) * sharedDown[t, c]
//                + sum_{k=0..K-1} topkWeights[t, k] * gmm2Out[expandedRowIdx[t*K + k], c]
//    Tiles columns when numTokens < 8 so even B=1 saturates all 8 AI Cores!
// ===========================================================================
extern "C" __global__ __aicore__ void moe_unpermute_shared_add_fp16_kernel(
    __gm__ uint8_t* gmm2OutPtr,
    __gm__ uint8_t* expandedRowIdxPtr,
    __gm__ uint8_t* topkWeightsPtr,
    __gm__ uint8_t* sharedDownPtr,
    __gm__ uint8_t* xPtr,
    __gm__ uint8_t* wSharedGatePtr,
    __gm__ uint8_t* outPtr,
    uint32_t numTokens,
    uint32_t hiddenSize,
    uint32_t topK,
    uint32_t colTiles,
    uint32_t hasShared,
    uint32_t hasSharedGate) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint32_t totalTasks = numTokens * colTiles;
    if (blockIdx >= totalTasks) {
        return;
    }

    uint32_t tileLen = hiddenSize / colTiles;
    uint32_t tileBytes16 = tileLen * sizeof(half);
    uint32_t tileBytes32 = tileLen * sizeof(float);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inTileQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outTileQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> accF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scalarBuf;

    // Optional full-row buffers for shared_expert_gate dot(x[t], wSharedGate)
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inXQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inWGQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gateXF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gateWF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sumBuf;

    pipe.InitBuffer(inTileQ, 1, tileBytes16);
    pipe.InitBuffer(outTileQ, 1, tileBytes16);
    pipe.InitBuffer(accF32Buf, tileBytes32);
    pipe.InitBuffer(tmpF32Buf, tileBytes32);
    pipe.InitBuffer(scalarBuf, SCALAR_FLOATS * sizeof(float));
    if (hasShared != 0 && hasSharedGate != 0) {
        pipe.InitBuffer(inXQ, 1, hiddenSize * sizeof(half));
        pipe.InitBuffer(inWGQ, 1, hiddenSize * sizeof(half));
        pipe.InitBuffer(gateXF32Buf, hiddenSize * sizeof(float));
        pipe.InitBuffer(gateWF32Buf, hiddenSize * sizeof(float));
        pipe.InitBuffer(workBuf, WORK_FLOATS * sizeof(float));
        pipe.InitBuffer(sumBuf, SCALAR_FLOATS * sizeof(float));
    }

    AscendC::GlobalTensor<half> gmm2Gm;
    AscendC::GlobalTensor<int32_t> rowIdxGm;
    AscendC::GlobalTensor<half> topkWGm;
    AscendC::GlobalTensor<half> sharedDnGm;
    AscendC::GlobalTensor<half> xGm;
    AscendC::GlobalTensor<half> wGateGm;
    AscendC::GlobalTensor<half> outGm;

    gmm2Gm.SetGlobalBuffer((__gm__ half*)gmm2OutPtr, static_cast<uint64_t>(numTokens) * topK * hiddenSize);
    rowIdxGm.SetGlobalBuffer((__gm__ int32_t*)expandedRowIdxPtr, static_cast<uint64_t>(numTokens) * topK);
    topkWGm.SetGlobalBuffer((__gm__ half*)topkWeightsPtr, static_cast<uint64_t>(numTokens) * topK);
    outGm.SetGlobalBuffer((__gm__ half*)outPtr, static_cast<uint64_t>(numTokens) * hiddenSize);
    if (hasShared != 0) {
        sharedDnGm.SetGlobalBuffer((__gm__ half*)sharedDownPtr, static_cast<uint64_t>(numTokens) * hiddenSize);
        if (hasSharedGate != 0) {
            xGm.SetGlobalBuffer((__gm__ half*)xPtr, static_cast<uint64_t>(numTokens) * hiddenSize);
            wGateGm.SetGlobalBuffer((__gm__ half*)wSharedGatePtr, hiddenSize);
        }
    }

    AscendC::LocalTensor<float> accF32 = accF32Buf.Get<float>();
    AscendC::LocalTensor<float> tmpF32 = tmpF32Buf.Get<float>();
    AscendC::LocalTensor<float> scalarL = scalarBuf.Get<float>();
    AscendC::Duplicate<float>(scalarL, 1.0f, SCALAR_FLOATS);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::LocalTensor<float> gateWF32;
    if (hasShared != 0 && hasSharedGate != 0) {
        gateWF32 = gateWF32Buf.Get<float>();
        AscendC::LocalTensor<half> wL = inWGQ.AllocTensor<half>();
        AscendC::DataCopy(wL, wGateGm[0], hiddenSize);
        inWGQ.EnQue(wL);
        wL = inWGQ.DeQue<half>();
        AscendC::Cast(gateWF32, wL, AscendC::RoundMode::CAST_NONE, hiddenSize);
        inWGQ.FreeTensor(wL);
        AscendC::PipeBarrier<PIPE_V>();
    }

    uint32_t cachedGateTok = 0xFFFFFFFFU;
    float cachedGateScale = 1.0f;

    for (uint32_t task = blockIdx; task < totalTasks; task += blockNum) {
        uint32_t t = task / colTiles;
        uint32_t tile = task % colTiles;
        uint64_t colOff = static_cast<uint64_t>(tile) * tileLen;

        // Compute shared_expert gate scale once per token on this core
        float gateScale = 1.0f;
        if (hasShared != 0 && hasSharedGate != 0) {
            if (t != cachedGateTok) {
                AscendC::LocalTensor<float> gateXF32 = gateXF32Buf.Get<float>();
                AscendC::LocalTensor<float> workL = workBuf.Get<float>();
                AscendC::LocalTensor<float> sumL = sumBuf.Get<float>();
                AscendC::LocalTensor<half> xL = inXQ.AllocTensor<half>();
                AscendC::DataCopy(xL, xGm[static_cast<uint64_t>(t) * hiddenSize], hiddenSize);
                inXQ.EnQue(xL);
                xL = inXQ.DeQue<half>();
                AscendC::Cast(gateXF32, xL, AscendC::RoundMode::CAST_NONE, hiddenSize);
                inXQ.FreeTensor(xL);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(gateXF32, gateXF32, gateWF32, hiddenSize);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceSum<float>(sumL, gateXF32, workL, hiddenSize);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                cachedGateScale = ComputeScalarSigmoidF32(sumL.GetValue(0), scalarL);
                cachedGateTok = t;
            }
            gateScale = cachedGateScale;
        }

        // Initialize accumulator with shared_down * gateScale (or 0)
        if (hasShared != 0) {
            AscendC::LocalTensor<half> shL = inTileQ.AllocTensor<half>();
            AscendC::DataCopy(shL, sharedDnGm[static_cast<uint64_t>(t) * hiddenSize + colOff], tileLen);
            inTileQ.EnQue(shL);
            shL = inTileQ.DeQue<half>();
            AscendC::Cast(accF32, shL, AscendC::RoundMode::CAST_NONE, tileLen);
            inTileQ.FreeTensor(shL);
            AscendC::PipeBarrier<PIPE_V>();
            if (hasSharedGate != 0) {
                AscendC::Muls(accF32, accF32, gateScale, tileLen);
                AscendC::PipeBarrier<PIPE_V>();
            }
        } else {
            AscendC::Duplicate<float>(accF32, 0.0f, tileLen);
            AscendC::PipeBarrier<PIPE_V>();
        }

        // Accumulate sum_{k=0..topK-1} topkWeights[t, k] * gmm2Out[expandedRowIdx[t*K + k], colOff..]
        for (uint32_t k = 0; k < topK; ++k) {
            uint64_t slot = static_cast<uint64_t>(t) * topK + k;
            int32_t pos = rowIdxGm.GetValue(slot);
            float w = static_cast<float>(topkWGm.GetValue(slot));
            AscendC::LocalTensor<half> eL = inTileQ.AllocTensor<half>();
            AscendC::DataCopy(eL, gmm2Gm[static_cast<uint64_t>(pos) * hiddenSize + colOff], tileLen);
            inTileQ.EnQue(eL);
            eL = inTileQ.DeQue<half>();
            AscendC::Cast(tmpF32, eL, AscendC::RoundMode::CAST_NONE, tileLen);
            inTileQ.FreeTensor(eL);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Axpy(accF32, tmpF32, w, tileLen);
            AscendC::PipeBarrier<PIPE_V>();
        }

        AscendC::LocalTensor<half> outL = outTileQ.AllocTensor<half>();
        AscendC::Cast(outL, accF32, AscendC::RoundMode::CAST_NONE, tileLen);
        outTileQ.EnQue(outL);
        outL = outTileQ.DeQue<half>();
        AscendC::DataCopy(outGm[static_cast<uint64_t>(t) * hiddenSize + colOff], outL, tileLen);
        outTileQ.FreeTensor(outL);
    }
}

// ===========================================================================
// 5. Fused PLE Gate Kernel (1 layer/step)
//    Replaces 3x grouped_gemma_rmsnorm + dot + signed_sqrt + sigmoid + mul
//    Inputs: key [T, hc*H], value [T, H], hidden [T, hc*H],
//            normKeyW [hc*H], normQueryW [hc*H], normConvW [hc*H]
//    Outputs: gated [T, hc*H], normed [T, hc*H]
// ===========================================================================
extern "C" __global__ __aicore__ void ple_gate_fp16_kernel(
    __gm__ uint8_t* keyPtr,
    __gm__ uint8_t* valuePtr,
    __gm__ uint8_t* hiddenPtr,
    __gm__ uint8_t* normKeyWPtr,
    __gm__ uint8_t* normQueryWPtr,
    __gm__ uint8_t* normConvWPtr,
    __gm__ uint8_t* gatedOutPtr,
    __gm__ uint8_t* normedOutPtr,
    uint32_t numTokens,
    uint32_t hcCount,
    uint32_t groupDim,
    float eps,
    float invDim,
    float invSqrtDim) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint32_t totalTasks = numTokens * hcCount;
    if (blockIdx >= totalTasks) {
        return;
    }

    uint32_t bytes16 = groupDim * sizeof(half);
    uint32_t bytes32 = groupDim * sizeof(float);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inAQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inBQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outGatedQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outNormedQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> kF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> qF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sumBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scalarBuf;

    pipe.InitBuffer(inAQ, 1, bytes16);
    pipe.InitBuffer(inBQ, 1, bytes16);
    pipe.InitBuffer(outGatedQ, 1, bytes16);
    pipe.InitBuffer(outNormedQ, 1, bytes16);
    pipe.InitBuffer(kF32Buf, bytes32);
    pipe.InitBuffer(qF32Buf, bytes32);
    pipe.InitBuffer(tmpBuf, bytes32);
    pipe.InitBuffer(workBuf, WORK_FLOATS * sizeof(float));
    pipe.InitBuffer(sumBuf, SCALAR_FLOATS * sizeof(float));
    pipe.InitBuffer(scalarBuf, SCALAR_FLOATS * sizeof(float));

    AscendC::GlobalTensor<half> keyGm;
    AscendC::GlobalTensor<half> valGm;
    AscendC::GlobalTensor<half> hidGm;
    AscendC::GlobalTensor<half> nkGm;
    AscendC::GlobalTensor<half> nqGm;
    AscendC::GlobalTensor<half> ncGm;
    AscendC::GlobalTensor<half> gatedGm;
    AscendC::GlobalTensor<half> normedGm;

    uint64_t hcElems = static_cast<uint64_t>(numTokens) * hcCount * groupDim;
    uint64_t wElems = static_cast<uint64_t>(hcCount) * groupDim;
    keyGm.SetGlobalBuffer((__gm__ half*)keyPtr, hcElems);
    valGm.SetGlobalBuffer((__gm__ half*)valuePtr, static_cast<uint64_t>(numTokens) * groupDim);
    hidGm.SetGlobalBuffer((__gm__ half*)hiddenPtr, hcElems);
    nkGm.SetGlobalBuffer((__gm__ half*)normKeyWPtr, wElems);
    nqGm.SetGlobalBuffer((__gm__ half*)normQueryWPtr, wElems);
    ncGm.SetGlobalBuffer((__gm__ half*)normConvWPtr, wElems);
    gatedGm.SetGlobalBuffer((__gm__ half*)gatedOutPtr, hcElems);
    normedGm.SetGlobalBuffer((__gm__ half*)normedOutPtr, hcElems);

    AscendC::LocalTensor<float> kF32 = kF32Buf.Get<float>();
    AscendC::LocalTensor<float> qF32 = qF32Buf.Get<float>();
    AscendC::LocalTensor<float> tmpF32 = tmpBuf.Get<float>();
    AscendC::LocalTensor<float> workL = workBuf.Get<float>();
    AscendC::LocalTensor<float> sumL = sumBuf.Get<float>();
    AscendC::LocalTensor<float> scalarL = scalarBuf.Get<float>();
    AscendC::Duplicate<float>(scalarL, 1.0f, SCALAR_FLOATS);
    AscendC::PipeBarrier<PIPE_V>();

    for (uint32_t task = blockIdx; task < totalTasks; task += blockNum) {
        uint32_t t = task / hcCount;
        uint32_t s = task % hcCount;
        uint64_t streamOff = static_cast<uint64_t>(task) * groupDim;
        uint64_t wOff = static_cast<uint64_t>(s) * groupDim;

        // 1. Grouped Gemma RMSNorm on key
        AscendC::LocalTensor<half> aL = inAQ.AllocTensor<half>();
        AscendC::LocalTensor<half> bL = inBQ.AllocTensor<half>();
        AscendC::DataCopy(aL, keyGm[streamOff], groupDim);
        AscendC::DataCopy(bL, nkGm[wOff], groupDim);
        inAQ.EnQue(aL);
        inBQ.EnQue(bL);
        aL = inAQ.DeQue<half>();
        bL = inBQ.DeQue<half>();
        AscendC::Cast(kF32, aL, AscendC::RoundMode::CAST_NONE, groupDim);
        AscendC::Cast(tmpF32, bL, AscendC::RoundMode::CAST_NONE, groupDim);
        inAQ.FreeTensor(aL);
        inBQ.FreeTensor(bL);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Mul(qF32, kF32, kF32, groupDim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceSum<float>(sumL, qF32, workL, groupDim);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        float invRmsK = ComputeScalarInvRmsF32(sumL.GetValue(0) * invDim + eps, scalarL);
        AscendC::Adds(tmpF32, tmpF32, 1.0f, groupDim);
        AscendC::Muls(kF32, kF32, invRmsK, groupDim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(kF32, kF32, tmpF32, groupDim);
        AscendC::PipeBarrier<PIPE_V>();

        // 2. Grouped Gemma RMSNorm on query (hidden)
        aL = inAQ.AllocTensor<half>();
        bL = inBQ.AllocTensor<half>();
        AscendC::DataCopy(aL, hidGm[streamOff], groupDim);
        AscendC::DataCopy(bL, nqGm[wOff], groupDim);
        inAQ.EnQue(aL);
        inBQ.EnQue(bL);
        aL = inAQ.DeQue<half>();
        bL = inBQ.DeQue<half>();
        AscendC::Cast(qF32, aL, AscendC::RoundMode::CAST_NONE, groupDim);
        AscendC::Cast(tmpF32, bL, AscendC::RoundMode::CAST_NONE, groupDim);
        inAQ.FreeTensor(aL);
        inBQ.FreeTensor(bL);
        AscendC::PipeBarrier<PIPE_V>();

        // Reuse outGatedQ temporarily? No, we need kF32 intact -> compute q^2 in kF32? No, keep kF32!
        // Compute q^2 into tmpF32 AFTER saving (1+nq)? Better: load nq AFTER ReduceSum!
        // Actually we can compute dot(k_n, q_n) using q_raw * (1+nq) * invRmsQ directly!
        // Wait: we already have tmpF32 = nq! Let's compute (1 + nq) * k_n into kF32 FIRST!
        // dot(k_n, q_n) = invRmsQ * sum((k_n * (1 + nq)) * q_raw)!! Zero extra UB needed!
        AscendC::Adds(tmpF32, tmpF32, 1.0f, groupDim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(kF32, kF32, tmpF32, groupDim);  // kF32 = k_n * (1 + nq)
        AscendC::Mul(tmpF32, qF32, qF32, groupDim);  // tmpF32 = q_raw^2
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceSum<float>(sumL, tmpF32, workL, groupDim);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        float invRmsQ = ComputeScalarInvRmsF32(sumL.GetValue(0) * invDim + eps, scalarL);

        // Scaled dot product d = invSqrtDim * invRmsQ * sum(k_n * (1+nq) * q_raw)
        AscendC::Mul(tmpF32, kF32, qF32, groupDim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceSum<float>(sumL, tmpF32, workL, groupDim);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        float d = sumL.GetValue(0) * invRmsQ * invSqrtDim;

        // g = sigmoid(sign(d) * sqrt(max(|d|, 1e-6)))
        float absD = d >= 0.0f ? d : -d;
        float clampedD = absD > 1e-6f ? absD : 1e-6f;
        float invSqrtD = ComputeScalarInvRmsF32(clampedD, scalarL);
        float sqrtD = clampedD * invSqrtD;
        float signedSqrt = (d > 0.0f) ? sqrtD : ((d < 0.0f) ? -sqrtD : 0.0f);
        float gate = ComputeScalarSigmoidF32(signedSqrt, scalarL);

        // 3. gated = (gate * value).to(fp16), then conv Gemma RMSNorm(gated, normConvW)
        aL = inAQ.AllocTensor<half>();
        bL = inBQ.AllocTensor<half>();
        AscendC::DataCopy(aL, valGm[static_cast<uint64_t>(t) * groupDim], groupDim);
        AscendC::DataCopy(bL, ncGm[wOff], groupDim);
        inAQ.EnQue(aL);
        inBQ.EnQue(bL);
        aL = inAQ.DeQue<half>();
        bL = inBQ.DeQue<half>();
        AscendC::Cast(qF32, aL, AscendC::RoundMode::CAST_NONE, groupDim);
        AscendC::Cast(tmpF32, bL, AscendC::RoundMode::CAST_NONE, groupDim);
        inAQ.FreeTensor(aL);
        inBQ.FreeTensor(bL);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Muls(qF32, qF32, gate, groupDim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::LocalTensor<half> gatedL = outGatedQ.AllocTensor<half>();
        AscendC::Cast(gatedL, qF32, AscendC::RoundMode::CAST_NONE, groupDim);
        AscendC::PipeBarrier<PIPE_V>();
        // Preserve exact FP16 materialization boundary before conv RMSNorm
        AscendC::Cast(qF32, gatedL, AscendC::RoundMode::CAST_NONE, groupDim);
        AscendC::PipeBarrier<PIPE_V>();
        outGatedQ.EnQue(gatedL);
        gatedL = outGatedQ.DeQue<half>();
        AscendC::DataCopy(gatedGm[streamOff], gatedL, groupDim);
        outGatedQ.FreeTensor(gatedL);

        AscendC::Mul(kF32, qF32, qF32, groupDim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceSum<float>(sumL, kF32, workL, groupDim);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        float invRmsG = ComputeScalarInvRmsF32(sumL.GetValue(0) * invDim + eps, scalarL);

        AscendC::Adds(tmpF32, tmpF32, 1.0f, groupDim);
        AscendC::Muls(qF32, qF32, invRmsG, groupDim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(qF32, qF32, tmpF32, groupDim);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::LocalTensor<half> normedL = outNormedQ.AllocTensor<half>();
        AscendC::Cast(normedL, qF32, AscendC::RoundMode::CAST_NONE, groupDim);
        outNormedQ.EnQue(normedL);
        normedL = outNormedQ.DeQue<half>();
        AscendC::DataCopy(normedGm[streamOff], normedL, groupDim);
        outNormedQ.FreeTensor(normedL);
    }
}

// ===========================================================================
// C ABI Host Launch Wrappers
// ===========================================================================
extern "C" int launch_gdn_post_conv_prep_fp16(
    void* stream,
    void* mixed_qkv,
    void* ba,
    void* neg_exp_a,
    void* dt_bias,
    void* q_out,
    void* k_out,
    void* v_out,
    void* g_out,
    void* beta_out,
    uint32_t num_tokens,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t head_dim,
    uint32_t beta_aligned_elems,
    float eps,
    float softplus_beta,
    float softplus_threshold) {
    if (num_tokens == 0 || num_k_heads == 0 || num_v_heads == 0 || head_dim == 0) {
        return 0;
    }
    if (num_v_heads > 32U || (num_v_heads % 8U != 0U) || head_dim < 128U || (head_dim % 16U != 0U)) {
        return -1;
    }
    uint32_t minBetaAligned = ((num_tokens * num_v_heads + 15U) / 16U) * 16U;
    if (beta_aligned_elems < minBetaAligned || softplus_beta <= 0.0f) {
        return -1;
    }
    uint32_t totalQk = num_tokens * num_k_heads * 2U;
    uint32_t totalV = num_tokens * num_v_heads;
    uint32_t totalTasks = totalQk > totalV ? totalQk : totalV;
    uint32_t blockDim = totalTasks < MAX_310P_CORES ? totalTasks : MAX_310P_CORES;
    if (blockDim == 0) {
        blockDim = 1;
    }
    float invBeta = 1.0f / softplus_beta;
    gdn_post_conv_prep_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(mixed_qkv),
        reinterpret_cast<uint8_t*>(ba),
        reinterpret_cast<uint8_t*>(neg_exp_a),
        reinterpret_cast<uint8_t*>(dt_bias),
        reinterpret_cast<uint8_t*>(q_out),
        reinterpret_cast<uint8_t*>(k_out),
        reinterpret_cast<uint8_t*>(v_out),
        reinterpret_cast<uint8_t*>(g_out),
        reinterpret_cast<uint8_t*>(beta_out),
        num_tokens,
        num_k_heads,
        num_v_heads,
        head_dim,
        beta_aligned_elems,
        eps,
        softplus_beta,
        invBeta,
        softplus_threshold);
    return 0;
}

extern "C" int launch_gdn_rmsnorm_gated_fp16(
    void* stream,
    void* x,
    void* z,
    void* weight,
    void* valid_tokens,
    void* out,
    uint32_t num_tokens,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t z_row_stride,
    uint32_t z_col_offset,
    float eps,
    uint32_t act_mode,
    uint32_t use_valid_mask) {
    if (num_tokens == 0 || num_heads == 0 || head_dim == 0) {
        return 0;
    }
    if ((head_dim % 16U != 0U) || (z_row_stride % 16U != 0U) || (z_col_offset % 16U != 0U) ||
        (z_col_offset + num_heads * head_dim > z_row_stride)) {
        return -1;
    }
    uint32_t totalTasks = num_tokens * num_heads;
    uint32_t blockDim = totalTasks < MAX_310P_CORES ? totalTasks : MAX_310P_CORES;
    float invHeadDim = 1.0f / static_cast<float>(head_dim);
    gdn_rmsnorm_gated_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x),
        reinterpret_cast<uint8_t*>(z),
        reinterpret_cast<uint8_t*>(weight),
        reinterpret_cast<uint8_t*>(valid_tokens),
        reinterpret_cast<uint8_t*>(out),
        num_tokens,
        num_heads,
        head_dim,
        z_row_stride,
        z_col_offset,
        eps,
        invHeadDim,
        act_mode,
        use_valid_mask);
    return 0;
}

extern "C" int launch_moe_routing_fused_fp16(
    void* stream,
    void* hidden_states,
    void* router_logits,
    void* sorted_hidden,
    void* expanded_row_idx,
    void* group_list,
    void* topk_weights,
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t renormalize,
    float routed_scale,
    uint32_t weights_aligned_elems) {
    if (num_tokens == 0 || num_tokens > MAX_MOE_SMALL_T || num_experts == 0 ||
        num_experts > MAX_MOE_EXPERTS || (num_experts % 16U != 0U) ||
        hidden_size == 0 || (hidden_size % 16U != 0U) ||
        top_k == 0 || top_k > MAX_MOE_TOPK || top_k > num_experts) {
        return -1;
    }
    uint32_t minWAligned = ((num_tokens * top_k + 15U) / 16U) * 16U;
    if (weights_aligned_elems < minWAligned) {
        return -1;
    }
    uint32_t totalRows = num_tokens * top_k;
    uint32_t blockDim = totalRows < MAX_310P_CORES ? totalRows : MAX_310P_CORES;
    moe_routing_fused_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(hidden_states),
        reinterpret_cast<uint8_t*>(router_logits),
        reinterpret_cast<uint8_t*>(sorted_hidden),
        reinterpret_cast<uint8_t*>(expanded_row_idx),
        reinterpret_cast<uint8_t*>(group_list),
        reinterpret_cast<uint8_t*>(topk_weights),
        num_tokens,
        hidden_size,
        num_experts,
        top_k,
        renormalize,
        routed_scale,
        weights_aligned_elems);
    return 0;
}

extern "C" int launch_moe_unpermute_shared_add_fp16(
    void* stream,
    void* gmm2_out,
    void* expanded_row_idx,
    void* topk_weights,
    void* shared_down,
    void* x,
    void* w_shared_gate,
    void* out,
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t top_k,
    uint32_t has_shared,
    uint32_t has_shared_gate) {
    if (num_tokens == 0 || hidden_size == 0 || top_k == 0) {
        return 0;
    }
    if ((hidden_size % 16U != 0U) || top_k > MAX_MOE_TOPK) {
        return -1;
    }
    // Choose column tiling to saturate all 8 AI Cores while keeping tileLen 32B-aligned
    uint32_t colTiles = 1;
    if (num_tokens == 1 && (hidden_size % 128 == 0)) {
        colTiles = 8;
    } else if (num_tokens <= 2 && (hidden_size % 64 == 0)) {
        colTiles = 4;
    } else if (num_tokens <= 4 && (hidden_size % 32 == 0)) {
        colTiles = 2;
    }
    uint32_t totalTasks = num_tokens * colTiles;
    uint32_t blockDim = totalTasks < MAX_310P_CORES ? totalTasks : MAX_310P_CORES;
    moe_unpermute_shared_add_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(gmm2_out),
        reinterpret_cast<uint8_t*>(expanded_row_idx),
        reinterpret_cast<uint8_t*>(topk_weights),
        reinterpret_cast<uint8_t*>(shared_down),
        reinterpret_cast<uint8_t*>(x),
        reinterpret_cast<uint8_t*>(w_shared_gate),
        reinterpret_cast<uint8_t*>(out),
        num_tokens,
        hidden_size,
        top_k,
        colTiles,
        has_shared,
        has_shared_gate);
    return 0;
}

extern "C" int launch_ple_gate_fp16(
    void* stream,
    void* key,
    void* value,
    void* hidden,
    void* norm_key_w,
    void* norm_query_w,
    void* norm_conv_w,
    void* gated_out,
    void* normed_out,
    uint32_t num_tokens,
    uint32_t hc_count,
    uint32_t group_dim,
    float eps,
    float inv_sqrt_dim) {
    if (num_tokens == 0 || hc_count == 0 || group_dim == 0) {
        return 0;
    }
    if (group_dim % 16U != 0U) {
        return -1;
    }
    uint32_t totalTasks = num_tokens * hc_count;
    uint32_t blockDim = totalTasks < MAX_310P_CORES ? totalTasks : MAX_310P_CORES;
    float invDim = 1.0f / static_cast<float>(group_dim);
    ple_gate_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(key),
        reinterpret_cast<uint8_t*>(value),
        reinterpret_cast<uint8_t*>(hidden),
        reinterpret_cast<uint8_t*>(norm_key_w),
        reinterpret_cast<uint8_t*>(norm_query_w),
        reinterpret_cast<uint8_t*>(norm_conv_w),
        reinterpret_cast<uint8_t*>(gated_out),
        reinterpret_cast<uint8_t*>(normed_out),
        num_tokens,
        hc_count,
        group_dim,
        eps,
        invDim,
        inv_sqrt_dim);
    return 0;
}
