// SPDX-License-Identifier: Apache-2.0
// Native Ascend C (dav-m200 / Atlas 300I Pro 310P3) UB-resident fused kernels
// for Qwen3.8-27B 64-layer dense backbone & 16-layer full-attention ops.
//
// Kernels:
//   1. dense_add_rmsnorm_quant_fp16_kernel :
//        Fused (x + residual) -> residual_out + GemmaRMSNorm(1+w) / RMSNorm(w)
//        + optional FP16 norm output + optional INT8 dynamic quantization
//        (ND [T, D] or FRACTAL_NZ [D/32, ceil(T/16), 16, 32]) with FP32
//        per-token scale (1-row/core scaleStride=8 for T<=32, 8-row-group
//        scaleStride=1 for T>=64 & prefill).
//   2. dense_swiglu_quant_fp16_kernel :
//        Fused SwiGLU (silu(gate) * up) + INT8 dynamic quantization (ND or NZ)
//        in ONE UB pass for [T, 2*4352] -> INT8 [T, 4352] + FP32 scale.
//   3. full_attn_qkv_rmsnorm_mrope_fp16_kernel :
//        Fused QKV+Gate split + Q/K GemmaRMSNorm(1+w) + Partial 1D/3D
//        Interleaved MRoPE (64/256) + contiguous V & Gate copy in ONE launch!
//        Fast-paths text-only tokens (pos0==pos1==pos2) to 1x cos/sin DMA.
//   4. full_attn_out_gate_quant_fp16_kernel :
//        Fused Attn Output Gate (attn_out * sigmoid(gate)) + optional INT8
//        dynamic quantization (ND or NZ) in ONE UB pass for [T, 1536].
//
// Numerical guarantees:
//   - All RMSNorm variance/rsqrt, SwiGLU sigmoid/mul, MRoPE sin/cos rotations,
//     attn output sigmoid gate, and dynamic-quant amax/scaling execute in FP32.
//   - Residual materialization preserves exact FP16 add -> RMSNorm boundary.
//   - Zero-row inputs produce exact scale=0.0f and int8=0 (matching
//     torch_npu.npu_dynamic_quant).
//   - Every kernel records cleanly as ONE single task node inside ACLGraph.

#include "kernel_operator.h"

namespace {

constexpr uint32_t MAX_310P_CORES = 8U;
constexpr uint32_t WORK_FLOATS = 256U;
constexpr uint32_t SCALAR_FLOATS = 8U;  // 32 bytes aligned

__aicore__ inline int64_t ClampPos(int64_t p, int64_t maxPosMinus1) {
    if (p < 0) return 0;
    if (p > maxPosMinus1) return maxPosMinus1;
    return p;
}

__aicore__ inline float ComputeScalarInvRmsF32(
    float meanSqPlusEps,
    AscendC::LocalTensor<float>& scalarBuf) {
    scalarBuf.SetValue(0, meanSqPlusEps);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
    AscendC::Rsqrt(scalarBuf, scalarBuf, SCALAR_FLOATS);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    return scalarBuf.GetValue(0);
}

// Vector FP32 sigmoid: dst = 1 / (1 + exp(clamp(-src, -40, 40)))
__aicore__ inline void VectorSigmoidF32(
    AscendC::LocalTensor<float>& dst,
    AscendC::LocalTensor<float>& src,
    uint32_t len) {
    AscendC::Muls(dst, src, -1.0f, len);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mins(dst, dst, 40.0f, len);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Maxs(dst, dst, -40.0f, len);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(dst, dst, len);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(dst, dst, 1.0f, len);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Reciprocal(dst, dst, len);
    AscendC::PipeBarrier<PIPE_V>();
}

// Quantize FP32 row [dim] in-place (consumes xF32) -> int8 in outQuantQ -> GM (ND or FRACTAL_NZ).
// Returns per-token scale = amax / 127.0f (0.0f if amax == 0.0f).
__aicore__ inline float QuantizeRowToGm(
    AscendC::LocalTensor<float>& xF32,
    AscendC::LocalTensor<float>& tmpF32,
    AscendC::LocalTensor<half>& qHalfL,
    AscendC::LocalTensor<float>& workL,
    AscendC::LocalTensor<float>& maxL,
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1>& outQuantQ,
    AscendC::GlobalTensor<int8_t>& quantGm,
    uint32_t row,
    uint32_t dim,
    uint32_t mTiles,
    uint32_t quantNz) {
    AscendC::Abs(tmpF32, xF32, dim);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ReduceMax<float>(maxL, tmpF32, workL, dim, false);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

    float amax = maxL.GetValue(0);
    float qScale = 0.0f;
    float invQScale = 0.0f;
    if (amax > 0.0f) {
        qScale = amax * (1.0f / 127.0f);
        invQScale = 127.0f / amax;
    }

    AscendC::Muls(xF32, xF32, invQScale, dim);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mins(xF32, xF32, 127.0f, dim);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Maxs(xF32, xF32, -127.0f, dim);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(qHalfL, xF32, AscendC::RoundMode::CAST_NONE, dim);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::LocalTensor<int8_t> qI8L = outQuantQ.AllocTensor<int8_t>();
    AscendC::Cast(qI8L, qHalfL, AscendC::RoundMode::CAST_ROUND, dim);
    outQuantQ.EnQue(qI8L);
    qI8L = outQuantQ.DeQue<int8_t>();

    if (quantNz != 0U) {
        // CANN FRACTAL_NZ (format 29) layout for [M, K] INT8: [K/32, ceil(M/16), 16, 32]
        uint32_t kTiles = dim / 32U;
        uint32_t mTile = row / 16U;
        uint32_t mIn = row % 16U;
        uint64_t dstOff = static_cast<uint64_t>(mTile) * 512ULL + static_cast<uint64_t>(mIn) * 32ULL;
        AscendC::DataCopyParams nzDc;
        nzDc.blockCount = static_cast<uint16_t>(kTiles);
        nzDc.blockLen = 1;  // 32 bytes = 32 int8s
        nzDc.srcStride = 0;
        nzDc.dstStride = static_cast<uint16_t>(mTiles * 16U - 1U);
        AscendC::DataCopy(quantGm[dstOff], qI8L, nzDc);
    } else {
        AscendC::DataCopy(quantGm[static_cast<uint64_t>(row) * dim], qI8L, dim);
    }
    outQuantQ.FreeTensor(qI8L);
    return qScale;
}

// Helper: load cos & sin [halfRope] in FP32 for a given row (1D RoPE or 3D MRoPE).
// Fast-paths text-only rows in 3D MRoPE (pos0 == pos1 == pos2) with 1x DMA!
__aicore__ inline void LoadCosSinF32(
    const AscendC::GlobalTensor<half>& csGm,
    AscendC::TQue<AscendC::QuePosition::VECIN, 1>& inCsQ,
    AscendC::LocalTensor<float>& cs0F32,
    AscendC::LocalTensor<float>& cs1F32,
    AscendC::LocalTensor<float>& cs2F32,
    AscendC::LocalTensor<float>& cosOut,
    AscendC::LocalTensor<float>& sinOut,
    int64_t pos0,
    int64_t pos1,
    int64_t pos2,
    uint32_t ropeDim,
    uint32_t maxPos,
    uint32_t isMrope,
    uint32_t mropeInterleaved,
    uint32_t sec0,
    uint32_t sec1,
    uint32_t sec2) {
    uint32_t halfRope = ropeDim >> 1;
    int64_t maxPosM1 = static_cast<int64_t>(maxPos) - 1;
    int64_t p0 = ClampPos(pos0, maxPosM1);

    if (!isMrope || (pos0 == pos1 && pos0 == pos2)) {
        AscendC::LocalTensor<half> csL = inCsQ.AllocTensor<half>();
        AscendC::DataCopy(csL, csGm[static_cast<uint64_t>(p0) * ropeDim], ropeDim);
        inCsQ.EnQue(csL);
        csL = inCsQ.DeQue<half>();
        AscendC::Cast(cs0F32, csL, AscendC::RoundMode::CAST_NONE, ropeDim);
        inCsQ.FreeTensor(csL);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::DataCopy(cosOut, cs0F32[0], halfRope);
        AscendC::DataCopy(sinOut, cs0F32[halfRope], halfRope);
        AscendC::PipeBarrier<PIPE_V>();
        return;
    }

    int64_t p1 = ClampPos(pos1, maxPosM1);
    int64_t p2 = ClampPos(pos2, maxPosM1);

    AscendC::LocalTensor<half> csL = inCsQ.AllocTensor<half>();
    AscendC::DataCopy(csL, csGm[static_cast<uint64_t>(p0) * ropeDim], ropeDim);
    inCsQ.EnQue(csL);
    csL = inCsQ.DeQue<half>();
    AscendC::Cast(cs0F32, csL, AscendC::RoundMode::CAST_NONE, ropeDim);
    inCsQ.FreeTensor(csL);

    csL = inCsQ.AllocTensor<half>();
    AscendC::DataCopy(csL, csGm[static_cast<uint64_t>(p1) * ropeDim], ropeDim);
    inCsQ.EnQue(csL);
    csL = inCsQ.DeQue<half>();
    AscendC::Cast(cs1F32, csL, AscendC::RoundMode::CAST_NONE, ropeDim);
    inCsQ.FreeTensor(csL);

    csL = inCsQ.AllocTensor<half>();
    AscendC::DataCopy(csL, csGm[static_cast<uint64_t>(p2) * ropeDim], ropeDim);
    inCsQ.EnQue(csL);
    csL = inCsQ.DeQue<half>();
    AscendC::Cast(cs2F32, csL, AscendC::RoundMode::CAST_NONE, ropeDim);
    inCsQ.FreeTensor(csL);

    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

    if (mropeInterleaved != 0U) {
        uint32_t sec1Limit = sec1 * 3U;
        uint32_t sec2Limit = sec2 * 3U;
        for (uint32_t j = 0; j < halfRope; ++j) {
            uint32_t mod3 = j % 3U;
            float cVal, sVal;
            if (mod3 == 1U && j < sec1Limit) {
                cVal = cs1F32.GetValue(j);
                sVal = cs1F32.GetValue(halfRope + j);
            } else if (mod3 == 2U && j < sec2Limit) {
                cVal = cs2F32.GetValue(j);
                sVal = cs2F32.GetValue(halfRope + j);
            } else {
                cVal = cs0F32.GetValue(j);
                sVal = cs0F32.GetValue(halfRope + j);
            }
            cosOut.SetValue(j, cVal);
            sinOut.SetValue(j, sVal);
        }
    } else {
        uint32_t hEnd = sec0 + sec1;
        for (uint32_t j = 0; j < halfRope; ++j) {
            float cVal, sVal;
            if (j < sec0) {
                cVal = cs0F32.GetValue(j);
                sVal = cs0F32.GetValue(halfRope + j);
            } else if (j < hEnd) {
                cVal = cs1F32.GetValue(j);
                sVal = cs1F32.GetValue(halfRope + j);
            } else {
                cVal = cs2F32.GetValue(j);
                sVal = cs2F32.GetValue(halfRope + j);
            }
            cosOut.SetValue(j, cVal);
            sinOut.SetValue(j, sVal);
        }
    }

    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
}

// Helper: in-place GemmaRMSNorm + partial NeoX RoPE on xF32 [headDim].
__aicore__ inline void ApplyGemmaRmsNormAndNeoXRopeF32(
    AscendC::LocalTensor<float>& xF32,
    AscendC::LocalTensor<float>& wP1F32,
    AscendC::LocalTensor<float>& tmpF32,
    AscendC::LocalTensor<float>& workL,
    AscendC::LocalTensor<float>& sumL,
    AscendC::LocalTensor<float>& scalarL,
    AscendC::LocalTensor<float>& cosL,
    AscendC::LocalTensor<float>& sinL,
    AscendC::LocalTensor<float>& rot0L,
    AscendC::LocalTensor<float>& rot1L,
    uint32_t headDim,
    uint32_t ropeDim,
    float invHeadDim,
    float eps) {
    // 1. GemmaRMSNorm in FP32
    AscendC::Mul(tmpF32, xF32, xF32, headDim);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ReduceSum<float>(sumL, tmpF32, workL, headDim);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    float meanSq = sumL.GetValue(0) * invHeadDim;
    float invRms = ComputeScalarInvRmsF32(meanSq + eps, scalarL);

    AscendC::Muls(xF32, xF32, invRms, headDim);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(xF32, xF32, wP1F32, headDim);
    AscendC::PipeBarrier<PIPE_V>();

    // 2. Partial NeoX RoPE on [0..halfRope) and [halfRope..ropeDim)
    uint32_t halfRope = ropeDim >> 1;
    AscendC::Mul(rot0L, xF32[0], cosL, halfRope);
    AscendC::Mul(tmpF32[0], xF32[halfRope], sinL, halfRope);
    AscendC::Mul(rot1L, xF32[halfRope], cosL, halfRope);
    AscendC::Mul(tmpF32[halfRope], xF32[0], sinL, halfRope);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(xF32[0], rot0L, tmpF32[0], halfRope);
    AscendC::Add(xF32[halfRope], rot1L, tmpF32[halfRope], halfRope);
    AscendC::PipeBarrier<PIPE_V>();
}

// Helper: process one Q or K/V head inside full_attn_qkv_rmsnorm_mrope_fp16_kernel.
__aicore__ inline void ProcessQkvHeadF32(
    uint32_t row,
    uint32_t localH,
    uint64_t rowBase,
    uint32_t numQHeads,
    uint32_t numKVHeads,
    uint32_t headDim,
    uint32_t ropeDim,
    uint32_t hasGate,
    uint32_t qMult,
    float invHeadDim,
    float qEps,
    float kEps,
    AscendC::GlobalTensor<half>& qkvGm,
    AscendC::GlobalTensor<half>& qOutGm,
    AscendC::GlobalTensor<half>& kOutGm,
    AscendC::GlobalTensor<half>& vOutGm,
    AscendC::GlobalTensor<half>& gateOutGm,
    AscendC::TQue<AscendC::QuePosition::VECIN, 1>& inXQ,
    AscendC::TQue<AscendC::QuePosition::VECIN, 1>& inCopyQ,
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1>& outQ,
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1>& outCopyQ,
    AscendC::LocalTensor<float>& xF32,
    AscendC::LocalTensor<float>& qwP1,
    AscendC::LocalTensor<float>& kwP1,
    AscendC::LocalTensor<float>& tmpF32,
    AscendC::LocalTensor<float>& workL,
    AscendC::LocalTensor<float>& sumL,
    AscendC::LocalTensor<float>& scalarL,
    AscendC::LocalTensor<float>& cosL,
    AscendC::LocalTensor<float>& sinL,
    AscendC::LocalTensor<float>& rot0L,
    AscendC::LocalTensor<float>& rot1L) {
    if (localH < numQHeads) {
        uint64_t qSrcOff = rowBase + static_cast<uint64_t>(qMult * localH) * headDim;
        uint64_t dstOff = (static_cast<uint64_t>(row) * numQHeads + localH) * headDim;

        AscendC::LocalTensor<half> xL = inXQ.AllocTensor<half>();
        AscendC::DataCopy(xL, qkvGm[qSrcOff], headDim);
        inXQ.EnQue(xL);

        if (hasGate != 0U) {
            uint64_t gSrcOff = rowBase + static_cast<uint64_t>(2U * localH + 1U) * headDim;
            AscendC::LocalTensor<half> gL = inCopyQ.AllocTensor<half>();
            AscendC::DataCopy(gL, qkvGm[gSrcOff], headDim);
            inCopyQ.EnQue(gL);
        }

        xL = inXQ.DeQue<half>();
        AscendC::Cast(xF32, xL, AscendC::RoundMode::CAST_NONE, headDim);
        inXQ.FreeTensor(xL);
        AscendC::PipeBarrier<PIPE_V>();

        if (hasGate != 0U) {
            AscendC::LocalTensor<half> gL = inCopyQ.DeQue<half>();
            AscendC::LocalTensor<half> gOutL = outCopyQ.AllocTensor<half>();
            AscendC::DataCopy(gOutL, gL, headDim);
            inCopyQ.FreeTensor(gL);
            outCopyQ.EnQue(gOutL);
            gOutL = outCopyQ.DeQue<half>();
            AscendC::DataCopy(gateOutGm[dstOff], gOutL, headDim);
            outCopyQ.FreeTensor(gOutL);
        }

        ApplyGemmaRmsNormAndNeoXRopeF32(
            xF32, qwP1, tmpF32, workL, sumL, scalarL,
            cosL, sinL, rot0L, rot1L, headDim, ropeDim, invHeadDim, qEps);

        AscendC::LocalTensor<half> outL = outQ.AllocTensor<half>();
        AscendC::Cast(outL, xF32, AscendC::RoundMode::CAST_NONE, headDim);
        outQ.EnQue(outL);
        outL = outQ.DeQue<half>();
        AscendC::DataCopy(qOutGm[dstOff], outL, headDim);
        outQ.FreeTensor(outL);
    } else {
        uint32_t kvH = localH - numQHeads;
        uint64_t kSrcOff = rowBase + static_cast<uint64_t>(qMult * numQHeads + kvH) * headDim;
        uint64_t vSrcOff = rowBase + static_cast<uint64_t>(qMult * numQHeads + numKVHeads + kvH) * headDim;
        uint64_t dstOff = (static_cast<uint64_t>(row) * numKVHeads + kvH) * headDim;

        AscendC::LocalTensor<half> xL = inXQ.AllocTensor<half>();
        AscendC::DataCopy(xL, qkvGm[kSrcOff], headDim);
        inXQ.EnQue(xL);

        AscendC::LocalTensor<half> vL = inCopyQ.AllocTensor<half>();
        AscendC::DataCopy(vL, qkvGm[vSrcOff], headDim);
        inCopyQ.EnQue(vL);

        xL = inXQ.DeQue<half>();
        AscendC::Cast(xF32, xL, AscendC::RoundMode::CAST_NONE, headDim);
        inXQ.FreeTensor(xL);
        AscendC::PipeBarrier<PIPE_V>();

        vL = inCopyQ.DeQue<half>();
        AscendC::LocalTensor<half> vOutL = outCopyQ.AllocTensor<half>();
        AscendC::DataCopy(vOutL, vL, headDim);
        inCopyQ.FreeTensor(vL);
        outCopyQ.EnQue(vOutL);
        vOutL = outCopyQ.DeQue<half>();
        AscendC::DataCopy(vOutGm[dstOff], vOutL, headDim);
        outCopyQ.FreeTensor(vOutL);

        ApplyGemmaRmsNormAndNeoXRopeF32(
            xF32, kwP1, tmpF32, workL, sumL, scalarL,
            cosL, sinL, rot0L, rot1L, headDim, ropeDim, invHeadDim, kEps);

        AscendC::LocalTensor<half> outL = outQ.AllocTensor<half>();
        AscendC::Cast(outL, xF32, AscendC::RoundMode::CAST_NONE, headDim);
        outQ.EnQue(outL);
        outL = outQ.DeQue<half>();
        AscendC::DataCopy(kOutGm[dstOff], outL, headDim);
        outQ.FreeTensor(outL);
    }
}

}  // namespace

// ===========================================================================
// Kernel 1: Fused Add + GemmaRMSNorm(1+w) + INT8 DynamicQuant (ND or NZ)
//   - Preloads weight (or 1+weight) ONCE per core across all rows!
//   - scaleStride == 8: 1 row per task -> saturates all 8 cores even at T=8!
//     Writes 32B-aligned scaleOut[row*8 + 0] (zero cross-core race!).
//   - scaleStride == 1: 8-row group per task -> contiguous scaleOut[rows]
//     with single 32B DataCopy per group (saturates all 8 cores for T>=64!).
// ===========================================================================
extern "C" __global__ __aicore__ void dense_add_rmsnorm_quant_fp16_kernel(
    __gm__ uint8_t* xPtr,
    __gm__ uint8_t* resPtr,
    __gm__ uint8_t* weightPtr,
    __gm__ uint8_t* resOutPtr,
    __gm__ uint8_t* normFp16OutPtr,
    __gm__ uint8_t* quantOutPtr,
    __gm__ uint8_t* scaleOutPtr,
    uint32_t rows,
    uint32_t dim,
    float invDim,
    float eps,
    uint32_t hasResidual,
    uint32_t addOne,
    uint32_t emitFp16,
    uint32_t emitQuant,
    uint32_t quantNz,
    uint32_t scaleStride) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    bool grouped = (emitQuant != 0U && scaleStride == 1U);
    uint32_t numGroups = grouped ? ((rows + 7U) / 8U) : rows;
    if (blockIdx >= numGroups) {
        return;
    }

    uint32_t bytes16 = dim * sizeof(half);
    uint32_t bytes32 = dim * sizeof(float);
    uint32_t bytes8 = dim * sizeof(int8_t);
    uint32_t mTiles = (rows + 15U) / 16U;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inXQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inResQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inWQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outResQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outFp16Q;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQuantQ;

    AscendC::TBuf<AscendC::TPosition::VECCALC> xF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> wF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> qHalfBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sumBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maxBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scalarBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scaleOutBuf;

    uint32_t inDepth = (dim <= 5120U) ? 2U : 1U;
    pipe.InitBuffer(inXQ, inDepth, bytes16);
    if (hasResidual != 0U) {
        pipe.InitBuffer(inResQ, inDepth, bytes16);
        pipe.InitBuffer(outResQ, 1, bytes16);
    }
    pipe.InitBuffer(inWQ, 1, bytes16);
    if (emitFp16 != 0U) {
        pipe.InitBuffer(outFp16Q, 1, bytes16);
    }
    if (emitQuant != 0U) {
        pipe.InitBuffer(outQuantQ, 1, bytes8);
        pipe.InitBuffer(qHalfBuf, bytes16);
        pipe.InitBuffer(maxBuf, SCALAR_FLOATS * sizeof(float));
        pipe.InitBuffer(scaleOutBuf, SCALAR_FLOATS * sizeof(float));
    }
    pipe.InitBuffer(xF32Buf, bytes32);
    pipe.InitBuffer(tmpF32Buf, bytes32);
    pipe.InitBuffer(wF32Buf, bytes32);
    pipe.InitBuffer(workBuf, WORK_FLOATS * sizeof(float));
    pipe.InitBuffer(sumBuf, SCALAR_FLOATS * sizeof(float));
    pipe.InitBuffer(scalarBuf, SCALAR_FLOATS * sizeof(float));

    uint64_t totalElems = static_cast<uint64_t>(rows) * dim;
    AscendC::GlobalTensor<half> xGm;
    AscendC::GlobalTensor<half> resGm;
    AscendC::GlobalTensor<half> wGm;
    AscendC::GlobalTensor<half> resOutGm;
    AscendC::GlobalTensor<half> normFp16Gm;
    AscendC::GlobalTensor<int8_t> quantGm;
    AscendC::GlobalTensor<float> scaleGm;

    xGm.SetGlobalBuffer((__gm__ half*)xPtr, totalElems);
    wGm.SetGlobalBuffer((__gm__ half*)weightPtr, static_cast<uint64_t>(dim));
    if (hasResidual != 0U) {
        resGm.SetGlobalBuffer((__gm__ half*)resPtr, totalElems);
        resOutGm.SetGlobalBuffer((__gm__ half*)resOutPtr, totalElems);
    }
    if (emitFp16 != 0U) {
        normFp16Gm.SetGlobalBuffer((__gm__ half*)normFp16OutPtr, totalElems);
    }
    if (emitQuant != 0U) {
        uint64_t qElems = (quantNz != 0U)
            ? (static_cast<uint64_t>(dim / 32U) * mTiles * 512ULL)
            : totalElems;
        quantGm.SetGlobalBuffer((__gm__ int8_t*)quantOutPtr, qElems);
        uint64_t sElems = (scaleStride == 1U)
            ? (static_cast<uint64_t>(numGroups) * SCALAR_FLOATS)
            : (static_cast<uint64_t>(rows) * SCALAR_FLOATS);
        scaleGm.SetGlobalBuffer((__gm__ float*)scaleOutPtr, sElems);
    }

    AscendC::LocalTensor<float> xF32 = xF32Buf.Get<float>();
    AscendC::LocalTensor<float> tmpF32 = tmpF32Buf.Get<float>();
    AscendC::LocalTensor<float> wF32 = wF32Buf.Get<float>();
    AscendC::LocalTensor<float> workL = workBuf.Get<float>();
    AscendC::LocalTensor<float> sumL = sumBuf.Get<float>();
    AscendC::LocalTensor<float> scalarL = scalarBuf.Get<float>();
    AscendC::Duplicate<float>(scalarL, 1.0f, SCALAR_FLOATS);
    AscendC::PipeBarrier<PIPE_V>();

    // Preload norm weight (+ 1.0f for GemmaRMSNorm) ONCE per AI core!
    {
        AscendC::LocalTensor<half> wL = inWQ.AllocTensor<half>();
        AscendC::DataCopy(wL, wGm[0], dim);
        inWQ.EnQue(wL);
        wL = inWQ.DeQue<half>();
        AscendC::Cast(wF32, wL, AscendC::RoundMode::CAST_NONE, dim);
        inWQ.FreeTensor(wL);
        AscendC::PipeBarrier<PIPE_V>();
        if (addOne != 0U) {
            AscendC::Adds(wF32, wF32, 1.0f, dim);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    for (uint32_t g = blockIdx; g < numGroups; g += blockNum) {
        uint32_t rowStart = grouped ? (g * 8U) : g;
        uint32_t rowEnd = grouped
            ? ((rowStart + 8U <= rows) ? (rowStart + 8U) : rows)
            : (g + 1U);

        if (emitQuant != 0U) {
            AscendC::LocalTensor<float> scaleOutL = scaleOutBuf.Get<float>();
            AscendC::Duplicate<float>(scaleOutL, 0.0f, SCALAR_FLOATS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        }

        // Prologue prefetch for rowStart when double-buffering is active
        if (inDepth == 2U && rowStart < rowEnd) {
            uint64_t off0 = static_cast<uint64_t>(rowStart) * dim;
            AscendC::LocalTensor<half> xP = inXQ.AllocTensor<half>();
            AscendC::DataCopy(xP, xGm[off0], dim);
            inXQ.EnQue(xP);
            if (hasResidual != 0U) {
                AscendC::LocalTensor<half> rP = inResQ.AllocTensor<half>();
                AscendC::DataCopy(rP, resGm[off0], dim);
                inResQ.EnQue(rP);
            }
        }

        for (uint32_t row = rowStart; row < rowEnd; ++row) {
            uint64_t rowOff = static_cast<uint64_t>(row) * dim;

            if (inDepth != 2U) {
                AscendC::LocalTensor<half> xL = inXQ.AllocTensor<half>();
                AscendC::DataCopy(xL, xGm[rowOff], dim);
                inXQ.EnQue(xL);
                if (hasResidual != 0U) {
                    AscendC::LocalTensor<half> rL = inResQ.AllocTensor<half>();
                    AscendC::DataCopy(rL, resGm[rowOff], dim);
                    inResQ.EnQue(rL);
                }
            }

            if (hasResidual != 0U) {
                AscendC::LocalTensor<half> xL = inXQ.DeQue<half>();
                AscendC::LocalTensor<half> rL = inResQ.DeQue<half>();
                AscendC::Cast(xF32, xL, AscendC::RoundMode::CAST_NONE, dim);
                AscendC::Cast(tmpF32, rL, AscendC::RoundMode::CAST_NONE, dim);
                inXQ.FreeTensor(xL);
                inResQ.FreeTensor(rL);

                // Overlap MTE2 of row+1 with Vector+MTE3 of row!
                if (inDepth == 2U && row + 1U < rowEnd) {
                    uint64_t nextOff = static_cast<uint64_t>(row + 1U) * dim;
                    AscendC::LocalTensor<half> xN = inXQ.AllocTensor<half>();
                    AscendC::LocalTensor<half> rN = inResQ.AllocTensor<half>();
                    AscendC::DataCopy(xN, xGm[nextOff], dim);
                    AscendC::DataCopy(rN, resGm[nextOff], dim);
                    inXQ.EnQue(xN);
                    inResQ.EnQue(rN);
                }
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Add(xF32, xF32, tmpF32, dim);
                AscendC::PipeBarrier<PIPE_V>();

                // Materialize exact FP16 residual to GM & preserve FP16 boundary into RMSNorm
                AscendC::LocalTensor<half> resOutL = outResQ.AllocTensor<half>();
                AscendC::Cast(resOutL, xF32, AscendC::RoundMode::CAST_NONE, dim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(xF32, resOutL, AscendC::RoundMode::CAST_NONE, dim);
                AscendC::PipeBarrier<PIPE_V>();
                outResQ.EnQue(resOutL);
                resOutL = outResQ.DeQue<half>();
                AscendC::DataCopy(resOutGm[rowOff], resOutL, dim);
                outResQ.FreeTensor(resOutL);
            } else {
                AscendC::LocalTensor<half> xL = inXQ.DeQue<half>();
                AscendC::Cast(xF32, xL, AscendC::RoundMode::CAST_NONE, dim);
                inXQ.FreeTensor(xL);
                if (inDepth == 2U && row + 1U < rowEnd) {
                    uint64_t nextOff = static_cast<uint64_t>(row + 1U) * dim;
                    AscendC::LocalTensor<half> xN = inXQ.AllocTensor<half>();
                    AscendC::DataCopy(xN, xGm[nextOff], dim);
                    inXQ.EnQue(xN);
                }
                AscendC::PipeBarrier<PIPE_V>();
            }

            // RMSNorm in FP32
            AscendC::Mul(tmpF32, xF32, xF32, dim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceSum<float>(sumL, tmpF32, workL, dim);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

            float meanSq = sumL.GetValue(0) * invDim;
            float invRms = ComputeScalarInvRmsF32(meanSq + eps, scalarL);

            AscendC::Muls(xF32, xF32, invRms, dim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(xF32, xF32, wF32, dim);
            AscendC::PipeBarrier<PIPE_V>();

            if (emitFp16 != 0U) {
                AscendC::LocalTensor<half> normOutL = outFp16Q.AllocTensor<half>();
                AscendC::Cast(normOutL, xF32, AscendC::RoundMode::CAST_NONE, dim);
                outFp16Q.EnQue(normOutL);
                normOutL = outFp16Q.DeQue<half>();
                AscendC::DataCopy(normFp16Gm[rowOff], normOutL, dim);
                outFp16Q.FreeTensor(normOutL);
            }

            if (emitQuant != 0U) {
                AscendC::LocalTensor<half> qHalfL = qHalfBuf.Get<half>();
                AscendC::LocalTensor<float> maxL = maxBuf.Get<float>();
                AscendC::LocalTensor<float> scaleOutL = scaleOutBuf.Get<float>();
                float qScale = QuantizeRowToGm(
                    xF32, tmpF32, qHalfL, workL, maxL, outQuantQ, quantGm,
                    row, dim, mTiles, quantNz);
                scaleOutL.SetValue(row - rowStart, qScale);
            }
        }

        if (emitQuant != 0U) {
            AscendC::LocalTensor<float> scaleOutL = scaleOutBuf.Get<float>();
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
            AscendC::DataCopy(scaleGm[static_cast<uint64_t>(g) * SCALAR_FLOATS], scaleOutL, SCALAR_FLOATS);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        }
    }
}

// ===========================================================================
// Kernel 2: Fused SwiGLU (silu(gate) * up) + INT8 DynamicQuant (ND or NZ)
//   Input : gate_up [rows, 2 * interDim] FP16 (first interDim = gate, second = up)
//   Output: quant_out [rows, interDim] INT8 (ND or FRACTAL_NZ) + FP32 scale
// ===========================================================================
extern "C" __global__ __aicore__ void dense_swiglu_quant_fp16_kernel(
    __gm__ uint8_t* gateUpPtr,
    __gm__ uint8_t* quantOutPtr,
    __gm__ uint8_t* scaleOutPtr,
    uint32_t rows,
    uint32_t interDim,
    uint32_t quantNz,
    uint32_t scaleStride) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    bool grouped = (scaleStride == 1U);
    uint32_t numGroups = grouped ? ((rows + 7U) / 8U) : rows;
    if (blockIdx >= numGroups) {
        return;
    }

    uint32_t bytes16 = interDim * sizeof(half);
    uint32_t bytes32 = interDim * sizeof(float);
    uint32_t bytes8 = interDim * sizeof(int8_t);
    uint32_t mTiles = (rows + 15U) / 16U;
    uint64_t rowStride = static_cast<uint64_t>(interDim) * 2ULL;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inGateQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inUpQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQuantQ;

    AscendC::TBuf<AscendC::TPosition::VECCALC> gateF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> upF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sigF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> qHalfBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maxBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scaleOutBuf;

    pipe.InitBuffer(inGateQ, 2, bytes16);
    pipe.InitBuffer(inUpQ, 2, bytes16);
    pipe.InitBuffer(outQuantQ, 1, bytes8);
    pipe.InitBuffer(gateF32Buf, bytes32);
    pipe.InitBuffer(upF32Buf, bytes32);
    pipe.InitBuffer(sigF32Buf, bytes32);
    pipe.InitBuffer(qHalfBuf, bytes16);
    pipe.InitBuffer(workBuf, WORK_FLOATS * sizeof(float));
    pipe.InitBuffer(maxBuf, SCALAR_FLOATS * sizeof(float));
    pipe.InitBuffer(scaleOutBuf, SCALAR_FLOATS * sizeof(float));

    AscendC::GlobalTensor<half> guGm;
    AscendC::GlobalTensor<int8_t> quantGm;
    AscendC::GlobalTensor<float> scaleGm;

    guGm.SetGlobalBuffer((__gm__ half*)gateUpPtr, static_cast<uint64_t>(rows) * rowStride);
    uint64_t qElems = (quantNz != 0U)
        ? (static_cast<uint64_t>(interDim / 32U) * mTiles * 512ULL)
        : (static_cast<uint64_t>(rows) * interDim);
    quantGm.SetGlobalBuffer((__gm__ int8_t*)quantOutPtr, qElems);
    uint64_t sElems = (scaleStride == 1U)
        ? (static_cast<uint64_t>(numGroups) * SCALAR_FLOATS)
        : (static_cast<uint64_t>(rows) * SCALAR_FLOATS);
    scaleGm.SetGlobalBuffer((__gm__ float*)scaleOutPtr, sElems);

    AscendC::LocalTensor<float> gateF32 = gateF32Buf.Get<float>();
    AscendC::LocalTensor<float> upF32 = upF32Buf.Get<float>();
    AscendC::LocalTensor<float> sigF32 = sigF32Buf.Get<float>();
    AscendC::LocalTensor<half> qHalfL = qHalfBuf.Get<half>();
    AscendC::LocalTensor<float> workL = workBuf.Get<float>();
    AscendC::LocalTensor<float> maxL = maxBuf.Get<float>();
    AscendC::LocalTensor<float> scaleOutL = scaleOutBuf.Get<float>();

    for (uint32_t g = blockIdx; g < numGroups; g += blockNum) {
        uint32_t rowStart = grouped ? (g * 8U) : g;
        uint32_t rowEnd = grouped
            ? ((rowStart + 8U <= rows) ? (rowStart + 8U) : rows)
            : (g + 1U);

        AscendC::Duplicate<float>(scaleOutL, 0.0f, SCALAR_FLOATS);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);

        // Software-pipelined prefetch of rowStart into depth-2 MTE2 queues
        if (rowStart < rowEnd) {
            uint64_t off0 = static_cast<uint64_t>(rowStart) * rowStride;
            AscendC::LocalTensor<half> gP = inGateQ.AllocTensor<half>();
            AscendC::LocalTensor<half> uP = inUpQ.AllocTensor<half>();
            AscendC::DataCopy(gP, guGm[off0], interDim);
            AscendC::DataCopy(uP, guGm[off0 + interDim], interDim);
            inGateQ.EnQue(gP);
            inUpQ.EnQue(uP);
        }

        for (uint32_t row = rowStart; row < rowEnd; ++row) {
            AscendC::LocalTensor<half> gL = inGateQ.DeQue<half>();
            AscendC::LocalTensor<half> uL = inUpQ.DeQue<half>();
            AscendC::Cast(gateF32, gL, AscendC::RoundMode::CAST_NONE, interDim);
            AscendC::Cast(upF32, uL, AscendC::RoundMode::CAST_NONE, interDim);
            inGateQ.FreeTensor(gL);
            inUpQ.FreeTensor(uL);

            if (row + 1U < rowEnd) {
                uint64_t nextOff = static_cast<uint64_t>(row + 1U) * rowStride;
                AscendC::LocalTensor<half> gN = inGateQ.AllocTensor<half>();
                AscendC::LocalTensor<half> uN = inUpQ.AllocTensor<half>();
                AscendC::DataCopy(gN, guGm[nextOff], interDim);
                AscendC::DataCopy(uN, guGm[nextOff + interDim], interDim);
                inGateQ.EnQue(gN);
                inUpQ.EnQue(uN);
            }
            AscendC::PipeBarrier<PIPE_V>();

            // silu(gate) * up in FP32
            VectorSigmoidF32(sigF32, gateF32, interDim);
            AscendC::Mul(gateF32, gateF32, sigF32, interDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(gateF32, gateF32, upF32, interDim);
            AscendC::PipeBarrier<PIPE_V>();

            float qScale = QuantizeRowToGm(
                gateF32, sigF32, qHalfL, workL, maxL, outQuantQ, quantGm,
                row, interDim, mTiles, quantNz);
            scaleOutL.SetValue(row - rowStart, qScale);
        }

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
        AscendC::DataCopy(scaleGm[static_cast<uint64_t>(g) * SCALAR_FLOATS], scaleOutL, SCALAR_FLOATS);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
    }
}

// ===========================================================================
// Kernel 3: Fused Full-Attention QKV+Gate Split + Q/K GemmaRMSNorm + Partial MRoPE
//   Replaces 9+ eager/NPU ops in Qwen3NextAttention._project_qkv_gate with ONE launch!
//   - Row-parallel when rows >= 8 (loads cos/sin ONCE per row across all 7 heads!).
//   - Head-parallel when rows < 8 (keeps up to 7-8 cores busy even at T=1!).
//   - Fast-paths text-only rows (pos0==pos1==pos2) to 1x cos/sin DMA.
// ===========================================================================
extern "C" __global__ __aicore__ void full_attn_qkv_rmsnorm_mrope_fp16_kernel(
    __gm__ uint8_t* qkvPtr,
    __gm__ uint8_t* qWeightPtr,
    __gm__ uint8_t* kWeightPtr,
    __gm__ uint8_t* csPtr,
    __gm__ uint8_t* posPtr,
    __gm__ uint8_t* qOutPtr,
    __gm__ uint8_t* kOutPtr,
    __gm__ uint8_t* vOutPtr,
    __gm__ uint8_t* gateOutPtr,
    uint32_t rows,
    uint32_t numQHeads,
    uint32_t numKVHeads,
    uint32_t headDim,
    uint32_t ropeDim,
    uint32_t maxPos,
    float invHeadDim,
    float qEps,
    float kEps,
    uint32_t hasGate,
    uint32_t isMrope,
    uint32_t mropeInterleaved,
    uint32_t sec0,
    uint32_t sec1,
    uint32_t sec2,
    uint32_t rowParallel) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint32_t headsPerRow = numQHeads + numKVHeads;
    uint32_t totalTasks = (rowParallel != 0U) ? rows : (rows * headsPerRow);
    if (blockIdx >= totalTasks) {
        return;
    }

    uint32_t halfRope = ropeDim >> 1;
    uint32_t qMult = (hasGate != 0U) ? 2U : 1U;
    uint64_t qkvRowStride = static_cast<uint64_t>(qMult * numQHeads + 2U * numKVHeads) * headDim;
    // Read [Q0,G0,...,Qn,Gn,K,V] in one burst; bound the extra UB to 16 KiB.
    const bool bulk = rowParallel && hasGate && qkvRowStride <= 4096U;
    const uint32_t packedDim = bulk ? headsPerRow * headDim : headDim;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inXQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inCopyQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inWQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inCsQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outCopyQ;

    AscendC::TBuf<AscendC::TPosition::VECCALC> xF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> qwP1Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> kwP1Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sumBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scalarBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> cs0Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> cs1Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> cs2Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> cosBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sinBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> rot0Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> rot1Buf;

    pipe.InitBuffer(inXQ, 1, (bulk ? 2U * packedDim : headDim) * sizeof(half));
    pipe.InitBuffer(inCopyQ, 1, headDim * sizeof(half));
    pipe.InitBuffer(inWQ, 1, headDim * sizeof(half));
    pipe.InitBuffer(inCsQ, 1, ropeDim * sizeof(half));
    pipe.InitBuffer(outQ, 1, packedDim * sizeof(half));
    pipe.InitBuffer(outCopyQ, 1, packedDim * sizeof(half));

    pipe.InitBuffer(xF32Buf, headDim * sizeof(float));
    pipe.InitBuffer(qwP1Buf, headDim * sizeof(float));
    pipe.InitBuffer(kwP1Buf, headDim * sizeof(float));
    pipe.InitBuffer(tmpBuf, headDim * sizeof(float));
    pipe.InitBuffer(workBuf, WORK_FLOATS * sizeof(float));
    pipe.InitBuffer(sumBuf, SCALAR_FLOATS * sizeof(float));
    pipe.InitBuffer(scalarBuf, SCALAR_FLOATS * sizeof(float));
    pipe.InitBuffer(cs0Buf, ropeDim * sizeof(float));
    pipe.InitBuffer(cs1Buf, ropeDim * sizeof(float));
    pipe.InitBuffer(cs2Buf, ropeDim * sizeof(float));
    pipe.InitBuffer(cosBuf, halfRope * sizeof(float));
    pipe.InitBuffer(sinBuf, halfRope * sizeof(float));
    pipe.InitBuffer(rot0Buf, halfRope * sizeof(float));
    pipe.InitBuffer(rot1Buf, halfRope * sizeof(float));

    AscendC::GlobalTensor<half> qkvGm;
    AscendC::GlobalTensor<half> qwGm;
    AscendC::GlobalTensor<half> kwGm;
    AscendC::GlobalTensor<half> csGm;
    AscendC::GlobalTensor<int64_t> posGm;
    AscendC::GlobalTensor<half> qOutGm;
    AscendC::GlobalTensor<half> kOutGm;
    AscendC::GlobalTensor<half> vOutGm;
    AscendC::GlobalTensor<half> gateOutGm;

    qkvGm.SetGlobalBuffer((__gm__ half*)qkvPtr, static_cast<uint64_t>(rows) * qkvRowStride);
    qwGm.SetGlobalBuffer((__gm__ half*)qWeightPtr, headDim);
    kwGm.SetGlobalBuffer((__gm__ half*)kWeightPtr, headDim);
    csGm.SetGlobalBuffer((__gm__ half*)csPtr, static_cast<uint64_t>(maxPos) * ropeDim);
    posGm.SetGlobalBuffer((__gm__ int64_t*)posPtr, static_cast<uint64_t>(isMrope ? 3U : 1U) * rows);
    qOutGm.SetGlobalBuffer((__gm__ half*)qOutPtr, static_cast<uint64_t>(rows) * numQHeads * headDim);
    kOutGm.SetGlobalBuffer((__gm__ half*)kOutPtr, static_cast<uint64_t>(rows) * numKVHeads * headDim);
    vOutGm.SetGlobalBuffer((__gm__ half*)vOutPtr, static_cast<uint64_t>(rows) * numKVHeads * headDim);
    if (hasGate != 0U) {
        gateOutGm.SetGlobalBuffer((__gm__ half*)gateOutPtr, static_cast<uint64_t>(rows) * numQHeads * headDim);
    }

    AscendC::LocalTensor<float> xF32 = xF32Buf.Get<float>();
    AscendC::LocalTensor<float> qwP1 = qwP1Buf.Get<float>();
    AscendC::LocalTensor<float> kwP1 = kwP1Buf.Get<float>();
    AscendC::LocalTensor<float> tmpF32 = tmpBuf.Get<float>();
    AscendC::LocalTensor<float> workL = workBuf.Get<float>();
    AscendC::LocalTensor<float> sumL = sumBuf.Get<float>();
    AscendC::LocalTensor<float> scalarL = scalarBuf.Get<float>();
    AscendC::Duplicate<float>(scalarL, 1.0f, SCALAR_FLOATS);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::LocalTensor<float> cs0F32 = cs0Buf.Get<float>();
    AscendC::LocalTensor<float> cs1F32 = cs1Buf.Get<float>();
    AscendC::LocalTensor<float> cs2F32 = cs2Buf.Get<float>();
    AscendC::LocalTensor<float> cosL = cosBuf.Get<float>();
    AscendC::LocalTensor<float> sinL = sinBuf.Get<float>();
    AscendC::LocalTensor<float> rot0L = rot0Buf.Get<float>();
    AscendC::LocalTensor<float> rot1L = rot1Buf.Get<float>();

    // Preload q_weight+1 and k_weight+1 ONCE per core!
    {
        AscendC::LocalTensor<half> wL = inWQ.AllocTensor<half>();
        AscendC::DataCopy(wL, qwGm[0], headDim);
        inWQ.EnQue(wL);
        wL = inWQ.DeQue<half>();
        AscendC::Cast(qwP1, wL, AscendC::RoundMode::CAST_NONE, headDim);
        inWQ.FreeTensor(wL);

        wL = inWQ.AllocTensor<half>();
        AscendC::DataCopy(wL, kwGm[0], headDim);
        inWQ.EnQue(wL);
        wL = inWQ.DeQue<half>();
        AscendC::Cast(kwP1, wL, AscendC::RoundMode::CAST_NONE, headDim);
        inWQ.FreeTensor(wL);

        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(qwP1, qwP1, 1.0f, headDim);
        AscendC::Adds(kwP1, kwP1, 1.0f, headDim);
        AscendC::PipeBarrier<PIPE_V>();
    }

    if (rowParallel != 0U) {
        for (uint32_t row = blockIdx; row < rows; row += blockNum) {
            uint64_t rowBase = static_cast<uint64_t>(row) * qkvRowStride;
            int64_t p0 = posGm.GetValue(row);
            int64_t p1 = (isMrope != 0U) ? posGm.GetValue(static_cast<uint64_t>(rows) + row) : p0;
            int64_t p2 = (isMrope != 0U) ? posGm.GetValue(static_cast<uint64_t>(2U * rows) + row) : p0;
            LoadCosSinF32(
                csGm, inCsQ, cs0F32, cs1F32, cs2F32, cosL, sinL,
                p0, p1, p2, ropeDim, maxPos, isMrope, mropeInterleaved, sec0, sec1, sec2);

            if (bulk) {
                auto src = inXQ.AllocTensor<half>();
                AscendC::DataCopy(src, qkvGm[rowBase], 2U * packedDim);
                inXQ.EnQue(src);
                src = inXQ.DeQue<half>();
                auto norm = outQ.AllocTensor<half>();
                auto copy = outCopyQ.AllocTensor<half>();
                for (uint32_t h = 0; h < headsPerRow; ++h) {
                    const bool isQ = h < numQHeads;
                    const uint32_t off = (isQ ? 2U * h : numQHeads + h) * headDim;
                    AscendC::DataCopy(copy[h * headDim], src[off + (isQ ? 1U : numKVHeads) * headDim], headDim);
                    AscendC::Cast(xF32, src[off], AscendC::RoundMode::CAST_NONE, headDim);
                    AscendC::PipeBarrier<PIPE_V>();
                    ApplyGemmaRmsNormAndNeoXRopeF32(
                        xF32, isQ ? qwP1 : kwP1, tmpF32, workL, sumL, scalarL,
                        cosL, sinL, rot0L, rot1L, headDim, ropeDim, invHeadDim, isQ ? qEps : kEps);
                    AscendC::Cast(norm[h * headDim], xF32, AscendC::RoundMode::CAST_NONE, headDim);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                inXQ.FreeTensor(src);
                outQ.EnQue(norm);
                outCopyQ.EnQue(copy);
                norm = outQ.DeQue<half>();
                copy = outCopyQ.DeQue<half>();
                const uint32_t nq = numQHeads * headDim;
                const uint32_t nk = numKVHeads * headDim;
                AscendC::DataCopy(qOutGm[row * nq], norm, nq);
                AscendC::DataCopy(kOutGm[row * nk], norm[nq], nk);
                AscendC::DataCopy(gateOutGm[row * nq], copy, nq);
                AscendC::DataCopy(vOutGm[row * nk], copy[nq], nk);
                outQ.FreeTensor(norm);
                outCopyQ.FreeTensor(copy);
                continue;
            }
            for (uint32_t localH = 0; localH < headsPerRow; ++localH) {
                ProcessQkvHeadF32(
                    row, localH, rowBase, numQHeads, numKVHeads, headDim, ropeDim,
                    hasGate, qMult, invHeadDim, qEps, kEps,
                    qkvGm, qOutGm, kOutGm, vOutGm, gateOutGm,
                    inXQ, inCopyQ, outQ, outCopyQ,
                    xF32, qwP1, kwP1, tmpF32, workL, sumL, scalarL,
                    cosL, sinL, rot0L, rot1L);
            }
        }
    } else {
        int64_t cachedRow = -1;
        for (uint32_t task = blockIdx; task < totalTasks; task += blockNum) {
            uint32_t row = task / headsPerRow;
            uint32_t localH = task % headsPerRow;
            uint64_t rowBase = static_cast<uint64_t>(row) * qkvRowStride;
            if (static_cast<int64_t>(row) != cachedRow) {
                int64_t p0 = posGm.GetValue(row);
                int64_t p1 = (isMrope != 0U) ? posGm.GetValue(static_cast<uint64_t>(rows) + row) : p0;
                int64_t p2 = (isMrope != 0U) ? posGm.GetValue(static_cast<uint64_t>(2U * rows) + row) : p0;
                LoadCosSinF32(
                    csGm, inCsQ, cs0F32, cs1F32, cs2F32, cosL, sinL,
                    p0, p1, p2, ropeDim, maxPos, isMrope, mropeInterleaved, sec0, sec1, sec2);
                cachedRow = static_cast<int64_t>(row);
            }
            ProcessQkvHeadF32(
                row, localH, rowBase, numQHeads, numKVHeads, headDim, ropeDim,
                hasGate, qMult, invHeadDim, qEps, kEps,
                qkvGm, qOutGm, kOutGm, vOutGm, gateOutGm,
                inXQ, inCopyQ, outQ, outCopyQ,
                xF32, qwP1, kwP1, tmpF32, workL, sumL, scalarL,
                cosL, sinL, rot0L, rot1L);
        }
    }
}

// ===========================================================================
// Kernel 4: Fused Attn Output Gate (attn_out * sigmoid(gate)) + INT8 DynamicQuant
//   Input : attn_out [rows, dim] FP16, gate [rows, dim] FP16
//   Output: quant_out [rows, dim] INT8 (ND or NZ) + scale_out FP32 (when emitQuant=1)
//           or fp16_out [rows, dim] FP16 (when emitQuant=0)
// ===========================================================================
extern "C" __global__ __aicore__ void full_attn_out_gate_quant_fp16_kernel(
    __gm__ uint8_t* attnOutPtr,
    __gm__ uint8_t* gatePtr,
    __gm__ uint8_t* outPtr,
    __gm__ uint8_t* scaleOutPtr,
    uint32_t rows,
    uint32_t dim,
    uint32_t emitQuant,
    uint32_t quantNz,
    uint32_t scaleStride) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    bool grouped = (emitQuant != 0U && scaleStride == 1U);
    uint32_t numGroups = grouped ? ((rows + 7U) / 8U) : rows;
    if (blockIdx >= numGroups) {
        return;
    }

    // Batch all 8 rows of a group into ONE vector pass when dim <= 2048 (fits in 181 KB UB!)
    uint32_t maxBatch = (grouped && dim <= 2048U) ? 8U : 1U;
    uint32_t batchElems = maxBatch * dim;
    uint32_t bytes16 = batchElems * sizeof(half);
    uint32_t bytes32 = batchElems * sizeof(float);
    uint32_t bytes8 = dim * sizeof(int8_t);
    uint32_t mTiles = (rows + 15U) / 16U;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inAttnQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inGateQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outFp16Q;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQuantQ;

    AscendC::TBuf<AscendC::TPosition::VECCALC> aF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> qHalfBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maxBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scaleOutBuf;

    pipe.InitBuffer(inAttnQ, 1, bytes16);
    pipe.InitBuffer(inGateQ, 1, bytes16);
    if (emitQuant != 0U) {
        pipe.InitBuffer(outQuantQ, 1, (quantNz == 0U && maxBatch > 1U) ? (batchElems * sizeof(int8_t)) : bytes8);
        pipe.InitBuffer(qHalfBuf, dim * sizeof(half));
        pipe.InitBuffer(workBuf, WORK_FLOATS * sizeof(float));
        pipe.InitBuffer(maxBuf, SCALAR_FLOATS * sizeof(float));
        pipe.InitBuffer(scaleOutBuf, SCALAR_FLOATS * sizeof(float));
    } else {
        pipe.InitBuffer(outFp16Q, 1, bytes16);
    }
    pipe.InitBuffer(aF32Buf, bytes32);
    pipe.InitBuffer(gF32Buf, bytes32);

    uint64_t totalElems = static_cast<uint64_t>(rows) * dim;
    AscendC::GlobalTensor<half> attnGm;
    AscendC::GlobalTensor<half> gateGm;
    AscendC::GlobalTensor<half> fp16OutGm;
    AscendC::GlobalTensor<int8_t> quantGm;
    AscendC::GlobalTensor<float> scaleGm;

    attnGm.SetGlobalBuffer((__gm__ half*)attnOutPtr, totalElems);
    gateGm.SetGlobalBuffer((__gm__ half*)gatePtr, totalElems);
    if (emitQuant != 0U) {
        uint64_t qElems = (quantNz != 0U)
            ? (static_cast<uint64_t>(dim / 32U) * mTiles * 512ULL)
            : totalElems;
        quantGm.SetGlobalBuffer((__gm__ int8_t*)outPtr, qElems);
        uint64_t sElems = (scaleStride == 1U)
            ? (static_cast<uint64_t>(numGroups) * SCALAR_FLOATS)
            : (static_cast<uint64_t>(rows) * SCALAR_FLOATS);
        scaleGm.SetGlobalBuffer((__gm__ float*)scaleOutPtr, sElems);
    } else {
        fp16OutGm.SetGlobalBuffer((__gm__ half*)outPtr, totalElems);
    }

    AscendC::LocalTensor<float> aF32 = aF32Buf.Get<float>();
    AscendC::LocalTensor<float> gF32 = gF32Buf.Get<float>();

    for (uint32_t g = blockIdx; g < numGroups; g += blockNum) {
        uint32_t rowStart = grouped ? (g * 8U) : g;
        uint32_t rowEnd = grouped
            ? ((rowStart + 8U <= rows) ? (rowStart + 8U) : rows)
            : (g + 1U);
        uint32_t curRows = rowEnd - rowStart;

        if (emitQuant != 0U) {
            AscendC::LocalTensor<float> scaleOutL = scaleOutBuf.Get<float>();
            AscendC::Duplicate<float>(scaleOutL, 0.0f, SCALAR_FLOATS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        }

        if (maxBatch > 1U && emitQuant != 0U) {
            // Batched 8-row vector pass!
            uint32_t curElems = curRows * dim;
            uint64_t grpOff = static_cast<uint64_t>(rowStart) * dim;
            AscendC::LocalTensor<half> aL = inAttnQ.AllocTensor<half>();
            AscendC::LocalTensor<half> gL = inGateQ.AllocTensor<half>();
            AscendC::DataCopy(aL, attnGm[grpOff], curElems);
            AscendC::DataCopy(gL, gateGm[grpOff], curElems);
            inAttnQ.EnQue(aL);
            inGateQ.EnQue(gL);

            aL = inAttnQ.DeQue<half>();
            gL = inGateQ.DeQue<half>();
            AscendC::Cast(aF32, aL, AscendC::RoundMode::CAST_NONE, curElems);
            AscendC::Cast(gF32, gL, AscendC::RoundMode::CAST_NONE, curElems);
            inAttnQ.FreeTensor(aL);
            inGateQ.FreeTensor(gL);
            AscendC::PipeBarrier<PIPE_V>();

            VectorSigmoidF32(gF32, gF32, curElems);
            AscendC::Mul(aF32, aF32, gF32, curElems);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::LocalTensor<half> qHalfL = qHalfBuf.Get<half>();
            AscendC::LocalTensor<float> workL = workBuf.Get<float>();
            AscendC::LocalTensor<float> maxL = maxBuf.Get<float>();
            AscendC::LocalTensor<float> scaleOutL = scaleOutBuf.Get<float>();

            // Compute abs across all curRows in one vector op!
            AscendC::Abs(gF32, aF32, curElems);
            AscendC::PipeBarrier<PIPE_V>();

            if (quantNz == 0U) {
                AscendC::LocalTensor<int8_t> qAllL = outQuantQ.AllocTensor<int8_t>();
                for (uint32_t r = 0; r < curRows; ++r) {
                    AscendC::LocalTensor<float> aRow = aF32[r * dim];
                    AscendC::LocalTensor<float> absRow = gF32[r * dim];
                    AscendC::ReduceMax<float>(maxL, absRow, workL, dim, false);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    float amax = maxL.GetValue(0);
                    float qScale = 0.0f;
                    float invQScale = 0.0f;
                    if (amax > 0.0f) {
                        qScale = amax * (1.0f / 127.0f);
                        invQScale = 127.0f / amax;
                    }
                    scaleOutL.SetValue(r, qScale);
                    AscendC::Muls(aRow, aRow, invQScale, dim);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mins(aRow, aRow, 127.0f, dim);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Maxs(aRow, aRow, -127.0f, dim);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(qHalfL, aRow, AscendC::RoundMode::CAST_NONE, dim);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(qAllL[r * dim], qHalfL, AscendC::RoundMode::CAST_ROUND, dim);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                outQuantQ.EnQue(qAllL);
                qAllL = outQuantQ.DeQue<int8_t>();
                AscendC::DataCopy(quantGm[grpOff], qAllL, curElems);
                outQuantQ.FreeTensor(qAllL);
            } else {
                for (uint32_t r = 0; r < curRows; ++r) {
                    AscendC::LocalTensor<float> aRow = aF32[r * dim];
                    AscendC::LocalTensor<float> tmpRow = gF32[r * dim];
                    float qScale = QuantizeRowToGm(
                        aRow, tmpRow, qHalfL, workL, maxL, outQuantQ, quantGm,
                        rowStart + r, dim, mTiles, quantNz);
                    scaleOutL.SetValue(r, qScale);
                }
            }
        } else {
            for (uint32_t row = rowStart; row < rowEnd; ++row) {
                uint64_t rowOff = static_cast<uint64_t>(row) * dim;
                AscendC::LocalTensor<half> aL = inAttnQ.AllocTensor<half>();
                AscendC::LocalTensor<half> gL = inGateQ.AllocTensor<half>();
                AscendC::DataCopy(aL, attnGm[rowOff], dim);
                AscendC::DataCopy(gL, gateGm[rowOff], dim);
                inAttnQ.EnQue(aL);
                inGateQ.EnQue(gL);

                aL = inAttnQ.DeQue<half>();
                gL = inGateQ.DeQue<half>();
                AscendC::Cast(aF32, aL, AscendC::RoundMode::CAST_NONE, dim);
                AscendC::Cast(gF32, gL, AscendC::RoundMode::CAST_NONE, dim);
                inAttnQ.FreeTensor(aL);
                inGateQ.FreeTensor(gL);
                AscendC::PipeBarrier<PIPE_V>();

                VectorSigmoidF32(gF32, gF32, dim);
                AscendC::Mul(aF32, aF32, gF32, dim);
                AscendC::PipeBarrier<PIPE_V>();

                if (emitQuant != 0U) {
                    AscendC::LocalTensor<half> qHalfL = qHalfBuf.Get<half>();
                    AscendC::LocalTensor<float> workL = workBuf.Get<float>();
                    AscendC::LocalTensor<float> maxL = maxBuf.Get<float>();
                    AscendC::LocalTensor<float> scaleOutL = scaleOutBuf.Get<float>();
                    float qScale = QuantizeRowToGm(
                        aF32, gF32, qHalfL, workL, maxL, outQuantQ, quantGm,
                        row, dim, mTiles, quantNz);
                    scaleOutL.SetValue(row - rowStart, qScale);
                } else {
                    AscendC::LocalTensor<half> outL = outFp16Q.AllocTensor<half>();
                    AscendC::Cast(outL, aF32, AscendC::RoundMode::CAST_NONE, dim);
                    outFp16Q.EnQue(outL);
                    outL = outFp16Q.DeQue<half>();
                    AscendC::DataCopy(fp16OutGm[rowOff], outL, dim);
                    outFp16Q.FreeTensor(outL);
                }
            }
        }

        if (emitQuant != 0U) {
            AscendC::LocalTensor<float> scaleOutL = scaleOutBuf.Get<float>();
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
            AscendC::DataCopy(scaleGm[static_cast<uint64_t>(g) * SCALAR_FLOATS], scaleOutL, SCALAR_FLOATS);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        }
    }
}

// ===========================================================================
// C ABI Host Launch Wrappers
// ===========================================================================
extern "C" int launch_dense_add_rmsnorm_quant_fp16(
    void* stream,
    void* x,
    void* residual,
    void* weight,
    void* res_out,
    void* norm_fp16_out,
    void* quant_out,
    void* scale_out,
    uint32_t rows,
    uint32_t dim,
    float eps,
    uint32_t has_residual,
    uint32_t add_one,
    uint32_t emit_fp16,
    uint32_t emit_quant,
    uint32_t quant_nz,
    uint32_t scale_stride) {
    if (rows == 0U || dim == 0U) {
        return 0;
    }
    uint32_t numGroups = (emit_quant != 0U && scale_stride == 1U) ? ((rows + 7U) / 8U) : rows;
    uint32_t blockDim = numGroups < MAX_310P_CORES ? numGroups : MAX_310P_CORES;
    float invDim = 1.0f / static_cast<float>(dim);
    dense_add_rmsnorm_quant_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x),
        reinterpret_cast<uint8_t*>(residual),
        reinterpret_cast<uint8_t*>(weight),
        reinterpret_cast<uint8_t*>(res_out),
        reinterpret_cast<uint8_t*>(norm_fp16_out),
        reinterpret_cast<uint8_t*>(quant_out),
        reinterpret_cast<uint8_t*>(scale_out),
        rows,
        dim,
        invDim,
        eps,
        has_residual,
        add_one,
        emit_fp16,
        emit_quant,
        quant_nz,
        scale_stride);
    return 0;
}

extern "C" int launch_dense_swiglu_quant_fp16(
    void* stream,
    void* gate_up,
    void* quant_out,
    void* scale_out,
    uint32_t rows,
    uint32_t inter_dim,
    uint32_t quant_nz,
    uint32_t scale_stride) {
    if (rows == 0U || inter_dim == 0U) {
        return 0;
    }
    uint32_t numGroups = (scale_stride == 1U) ? ((rows + 7U) / 8U) : rows;
    uint32_t blockDim = numGroups < MAX_310P_CORES ? numGroups : MAX_310P_CORES;
    dense_swiglu_quant_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(gate_up),
        reinterpret_cast<uint8_t*>(quant_out),
        reinterpret_cast<uint8_t*>(scale_out),
        rows,
        inter_dim,
        quant_nz,
        scale_stride);
    return 0;
}

extern "C" int launch_full_attn_qkv_rmsnorm_mrope_fp16(
    void* stream,
    void* qkv,
    void* q_weight,
    void* k_weight,
    void* cos_sin_cache,
    void* positions,
    void* q_out,
    void* k_out,
    void* v_out,
    void* gate_out,
    uint32_t rows,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t rope_dim,
    uint32_t max_pos,
    float q_eps,
    float k_eps,
    uint32_t has_gate,
    uint32_t is_mrope,
    uint32_t mrope_interleaved,
    uint32_t sec0,
    uint32_t sec1,
    uint32_t sec2) {
    if (rows == 0U || head_dim == 0U) {
        return 0;
    }
    uint32_t rowParallel = (rows >= MAX_310P_CORES) ? 1U : 0U;
    uint32_t totalTasks = rowParallel ? rows : (rows * (num_q_heads + num_kv_heads));
    uint32_t blockDim = totalTasks < MAX_310P_CORES ? totalTasks : MAX_310P_CORES;
    float invHeadDim = 1.0f / static_cast<float>(head_dim);
    full_attn_qkv_rmsnorm_mrope_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(qkv),
        reinterpret_cast<uint8_t*>(q_weight),
        reinterpret_cast<uint8_t*>(k_weight),
        reinterpret_cast<uint8_t*>(cos_sin_cache),
        reinterpret_cast<uint8_t*>(positions),
        reinterpret_cast<uint8_t*>(q_out),
        reinterpret_cast<uint8_t*>(k_out),
        reinterpret_cast<uint8_t*>(v_out),
        reinterpret_cast<uint8_t*>(gate_out),
        rows,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rope_dim,
        max_pos,
        invHeadDim,
        q_eps,
        k_eps,
        has_gate,
        is_mrope,
        mrope_interleaved,
        sec0,
        sec1,
        sec2,
        rowParallel);
    return 0;
}

extern "C" int launch_full_attn_out_gate_quant_fp16(
    void* stream,
    void* attn_out,
    void* gate,
    void* out,
    void* scale_out,
    uint32_t rows,
    uint32_t dim,
    uint32_t emit_quant,
    uint32_t quant_nz,
    uint32_t scale_stride) {
    if (rows == 0U || dim == 0U) {
        return 0;
    }
    uint32_t numGroups = (emit_quant != 0U && scale_stride == 1U) ? ((rows + 7U) / 8U) : rows;
    uint32_t blockDim = numGroups < MAX_310P_CORES ? numGroups : MAX_310P_CORES;
    full_attn_out_gate_quant_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(attn_out),
        reinterpret_cast<uint8_t*>(gate),
        reinterpret_cast<uint8_t*>(out),
        reinterpret_cast<uint8_t*>(scale_out),
        rows,
        dim,
        emit_quant,
        quant_nz,
        scale_stride);
    return 0;
}
