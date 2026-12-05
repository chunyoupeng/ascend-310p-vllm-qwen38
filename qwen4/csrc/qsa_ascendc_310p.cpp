// SPDX-License-Identifier: Apache-2.0
// Native Ascend C (dav-m200 / Atlas 300I Pro 310P3) UB-resident fused kernels
// for Qwen4Exp QSA (Qwen Sparse Attention) & Compressed Block Indexer.
//
// Launched via <<<blockDim, nullptr, stream>>> on torch.npu.current_stream(),
// so every call records cleanly as ONE single task node inside ACLGraph with
// zero host-device synchronization and on-device dynamic length/slot skipping.

#include "kernel_operator.h"

namespace {

constexpr uint32_t MAX_310P_CORES = 8;
constexpr uint32_t WORK_FLOATS = 256;
constexpr uint32_t SCALAR_FLOATS = 8;  // 32B aligned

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

__aicore__ inline float ComputeScalarExpF32(
    float x,
    AscendC::LocalTensor<float>& scalarBuf) {
    if (x < -80.0f) return 0.0f;
    scalarBuf.SetValue(0, x);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
    AscendC::Exp(scalarBuf, scalarBuf, SCALAR_FLOATS);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
    return scalarBuf.GetValue(0);
}

// Helper: load cos & sin [halfRope] in FP32 for a given row (1D RoPE or 3D interleaved MRoPE).
// cosOut and sinOut must be 32B-aligned LocalTensors of length >= halfRope (halfRope multiple of 16).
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
    uint32_t sec1Limit,
    uint32_t sec2Limit) {
    uint32_t halfRope = ropeDim >> 1;
    int64_t maxPosM1 = static_cast<int64_t>(maxPos) - 1;
    int64_t p0 = ClampPos(pos0, maxPosM1);

    if (!isMrope) {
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

    // Load 3 rows into cs0F32, cs1F32, cs2F32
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

    for (uint32_t j = 0; j < halfRope; ++j) {
        uint32_t mod3 = j % 3;
        float cVal, sVal;
        if (mod3 == 1 && j < sec1Limit) {
            cVal = cs1F32.GetValue(j);
            sVal = cs1F32.GetValue(halfRope + j);
        } else if (mod3 == 2 && j < sec2Limit) {
            cVal = cs2F32.GetValue(j);
            sVal = cs2F32.GetValue(halfRope + j);
        } else {
            cVal = cs0F32.GetValue(j);
            sVal = cs0F32.GetValue(halfRope + j);
        }
        cosOut.SetValue(j, cVal);
        sinOut.SetValue(j, sVal);
    }

    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
}

// Helper: in-place GemmaRMSNorm + NeoX RoPE on xF32 [headDim] using preloaded wP1F32 [headDim],
// cosL [halfRope], sinL [halfRope].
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

    // 2. NeoX RoPE on [0..halfRope) and [halfRope..ropeDim)
    uint32_t halfRope = ropeDim >> 1;
    // rot0 = x0 * cos - x1 * sin
    // rot1 = x1 * cos + x0 * sin
    AscendC::Mul(rot0L, xF32[0], cosL, halfRope);
    AscendC::Mul(tmpF32[0], xF32[halfRope], sinL, halfRope);
    AscendC::Mul(rot1L, xF32[halfRope], cosL, halfRope);
    AscendC::Mul(tmpF32[halfRope], xF32[0], sinL, halfRope);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(xF32[0], rot0L, tmpF32[0], halfRope);
    AscendC::Add(xF32[halfRope], rot1L, tmpF32[halfRope], halfRope);
    AscendC::PipeBarrier<PIPE_V>();
}

}  // namespace

// ---------------------------------------------------------------------------
// Kernel 1A: Fused GemmaRMSNorm + 1D/3D Interleaved MRoPE (FP16 -> FP16)
//   x: [rows, heads, headDim] (contiguous)
//   weight: [headDim]
//   cos_sin: [maxPos, ropeDim]
//   positions: [rows] (isMrope=0) or [3, rows] (isMrope=1) int64
//   out: [rows, heads, headDim]
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void qsa_rmsnorm_rope_fp16_kernel(
    __gm__ uint8_t* xPtr,
    __gm__ uint8_t* weightPtr,
    __gm__ uint8_t* csPtr,
    __gm__ uint8_t* posPtr,
    __gm__ uint8_t* outPtr,
    uint32_t rows,
    uint32_t heads,
    uint32_t headDim,
    uint32_t ropeDim,
    uint32_t maxPos,
    float invHeadDim,
    float eps,
    uint32_t isMrope,
    uint32_t sec1Limit,
    uint32_t sec2Limit,
    uint32_t xRowStrideArg) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint32_t totalTasks = rows * heads;
    if (blockIdx >= totalTasks) return;

    uint32_t halfRope = ropeDim >> 1;
    uint64_t xRowStride = (xRowStrideArg != 0U)
        ? static_cast<uint64_t>(xRowStrideArg)
        : static_cast<uint64_t>(heads) * headDim;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inXQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inWQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inCsQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQ;

    AscendC::TBuf<AscendC::TPosition::VECCALC> xF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> wP1Buf;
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

    pipe.InitBuffer(inXQ, 1, headDim * sizeof(half));
    pipe.InitBuffer(inWQ, 1, headDim * sizeof(half));
    pipe.InitBuffer(inCsQ, 1, ropeDim * sizeof(half));
    pipe.InitBuffer(outQ, 1, headDim * sizeof(half));

    pipe.InitBuffer(xF32Buf, headDim * sizeof(float));
    pipe.InitBuffer(wP1Buf, headDim * sizeof(float));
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

    AscendC::GlobalTensor<half> xGm;
    AscendC::GlobalTensor<half> wGm;
    AscendC::GlobalTensor<half> csGm;
    AscendC::GlobalTensor<int64_t> posGm;
    AscendC::GlobalTensor<half> outGm;

    uint64_t totalElems = static_cast<uint64_t>(rows) * heads * headDim;
    xGm.SetGlobalBuffer((__gm__ half*)xPtr, static_cast<uint64_t>(rows) * xRowStride);
    wGm.SetGlobalBuffer((__gm__ half*)weightPtr, headDim);
    csGm.SetGlobalBuffer((__gm__ half*)csPtr, static_cast<uint64_t>(maxPos) * ropeDim);
    posGm.SetGlobalBuffer((__gm__ int64_t*)posPtr, static_cast<uint64_t>(isMrope ? 3 : 1) * rows);
    outGm.SetGlobalBuffer((__gm__ half*)outPtr, totalElems);

    AscendC::LocalTensor<float> xF32 = xF32Buf.Get<float>();
    AscendC::LocalTensor<float> wP1F32 = wP1Buf.Get<float>();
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

    // Preload norm weight + 1.0 ONCE per core!
    {
        AscendC::LocalTensor<half> wL = inWQ.AllocTensor<half>();
        AscendC::DataCopy(wL, wGm[0], headDim);
        inWQ.EnQue(wL);
        wL = inWQ.DeQue<half>();
        AscendC::Cast(wP1F32, wL, AscendC::RoundMode::CAST_NONE, headDim);
        inWQ.FreeTensor(wL);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(wP1F32, wP1F32, 1.0f, headDim);
        AscendC::PipeBarrier<PIPE_V>();
    }

    int64_t cachedRow = -1;
    for (uint32_t task = blockIdx; task < totalTasks; task += blockNum) {
        uint32_t row = task / heads;
        uint32_t h = task % heads;
        uint64_t srcOff = static_cast<uint64_t>(row) * xRowStride + static_cast<uint64_t>(h) * headDim;
        uint64_t elemOff = static_cast<uint64_t>(task) * headDim;

        if (static_cast<int64_t>(row) != cachedRow) {
            int64_t p0 = posGm.GetValue(row);
            int64_t p1 = isMrope ? posGm.GetValue(static_cast<uint64_t>(rows) + row) : 0;
            int64_t p2 = isMrope ? posGm.GetValue(static_cast<uint64_t>(2 * rows) + row) : 0;
            LoadCosSinF32(csGm, inCsQ, cs0F32, cs1F32, cs2F32, cosL, sinL,
                          p0, p1, p2, ropeDim, maxPos, isMrope, sec1Limit, sec2Limit);
            cachedRow = static_cast<int64_t>(row);
        }

        AscendC::LocalTensor<half> xL = inXQ.AllocTensor<half>();
        AscendC::DataCopy(xL, xGm[srcOff], headDim);
        inXQ.EnQue(xL);
        xL = inXQ.DeQue<half>();
        AscendC::Cast(xF32, xL, AscendC::RoundMode::CAST_NONE, headDim);
        inXQ.FreeTensor(xL);
        AscendC::PipeBarrier<PIPE_V>();

        ApplyGemmaRmsNormAndNeoXRopeF32(
            xF32, wP1F32, tmpF32, workL, sumL, scalarL,
            cosL, sinL, rot0L, rot1L, headDim, ropeDim, invHeadDim, eps);

        AscendC::LocalTensor<half> outL = outQ.AllocTensor<half>();
        AscendC::Cast(outL, xF32, AscendC::RoundMode::CAST_NONE, headDim);
        outQ.EnQue(outL);
        outL = outQ.DeQue<half>();
        AscendC::DataCopy(outGm[elemOff], outL, headDim);
        outQ.FreeTensor(outL);
    }
}

// ---------------------------------------------------------------------------
// Kernel 1B: Fused Main QSA _project_qkv_gate
//   Splits qkv [rows, (2*Hq + 2*Hkv)*D] ->
//     q_out    [rows, Hq, D]  (GemmaRMSNorm(q_weight) + 1D/3D MRoPE)
//     k_out    [rows, Hkv, D] (GemmaRMSNorm(k_weight) + 1D/3D MRoPE)
//     v_out    [rows, Hkv, D] (direct copy)
//     gate_out [rows, Hq, D]  (direct copy)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void qsa_split_qkv_rmsnorm_rope_fp16_kernel(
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
    uint32_t isMrope,
    uint32_t sec1Limit,
    uint32_t sec2Limit,
    uint32_t qkvRowStrideArg) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint32_t headsPerRow = numQHeads + numKVHeads;
    uint32_t totalTasks = rows * headsPerRow;
    if (blockIdx >= totalTasks) return;

    uint32_t halfRope = ropeDim >> 1;
    uint64_t qkvRowStride = (qkvRowStrideArg != 0U)
        ? static_cast<uint64_t>(qkvRowStrideArg)
        : static_cast<uint64_t>(2 * numQHeads + 2 * numKVHeads) * headDim;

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

    pipe.InitBuffer(inXQ, 1, headDim * sizeof(half));
    pipe.InitBuffer(inCopyQ, 1, headDim * sizeof(half));
    pipe.InitBuffer(inWQ, 1, headDim * sizeof(half));
    pipe.InitBuffer(inCsQ, 1, ropeDim * sizeof(half));
    pipe.InitBuffer(outQ, 1, headDim * sizeof(half));
    pipe.InitBuffer(outCopyQ, 1, headDim * sizeof(half));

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
    posGm.SetGlobalBuffer((__gm__ int64_t*)posPtr, static_cast<uint64_t>(isMrope ? 3 : 1) * rows);
    qOutGm.SetGlobalBuffer((__gm__ half*)qOutPtr, static_cast<uint64_t>(rows) * numQHeads * headDim);
    kOutGm.SetGlobalBuffer((__gm__ half*)kOutPtr, static_cast<uint64_t>(rows) * numKVHeads * headDim);
    vOutGm.SetGlobalBuffer((__gm__ half*)vOutPtr, static_cast<uint64_t>(rows) * numKVHeads * headDim);
    gateOutGm.SetGlobalBuffer((__gm__ half*)gateOutPtr, static_cast<uint64_t>(rows) * numQHeads * headDim);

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

    // Preload q_weight+1 and k_weight+1 ONCE per core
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

    int64_t cachedRow = -1;
    for (uint32_t task = blockIdx; task < totalTasks; task += blockNum) {
        uint32_t row = task / headsPerRow;
        uint32_t localH = task % headsPerRow;
        uint64_t rowBase = static_cast<uint64_t>(row) * qkvRowStride;

        if (static_cast<int64_t>(row) != cachedRow) {
            int64_t p0 = posGm.GetValue(row);
            int64_t p1 = isMrope ? posGm.GetValue(static_cast<uint64_t>(rows) + row) : 0;
            int64_t p2 = isMrope ? posGm.GetValue(static_cast<uint64_t>(2 * rows) + row) : 0;
            LoadCosSinF32(csGm, inCsQ, cs0F32, cs1F32, cs2F32, cosL, sinL,
                          p0, p1, p2, ropeDim, maxPos, isMrope, sec1Limit, sec2Limit);
            cachedRow = static_cast<int64_t>(row);
        }

        if (localH < numQHeads) {
            uint64_t qSrcOff = rowBase + static_cast<uint64_t>(2 * localH) * headDim;
            uint64_t gSrcOff = rowBase + static_cast<uint64_t>(2 * localH + 1) * headDim;
            uint64_t dstOff = (static_cast<uint64_t>(row) * numQHeads + localH) * headDim;

            // Load Q and Gate
            AscendC::LocalTensor<half> xL = inXQ.AllocTensor<half>();
            AscendC::DataCopy(xL, qkvGm[qSrcOff], headDim);
            inXQ.EnQue(xL);

            AscendC::LocalTensor<half> gL = inCopyQ.AllocTensor<half>();
            AscendC::DataCopy(gL, qkvGm[gSrcOff], headDim);
            inCopyQ.EnQue(gL);

            xL = inXQ.DeQue<half>();
            AscendC::Cast(xF32, xL, AscendC::RoundMode::CAST_NONE, headDim);
            inXQ.FreeTensor(xL);
            AscendC::PipeBarrier<PIPE_V>();

            // Write Gate out concurrently via outCopyQ
            gL = inCopyQ.DeQue<half>();
            AscendC::LocalTensor<half> gOutL = outCopyQ.AllocTensor<half>();
            AscendC::DataCopy(gOutL, gL, headDim);
            inCopyQ.FreeTensor(gL);
            outCopyQ.EnQue(gOutL);
            gOutL = outCopyQ.DeQue<half>();
            AscendC::DataCopy(gateOutGm[dstOff], gOutL, headDim);
            outCopyQ.FreeTensor(gOutL);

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
            uint64_t kSrcOff = rowBase + static_cast<uint64_t>(2 * numQHeads + kvH) * headDim;
            uint64_t vSrcOff = rowBase + static_cast<uint64_t>(2 * numQHeads + numKVHeads + kvH) * headDim;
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
}

// ---------------------------------------------------------------------------
// Kernel 2: Fused Compressed-Key Pooling + GemmaRMSNorm + MRoPE + Cache Store
//   When fuseNormStore=1: replaces qsa_compress_groups_with_ratio + norm + rope + comp_cache store!
//   When fuseNormStore=0: standalone pooling -> pooledOut [rows, 1, D] + firstPosOut [rows, 3].
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void qsa_compress_groups_fp16_kernel(
    __gm__ uint8_t* rawKeysPtr,
    __gm__ uint8_t* rawPosPtr,
    __gm__ uint8_t* ringCachePtr,
    __gm__ uint8_t* ringBtPtr,
    __gm__ uint8_t* tokenToReqPtr,
    __gm__ uint8_t* queryStartLocPtr,
    __gm__ uint8_t* logicalPosPtr,
    __gm__ uint8_t* compSlotsPtr,
    __gm__ uint8_t* ropeCachePtr,
    __gm__ uint8_t* normWeightPtr,
    __gm__ uint8_t* rotaryCachePtr,
    __gm__ uint8_t* compCachePtr,
    __gm__ uint8_t* pooledOutPtr,
    __gm__ uint8_t* firstPosOutPtr,
    uint32_t rows,
    uint32_t numReqs,
    uint32_t headDim,
    uint32_t compressRatio,
    uint32_t numRingBlocks,
    uint32_t ringSize,
    uint64_t ringStride0,
    uint64_t ringStride1,
    uint32_t ringBtStride0,
    uint32_t hasRopeCache,
    uint64_t ropeStride0,
    uint64_t ropeStride1,
    uint32_t fuseNormStore,
    uint32_t compNumPages,
    uint32_t compPageSize,
    uint64_t compStride0,
    uint64_t compStride1,
    uint32_t ropeDim,
    uint32_t maxPos,
    float invCompressRatio,
    float invHeadDim,
    float eps,
    uint32_t sec1Limit,
    uint32_t sec2Limit) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    if (blockIdx >= rows) return;

    uint32_t halfRope = ropeDim >> 1;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inKeyQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outKeyQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> accBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> keyF32Buf;

    // Extra buffers only used when fuseNormStore == 1
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inWQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inCsQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> wP1Buf;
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

    pipe.InitBuffer(inKeyQ, 1, headDim * sizeof(half));
    pipe.InitBuffer(outKeyQ, 1, headDim * sizeof(half));
    pipe.InitBuffer(accBuf, headDim * sizeof(float));
    pipe.InitBuffer(keyF32Buf, headDim * sizeof(float));

    if (fuseNormStore) {
        pipe.InitBuffer(inWQ, 1, headDim * sizeof(half));
        pipe.InitBuffer(inCsQ, 1, ropeDim * sizeof(half));
        pipe.InitBuffer(wP1Buf, headDim * sizeof(float));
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
    }

    AscendC::GlobalTensor<half> rawKeysGm;
    AscendC::GlobalTensor<int64_t> rawPosGm;
    AscendC::GlobalTensor<half> ringCacheGm;
    AscendC::GlobalTensor<int32_t> ringBtGm;
    AscendC::GlobalTensor<int32_t> t2rGm;
    AscendC::GlobalTensor<int32_t> qslGm;
    AscendC::GlobalTensor<int64_t> logPosGm;
    AscendC::GlobalTensor<int64_t> compSlotsGm;
    AscendC::GlobalTensor<int64_t> ropeCacheGm;
    AscendC::GlobalTensor<half> wGm;
    AscendC::GlobalTensor<half> csGm;
    AscendC::GlobalTensor<half> compCacheGm;
    AscendC::GlobalTensor<half> pooledOutGm;
    AscendC::GlobalTensor<int64_t> firstPosOutGm;

    rawKeysGm.SetGlobalBuffer((__gm__ half*)rawKeysPtr, static_cast<uint64_t>(rows) * headDim);
    rawPosGm.SetGlobalBuffer((__gm__ int64_t*)rawPosPtr, static_cast<uint64_t>(rows) * 3);
    ringCacheGm.SetGlobalBuffer((__gm__ half*)ringCachePtr,
                                static_cast<uint64_t>(numRingBlocks) * ringStride0);
    ringBtGm.SetGlobalBuffer((__gm__ int32_t*)ringBtPtr,
                             static_cast<uint64_t>(numReqs) * ringBtStride0);
    t2rGm.SetGlobalBuffer((__gm__ int32_t*)tokenToReqPtr, rows);
    qslGm.SetGlobalBuffer((__gm__ int32_t*)queryStartLocPtr, numReqs + 1);
    logPosGm.SetGlobalBuffer((__gm__ int64_t*)logicalPosPtr, rows);
    compSlotsGm.SetGlobalBuffer((__gm__ int64_t*)compSlotsPtr, rows);
    if (hasRopeCache) {
        ropeCacheGm.SetGlobalBuffer((__gm__ int64_t*)ropeCachePtr,
                                    static_cast<uint64_t>(numRingBlocks) * ropeStride0);
    }
    if (fuseNormStore) {
        wGm.SetGlobalBuffer((__gm__ half*)normWeightPtr, headDim);
        csGm.SetGlobalBuffer((__gm__ half*)rotaryCachePtr, static_cast<uint64_t>(maxPos) * ropeDim);
        compCacheGm.SetGlobalBuffer((__gm__ half*)compCachePtr,
                                    static_cast<uint64_t>(compNumPages) * compStride0);
    } else {
        pooledOutGm.SetGlobalBuffer((__gm__ half*)pooledOutPtr, static_cast<uint64_t>(rows) * headDim);
        firstPosOutGm.SetGlobalBuffer((__gm__ int64_t*)firstPosOutPtr, static_cast<uint64_t>(rows) * 3);
    }

    AscendC::LocalTensor<float> accL = accBuf.Get<float>();
    AscendC::LocalTensor<float> keyF32 = keyF32Buf.Get<float>();

    bool weightLoaded = false;

    for (uint32_t row = blockIdx; row < rows; row += blockNum) {
        int64_t compSlot = compSlotsGm.GetValue(row);
        int32_t req = t2rGm.GetValue(row);
        int64_t endPos = logPosGm.GetValue(row);

        bool validReq = (req >= 0) && (static_cast<uint32_t>(req) < numReqs);
        int64_t qStart = validReq ? static_cast<int64_t>(qslGm.GetValue(req)) : 0;
        int64_t qEnd = validReq ? static_cast<int64_t>(qslGm.GetValue(req + 1)) : 0;
        bool validRow = validReq &&
                        (static_cast<int64_t>(row) >= qStart) &&
                        (static_cast<int64_t>(row) < qEnd) &&
                        (endPos >= static_cast<int64_t>(compressRatio) - 1) &&
                        (compSlot >= 0);

        if (fuseNormStore) {
            if (!validRow) continue;
            int64_t compCap = static_cast<int64_t>(compNumPages) * static_cast<int64_t>(compPageSize);
            if (compSlot >= compCap) continue;
        } else if (!validRow) {
            // Write zeros for invalid row in standalone mode
            AscendC::Duplicate<float>(accL, 0.0f, headDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::LocalTensor<half> outL = outKeyQ.AllocTensor<half>();
            AscendC::Cast(outL, accL, AscendC::RoundMode::CAST_NONE, headDim);
            outKeyQ.EnQue(outL);
            outL = outKeyQ.DeQue<half>();
            AscendC::DataCopy(pooledOutGm[static_cast<uint64_t>(row) * headDim], outL, headDim);
            outKeyQ.FreeTensor(outL);
            firstPosOutGm.SetValue(static_cast<uint64_t>(row) * 3 + 0, 0);
            firstPosOutGm.SetValue(static_cast<uint64_t>(row) * 3 + 1, 0);
            firstPosOutGm.SetValue(static_cast<uint64_t>(row) * 3 + 2, 0);
            AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(
                firstPosOutGm[static_cast<uint64_t>(row) * 3]);
            AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(
                firstPosOutGm[static_cast<uint64_t>(row) * 3 + 2]);
            continue;
        }

        int64_t chunkStartPos = endPos - (static_cast<int64_t>(row) - qStart);
        int32_t ringBlock = ringBtGm.GetValue(static_cast<uint64_t>(req) * ringBtStride0);
        bool validRingBlock = (ringBlock >= 0) && (static_cast<uint32_t>(ringBlock) < numRingBlocks);

        AscendC::Duplicate<float>(accL, 0.0f, headDim);
        AscendC::PipeBarrier<PIPE_V>();

        int64_t firstPos = endPos - (static_cast<int64_t>(compressRatio) - 1);
        for (uint32_t g = 0; g < compressRatio; ++g) {
            int64_t pos = firstPos + static_cast<int64_t>(g);
            if (pos >= chunkStartPos) {
                int64_t rawRow = qStart + (pos - chunkStartPos);
                if (rawRow >= qStart && rawRow < qEnd && rawRow >= 0 && rawRow < static_cast<int64_t>(rows)) {
                    AscendC::LocalTensor<half> kL = inKeyQ.AllocTensor<half>();
                    AscendC::DataCopy(kL, rawKeysGm[static_cast<uint64_t>(rawRow) * headDim], headDim);
                    inKeyQ.EnQue(kL);
                    kL = inKeyQ.DeQue<half>();
                    AscendC::Cast(keyF32, kL, AscendC::RoundMode::CAST_NONE, headDim);
                    inKeyQ.FreeTensor(kL);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(accL, accL, keyF32, headDim);
                    AscendC::PipeBarrier<PIPE_V>();
                }
            } else if (validRingBlock && pos >= 0) {
                uint64_t rSlot = static_cast<uint64_t>(pos) % static_cast<uint64_t>(ringSize);
                uint64_t rOff = static_cast<uint64_t>(ringBlock) * ringStride0 + rSlot * ringStride1;
                AscendC::LocalTensor<half> kL = inKeyQ.AllocTensor<half>();
                AscendC::DataCopy(kL, ringCacheGm[rOff], headDim);
                inKeyQ.EnQue(kL);
                kL = inKeyQ.DeQue<half>();
                AscendC::Cast(keyF32, kL, AscendC::RoundMode::CAST_NONE, headDim);
                inKeyQ.FreeTensor(kL);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(accL, accL, keyF32, headDim);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }

        AscendC::Muls(accL, accL, invCompressRatio, headDim);
        AscendC::PipeBarrier<PIPE_V>();

        // Determine first_positions [3]
        int64_t fp0 = 0, fp1 = 0, fp2 = 0;
        if (hasRopeCache) {
            if (firstPos >= chunkStartPos) {
                int64_t rawFirst = qStart + (firstPos - chunkStartPos);
                if (rawFirst >= qStart && rawFirst < qEnd && rawFirst >= 0 && rawFirst < static_cast<int64_t>(rows)) {
                    fp0 = rawPosGm.GetValue(static_cast<uint64_t>(rawFirst) * 3 + 0);
                    fp1 = rawPosGm.GetValue(static_cast<uint64_t>(rawFirst) * 3 + 1);
                    fp2 = rawPosGm.GetValue(static_cast<uint64_t>(rawFirst) * 3 + 2);
                }
            } else if (validRingBlock && firstPos >= 0) {
                uint64_t rSlot = static_cast<uint64_t>(firstPos) % static_cast<uint64_t>(ringSize);
                uint64_t rpOff = static_cast<uint64_t>(ringBlock) * ropeStride0 + rSlot * ropeStride1;
                fp0 = ropeCacheGm.GetValue(rpOff + 0);
                fp1 = ropeCacheGm.GetValue(rpOff + 1);
                fp2 = ropeCacheGm.GetValue(rpOff + 2);
            }
        } else {
            fp0 = firstPos;
            fp1 = firstPos;
            fp2 = firstPos;
        }

        if (!fuseNormStore) {
            AscendC::LocalTensor<half> outL = outKeyQ.AllocTensor<half>();
            AscendC::Cast(outL, accL, AscendC::RoundMode::CAST_NONE, headDim);
            outKeyQ.EnQue(outL);
            outL = outKeyQ.DeQue<half>();
            AscendC::DataCopy(pooledOutGm[static_cast<uint64_t>(row) * headDim], outL, headDim);
            outKeyQ.FreeTensor(outL);

            firstPosOutGm.SetValue(static_cast<uint64_t>(row) * 3 + 0, fp0);
            firstPosOutGm.SetValue(static_cast<uint64_t>(row) * 3 + 1, fp1);
            firstPosOutGm.SetValue(static_cast<uint64_t>(row) * 3 + 2, fp2);
            AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(
                firstPosOutGm[static_cast<uint64_t>(row) * 3]);
            AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(
                firstPosOutGm[static_cast<uint64_t>(row) * 3 + 2]);
            continue;
        }

        // Fused GemmaRMSNorm + 1D/3D MRoPE + store to compressed_cache!
        AscendC::LocalTensor<float> wP1F32 = wP1Buf.Get<float>();
        if (!weightLoaded) {
            AscendC::LocalTensor<half> wL = inWQ.AllocTensor<half>();
            AscendC::DataCopy(wL, wGm[0], headDim);
            inWQ.EnQue(wL);
            wL = inWQ.DeQue<half>();
            AscendC::Cast(wP1F32, wL, AscendC::RoundMode::CAST_NONE, headDim);
            inWQ.FreeTensor(wL);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(wP1F32, wP1F32, 1.0f, headDim);
            AscendC::PipeBarrier<PIPE_V>();
            weightLoaded = true;
        }

        // Round pooled value through FP16 to match unfused pooling -> norm boundary
        AscendC::LocalTensor<half> tmpH = outKeyQ.AllocTensor<half>();
        AscendC::Cast(tmpH, accL, AscendC::RoundMode::CAST_NONE, headDim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(accL, tmpH, AscendC::RoundMode::CAST_NONE, headDim);
        outKeyQ.FreeTensor(tmpH);
        AscendC::PipeBarrier<PIPE_V>();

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

        LoadCosSinF32(csGm, inCsQ, cs0F32, cs1F32, cs2F32, cosL, sinL,
                      fp0, fp1, fp2, ropeDim, maxPos, hasRopeCache, sec1Limit, sec2Limit);

        ApplyGemmaRmsNormAndNeoXRopeF32(
            accL, wP1F32, tmpF32, workL, sumL, scalarL,
            cosL, sinL, rot0L, rot1L, headDim, ropeDim, invHeadDim, eps);

        uint64_t cPage = static_cast<uint64_t>(compSlot) / static_cast<uint64_t>(compPageSize);
        uint64_t cOff = static_cast<uint64_t>(compSlot) % static_cast<uint64_t>(compPageSize);
        uint64_t dstOff = cPage * compStride0 + cOff * compStride1;

        AscendC::LocalTensor<half> outL = outKeyQ.AllocTensor<half>();
        AscendC::Cast(outL, accL, AscendC::RoundMode::CAST_NONE, headDim);
        outKeyQ.EnQue(outL);
        outL = outKeyQ.DeQue<half>();
        AscendC::DataCopy(compCacheGm[dstOff], outL, headDim);
        outKeyQ.FreeTensor(outL);
    }
}

// ---------------------------------------------------------------------------
// Kernel 3A: Strided FP16 Cache Row Store (single cache, skips <0/OOB natively)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void qsa_store_cache_rows_fp16_kernel(
    __gm__ uint8_t* cachePtr,
    __gm__ uint8_t* slotsPtr,
    __gm__ uint8_t* rowsPtr,
    uint32_t numUpdates,
    uint32_t numPages,
    uint32_t pageSize,
    uint32_t rowWidth,
    uint64_t cacheStride0,
    uint64_t cacheStride1) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    if (blockIdx >= numUpdates) return;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQ;
    pipe.InitBuffer(inQ, 1, rowWidth * sizeof(half));
    pipe.InitBuffer(outQ, 1, rowWidth * sizeof(half));

    AscendC::GlobalTensor<half> cacheGm;
    AscendC::GlobalTensor<int64_t> slotsGm;
    AscendC::GlobalTensor<half> rowsGm;
    cacheGm.SetGlobalBuffer((__gm__ half*)cachePtr, static_cast<uint64_t>(numPages) * cacheStride0);
    slotsGm.SetGlobalBuffer((__gm__ int64_t*)slotsPtr, numUpdates);
    rowsGm.SetGlobalBuffer((__gm__ half*)rowsPtr, static_cast<uint64_t>(numUpdates) * rowWidth);

    int64_t capacity = static_cast<int64_t>(numPages) * static_cast<int64_t>(pageSize);
    for (uint32_t r = blockIdx; r < numUpdates; r += blockNum) {
        int64_t slot = slotsGm.GetValue(r);
        if (slot < 0 || slot >= capacity) continue;
        uint64_t page = static_cast<uint64_t>(slot) / static_cast<uint64_t>(pageSize);
        uint64_t off = static_cast<uint64_t>(slot) % static_cast<uint64_t>(pageSize);
        uint64_t dstOff = page * cacheStride0 + off * cacheStride1;

        AscendC::LocalTensor<half> inL = inQ.AllocTensor<half>();
        AscendC::DataCopy(inL, rowsGm[static_cast<uint64_t>(r) * rowWidth], rowWidth);
        inQ.EnQue(inL);
        inL = inQ.DeQue<half>();
        AscendC::LocalTensor<half> outL = outQ.AllocTensor<half>();
        AscendC::DataCopy(outL, inL, rowWidth);
        inQ.FreeTensor(inL);
        outQ.EnQue(outL);
        outL = outQ.DeQue<half>();
        AscendC::DataCopy(cacheGm[dstOff], outL, rowWidth);
        outQ.FreeTensor(outL);
    }
}

// ---------------------------------------------------------------------------
// Kernel 3B: Fused Dual K+V Strided FP16 Cache Store (ONE launch for K & V!)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void qsa_store_kv_fp16_kernel(
    __gm__ uint8_t* kCachePtr,
    __gm__ uint8_t* vCachePtr,
    __gm__ uint8_t* slotsPtr,
    __gm__ uint8_t* kRowsPtr,
    __gm__ uint8_t* vRowsPtr,
    uint32_t numUpdates,
    uint32_t numPages,
    uint32_t pageSize,
    uint32_t rowWidth,
    uint64_t kStride0,
    uint64_t kStride1,
    uint64_t vStride0,
    uint64_t vStride1) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint32_t totalTasks = numUpdates * 2;
    if (blockIdx >= totalTasks) return;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQ;
    pipe.InitBuffer(inQ, 1, rowWidth * sizeof(half));
    pipe.InitBuffer(outQ, 1, rowWidth * sizeof(half));

    AscendC::GlobalTensor<half> kCacheGm;
    AscendC::GlobalTensor<half> vCacheGm;
    AscendC::GlobalTensor<int64_t> slotsGm;
    AscendC::GlobalTensor<half> kRowsGm;
    AscendC::GlobalTensor<half> vRowsGm;
    kCacheGm.SetGlobalBuffer((__gm__ half*)kCachePtr, static_cast<uint64_t>(numPages) * kStride0);
    vCacheGm.SetGlobalBuffer((__gm__ half*)vCachePtr, static_cast<uint64_t>(numPages) * vStride0);
    slotsGm.SetGlobalBuffer((__gm__ int64_t*)slotsPtr, numUpdates);
    kRowsGm.SetGlobalBuffer((__gm__ half*)kRowsPtr, static_cast<uint64_t>(numUpdates) * rowWidth);
    vRowsGm.SetGlobalBuffer((__gm__ half*)vRowsPtr, static_cast<uint64_t>(numUpdates) * rowWidth);

    int64_t capacity = static_cast<int64_t>(numPages) * static_cast<int64_t>(pageSize);
    for (uint32_t task = blockIdx; task < totalTasks; task += blockNum) {
        uint32_t r = task >> 1;
        uint32_t isV = task & 1;
        int64_t slot = slotsGm.GetValue(r);
        if (slot < 0 || slot >= capacity) continue;
        uint64_t page = static_cast<uint64_t>(slot) / static_cast<uint64_t>(pageSize);
        uint64_t off = static_cast<uint64_t>(slot) % static_cast<uint64_t>(pageSize);

        AscendC::LocalTensor<half> inL = inQ.AllocTensor<half>();
        if (!isV) {
            AscendC::DataCopy(inL, kRowsGm[static_cast<uint64_t>(r) * rowWidth], rowWidth);
        } else {
            AscendC::DataCopy(inL, vRowsGm[static_cast<uint64_t>(r) * rowWidth], rowWidth);
        }
        inQ.EnQue(inL);
        inL = inQ.DeQue<half>();
        AscendC::LocalTensor<half> outL = outQ.AllocTensor<half>();
        AscendC::DataCopy(outL, inL, rowWidth);
        inQ.FreeTensor(inL);
        outQ.EnQue(outL);
        outL = outQ.DeQue<half>();
        if (!isV) {
            AscendC::DataCopy(kCacheGm[page * kStride0 + off * kStride1], outL, rowWidth);
        } else {
            AscendC::DataCopy(vCacheGm[page * vStride0 + off * vStride1], outL, rowWidth);
        }
        outQ.FreeTensor(outL);
    }
}

// ---------------------------------------------------------------------------
// Kernel 3C: Strided INT64 Cache Row Store (exact 24B write, ZERO 32B spill!)
//   Note: runs on 1 core (numUpdates is tiny in decode/MTP, avoids cacheline false sharing
//   when adjacent 24B rows share a 64B cache line!).
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void qsa_store_int64_rows_kernel(
    __gm__ uint8_t* cachePtr,
    __gm__ uint8_t* slotsPtr,
    __gm__ uint8_t* rowsPtr,
    uint32_t numUpdates,
    uint32_t numPages,
    uint32_t pageSize,
    uint32_t rowWidth,
    uint64_t cacheStride0,
    uint64_t cacheStride1) {
    if (AscendC::GetBlockIdx() != 0) return;

    AscendC::GlobalTensor<int64_t> cacheGm;
    AscendC::GlobalTensor<int64_t> slotsGm;
    AscendC::GlobalTensor<int64_t> rowsGm;
    cacheGm.SetGlobalBuffer((__gm__ int64_t*)cachePtr, static_cast<uint64_t>(numPages) * cacheStride0);
    slotsGm.SetGlobalBuffer((__gm__ int64_t*)slotsPtr, numUpdates);
    rowsGm.SetGlobalBuffer((__gm__ int64_t*)rowsPtr, static_cast<uint64_t>(numUpdates) * rowWidth);

    int64_t capacity = static_cast<int64_t>(numPages) * static_cast<int64_t>(pageSize);
    for (uint32_t r = 0; r < numUpdates; ++r) {
        int64_t slot = slotsGm.GetValue(r);
        if (slot < 0 || slot >= capacity) continue;
        uint64_t page = static_cast<uint64_t>(slot) / static_cast<uint64_t>(pageSize);
        uint64_t off = static_cast<uint64_t>(slot) % static_cast<uint64_t>(pageSize);
        uint64_t dstOff = page * cacheStride0 + off * cacheStride1;
        uint64_t srcOff = static_cast<uint64_t>(r) * rowWidth;
        for (uint32_t w = 0; w < rowWidth; ++w) {
            cacheGm.SetValue(dstOff + w, rowsGm.GetValue(srcOff + w));
        }
        AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(
            cacheGm[dstOff]);
        if (rowWidth > 1) {
            AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(
                cacheGm[dstOff + rowWidth - 1]);
        }
    }
}

// ---------------------------------------------------------------------------
// C ABI Host Launch Wrappers
// ---------------------------------------------------------------------------
extern "C" int launch_qsa_rmsnorm_rope_strided_fp16(
    void* stream,
    void* x,
    void* weight,
    void* cos_sin,
    void* positions,
    void* out,
    uint32_t rows,
    uint32_t heads,
    uint32_t head_dim,
    uint32_t rope_dim,
    uint32_t max_pos,
    float eps,
    uint32_t is_mrope,
    uint32_t sec1_limit,
    uint32_t sec2_limit,
    uint32_t x_row_stride) {
    if (rows == 0 || heads == 0 || head_dim == 0) return 0;
    if (head_dim < 16 || head_dim > 512 || (head_dim % 16) != 0) return -1;
    if (rope_dim < 32 || rope_dim > head_dim || (rope_dim % 32) != 0 || max_pos == 0) return -1;
    if (x_row_stride != 0U && ((x_row_stride % 16U) != 0U || x_row_stride < heads * head_dim)) return -1;
    uint32_t totalTasks = rows * heads;
    uint32_t blockDim = totalTasks < MAX_310P_CORES ? totalTasks : MAX_310P_CORES;
    float invHeadDim = 1.0f / static_cast<float>(head_dim);
    qsa_rmsnorm_rope_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x),
        reinterpret_cast<uint8_t*>(weight),
        reinterpret_cast<uint8_t*>(cos_sin),
        reinterpret_cast<uint8_t*>(positions),
        reinterpret_cast<uint8_t*>(out),
        rows, heads, head_dim, rope_dim, max_pos,
        invHeadDim, eps, is_mrope, sec1_limit, sec2_limit, x_row_stride);
    return 0;
}

extern "C" int launch_qsa_rmsnorm_rope_fp16(
    void* stream,
    void* x,
    void* weight,
    void* cos_sin,
    void* positions,
    void* out,
    uint32_t rows,
    uint32_t heads,
    uint32_t head_dim,
    uint32_t rope_dim,
    uint32_t max_pos,
    float eps,
    uint32_t is_mrope,
    uint32_t sec1_limit,
    uint32_t sec2_limit) {
    return launch_qsa_rmsnorm_rope_strided_fp16(
        stream, x, weight, cos_sin, positions, out,
        rows, heads, head_dim, rope_dim, max_pos,
        eps, is_mrope, sec1_limit, sec2_limit, 0U);
}

extern "C" int launch_qsa_split_qkv_rmsnorm_rope_strided_fp16(
    void* stream,
    void* qkv,
    void* q_weight,
    void* k_weight,
    void* cos_sin,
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
    uint32_t is_mrope,
    uint32_t sec1_limit,
    uint32_t sec2_limit,
    uint32_t qkv_row_stride) {
    if (rows == 0 || head_dim == 0) return 0;
    if (num_q_heads == 0 || num_kv_heads == 0) return -1;
    if (head_dim < 16 || head_dim > 512 || (head_dim % 16) != 0) return -1;
    if (rope_dim < 32 || rope_dim > head_dim || (rope_dim % 32) != 0 || max_pos == 0) return -1;
    uint32_t minWidth = (2U * num_q_heads + 2U * num_kv_heads) * head_dim;
    if (qkv_row_stride != 0U && ((qkv_row_stride % 16U) != 0U || qkv_row_stride < minWidth)) return -1;
    uint32_t totalTasks = rows * (num_q_heads + num_kv_heads);
    uint32_t blockDim = totalTasks < MAX_310P_CORES ? totalTasks : MAX_310P_CORES;
    float invHeadDim = 1.0f / static_cast<float>(head_dim);
    qsa_split_qkv_rmsnorm_rope_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(qkv),
        reinterpret_cast<uint8_t*>(q_weight),
        reinterpret_cast<uint8_t*>(k_weight),
        reinterpret_cast<uint8_t*>(cos_sin),
        reinterpret_cast<uint8_t*>(positions),
        reinterpret_cast<uint8_t*>(q_out),
        reinterpret_cast<uint8_t*>(k_out),
        reinterpret_cast<uint8_t*>(v_out),
        reinterpret_cast<uint8_t*>(gate_out),
        rows, num_q_heads, num_kv_heads, head_dim, rope_dim, max_pos,
        invHeadDim, q_eps, k_eps, is_mrope, sec1_limit, sec2_limit, qkv_row_stride);
    return 0;
}

extern "C" int launch_qsa_split_qkv_rmsnorm_rope_fp16(
    void* stream,
    void* qkv,
    void* q_weight,
    void* k_weight,
    void* cos_sin,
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
    uint32_t is_mrope,
    uint32_t sec1_limit,
    uint32_t sec2_limit) {
    return launch_qsa_split_qkv_rmsnorm_rope_strided_fp16(
        stream, qkv, q_weight, k_weight, cos_sin, positions,
        q_out, k_out, v_out, gate_out,
        rows, num_q_heads, num_kv_heads, head_dim, rope_dim, max_pos,
        q_eps, k_eps, is_mrope, sec1_limit, sec2_limit, 0U);
}

extern "C" int launch_qsa_compress_groups_fp16(
    void* stream,
    void* raw_keys,
    void* raw_positions,
    void* ring_cache,
    void* ring_bt,
    void* token_to_req,
    void* query_start_loc,
    void* logical_positions,
    void* comp_slots,
    void* rope_cache,
    void* norm_weight,
    void* rotary_cache,
    void* comp_cache,
    void* pooled_out,
    void* first_pos_out,
    uint32_t rows,
    uint32_t num_reqs,
    uint32_t head_dim,
    uint32_t compress_ratio,
    uint32_t num_ring_blocks,
    uint32_t ring_size,
    uint64_t ring_stride0,
    uint64_t ring_stride1,
    uint32_t ring_bt_stride0,
    uint32_t has_rope_cache,
    uint64_t rope_stride0,
    uint64_t rope_stride1,
    uint32_t fuse_norm_store,
    uint32_t comp_num_pages,
    uint32_t comp_page_size,
    uint64_t comp_stride0,
    uint64_t comp_stride1,
    uint32_t rope_dim,
    uint32_t max_pos,
    float eps,
    uint32_t sec1_limit,
    uint32_t sec2_limit) {
    if (rows == 0 || head_dim == 0 || compress_ratio == 0) return 0;
    if (head_dim < 16 || head_dim > 256 || (head_dim % 16) != 0) return -1;
    if (ring_size < compress_ratio || num_ring_blocks == 0) return -1;
    if (fuse_norm_store && (rope_dim < 32 || rope_dim > head_dim || (rope_dim % 32) != 0 || max_pos == 0 || comp_page_size == 0)) {
        return -1;
    }
    // When fuse_norm_store == 0, first_pos_out rows are 24B (3*int64) and share 64B cache lines;
    // run on 1 core to avoid inter-core DCache false sharing. When fuse_norm_store == 1,
    // first_pos stays in registers and compressed_cache writes are 256B aligned -> full 8 cores!
    uint32_t blockDim = fuse_norm_store ? (rows < MAX_310P_CORES ? rows : MAX_310P_CORES) : 1;
    float invCompressRatio = 1.0f / static_cast<float>(compress_ratio);
    float invHeadDim = 1.0f / static_cast<float>(head_dim);
    qsa_compress_groups_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(raw_keys),
        reinterpret_cast<uint8_t*>(raw_positions),
        reinterpret_cast<uint8_t*>(ring_cache),
        reinterpret_cast<uint8_t*>(ring_bt),
        reinterpret_cast<uint8_t*>(token_to_req),
        reinterpret_cast<uint8_t*>(query_start_loc),
        reinterpret_cast<uint8_t*>(logical_positions),
        reinterpret_cast<uint8_t*>(comp_slots),
        reinterpret_cast<uint8_t*>(rope_cache),
        reinterpret_cast<uint8_t*>(norm_weight),
        reinterpret_cast<uint8_t*>(rotary_cache),
        reinterpret_cast<uint8_t*>(comp_cache),
        reinterpret_cast<uint8_t*>(pooled_out),
        reinterpret_cast<uint8_t*>(first_pos_out),
        rows, num_reqs, head_dim, compress_ratio,
        num_ring_blocks, ring_size, ring_stride0, ring_stride1, ring_bt_stride0,
        has_rope_cache, rope_stride0, rope_stride1,
        fuse_norm_store, comp_num_pages, comp_page_size, comp_stride0, comp_stride1,
        rope_dim, max_pos, invCompressRatio, invHeadDim, eps, sec1_limit, sec2_limit);
    return 0;
}

extern "C" int launch_qsa_store_cache_rows_fp16(
    void* stream,
    void* cache,
    void* slots,
    void* rows_data,
    uint32_t num_updates,
    uint32_t num_pages,
    uint32_t page_size,
    uint32_t row_width,
    uint64_t cache_stride0,
    uint64_t cache_stride1) {
    if (num_updates == 0 || row_width == 0) return 0;
    if (row_width < 16 || (row_width % 16) != 0 || page_size == 0 || num_pages == 0) return -1;
    uint32_t blockDim = num_updates < MAX_310P_CORES ? num_updates : MAX_310P_CORES;
    qsa_store_cache_rows_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(cache),
        reinterpret_cast<uint8_t*>(slots),
        reinterpret_cast<uint8_t*>(rows_data),
        num_updates, num_pages, page_size, row_width,
        cache_stride0, cache_stride1);
    return 0;
}

extern "C" int launch_qsa_store_kv_fp16(
    void* stream,
    void* k_cache,
    void* v_cache,
    void* slots,
    void* k_rows,
    void* v_rows,
    uint32_t num_updates,
    uint32_t num_pages,
    uint32_t page_size,
    uint32_t row_width,
    uint64_t k_stride0,
    uint64_t k_stride1,
    uint64_t v_stride0,
    uint64_t v_stride1) {
    if (num_updates == 0 || row_width == 0) return 0;
    if (row_width < 16 || (row_width % 16) != 0 || page_size == 0 || num_pages == 0) return -1;
    uint32_t totalTasks = num_updates * 2;
    uint32_t blockDim = totalTasks < MAX_310P_CORES ? totalTasks : MAX_310P_CORES;
    qsa_store_kv_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(k_cache),
        reinterpret_cast<uint8_t*>(v_cache),
        reinterpret_cast<uint8_t*>(slots),
        reinterpret_cast<uint8_t*>(k_rows),
        reinterpret_cast<uint8_t*>(v_rows),
        num_updates, num_pages, page_size, row_width,
        k_stride0, k_stride1, v_stride0, v_stride1);
    return 0;
}

extern "C" int launch_qsa_store_int64_rows(
    void* stream,
    void* cache,
    void* slots,
    void* rows_data,
    uint32_t num_updates,
    uint32_t num_pages,
    uint32_t page_size,
    uint32_t row_width,
    uint64_t cache_stride0,
    uint64_t cache_stride1) {
    if (num_updates == 0 || row_width == 0) return 0;
    qsa_store_int64_rows_kernel<<<1, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(cache),
        reinterpret_cast<uint8_t*>(slots),
        reinterpret_cast<uint8_t*>(rows_data),
        num_updates, num_pages, page_size, row_width,
        cache_stride0, cache_stride1);
    return 0;
}

// ===========================================================================
// Kernel 4: Fused Paged MQA Compressed-Block Indexer Selection + Packing
//   - On-device dynamic early-exit when vis_blocks <= 512 (zero K reads!)
//   - Only scans [0, max_vis) instead of static 8,192 padding!
//   - MTP shared-request K-load: loads each 32-block K tile ONCE and scores
//     all rows sharing the same request (up to 4 rows in UB simultaneously)!
//   - Hardware RpSort16 + MrgSort4 FP32 streaming Top-512 in UB!
//   - Packs [512 block IDs | 3 tail tokens | -1 padding] directly into out!
// ===========================================================================
namespace {

constexpr uint32_t IDX_BLOCK_TOPK = 512;
constexpr uint32_t IDX_TILE_B = 32;
constexpr uint32_t IDX_HEAD_DIM = 128;
constexpr uint32_t IDX_PROP_STRIDE = 8;  // 8 floats per proposal (32B)
constexpr uint32_t IDX_MAX_SHARED_ROWS = 4;
constexpr float IDX_NEG_INF = -1e30f;

__aicore__ inline int32_t ComputeVisibleBlocks(
    int64_t qPos, int32_t seqLen, uint32_t compressRatio, uint32_t maxTotalBlocks) {
    if (qPos < 0 || seqLen <= 0) return 0;
    int64_t b1 = (qPos + 1) / static_cast<int64_t>(compressRatio);
    int64_t b2 = static_cast<int64_t>(seqLen) / static_cast<int64_t>(compressRatio);
    int64_t vb = b1 < b2 ? b1 : b2;
    if (vb < 0) vb = 0;
    if (vb > static_cast<int64_t>(maxTotalBlocks)) vb = static_cast<int64_t>(maxTotalBlocks);
    return static_cast<int32_t>(vb);
}

__aicore__ inline void ComputeTailTokens(
    int64_t qPos, int32_t seqLen, uint32_t compressRatio, int32_t (&tails)[3]) {
    tails[0] = -1;
    tails[1] = -1;
    tails[2] = -1;
    if (qPos < 0 || seqLen <= 0) return;
    int64_t cr = static_cast<int64_t>(compressRatio);
    int64_t tailStart = ((qPos + 1) / cr) * cr;
    int64_t tailCount = (qPos + 1) - tailStart;
    int64_t tailWidth = cr - 1;
    if (tailCount < 0) tailCount = 0;
    if (tailCount > tailWidth) tailCount = tailWidth;
    int64_t rem = static_cast<int64_t>(seqLen) - tailStart;
    int64_t validTail = tailCount < rem ? tailCount : rem;
    if (validTail < 0) validTail = 0;
    for (int64_t t = 0; t < validTail && t < 3; ++t) {
        tails[t] = static_cast<int32_t>(tailStart + t);
    }
}

// Score 32 compressed keys K_f32 [32, 128] against 1 query head qHead [128] in FP32,
// applying ReLU and accumulating into logits32 [32].
__aicore__ inline void AccumulateHeadScore32F32(
    AscendC::LocalTensor<float>& logits32,
    const AscendC::LocalTensor<float>& kF32,
    const AscendC::LocalTensor<float>& qHead,
    AscendC::LocalTensor<float>& prodLo,
    AscendC::LocalTensor<float>& prodHi,
    AscendC::LocalTensor<float>& dot32) {
    AscendC::BinaryRepeatParams mulParams(1, 1, 1, 8, 16, 0);
    AscendC::Mul(prodLo, kF32[0], qHead[0], 64, IDX_TILE_B, mulParams);
    AscendC::Mul(prodHi, kF32[64], qHead[64], 64, IDX_TILE_B, mulParams);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(prodLo, prodLo, prodHi, IDX_TILE_B * 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceSum(dot32, prodLo, 64, IDX_TILE_B, 1, 1, 8);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Maxs(dot32, dot32, 0.0f, IDX_TILE_B);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(logits32, logits32, dot32, IDX_TILE_B);
    AscendC::PipeBarrier<PIPE_V>();
}

// Sort 512 (score, idxF32) pairs into descending order in propDst [512 * 8].
// propScratch [512 * 8] is used as ping-pong buffer.
__aicore__ inline void Sort512ProposalsF32(
    AscendC::LocalTensor<float>& propDst,
    AscendC::LocalTensor<float>& propScratch,
    AscendC::LocalTensor<float>& scores512,
    AscendC::LocalTensor<float>& idxF32) {
    // 1. Pack scores into mode 4 and float-encoded indices into mode 5
    AscendC::ProposalConcat(propScratch, scores512, 32, 4);
    AscendC::ProposalConcat(propScratch, idxF32, 32, 5);
    AscendC::PipeBarrier<PIPE_V>();

    // 2. Hardware bitonic sort of 32 runs of 16 proposals -> propDst
    AscendC::RpSort16(propDst, propScratch, 32);
    AscendC::PipeBarrier<PIPE_V>();

    // 3. Pass 1: 32x16 -> 8x64 (propDst -> propScratch)
    {
        AscendC::MrgSortSrcList<float> sList(
            propDst[0], propDst[16 * IDX_PROP_STRIDE],
            propDst[32 * IDX_PROP_STRIDE], propDst[48 * IDX_PROP_STRIDE]);
        uint16_t lens[4] = {16, 16, 16, 16};
        AscendC::MrgSort4(propScratch, sList, AscendC::MrgSort4Info(lens, false, 0b1111, 8));
        AscendC::PipeBarrier<PIPE_V>();
    }
    // 4. Pass 2: 8x64 -> 2x256 (propScratch -> propDst)
    {
        AscendC::MrgSortSrcList<float> sList(
            propScratch[0], propScratch[64 * IDX_PROP_STRIDE],
            propScratch[128 * IDX_PROP_STRIDE], propScratch[192 * IDX_PROP_STRIDE]);
        uint16_t lens[4] = {64, 64, 64, 64};
        AscendC::MrgSort4(propDst, sList, AscendC::MrgSort4Info(lens, false, 0b1111, 2));
        AscendC::PipeBarrier<PIPE_V>();
    }
    // 5. Pass 3: 2x256 -> 1x512 (propDst -> propScratch), then copy to propDst
    {
        AscendC::MrgSortSrcList<float> sList(
            propDst[0], propDst[256 * IDX_PROP_STRIDE], propDst[0], propDst[0]);
        uint16_t lens[4] = {256, 256, 0, 0};
        AscendC::MrgSort4(propScratch, sList, AscendC::MrgSort4Info(lens, false, 0b0011, 1));
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::DataCopy(propDst, propScratch, IDX_BLOCK_TOPK * IDX_PROP_STRIDE);
    AscendC::PipeBarrier<PIPE_V>();
}

// Merge two sorted 512-proposal lists (accTop and cand512) -> keep top 512 in accTop.
// mergeTmp must have space for 1024 * 8 floats (32 KB).
__aicore__ inline void MergeTop512F32(
    AscendC::LocalTensor<float>& accTop,
    AscendC::LocalTensor<float>& cand512,
    AscendC::LocalTensor<float>& mergeTmp) {
    AscendC::MrgSortSrcList<float> sList(accTop[0], cand512[0], accTop[0], accTop[0]);
    uint16_t lens[4] = {IDX_BLOCK_TOPK, IDX_BLOCK_TOPK, 0, 0};
    AscendC::MrgSort4(mergeTmp, sList, AscendC::MrgSort4Info(lens, false, 0b0011, 1));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::DataCopy(accTop, mergeTmp, IDX_BLOCK_TOPK * IDX_PROP_STRIDE);
    AscendC::PipeBarrier<PIPE_V>();
}

// Write one complete packed output row [512 block IDs | 3 tails | -1 padding up to outputWidth]
// from UB buf row520 (length >= 520) safely to outGm[row * outputWidth] with ZERO multi-core
// cache-line false sharing even when outputWidth (e.g. 2051) is not a multiple of 16!
//
// Partitioning invariant (64B = 16 int32s per cache line):
//   - Core owning row r owns [clStart, clEnd) where:
//       clStart = (rowBase / 16) * 16  (always 64B-aligned!)
//       clEnd   = (row + 1 < totalRows) ? ((rowEnd / 16) * 16) : rowEnd
//   - Elements in [clStart, rowBase) are the trailing -1 padding of row (r - 1) (>= 515).
//   - Therefore every 64B cache line has AT MOST ONE writer core and MTE3 DataCopy is 32B-aligned!
__aicore__ inline void WritePackedIndexerRow(
    AscendC::GlobalTensor<int32_t>& outGm,
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1>& outRowQ,
    AscendC::LocalTensor<int32_t>& row520,
    uint32_t row,
    uint32_t totalRows,
    uint32_t outputWidth) {
    uint64_t rowBase = static_cast<uint64_t>(row) * outputWidth;
    uint64_t rowEnd = rowBase + outputWidth;
    uint64_t clStart = (rowBase / 16) * 16;
    uint64_t clEnd = (row + 1 < totalRows) ? ((rowEnd / 16) * 16) : rowEnd;
    uint32_t padBefore = static_cast<uint32_t>(rowBase - clStart);  // in [0, 15]
    uint32_t packedCopyLen = 536;  // >= 15 + 515 = 530, multiple of 8 (32B aligned)

    // Ensure row520 scalar writes are visible if any, or V->S before reading row520
    if (clEnd - clStart >= packedCopyLen) {
        AscendC::LocalTensor<int32_t> oL = outRowQ.AllocTensor<int32_t>();
        if (padBefore == 0) {
            AscendC::DataCopy(oL, row520, 520);
            AscendC::Duplicate<int32_t>(oL[520], -1, packedCopyLen - 520);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            for (uint32_t i = 0; i < padBefore; ++i) oL.SetValue(i, -1);
            for (uint32_t i = 0; i < 515; ++i) oL.SetValue(padBefore + i, row520.GetValue(i));
            for (uint32_t i = padBefore + 515; i < packedCopyLen; ++i) oL.SetValue(i, -1);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        }
        outRowQ.EnQue(oL);
        oL = outRowQ.DeQue<int32_t>();
        AscendC::DataCopy(outGm[clStart], oL, packedCopyLen);
        outRowQ.FreeTensor(oL);

        // Fill remaining [clStart + packedCopyLen .. clEnd) with -1 using 32B-aligned DataCopy.
        // Stop at 64B boundary (multiple of 16 int32s) so MTE3 never shares a 64B cache line
        // with the final row's scalar tail writes!
        uint64_t cur = clStart + packedCopyLen;
        uint64_t alignedEnd = (clEnd / 16) * 16;
        if (cur < alignedEnd) {
            AscendC::LocalTensor<int32_t> negL = outRowQ.AllocTensor<int32_t>();
            AscendC::Duplicate<int32_t>(negL, -1, packedCopyLen);
            outRowQ.EnQue(negL);
            negL = outRowQ.DeQue<int32_t>();
            while (cur + packedCopyLen <= alignedEnd) {
                AscendC::DataCopy(outGm[cur], negL, packedCopyLen);
                cur += packedCopyLen;
            }
            if (cur < alignedEnd) {
                AscendC::DataCopy(outGm[cur], negL, static_cast<uint32_t>(alignedEnd - cur));
            }
            outRowQ.FreeTensor(negL);
        }
        // Only the very last row can have alignedEnd < clEnd (at most 15 int32s in its own 64B line)
        if (alignedEnd < clEnd) {
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint64_t p = alignedEnd; p < clEnd; ++p) {
                outGm.SetValue(p, -1);
            }
            AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(outGm[alignedEnd]);
        }
    } else {
        // Short outputWidth (< 536, e.g., packed_width == 515 directly)
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        for (uint64_t p = clStart; p < clEnd; ++p) {
            int32_t v = -1;
            if (p >= rowBase && p < rowBase + 515) {
                v = row520.GetValue(static_cast<uint32_t>(p - rowBase));
            }
            outGm.SetValue(p, v);
        }
        for (uint64_t p = clStart; p < clEnd; p += 16) {
            AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(outGm[p]);
        }
        if (clEnd > clStart) {
            AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(outGm[clEnd - 1]);
        }
    }
}

// Helper: check if all rows <= 4 share a single valid request (for 8-core split-M + shared K!)
__aicore__ inline bool CheckSingleReqShared(
    const AscendC::GlobalTensor<int32_t>& t2rGm,
    const AscendC::GlobalTensor<int64_t>& logPosGm,
    const AscendC::GlobalTensor<int32_t>& seqLensGm,
    uint32_t rows,
    uint32_t numReqs,
    uint32_t compressRatio,
    uint32_t maxTotalBlocks,
    int32_t& sharedReqOut,
    int32_t& maxVisOut) {
    sharedReqOut = -1;
    maxVisOut = 0;
    if (rows == 0 || rows > IDX_MAX_SHARED_ROWS) return false;
    for (uint32_t r = 0; r < rows; ++r) {
        int32_t req = t2rGm.GetValue(r);
        if (req < 0 || static_cast<uint32_t>(req) >= numReqs) continue;
        int64_t qPos = logPosGm.GetValue(r);
        int32_t seqLen = seqLensGm.GetValue(req);
        int32_t vis = ComputeVisibleBlocks(qPos, seqLen, compressRatio, maxTotalBlocks);
        if (vis > maxVisOut) maxVisOut = vis;
        if (sharedReqOut == -1) {
            sharedReqOut = req;
        } else if (sharedReqOut != req) {
            return false;
        }
    }
    return sharedReqOut >= 0;
}

constexpr uint32_t IDX_MAX_DECODE_ROWS = 32;

struct IdxGroupedPlan {
    int32_t groupReq[IDX_MAX_DECODE_ROWS];
    uint8_t groupCnt[IDX_MAX_DECODE_ROWS];
    uint8_t groupRows[IDX_MAX_DECODE_ROWS][IDX_MAX_SHARED_ROWS];
    uint8_t groupActiveSlot[IDX_MAX_DECODE_ROWS][IDX_MAX_SHARED_ROWS];
    int32_t groupMaxVis[IDX_MAX_DECODE_ROWS];
    uint8_t fastRows[IDX_MAX_DECODE_ROWS];
    uint8_t activeRows[IDX_MAX_DECODE_ROWS];
    uint32_t numGroups;
    uint32_t numFast;
    uint32_t numActive;
    uint32_t splitsPerGroup;
};

__aicore__ inline void BuildGroupedIndexerPlan(
    const AscendC::GlobalTensor<int32_t>& t2rGm,
    const AscendC::GlobalTensor<int64_t>& logPosGm,
    const AscendC::GlobalTensor<int32_t>& seqLensGm,
    uint32_t rows,
    uint32_t numReqs,
    uint32_t compressRatio,
    uint32_t maxTotalBlocks,
    uint32_t skipTopkWhenAllVisible,
    IdxGroupedPlan& plan) {
    plan.numGroups = 0;
    plan.numFast = 0;
    plan.numActive = 0;
    plan.splitsPerGroup = 0;
    uint32_t cappedRows = rows <= IDX_MAX_DECODE_ROWS ? rows : IDX_MAX_DECODE_ROWS;
    for (uint32_t r = 0; r < cappedRows; ++r) {
        int32_t req = t2rGm.GetValue(r);
        bool validReq = (req >= 0) && (static_cast<uint32_t>(req) < numReqs);
        int32_t seqLen = validReq ? seqLensGm.GetValue(req) : 0;
        int64_t qPos = logPosGm.GetValue(r);
        int32_t vis = validReq ? ComputeVisibleBlocks(qPos, seqLen, compressRatio, maxTotalBlocks) : 0;
        if (!validReq || vis <= 0 || (skipTopkWhenAllVisible != 0U && vis <= static_cast<int32_t>(IDX_BLOCK_TOPK))) {
            plan.fastRows[plan.numFast++] = static_cast<uint8_t>(r);
            continue;
        }
        uint32_t found = plan.numGroups;
        for (uint32_t g = 0; g < plan.numGroups; ++g) {
            if (plan.groupReq[g] == req && plan.groupCnt[g] < IDX_MAX_SHARED_ROWS) {
                found = g;
                break;
            }
        }
        if (found == plan.numGroups) {
            plan.groupReq[found] = req;
            plan.groupCnt[found] = 0;
            plan.groupMaxVis[found] = 0;
            plan.numGroups++;
        }
        uint8_t lr = plan.groupCnt[found]++;
        plan.groupRows[found][lr] = static_cast<uint8_t>(r);
        plan.groupActiveSlot[found][lr] = static_cast<uint8_t>(plan.numActive);
        plan.activeRows[plan.numActive++] = static_cast<uint8_t>(r);
        if (vis > plan.groupMaxVis[found]) {
            plan.groupMaxVis[found] = vis;
        }
    }
    if (plan.numGroups == 0) {
        plan.splitsPerGroup = 0;
    } else if (plan.numGroups == 1) {
        plan.splitsPerGroup = 8;
    } else if (plan.numGroups == 2) {
        plan.splitsPerGroup = 4;
    } else if (plan.numGroups <= 4) {
        plan.splitsPerGroup = 2;
    } else {
        plan.splitsPerGroup = 1;
    }
}

}  // namespace

// Stage 1: Score + Local Top-512
//   - enableGroupedK=1 (default, #23602): Generalized multi-req grouped MTP shared K-load!
//     Groups up to 4 rows sharing the same req_id (e.g. B=4 MTP K=4 -> 4 groups x 2 cores = 8 cores),
//     reading compressed K pages ONCE per group (4x less HBM reads!) while saturating all 8 AI Cores.
//   - enableGroupedK=0 (legacy A/B fallback): single-req split-M for rows<=4, per-row otherwise.
extern "C" __global__ __aicore__ void qsa_indexer_select_stage1_fp16_kernel(
    __gm__ uint8_t* queryPtr,
    __gm__ uint8_t* compCachePtr,
    __gm__ uint8_t* blockTablePtr,
    __gm__ uint8_t* tokenToReqPtr,
    __gm__ uint8_t* logicalPosPtr,
    __gm__ uint8_t* seqLensPtr,
    __gm__ uint8_t* outPtr,
    __gm__ uint8_t* wsPropsPtr,  // [32, 512, 8] float (4 * 8 slots = 512 KB)
    uint32_t rows,
    uint32_t numReqs,
    uint32_t numHeads,
    uint32_t numPages,
    uint32_t pageSize,
    uint32_t maxPages,
    uint64_t ckStride0,
    uint64_t ckStride1,
    uint32_t btStride0,
    uint32_t compressRatio,
    uint32_t outputWidth,
    uint32_t skipTopkWhenAllVisible,
    uint32_t enableGroupedK) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint32_t maxTotalBlocks = maxPages * pageSize;

    AscendC::GlobalTensor<half> qGm;
    AscendC::GlobalTensor<half> ckGm;
    AscendC::GlobalTensor<int32_t> btGm;
    AscendC::GlobalTensor<int32_t> t2rGm;
    AscendC::GlobalTensor<int64_t> logPosGm;
    AscendC::GlobalTensor<int32_t> seqLensGm;
    AscendC::GlobalTensor<int32_t> outGm;
    AscendC::GlobalTensor<float> wsGm;

    qGm.SetGlobalBuffer((__gm__ half*)queryPtr, static_cast<uint64_t>(rows) * numHeads * IDX_HEAD_DIM);
    ckGm.SetGlobalBuffer((__gm__ half*)compCachePtr, static_cast<uint64_t>(numPages) * ckStride0);
    btGm.SetGlobalBuffer((__gm__ int32_t*)blockTablePtr, static_cast<uint64_t>(numReqs) * btStride0);
    t2rGm.SetGlobalBuffer((__gm__ int32_t*)tokenToReqPtr, rows);
    logPosGm.SetGlobalBuffer((__gm__ int64_t*)logicalPosPtr, rows);
    seqLensGm.SetGlobalBuffer((__gm__ int32_t*)seqLensPtr, numReqs);
    outGm.SetGlobalBuffer((__gm__ int32_t*)outPtr, static_cast<uint64_t>(rows) * outputWidth);
    wsGm.SetGlobalBuffer((__gm__ float*)wsPropsPtr,
                         static_cast<uint64_t>(IDX_MAX_SHARED_ROWS) * MAX_310P_CORES * IDX_BLOCK_TOPK * IDX_PROP_STRIDE);

    // -----------------------------------------------------------------------
    // GENERALIZED GROUPED SHARED-K PATH (#23602) for rows <= 32
    // -----------------------------------------------------------------------
    if (enableGroupedK != 0U && rows <= IDX_MAX_DECODE_ROWS) {
        IdxGroupedPlan plan;
        BuildGroupedIndexerPlan(
            t2rGm, logPosGm, seqLensGm, rows, numReqs, compressRatio, maxTotalBlocks, skipTopkWhenAllVisible, plan);

        // Fast-only path: all rows fit inside <= 512 blocks or are invalid -> tiny UB, zero K-load!
        if (plan.numGroups == 0) {
            if (blockIdx >= plan.numFast) return;
            AscendC::TPipe pipe;
            AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outRowQ;
            AscendC::TBuf<AscendC::TPosition::VECCALC> row520Buf;
            pipe.InitBuffer(outRowQ, 1, 536 * sizeof(int32_t));
            pipe.InitBuffer(row520Buf, 520 * sizeof(int32_t));
            AscendC::LocalTensor<int32_t> row520 = row520Buf.Get<int32_t>();

            for (uint32_t fi = blockIdx; fi < plan.numFast; fi += blockNum) {
                uint32_t r = plan.fastRows[fi];
                int32_t req = t2rGm.GetValue(r);
                bool validReq = (req >= 0) && (static_cast<uint32_t>(req) < numReqs);
                int32_t seqLen = validReq ? seqLensGm.GetValue(req) : 0;
                int64_t qPos = logPosGm.GetValue(r);
                int32_t vis = validReq ? ComputeVisibleBlocks(qPos, seqLen, compressRatio, maxTotalBlocks) : 0;
                int32_t tails[3];
                if (validReq) {
                    ComputeTailTokens(qPos, seqLen, compressRatio, tails);
                } else {
                    tails[0] = tails[1] = tails[2] = -1;
                }
                for (int32_t i = 0; i < 512; ++i) row520.SetValue(i, i < vis ? i : -1);
                row520.SetValue(512, tails[0]);
                row520.SetValue(513, tails[1]);
                row520.SetValue(514, tails[2]);
                for (int32_t i = 515; i < 520; ++i) row520.SetValue(i, -1);
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                WritePackedIndexerRow(outGm, outRowQ, row520, r, rows, outputWidth);
            }
            return;
        }

        // Cube FP16 Mmad grouped shared-K path when numHeads == 4 (Qwen4 index_n_heads=4, D=128):
        // Packs up to 4 MTP rows x 4 heads = 16 Q vectors into L0A ONCE per (group, split),
        // then computes Q[16, 128] @ K[32, 128]^T -> [16, 32] FP32 in ONE Cube Mmad per 32-key page!
        if (numHeads == 4U) {
            AscendC::TPipe pipe;
            AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQQ;
            AscendC::TQue<AscendC::QuePosition::VECIN, 2> inKQ;
            AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outWsQ;
            AscendC::TBuf<AscendC::TPosition::VECCALC> qPadUbBuf;
            AscendC::TBuf<AscendC::TPosition::A1> qA1Buf;
            AscendC::TBuf<AscendC::TPosition::B1> kB1Buf;
            AscendC::TBuf<AscendC::TPosition::A2> qA2Buf;
            AscendC::TBuf<AscendC::TPosition::B2> kB2Buf;
            AscendC::TBuf<AscendC::TPosition::CO1> sCo1Buf;
            AscendC::TBuf<AscendC::TPosition::CO2> sCo2Buf;
            AscendC::TBuf<AscendC::TPosition::VECCALC> tmp32Buf;
            AscendC::TBuf<AscendC::TPosition::VECCALC> scoresBuf;
            AscendC::TBuf<AscendC::TPosition::VECCALC> idxF32Buf;
            AscendC::TBuf<AscendC::TPosition::VECCALC> propDstBuf;
            AscendC::TBuf<AscendC::TPosition::VECCALC> propTmpBuf;
            AscendC::TBuf<AscendC::TPosition::VECCALC> mergeTmpBuf;
            AscendC::TBuf<AscendC::TPosition::VECCALC> topAccBuf;

            constexpr uint32_t Q_ELEMS_4H = 4U * IDX_HEAD_DIM;  // 512 halfs
            pipe.InitBuffer(inQQ, 1, Q_ELEMS_4H * sizeof(half));
            pipe.InitBuffer(inKQ, 2, IDX_TILE_B * IDX_HEAD_DIM * sizeof(half));  // double-buffered 2x8KB
            pipe.InitBuffer(outWsQ, 1, IDX_BLOCK_TOPK * IDX_PROP_STRIDE * sizeof(float));

            pipe.InitBuffer(qPadUbBuf, 16U * IDX_HEAD_DIM * sizeof(half));
            pipe.InitBuffer(qA1Buf, 16U * IDX_HEAD_DIM * sizeof(half));
            pipe.InitBuffer(kB1Buf, IDX_TILE_B * IDX_HEAD_DIM * sizeof(half));
            pipe.InitBuffer(qA2Buf, 16U * IDX_HEAD_DIM * sizeof(half));
            pipe.InitBuffer(kB2Buf, IDX_TILE_B * IDX_HEAD_DIM * sizeof(half));
            pipe.InitBuffer(sCo1Buf, 16U * IDX_TILE_B * sizeof(float));
            pipe.InitBuffer(sCo2Buf, 16U * IDX_TILE_B * sizeof(float));
            pipe.InitBuffer(tmp32Buf, IDX_TILE_B * sizeof(float));
            pipe.InitBuffer(scoresBuf, IDX_MAX_SHARED_ROWS * IDX_BLOCK_TOPK * sizeof(float));
            pipe.InitBuffer(idxF32Buf, IDX_BLOCK_TOPK * sizeof(float));
            pipe.InitBuffer(propDstBuf, IDX_BLOCK_TOPK * IDX_PROP_STRIDE * sizeof(float));
            pipe.InitBuffer(propTmpBuf, IDX_BLOCK_TOPK * IDX_PROP_STRIDE * sizeof(float));
            pipe.InitBuffer(mergeTmpBuf, 2 * IDX_BLOCK_TOPK * IDX_PROP_STRIDE * sizeof(float));
            pipe.InitBuffer(topAccBuf, IDX_MAX_SHARED_ROWS * IDX_BLOCK_TOPK * IDX_PROP_STRIDE * sizeof(float));

            AscendC::LocalTensor<half> qPadUb = qPadUbBuf.Get<half>();
            AscendC::LocalTensor<half> qA1 = qA1Buf.Get<half>();
            AscendC::LocalTensor<half> kB1 = kB1Buf.Get<half>();
            AscendC::LocalTensor<half> qA2 = qA2Buf.Get<half>();
            AscendC::LocalTensor<half> kB2 = kB2Buf.Get<half>();
            AscendC::LocalTensor<float> sCo1 = sCo1Buf.Get<float>();
            AscendC::LocalTensor<float> sCo2 = sCo2Buf.Get<float>();
            AscendC::LocalTensor<float> tmp32 = tmp32Buf.Get<float>();
            AscendC::LocalTensor<float> scoresAll = scoresBuf.Get<float>();
            AscendC::LocalTensor<float> idxF32 = idxF32Buf.Get<float>();
            AscendC::LocalTensor<float> propDst = propDstBuf.Get<float>();
            AscendC::LocalTensor<float> propTmp = propTmpBuf.Get<float>();
            AscendC::LocalTensor<float> mergeTmp = mergeTmpBuf.Get<float>();
            AscendC::LocalTensor<float> topAccAll = topAccBuf.Get<float>();

            // 1. Write any fast/invalid rows directly in Stage 1
            if (plan.numFast > 0) {
                AscendC::LocalTensor<int32_t> row520 = propTmp.ReinterpretCast<int32_t>();
                for (uint32_t fi = blockIdx; fi < plan.numFast; fi += blockNum) {
                    uint32_t r = plan.fastRows[fi];
                    int32_t req = t2rGm.GetValue(r);
                    bool validReq = (req >= 0) && (static_cast<uint32_t>(req) < numReqs);
                    int32_t seqLen = validReq ? seqLensGm.GetValue(req) : 0;
                    int64_t qPos = logPosGm.GetValue(r);
                    int32_t vis = validReq ? ComputeVisibleBlocks(qPos, seqLen, compressRatio, maxTotalBlocks) : 0;
                    int32_t tails[3];
                    if (validReq) {
                        ComputeTailTokens(qPos, seqLen, compressRatio, tails);
                    } else {
                        tails[0] = tails[1] = tails[2] = -1;
                    }
                    for (int32_t i = 0; i < 512; ++i) row520.SetValue(i, i < vis ? i : -1);
                    row520.SetValue(512, tails[0]);
                    row520.SetValue(513, tails[1]);
                    row520.SetValue(514, tails[2]);
                    for (int32_t i = 515; i < 520; ++i) row520.SetValue(i, -1);
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                    WritePackedIndexerRow(outGm, outWsQ, row520, r, rows, outputWidth);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }

            // 2. Process all (group, split) tasks with Cube FP16 Mmad + shared K-load!
            uint32_t totalGroupTasks = plan.numGroups * plan.splitsPerGroup;
            AscendC::DataCopyEnhancedParams enhMat;
            enhMat.blockMode = AscendC::BlockMode::BLOCK_MODE_MATRIX;
            AscendC::DataCopyParams nd2nzQ(16, 1, 7, 0);
            AscendC::DataCopyParams nd2nzK(IDX_TILE_B, 1, 7, 0);
            AscendC::LoadData2DParams ldQ(0, 8, 1, 0, 0, false, 0);
            AscendC::LoadData2DParams ldKt(0, 16, 1, 0, 0, false, 0);
            AscendC::MmadParams mmQK(16, IDX_TILE_B, IDX_HEAD_DIM, false, 0, false, false, false);

            for (uint32_t task = blockIdx; task < totalGroupTasks; task += blockNum) {
                uint32_t g = task / plan.splitsPerGroup;
                uint32_t split = task % plan.splitsPerGroup;
                int32_t gReq = plan.groupReq[g];
                uint32_t gCnt = plan.groupCnt[g];
                int32_t gMaxVis = plan.groupMaxVis[g];

                AscendC::Duplicate<half>(qPadUb, static_cast<half>(0.0f), 16U * IDX_HEAD_DIM);
                AscendC::PipeBarrier<PIPE_V>();

                int32_t visLocal[IDX_MAX_SHARED_ROWS];
                int32_t seqLen = seqLensGm.GetValue(gReq);
                for (uint32_t lr = 0; lr < gCnt; ++lr) {
                    uint32_t r = plan.groupRows[g][lr];
                    int64_t qPos = logPosGm.GetValue(r);
                    visLocal[lr] = ComputeVisibleBlocks(qPos, seqLen, compressRatio, maxTotalBlocks);

                    AscendC::LocalTensor<half> qL = inQQ.AllocTensor<half>();
                    AscendC::DataCopy(qL, qGm[static_cast<uint64_t>(r) * Q_ELEMS_4H], Q_ELEMS_4H);
                    inQQ.EnQue(qL);
                    qL = inQQ.DeQue<half>();
                    AscendC::DataCopy(qPadUb[lr * Q_ELEMS_4H], qL, Q_ELEMS_4H);
                    inQQ.FreeTensor(qL);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                for (uint32_t kf = 0; kf < 8U; ++kf) {
                    AscendC::DataCopy(qA1[kf * 256U], qPadUb[kf * 16U], nd2nzQ);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID4);
                AscendC::LoadData(qA2, qA1, ldQ);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID4);

                uint32_t totalTiles = (static_cast<uint32_t>(gMaxVis) + IDX_TILE_B - 1) / IDX_TILE_B;
                uint32_t tilesPerSplit = (totalTiles + plan.splitsPerGroup - 1) / plan.splitsPerGroup;
                uint32_t tileStart = split * tilesPerSplit;
                uint32_t tileEnd = tileStart + tilesPerSplit;
                if (tileEnd > totalTiles) tileEnd = totalTiles;

                bool hasTop[IDX_MAX_SHARED_ROWS];
                for (uint32_t lr = 0; lr < gCnt; ++lr) hasTop[lr] = false;

                uint32_t tCur = tileStart;
                while (tCur < tileEnd) {
                    uint32_t tChunkEnd = tCur + 16;
                    if (tChunkEnd > tileEnd) tChunkEnd = tileEnd;
                    uint32_t nTilesInChunk = tChunkEnd - tCur;

                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);

                    AscendC::Duplicate<float>(scoresAll, IDX_NEG_INF, gCnt * IDX_BLOCK_TOPK);
                    AscendC::PipeBarrier<PIPE_V>();

                    // Pre-resolve physical pages for this chunk (up to 16 tiles) to double-buffer K DMA!
                    uint64_t kOffArr[16];
                    bool validPageArr[16];
                    for (uint32_t ti = 0; ti < nTilesInChunk; ++ti) {
                        uint32_t blkBase = (tCur + ti) * IDX_TILE_B;
                        uint32_t logicalPage = blkBase / pageSize;
                        uint32_t pageOff = blkBase % pageSize;
                        int32_t physPage = (logicalPage < maxPages)
                            ? btGm.GetValue(static_cast<uint64_t>(gReq) * btStride0 + logicalPage)
                            : -1;
                        bool vp = (physPage >= 0) && (static_cast<uint32_t>(physPage) < numPages);
                        validPageArr[ti] = vp;
                        kOffArr[ti] = vp
                            ? (static_cast<uint64_t>(physPage) * ckStride0 + static_cast<uint64_t>(pageOff) * ckStride1)
                            : 0ULL;
                        for (uint32_t b = 0; b < IDX_TILE_B; ++b) {
                            idxF32.SetValue(ti * IDX_TILE_B + b, static_cast<float>(static_cast<int32_t>(blkBase + b)));
                        }
                    }

                    // Prefetch first valid tile into double-buffered inKQ
                    int32_t nextPrefetch = 0;
                    while (nextPrefetch < static_cast<int32_t>(nTilesInChunk) && !validPageArr[nextPrefetch]) {
                        nextPrefetch++;
                    }
                    if (nextPrefetch < static_cast<int32_t>(nTilesInChunk)) {
                        AscendC::LocalTensor<half> kPre = inKQ.AllocTensor<half>();
                        AscendC::DataCopy(kPre, ckGm[kOffArr[nextPrefetch]], IDX_TILE_B * IDX_HEAD_DIM);
                        inKQ.EnQue(kPre);
                    }

                    for (uint32_t ti = 0; ti < nTilesInChunk; ++ti) {
                        if (!validPageArr[ti]) continue;
                        uint32_t blkBase = (tCur + ti) * IDX_TILE_B;

                        // Enqueue next valid tile DMA in parallel with Cube Mmad!
                        uint32_t nxt = ti + 1U;
                        while (nxt < nTilesInChunk && !validPageArr[nxt]) nxt++;
                        if (nxt < nTilesInChunk) {
                            AscendC::LocalTensor<half> kNxt = inKQ.AllocTensor<half>();
                            AscendC::DataCopy(kNxt, ckGm[kOffArr[nxt]], IDX_TILE_B * IDX_HEAD_DIM);
                            inKQ.EnQue(kNxt);
                        }

                        AscendC::LocalTensor<half> kL = inKQ.DeQue<half>();
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                        for (uint32_t kf = 0; kf < 8U; ++kf) {
                            AscendC::DataCopy(kB1[kf * 512U], kL[kf * 16U], nd2nzK);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID0);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID3);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID3);
                        inKQ.FreeTensor(kL);

                        AscendC::LoadData(kB2, kB1, ldKt);
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);

                        AscendC::Mmad(sCo1, qA2, kB2, mmQK);
                        AscendC::SetFlag<AscendC::HardEvent::M_V>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::M_V>(EVENT_ID0);

                        AscendC::DataCopy(sCo2, sCo1, AscendC::DataCopyParams(1, 2, 0, 0), enhMat);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::SetFlag<AscendC::HardEvent::V_M>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::V_M>(EVENT_ID0);
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);

                        // ReLU all 16 x 32 scores in ONE Vector op, then sum 4 heads per row!
                        AscendC::Maxs(sCo2, sCo2, 0.0f, 16U * IDX_TILE_B);
                        AscendC::PipeBarrier<PIPE_V>();

                        for (uint32_t lr = 0; lr < gCnt; ++lr) {
                            if (static_cast<int32_t>(blkBase) >= visLocal[lr]) continue;
                            AscendC::LocalTensor<float> logits32 = scoresAll[lr * IDX_BLOCK_TOPK + ti * IDX_TILE_B];
                            uint32_t rBase = lr * 64U;
                            AscendC::Add(logits32[0],  sCo2[rBase],           sCo2[rBase + 16U],        16U);
                            AscendC::Add(logits32[16], sCo2[256U + rBase],    sCo2[256U + rBase + 16U], 16U);
                            AscendC::Add(tmp32[0],     sCo2[rBase + 32U],     sCo2[rBase + 48U],        16U);
                            AscendC::Add(tmp32[16],    sCo2[256U + rBase + 32U], sCo2[256U + rBase + 48U], 16U);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Add(logits32, logits32, tmp32, IDX_TILE_B);
                            AscendC::PipeBarrier<PIPE_V>();

                            if (static_cast<int32_t>(blkBase + IDX_TILE_B) > visLocal[lr]) {
                                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                                uint32_t validCnt = static_cast<uint32_t>(visLocal[lr] - static_cast<int32_t>(blkBase));
                                for (uint32_t b = validCnt; b < IDX_TILE_B; ++b) {
                                    logits32.SetValue(b, IDX_NEG_INF);
                                }
                                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                            }
                        }
                    }

                    for (uint32_t b = nTilesInChunk * IDX_TILE_B; b < IDX_BLOCK_TOPK; ++b) {
                        idxF32.SetValue(b, 0.0f);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);

                    for (uint32_t lr = 0; lr < gCnt; ++lr) {
                        AscendC::LocalTensor<float> sRow = scoresAll[lr * IDX_BLOCK_TOPK];
                        AscendC::LocalTensor<float> accRow = topAccAll[lr * IDX_BLOCK_TOPK * IDX_PROP_STRIDE];
                        if (!hasTop[lr]) {
                            Sort512ProposalsF32(accRow, propTmp, sRow, idxF32);
                            hasTop[lr] = true;
                        } else {
                            Sort512ProposalsF32(propDst, propTmp, sRow, idxF32);
                            MergeTop512F32(accRow, propDst, mergeTmp);
                        }
                    }
                    tCur = tChunkEnd;
                }

                if (plan.splitsPerGroup > 1U) {
                    for (uint32_t lr = 0; lr < gCnt; ++lr) {
                        AscendC::LocalTensor<float> accRow = topAccAll[lr * IDX_BLOCK_TOPK * IDX_PROP_STRIDE];
                        if (!hasTop[lr]) {
                            AscendC::Duplicate<float>(accRow, IDX_NEG_INF, IDX_BLOCK_TOPK * IDX_PROP_STRIDE);
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                        uint32_t ar = plan.groupActiveSlot[g][lr];
                        uint64_t wsOff = (static_cast<uint64_t>(ar) * plan.splitsPerGroup + split) * IDX_BLOCK_TOPK * IDX_PROP_STRIDE;
                        AscendC::LocalTensor<float> oL = outWsQ.AllocTensor<float>();
                        AscendC::DataCopy(oL, accRow, IDX_BLOCK_TOPK * IDX_PROP_STRIDE);
                        outWsQ.EnQue(oL);
                        oL = outWsQ.DeQue<float>();
                        AscendC::DataCopy(wsGm[wsOff], oL, IDX_BLOCK_TOPK * IDX_PROP_STRIDE);
                        outWsQ.FreeTensor(oL);
                    }
                } else {
                    AscendC::LocalTensor<int32_t> row520 = propTmp.ReinterpretCast<int32_t>();
                    for (uint32_t lr = 0; lr < gCnt; ++lr) {
                        uint32_t r = plan.groupRows[g][lr];
                        int64_t qPos = logPosGm.GetValue(r);
                        int32_t tails[3];
                        ComputeTailTokens(qPos, seqLen, compressRatio, tails);

                        AscendC::LocalTensor<float> accRow = topAccAll[lr * IDX_BLOCK_TOPK * IDX_PROP_STRIDE];
                        AscendC::ProposalExtract(idxF32, accRow, 32, 5);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Cast(row520, idxF32, AscendC::RoundMode::CAST_RINT, IDX_BLOCK_TOPK);
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                        int32_t kKeep = visLocal[lr] < static_cast<int32_t>(IDX_BLOCK_TOPK)
                            ? visLocal[lr]
                            : static_cast<int32_t>(IDX_BLOCK_TOPK);
                        for (int32_t i = kKeep; i < 512; ++i) row520.SetValue(i, -1);
                        row520.SetValue(512, tails[0]);
                        row520.SetValue(513, tails[1]);
                        row520.SetValue(514, tails[2]);
                        for (int32_t i = 515; i < 520; ++i) row520.SetValue(i, -1);
                        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                        WritePackedIndexerRow(outGm, outWsQ, row520, r, rows, outputWidth);
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            return;
        }

        AscendC::TPipe pipe;
        AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQQ;
        AscendC::TQue<AscendC::QuePosition::VECIN, 1> inKQ;
        AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outWsQ;
        AscendC::TBuf<AscendC::TPosition::VECCALC> qF32Buf;
        AscendC::TBuf<AscendC::TPosition::VECCALC> kF32Buf;
        AscendC::TBuf<AscendC::TPosition::VECCALC> prodLoBuf;
        AscendC::TBuf<AscendC::TPosition::VECCALC> prodHiBuf;
        AscendC::TBuf<AscendC::TPosition::VECCALC> dot32Buf;
        AscendC::TBuf<AscendC::TPosition::VECCALC> scoresBuf;
        AscendC::TBuf<AscendC::TPosition::VECCALC> idxF32Buf;
        AscendC::TBuf<AscendC::TPosition::VECCALC> propDstBuf;
        AscendC::TBuf<AscendC::TPosition::VECCALC> propTmpBuf;
        AscendC::TBuf<AscendC::TPosition::VECCALC> mergeTmpBuf;
        AscendC::TBuf<AscendC::TPosition::VECCALC> topAccBuf;

        uint32_t qElemsPerRow = numHeads * IDX_HEAD_DIM;
        pipe.InitBuffer(inQQ, 1, qElemsPerRow * sizeof(half));
        pipe.InitBuffer(inKQ, 1, IDX_TILE_B * IDX_HEAD_DIM * sizeof(half));
        pipe.InitBuffer(outWsQ, 1, IDX_BLOCK_TOPK * IDX_PROP_STRIDE * sizeof(float));

        pipe.InitBuffer(qF32Buf, IDX_MAX_SHARED_ROWS * qElemsPerRow * sizeof(float));
        pipe.InitBuffer(kF32Buf, IDX_TILE_B * IDX_HEAD_DIM * sizeof(float));
        pipe.InitBuffer(prodLoBuf, IDX_TILE_B * 64 * sizeof(float));
        pipe.InitBuffer(prodHiBuf, IDX_TILE_B * 64 * sizeof(float));
        pipe.InitBuffer(dot32Buf, IDX_TILE_B * sizeof(float));
        pipe.InitBuffer(scoresBuf, IDX_MAX_SHARED_ROWS * IDX_BLOCK_TOPK * sizeof(float));
        pipe.InitBuffer(idxF32Buf, IDX_BLOCK_TOPK * sizeof(float));
        pipe.InitBuffer(propDstBuf, IDX_BLOCK_TOPK * IDX_PROP_STRIDE * sizeof(float));
        pipe.InitBuffer(propTmpBuf, IDX_BLOCK_TOPK * IDX_PROP_STRIDE * sizeof(float));
        pipe.InitBuffer(mergeTmpBuf, 2 * IDX_BLOCK_TOPK * IDX_PROP_STRIDE * sizeof(float));
        pipe.InitBuffer(topAccBuf, IDX_MAX_SHARED_ROWS * IDX_BLOCK_TOPK * IDX_PROP_STRIDE * sizeof(float));

        AscendC::LocalTensor<float> qF32All = qF32Buf.Get<float>();
        AscendC::LocalTensor<float> kF32 = kF32Buf.Get<float>();
        AscendC::LocalTensor<float> prodLo = prodLoBuf.Get<float>();
        AscendC::LocalTensor<float> prodHi = prodHiBuf.Get<float>();
        AscendC::LocalTensor<float> dot32 = dot32Buf.Get<float>();
        AscendC::LocalTensor<float> scoresAll = scoresBuf.Get<float>();
        AscendC::LocalTensor<float> idxF32 = idxF32Buf.Get<float>();
        AscendC::LocalTensor<float> propDst = propDstBuf.Get<float>();
        AscendC::LocalTensor<float> propTmp = propTmpBuf.Get<float>();
        AscendC::LocalTensor<float> mergeTmp = mergeTmpBuf.Get<float>();
        AscendC::LocalTensor<float> topAccAll = topAccBuf.Get<float>();

        // 1. Write any fast/invalid rows directly in Stage 1
        if (plan.numFast > 0) {
            AscendC::LocalTensor<int32_t> row520 = propTmp.ReinterpretCast<int32_t>();
            for (uint32_t fi = blockIdx; fi < plan.numFast; fi += blockNum) {
                uint32_t r = plan.fastRows[fi];
                int32_t req = t2rGm.GetValue(r);
                bool validReq = (req >= 0) && (static_cast<uint32_t>(req) < numReqs);
                int32_t seqLen = validReq ? seqLensGm.GetValue(req) : 0;
                int64_t qPos = logPosGm.GetValue(r);
                int32_t vis = validReq ? ComputeVisibleBlocks(qPos, seqLen, compressRatio, maxTotalBlocks) : 0;
                int32_t tails[3];
                if (validReq) {
                    ComputeTailTokens(qPos, seqLen, compressRatio, tails);
                } else {
                    tails[0] = tails[1] = tails[2] = -1;
                }
                for (int32_t i = 0; i < 512; ++i) row520.SetValue(i, i < vis ? i : -1);
                row520.SetValue(512, tails[0]);
                row520.SetValue(513, tails[1]);
                row520.SetValue(514, tails[2]);
                for (int32_t i = 515; i < 520; ++i) row520.SetValue(i, -1);
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                WritePackedIndexerRow(outGm, outWsQ, row520, r, rows, outputWidth);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        // 2. Process all (group, split) tasks with shared K-load across up to 4 MTP rows/group!
        uint32_t totalGroupTasks = plan.numGroups * plan.splitsPerGroup;
        for (uint32_t task = blockIdx; task < totalGroupTasks; task += blockNum) {
            uint32_t g = task / plan.splitsPerGroup;
            uint32_t split = task % plan.splitsPerGroup;
            int32_t gReq = plan.groupReq[g];
            uint32_t gCnt = plan.groupCnt[g];
            int32_t gMaxVis = plan.groupMaxVis[g];

            int32_t visLocal[IDX_MAX_SHARED_ROWS];
            int32_t seqLen = seqLensGm.GetValue(gReq);
            for (uint32_t lr = 0; lr < gCnt; ++lr) {
                uint32_t r = plan.groupRows[g][lr];
                int64_t qPos = logPosGm.GetValue(r);
                visLocal[lr] = ComputeVisibleBlocks(qPos, seqLen, compressRatio, maxTotalBlocks);

                AscendC::LocalTensor<half> qL = inQQ.AllocTensor<half>();
                AscendC::DataCopy(qL, qGm[static_cast<uint64_t>(r) * qElemsPerRow], qElemsPerRow);
                inQQ.EnQue(qL);
                qL = inQQ.DeQue<half>();
                AscendC::Cast(qF32All[lr * qElemsPerRow], qL, AscendC::RoundMode::CAST_NONE, qElemsPerRow);
                inQQ.FreeTensor(qL);
            }
            AscendC::PipeBarrier<PIPE_V>();

            uint32_t totalTiles = (static_cast<uint32_t>(gMaxVis) + IDX_TILE_B - 1) / IDX_TILE_B;
            uint32_t tilesPerSplit = (totalTiles + plan.splitsPerGroup - 1) / plan.splitsPerGroup;
            uint32_t tileStart = split * tilesPerSplit;
            uint32_t tileEnd = tileStart + tilesPerSplit;
            if (tileEnd > totalTiles) tileEnd = totalTiles;

            bool hasTop[IDX_MAX_SHARED_ROWS];
            for (uint32_t lr = 0; lr < gCnt; ++lr) hasTop[lr] = false;

            uint32_t tCur = tileStart;
            while (tCur < tileEnd) {
                uint32_t tChunkEnd = tCur + 16;
                if (tChunkEnd > tileEnd) tChunkEnd = tileEnd;
                uint32_t nTilesInChunk = tChunkEnd - tCur;

                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);

                AscendC::Duplicate<float>(scoresAll, IDX_NEG_INF, gCnt * IDX_BLOCK_TOPK);
                AscendC::PipeBarrier<PIPE_V>();

                for (uint32_t ti = 0; ti < nTilesInChunk; ++ti) {
                    uint32_t tileId = tCur + ti;
                    uint32_t blkBase = tileId * IDX_TILE_B;
                    uint32_t logicalPage = blkBase / pageSize;
                    uint32_t pageOff = blkBase % pageSize;
                    int32_t physPage = (logicalPage < maxPages)
                        ? btGm.GetValue(static_cast<uint64_t>(gReq) * btStride0 + logicalPage)
                        : -1;
                    bool validPage = (physPage >= 0) && (static_cast<uint32_t>(physPage) < numPages);

                    for (uint32_t b = 0; b < IDX_TILE_B; ++b) {
                        idxF32.SetValue(ti * IDX_TILE_B + b, static_cast<float>(static_cast<int32_t>(blkBase + b)));
                    }

                    if (!validPage) continue;

                    // LOAD 32 COMPRESSED KEYS ONCE -> SHARED ACROSS ALL gCnt MTP QUERIES!
                    uint64_t kOff = static_cast<uint64_t>(physPage) * ckStride0 + static_cast<uint64_t>(pageOff) * ckStride1;
                    AscendC::LocalTensor<half> kL = inKQ.AllocTensor<half>();
                    AscendC::DataCopy(kL, ckGm[kOff], IDX_TILE_B * IDX_HEAD_DIM);
                    inKQ.EnQue(kL);
                    kL = inKQ.DeQue<half>();
                    AscendC::Cast(kF32, kL, AscendC::RoundMode::CAST_NONE, IDX_TILE_B * IDX_HEAD_DIM);
                    inKQ.FreeTensor(kL);
                    AscendC::PipeBarrier<PIPE_V>();

                    for (uint32_t lr = 0; lr < gCnt; ++lr) {
                        if (static_cast<int32_t>(blkBase) >= visLocal[lr]) continue;
                        AscendC::LocalTensor<float> logits32 = scoresAll[lr * IDX_BLOCK_TOPK + ti * IDX_TILE_B];
                        AscendC::Duplicate<float>(logits32, 0.0f, IDX_TILE_B);
                        AscendC::PipeBarrier<PIPE_V>();
                        for (uint32_t h = 0; h < numHeads; ++h) {
                            AscendC::LocalTensor<float> qH = qF32All[lr * qElemsPerRow + h * IDX_HEAD_DIM];
                            AccumulateHeadScore32F32(logits32, kF32, qH, prodLo, prodHi, dot32);
                        }
                        if (static_cast<int32_t>(blkBase + IDX_TILE_B) > visLocal[lr]) {
                            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                            uint32_t validCnt = static_cast<uint32_t>(visLocal[lr] - static_cast<int32_t>(blkBase));
                            for (uint32_t b = validCnt; b < IDX_TILE_B; ++b) {
                                logits32.SetValue(b, IDX_NEG_INF);
                            }
                            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                        }
                    }
                }
                for (uint32_t b = nTilesInChunk * IDX_TILE_B; b < IDX_BLOCK_TOPK; ++b) {
                    idxF32.SetValue(b, 0.0f);
                }
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);

                for (uint32_t lr = 0; lr < gCnt; ++lr) {
                    AscendC::LocalTensor<float> sRow = scoresAll[lr * IDX_BLOCK_TOPK];
                    AscendC::LocalTensor<float> accRow = topAccAll[lr * IDX_BLOCK_TOPK * IDX_PROP_STRIDE];
                    if (!hasTop[lr]) {
                        Sort512ProposalsF32(accRow, propTmp, sRow, idxF32);
                        hasTop[lr] = true;
                    } else {
                        Sort512ProposalsF32(propDst, propTmp, sRow, idxF32);
                        MergeTop512F32(accRow, propDst, mergeTmp);
                    }
                }
                tCur = tChunkEnd;
            }

            if (plan.splitsPerGroup > 1U) {
                for (uint32_t lr = 0; lr < gCnt; ++lr) {
                    AscendC::LocalTensor<float> accRow = topAccAll[lr * IDX_BLOCK_TOPK * IDX_PROP_STRIDE];
                    if (!hasTop[lr]) {
                        AscendC::Duplicate<float>(accRow, IDX_NEG_INF, IDX_BLOCK_TOPK * IDX_PROP_STRIDE);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    uint32_t ar = plan.groupActiveSlot[g][lr];
                    uint64_t wsOff = (static_cast<uint64_t>(ar) * plan.splitsPerGroup + split) * IDX_BLOCK_TOPK * IDX_PROP_STRIDE;
                    AscendC::LocalTensor<float> oL = outWsQ.AllocTensor<float>();
                    AscendC::DataCopy(oL, accRow, IDX_BLOCK_TOPK * IDX_PROP_STRIDE);
                    outWsQ.EnQue(oL);
                    oL = outWsQ.DeQue<float>();
                    AscendC::DataCopy(wsGm[wsOff], oL, IDX_BLOCK_TOPK * IDX_PROP_STRIDE);
                    outWsQ.FreeTensor(oL);
                }
            } else {
                // Direct extract & write (splitsPerGroup == 1 -> zero Stage 2 overhead!)
                AscendC::LocalTensor<int32_t> row520 = propTmp.ReinterpretCast<int32_t>();
                for (uint32_t lr = 0; lr < gCnt; ++lr) {
                    uint32_t r = plan.groupRows[g][lr];
                    int64_t qPos = logPosGm.GetValue(r);
                    int32_t tails[3];
                    ComputeTailTokens(qPos, seqLen, compressRatio, tails);

                    AscendC::LocalTensor<float> accRow = topAccAll[lr * IDX_BLOCK_TOPK * IDX_PROP_STRIDE];
                    AscendC::ProposalExtract(idxF32, accRow, 32, 5);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(row520, idxF32, AscendC::RoundMode::CAST_RINT, IDX_BLOCK_TOPK);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    int32_t kKeep = visLocal[lr] < static_cast<int32_t>(IDX_BLOCK_TOPK)
                        ? visLocal[lr]
                        : static_cast<int32_t>(IDX_BLOCK_TOPK);
                    for (int32_t i = kKeep; i < 512; ++i) row520.SetValue(i, -1);
                    row520.SetValue(512, tails[0]);
                    row520.SetValue(513, tails[1]);
                    row520.SetValue(514, tails[2]);
                    for (int32_t i = 515; i < 520; ++i) row520.SetValue(i, -1);
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                    WritePackedIndexerRow(outGm, outWsQ, row520, r, rows, outputWidth);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
        return;
    }

    int32_t sharedReq = -1;
    int32_t maxVis = 0;
    bool isSingleReq = CheckSingleReqShared(
        t2rGm, logPosGm, seqLensGm, rows, numReqs, compressRatio, maxTotalBlocks, sharedReq, maxVis);

    // Fast path: single-req AND all visible blocks fit inside 512!
    if (isSingleReq && skipTopkWhenAllVisible && maxVis <= static_cast<int32_t>(IDX_BLOCK_TOPK)) {
        if (blockIdx >= rows) return;
        AscendC::TPipe pipe;
        AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outRowQ;
        AscendC::TBuf<AscendC::TPosition::VECCALC> row520Buf;
        pipe.InitBuffer(outRowQ, 1, 536 * sizeof(int32_t));
        pipe.InitBuffer(row520Buf, 520 * sizeof(int32_t));
        AscendC::LocalTensor<int32_t> row520 = row520Buf.Get<int32_t>();

        for (uint32_t r = blockIdx; r < rows; r += blockNum) {
            int32_t req = t2rGm.GetValue(r);
            bool validReq = (req >= 0) && (static_cast<uint32_t>(req) < numReqs);
            int32_t seqLen = validReq ? seqLensGm.GetValue(req) : 0;
            int64_t qPos = logPosGm.GetValue(r);
            int32_t vis = validReq ? ComputeVisibleBlocks(qPos, seqLen, compressRatio, maxTotalBlocks) : 0;
            int32_t tails[3];
            if (validReq) {
                ComputeTailTokens(qPos, seqLen, compressRatio, tails);
            } else {
                tails[0] = tails[1] = tails[2] = -1;
            }
            for (int32_t i = 0; i < 512; ++i) {
                row520.SetValue(i, i < vis ? i : -1);
            }
            row520.SetValue(512, tails[0]);
            row520.SetValue(513, tails[1]);
            row520.SetValue(514, tails[2]);
            for (int32_t i = 515; i < 520; ++i) row520.SetValue(i, -1);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            WritePackedIndexerRow(outGm, outRowQ, row520, r, rows, outputWidth);
        }
        return;
    }

    // Allocate UB buffers for scoring + hardware RpSort16/MrgSort4 Top-512
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inKQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outWsQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> qF32Buf;      // [4, H, 128] float (8 KB)
    AscendC::TBuf<AscendC::TPosition::VECCALC> kF32Buf;      // [32, 128] float (16 KB)
    AscendC::TBuf<AscendC::TPosition::VECCALC> prodLoBuf;    // [32, 64] float (8 KB)
    AscendC::TBuf<AscendC::TPosition::VECCALC> prodHiBuf;    // [32, 64] float (8 KB)
    AscendC::TBuf<AscendC::TPosition::VECCALC> dot32Buf;     // [32] float (128 B)
    AscendC::TBuf<AscendC::TPosition::VECCALC> scoresBuf;    // [4, 512] float (8 KB)
    AscendC::TBuf<AscendC::TPosition::VECCALC> idxF32Buf;    // [512] float (2 KB)
    AscendC::TBuf<AscendC::TPosition::VECCALC> propDstBuf;   // [512 * 8] float (16 KB)
    AscendC::TBuf<AscendC::TPosition::VECCALC> propTmpBuf;   // [512 * 8] float (16 KB)
    AscendC::TBuf<AscendC::TPosition::VECCALC> mergeTmpBuf;  // [1024 * 8] float (32 KB)
    AscendC::TBuf<AscendC::TPosition::VECCALC> topAccBuf;    // [4, 512 * 8] float (64 KB)

    uint32_t qElemsPerRow = numHeads * IDX_HEAD_DIM;
    pipe.InitBuffer(inQQ, 1, qElemsPerRow * sizeof(half));
    pipe.InitBuffer(inKQ, 1, IDX_TILE_B * IDX_HEAD_DIM * sizeof(half));
    pipe.InitBuffer(outWsQ, 1, IDX_BLOCK_TOPK * IDX_PROP_STRIDE * sizeof(float));

    pipe.InitBuffer(qF32Buf, IDX_MAX_SHARED_ROWS * qElemsPerRow * sizeof(float));
    pipe.InitBuffer(kF32Buf, IDX_TILE_B * IDX_HEAD_DIM * sizeof(float));
    pipe.InitBuffer(prodLoBuf, IDX_TILE_B * 64 * sizeof(float));
    pipe.InitBuffer(prodHiBuf, IDX_TILE_B * 64 * sizeof(float));
    pipe.InitBuffer(dot32Buf, IDX_TILE_B * sizeof(float));
    pipe.InitBuffer(scoresBuf, IDX_MAX_SHARED_ROWS * IDX_BLOCK_TOPK * sizeof(float));
    pipe.InitBuffer(idxF32Buf, IDX_BLOCK_TOPK * sizeof(float));
    pipe.InitBuffer(propDstBuf, IDX_BLOCK_TOPK * IDX_PROP_STRIDE * sizeof(float));
    pipe.InitBuffer(propTmpBuf, IDX_BLOCK_TOPK * IDX_PROP_STRIDE * sizeof(float));
    pipe.InitBuffer(mergeTmpBuf, 2 * IDX_BLOCK_TOPK * IDX_PROP_STRIDE * sizeof(float));
    pipe.InitBuffer(topAccBuf, IDX_MAX_SHARED_ROWS * IDX_BLOCK_TOPK * IDX_PROP_STRIDE * sizeof(float));

    AscendC::LocalTensor<float> qF32All = qF32Buf.Get<float>();
    AscendC::LocalTensor<float> kF32 = kF32Buf.Get<float>();
    AscendC::LocalTensor<float> prodLo = prodLoBuf.Get<float>();
    AscendC::LocalTensor<float> prodHi = prodHiBuf.Get<float>();
    AscendC::LocalTensor<float> dot32 = dot32Buf.Get<float>();
    AscendC::LocalTensor<float> scoresAll = scoresBuf.Get<float>();
    AscendC::LocalTensor<float> idxF32 = idxF32Buf.Get<float>();
    AscendC::LocalTensor<float> propDst = propDstBuf.Get<float>();
    AscendC::LocalTensor<float> propTmp = propTmpBuf.Get<float>();
    AscendC::LocalTensor<float> mergeTmp = mergeTmpBuf.Get<float>();
    AscendC::LocalTensor<float> topAccAll = topAccBuf.Get<float>();

    if (isSingleReq) {
        // -------------------------------------------------------------------
        // PATH A: Single-request 8-core Split-M with MTP Shared K-Load!
        // Covers B=1 decode (rows=1) AND B=1 MTP=1/2/3 verify (rows=2..4)!
        // -------------------------------------------------------------------
        int32_t visPerRow[IDX_MAX_SHARED_ROWS];
        for (uint32_t r = 0; r < rows; ++r) {
            int32_t req = t2rGm.GetValue(r);
            bool validReq = (req >= 0) && (static_cast<uint32_t>(req) < numReqs);
            int32_t seqLen = validReq ? seqLensGm.GetValue(req) : 0;
            int64_t qPos = logPosGm.GetValue(r);
            visPerRow[r] = validReq ? ComputeVisibleBlocks(qPos, seqLen, compressRatio, maxTotalBlocks) : 0;

            AscendC::LocalTensor<half> qL = inQQ.AllocTensor<half>();
            AscendC::DataCopy(qL, qGm[static_cast<uint64_t>(r) * qElemsPerRow], qElemsPerRow);
            inQQ.EnQue(qL);
            qL = inQQ.DeQue<half>();
            AscendC::Cast(qF32All[r * qElemsPerRow], qL, AscendC::RoundMode::CAST_NONE, qElemsPerRow);
            inQQ.FreeTensor(qL);
        }
        AscendC::PipeBarrier<PIPE_V>();

        // Divide [0, maxVis) into blockNum stripes of 32-block tiles (aligned to 32!)
        uint32_t totalTiles = (static_cast<uint32_t>(maxVis) + IDX_TILE_B - 1) / IDX_TILE_B;
        uint32_t tilesPerCore = (totalTiles + blockNum - 1) / blockNum;
        uint32_t tileStart = blockIdx * tilesPerCore;
        uint32_t tileEnd = tileStart + tilesPerCore;
        if (tileEnd > totalTiles) tileEnd = totalTiles;

        bool hasTop[IDX_MAX_SHARED_ROWS];
        for (uint32_t r = 0; r < rows; ++r) hasTop[r] = false;

        // Process this core's tiles in chunks of 16 tiles (= 512 blocks)
        uint32_t tCur = tileStart;
        while (tCur < tileEnd) {
            uint32_t tChunkEnd = tCur + 16;
            if (tChunkEnd > tileEnd) tChunkEnd = tileEnd;
            uint32_t nTilesInChunk = tChunkEnd - tCur;

            // Ensure previous chunk's Vector ProposalConcat has finished reading idxF32
            // before Scalar populates idxF32 for the new chunk!
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);

            // Initialize scoresAll[r, 0..511] = -1e30f and idxF32[0..511]
            AscendC::Duplicate<float>(scoresAll, IDX_NEG_INF, rows * IDX_BLOCK_TOPK);
            AscendC::PipeBarrier<PIPE_V>();

            for (uint32_t ti = 0; ti < nTilesInChunk; ++ti) {
                uint32_t tileId = tCur + ti;
                uint32_t blkBase = tileId * IDX_TILE_B;
                uint32_t logicalPage = blkBase / pageSize;
                uint32_t pageOff = blkBase % pageSize;
                int32_t physPage = (logicalPage < maxPages)
                    ? btGm.GetValue(static_cast<uint64_t>(sharedReq) * btStride0 + logicalPage)
                    : -1;
                bool validPage = (physPage >= 0) && (static_cast<uint32_t>(physPage) < numPages);

                // Populate float-encoded block IDs for this 32-block tile
                for (uint32_t b = 0; b < IDX_TILE_B; ++b) {
                    idxF32.SetValue(ti * IDX_TILE_B + b, static_cast<float>(static_cast<int32_t>(blkBase + b)));
                }

                if (!validPage) continue;

                // LOAD 32 COMPRESSED KEYS ONCE (SHARED ACROSS ALL rows MTP QUERIES!)
                uint64_t kOff = static_cast<uint64_t>(physPage) * ckStride0 + static_cast<uint64_t>(pageOff) * ckStride1;
                AscendC::LocalTensor<half> kL = inKQ.AllocTensor<half>();
                AscendC::DataCopy(kL, ckGm[kOff], IDX_TILE_B * IDX_HEAD_DIM);
                inKQ.EnQue(kL);
                kL = inKQ.DeQue<half>();
                AscendC::Cast(kF32, kL, AscendC::RoundMode::CAST_NONE, IDX_TILE_B * IDX_HEAD_DIM);
                inKQ.FreeTensor(kL);
                AscendC::PipeBarrier<PIPE_V>();

                // Score ALL rows against this shared K tile!
                for (uint32_t r = 0; r < rows; ++r) {
                    if (static_cast<int32_t>(blkBase) >= visPerRow[r]) continue;
                    AscendC::LocalTensor<float> logits32 = scoresAll[r * IDX_BLOCK_TOPK + ti * IDX_TILE_B];
                    AscendC::Duplicate<float>(logits32, 0.0f, IDX_TILE_B);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t h = 0; h < numHeads; ++h) {
                        AscendC::LocalTensor<float> qH = qF32All[r * qElemsPerRow + h * IDX_HEAD_DIM];
                        AccumulateHeadScore32F32(logits32, kF32, qH, prodLo, prodHi, dot32);
                    }
                    // Mask tail blocks beyond visPerRow[r] to -1e30f
                    if (static_cast<int32_t>(blkBase + IDX_TILE_B) > visPerRow[r]) {
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                        uint32_t validCnt = static_cast<uint32_t>(visPerRow[r] - static_cast<int32_t>(blkBase));
                        for (uint32_t b = validCnt; b < IDX_TILE_B; ++b) {
                            logits32.SetValue(b, IDX_NEG_INF);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                    }
                }
            }
            // Pad unused slots [nTilesInChunk * 32 .. 512) in idxF32 with 0.0f (scores are already -1e30f)
            for (uint32_t b = nTilesInChunk * IDX_TILE_B; b < IDX_BLOCK_TOPK; ++b) {
                idxF32.SetValue(b, 0.0f);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);

            // Sort this 512-block chunk and merge into running topAccAll[r] for each row!
            for (uint32_t r = 0; r < rows; ++r) {
                AscendC::LocalTensor<float> sRow = scoresAll[r * IDX_BLOCK_TOPK];
                AscendC::LocalTensor<float> accRow = topAccAll[r * IDX_BLOCK_TOPK * IDX_PROP_STRIDE];
                if (!hasTop[r]) {
                    Sort512ProposalsF32(accRow, propTmp, sRow, idxF32);
                    hasTop[r] = true;
                } else {
                    Sort512ProposalsF32(propDst, propTmp, sRow, idxF32);
                    MergeTop512F32(accRow, propDst, mergeTmp);
                }
            }
            tCur = tChunkEnd;
        }

        // Write each row's local sorted 512 proposals to workspace [r, blockIdx, 512, 8]
        for (uint32_t r = 0; r < rows; ++r) {
            AscendC::LocalTensor<float> accRow = topAccAll[r * IDX_BLOCK_TOPK * IDX_PROP_STRIDE];
            if (!hasTop[r]) {
                // Core had 0 tiles -> emit 512 dummy -1e30f proposals
                AscendC::Duplicate<float>(accRow, IDX_NEG_INF, IDX_BLOCK_TOPK * IDX_PROP_STRIDE);
                AscendC::PipeBarrier<PIPE_V>();
            }
            uint64_t wsOff = (static_cast<uint64_t>(r) * MAX_310P_CORES + blockIdx) * IDX_BLOCK_TOPK * IDX_PROP_STRIDE;
            AscendC::LocalTensor<float> oL = outWsQ.AllocTensor<float>();
            AscendC::DataCopy(oL, accRow, IDX_BLOCK_TOPK * IDX_PROP_STRIDE);
            outWsQ.EnQue(oL);
            oL = outWsQ.DeQue<float>();
            AscendC::DataCopy(wsGm[wsOff], oL, IDX_BLOCK_TOPK * IDX_PROP_STRIDE);
            outWsQ.FreeTensor(oL);
        }
        return;
    }

    // -----------------------------------------------------------------------
    // PATH B: Multi-request / rows > 4 (direct full selection per row, NO Stage 2!)
    // Groups consecutive same-req rows (up to 4) if possible, or 1 row per task.
    // -----------------------------------------------------------------------
    // Reuse outWsQ (16 KB) for 520-int32 row writes!
    AscendC::LocalTensor<float> accRow = topAccAll[0];
    AscendC::LocalTensor<float> sRow = scoresAll[0];
    AscendC::LocalTensor<int32_t> row520 = topAccAll[IDX_BLOCK_TOPK * IDX_PROP_STRIDE].ReinterpretCast<int32_t>();

    for (uint32_t r = blockIdx; r < rows; r += blockNum) {
        int32_t req = t2rGm.GetValue(r);
        bool validReq = (req >= 0) && (static_cast<uint32_t>(req) < numReqs);
        int32_t seqLen = validReq ? seqLensGm.GetValue(req) : 0;
        int64_t qPos = logPosGm.GetValue(r);
        int32_t vis = validReq ? ComputeVisibleBlocks(qPos, seqLen, compressRatio, maxTotalBlocks) : 0;
        int32_t tails[3];
        if (validReq) {
            ComputeTailTokens(qPos, seqLen, compressRatio, tails);
        } else {
            tails[0] = tails[1] = tails[2] = -1;
        }

        if (!validReq || vis <= 0 || (skipTopkWhenAllVisible && vis <= static_cast<int32_t>(IDX_BLOCK_TOPK))) {
            for (int32_t i = 0; i < 512; ++i) row520.SetValue(i, i < vis ? i : -1);
            row520.SetValue(512, tails[0]);
            row520.SetValue(513, tails[1]);
            row520.SetValue(514, tails[2]);
            for (int32_t i = 515; i < 520; ++i) row520.SetValue(i, -1);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            WritePackedIndexerRow(outGm, outWsQ, row520, r, rows, outputWidth);
            continue;
        }

        // Load query for row r
        AscendC::LocalTensor<half> qL = inQQ.AllocTensor<half>();
        AscendC::DataCopy(qL, qGm[static_cast<uint64_t>(r) * qElemsPerRow], qElemsPerRow);
        inQQ.EnQue(qL);
        qL = inQQ.DeQue<half>();
        AscendC::Cast(qF32All[0], qL, AscendC::RoundMode::CAST_NONE, qElemsPerRow);
        inQQ.FreeTensor(qL);
        AscendC::PipeBarrier<PIPE_V>();

        uint32_t totalTiles = (static_cast<uint32_t>(vis) + IDX_TILE_B - 1) / IDX_TILE_B;
        bool hasTop = false;
        uint32_t tCur = 0;
        while (tCur < totalTiles) {
            uint32_t tChunkEnd = tCur + 16;
            if (tChunkEnd > totalTiles) tChunkEnd = totalTiles;
            uint32_t nTiles = tChunkEnd - tCur;

            // Ensure previous chunk's Vector ProposalConcat has finished reading idxF32
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);

            AscendC::Duplicate<float>(sRow, IDX_NEG_INF, IDX_BLOCK_TOPK);
            AscendC::PipeBarrier<PIPE_V>();

            for (uint32_t ti = 0; ti < nTiles; ++ti) {
                uint32_t blkBase = (tCur + ti) * IDX_TILE_B;
                uint32_t logicalPage = blkBase / pageSize;
                uint32_t pageOff = blkBase % pageSize;
                int32_t physPage = (logicalPage < maxPages)
                    ? btGm.GetValue(static_cast<uint64_t>(req) * btStride0 + logicalPage)
                    : -1;
                bool validPage = (physPage >= 0) && (static_cast<uint32_t>(physPage) < numPages);
                for (uint32_t b = 0; b < IDX_TILE_B; ++b) {
                    idxF32.SetValue(ti * IDX_TILE_B + b, static_cast<float>(static_cast<int32_t>(blkBase + b)));
                }
                if (!validPage) continue;

                uint64_t kOff = static_cast<uint64_t>(physPage) * ckStride0 + static_cast<uint64_t>(pageOff) * ckStride1;
                AscendC::LocalTensor<half> kL = inKQ.AllocTensor<half>();
                AscendC::DataCopy(kL, ckGm[kOff], IDX_TILE_B * IDX_HEAD_DIM);
                inKQ.EnQue(kL);
                kL = inKQ.DeQue<half>();
                AscendC::Cast(kF32, kL, AscendC::RoundMode::CAST_NONE, IDX_TILE_B * IDX_HEAD_DIM);
                inKQ.FreeTensor(kL);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::LocalTensor<float> logits32 = sRow[ti * IDX_TILE_B];
                AscendC::Duplicate<float>(logits32, 0.0f, IDX_TILE_B);
                AscendC::PipeBarrier<PIPE_V>();
                for (uint32_t h = 0; h < numHeads; ++h) {
                    AccumulateHeadScore32F32(logits32, kF32, qF32All[h * IDX_HEAD_DIM], prodLo, prodHi, dot32);
                }
                if (static_cast<int32_t>(blkBase + IDX_TILE_B) > vis) {
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                    uint32_t validCnt = static_cast<uint32_t>(vis - static_cast<int32_t>(blkBase));
                    for (uint32_t b = validCnt; b < IDX_TILE_B; ++b) logits32.SetValue(b, IDX_NEG_INF);
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                }
            }
            for (uint32_t b = nTiles * IDX_TILE_B; b < IDX_BLOCK_TOPK; ++b) idxF32.SetValue(b, 0.0f);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);

            if (!hasTop) {
                Sort512ProposalsF32(accRow, propTmp, sRow, idxF32);
                hasTop = true;
            } else {
                Sort512ProposalsF32(propDst, propTmp, sRow, idxF32);
                MergeTop512F32(accRow, propDst, mergeTmp);
            }
            tCur = tChunkEnd;
        }

        // Extract top-512 indices and write to outGm[r]
        AscendC::ProposalExtract(idxF32, accRow, 32, 5);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(row520, idxF32, AscendC::RoundMode::CAST_RINT, IDX_BLOCK_TOPK);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        int32_t kKeep = vis < static_cast<int32_t>(IDX_BLOCK_TOPK) ? vis : static_cast<int32_t>(IDX_BLOCK_TOPK);
        for (int32_t i = kKeep; i < 512; ++i) row520.SetValue(i, -1);
        row520.SetValue(512, tails[0]);
        row520.SetValue(513, tails[1]);
        row520.SetValue(514, tails[2]);
        for (int32_t i = 515; i < 520; ++i) row520.SetValue(i, -1);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        WritePackedIndexerRow(outGm, outWsQ, row520, r, rows, outputWidth);
    }
}

// Stage 2: Merge splitsPerGroup sorted 512-proposal lists into final Top-512 + tails!
// Supports BOTH grouped multi-req (#23602, rows <= 32, splitsPerGroup in {2, 4, 8})
// AND legacy single-req path (enableGroupedK == 0, rows <= 4, 8 splits).
extern "C" __global__ __aicore__ void qsa_indexer_select_stage2_fp16_kernel(
    __gm__ uint8_t* wsPropsPtr,
    __gm__ uint8_t* tokenToReqPtr,
    __gm__ uint8_t* logicalPosPtr,
    __gm__ uint8_t* seqLensPtr,
    __gm__ uint8_t* outPtr,
    uint32_t rows,
    uint32_t numReqs,
    uint32_t maxTotalBlocks,
    uint32_t compressRatio,
    uint32_t outputWidth,
    uint32_t skipTopkWhenAllVisible,
    uint32_t enableGroupedK) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();

    AscendC::GlobalTensor<int32_t> t2rGm;
    AscendC::GlobalTensor<int64_t> logPosGm;
    AscendC::GlobalTensor<int32_t> seqLensGm;
    t2rGm.SetGlobalBuffer((__gm__ int32_t*)tokenToReqPtr, rows);
    logPosGm.SetGlobalBuffer((__gm__ int64_t*)logicalPosPtr, rows);
    seqLensGm.SetGlobalBuffer((__gm__ int32_t*)seqLensPtr, numReqs);

    if (enableGroupedK != 0U && rows <= IDX_MAX_DECODE_ROWS) {
        IdxGroupedPlan plan;
        BuildGroupedIndexerPlan(
            t2rGm, logPosGm, seqLensGm, rows, numReqs, compressRatio, maxTotalBlocks, skipTopkWhenAllVisible, plan);
        if (plan.splitsPerGroup <= 1U || blockIdx >= plan.numActive) {
            return;
        }

        AscendC::GlobalTensor<float> wsGm;
        AscendC::GlobalTensor<int32_t> outGm;
        wsGm.SetGlobalBuffer((__gm__ float*)wsPropsPtr,
                             static_cast<uint64_t>(IDX_MAX_SHARED_ROWS) * MAX_310P_CORES * IDX_BLOCK_TOPK * IDX_PROP_STRIDE);
        outGm.SetGlobalBuffer((__gm__ int32_t*)outPtr, static_cast<uint64_t>(rows) * outputWidth);

        AscendC::TPipe pipe;
        AscendC::TQue<AscendC::QuePosition::VECIN, 1> inPropQ;
        AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outRowQ;
        AscendC::TBuf<AscendC::TPosition::VECCALC> accBuf;
        AscendC::TBuf<AscendC::TPosition::VECCALC> candBuf;
        AscendC::TBuf<AscendC::TPosition::VECCALC> mergeBuf;
        AscendC::TBuf<AscendC::TPosition::VECCALC> idxF32Buf;
        AscendC::TBuf<AscendC::TPosition::VECCALC> row520Buf;

        uint32_t propElems = IDX_BLOCK_TOPK * IDX_PROP_STRIDE;
        pipe.InitBuffer(inPropQ, 1, propElems * sizeof(float));
        pipe.InitBuffer(outRowQ, 1, 536 * sizeof(int32_t));
        pipe.InitBuffer(accBuf, propElems * sizeof(float));
        pipe.InitBuffer(candBuf, propElems * sizeof(float));
        pipe.InitBuffer(mergeBuf, 2 * propElems * sizeof(float));
        pipe.InitBuffer(idxF32Buf, IDX_BLOCK_TOPK * sizeof(float));
        pipe.InitBuffer(row520Buf, 520 * sizeof(int32_t));

        AscendC::LocalTensor<float> accL = accBuf.Get<float>();
        AscendC::LocalTensor<float> candL = candBuf.Get<float>();
        AscendC::LocalTensor<float> mergeL = mergeBuf.Get<float>();
        AscendC::LocalTensor<float> idxF32 = idxF32Buf.Get<float>();
        AscendC::LocalTensor<int32_t> row520 = row520Buf.Get<int32_t>();

        for (uint32_t ar = blockIdx; ar < plan.numActive; ar += blockNum) {
            uint32_t r = plan.activeRows[ar];
            int32_t req = t2rGm.GetValue(r);
            int32_t seqLen = seqLensGm.GetValue(req);
            int64_t qPos = logPosGm.GetValue(r);
            int32_t vis = ComputeVisibleBlocks(qPos, seqLen, compressRatio, maxTotalBlocks);
            int32_t tails[3];
            ComputeTailTokens(qPos, seqLen, compressRatio, tails);

            uint64_t rowWsBase = static_cast<uint64_t>(ar) * plan.splitsPerGroup * propElems;
            {
                AscendC::LocalTensor<float> pL = inPropQ.AllocTensor<float>();
                AscendC::DataCopy(pL, wsGm[rowWsBase], propElems);
                inPropQ.EnQue(pL);
                pL = inPropQ.DeQue<float>();
                AscendC::DataCopy(accL, pL, propElems);
                inPropQ.FreeTensor(pL);
                AscendC::PipeBarrier<PIPE_V>();
            }
            for (uint32_t s = 1; s < plan.splitsPerGroup; ++s) {
                AscendC::LocalTensor<float> pL = inPropQ.AllocTensor<float>();
                AscendC::DataCopy(pL, wsGm[rowWsBase + static_cast<uint64_t>(s) * propElems], propElems);
                inPropQ.EnQue(pL);
                pL = inPropQ.DeQue<float>();
                AscendC::DataCopy(candL, pL, propElems);
                inPropQ.FreeTensor(pL);
                AscendC::PipeBarrier<PIPE_V>();
                MergeTop512F32(accL, candL, mergeL);
            }

            AscendC::ProposalExtract(idxF32, accL, 32, 5);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(row520, idxF32, AscendC::RoundMode::CAST_RINT, IDX_BLOCK_TOPK);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

            int32_t kKeep = vis < static_cast<int32_t>(IDX_BLOCK_TOPK) ? vis : static_cast<int32_t>(IDX_BLOCK_TOPK);
            for (int32_t i = kKeep; i < 512; ++i) row520.SetValue(i, -1);
            row520.SetValue(512, tails[0]);
            row520.SetValue(513, tails[1]);
            row520.SetValue(514, tails[2]);
            for (int32_t i = 515; i < 520; ++i) row520.SetValue(i, -1);

            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            WritePackedIndexerRow(outGm, outRowQ, row520, r, rows, outputWidth);
        }
        return;
    }

    if (blockIdx >= rows || blockIdx >= IDX_MAX_SHARED_ROWS) return;

    int32_t sharedReq = -1;
    int32_t maxVis = 0;
    bool isSingleReq = CheckSingleReqShared(
        t2rGm, logPosGm, seqLensGm, rows, numReqs, compressRatio, maxTotalBlocks, sharedReq, maxVis);
    if (!isSingleReq) return;
    if (skipTopkWhenAllVisible && maxVis <= static_cast<int32_t>(IDX_BLOCK_TOPK)) return;

    AscendC::GlobalTensor<float> wsGm;
    AscendC::GlobalTensor<int32_t> outGm;
    wsGm.SetGlobalBuffer((__gm__ float*)wsPropsPtr,
                         static_cast<uint64_t>(IDX_MAX_SHARED_ROWS) * MAX_310P_CORES * IDX_BLOCK_TOPK * IDX_PROP_STRIDE);
    outGm.SetGlobalBuffer((__gm__ int32_t*)outPtr, static_cast<uint64_t>(rows) * outputWidth);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inPropQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outRowQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> accBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> candBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> mergeBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> idxF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> row520Buf;

    uint32_t propElems = IDX_BLOCK_TOPK * IDX_PROP_STRIDE;  // 4096 floats = 16 KB
    pipe.InitBuffer(inPropQ, 1, propElems * sizeof(float));
    pipe.InitBuffer(outRowQ, 1, 536 * sizeof(int32_t));
    pipe.InitBuffer(accBuf, propElems * sizeof(float));
    pipe.InitBuffer(candBuf, propElems * sizeof(float));
    pipe.InitBuffer(mergeBuf, 2 * propElems * sizeof(float));
    pipe.InitBuffer(idxF32Buf, IDX_BLOCK_TOPK * sizeof(float));
    pipe.InitBuffer(row520Buf, 520 * sizeof(int32_t));

    AscendC::LocalTensor<float> accL = accBuf.Get<float>();
    AscendC::LocalTensor<float> candL = candBuf.Get<float>();
    AscendC::LocalTensor<float> mergeL = mergeBuf.Get<float>();
    AscendC::LocalTensor<float> idxF32 = idxF32Buf.Get<float>();
    AscendC::LocalTensor<int32_t> row520 = row520Buf.Get<int32_t>();

    uint32_t r = blockIdx;
    int32_t req = t2rGm.GetValue(r);
    bool validReq = (req >= 0) && (static_cast<uint32_t>(req) < numReqs);
    int32_t seqLen = validReq ? seqLensGm.GetValue(req) : 0;
    int64_t qPos = logPosGm.GetValue(r);
    int32_t vis = validReq ? ComputeVisibleBlocks(qPos, seqLen, compressRatio, maxTotalBlocks) : 0;
    int32_t tails[3];
    if (validReq) {
        ComputeTailTokens(qPos, seqLen, compressRatio, tails);
    } else {
        tails[0] = tails[1] = tails[2] = -1;
    }

    if (vis <= 0) {
        for (int32_t i = 0; i < 512; ++i) row520.SetValue(i, -1);
        row520.SetValue(512, tails[0]);
        row520.SetValue(513, tails[1]);
        row520.SetValue(514, tails[2]);
        for (int32_t i = 515; i < 520; ++i) row520.SetValue(i, -1);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        WritePackedIndexerRow(outGm, outRowQ, row520, r, rows, outputWidth);
        return;
    }

    // Load split 0 -> accL
    uint64_t rowWsBase = static_cast<uint64_t>(r) * MAX_310P_CORES * propElems;
    {
        AscendC::LocalTensor<float> pL = inPropQ.AllocTensor<float>();
        AscendC::DataCopy(pL, wsGm[rowWsBase], propElems);
        inPropQ.EnQue(pL);
        pL = inPropQ.DeQue<float>();
        AscendC::DataCopy(accL, pL, propElems);
        inPropQ.FreeTensor(pL);
        AscendC::PipeBarrier<PIPE_V>();
    }
    // Merge splits 1..7 into accL!
    for (uint32_t s = 1; s < MAX_310P_CORES; ++s) {
        AscendC::LocalTensor<float> pL = inPropQ.AllocTensor<float>();
        AscendC::DataCopy(pL, wsGm[rowWsBase + static_cast<uint64_t>(s) * propElems], propElems);
        inPropQ.EnQue(pL);
        pL = inPropQ.DeQue<float>();
        AscendC::DataCopy(candL, pL, propElems);
        inPropQ.FreeTensor(pL);
        AscendC::PipeBarrier<PIPE_V>();
        MergeTop512F32(accL, candL, mergeL);
    }

    // Extract top-512 block IDs
    AscendC::ProposalExtract(idxF32, accL, 32, 5);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(row520, idxF32, AscendC::RoundMode::CAST_RINT, IDX_BLOCK_TOPK);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

    int32_t kKeep = vis < static_cast<int32_t>(IDX_BLOCK_TOPK) ? vis : static_cast<int32_t>(IDX_BLOCK_TOPK);
    for (int32_t i = kKeep; i < 512; ++i) row520.SetValue(i, -1);
    row520.SetValue(512, tails[0]);
    row520.SetValue(513, tails[1]);
    row520.SetValue(514, tails[2]);
    for (int32_t i = 515; i < 520; ++i) row520.SetValue(i, -1);

    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    WritePackedIndexerRow(outGm, outRowQ, row520, r, rows, outputWidth);
}

extern "C" int launch_qsa_indexer_select_v2_fp16(
    void* stream,
    void* query,
    void* comp_cache,
    void* block_table,
    void* token_to_req,
    void* logical_positions,
    void* seq_lens,
    void* out,
    void* ws_props,
    uint32_t rows,
    uint32_t num_reqs,
    uint32_t num_heads,
    uint32_t num_pages,
    uint32_t page_size,
    uint32_t max_pages,
    uint64_t ck_stride0,
    uint64_t ck_stride1,
    uint32_t bt_stride0,
    uint32_t compress_ratio,
    uint32_t output_width,
    uint32_t skip_topk_when_all_visible,
    uint32_t enable_grouped_k) {
    if (rows == 0 || max_pages == 0 || num_pages == 0) return 0;
    if (num_heads == 0 || num_heads > 8) return -1;
    if (compress_ratio != 4 || page_size < 32 || (page_size % 32) != 0) return -1;
    if (ck_stride1 != IDX_HEAD_DIM) return -1;
    if (output_width < 515) return -1;
    if (rows > 1 && output_width < 528 && (output_width % 16) != 0) return -1;
    qsa_indexer_select_stage1_fp16_kernel<<<MAX_310P_CORES, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(query),
        reinterpret_cast<uint8_t*>(comp_cache),
        reinterpret_cast<uint8_t*>(block_table),
        reinterpret_cast<uint8_t*>(token_to_req),
        reinterpret_cast<uint8_t*>(logical_positions),
        reinterpret_cast<uint8_t*>(seq_lens),
        reinterpret_cast<uint8_t*>(out),
        reinterpret_cast<uint8_t*>(ws_props),
        rows, num_reqs, num_heads, num_pages, page_size, max_pages,
        ck_stride0, ck_stride1, bt_stride0, compress_ratio, output_width,
        skip_topk_when_all_visible, enable_grouped_k);
    if ((enable_grouped_k != 0U && rows <= IDX_MAX_DECODE_ROWS) || rows <= IDX_MAX_SHARED_ROWS) {
        uint32_t maxTotalBlocks = max_pages * page_size;
        uint32_t stage2Dim = rows < MAX_310P_CORES ? rows : MAX_310P_CORES;
        qsa_indexer_select_stage2_fp16_kernel<<<stage2Dim, nullptr, stream>>>(
            reinterpret_cast<uint8_t*>(ws_props),
            reinterpret_cast<uint8_t*>(token_to_req),
            reinterpret_cast<uint8_t*>(logical_positions),
            reinterpret_cast<uint8_t*>(seq_lens),
            reinterpret_cast<uint8_t*>(out),
            rows, num_reqs, maxTotalBlocks, compress_ratio, output_width,
            skip_topk_when_all_visible, enable_grouped_k);
    }
    return 0;
}

extern "C" int launch_qsa_indexer_select_fp16(
    void* stream,
    void* query,
    void* comp_cache,
    void* block_table,
    void* token_to_req,
    void* logical_positions,
    void* seq_lens,
    void* out,
    void* ws_props,
    uint32_t rows,
    uint32_t num_reqs,
    uint32_t num_heads,
    uint32_t num_pages,
    uint32_t page_size,
    uint32_t max_pages,
    uint64_t ck_stride0,
    uint64_t ck_stride1,
    uint32_t bt_stride0,
    uint32_t compress_ratio,
    uint32_t output_width,
    uint32_t skip_topk_when_all_visible) {
    return launch_qsa_indexer_select_v2_fp16(
        stream, query, comp_cache, block_table, token_to_req, logical_positions, seq_lens,
        out, ws_props, rows, num_reqs, num_heads, num_pages, page_size, max_pages,
        ck_stride0, ck_stride1, bt_stride0, compress_ratio, output_width,
        skip_topk_when_all_visible, 1U);
}

// ===========================================================================
// Kernel 5: Fused Online-Softmax Split-KV Paged Sparse GQA Attention (FP16)
//   - Zero intermediate GM buffers (no gathered K/V, no scores, no probs!)
//   - Dynamic on-device skipping of invalid (<0 or >=visGroups) group IDs
//   - Round-robin Split-KV across all 8 AI Cores for B=1 decode & MTP verify
//   - MTP Shared-KV Fast Path: when rows in [2..4] share a request with
//     dense visible groups (seq_len <= 2048), loads K & V ONCE into UB for
//     all 4 MTP tokens simultaneously (4x HBM bandwidth reduction!)
//   - Exact GBSA / MTP skip_topk visibility semantics & zero output on padded rows
// ===========================================================================
namespace {

constexpr uint32_t ATTN_HEAD_DIM = 256;
constexpr uint32_t ATTN_TILE_G = 8;
constexpr uint32_t ATTN_TILE_TOK = 32;  // 8 groups * 4 tokens
constexpr uint32_t ATTN_MAX_ACTIVE_HEADS = 8;  // H_q / H_kv (4 at TP=4, 8 at TP=1)
constexpr uint32_t ATTN_MAX_SHARED_ROWS = 4;
constexpr uint32_t ATTN_MAX_SPLITS = 8;
constexpr float ATTN_NEG_INF = -1e30f;

struct RowGqaMeta {
    int32_t req;
    bool validReq;
    int32_t seqLen;
    int32_t visGroups;
    int32_t tailToks[3];
    bool validTail[3];
};

__aicore__ inline RowGqaMeta ComputeRowGqaMeta(
    uint32_t row,
    const AscendC::GlobalTensor<int32_t>& ciGm,
    const AscendC::GlobalTensor<int32_t>& t2rGm,
    const AscendC::GlobalTensor<int64_t>& logPosGm,
    const AscendC::GlobalTensor<int32_t>& seqLensGm,
    uint32_t numReqs,
    uint32_t groups,
    uint32_t ciStride0) {
    RowGqaMeta m;
    int32_t req = t2rGm.GetValue(row);
    if (req < 0) req += static_cast<int32_t>(numReqs);
    m.req = req;
    m.validReq = (req >= 0) && (static_cast<uint32_t>(req) < numReqs);
    m.seqLen = m.validReq ? seqLensGm.GetValue(req) : 0;
    int64_t pos = logPosGm.GetValue(row);
    int64_t curVis = 0;
    if (m.validReq && pos >= 0 && m.seqLen > 0) {
        curVis = pos + 1;
        if (curVis > static_cast<int64_t>(m.seqLen)) curVis = static_cast<int64_t>(m.seqLen);
    }

    uint64_t ciBase = static_cast<uint64_t>(row) * ciStride0;
    bool anyTail = false;
    int64_t tailEnd = 0;
    for (uint32_t t = 0; t < 3; ++t) {
        int32_t tok = ciGm.GetValue(ciBase + groups + t);
        bool vt = m.validReq && (tok >= 0) && (tok < m.seqLen);
        m.tailToks[t] = tok;
        m.validTail[t] = vt;
        if (vt) {
            anyTail = true;
            if (static_cast<int64_t>(tok) + 1 > tailEnd) {
                tailEnd = static_cast<int64_t>(tok) + 1;
            }
        }
    }
    int64_t visible = anyTail ? tailEnd : ((curVis / 4) * 4);
    m.visGroups = static_cast<int32_t>(visible / 4);
    return m;
}

// Online-softmax update on one loaded tile of nTok (1..32) tokens in kTileL / vTileL FP16
// for heads [headStart, headStart + numActiveHeads) in qF32 / oF32 / mArr / lArr!
// Batches Exp, WholeReduceSum, and V<->S syncs across ALL numActiveHeads (only 3 syncs/tile!).
__aicore__ inline void ProcessAttentionTile32(
    AscendC::LocalTensor<half>& kTileL,
    AscendC::LocalTensor<half>& vTileL,
    AscendC::LocalTensor<float>& kvF32,
    AscendC::LocalTensor<float>& prodA,
    AscendC::LocalTensor<float>& prodB,
    AscendC::LocalTensor<float>& scoresAll,   // [16, 32] float
    AscendC::LocalTensor<float>& probsAll,    // [16, 32] float
    AscendC::LocalTensor<float>& workL,
    AscendC::LocalTensor<float>& redOut,      // [16 * 8] float (128 floats)
    AscendC::LocalTensor<float>& scalarL,     // [16] float (alpha/diff scratch)
    const AscendC::LocalTensor<float>& qF32All,
    AscendC::LocalTensor<float>& oF32All,
    float* mArr,
    float* lArr,
    uint32_t headStart,
    uint32_t numActiveHeads,
    uint32_t nTok) {
    if (nTok == 0) return;

    // 1. Cast K tile FP16 -> FP32 [nTok, 256]
    AscendC::Cast(kvF32, kTileL, AscendC::RoundMode::CAST_NONE, nTok * ATTN_HEAD_DIM);
    AscendC::PipeBarrier<PIPE_V>();

    // 2A. Compute Q @ K^T for ALL active heads (zero V<->S syncs!)
    AscendC::BinaryRepeatParams mulParams(1, 1, 1, 8, 32, 0);
    for (uint32_t h = 0; h < numActiveHeads; ++h) {
        uint32_t ah = headStart + h;
        AscendC::LocalTensor<float> qH = qF32All[ah * ATTN_HEAD_DIM];
        AscendC::LocalTensor<float> sH = scoresAll[h * ATTN_TILE_TOK];

        AscendC::Mul(prodA, kvF32[0], qH[0], 64, nTok, mulParams);
        AscendC::Mul(prodB, kvF32[64], qH[64], 64, nTok, mulParams);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(prodA, prodA, prodB, nTok * 64);
        AscendC::Mul(prodB, kvF32[128], qH[128], 64, nTok, mulParams);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(prodA, prodA, prodB, nTok * 64);
        AscendC::Mul(prodB, kvF32[192], qH[192], 64, nTok, mulParams);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(prodA, prodA, prodB, nTok * 64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(sH, prodA, 64, nTok, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
    }

    if (nTok < ATTN_TILE_TOK) {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        for (uint32_t h = 0; h < numActiveHeads; ++h) {
            for (uint32_t t = nTok; t < ATTN_TILE_TOK; ++t) {
                scoresAll.SetValue(h * ATTN_TILE_TOK + t, ATTN_NEG_INF);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    }

    // 2B. Row-wise ReduceMax for all heads (zero V<->S syncs inside loop!)
    for (uint32_t h = 0; h < numActiveHeads; ++h) {
        AscendC::ReduceMax<float>(redOut[h * 8], scoresAll[h * ATTN_TILE_TOK], workL, ATTN_TILE_TOK, false);
        AscendC::PipeBarrier<PIPE_V>();
    }

    // ONE V_S sync for ALL active heads!
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

    float newM[ATTN_MAX_ACTIVE_HEADS];
    float diffVal[ATTN_MAX_ACTIVE_HEADS];
    for (uint32_t h = 0; h < numActiveHeads; ++h) {
        uint32_t ah = headStart + h;
        float tileMax = redOut.GetValue(h * 8);
        float oldM = mArr[ah];
        float oldL = lArr[ah];
        newM[h] = (oldL > 0.0f && oldM > tileMax) ? oldM : tileMax;
        float d = (oldL > 0.0f) ? (oldM - newM[h]) : -80.0f;
        if (d < -80.0f) d = -80.0f;
        diffVal[h] = d;
        scalarL.SetValue(h, d);
    }
    for (uint32_t h = numActiveHeads; h < 16; ++h) {
        scalarL.SetValue(h, -80.0f);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

    // ONE Vector Exp for ALL heads' rescale factors alpha[h]!
    AscendC::Exp(scalarL, scalarL, 16);
    // Subtract newM[h] from each head's scores while Exp completes
    for (uint32_t h = 0; h < numActiveHeads; ++h) {
        AscendC::Adds(scoresAll[h * ATTN_TILE_TOK], scoresAll[h * ATTN_TILE_TOK], -newM[h], ATTN_TILE_TOK);
    }
    AscendC::PipeBarrier<PIPE_V>();
    // ONE Vector Exp for ALL [numActiveHeads, 32] probabilities!
    AscendC::Exp(probsAll, scoresAll, numActiveHeads * ATTN_TILE_TOK);
    AscendC::PipeBarrier<PIPE_V>();

    if (nTok < ATTN_TILE_TOK) {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        for (uint32_t h = 0; h < numActiveHeads; ++h) {
            for (uint32_t t = nTok; t < ATTN_TILE_TOK; ++t) {
                probsAll.SetValue(h * ATTN_TILE_TOK + t, 0.0f);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    }

    // ONE WholeReduceSum computes ALL numActiveHeads tileSums in 1 vector instruction!
    AscendC::WholeReduceSum(redOut, probsAll, ATTN_TILE_TOK, numActiveHeads, 1, 1, 4);

    // ONE V_S sync makes scalarL (alphas), redOut (tileSums), AND probsAll ready on Scalar!
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

    for (uint32_t h = 0; h < numActiveHeads; ++h) {
        uint32_t ah = headStart + h;
        float oldL = lArr[ah];
        float alpha = (oldL > 0.0f && diffVal[h] > -79.5f) ? scalarL.GetValue(h) : 0.0f;
        if (oldL > 0.0f) {
            AscendC::Muls(oF32All[ah * ATTN_HEAD_DIM], oF32All[ah * ATTN_HEAD_DIM], alpha, ATTN_HEAD_DIM);
        }
        lArr[ah] = oldL * alpha + redOut.GetValue(h);
        mArr[ah] = newM[h];
    }

    // 3. Cast V tile FP16 -> FP32 [nTok, 256] (overlaps with O Muls on Pipe V!)
    AscendC::Cast(kvF32, vTileL, AscendC::RoundMode::CAST_NONE, nTok * ATTN_HEAD_DIM);
    AscendC::PipeBarrier<PIPE_V>();

    // 4. Accumulate O += probs @ V (outer t, inner h -> disjoint O[h] buffers!)
    for (uint32_t t = 0; t < nTok; ++t) {
        AscendC::LocalTensor<float> vTok = kvF32[t * ATTN_HEAD_DIM];
        for (uint32_t h = 0; h < numActiveHeads; ++h) {
            uint32_t ah = headStart + h;
            float p = probsAll.GetValue(h * ATTN_TILE_TOK + t);
            AscendC::Axpy(oF32All[ah * ATTN_HEAD_DIM], vTok, p, ATTN_HEAD_DIM);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
}

// Helper: load one 4-token compressed group into kTileL[tokBase..tokBase+3] and vTileL
__aicore__ inline void LoadGroup4Tokens(
    AscendC::LocalTensor<half>& kTileL,
    AscendC::LocalTensor<half>& vTileL,
    const AscendC::GlobalTensor<half>& kGm,
    const AscendC::GlobalTensor<half>& vGm,
    uint32_t tokBase,
    uint32_t physPage,
    uint32_t gOff,
    uint32_t kvHead,
    uint64_t kStride0,
    uint64_t kStride1,
    uint64_t kStride2,
    uint64_t vStride0,
    uint64_t vStride1,
    uint64_t vStride2,
    bool contigGroup4) {
    if (contigGroup4) {
        uint64_t kOff = static_cast<uint64_t>(physPage) * kStride0 + static_cast<uint64_t>(gOff * 4) * kStride1;
        uint64_t vOff = static_cast<uint64_t>(physPage) * vStride0 + static_cast<uint64_t>(gOff * 4) * vStride1;
        AscendC::DataCopy(kTileL[tokBase * ATTN_HEAD_DIM], kGm[kOff], 4 * ATTN_HEAD_DIM);
        AscendC::DataCopy(vTileL[tokBase * ATTN_HEAD_DIM], vGm[vOff], 4 * ATTN_HEAD_DIM);
    } else {
        uint64_t kBase = static_cast<uint64_t>(physPage) * kStride0 + static_cast<uint64_t>(kvHead) * kStride2;
        uint64_t vBase = static_cast<uint64_t>(physPage) * vStride0 + static_cast<uint64_t>(kvHead) * vStride2;
        for (uint32_t o = 0; o < 4; ++o) {
            uint64_t kOff = kBase + static_cast<uint64_t>(gOff * 4 + o) * kStride1;
            uint64_t vOff = vBase + static_cast<uint64_t>(gOff * 4 + o) * vStride1;
            AscendC::DataCopy(kTileL[(tokBase + o) * ATTN_HEAD_DIM], kGm[kOff], ATTN_HEAD_DIM);
            AscendC::DataCopy(vTileL[(tokBase + o) * ATTN_HEAD_DIM], vGm[vOff], ATTN_HEAD_DIM);
        }
    }
}

// Helper: load one single token into kTileL[tokIdx] and vTileL[tokIdx]
__aicore__ inline void LoadSingleToken(
    AscendC::LocalTensor<half>& kTileL,
    AscendC::LocalTensor<half>& vTileL,
    const AscendC::GlobalTensor<half>& kGm,
    const AscendC::GlobalTensor<half>& vGm,
    uint32_t tokIdx,
    uint32_t physPage,
    uint32_t tOff,
    uint32_t kvHead,
    uint64_t kStride0,
    uint64_t kStride1,
    uint64_t kStride2,
    uint64_t vStride0,
    uint64_t vStride1,
    uint64_t vStride2) {
    uint64_t kOff = static_cast<uint64_t>(physPage) * kStride0 +
                    static_cast<uint64_t>(tOff) * kStride1 +
                    static_cast<uint64_t>(kvHead) * kStride2;
    uint64_t vOff = static_cast<uint64_t>(physPage) * vStride0 +
                    static_cast<uint64_t>(tOff) * vStride1 +
                    static_cast<uint64_t>(kvHead) * vStride2;
    AscendC::DataCopy(kTileL[tokIdx * ATTN_HEAD_DIM], kGm[kOff], ATTN_HEAD_DIM);
    AscendC::DataCopy(vTileL[tokIdx * ATTN_HEAD_DIM], vGm[vOff], ATTN_HEAD_DIM);
}

}  // namespace

// Stage 1: Online-softmax Split-KV (or direct output if numSplits == 1!)
extern "C" __global__ __aicore__ void qsa_sparse_gqa_stage1_fp16_kernel(
    __gm__ uint8_t* queryPtr,
    __gm__ uint8_t* kCachePtr,
    __gm__ uint8_t* vCachePtr,
    __gm__ uint8_t* ciPtr,
    __gm__ uint8_t* btPtr,
    __gm__ uint8_t* t2rPtr,
    __gm__ uint8_t* logPosPtr,
    __gm__ uint8_t* seqLensPtr,
    __gm__ uint8_t* outPtr,
    __gm__ uint8_t* wsOPtr,   // [rows, H_q, 8, 256] float
    __gm__ uint8_t* wsMLPtr,  // [rows, H_q, 8, 8] float (32B aligned!)
    uint32_t rows,
    uint32_t numQHeads,
    uint32_t numKVHeads,
    uint32_t numPages,
    uint32_t pageSize,
    uint32_t groups,
    uint32_t numReqs,
    uint32_t maxLogicalPages,
    uint32_t ciStride0,
    uint32_t btStride0,
    uint64_t kStride0,
    uint64_t kStride1,
    uint64_t kStride2,
    uint64_t vStride0,
    uint64_t vStride1,
    uint64_t vStride2,
    float scale,
    uint32_t defaultNumSplits) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint32_t numGroups = numQHeads / numKVHeads;
    uint32_t groupsPerPage = pageSize / 4;
    bool contigGroup4 = (numKVHeads == 1) && ((pageSize % 4) == 0) &&
                        (kStride1 == ATTN_HEAD_DIM) && (vStride1 == ATTN_HEAD_DIM);

    AscendC::GlobalTensor<half> qGm;
    AscendC::GlobalTensor<half> kGm;
    AscendC::GlobalTensor<half> vGm;
    AscendC::GlobalTensor<int32_t> ciGm;
    AscendC::GlobalTensor<int32_t> btGm;
    AscendC::GlobalTensor<int32_t> t2rGm;
    AscendC::GlobalTensor<int64_t> logPosGm;
    AscendC::GlobalTensor<int32_t> seqLensGm;
    AscendC::GlobalTensor<half> outGm;
    AscendC::GlobalTensor<float> wsOGm;
    AscendC::GlobalTensor<float> wsMLGm;

    qGm.SetGlobalBuffer((__gm__ half*)queryPtr, static_cast<uint64_t>(rows) * numQHeads * ATTN_HEAD_DIM);
    kGm.SetGlobalBuffer((__gm__ half*)kCachePtr, static_cast<uint64_t>(numPages) * kStride0);
    vGm.SetGlobalBuffer((__gm__ half*)vCachePtr, static_cast<uint64_t>(numPages) * vStride0);
    ciGm.SetGlobalBuffer((__gm__ int32_t*)ciPtr, static_cast<uint64_t>(rows) * ciStride0);
    btGm.SetGlobalBuffer((__gm__ int32_t*)btPtr, static_cast<uint64_t>(numReqs) * btStride0);
    t2rGm.SetGlobalBuffer((__gm__ int32_t*)t2rPtr, rows);
    logPosGm.SetGlobalBuffer((__gm__ int64_t*)logPosPtr, rows);
    seqLensGm.SetGlobalBuffer((__gm__ int32_t*)seqLensPtr, numReqs);
    outGm.SetGlobalBuffer((__gm__ half*)outPtr, static_cast<uint64_t>(rows) * numQHeads * ATTN_HEAD_DIM);
    wsOGm.SetGlobalBuffer((__gm__ float*)wsOPtr,
                          static_cast<uint64_t>(rows) * numQHeads * ATTN_MAX_SPLITS * ATTN_HEAD_DIM);
    wsMLGm.SetGlobalBuffer((__gm__ float*)wsMLPtr,
                           static_cast<uint64_t>(rows) * numQHeads * ATTN_MAX_SPLITS * 8);

    // Allocate UB buffers (depth-1 VECIN minimizes InitBuffer overhead on dav-m200)
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inKQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inVQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outF32Q;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outF16Q;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outMLQ;

    AscendC::TBuf<AscendC::TPosition::VECCALC> qF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> oF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> kvF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> prodABuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> prodBBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scoresBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> probsAllBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> redOutBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scalarBuf;

    pipe.InitBuffer(inQQ, 1, ATTN_HEAD_DIM * sizeof(half));
    pipe.InitBuffer(inKQ, 1, ATTN_TILE_TOK * ATTN_HEAD_DIM * sizeof(half));
    pipe.InitBuffer(inVQ, 1, ATTN_TILE_TOK * ATTN_HEAD_DIM * sizeof(half));
    pipe.InitBuffer(outF32Q, 1, ATTN_HEAD_DIM * sizeof(float));
    pipe.InitBuffer(outF16Q, 1, ATTN_HEAD_DIM * sizeof(half));
    pipe.InitBuffer(outMLQ, 1, 8 * sizeof(float));

    pipe.InitBuffer(qF32Buf, ATTN_MAX_ACTIVE_HEADS * ATTN_HEAD_DIM * sizeof(float));
    pipe.InitBuffer(oF32Buf, ATTN_MAX_ACTIVE_HEADS * ATTN_HEAD_DIM * sizeof(float));
    pipe.InitBuffer(kvF32Buf, ATTN_TILE_TOK * ATTN_HEAD_DIM * sizeof(float));
    pipe.InitBuffer(prodABuf, ATTN_TILE_TOK * 64 * sizeof(float));
    pipe.InitBuffer(prodBBuf, ATTN_TILE_TOK * 64 * sizeof(float));
    pipe.InitBuffer(scoresBuf, ATTN_MAX_ACTIVE_HEADS * ATTN_TILE_TOK * sizeof(float));
    pipe.InitBuffer(probsAllBuf, ATTN_MAX_ACTIVE_HEADS * ATTN_TILE_TOK * sizeof(float));
    pipe.InitBuffer(workBuf, WORK_FLOATS * sizeof(float));
    pipe.InitBuffer(redOutBuf, ATTN_MAX_ACTIVE_HEADS * 8 * sizeof(float));
    pipe.InitBuffer(scalarBuf, 16 * sizeof(float));

    AscendC::LocalTensor<float> qF32All = qF32Buf.Get<float>();
    AscendC::LocalTensor<float> oF32All = oF32Buf.Get<float>();
    AscendC::LocalTensor<float> kvF32 = kvF32Buf.Get<float>();
    AscendC::LocalTensor<float> prodA = prodABuf.Get<float>();
    AscendC::LocalTensor<float> prodB = prodBBuf.Get<float>();
    AscendC::LocalTensor<float> scores = scoresBuf.Get<float>();
    AscendC::LocalTensor<float> probsAll = probsAllBuf.Get<float>();
    AscendC::LocalTensor<float> workL = workBuf.Get<float>();
    AscendC::LocalTensor<float> redOut = redOutBuf.Get<float>();
    AscendC::LocalTensor<float> scalarL = scalarBuf.Get<float>();

    float mArr[ATTN_MAX_ACTIVE_HEADS];
    float lArr[ATTN_MAX_ACTIVE_HEADS];

    // General Split-KV Paged Sparse GQA with software-pipelined depth-2 MTE2/Vector overlap!
    uint32_t totalKVTasks = rows * numKVHeads;
    uint32_t totalWork = totalKVTasks * defaultNumSplits;
    if (blockIdx >= totalWork) return;

    for (uint32_t task = blockIdx; task < totalWork; task += blockNum) {
        uint32_t kvTask = task / defaultNumSplits;
        uint32_t splitId = task % defaultNumSplits;
        uint32_t r = kvTask / numKVHeads;
        uint32_t kvH = kvTask % numKVHeads;
        uint32_t qHeadBase = kvH * numGroups;

        RowGqaMeta meta = ComputeRowGqaMeta(r, ciGm, t2rGm, logPosGm, seqLensGm, numReqs, groups, ciStride0);

        // Init Q, O, m, l
        for (uint32_t h = 0; h < numGroups; ++h) {
            AscendC::LocalTensor<half> qL = inQQ.AllocTensor<half>();
            AscendC::DataCopy(qL, qGm[(static_cast<uint64_t>(r) * numQHeads + qHeadBase + h) * ATTN_HEAD_DIM], ATTN_HEAD_DIM);
            inQQ.EnQue(qL);
            qL = inQQ.DeQue<half>();
            AscendC::Cast(qF32All[h * ATTN_HEAD_DIM], qL, AscendC::RoundMode::CAST_NONE, ATTN_HEAD_DIM);
            inQQ.FreeTensor(qL);
            mArr[h] = ATTN_NEG_INF;
            lArr[h] = 0.0f;
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(qF32All, qF32All, scale, numGroups * ATTN_HEAD_DIM);
        AscendC::Duplicate<float>(oF32All, 0.0f, numGroups * ATTN_HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();

        if (meta.validReq) {
            uint64_t ciBase = static_cast<uint64_t>(r) * ciStride0;
            uint64_t btBase = static_cast<uint64_t>(meta.req) * btStride0;

            // Round-robin stride across splits for automatic load balancing on short seqs!
            uint32_t j = splitId;
            while (j < groups) {
                AscendC::LocalTensor<half> kTileL = inKQ.AllocTensor<half>();
                AscendC::LocalTensor<half> vTileL = inVQ.AllocTensor<half>();
                uint32_t nTok = 0;
                while (j < groups && nTok + 4 <= ATTN_TILE_TOK) {
                    int32_t gId = ciGm.GetValue(ciBase + j);
                    j += defaultNumSplits;
                    if (gId < 0 || gId >= meta.visGroups) continue;
                    uint32_t lPage = static_cast<uint32_t>(gId) / groupsPerPage;
                    uint32_t gOff = static_cast<uint32_t>(gId) % groupsPerPage;
                    if (lPage >= maxLogicalPages) continue;
                    int32_t pPage = btGm.GetValue(btBase + lPage);
                    if (pPage < 0 || static_cast<uint32_t>(pPage) >= numPages) continue;
                    LoadGroup4Tokens(kTileL, vTileL, kGm, vGm, nTok, static_cast<uint32_t>(pPage), gOff, kvH,
                                     kStride0, kStride1, kStride2, vStride0, vStride1, vStride2, contigGroup4);
                    nTok += 4;
                }
                if (nTok > 0) {
                    inKQ.EnQue(kTileL);
                    inVQ.EnQue(vTileL);
                    kTileL = inKQ.DeQue<half>();
                    vTileL = inVQ.DeQue<half>();
                    ProcessAttentionTile32(
                        kTileL, vTileL, kvF32, prodA, prodB, scores, probsAll, workL, redOut, scalarL,
                        qF32All, oF32All, mArr, lArr, 0, numGroups, nTok);
                }
                inKQ.FreeTensor(kTileL);
                inVQ.FreeTensor(vTileL);
            }

            // Process up to 3 residual tail tokens on split 0 ONLY
            if (splitId == 0) {
                AscendC::LocalTensor<half> kTileL = inKQ.AllocTensor<half>();
                AscendC::LocalTensor<half> vTileL = inVQ.AllocTensor<half>();
                uint32_t nTok = 0;
                for (uint32_t t = 0; t < 3; ++t) {
                    if (!meta.validTail[t]) continue;
                    uint32_t tok = static_cast<uint32_t>(meta.tailToks[t]);
                    uint32_t lPage = tok / pageSize;
                    uint32_t tOff = tok % pageSize;
                    if (lPage >= maxLogicalPages) continue;
                    int32_t pPage = btGm.GetValue(btBase + lPage);
                    if (pPage < 0 || static_cast<uint32_t>(pPage) >= numPages) continue;
                    LoadSingleToken(kTileL, vTileL, kGm, vGm, nTok, static_cast<uint32_t>(pPage), tOff, kvH,
                                    kStride0, kStride1, kStride2, vStride0, vStride1, vStride2);
                    nTok += 1;
                }
                if (nTok > 0) {
                    inKQ.EnQue(kTileL);
                    inVQ.EnQue(vTileL);
                    kTileL = inKQ.DeQue<half>();
                    vTileL = inVQ.DeQue<half>();
                    ProcessAttentionTile32(
                        kTileL, vTileL, kvF32, prodA, prodB, scores, probsAll, workL, redOut, scalarL,
                        qF32All, oF32All, mArr, lArr, 0, numGroups, nTok);
                }
                inKQ.FreeTensor(kTileL);
                inVQ.FreeTensor(vTileL);
            }
        }

        if (defaultNumSplits == 1) {
            // Direct final output write (NO Stage 2 needed!)
            for (uint32_t h = 0; h < numGroups; ++h) {
                AscendC::LocalTensor<float> oH = oF32All[h * ATTN_HEAD_DIM];
                if (lArr[h] > 0.0f) {
                    AscendC::Muls(oH, oH, 1.0f / lArr[h], ATTN_HEAD_DIM);
                    AscendC::PipeBarrier<PIPE_V>();
                } else {
                    AscendC::Duplicate<float>(oH, 0.0f, ATTN_HEAD_DIM);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::LocalTensor<half> oOutL = outF16Q.AllocTensor<half>();
                AscendC::Cast(oOutL, oH, AscendC::RoundMode::CAST_NONE, ATTN_HEAD_DIM);
                outF16Q.EnQue(oOutL);
                oOutL = outF16Q.DeQue<half>();
                AscendC::DataCopy(outGm[(static_cast<uint64_t>(r) * numQHeads + qHeadBase + h) * ATTN_HEAD_DIM],
                                  oOutL, ATTN_HEAD_DIM);
                outF16Q.FreeTensor(oOutL);
            }
        } else {
            // Write partial O and (m, l) to workspace for Stage 2 merge
            for (uint32_t h = 0; h < numGroups; ++h) {
                uint64_t slotIdx = (static_cast<uint64_t>(r) * numQHeads + qHeadBase + h) * ATTN_MAX_SPLITS + splitId;

                AscendC::LocalTensor<float> oOutL = outF32Q.AllocTensor<float>();
                AscendC::DataCopy(oOutL, oF32All[h * ATTN_HEAD_DIM], ATTN_HEAD_DIM);
                outF32Q.EnQue(oOutL);
                oOutL = outF32Q.DeQue<float>();
                AscendC::DataCopy(wsOGm[slotIdx * ATTN_HEAD_DIM], oOutL, ATTN_HEAD_DIM);
                outF32Q.FreeTensor(oOutL);

                AscendC::LocalTensor<float> mlL = outMLQ.AllocTensor<float>();
                mlL.SetValue(0, mArr[h]);
                mlL.SetValue(1, lArr[h]);
                mlL.SetValue(2, static_cast<float>(static_cast<int32_t>(defaultNumSplits)));
                for (uint32_t z = 3; z < 8; ++z) mlL.SetValue(z, 0.0f);
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
                outMLQ.EnQue(mlL);
                mlL = outMLQ.DeQue<float>();
                AscendC::DataCopy(wsMLGm[slotIdx * 8], mlL, 8);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
                outMLQ.FreeTensor(mlL);
            }
        }
    }
}

// Stage 2: Log-sum-exp Split-KV Merge -> FP16 output
extern "C" __global__ __aicore__ void qsa_sparse_gqa_stage2_fp16_kernel(
    __gm__ uint8_t* wsOPtr,
    __gm__ uint8_t* wsMLPtr,
    __gm__ uint8_t* ciPtr,
    __gm__ uint8_t* t2rPtr,
    __gm__ uint8_t* logPosPtr,
    __gm__ uint8_t* seqLensPtr,
    __gm__ uint8_t* outPtr,
    uint32_t rows,
    uint32_t numQHeads,
    uint32_t numKVHeads,
    uint32_t pageSize,
    uint64_t kStride1,
    uint64_t vStride1,
    uint32_t numReqs,
    uint32_t groups,
    uint32_t ciStride0,
    uint32_t defaultNumSplits) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint32_t totalTasks = rows * numQHeads;
    if (blockIdx >= totalTasks) return;

    uint32_t numGroups = numQHeads / numKVHeads;

    AscendC::GlobalTensor<int32_t> ciGm;
    AscendC::GlobalTensor<int32_t> t2rGm;
    AscendC::GlobalTensor<int64_t> logPosGm;
    AscendC::GlobalTensor<int32_t> seqLensGm;
    AscendC::GlobalTensor<float> wsOGm;
    AscendC::GlobalTensor<float> wsMLGm;
    AscendC::GlobalTensor<half> outGm;

    ciGm.SetGlobalBuffer((__gm__ int32_t*)ciPtr, static_cast<uint64_t>(rows) * ciStride0);
    t2rGm.SetGlobalBuffer((__gm__ int32_t*)t2rPtr, rows);
    logPosGm.SetGlobalBuffer((__gm__ int64_t*)logPosPtr, rows);
    seqLensGm.SetGlobalBuffer((__gm__ int32_t*)seqLensPtr, numReqs);
    wsOGm.SetGlobalBuffer((__gm__ float*)wsOPtr,
                          static_cast<uint64_t>(rows) * numQHeads * ATTN_MAX_SPLITS * ATTN_HEAD_DIM);
    wsMLGm.SetGlobalBuffer((__gm__ float*)wsMLPtr,
                           static_cast<uint64_t>(rows) * numQHeads * ATTN_MAX_SPLITS * 8);
    outGm.SetGlobalBuffer((__gm__ half*)outPtr, static_cast<uint64_t>(rows) * numQHeads * ATTN_HEAD_DIM);

    // Read activeSplits directly from Stage 1's wsML[0, 2] (ZERO compact_indices re-scan!)
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inOQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inMLQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> accBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scalarBuf;

    pipe.InitBuffer(inOQ, 1, ATTN_HEAD_DIM * sizeof(float));
    pipe.InitBuffer(inMLQ, 1, ATTN_MAX_SPLITS * 8 * sizeof(float));
    pipe.InitBuffer(outQ, 1, ATTN_HEAD_DIM * sizeof(half));
    pipe.InitBuffer(accBuf, ATTN_HEAD_DIM * sizeof(float));
    pipe.InitBuffer(scalarBuf, SCALAR_FLOATS * sizeof(float));

    AscendC::LocalTensor<float> accL = accBuf.Get<float>();
    AscendC::LocalTensor<float> scalarL = scalarBuf.Get<float>();
    AscendC::Duplicate<float>(scalarL, 1.0f, SCALAR_FLOATS);
    AscendC::PipeBarrier<PIPE_V>();

    for (uint32_t task = blockIdx; task < totalTasks; task += blockNum) {
        uint64_t baseSlot = static_cast<uint64_t>(task) * ATTN_MAX_SPLITS;

        // Load all ATTN_MAX_SPLITS (m, l, activeSplits) entries in one 256B DataCopy
        AscendC::LocalTensor<float> mlL = inMLQ.AllocTensor<float>();
        AscendC::DataCopy(mlL, wsMLGm[baseSlot * 8], ATTN_MAX_SPLITS * 8);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        inMLQ.EnQue(mlL);
        mlL = inMLQ.DeQue<float>();

        uint32_t activeSplits = static_cast<uint32_t>(static_cast<int32_t>(mlL.GetValue(2) + 0.5f));
        if (activeSplits == 0 || activeSplits > ATTN_MAX_SPLITS) activeSplits = defaultNumSplits;

        float ms[ATTN_MAX_SPLITS];
        float ls[ATTN_MAX_SPLITS];
        float mGlobal = ATTN_NEG_INF;
        bool anyValid = false;
        for (uint32_t s = 0; s < activeSplits; ++s) {
            ms[s] = mlL.GetValue(s * 8 + 0);
            ls[s] = mlL.GetValue(s * 8 + 1);
            if (ls[s] > 0.0f) {
                if (!anyValid || ms[s] > mGlobal) mGlobal = ms[s];
                anyValid = true;
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        inMLQ.FreeTensor(mlL);

        AscendC::Duplicate<float>(accL, 0.0f, ATTN_HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();

        if (anyValid) {
            float lGlobal = 0.0f;
            for (uint32_t s = 0; s < activeSplits; ++s) {
                if (ls[s] <= 0.0f) continue;
                float w = ComputeScalarExpF32(ms[s] - mGlobal, scalarL);
                lGlobal += ls[s] * w;

                AscendC::LocalTensor<float> pO = inOQ.AllocTensor<float>();
                AscendC::DataCopy(pO, wsOGm[(baseSlot + s) * ATTN_HEAD_DIM], ATTN_HEAD_DIM);
                inOQ.EnQue(pO);
                pO = inOQ.DeQue<float>();
                AscendC::Axpy(accL, pO, w, ATTN_HEAD_DIM);
                AscendC::PipeBarrier<PIPE_V>();
                inOQ.FreeTensor(pO);
            }
            if (lGlobal > 0.0f) {
                AscendC::Muls(accL, accL, 1.0f / lGlobal, ATTN_HEAD_DIM);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }

        AscendC::LocalTensor<half> oOutL = outQ.AllocTensor<half>();
        AscendC::Cast(oOutL, accL, AscendC::RoundMode::CAST_NONE, ATTN_HEAD_DIM);
        outQ.EnQue(oOutL);
        oOutL = outQ.DeQue<half>();
        AscendC::DataCopy(outGm[static_cast<uint64_t>(task) * ATTN_HEAD_DIM], oOutL, ATTN_HEAD_DIM);
        outQ.FreeTensor(oOutL);
    }
}

extern "C" int launch_qsa_sparse_gqa_fp16(
    void* stream,
    void* query,
    void* k_cache,
    void* v_cache,
    void* compact_indices,
    void* block_table,
    void* token_to_req,
    void* logical_positions,
    void* seq_lens,
    void* output,
    void* ws_o,
    void* ws_ml,
    uint32_t rows,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t num_pages,
    uint32_t page_size,
    uint32_t groups,
    uint32_t num_reqs,
    uint32_t max_logical_pages,
    uint32_t ci_stride0,
    uint32_t bt_stride0,
    uint64_t k_stride0,
    uint64_t k_stride1,
    uint64_t k_stride2,
    uint64_t v_stride0,
    uint64_t v_stride1,
    uint64_t v_stride2,
    float scale) {
    if (rows == 0 || num_q_heads == 0 || num_kv_heads == 0) return 0;
    if ((num_q_heads % num_kv_heads) != 0 || (num_q_heads / num_kv_heads) > ATTN_MAX_ACTIVE_HEADS) return -1;
    if (page_size < 4 || (page_size % 4) != 0 || num_pages == 0 || num_reqs == 0) return -1;
    uint32_t totalKV = rows * num_kv_heads;
    // Choose static split count so all 8 AI Cores are busy for B=1 decode & MTP verify!
    uint32_t defaultNumSplits = 1;
    if (totalKV < MAX_310P_CORES) {
        defaultNumSplits = MAX_310P_CORES / totalKV;
        if (defaultNumSplits > ATTN_MAX_SPLITS) defaultNumSplits = ATTN_MAX_SPLITS;
    }
    uint32_t stage1BlockDim = (totalKV * defaultNumSplits) < MAX_310P_CORES
        ? (totalKV * defaultNumSplits)
        : MAX_310P_CORES;

    qsa_sparse_gqa_stage1_fp16_kernel<<<stage1BlockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(query),
        reinterpret_cast<uint8_t*>(k_cache),
        reinterpret_cast<uint8_t*>(v_cache),
        reinterpret_cast<uint8_t*>(compact_indices),
        reinterpret_cast<uint8_t*>(block_table),
        reinterpret_cast<uint8_t*>(token_to_req),
        reinterpret_cast<uint8_t*>(logical_positions),
        reinterpret_cast<uint8_t*>(seq_lens),
        reinterpret_cast<uint8_t*>(output),
        reinterpret_cast<uint8_t*>(ws_o),
        reinterpret_cast<uint8_t*>(ws_ml),
        rows, num_q_heads, num_kv_heads, num_pages, page_size, groups,
        num_reqs, max_logical_pages, ci_stride0, bt_stride0,
        k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2,
        scale, defaultNumSplits);

    if (defaultNumSplits > 1) {
        uint32_t stage2Tasks = rows * num_q_heads;
        uint32_t stage2BlockDim = stage2Tasks < MAX_310P_CORES ? stage2Tasks : MAX_310P_CORES;
        qsa_sparse_gqa_stage2_fp16_kernel<<<stage2BlockDim, nullptr, stream>>>(
            reinterpret_cast<uint8_t*>(ws_o),
            reinterpret_cast<uint8_t*>(ws_ml),
            reinterpret_cast<uint8_t*>(compact_indices),
            reinterpret_cast<uint8_t*>(token_to_req),
            reinterpret_cast<uint8_t*>(logical_positions),
            reinterpret_cast<uint8_t*>(seq_lens),
            reinterpret_cast<uint8_t*>(output),
            rows, num_q_heads, num_kv_heads, page_size, k_stride1, v_stride1,
            num_reqs, groups, ci_stride0, defaultNumSplits);
    }
    return 0;
}

// ===========================================================================
// Kernel 6: Fused QSA Metadata Builder (replaces ~45 PyTorch/AICPU ops/call!)
//   Single-core single-launch exact replacement for _build_qsa_metadata_torch:
//   computes token_to_req, logical_positions, visible_blocks, optional
//   slot_mapping (circular or compressed), and optional k_work_metadata.
//   Uses 32B-aligned UB->GM DataCopy tiles (host ABI asserts buffer capacity).
// ===========================================================================
namespace {

constexpr uint32_t META_TILE_T = 64;   // 64 int32 = 256B, 64 int64 = 512B (32B aligned)
constexpr uint32_t META_TILE_W = 64;   // 64 work items * 2 int32 = 512B (32B aligned)

__aicore__ inline int64_t FloorDiv64(int64_t a, int64_t b) {
    int64_t q = a / b;
    int64_t r = a % b;
    if (r < 0) q -= 1;
    return q;
}

__aicore__ inline int64_t FloorMod64(int64_t a, int64_t b) {
    int64_t r = a % b;
    if (r < 0) r += b;
    return r;
}

__aicore__ inline void FlushKWorkTile(
    AscendC::GlobalTensor<int32_t>& kwGm,
    AscendC::LocalTensor<int32_t>& kwL,
    uint32_t& tileStart,
    uint32_t& tilePos,
    uint32_t count) {
    uint32_t elems = count * 2U;
    uint32_t alignedElems = ((elems + 7U) / 8U) * 8U;
    for (uint32_t k = elems; k < alignedElems; ++k) {
        kwL.SetValue(k, -1);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
    AscendC::DataCopy(kwGm[tileStart * 2U], kwL, alignedElems);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
    tileStart += count;
    tilePos = 0U;
}

}  // namespace

extern "C" __global__ __aicore__ void qsa_build_metadata_310p_kernel(
    __gm__ uint8_t* qslPtr,
    __gm__ uint8_t* seqLensPtr,
    __gm__ uint8_t* commonSlotPtr,
    __gm__ uint8_t* btPtr,
    __gm__ uint8_t* t2rOutPtr,
    __gm__ uint8_t* logPosOutPtr,
    __gm__ uint8_t* visOutPtr,
    __gm__ uint8_t* slotOutPtr,
    __gm__ uint8_t* kWorkOutPtr,
    uint32_t numReqs,
    uint32_t numMappedTokens,
    uint32_t numTokens,
    uint32_t btStride0,
    uint32_t btCols,
    uint32_t storageBlockSize,
    uint32_t compressRatio,
    uint32_t circularBufferSize,
    uint32_t writeSlotMapping,
    uint32_t maxKWork) {
    if (AscendC::GetBlockIdx() != 0) return;

    AscendC::GlobalTensor<int32_t> qslGm;
    AscendC::GlobalTensor<int32_t> seqGm;
    AscendC::GlobalTensor<int64_t> cSlotGm;
    AscendC::GlobalTensor<int32_t> btGm;
    AscendC::GlobalTensor<int32_t> t2rGm;
    AscendC::GlobalTensor<int64_t> lpGm;
    AscendC::GlobalTensor<int32_t> visGm;
    AscendC::GlobalTensor<int64_t> slotGm;
    AscendC::GlobalTensor<int32_t> kwGm;

    uint32_t alignedT32 = ((numTokens + 7U) / 8U) * 8U;
    uint32_t alignedT64 = ((numTokens + 3U) / 4U) * 4U;

    if (numReqs > 0U) {
        qslGm.SetGlobalBuffer((__gm__ int32_t*)qslPtr, numReqs + 1U);
        seqGm.SetGlobalBuffer((__gm__ int32_t*)seqLensPtr, numReqs);
    }
    if (commonSlotPtr != nullptr && numTokens > 0U) {
        cSlotGm.SetGlobalBuffer((__gm__ int64_t*)commonSlotPtr, numTokens);
    }
    if (btPtr != nullptr && btCols > 0U && numReqs > 0U) {
        btGm.SetGlobalBuffer((__gm__ int32_t*)btPtr, static_cast<uint64_t>(numReqs) * btStride0);
    }
    if (numTokens > 0U) {
        t2rGm.SetGlobalBuffer((__gm__ int32_t*)t2rOutPtr, alignedT32);
        lpGm.SetGlobalBuffer((__gm__ int64_t*)logPosOutPtr, alignedT64);
        visGm.SetGlobalBuffer((__gm__ int32_t*)visOutPtr, alignedT32);
        if (writeSlotMapping != 0U) {
            slotGm.SetGlobalBuffer((__gm__ int64_t*)slotOutPtr, alignedT64);
        }
    }
    if (maxKWork > 0U && kWorkOutPtr != nullptr) {
        uint32_t alignedW2 = ((maxKWork * 2U + 7U) / 8U) * 8U;
        kwGm.SetGlobalBuffer((__gm__ int32_t*)kWorkOutPtr, alignedW2);
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> t2rBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> lpBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> visBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> slotBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> kwBuf;

    pipe.InitBuffer(t2rBuf, META_TILE_T * sizeof(int32_t));
    pipe.InitBuffer(lpBuf, META_TILE_T * sizeof(int64_t));
    pipe.InitBuffer(visBuf, META_TILE_T * sizeof(int32_t));
    pipe.InitBuffer(slotBuf, META_TILE_T * sizeof(int64_t));
    pipe.InitBuffer(kwBuf, META_TILE_W * 2U * sizeof(int32_t));

    AscendC::LocalTensor<int32_t> t2rL = t2rBuf.Get<int32_t>();
    AscendC::LocalTensor<int64_t> lpL = lpBuf.Get<int64_t>();
    AscendC::LocalTensor<int32_t> visL = visBuf.Get<int32_t>();
    AscendC::LocalTensor<int64_t> slotL = slotBuf.Get<int64_t>();
    AscendC::LocalTensor<int32_t> kwL = kwBuf.Get<int32_t>();

    int64_t compRatio64 = static_cast<int64_t>(compressRatio);
    int64_t storBlk64 = static_cast<int64_t>(storageBlockSize);
    int64_t circ64 = static_cast<int64_t>(circularBufferSize);
    int32_t numReqsI32 = static_cast<int32_t>(numReqs);

    // 1. Per-token metadata in 64-token tiles (monotonic request cursor O(T + R)!)
    int32_t curReq = 0;
    int32_t curStart = (numReqs > 0U) ? qslGm.GetValue(0) : 0;
    int32_t curEnd = (numReqs > 0U) ? qslGm.GetValue(1) : 0;
    int32_t curSeq = (numReqs > 0U) ? seqGm.GetValue(0) : 0;

    for (uint32_t base = 0U; base < numTokens; base += META_TILE_T) {
        uint32_t cnt = numTokens - base;
        if (cnt > META_TILE_T) cnt = META_TILE_T;
        uint32_t cnt32 = ((cnt + 7U) / 8U) * 8U;
        uint32_t cnt64 = ((cnt + 3U) / 4U) * 4U;

        for (uint32_t j = 0U; j < cnt; ++j) {
            uint32_t tok = base + j;
            bool mapped = (tok < numMappedTokens) && (numReqs > 0U);
            int32_t req = 0;
            int64_t logPos = -1;
            int32_t vis = 0;
            int64_t slot = -1;

            if (mapped) {
                int32_t tokI = static_cast<int32_t>(tok);
                while (curReq + 1 < numReqsI32 && curEnd <= tokI) {
                    ++curReq;
                    curStart = curEnd;
                    curEnd = qslGm.GetValue(static_cast<uint32_t>(curReq + 1));
                    curSeq = seqGm.GetValue(static_cast<uint32_t>(curReq));
                }
                req = curReq;
                int32_t qLen = curEnd - curStart;
                logPos = (static_cast<int64_t>(curSeq) - static_cast<int64_t>(qLen)) +
                         static_cast<int64_t>(tokI - curStart);
                int64_t v1 = FloorDiv64(logPos + 1, compRatio64);
                int64_t v2 = FloorDiv64(static_cast<int64_t>(curSeq), compRatio64);
                int64_t vmin = (v1 < v2) ? v1 : v2;
                if (vmin < 0) vmin = 0;
                vis = static_cast<int32_t>(vmin);

                if (writeSlotMapping != 0U) {
                    if (circularBufferSize > 0U) {
                        bool ok = (logPos >= 0) &&
                                  (static_cast<int64_t>(tokI) + circ64 >= static_cast<int64_t>(curEnd)) &&
                                  (btPtr != nullptr) &&
                                  (btCols > 0U);
                        if (ok) {
                            int32_t phys = btGm.GetValue(static_cast<uint64_t>(req) * btStride0);
                            if (phys > 0) {
                                slot = static_cast<int64_t>(phys) * circ64 + FloorMod64(logPos, circ64);
                            }
                        }
                    } else if (compressRatio != 1U) {
                        int64_t clampedPos = (logPos > 0) ? logPos : 0;
                        int64_t compPos = clampedPos / compRatio64;
                        int64_t logBlk = compPos / storBlk64;
                        bool ok = (logPos >= 0) &&
                                  (((logPos + 1) % compRatio64) == 0) &&
                                  (btPtr != nullptr) &&
                                  (logBlk >= 0) &&
                                  (logBlk < static_cast<int64_t>(btCols));
                        if (ok) {
                            int32_t phys = btGm.GetValue(
                                static_cast<uint64_t>(req) * btStride0 + static_cast<uint64_t>(logBlk));
                            int64_t cSlot = (commonSlotPtr != nullptr) ? cSlotGm.GetValue(tok) : 0;
                            if (phys >= 0 && cSlot >= 0) {
                                slot = static_cast<int64_t>(phys) * storBlk64 + (compPos % storBlk64);
                            }
                        }
                    }
                }
            } else {
                // Padded token: token_to_req = 0, logical_positions = -1, visible_blocks = 0, slot = -1
                req = 0;
                logPos = -1;
                vis = 0;
                slot = -1;
            }

            t2rL.SetValue(j, req);
            lpL.SetValue(j, logPos);
            visL.SetValue(j, vis);
            if (writeSlotMapping != 0U) {
                slotL.SetValue(j, slot);
            }
        }
        for (uint32_t j = cnt; j < cnt32; ++j) {
            t2rL.SetValue(j, 0);
            visL.SetValue(j, 0);
        }
        for (uint32_t j = cnt; j < cnt64; ++j) {
            lpL.SetValue(j, -1);
            if (writeSlotMapping != 0U) slotL.SetValue(j, -1);
        }

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopy(t2rGm[base], t2rL, cnt32);
        AscendC::DataCopy(lpGm[base], lpL, cnt64);
        AscendC::DataCopy(visGm[base], visL, cnt32);
        if (writeSlotMapping != 0U) {
            AscendC::DataCopy(slotGm[base], slotL, cnt64);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    }

    // 2. Optional k_work_metadata [maxKWork, 2] int32
    if (maxKWork > 0U && kWorkOutPtr != nullptr) {
        uint32_t wEmitted = 0U;
        uint32_t tileStart = 0U;
        uint32_t tilePos = 0U;

        for (uint32_t r = 0U; r < numReqs && wEmitted < maxKWork; ++r) {
            int32_t qStart = qslGm.GetValue(r);
            int32_t qEnd = qslGm.GetValue(r + 1U);
            int32_t qLen = qEnd - qStart;
            if (qLen <= 0) continue;
            int32_t seqLen = seqGm.GetValue(r);
            int64_t chunkStart = static_cast<int64_t>(seqLen) - static_cast<int64_t>(qLen);
            int64_t nGroups = FloorDiv64(static_cast<int64_t>(seqLen), compRatio64) -
                              FloorDiv64(chunkStart, compRatio64);
            int32_t nWork = (nGroups > 1) ? static_cast<int32_t>(nGroups) : 1;
            for (int32_t loc = 0; loc < nWork && wEmitted < maxKWork; ++loc) {
                kwL.SetValue(tilePos * 2U, static_cast<int32_t>(r));
                kwL.SetValue(tilePos * 2U + 1U, loc);
                ++tilePos;
                ++wEmitted;
                if (tilePos == META_TILE_W) {
                    FlushKWorkTile(kwGm, kwL, tileStart, tilePos, META_TILE_W);
                }
            }
        }
        while (wEmitted < maxKWork) {
            kwL.SetValue(tilePos * 2U, -1);
            kwL.SetValue(tilePos * 2U + 1U, -1);
            ++tilePos;
            ++wEmitted;
            if (tilePos == META_TILE_W) {
                FlushKWorkTile(kwGm, kwL, tileStart, tilePos, META_TILE_W);
            }
        }
        if (tilePos > 0U) {
            FlushKWorkTile(kwGm, kwL, tileStart, tilePos, tilePos);
        }
    }
}

extern "C" int launch_qsa_build_metadata_310p(
    void* stream,
    void* query_start_loc,
    void* seq_lens,
    void* common_slot_mapping,
    void* block_table,
    void* token_to_req_out,
    void* logical_positions_out,
    void* visible_blocks_out,
    void* slot_mapping_out,
    void* k_work_metadata_out,
    uint32_t num_reqs,
    uint32_t num_mapped_tokens,
    uint32_t num_tokens,
    uint32_t out_buf_cap,
    uint32_t bt_stride0,
    uint32_t bt_cols,
    uint32_t storage_block_size,
    uint32_t compress_ratio,
    uint32_t circular_buffer_size,
    uint32_t write_slot_mapping,
    uint32_t max_k_work,
    uint32_t k_work_cap) {
    if (num_tokens == 0U && (max_k_work == 0U || k_work_metadata_out == nullptr)) return 0;
    if (compress_ratio == 0U || storage_block_size == 0U) return -1;
    if (num_reqs > 0U && (query_start_loc == nullptr || seq_lens == nullptr)) return -1;
    if (num_tokens > 0U) {
        uint32_t alignedT32 = ((num_tokens + 7U) / 8U) * 8U;
        if (out_buf_cap < alignedT32) return -1;
        if (token_to_req_out == nullptr ||
            logical_positions_out == nullptr ||
            visible_blocks_out == nullptr ||
            (reinterpret_cast<uintptr_t>(token_to_req_out) & 31U) != 0U ||
            (reinterpret_cast<uintptr_t>(logical_positions_out) & 31U) != 0U ||
            (reinterpret_cast<uintptr_t>(visible_blocks_out) & 31U) != 0U) {
            return -1;
        }
        if (write_slot_mapping != 0U &&
            (slot_mapping_out == nullptr || (reinterpret_cast<uintptr_t>(slot_mapping_out) & 31U) != 0U)) {
            return -1;
        }
    }
    if (max_k_work > 0U && k_work_metadata_out != nullptr) {
        uint32_t alignedW = ((max_k_work + 3U) / 4U) * 4U;
        if (k_work_cap < alignedW) return -1;
        if ((reinterpret_cast<uintptr_t>(k_work_metadata_out) & 31U) != 0U) {
            return -1;
        }
    }

    qsa_build_metadata_310p_kernel<<<1, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(query_start_loc),
        reinterpret_cast<uint8_t*>(seq_lens),
        reinterpret_cast<uint8_t*>(common_slot_mapping),
        reinterpret_cast<uint8_t*>(block_table),
        reinterpret_cast<uint8_t*>(token_to_req_out),
        reinterpret_cast<uint8_t*>(logical_positions_out),
        reinterpret_cast<uint8_t*>(visible_blocks_out),
        reinterpret_cast<uint8_t*>(slot_mapping_out),
        reinterpret_cast<uint8_t*>(k_work_metadata_out),
        num_reqs,
        num_mapped_tokens,
        num_tokens,
        bt_stride0,
        bt_cols,
        storage_block_size,
        compress_ratio,
        circular_buffer_size,
        write_slot_mapping,
        max_k_work);
    return 0;
}

// ===========================================================================
// Kernel 7–9: Fused MTP QSA Draft-Decode Control & Metadata Kernels
//   Replaces per-step host slot_mapping + 3x _build_qsa_metadata_torch +
//   _sync_captured_metadata_tensors (~35 eager ops) + update_draft_inputs_cpu
//   (AICPU index_put_ + 8 eager ops) + _prepare_decode_inputs (11 eager ops)
//   with 3 single-launch, zero-32B-spill Ascend C++ kernels!
// ===========================================================================
namespace {

template <typename T>
__aicore__ inline void FlushScalarRange(AscendC::GlobalTensor<T>& gm, uint32_t count) {
    if (count == 0U) return;
    constexpr uint32_t ELEMS_PER_LINE = 64U / static_cast<uint32_t>(sizeof(T));
    for (uint32_t i = 0U; i < count; i += ELEMS_PER_LINE) {
        AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::SINGLE_CACHE_LINE>(gm[i]);
    }
    AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::SINGLE_CACHE_LINE>(gm[count - 1U]);
}

}  // namespace

// ---------------------------------------------------------------------------
// Kernel 7: Fused Single-Step MTP QSA Draft Metadata + Slot-Mapping Builder
//   Writes directly into captured ACLGraph metadata & slot tensors on NPU
//   with zero host sync, zero 32B DMA spill, and bit-for-bit parity with
//   compute_slot_mappings + _build_draft_attn_metadata + _sync_captured.
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void qsa_mtp_prepare_draft_step_310p_kernel(
    __gm__ uint8_t* seqLensInPtr,
    __gm__ uint8_t* posInPtr,
    __gm__ uint8_t* btMainPtr,
    __gm__ uint8_t* btRawPtr,
    __gm__ uint8_t* btCompPtr,
    __gm__ uint8_t* curStepOutPtr,
    __gm__ uint8_t* mainSlotOutPtr,
    __gm__ uint8_t* mainSlotAuxOutPtr,
    __gm__ uint8_t* rawSeqOutPtr,
    __gm__ uint8_t* rawQslOutPtr,
    __gm__ uint8_t* rawT2rOutPtr,
    __gm__ uint8_t* rawLpOutPtr,
    __gm__ uint8_t* rawVisOutPtr,
    __gm__ uint8_t* rawSlotOutPtr,
    __gm__ uint8_t* compSeqOutPtr,
    __gm__ uint8_t* compQslOutPtr,
    __gm__ uint8_t* compT2rOutPtr,
    __gm__ uint8_t* compLpOutPtr,
    __gm__ uint8_t* compVisOutPtr,
    __gm__ uint8_t* compSlotOutPtr,
    __gm__ uint8_t* compKWorkOutPtr,
    uint32_t numReqs,
    uint32_t numTokens,
    uint32_t stepValue,
    uint32_t updateMeta,
    uint32_t btMainStride0,
    uint32_t btMainCols,
    uint32_t mainKernelBlkSize,
    uint32_t btRawStride0,
    uint32_t btRawCols,
    uint32_t rawCircBufSize,
    uint32_t btCompStride0,
    uint32_t btCompCols,
    uint32_t compStorBlkSize,
    uint32_t compRatio,
    uint32_t compKernelBlkSize,
    uint32_t maxKWork,
    uint32_t mainSlotIsInt64) {
    if (AscendC::GetBlockIdx() != 0) return;

    if (curStepOutPtr != nullptr) {
        AscendC::GlobalTensor<int64_t> stepGm;
        stepGm.SetGlobalBuffer((__gm__ int64_t*)curStepOutPtr, 1U);
        stepGm.SetValue(0U, static_cast<int64_t>(stepValue));
        FlushScalarRange(stepGm, 1U);
    }

    if (updateMeta == 0U || numTokens == 0U) {
        return;
    }

    AscendC::GlobalTensor<int32_t> seqInGm;
    AscendC::GlobalTensor<int64_t> posInGm;
    AscendC::GlobalTensor<int32_t> btMainGm;
    AscendC::GlobalTensor<int32_t> btRawGm;
    AscendC::GlobalTensor<int32_t> btCompGm;

    if (numReqs > 0U) {
        seqInGm.SetGlobalBuffer((__gm__ int32_t*)seqLensInPtr, numReqs);
        posInGm.SetGlobalBuffer((__gm__ int64_t*)posInPtr, numReqs);
        if (btMainPtr != nullptr && btMainCols > 0U) {
            btMainGm.SetGlobalBuffer((__gm__ int32_t*)btMainPtr, static_cast<uint64_t>(numReqs) * btMainStride0);
        }
        if (btRawPtr != nullptr && btRawCols > 0U) {
            btRawGm.SetGlobalBuffer((__gm__ int32_t*)btRawPtr, static_cast<uint64_t>(numReqs) * btRawStride0);
        }
        if (btCompPtr != nullptr && btCompCols > 0U) {
            btCompGm.SetGlobalBuffer((__gm__ int32_t*)btCompPtr, static_cast<uint64_t>(numReqs) * btCompStride0);
        }
    }

    AscendC::GlobalTensor<int32_t> mainSlot32Gm;
    AscendC::GlobalTensor<int64_t> mainSlot64Gm;
    AscendC::GlobalTensor<int32_t> mainSlotAux32Gm;
    AscendC::GlobalTensor<int64_t> mainSlotAux64Gm;
    if (mainSlotOutPtr != nullptr) {
        if (mainSlotIsInt64 != 0U) {
            mainSlot64Gm.SetGlobalBuffer((__gm__ int64_t*)mainSlotOutPtr, numTokens);
        } else {
            mainSlot32Gm.SetGlobalBuffer((__gm__ int32_t*)mainSlotOutPtr, numTokens);
        }
    }
    if (mainSlotAuxOutPtr != nullptr) {
        if (mainSlotIsInt64 != 0U) {
            mainSlotAux64Gm.SetGlobalBuffer((__gm__ int64_t*)mainSlotAuxOutPtr, numTokens);
        } else {
            mainSlotAux32Gm.SetGlobalBuffer((__gm__ int32_t*)mainSlotAuxOutPtr, numTokens);
        }
    }

    AscendC::GlobalTensor<int32_t> rawSeqGm;
    AscendC::GlobalTensor<int32_t> rawQslGm;
    AscendC::GlobalTensor<int32_t> rawT2rGm;
    AscendC::GlobalTensor<int64_t> rawLpGm;
    AscendC::GlobalTensor<int32_t> rawVisGm;
    AscendC::GlobalTensor<int64_t> rawSlotGm;
    if (rawSeqOutPtr != nullptr) rawSeqGm.SetGlobalBuffer((__gm__ int32_t*)rawSeqOutPtr, numTokens);
    if (rawQslOutPtr != nullptr) rawQslGm.SetGlobalBuffer((__gm__ int32_t*)rawQslOutPtr, numTokens + 1U);
    if (rawT2rOutPtr != nullptr) rawT2rGm.SetGlobalBuffer((__gm__ int32_t*)rawT2rOutPtr, numTokens);
    if (rawLpOutPtr != nullptr) rawLpGm.SetGlobalBuffer((__gm__ int64_t*)rawLpOutPtr, numTokens);
    if (rawVisOutPtr != nullptr) rawVisGm.SetGlobalBuffer((__gm__ int32_t*)rawVisOutPtr, numTokens);
    if (rawSlotOutPtr != nullptr) rawSlotGm.SetGlobalBuffer((__gm__ int64_t*)rawSlotOutPtr, numTokens);

    AscendC::GlobalTensor<int32_t> compSeqGm;
    AscendC::GlobalTensor<int32_t> compQslGm;
    AscendC::GlobalTensor<int32_t> compT2rGm;
    AscendC::GlobalTensor<int64_t> compLpGm;
    AscendC::GlobalTensor<int32_t> compVisGm;
    AscendC::GlobalTensor<int64_t> compSlotGm;
    AscendC::GlobalTensor<int32_t> compKwGm;
    if (compSeqOutPtr != nullptr) compSeqGm.SetGlobalBuffer((__gm__ int32_t*)compSeqOutPtr, numTokens);
    if (compQslOutPtr != nullptr) compQslGm.SetGlobalBuffer((__gm__ int32_t*)compQslOutPtr, numTokens + 1U);
    if (compT2rOutPtr != nullptr) compT2rGm.SetGlobalBuffer((__gm__ int32_t*)compT2rOutPtr, numTokens);
    if (compLpOutPtr != nullptr) compLpGm.SetGlobalBuffer((__gm__ int64_t*)compLpOutPtr, numTokens);
    if (compVisOutPtr != nullptr) compVisGm.SetGlobalBuffer((__gm__ int32_t*)compVisOutPtr, numTokens);
    if (compSlotOutPtr != nullptr) compSlotGm.SetGlobalBuffer((__gm__ int64_t*)compSlotOutPtr, numTokens);
    if (compKWorkOutPtr != nullptr && maxKWork > 0U) {
        compKwGm.SetGlobalBuffer((__gm__ int32_t*)compKWorkOutPtr, maxKWork * 2U);
    }

    int64_t mainKbs64 = static_cast<int64_t>(mainKernelBlkSize);
    int64_t rawCirc64 = static_cast<int64_t>(rawCircBufSize);
    int64_t compStor64 = static_cast<int64_t>(compStorBlkSize);
    int64_t compRatio64 = static_cast<int64_t>(compRatio);
    int64_t compKbs64 = static_cast<int64_t>(compKernelBlkSize);

    for (uint32_t r = 0U; r < numTokens; ++r) {
        bool active = (r < numReqs);
        int32_t seqLen = active ? seqInGm.GetValue(r) : 0;
        int64_t pos = active ? posInGm.GetValue(r) : -1;
        int64_t logPos = active ? (static_cast<int64_t>(seqLen) - 1) : -1;
        int32_t t2r = active ? static_cast<int32_t>(r) : 0;

        // 1. Main QSA slot_mapping (q_len = 1)
        int64_t mainSlot = -1;
        if (active && pos >= 0 && btMainPtr != nullptr && btMainCols > 0U && mainKbs64 > 0) {
            int64_t bIdx = pos / mainKbs64;
            if (bIdx >= 0 && bIdx < static_cast<int64_t>(btMainCols)) {
                int32_t pBlk = btMainGm.GetValue(static_cast<uint64_t>(r) * btMainStride0 + static_cast<uint64_t>(bIdx));
                if (pBlk >= 0) {
                    mainSlot = static_cast<int64_t>(pBlk) * mainKbs64 + (pos % mainKbs64);
                }
            }
        }
        if (mainSlotOutPtr != nullptr) {
            if (mainSlotIsInt64 != 0U) mainSlot64Gm.SetValue(r, mainSlot);
            else mainSlot32Gm.SetValue(r, static_cast<int32_t>(mainSlot));
        }
        if (mainSlotAuxOutPtr != nullptr) {
            if (mainSlotIsInt64 != 0U) mainSlotAux64Gm.SetValue(r, mainSlot);
            else mainSlotAux32Gm.SetValue(r, static_cast<int32_t>(mainSlot));
        }

        // 2. Raw key cache (circular buffer, compress_ratio = 1)
        int32_t rawVis = (active && seqLen > 0) ? seqLen : 0;
        int64_t rawSlot = -1;
        if (active && logPos >= 0 && btRawPtr != nullptr && btRawCols > 0U && rawCirc64 > 0) {
            int32_t pBlk = btRawGm.GetValue(static_cast<uint64_t>(r) * btRawStride0);
            if (pBlk > 0) {
                rawSlot = static_cast<int64_t>(pBlk) * rawCirc64 + FloorMod64(logPos, rawCirc64);
            }
        }
        if (rawSeqOutPtr != nullptr) rawSeqGm.SetValue(r, seqLen);
        if (rawT2rOutPtr != nullptr) rawT2rGm.SetValue(r, t2r);
        if (rawLpOutPtr != nullptr) rawLpGm.SetValue(r, logPos);
        if (rawVisOutPtr != nullptr) rawVisGm.SetValue(r, rawVis);
        if (rawSlotOutPtr != nullptr) rawSlotGm.SetValue(r, rawSlot);

        // 3. Compressed key cache (compress_ratio = compRatio > 1)
        int32_t compVis = (active && seqLen > 0 && compRatio64 > 0)
            ? static_cast<int32_t>(FloorDiv64(static_cast<int64_t>(seqLen), compRatio64))
            : 0;
        int64_t compSlot = -1;
        if (active && logPos >= 0 && compRatio64 > 1 && compStor64 > 0 &&
            (((logPos + 1) % compRatio64) == 0) && btCompPtr != nullptr && btCompCols > 0U) {
            int64_t compPos = logPos / compRatio64;
            int64_t logBlk = compPos / compStor64;
            if (logBlk >= 0 && logBlk < static_cast<int64_t>(btCompCols)) {
                int32_t pBlk = btCompGm.GetValue(
                    static_cast<uint64_t>(r) * btCompStride0 + static_cast<uint64_t>(logBlk));
                bool cSlotOk = true;
                if (compKbs64 > 0) {
                    if (pos < 0) {
                        cSlotOk = false;
                    } else {
                        int64_t cBlk = pos / compKbs64;
                        if (cBlk < 0 || cBlk >= static_cast<int64_t>(btCompCols)) {
                            cSlotOk = false;
                        } else {
                            int32_t cPhys = btCompGm.GetValue(
                                static_cast<uint64_t>(r) * btCompStride0 + static_cast<uint64_t>(cBlk));
                            if (cPhys < 0) cSlotOk = false;
                        }
                    }
                }
                if (pBlk >= 0 && cSlotOk) {
                    compSlot = static_cast<int64_t>(pBlk) * compStor64 + (compPos % compStor64);
                }
            }
        }
        if (compSeqOutPtr != nullptr) compSeqGm.SetValue(r, seqLen);
        if (compT2rOutPtr != nullptr) compT2rGm.SetValue(r, t2r);
        if (compLpOutPtr != nullptr) compLpGm.SetValue(r, logPos);
        if (compVisOutPtr != nullptr) compVisGm.SetValue(r, compVis);
        if (compSlotOutPtr != nullptr) compSlotGm.SetValue(r, compSlot);
    }

    // 4. query_start_loc = [0, 1, ..., numReqs, numReqs, ...]
    for (uint32_t i = 0U; i <= numTokens; ++i) {
        int32_t qv = static_cast<int32_t>(i <= numReqs ? i : numReqs);
        if (rawQslOutPtr != nullptr) rawQslGm.SetValue(i, qv);
        if (compQslOutPtr != nullptr) compQslGm.SetValue(i, qv);
    }

    // 5. k_work_metadata: q_len=1 => (w, 0) for w < numReqs, else (-1, -1)
    if (compKWorkOutPtr != nullptr && maxKWork > 0U) {
        for (uint32_t w = 0U; w < maxKWork; ++w) {
            if (w < numReqs) {
                compKwGm.SetValue(w * 2U, static_cast<int32_t>(w));
                compKwGm.SetValue(w * 2U + 1U, 0);
            } else {
                compKwGm.SetValue(w * 2U, -1);
                compKwGm.SetValue(w * 2U + 1U, -1);
            }
        }
        FlushScalarRange(compKwGm, maxKWork * 2U);
    }

    // Flush all written scalar buffers to GM
    if (mainSlotOutPtr != nullptr) {
        if (mainSlotIsInt64 != 0U) FlushScalarRange(mainSlot64Gm, numTokens);
        else FlushScalarRange(mainSlot32Gm, numTokens);
    }
    if (mainSlotAuxOutPtr != nullptr) {
        if (mainSlotIsInt64 != 0U) FlushScalarRange(mainSlotAux64Gm, numTokens);
        else FlushScalarRange(mainSlotAux32Gm, numTokens);
    }
    if (rawSeqOutPtr != nullptr) FlushScalarRange(rawSeqGm, numTokens);
    if (rawQslOutPtr != nullptr) FlushScalarRange(rawQslGm, numTokens + 1U);
    if (rawT2rOutPtr != nullptr) FlushScalarRange(rawT2rGm, numTokens);
    if (rawLpOutPtr != nullptr) FlushScalarRange(rawLpGm, numTokens);
    if (rawVisOutPtr != nullptr) FlushScalarRange(rawVisGm, numTokens);
    if (rawSlotOutPtr != nullptr) FlushScalarRange(rawSlotGm, numTokens);
    if (compSeqOutPtr != nullptr) FlushScalarRange(compSeqGm, numTokens);
    if (compQslOutPtr != nullptr) FlushScalarRange(compQslGm, numTokens + 1U);
    if (compT2rOutPtr != nullptr) FlushScalarRange(compT2rGm, numTokens);
    if (compLpOutPtr != nullptr) FlushScalarRange(compLpGm, numTokens);
    if (compVisOutPtr != nullptr) FlushScalarRange(compVisGm, numTokens);
    if (compSlotOutPtr != nullptr) FlushScalarRange(compSlotGm, numTokens);
}

// ---------------------------------------------------------------------------
// Kernel 8: Fused MTP Draft Step Commit + Hidden State Copy
//   Replaces update_draft_inputs_cpu (AICPU index_put_ + 8 eager ops) with
//   1 single 8-core Ascend C++ kernel (zero 32B DMA spill on scalar buffers!).
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void qsa_mtp_commit_draft_step_310p_kernel(
    __gm__ uint8_t* stepDraftTokensPtr,
    __gm__ uint8_t* stepHiddenPtr,
    __gm__ uint8_t* outDraftTokensPtr,
    __gm__ uint8_t* nextHiddenPtr,
    __gm__ uint8_t* inputIdsPtr,
    __gm__ uint8_t* sampleSrcPosPtr,
    __gm__ uint8_t* positionsPtr,
    __gm__ uint8_t* seqLensPtr,
    uint32_t numReqs,
    uint32_t step,
    uint32_t draftStride0,
    uint32_t hiddenDim,
    uint32_t tileLen,
    uint32_t hTiles,
    uint32_t advanceNext,
    uint32_t advancePositions,
    uint32_t maxModelLen) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();

    if (blockIdx == 0 && numReqs > 0U) {
        AscendC::GlobalTensor<int32_t> stepTokGm;
        AscendC::GlobalTensor<int32_t> outDraftGm;
        stepTokGm.SetGlobalBuffer((__gm__ int32_t*)stepDraftTokensPtr, numReqs);
        outDraftGm.SetGlobalBuffer((__gm__ int32_t*)outDraftTokensPtr,
                                   static_cast<uint64_t>(numReqs) * draftStride0);

        for (uint32_t r = 0U; r < numReqs; ++r) {
            int32_t tok = stepTokGm.GetValue(r);
            uint64_t dstOff = static_cast<uint64_t>(r) * draftStride0 + step;
            outDraftGm.SetValue(dstOff, tok);
            AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(
                outDraftGm[dstOff]);
        }

        if (advanceNext != 0U) {
            AscendC::GlobalTensor<int32_t> inIdsGm;
            AscendC::GlobalTensor<int64_t> srcPosGm;
            inIdsGm.SetGlobalBuffer((__gm__ int32_t*)inputIdsPtr, numReqs);
            srcPosGm.SetGlobalBuffer((__gm__ int64_t*)sampleSrcPosPtr, numReqs);

            for (uint32_t r = 0U; r < numReqs; ++r) {
                inIdsGm.SetValue(r, stepTokGm.GetValue(r));
                srcPosGm.SetValue(r, srcPosGm.GetValue(r) + 1);
            }
            FlushScalarRange(inIdsGm, numReqs);
            FlushScalarRange(srcPosGm, numReqs);

            if (advancePositions != 0U) {
                AscendC::GlobalTensor<int64_t> posGm;
                AscendC::GlobalTensor<int32_t> seqGm;
                posGm.SetGlobalBuffer((__gm__ int64_t*)positionsPtr, numReqs);
                seqGm.SetGlobalBuffer((__gm__ int32_t*)seqLensPtr, numReqs);
                int64_t maxPos = static_cast<int64_t>(maxModelLen) - 1;
                int32_t maxSeq = static_cast<int32_t>(maxModelLen);
                for (uint32_t r = 0U; r < numReqs; ++r) {
                    int64_t p = posGm.GetValue(r) + 1;
                    if (p > maxPos) p = maxPos;
                    posGm.SetValue(r, p);
                    int32_t s = seqGm.GetValue(r) + 1;
                    if (s > maxSeq) s = maxSeq;
                    seqGm.SetValue(r, s);
                }
                FlushScalarRange(posGm, numReqs);
                FlushScalarRange(seqGm, numReqs);
            }
        }
    }

    if (advanceNext == 0U || numReqs == 0U || hiddenDim == 0U ||
        stepHiddenPtr == nullptr || nextHiddenPtr == nullptr) {
        return;
    }

    uint32_t totalTasks = numReqs * hTiles;
    if (blockIdx >= totalTasks) return;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQ;
    pipe.InitBuffer(inQ, 1, tileLen * sizeof(half));
    pipe.InitBuffer(outQ, 1, tileLen * sizeof(half));

    AscendC::GlobalTensor<half> srcGm;
    AscendC::GlobalTensor<half> dstGm;
    uint64_t totalElems = static_cast<uint64_t>(numReqs) * hiddenDim;
    srcGm.SetGlobalBuffer((__gm__ half*)stepHiddenPtr, totalElems);
    dstGm.SetGlobalBuffer((__gm__ half*)nextHiddenPtr, totalElems);

    for (uint32_t task = blockIdx; task < totalTasks; task += blockNum) {
        uint32_t r = task / hTiles;
        uint32_t t = task % hTiles;
        uint64_t off = static_cast<uint64_t>(r) * hiddenDim + static_cast<uint64_t>(t) * tileLen;
        uint32_t rem = hiddenDim - t * tileLen;
        uint32_t len = (rem < tileLen) ? rem : tileLen;

        AscendC::LocalTensor<half> inL = inQ.AllocTensor<half>();
        AscendC::DataCopy(inL, srcGm[off], len);
        inQ.EnQue(inL);
        inL = inQ.DeQue<half>();

        AscendC::LocalTensor<half> outL = outQ.AllocTensor<half>();
        AscendC::DataCopy(outL, inL, len);
        inQ.FreeTensor(inL);
        outQ.EnQue(outL);

        outL = outQ.DeQue<half>();
        AscendC::DataCopy(dstGm[off], outL, len);
        outQ.FreeTensor(outL);
    }
}

// ---------------------------------------------------------------------------
// Kernel 9: Fused MTP _prepare_decode_inputs (before step 1)
//   Replaces 11 eager ops in _prepare_decode_inputs_qwen4 with 1 kernel!
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void qsa_mtp_prepare_decode_inputs_310p_kernel(
    __gm__ uint8_t* draftTokensPtr,
    __gm__ uint8_t* targetSeqLensPtr,
    __gm__ uint8_t* numRejectedPtr,
    __gm__ uint8_t* inputIdsPtr,
    __gm__ uint8_t* sampleSrcPosPtr,
    __gm__ uint8_t* positionsPtr,
    __gm__ uint8_t* seqLensOutPtr,
    __gm__ uint8_t* qslOutPtr,
    uint32_t numReqs,
    uint32_t draftStride0,
    uint32_t seqLensLen,
    uint32_t qslLen,
    uint32_t advancePositions,
    uint32_t maxModelLen) {
    if (AscendC::GetBlockIdx() != 0) return;

    AscendC::GlobalTensor<int32_t> draftGm;
    AscendC::GlobalTensor<int32_t> tgtSeqGm;
    AscendC::GlobalTensor<int32_t> rejGm;
    AscendC::GlobalTensor<int32_t> inIdsGm;
    AscendC::GlobalTensor<int64_t> srcPosGm;
    AscendC::GlobalTensor<int64_t> posGm;
    AscendC::GlobalTensor<int32_t> seqOutGm;
    AscendC::GlobalTensor<int32_t> qslOutGm;

    if (numReqs > 0U) {
        draftGm.SetGlobalBuffer((__gm__ int32_t*)draftTokensPtr,
                                static_cast<uint64_t>(numReqs) * draftStride0);
        tgtSeqGm.SetGlobalBuffer((__gm__ int32_t*)targetSeqLensPtr, numReqs);
        rejGm.SetGlobalBuffer((__gm__ int32_t*)numRejectedPtr, numReqs);
        inIdsGm.SetGlobalBuffer((__gm__ int32_t*)inputIdsPtr, numReqs);
        srcPosGm.SetGlobalBuffer((__gm__ int64_t*)sampleSrcPosPtr, numReqs);
        if (advancePositions != 0U) {
            posGm.SetGlobalBuffer((__gm__ int64_t*)positionsPtr, numReqs);
        }
    }
    if (seqLensLen > 0U) seqOutGm.SetGlobalBuffer((__gm__ int32_t*)seqLensOutPtr, seqLensLen);
    if (qslLen > 0U) qslOutGm.SetGlobalBuffer((__gm__ int32_t*)qslOutPtr, qslLen);

    int64_t maxPos = static_cast<int64_t>(maxModelLen) - 1;
    int32_t maxSeq = static_cast<int32_t>(maxModelLen);
    int32_t adv = (advancePositions != 0U) ? 1 : 0;

    for (uint32_t r = 0U; r < numReqs; ++r) {
        inIdsGm.SetValue(r, draftGm.GetValue(static_cast<uint64_t>(r) * draftStride0));
        srcPosGm.SetValue(r, srcPosGm.GetValue(r) + 1);
        if (advancePositions != 0U) {
            int64_t p = posGm.GetValue(r) + 1;
            if (p > maxPos) p = maxPos;
            posGm.SetValue(r, p);
        }
        int32_t ns = tgtSeqGm.GetValue(r) - rejGm.GetValue(r) + adv;
        if (ns < 0) ns = 0;
        if (ns > maxSeq) ns = maxSeq;
        if (r < seqLensLen) seqOutGm.SetValue(r, ns);
    }
    for (uint32_t r = numReqs; r < seqLensLen; ++r) {
        seqOutGm.SetValue(r, 0);
    }
    for (uint32_t i = 0U; i < qslLen; ++i) {
        qslOutGm.SetValue(i, static_cast<int32_t>(i <= numReqs ? i : numReqs));
    }

    if (numReqs > 0U) {
        FlushScalarRange(inIdsGm, numReqs);
        FlushScalarRange(srcPosGm, numReqs);
        if (advancePositions != 0U) FlushScalarRange(posGm, numReqs);
    }
    if (seqLensLen > 0U) FlushScalarRange(seqOutGm, seqLensLen);
    if (qslLen > 0U) FlushScalarRange(qslOutGm, qslLen);
}

extern "C" int launch_qsa_mtp_prepare_draft_step_310p(
    void* stream,
    void* seq_lens_in,
    void* pos_in,
    void* bt_main,
    void* bt_raw,
    void* bt_comp,
    void* cur_step_out,
    void* main_slot_out,
    void* main_slot_aux_out,
    void* raw_seq_out,
    void* raw_qsl_out,
    void* raw_t2r_out,
    void* raw_lp_out,
    void* raw_vis_out,
    void* raw_slot_out,
    void* comp_seq_out,
    void* comp_qsl_out,
    void* comp_t2r_out,
    void* comp_lp_out,
    void* comp_vis_out,
    void* comp_slot_out,
    void* comp_k_work_out,
    uint32_t num_reqs,
    uint32_t num_tokens,
    uint32_t step_value,
    uint32_t update_meta,
    uint32_t bt_main_stride0,
    uint32_t bt_main_cols,
    uint32_t main_kernel_blk_size,
    uint32_t bt_raw_stride0,
    uint32_t bt_raw_cols,
    uint32_t raw_circ_buf_size,
    uint32_t bt_comp_stride0,
    uint32_t bt_comp_cols,
    uint32_t comp_stor_blk_size,
    uint32_t comp_ratio,
    uint32_t comp_kernel_blk_size,
    uint32_t max_k_work,
    uint32_t main_slot_is_int64) {
    if (update_meta != 0U && num_reqs > 0U && (seq_lens_in == nullptr || pos_in == nullptr)) {
        return -1;
    }
    if (update_meta != 0U && num_reqs > num_tokens) {
        return -1;
    }
    qsa_mtp_prepare_draft_step_310p_kernel<<<1, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(seq_lens_in),
        reinterpret_cast<uint8_t*>(pos_in),
        reinterpret_cast<uint8_t*>(bt_main),
        reinterpret_cast<uint8_t*>(bt_raw),
        reinterpret_cast<uint8_t*>(bt_comp),
        reinterpret_cast<uint8_t*>(cur_step_out),
        reinterpret_cast<uint8_t*>(main_slot_out),
        reinterpret_cast<uint8_t*>(main_slot_aux_out),
        reinterpret_cast<uint8_t*>(raw_seq_out),
        reinterpret_cast<uint8_t*>(raw_qsl_out),
        reinterpret_cast<uint8_t*>(raw_t2r_out),
        reinterpret_cast<uint8_t*>(raw_lp_out),
        reinterpret_cast<uint8_t*>(raw_vis_out),
        reinterpret_cast<uint8_t*>(raw_slot_out),
        reinterpret_cast<uint8_t*>(comp_seq_out),
        reinterpret_cast<uint8_t*>(comp_qsl_out),
        reinterpret_cast<uint8_t*>(comp_t2r_out),
        reinterpret_cast<uint8_t*>(comp_lp_out),
        reinterpret_cast<uint8_t*>(comp_vis_out),
        reinterpret_cast<uint8_t*>(comp_slot_out),
        reinterpret_cast<uint8_t*>(comp_k_work_out),
        num_reqs,
        num_tokens,
        step_value,
        update_meta,
        bt_main_stride0,
        bt_main_cols,
        main_kernel_blk_size,
        bt_raw_stride0,
        bt_raw_cols,
        raw_circ_buf_size,
        bt_comp_stride0,
        bt_comp_cols,
        comp_stor_blk_size,
        comp_ratio,
        comp_kernel_blk_size,
        max_k_work,
        main_slot_is_int64);
    return 0;
}

extern "C" int launch_qsa_mtp_commit_draft_step_310p(
    void* stream,
    void* step_draft_tokens,
    void* step_hidden,
    void* out_draft_tokens,
    void* next_hidden,
    void* input_ids,
    void* sample_src_positions,
    void* positions,
    void* seq_lens,
    uint32_t num_reqs,
    uint32_t step,
    uint32_t draft_stride0,
    uint32_t hidden_dim,
    uint32_t advance_next,
    uint32_t advance_positions,
    uint32_t max_model_len) {
    if (num_reqs == 0U) return 0;
    if (step_draft_tokens == nullptr || out_draft_tokens == nullptr) return -1;
    if (advance_next != 0U) {
        if (input_ids == nullptr || sample_src_positions == nullptr) return -1;
        if (advance_positions != 0U && (positions == nullptr || seq_lens == nullptr)) return -1;
        if (hidden_dim > 0U) {
            if (step_hidden == nullptr || next_hidden == nullptr) return -1;
            if ((hidden_dim % 16U) != 0U) return -1;
            if ((reinterpret_cast<uintptr_t>(step_hidden) & 31U) != 0U ||
                (reinterpret_cast<uintptr_t>(next_hidden) & 31U) != 0U) {
                return -1;
            }
        }
    }
    uint32_t tileLen = 1024U;
    if (hidden_dim > 0U && hidden_dim < tileLen) {
        tileLen = hidden_dim;
    }
    uint32_t hTiles = (hidden_dim > 0U) ? ((hidden_dim + tileLen - 1U) / tileLen) : 0U;
    uint32_t blockDim = 1U;
    if (advance_next != 0U && hTiles > 0U) {
        uint32_t totalTasks = num_reqs * hTiles;
        blockDim = (totalTasks < MAX_310P_CORES) ? totalTasks : MAX_310P_CORES;
    }
    qsa_mtp_commit_draft_step_310p_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(step_draft_tokens),
        reinterpret_cast<uint8_t*>(step_hidden),
        reinterpret_cast<uint8_t*>(out_draft_tokens),
        reinterpret_cast<uint8_t*>(next_hidden),
        reinterpret_cast<uint8_t*>(input_ids),
        reinterpret_cast<uint8_t*>(sample_src_positions),
        reinterpret_cast<uint8_t*>(positions),
        reinterpret_cast<uint8_t*>(seq_lens),
        num_reqs,
        step,
        draft_stride0,
        hidden_dim,
        tileLen,
        hTiles,
        advance_next,
        advance_positions,
        max_model_len);
    return 0;
}

extern "C" int launch_qsa_mtp_prepare_decode_inputs_310p(
    void* stream,
    void* draft_tokens,
    void* target_seq_lens,
    void* num_rejected,
    void* input_ids,
    void* sample_src_positions,
    void* positions,
    void* seq_lens_out,
    void* qsl_out,
    uint32_t num_reqs,
    uint32_t draft_stride0,
    uint32_t seq_lens_len,
    uint32_t qsl_len,
    uint32_t advance_positions,
    uint32_t max_model_len) {
    if (num_reqs > 0U &&
        (draft_tokens == nullptr || target_seq_lens == nullptr || num_rejected == nullptr ||
         input_ids == nullptr || sample_src_positions == nullptr)) {
        return -1;
    }
    if (num_reqs > 0U && advance_positions != 0U && positions == nullptr) {
        return -1;
    }
    if (seq_lens_len > 0U && seq_lens_out == nullptr) return -1;
    if (qsl_len > 0U && qsl_out == nullptr) return -1;
    qsa_mtp_prepare_decode_inputs_310p_kernel<<<1, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(draft_tokens),
        reinterpret_cast<uint8_t*>(target_seq_lens),
        reinterpret_cast<uint8_t*>(num_rejected),
        reinterpret_cast<uint8_t*>(input_ids),
        reinterpret_cast<uint8_t*>(sample_src_positions),
        reinterpret_cast<uint8_t*>(positions),
        reinterpret_cast<uint8_t*>(seq_lens_out),
        reinterpret_cast<uint8_t*>(qsl_out),
        num_reqs,
        draft_stride0,
        seq_lens_len,
        qsl_len,
        advance_positions,
        max_model_len);
    return 0;
}
