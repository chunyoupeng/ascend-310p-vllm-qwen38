// SPDX-License-Identifier: Apache-2.0
// Native Ascend C (dav-m200 / Atlas 300I Pro 310P3) UB-resident fused kernels
// for Qwen4Exp Hyper-Connection (GatedResidual) operations.
//
// Fuses all HC glue operations into 3 single-launch UB-resident Vector kernels
// with FP32 internal accumulation (zero FP16 overflow, zero GM round-trips):
//   1. hc_combine_norm_fp16 : unified hc_combine_norm / grouped_gemma_rmsnorm /
//                             hc_combine / combine_final
//                             (zero-copy strided injection slice, overlapped
//                             norm-weight MTE2 prefetch during combine compute,
//                             ReduceSum V_S latency hiding)
//   2. hc_gate_mix_fp16     : sigmoid(gate) * x -> mean across hcCount streams
//                             (optimal column tiling for B=1..4 + MTE2 stream
//                             double-buffering + zero-init elimination)
//   3. hc_silu_fp16         : silu(x / hcCount)
//                             (zero-copy 32B-aligned strided lowrank slice)
//
// Launched via <<<blockDim, nullptr, stream>>> on torch.npu.current_stream(),
// so every call records cleanly as ONE single task node inside ACLGraph.

#include "kernel_operator.h"

namespace {

constexpr uint32_t MAX_310P_CORES = 8;
constexpr uint32_t WORK_FLOATS = 256;
constexpr uint32_t SCALAR_FLOATS = 8;  // 32 bytes aligned

__aicore__ inline float ComputeScalarSigmoidF32(
    float x,
    AscendC::LocalTensor<float>& scalarBuf) {
    // Clamp to [-40, 40] to avoid exp overflow on dav-m200.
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

}  // namespace

// ---------------------------------------------------------------------------
// 1. Unified UB-resident HC Combine + Grouped Gemma RMSNorm Kernel
//    - hasCombine=1, doNorm=1 : hc_combine_norm
//    - hasCombine=0, doNorm=1 : grouped_gemma_rmsnorm
//    - hasCombine=1, doNorm=0 : hc_combine (injMode=0/1) or combine_final (injMode=2)
//
//    Supports arbitrary injRowStride (in FP16 elements) so non-contiguous slices
//    from down_and_injection.split([256, 4, 12], dim=-1) require ZERO copies.
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void hc_combine_norm_fp16_kernel(
    __gm__ uint8_t* residualPtr,
    __gm__ uint8_t* blockOutPtr,
    __gm__ uint8_t* injPtr,
    __gm__ uint8_t* weightPtr,
    __gm__ uint8_t* combOutPtr,
    __gm__ uint8_t* normOutPtr,
    uint32_t rows,
    uint32_t hcCount,
    uint32_t groupDim,
    uint32_t injRowStride,
    float invHc,
    float invDim,
    float eps,
    uint32_t hasCombine,
    uint32_t injMode,
    uint32_t doNorm,
    uint32_t weightShared) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint32_t totalTasks = rows * hcCount;
    if (blockIdx >= totalTasks) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inResQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inBlkQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inWQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outCombQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outNormQ;

    AscendC::TBuf<AscendC::TPosition::VECCALC> f32ResBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> f32TmpBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> f32AuxBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sumBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scalarBuf;

    uint32_t bytes16 = groupDim * sizeof(half);
    uint32_t bytes32 = groupDim * sizeof(float);

    pipe.InitBuffer(inResQ, 1, bytes16);
    if (hasCombine) {
        pipe.InitBuffer(inBlkQ, 1, bytes16);
        pipe.InitBuffer(outCombQ, 1, bytes16);
    }
    if (doNorm) {
        pipe.InitBuffer(inWQ, 1, bytes16);
        pipe.InitBuffer(outNormQ, 1, bytes16);
    }
    pipe.InitBuffer(f32ResBuf, bytes32);
    pipe.InitBuffer(f32TmpBuf, bytes32);
    if (doNorm) {
        pipe.InitBuffer(f32AuxBuf, bytes32);
        pipe.InitBuffer(workBuf, WORK_FLOATS * sizeof(float));
        pipe.InitBuffer(sumBuf, SCALAR_FLOATS * sizeof(float));
    }
    pipe.InitBuffer(scalarBuf, SCALAR_FLOATS * sizeof(float));

    AscendC::GlobalTensor<half> resGm;
    AscendC::GlobalTensor<half> blkGm;
    AscendC::GlobalTensor<half> injGm;
    AscendC::GlobalTensor<half> wGm;
    AscendC::GlobalTensor<half> combOutGm;
    AscendC::GlobalTensor<half> normOutGm;

    uint64_t totalElems = static_cast<uint64_t>(rows) * hcCount * groupDim;
    resGm.SetGlobalBuffer((__gm__ half*)residualPtr, totalElems);
    if (hasCombine) {
        blkGm.SetGlobalBuffer((__gm__ half*)blockOutPtr, static_cast<uint64_t>(rows) * groupDim);
        combOutGm.SetGlobalBuffer((__gm__ half*)combOutPtr, totalElems);
        if (injMode != 0) {
            injGm.SetGlobalBuffer((__gm__ half*)injPtr, static_cast<uint64_t>(rows) * injRowStride);
        }
    }
    if (doNorm) {
        uint64_t wElems = weightShared ? static_cast<uint64_t>(groupDim) : static_cast<uint64_t>(hcCount) * groupDim;
        wGm.SetGlobalBuffer((__gm__ half*)weightPtr, wElems);
        normOutGm.SetGlobalBuffer((__gm__ half*)normOutPtr, totalElems);
    }

    AscendC::LocalTensor<float> f32Res = f32ResBuf.Get<float>();
    AscendC::LocalTensor<float> f32Tmp = f32TmpBuf.Get<float>();
    AscendC::LocalTensor<float> scalarL = scalarBuf.Get<float>();
    // Initialize all 8 lanes so Exp/Rsqrt never touch uninitialized UB garbage.
    AscendC::Duplicate<float>(scalarL, 1.0f, SCALAR_FLOATS);
    AscendC::PipeBarrier<PIPE_V>();

    for (uint32_t task = blockIdx; task < totalTasks; task += blockNum) {
        uint32_t row = task / hcCount;
        uint32_t stream = task % hcCount;
        uint64_t streamOffset = static_cast<uint64_t>(task) * groupDim;

        // 1. Load residual/input stream [groupDim] FP16 -> UB
        AscendC::LocalTensor<half> resL = inResQ.AllocTensor<half>();
        AscendC::DataCopy(resL, resGm[streamOffset], groupDim);
        inResQ.EnQue(resL);

        if (hasCombine) {
            // 2. Load block_output [groupDim] FP16 -> UB
            AscendC::LocalTensor<half> blkL = inBlkQ.AllocTensor<half>();
            AscendC::DataCopy(blkL, blkGm[static_cast<uint64_t>(row) * groupDim], groupDim);
            inBlkQ.EnQue(blkL);

            // Compute scalar injection multiplier while MTE2 loads res & blk
            float scale = 1.0f;
            if (injMode == 1) {
                uint64_t injIdx = static_cast<uint64_t>(row) * injRowStride + stream;
                float logit = static_cast<float>(injGm.GetValue(injIdx));
                scale = 2.0f * ComputeScalarSigmoidF32(logit * invHc, scalarL);
            } else if (injMode == 2) {
                uint64_t injIdx = static_cast<uint64_t>(row) * injRowStride + stream;
                scale = static_cast<float>(injGm.GetValue(injIdx));
            }

            resL = inResQ.DeQue<half>();
            blkL = inBlkQ.DeQue<half>();
            AscendC::Cast(f32Res, resL, AscendC::RoundMode::CAST_NONE, groupDim);
            AscendC::Cast(f32Tmp, blkL, AscendC::RoundMode::CAST_NONE, groupDim);
            inResQ.FreeTensor(resL);
            inBlkQ.FreeTensor(blkL);
            AscendC::PipeBarrier<PIPE_V>();

            // f32Res = f32Res + scale * f32Tmp
            if (injMode == 0) {
                AscendC::Add(f32Res, f32Res, f32Tmp, groupDim);
            } else {
                AscendC::Axpy(f32Res, f32Tmp, scale, groupDim);
            }
            AscendC::PipeBarrier<PIPE_V>();

            // Materialize combined FP16 output to GM (MTE3 overlaps with RMSNorm)
            AscendC::LocalTensor<half> combOutL = outCombQ.AllocTensor<half>();
            AscendC::Cast(combOutL, f32Res, AscendC::RoundMode::CAST_NONE, groupDim);
            AscendC::PipeBarrier<PIPE_V>();
            if (doNorm) {
                // Preserve exact combine -> FP16 -> RMSNorm materialization boundary!
                AscendC::Cast(f32Res, combOutL, AscendC::RoundMode::CAST_NONE, groupDim);
                AscendC::PipeBarrier<PIPE_V>();
            }
            outCombQ.EnQue(combOutL);
            combOutL = outCombQ.DeQue<half>();
            AscendC::DataCopy(combOutGm[streamOffset], combOutL, groupDim);
            outCombQ.FreeTensor(combOutL);
        } else {
            resL = inResQ.DeQue<half>();
            AscendC::Cast(f32Res, resL, AscendC::RoundMode::CAST_NONE, groupDim);
            inResQ.FreeTensor(resL);
            AscendC::PipeBarrier<PIPE_V>();
        }

        if (doNorm) {
            // Prefetch norm weight [groupDim] FP16 -> UB while Vector computes sum(x^2)
            uint64_t wOffset = weightShared ? 0ULL : static_cast<uint64_t>(stream) * groupDim;
            AscendC::LocalTensor<half> wL = inWQ.AllocTensor<half>();
            AscendC::DataCopy(wL, wGm[wOffset], groupDim);
            inWQ.EnQue(wL);

            AscendC::LocalTensor<float> f32Aux = f32AuxBuf.Get<float>();
            AscendC::LocalTensor<float> workL = workBuf.Get<float>();
            AscendC::LocalTensor<float> sumL = sumBuf.Get<float>();

            // Compute sum(x^2) in FP32 and signal V_S immediately
            AscendC::Mul(f32Tmp, f32Res, f32Res, groupDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceSum<float>(sumL, f32Tmp, workL, groupDim);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

            // Hide ReduceSum V_S latency by casting prefetched norm weight & adding 1.0f
            wL = inWQ.DeQue<half>();
            AscendC::Cast(f32Aux, wL, AscendC::RoundMode::CAST_NONE, groupDim);
            inWQ.FreeTensor(wL);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(f32Aux, f32Aux, 1.0f, groupDim);

            // sumL is now ready on Scalar unit -> zero-stall invRms calculation
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            float meanSq = sumL.GetValue(0) * invDim;
            float invRms = ComputeScalarInvRmsF32(meanSq + eps, scalarL);

            // Compute (1.0 + weight) * (x * invRms) in FP32
            AscendC::Muls(f32Res, f32Res, invRms, groupDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(f32Res, f32Res, f32Aux, groupDim);
            AscendC::PipeBarrier<PIPE_V>();

            // Store normalized FP16 output to GM
            AscendC::LocalTensor<half> normOutL = outNormQ.AllocTensor<half>();
            AscendC::Cast(normOutL, f32Res, AscendC::RoundMode::CAST_NONE, groupDim);
            outNormQ.EnQue(normOutL);
            normOutL = outNormQ.DeQue<half>();
            AscendC::DataCopy(normOutGm[streamOffset], normOutL, groupDim);
            outNormQ.FreeTensor(normOutL);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. UB-resident HC Gate Mix Kernel
//    out[row, c] = (1 / hcCount) * sum_s(sigmoid(gate[row, s, c]) * x[row, s, c])
//    Tiles columns cleanly to saturate AI Cores (4 tiles @ B=1/2, 2 tiles @ B=3/4)
//    with MTE2 double-buffering across streams + direct s==0 write.
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void hc_gate_mix_fp16_kernel(
    __gm__ uint8_t* xPtr,
    __gm__ uint8_t* gatePtr,
    __gm__ uint8_t* outPtr,
    uint32_t rows,
    uint32_t hcCount,
    uint32_t groupDim,
    uint32_t colTiles,
    float invHc) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint32_t totalTasks = rows * colTiles;
    if (blockIdx >= totalTasks) {
        return;
    }

    uint32_t tileLen = groupDim / colTiles;
    uint32_t bytes16 = tileLen * sizeof(half);
    uint32_t bytes32 = tileLen * sizeof(float);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inXQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inGateQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> accBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> xF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gF32Buf;

    pipe.InitBuffer(inXQ, 1, bytes16);
    pipe.InitBuffer(inGateQ, 1, bytes16);
    pipe.InitBuffer(outQ, 1, bytes16);
    pipe.InitBuffer(accBuf, bytes32);
    pipe.InitBuffer(xF32Buf, bytes32);
    pipe.InitBuffer(gF32Buf, bytes32);

    AscendC::GlobalTensor<half> xGm;
    AscendC::GlobalTensor<half> gateGm;
    AscendC::GlobalTensor<half> outGm;
    uint64_t inElems = static_cast<uint64_t>(rows) * hcCount * groupDim;
    uint64_t outElems = static_cast<uint64_t>(rows) * groupDim;
    xGm.SetGlobalBuffer((__gm__ half*)xPtr, inElems);
    gateGm.SetGlobalBuffer((__gm__ half*)gatePtr, inElems);
    outGm.SetGlobalBuffer((__gm__ half*)outPtr, outElems);

    AscendC::LocalTensor<float> accL = accBuf.Get<float>();
    AscendC::LocalTensor<float> xF32 = xF32Buf.Get<float>();
    AscendC::LocalTensor<float> gF32 = gF32Buf.Get<float>();

    for (uint32_t task = blockIdx; task < totalTasks; task += blockNum) {
        uint32_t row = task / colTiles;
        uint32_t tile = task % colTiles;
        uint64_t colOffset = static_cast<uint64_t>(tile) * tileLen;
        uint64_t rowBase = static_cast<uint64_t>(row) * hcCount;

        for (uint32_t s = 0; s < hcCount; ++s) {
            uint64_t srcOff = (rowBase + s) * groupDim + colOffset;
            AscendC::LocalTensor<half> xL = inXQ.AllocTensor<half>();
            AscendC::LocalTensor<half> gL = inGateQ.AllocTensor<half>();
            AscendC::DataCopy(xL, xGm[srcOff], tileLen);
            AscendC::DataCopy(gL, gateGm[srcOff], tileLen);
            inXQ.EnQue(xL);
            inGateQ.EnQue(gL);

            xL = inXQ.DeQue<half>();
            gL = inGateQ.DeQue<half>();
            AscendC::Cast(xF32, xL, AscendC::RoundMode::CAST_NONE, tileLen);
            AscendC::Cast(gF32, gL, AscendC::RoundMode::CAST_NONE, tileLen);
            inXQ.FreeTensor(xL);
            inGateQ.FreeTensor(gL);
            AscendC::PipeBarrier<PIPE_V>();

            VectorSigmoidF32(gF32, gF32, tileLen);
            if (s == 0) {
                AscendC::Mul(accL, xF32, gF32, tileLen);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                AscendC::Mul(xF32, xF32, gF32, tileLen);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(accL, accL, xF32, tileLen);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }

        AscendC::Muls(accL, accL, invHc, tileLen);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::LocalTensor<half> outL = outQ.AllocTensor<half>();
        AscendC::Cast(outL, accL, AscendC::RoundMode::CAST_NONE, tileLen);
        outQ.EnQue(outL);
        outL = outQ.DeQue<half>();
        AscendC::DataCopy(outGm[static_cast<uint64_t>(row) * groupDim + colOffset], outL, tileLen);
        outQ.FreeTensor(outL);
    }
}

// ---------------------------------------------------------------------------
// 3. UB-resident HC SiLU Kernel: out = silu(x / hcCount) in FP32 -> FP16
//    Supports arbitrary 32B-aligned srcRowStride (e.g. 272 from merged
//    down+inject GEMM split) so lowrank needs ZERO .contiguous() copy!
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void hc_silu_fp16_kernel(
    __gm__ uint8_t* xPtr,
    __gm__ uint8_t* outPtr,
    uint32_t rows,
    uint32_t dim,
    uint32_t srcRowStride,
    float invHc) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    if (blockIdx >= rows) {
        return;
    }

    uint32_t bytes16 = dim * sizeof(half);
    uint32_t bytes32 = dim * sizeof(float);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> xF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sigBuf;

    pipe.InitBuffer(inQ, 1, bytes16);
    pipe.InitBuffer(outQ, 1, bytes16);
    pipe.InitBuffer(xF32Buf, bytes32);
    pipe.InitBuffer(sigBuf, bytes32);

    AscendC::GlobalTensor<half> xGm;
    AscendC::GlobalTensor<half> outGm;
    xGm.SetGlobalBuffer((__gm__ half*)xPtr, static_cast<uint64_t>(rows) * srcRowStride);
    outGm.SetGlobalBuffer((__gm__ half*)outPtr, static_cast<uint64_t>(rows) * dim);

    AscendC::LocalTensor<float> xF32 = xF32Buf.Get<float>();
    AscendC::LocalTensor<float> sigL = sigBuf.Get<float>();

    for (uint32_t row = blockIdx; row < rows; row += blockNum) {
        uint64_t srcOff = static_cast<uint64_t>(row) * srcRowStride;
        uint64_t dstOff = static_cast<uint64_t>(row) * dim;
        AscendC::LocalTensor<half> xL = inQ.AllocTensor<half>();
        AscendC::DataCopy(xL, xGm[srcOff], dim);
        inQ.EnQue(xL);

        xL = inQ.DeQue<half>();
        AscendC::Cast(xF32, xL, AscendC::RoundMode::CAST_NONE, dim);
        inQ.FreeTensor(xL);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Muls(xF32, xF32, invHc, dim);
        AscendC::PipeBarrier<PIPE_V>();
        VectorSigmoidF32(sigL, xF32, dim);
        AscendC::Mul(xF32, xF32, sigL, dim);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::LocalTensor<half> outL = outQ.AllocTensor<half>();
        AscendC::Cast(outL, xF32, AscendC::RoundMode::CAST_NONE, dim);
        outQ.EnQue(outL);
        outL = outQ.DeQue<half>();
        AscendC::DataCopy(outGm[dstOff], outL, dim);
        outQ.FreeTensor(outL);
    }
}

// ---------------------------------------------------------------------------
// C ABI Host Launch Wrappers (called from Python via ctypes + current_stream)
// ---------------------------------------------------------------------------
extern "C" int launch_hc_combine_norm_fp16(
    void* stream,
    void* residual,
    void* block_output,
    void* injection,
    void* weight,
    void* comb_out,
    void* norm_out,
    uint32_t rows,
    uint32_t hc_count,
    uint32_t group_dim,
    uint32_t inj_row_stride,
    float eps,
    uint32_t has_combine,
    uint32_t inj_mode,
    uint32_t do_norm,
    uint32_t weight_shared) {
    if (rows == 0 || hc_count == 0 || group_dim == 0) {
        return 0;
    }
    uint32_t totalTasks = rows * hc_count;
    uint32_t blockDim = totalTasks < MAX_310P_CORES ? totalTasks : MAX_310P_CORES;
    float invHc = 1.0f / static_cast<float>(hc_count);
    float invDim = 1.0f / static_cast<float>(group_dim);
    hc_combine_norm_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(residual),
        reinterpret_cast<uint8_t*>(block_output),
        reinterpret_cast<uint8_t*>(injection),
        reinterpret_cast<uint8_t*>(weight),
        reinterpret_cast<uint8_t*>(comb_out),
        reinterpret_cast<uint8_t*>(norm_out),
        rows,
        hc_count,
        group_dim,
        inj_row_stride,
        invHc,
        invDim,
        eps,
        has_combine,
        inj_mode,
        do_norm,
        weight_shared);
    return 0;
}

// ---------------------------------------------------------------------------
// 1B. Row-Wise HC Combine + Grouped Gemma RMSNorm Kernel (#22538)
//     For rows >= 8: loads block_output[row] ONCE per row (4x less HBM/cast!)
//     and preloads norm weight + 1.0f ONCE per core across ALL rows!
//     Preserves bit-exact arithmetic order with hc_combine_norm_fp16_kernel.
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void hc_combine_norm_rowwise_fp16_kernel(
    __gm__ uint8_t* residualPtr,
    __gm__ uint8_t* blockOutPtr,
    __gm__ uint8_t* injPtr,
    __gm__ uint8_t* weightPtr,
    __gm__ uint8_t* combOutPtr,
    __gm__ uint8_t* normOutPtr,
    uint32_t rows,
    uint32_t hcCount,
    uint32_t groupDim,
    uint32_t injRowStride,
    float invHc,
    float invDim,
    float eps,
    uint32_t hasCombine,
    uint32_t injMode,
    uint32_t doNorm,
    uint32_t weightShared) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    if (blockIdx >= rows) {
        return;
    }

    uint32_t dim = hcCount * groupDim;
    uint32_t bytes16 = groupDim * sizeof(half);
    uint32_t bytes32 = groupDim * sizeof(float);
    uint32_t wElemsU32 = weightShared ? groupDim : dim;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inResQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inBlkQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inWQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outCombQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outNormQ;

    AscendC::TBuf<AscendC::TPosition::VECCALC> f32ResBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> f32BlkBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> f32TmpBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> wPlus1Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sumBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scalarBuf;

    pipe.InitBuffer(inResQ, 1, bytes16);
    if (hasCombine) {
        pipe.InitBuffer(inBlkQ, 1, bytes16);
        pipe.InitBuffer(outCombQ, 1, bytes16);
        pipe.InitBuffer(f32BlkBuf, bytes32);
    }
    if (doNorm) {
        pipe.InitBuffer(inWQ, 1, wElemsU32 * sizeof(half));
        pipe.InitBuffer(outNormQ, 1, bytes16);
        pipe.InitBuffer(wPlus1Buf, wElemsU32 * sizeof(float));
        pipe.InitBuffer(workBuf, WORK_FLOATS * sizeof(float));
        pipe.InitBuffer(sumBuf, SCALAR_FLOATS * sizeof(float));
    }
    pipe.InitBuffer(f32ResBuf, bytes32);
    pipe.InitBuffer(f32TmpBuf, bytes32);
    pipe.InitBuffer(scalarBuf, SCALAR_FLOATS * sizeof(float));

    AscendC::GlobalTensor<half> resGm;
    AscendC::GlobalTensor<half> blkGm;
    AscendC::GlobalTensor<half> injGm;
    AscendC::GlobalTensor<half> wGm;
    AscendC::GlobalTensor<half> combOutGm;
    AscendC::GlobalTensor<half> normOutGm;

    uint64_t totalElems = static_cast<uint64_t>(rows) * dim;
    resGm.SetGlobalBuffer((__gm__ half*)residualPtr, totalElems);
    if (hasCombine) {
        blkGm.SetGlobalBuffer((__gm__ half*)blockOutPtr, static_cast<uint64_t>(rows) * groupDim);
        combOutGm.SetGlobalBuffer((__gm__ half*)combOutPtr, totalElems);
        if (injMode != 0) {
            injGm.SetGlobalBuffer((__gm__ half*)injPtr, static_cast<uint64_t>(rows) * injRowStride);
        }
    }
    if (doNorm) {
        wGm.SetGlobalBuffer((__gm__ half*)weightPtr, static_cast<uint64_t>(wElemsU32));
        normOutGm.SetGlobalBuffer((__gm__ half*)normOutPtr, totalElems);
    }

    AscendC::LocalTensor<float> f32Res = f32ResBuf.Get<float>();
    AscendC::LocalTensor<float> f32Tmp = f32TmpBuf.Get<float>();
    AscendC::LocalTensor<float> scalarL = scalarBuf.Get<float>();
    AscendC::Duplicate<float>(scalarL, 1.0f, SCALAR_FLOATS);
    AscendC::PipeBarrier<PIPE_V>();

    // Preload (weight + 1.0f) ONCE per core across ALL rows!
    if (doNorm) {
        AscendC::LocalTensor<float> wPlus1 = wPlus1Buf.Get<float>();
        AscendC::LocalTensor<half> wL = inWQ.AllocTensor<half>();
        AscendC::DataCopy(wL, wGm[0], wElemsU32);
        inWQ.EnQue(wL);
        wL = inWQ.DeQue<half>();
        AscendC::Cast(wPlus1, wL, AscendC::RoundMode::CAST_NONE, wElemsU32);
        inWQ.FreeTensor(wL);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(wPlus1, wPlus1, 1.0f, wElemsU32);
        AscendC::PipeBarrier<PIPE_V>();
    }

    for (uint32_t row = blockIdx; row < rows; row += blockNum) {
        // Load & cast block_output[row] ONCE and reuse across all hcCount streams!
        if (hasCombine) {
            AscendC::LocalTensor<half> blkL = inBlkQ.AllocTensor<half>();
            AscendC::DataCopy(blkL, blkGm[static_cast<uint64_t>(row) * groupDim], groupDim);
            inBlkQ.EnQue(blkL);
            blkL = inBlkQ.DeQue<half>();
            AscendC::LocalTensor<float> f32Blk = f32BlkBuf.Get<float>();
            AscendC::Cast(f32Blk, blkL, AscendC::RoundMode::CAST_NONE, groupDim);
            inBlkQ.FreeTensor(blkL);
            AscendC::PipeBarrier<PIPE_V>();
        }

        for (uint32_t stream = 0; stream < hcCount; ++stream) {
            uint64_t streamOffset = (static_cast<uint64_t>(row) * hcCount + stream) * groupDim;

            AscendC::LocalTensor<half> resL = inResQ.AllocTensor<half>();
            AscendC::DataCopy(resL, resGm[streamOffset], groupDim);
            inResQ.EnQue(resL);

            float scale = 1.0f;
            if (hasCombine && injMode != 0) {
                uint64_t injIdx = static_cast<uint64_t>(row) * injRowStride + stream;
                float val = static_cast<float>(injGm.GetValue(injIdx));
                scale = (injMode == 1) ? (2.0f * ComputeScalarSigmoidF32(val * invHc, scalarL)) : val;
            }

            resL = inResQ.DeQue<half>();
            AscendC::Cast(f32Res, resL, AscendC::RoundMode::CAST_NONE, groupDim);
            inResQ.FreeTensor(resL);
            AscendC::PipeBarrier<PIPE_V>();

            if (hasCombine) {
                AscendC::LocalTensor<float> f32Blk = f32BlkBuf.Get<float>();
                if (injMode == 0) {
                    AscendC::Add(f32Res, f32Res, f32Blk, groupDim);
                } else {
                    AscendC::Axpy(f32Res, f32Blk, scale, groupDim);
                }
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::LocalTensor<half> combOutL = outCombQ.AllocTensor<half>();
                AscendC::Cast(combOutL, f32Res, AscendC::RoundMode::CAST_NONE, groupDim);
                AscendC::PipeBarrier<PIPE_V>();
                if (doNorm) {
                    AscendC::Cast(f32Res, combOutL, AscendC::RoundMode::CAST_NONE, groupDim);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                outCombQ.EnQue(combOutL);
                combOutL = outCombQ.DeQue<half>();
                AscendC::DataCopy(combOutGm[streamOffset], combOutL, groupDim);
                outCombQ.FreeTensor(combOutL);
            }

            if (doNorm) {
                AscendC::LocalTensor<float> wPlus1 = wPlus1Buf.Get<float>();
                AscendC::LocalTensor<float> workL = workBuf.Get<float>();
                AscendC::LocalTensor<float> sumL = sumBuf.Get<float>();

                AscendC::Mul(f32Tmp, f32Res, f32Res, groupDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceSum<float>(sumL, f32Tmp, workL, groupDim);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

                float meanSq = sumL.GetValue(0) * invDim;
                float invRms = ComputeScalarInvRmsF32(meanSq + eps, scalarL);

                AscendC::LocalTensor<float> wSlice = weightShared ? wPlus1[0] : wPlus1[stream * groupDim];
                AscendC::Muls(f32Res, f32Res, invRms, groupDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(f32Res, f32Res, wSlice, groupDim);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::LocalTensor<half> normOutL = outNormQ.AllocTensor<half>();
                AscendC::Cast(normOutL, f32Res, AscendC::RoundMode::CAST_NONE, groupDim);
                outNormQ.EnQue(normOutL);
                normOutL = outNormQ.DeQue<half>();
                AscendC::DataCopy(normOutGm[streamOffset], normOutL, groupDim);
                outNormQ.FreeTensor(normOutL);
            }
        }
    }
}

extern "C" int launch_hc_combine_norm_rowwise_fp16(
    void* stream,
    void* residual,
    void* block_output,
    void* injection,
    void* weight,
    void* comb_out,
    void* norm_out,
    uint32_t rows,
    uint32_t hc_count,
    uint32_t group_dim,
    uint32_t inj_row_stride,
    float eps,
    uint32_t has_combine,
    uint32_t inj_mode,
    uint32_t do_norm,
    uint32_t weight_shared) {
    if (rows == 0 || hc_count == 0 || group_dim == 0) {
        return 0;
    }
    if (hc_count * group_dim > 16384U) {
        return launch_hc_combine_norm_fp16(
            stream, residual, block_output, injection, weight, comb_out, norm_out,
            rows, hc_count, group_dim, inj_row_stride, eps, has_combine, inj_mode, do_norm, weight_shared);
    }
    uint32_t blockDim = rows < MAX_310P_CORES ? rows : MAX_310P_CORES;
    float invHc = 1.0f / static_cast<float>(hc_count);
    float invDim = 1.0f / static_cast<float>(group_dim);
    hc_combine_norm_rowwise_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(residual),
        reinterpret_cast<uint8_t*>(block_output),
        reinterpret_cast<uint8_t*>(injection),
        reinterpret_cast<uint8_t*>(weight),
        reinterpret_cast<uint8_t*>(comb_out),
        reinterpret_cast<uint8_t*>(norm_out),
        rows,
        hc_count,
        group_dim,
        inj_row_stride,
        invHc,
        invDim,
        eps,
        has_combine,
        inj_mode,
        do_norm,
        weight_shared);
    return 0;
}

extern "C" int launch_hc_gate_mix_fp16(
    void* stream,
    void* x,
    void* gate,
    void* out,
    uint32_t rows,
    uint32_t hc_count,
    uint32_t group_dim) {
    if (rows == 0 || hc_count == 0 || group_dim == 0) {
        return 0;
    }
    // Empirically optimal 310P3 column tiling:
    //   rows=1..2 -> 4 tiles (512 elems/tile, 4 or 8 cores)
    //   rows=3..4 -> 2 tiles (1024 elems/tile, 6 or 8 cores -> 1 task/core!)
    //   rows>=5   -> 1 tile  (2048 elems/tile, up to 8 cores)
    uint32_t colTiles = 1U;
    if (rows <= 2U && (group_dim % 64U == 0U)) {
        colTiles = 4U;
    } else if (rows <= 4U && (group_dim % 32U == 0U)) {
        colTiles = 2U;
    }
    uint32_t totalTasks = rows * colTiles;
    uint32_t blockDim = totalTasks < MAX_310P_CORES ? totalTasks : MAX_310P_CORES;
    float invHc = 1.0f / static_cast<float>(hc_count);
    hc_gate_mix_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x),
        reinterpret_cast<uint8_t*>(gate),
        reinterpret_cast<uint8_t*>(out),
        rows,
        hc_count,
        group_dim,
        colTiles,
        invHc);
    return 0;
}

extern "C" int launch_hc_silu_fp16(
    void* stream,
    void* x,
    void* out,
    uint32_t rows,
    uint32_t dim,
    uint32_t src_row_stride,
    uint32_t hc_count) {
    if (rows == 0 || dim == 0 || hc_count == 0) {
        return 0;
    }
    uint32_t blockDim = rows < MAX_310P_CORES ? rows : MAX_310P_CORES;
    float invHc = 1.0f / static_cast<float>(hc_count);
    hc_silu_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x),
        reinterpret_cast<uint8_t*>(out),
        rows,
        dim,
        src_row_stride,
        invHc);
    return 0;
}

// ===========================================================================
// FUSED ASCEND C++ CUBE W8A8 HYPER-CONNECTION PIPELINE (dav-m200 / 310P3)
//
// Replaces 5 launches (hc_combine_norm + FP16 hc_down + hc_silu + FP16 hc_up
// + hc_gate_mix) and 700.7 MB FP16 weights with 3 single-launch fused kernels
// consuming ONE shared FRACTAL_NZ INT8 weight buffer (350.3 MB, -0.34 GiB/card):
//   4. hc_combine_norm_quant_nz_fp16 : combine + Gemma RMSNorm + per-stream
//                                      group-2048 INT8 quant directly into
//                                      FRACTAL_NZ [mTiles, K/32, 16, 32]
//   5. hc_down_silu_w8a8_cube        : INT8 Cube Mmad on FRACTAL_NZ W_down
//                                      + per-stream/channel dequant + fused
//                                      hc_silu(x/hcCount) + injection split
//   6. hc_up_gate_mix_w8a8_cube      : on-chip UB->L1->L0A lowrank INT8 quant
//                                      + INT8 Cube Mmad on FRACTAL_NZ W_up
//                                      + fused sigmoid(gate) * xn mean mix
//                                      (never writes [T, 8192] gate to HBM!)
// ===========================================================================

// ---------------------------------------------------------------------------
// 4. Fused HC Combine + Grouped Gemma RMSNorm + Per-Stream INT8 NZ Quant
//    Outputs:
//      combOut  : [rows, hcCount * groupDim] FP16 (when hasCombine=1)
//      normOut  : [rows, hcCount * groupDim] FP16 (for hc_up_gate_mix)
//      quantNz  : [ceil(rows/16), (hcCount*groupDim)/32, 16, 32] INT8
//      scaleOut : [rows * hcCount, 8] FP32 (lane 0 = scale per (row, stream))
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void hc_combine_norm_quant_nz_fp16_kernel(
    __gm__ uint8_t* residualPtr,
    __gm__ uint8_t* blockOutPtr,
    __gm__ uint8_t* injPtr,
    __gm__ uint8_t* weightPtr,
    __gm__ uint8_t* combOutPtr,
    __gm__ uint8_t* normOutPtr,
    __gm__ uint8_t* quantNzPtr,
    __gm__ uint8_t* scaleOutPtr,
    uint32_t rows,
    uint32_t hcCount,
    uint32_t groupDim,
    uint32_t injRowStride,
    float invHc,
    float invDim,
    float eps,
    uint32_t hasCombine,
    uint32_t injMode,
    uint32_t weightShared) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint32_t totalTasks = rows * hcCount;
    if (blockIdx >= totalTasks) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inResQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inBlkQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inWQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outCombQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outNormQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQuantQ;

    AscendC::TBuf<AscendC::TPosition::VECCALC> f32ResBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> f32TmpBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> f32AuxBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> qHalfBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sumBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maxBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scalarBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scaleOutBuf;

    uint32_t bytes16 = groupDim * sizeof(half);
    uint32_t bytes32 = groupDim * sizeof(float);
    uint32_t bytes8 = groupDim * sizeof(int8_t);

    pipe.InitBuffer(inResQ, 1, bytes16);
    if (hasCombine) {
        pipe.InitBuffer(inBlkQ, 1, bytes16);
        pipe.InitBuffer(outCombQ, 1, bytes16);
    }
    pipe.InitBuffer(inWQ, 1, bytes16);
    pipe.InitBuffer(outNormQ, 1, bytes16);
    pipe.InitBuffer(outQuantQ, 1, bytes8);

    pipe.InitBuffer(f32ResBuf, bytes32);
    pipe.InitBuffer(f32TmpBuf, bytes32);
    pipe.InitBuffer(f32AuxBuf, bytes32);
    pipe.InitBuffer(qHalfBuf, bytes16);
    pipe.InitBuffer(workBuf, WORK_FLOATS * sizeof(float));
    pipe.InitBuffer(sumBuf, SCALAR_FLOATS * sizeof(float));
    pipe.InitBuffer(maxBuf, SCALAR_FLOATS * sizeof(float));
    pipe.InitBuffer(scalarBuf, SCALAR_FLOATS * sizeof(float));
    pipe.InitBuffer(scaleOutBuf, SCALAR_FLOATS * sizeof(float));

    uint32_t numMTiles = (rows + 15U) / 16U;
    uint32_t kTilesStream = groupDim / 32U;
    uint32_t kTilesTotal = hcCount * kTilesStream;
    uint64_t totalElems = static_cast<uint64_t>(rows) * hcCount * groupDim;

    AscendC::GlobalTensor<half> resGm;
    AscendC::GlobalTensor<half> blkGm;
    AscendC::GlobalTensor<half> injGm;
    AscendC::GlobalTensor<half> wGm;
    AscendC::GlobalTensor<half> combOutGm;
    AscendC::GlobalTensor<half> normOutGm;
    AscendC::GlobalTensor<int8_t> quantNzGm;
    AscendC::GlobalTensor<float> scaleOutGm;

    resGm.SetGlobalBuffer((__gm__ half*)residualPtr, totalElems);
    if (hasCombine) {
        blkGm.SetGlobalBuffer((__gm__ half*)blockOutPtr, static_cast<uint64_t>(rows) * groupDim);
        combOutGm.SetGlobalBuffer((__gm__ half*)combOutPtr, totalElems);
        if (injMode != 0) {
            injGm.SetGlobalBuffer((__gm__ half*)injPtr, static_cast<uint64_t>(rows) * injRowStride);
        }
    }
    uint64_t wElems = weightShared ? static_cast<uint64_t>(groupDim) : static_cast<uint64_t>(hcCount) * groupDim;
    wGm.SetGlobalBuffer((__gm__ half*)weightPtr, wElems);
    normOutGm.SetGlobalBuffer((__gm__ half*)normOutPtr, totalElems);
    quantNzGm.SetGlobalBuffer((__gm__ int8_t*)quantNzPtr, static_cast<uint64_t>(numMTiles) * kTilesTotal * 512ULL);
    scaleOutGm.SetGlobalBuffer((__gm__ float*)scaleOutPtr, static_cast<uint64_t>(totalTasks) * SCALAR_FLOATS);

    AscendC::LocalTensor<float> f32Res = f32ResBuf.Get<float>();
    AscendC::LocalTensor<float> f32Tmp = f32TmpBuf.Get<float>();
    AscendC::LocalTensor<float> f32Aux = f32AuxBuf.Get<float>();
    AscendC::LocalTensor<half> qHalfL = qHalfBuf.Get<half>();
    AscendC::LocalTensor<float> workL = workBuf.Get<float>();
    AscendC::LocalTensor<float> sumL = sumBuf.Get<float>();
    AscendC::LocalTensor<float> maxL = maxBuf.Get<float>();
    AscendC::LocalTensor<float> scalarL = scalarBuf.Get<float>();
    AscendC::LocalTensor<float> scaleOutL = scaleOutBuf.Get<float>();

    AscendC::Duplicate<float>(scalarL, 1.0f, SCALAR_FLOATS);
    AscendC::Duplicate<float>(scaleOutL, 0.0f, SCALAR_FLOATS);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);

    for (uint32_t task = blockIdx; task < totalTasks; task += blockNum) {
        uint32_t row = task / hcCount;
        uint32_t stream = task % hcCount;
        uint64_t streamOffset = static_cast<uint64_t>(task) * groupDim;

        // 1. Load residual stream [groupDim] FP16 -> UB
        AscendC::LocalTensor<half> resL = inResQ.AllocTensor<half>();
        AscendC::DataCopy(resL, resGm[streamOffset], groupDim);
        inResQ.EnQue(resL);

        if (hasCombine) {
            AscendC::LocalTensor<half> blkL = inBlkQ.AllocTensor<half>();
            AscendC::DataCopy(blkL, blkGm[static_cast<uint64_t>(row) * groupDim], groupDim);
            inBlkQ.EnQue(blkL);

            float scale = 1.0f;
            if (injMode == 1) {
                uint64_t injIdx = static_cast<uint64_t>(row) * injRowStride + stream;
                float logit = static_cast<float>(injGm.GetValue(injIdx));
                scale = 2.0f * ComputeScalarSigmoidF32(logit * invHc, scalarL);
            } else if (injMode == 2) {
                uint64_t injIdx = static_cast<uint64_t>(row) * injRowStride + stream;
                scale = static_cast<float>(injGm.GetValue(injIdx));
            }

            resL = inResQ.DeQue<half>();
            blkL = inBlkQ.DeQue<half>();
            AscendC::Cast(f32Res, resL, AscendC::RoundMode::CAST_NONE, groupDim);
            AscendC::Cast(f32Tmp, blkL, AscendC::RoundMode::CAST_NONE, groupDim);
            inResQ.FreeTensor(resL);
            inBlkQ.FreeTensor(blkL);
            AscendC::PipeBarrier<PIPE_V>();

            if (injMode == 0) {
                AscendC::Add(f32Res, f32Res, f32Tmp, groupDim);
            } else {
                AscendC::Axpy(f32Res, f32Tmp, scale, groupDim);
            }
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::LocalTensor<half> combOutL = outCombQ.AllocTensor<half>();
            AscendC::Cast(combOutL, f32Res, AscendC::RoundMode::CAST_NONE, groupDim);
            AscendC::PipeBarrier<PIPE_V>();
            // Preserve exact combine -> FP16 -> RMSNorm materialization boundary
            AscendC::Cast(f32Res, combOutL, AscendC::RoundMode::CAST_NONE, groupDim);
            AscendC::PipeBarrier<PIPE_V>();
            outCombQ.EnQue(combOutL);
            combOutL = outCombQ.DeQue<half>();
            AscendC::DataCopy(combOutGm[streamOffset], combOutL, groupDim);
            outCombQ.FreeTensor(combOutL);
        } else {
            resL = inResQ.DeQue<half>();
            AscendC::Cast(f32Res, resL, AscendC::RoundMode::CAST_NONE, groupDim);
            inResQ.FreeTensor(resL);
            AscendC::PipeBarrier<PIPE_V>();
        }

        // 2. Grouped Gemma RMSNorm
        uint64_t wOffset = weightShared ? 0ULL : static_cast<uint64_t>(stream) * groupDim;
        AscendC::LocalTensor<half> wL = inWQ.AllocTensor<half>();
        AscendC::DataCopy(wL, wGm[wOffset], groupDim);
        inWQ.EnQue(wL);

        AscendC::Mul(f32Tmp, f32Res, f32Res, groupDim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceSum<float>(sumL, f32Tmp, workL, groupDim);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        wL = inWQ.DeQue<half>();
        AscendC::Cast(f32Aux, wL, AscendC::RoundMode::CAST_NONE, groupDim);
        inWQ.FreeTensor(wL);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(f32Aux, f32Aux, 1.0f, groupDim);

        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        float meanSq = sumL.GetValue(0) * invDim;
        float invRms = ComputeScalarInvRmsF32(meanSq + eps, scalarL);

        AscendC::Muls(f32Res, f32Res, invRms, groupDim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(f32Res, f32Res, f32Aux, groupDim);
        AscendC::PipeBarrier<PIPE_V>();

        // 3. Emit FP16 normOut (for hc_up_gate_mix)
        AscendC::LocalTensor<half> normOutL = outNormQ.AllocTensor<half>();
        AscendC::Cast(normOutL, f32Res, AscendC::RoundMode::CAST_NONE, groupDim);
        outNormQ.EnQue(normOutL);
        normOutL = outNormQ.DeQue<half>();
        AscendC::DataCopy(normOutGm[streamOffset], normOutL, groupDim);
        outNormQ.FreeTensor(normOutL);

        // 4. Fused per-stream INT8 dynamic quantization directly into FRACTAL_NZ
        AscendC::Abs(f32Tmp, f32Res, groupDim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceMax<float>(maxL, f32Tmp, workL, groupDim, false);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);

        float amax = maxL.GetValue(0);
        float clampedMax = (amax > 1e-8f) ? amax : 1e-8f;
        float qScale = clampedMax * (1.0f / 127.0f);
        float invQScale = 127.0f / clampedMax;

        // Write 32B-aligned per-stream scale slot (zero multi-core collision)
        scaleOutL.SetValue(0, qScale);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
        AscendC::DataCopy(scaleOutGm[static_cast<uint64_t>(task) * SCALAR_FLOATS], scaleOutL, SCALAR_FLOATS);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);

        AscendC::Muls(f32Res, f32Res, invQScale, groupDim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(f32Res, f32Res, 127.0f, groupDim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(f32Res, f32Res, -127.0f, groupDim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(qHalfL, f32Res, AscendC::RoundMode::CAST_NONE, groupDim);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::LocalTensor<int8_t> qI8L = outQuantQ.AllocTensor<int8_t>();
        AscendC::Cast(qI8L, qHalfL, AscendC::RoundMode::CAST_ROUND, groupDim);
        outQuantQ.EnQue(qI8L);
        qI8L = outQuantQ.DeQue<int8_t>();

        // 2D strided MTE3 directly into FRACTAL_NZ [mTiles, kTilesTotal, 16, 32]
        uint32_t mTile = row / 16U;
        uint32_t mIn = row % 16U;
        uint64_t kTileStart = static_cast<uint64_t>(stream) * kTilesStream;
        uint64_t dstOff =
            (static_cast<uint64_t>(mTile) * kTilesTotal + kTileStart) * 512ULL +
            static_cast<uint64_t>(mIn) * 32ULL;
        AscendC::DataCopyParams nzDc;
        nzDc.blockCount = static_cast<uint16_t>(kTilesStream);
        nzDc.blockLen = 1;       // 32 bytes = 32 int8s
        nzDc.srcStride = 0;      // contiguous in UB
        nzDc.dstStride = 15;     // skip 15 * 32B -> 512B fractal stride!
        AscendC::DataCopy(quantNzGm[dstOff], qI8L, nzDc);
        outQuantQ.FreeTensor(qI8L);
    }
}

// ---------------------------------------------------------------------------
// 5. Fused INT8 Cube hc_down + Per-Stream Dequant + hc_silu + Injection Split
//    Single-pass M <= 32 (mPad = 16 or 32 -> reads W_down ONCE for all T<=32!),
//    Core 7 processes contiguous 3-tile block [14, 15, 16] in ONE pass (zero
//    double-read of A!), and CO1/CO2 are double-buffered across streams.
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void hc_down_silu_w8a8_cube_kernel(
    __gm__ uint8_t* aNzPtr,
    __gm__ uint8_t* aScalePtr,
    __gm__ uint8_t* wNzPtr,
    __gm__ uint8_t* wScalePtr,
    __gm__ uint8_t* lowrankSiluOutPtr,
    __gm__ uint8_t* injOutPtr,
    uint32_t rows,
    uint32_t hcCount,
    uint32_t groupDim,
    uint32_t lowrank,
    uint32_t nTilesTotal,
    uint32_t useCombine,
    float invHc) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint32_t lowrankNTiles = lowrank / 16U;
    uint32_t kTilesStream = groupDim / 32U;
    uint32_t kTilesTotal = hcCount * kTilesStream;
    uint32_t numChunks = lowrankNTiles / 2U;  // 8 chunks for lowrank=256 -> 1/core!
    if (blockIdx >= numChunks) {
        return;
    }

    // Single pass for all T <= 32 (mPad = 16 for T <= 16, mPad = 32 for 17 <= T <= 32)
    uint32_t mStep = (rows <= 16U) ? 16U : 32U;
    uint32_t mTilesPerStep = mStep / 16U;
    uint32_t numMTilesTotal = (rows + 15U) / 16U;

    constexpr uint32_t KT = 16U;       // 16 * 32 = 512 K per Cube step
    constexpr uint32_t MAX_NT = 3U;    // Core 7 handles [14, 15, 16] contiguous when useCombine=1!
    constexpr uint32_t MAX_M = 32U;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::A1, 2> inA1Q;
    AscendC::TQue<AscendC::QuePosition::A2, 2> inA2Q;
    AscendC::TQue<AscendC::QuePosition::B1, 2> inB1Q;
    AscendC::TQue<AscendC::QuePosition::B2, 2> inB2Q;
    AscendC::TQue<AscendC::QuePosition::CO1, 2> outCO1Q;
    AscendC::TQue<AscendC::QuePosition::CO2, 2> outCO2Q;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outFp16Q;

    AscendC::TBuf<AscendC::TPosition::VECCALC> cF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> rowF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> accF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sigF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> wScaleBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> xScaleBuf;

    pipe.InitBuffer(inA1Q, 2, mStep * KT * 32U);               // <= 32 KB L1
    pipe.InitBuffer(inA2Q, 2, mStep * KT * 32U);               // <= 32 KB L0A (64 KB avail)
    pipe.InitBuffer(inB1Q, 2, KT * 32U * MAX_NT * 16U);        // 2 * 24 KB = 48 KB L1
    pipe.InitBuffer(inB2Q, 2, KT * 32U * MAX_NT * 16U);        // 2 * 24 KB = 48 KB L0B (64 KB avail)
    pipe.InitBuffer(outCO1Q, 2, mStep * MAX_NT * 16U * 4U);    // <= 12 KB L0C
    pipe.InitBuffer(outCO2Q, 2, mStep * MAX_NT * 16U * 4U);    // <= 12 KB UB
    pipe.InitBuffer(outFp16Q, 2, mStep * 32U * 2U);            // <= 4 KB UB

    pipe.InitBuffer(cF32Buf, mStep * MAX_NT * 16U * sizeof(float));
    pipe.InitBuffer(rowF32Buf, mStep * MAX_NT * 16U * sizeof(float));
    pipe.InitBuffer(accF32Buf, mStep * MAX_NT * 16U * sizeof(float));
    pipe.InitBuffer(sigF32Buf, mStep * 32U * sizeof(float));
    pipe.InitBuffer(wScaleBuf, MAX_NT * 16U * sizeof(float));
    pipe.InitBuffer(xScaleBuf, MAX_M * 8U * SCALAR_FLOATS * sizeof(float));

    AscendC::GlobalTensor<int8_t> aGm;
    AscendC::GlobalTensor<float> aScaleGm;
    AscendC::GlobalTensor<int8_t> wGm;
    AscendC::GlobalTensor<float> wScaleGm;
    AscendC::GlobalTensor<half> lowrankOutGm;
    AscendC::GlobalTensor<half> injOutGm;

    aGm.SetGlobalBuffer((__gm__ int8_t*)aNzPtr, static_cast<uint64_t>(numMTilesTotal) * kTilesTotal * 512ULL);
    aScaleGm.SetGlobalBuffer((__gm__ float*)aScalePtr, static_cast<uint64_t>(rows) * hcCount * SCALAR_FLOATS);
    wGm.SetGlobalBuffer((__gm__ int8_t*)wNzPtr, static_cast<uint64_t>(kTilesTotal) * nTilesTotal * 512ULL);
    wScaleGm.SetGlobalBuffer((__gm__ float*)wScalePtr, static_cast<uint64_t>(nTilesTotal) * 16ULL);
    lowrankOutGm.SetGlobalBuffer((__gm__ half*)lowrankSiluOutPtr, static_cast<uint64_t>(rows) * lowrank);
    if (useCombine != 0U) {
        injOutGm.SetGlobalBuffer((__gm__ half*)injOutPtr, static_cast<uint64_t>(rows) * 16ULL);
    }

    AscendC::LocalTensor<float> cF32 = cF32Buf.Get<float>();
    AscendC::LocalTensor<float> rowF32 = rowF32Buf.Get<float>();
    AscendC::LocalTensor<float> accF32 = accF32Buf.Get<float>();
    AscendC::LocalTensor<float> sigF32 = sigF32Buf.Get<float>();
    AscendC::LocalTensor<float> wScaleUb = wScaleBuf.Get<float>();
    AscendC::LocalTensor<float> xScaleUb = xScaleBuf.Get<float>();

    for (uint32_t mBase = 0; mBase < rows; mBase += mStep) {
        uint32_t curM = (mBase + mStep <= rows) ? mStep : (rows - mBase);
        uint32_t curMTiles = (curM + 15U) / 16U;
        uint32_t curMPad = curMTiles * 16U;
        uint32_t mTileStart = mBase / 16U;

        // Load curM * hcCount * 8 scale floats once
        AscendC::DataCopy(xScaleUb, aScaleGm[static_cast<uint64_t>(mBase) * hcCount * SCALAR_FLOATS], curM * hcCount * SCALAR_FLOATS);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

        for (uint32_t chunkIdx = blockIdx; chunkIdx < numChunks; chunkIdx += blockNum) {
            bool hasInj = (useCombine != 0U && chunkIdx == (numChunks - 1U));
            uint32_t nb = chunkIdx * 2U;
            uint32_t curNT = hasInj ? 3U : 2U;
            uint32_t curN = curNT * 16U;

            // Prefetch wScale [curN] FP32 into UB
            AscendC::DataCopy(wScaleUb, wScaleGm[static_cast<uint64_t>(nb) * 16ULL], curN);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

            for (uint32_t s = 0; s < hcCount; ++s) {
                uint32_t kStreamBase = s * kTilesStream;
                AscendC::LocalTensor<int32_t> cL0 = outCO1Q.AllocTensor<int32_t>();

                for (uint32_t kb = 0; kb < kTilesStream; kb += KT) {
                    uint32_t curKT = (kb + KT <= kTilesStream) ? KT : (kTilesStream - kb);
                    uint32_t kAbs = kStreamBase + kb;

                    // GM -> L1 for A: [curMTiles, curKT, 16, 32] (zZ!)
                    AscendC::LocalTensor<int8_t> aL1 = inA1Q.AllocTensor<int8_t>();
                    if (curMTiles == 1U) {
                        uint64_t aOff = (static_cast<uint64_t>(mTileStart) * kTilesTotal + kAbs) * 512ULL;
                        AscendC::DataCopy(aL1, aGm[aOff], curKT * 512U);
                    } else {
                        AscendC::DataCopyParams aDc;
                        aDc.blockCount = static_cast<uint16_t>(curMTiles);
                        aDc.blockLen = static_cast<uint16_t>(curKT * 16U);
                        aDc.srcStride = static_cast<uint16_t>((kTilesTotal - curKT) * 16U);
                        aDc.dstStride = 0;
                        uint64_t aOff = (static_cast<uint64_t>(mTileStart) * kTilesTotal + kAbs) * 512ULL;
                        AscendC::DataCopy(aL1, aGm[aOff], aDc);
                    }
                    inA1Q.EnQue(aL1);

                    // GM -> L1 for W: [curKT, curNT, 16, 32] (zN!)
                    AscendC::LocalTensor<int8_t> bL1 = inB1Q.AllocTensor<int8_t>();
                    AscendC::DataCopyParams bDc;
                    bDc.blockCount = static_cast<uint16_t>(curKT);
                    bDc.blockLen = static_cast<uint16_t>(curNT * 16U);
                    bDc.srcStride = static_cast<uint16_t>((nTilesTotal - curNT) * 16U);
                    bDc.dstStride = 0;
                    AscendC::DataCopy(bL1, wGm[(static_cast<uint64_t>(kAbs) * nTilesTotal + nb) * 512ULL], bDc);
                    inB1Q.EnQue(bL1);

                    // L1 -> L0A / L0B
                    aL1 = inA1Q.DeQue<int8_t>();
                    AscendC::LocalTensor<int8_t> aL0 = inA2Q.AllocTensor<int8_t>();
                    AscendC::LoadData2DParams aLp;
                    aLp.startIndex = 0;
                    aLp.repeatTimes = static_cast<uint8_t>(curMTiles * curKT);
                    aLp.srcStride = 1;
                    aLp.dstGap = 0;
                    aLp.ifTranspose = false;
                    AscendC::LoadData(aL0, aL1, aLp);
                    inA1Q.FreeTensor(aL1);
                    inA2Q.EnQue(aL0);

                    bL1 = inB1Q.DeQue<int8_t>();
                    AscendC::LocalTensor<int8_t> bL0 = inB2Q.AllocTensor<int8_t>();
                    AscendC::LoadData2DParams bLp;
                    bLp.startIndex = 0;
                    bLp.repeatTimes = static_cast<uint8_t>(curKT * curNT);
                    bLp.srcStride = 1;
                    bLp.dstGap = 0;
                    bLp.ifTranspose = false;
                    AscendC::LoadData(bL0, bL1, bLp);
                    inB1Q.FreeTensor(bL1);
                    inB2Q.EnQue(bL0);

                    // Cube INT8 Mmad: [curMPad, curKT*32] x [curKT*32, curN] -> [curNT, curMPad, 16] int32
                    aL0 = inA2Q.DeQue<int8_t>();
                    bL0 = inB2Q.DeQue<int8_t>();
                    AscendC::MmadParams mmParams;
                    mmParams.m = static_cast<uint16_t>(curMPad);
                    mmParams.n = static_cast<uint16_t>(curN);
                    mmParams.k = static_cast<uint16_t>(curKT * 32U);
                    mmParams.cmatrixInitVal = (kb == 0U);
                    AscendC::Mmad(cL0, aL0, bL0, mmParams);
                    inA2Q.FreeTensor(aL0);
                    inB2Q.FreeTensor(bL0);
                }

                outCO1Q.EnQue(cL0);
                cL0 = outCO1Q.DeQue<int32_t>();

                AscendC::LocalTensor<int32_t> cUb = outCO2Q.AllocTensor<int32_t>();
                AscendC::DataCopyParams dcMat;
                dcMat.blockCount = 1;
                dcMat.blockLen = static_cast<uint16_t>(curNT * curMTiles);
                dcMat.srcStride = 0;
                dcMat.dstStride = 0;
                AscendC::DataCopyEnhancedParams enhParams;
                enhParams.blockMode = AscendC::BlockMode::BLOCK_MODE_MATRIX;
                AscendC::DataCopy(cUb, cL0, dcMat, enhParams);
                outCO1Q.FreeTensor(cL0);

                outCO2Q.EnQue(cUb);
                cUb = outCO2Q.DeQue<int32_t>();
                AscendC::Cast(cF32, cUb, AscendC::RoundMode::CAST_NONE, curNT * curMPad * 16U);
                outCO2Q.FreeTensor(cUb);
                AscendC::PipeBarrier<PIPE_V>();

                // Rearrange [curNT, curMPad, 16] -> rowF32 [curM, curN]
                AscendC::DataCopyParams trDc;
                trDc.blockCount = static_cast<uint16_t>(curM);
                trDc.blockLen = 2;  // 64B = 16 floats
                trDc.srcStride = 0;
                trDc.dstStride = static_cast<uint16_t>((curNT - 1U) * 2U);
                for (uint32_t nt = 0; nt < curNT; ++nt) {
                    AscendC::DataCopy(rowF32[nt * 16U], cF32[nt * curMPad * 16U], trDc);
                }
                AscendC::PipeBarrier<PIPE_V>();

                for (uint32_t t = 0; t < curM; ++t) {
                    float xs = xScaleUb.GetValue((t * hcCount + s) * SCALAR_FLOATS);
                    if (s == 0U) {
                        AscendC::Muls(accF32[t * curN], rowF32[t * curN], xs, curN);
                    } else {
                        AscendC::Axpy(accF32[t * curN], rowF32[t * curN], xs, curN);
                    }
                }
                AscendC::PipeBarrier<PIPE_V>();
            }

            // Apply per-channel wScale [curN]
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            for (uint32_t t = 0; t < curM; ++t) {
                AscendC::Mul(accF32[t * curN], accF32[t * curN], wScaleUb, curN);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID7);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID7);

            // Split out lowrank [curM, 32] (with fused hc_silu!) and optional inj [curM, 16] (raw logits!)
            if (hasInj) {
                // Extract inj cols [32..47] from accF32 [curM, 48] -> rowF32 [curM, 16]
                AscendC::DataCopyParams extInj;
                extInj.blockCount = static_cast<uint16_t>(curM);
                extInj.blockLen = 2;    // 16 floats = 64B
                extInj.srcStride = 4;   // skip 32 floats = 128B
                extInj.dstStride = 0;
                AscendC::DataCopy(rowF32, accF32[32], extInj);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::LocalTensor<half> injL = outFp16Q.AllocTensor<half>();
                AscendC::Cast(injL, rowF32, AscendC::RoundMode::CAST_NONE, curM * 16U);
                outFp16Q.EnQue(injL);
                injL = outFp16Q.DeQue<half>();
                AscendC::DataCopy(injOutGm[static_cast<uint64_t>(mBase) * 16ULL], injL, curM * 16U);
                outFp16Q.FreeTensor(injL);

                // Extract lowrank cols [0..31] from accF32 [curM, 48] -> rowF32 [curM, 32]
                AscendC::DataCopyParams extLr;
                extLr.blockCount = static_cast<uint16_t>(curM);
                extLr.blockLen = 4;     // 32 floats = 128B
                extLr.srcStride = 2;    // skip 16 floats = 64B
                extLr.dstStride = 0;
                AscendC::DataCopy(rowF32, accF32[0], extLr);
                AscendC::PipeBarrier<PIPE_V>();

                uint32_t totalLr = curM * 32U;
                AscendC::Muls(rowF32, rowF32, invHc, totalLr);
                AscendC::PipeBarrier<PIPE_V>();
                VectorSigmoidF32(sigF32, rowF32, totalLr);
                AscendC::Mul(rowF32, rowF32, sigF32, totalLr);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::LocalTensor<half> outL = outFp16Q.AllocTensor<half>();
                AscendC::Cast(outL, rowF32, AscendC::RoundMode::CAST_NONE, totalLr);
                outFp16Q.EnQue(outL);
                outL = outFp16Q.DeQue<half>();

                AscendC::DataCopyParams outDc;
                outDc.blockCount = static_cast<uint16_t>(curM);
                outDc.blockLen = 2;  // 64B = 32 FP16
                outDc.srcStride = 0;
                outDc.dstStride = static_cast<uint16_t>((lowrank - 32U) / 16U);
                AscendC::DataCopy(lowrankOutGm[static_cast<uint64_t>(mBase) * lowrank + static_cast<uint64_t>(nb) * 16ULL], outL, outDc);
                outFp16Q.FreeTensor(outL);
            } else {
                uint32_t totalLr = curM * 32U;
                AscendC::Muls(accF32, accF32, invHc, totalLr);
                AscendC::PipeBarrier<PIPE_V>();
                VectorSigmoidF32(sigF32, accF32, totalLr);
                AscendC::Mul(accF32, accF32, sigF32, totalLr);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::LocalTensor<half> outL = outFp16Q.AllocTensor<half>();
                AscendC::Cast(outL, accF32, AscendC::RoundMode::CAST_NONE, totalLr);
                outFp16Q.EnQue(outL);
                outL = outFp16Q.DeQue<half>();

                AscendC::DataCopyParams outDc;
                outDc.blockCount = static_cast<uint16_t>(curM);
                outDc.blockLen = 2;  // 64B = 32 FP16
                outDc.srcStride = 0;
                outDc.dstStride = static_cast<uint16_t>((lowrank - 32U) / 16U);
                AscendC::DataCopy(lowrankOutGm[static_cast<uint64_t>(mBase) * lowrank + static_cast<uint64_t>(nb) * 16ULL], outL, outDc);
                outFp16Q.FreeTensor(outL);
            }
        }
        if (mBase + mStep < rows) {
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID6);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID6);
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Fused On-Chip Quant + INT8 Cube hc_up + hc_gate_mix Kernel
//    Single-pass M <= 32 (reads W_up ONCE for all T<=32!), NT=8 (128 cols ->
//    2x bigger contiguous W_up DMA bursts, 2x fewer Cube launches), and
//    software-pipelined CO1/CO2/B1 so Cube + HBM DMA overlap Vector sigmoid!
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void hc_up_gate_mix_w8a8_cube_kernel(
    __gm__ uint8_t* lowrankSiluPtr,
    __gm__ uint8_t* xnPtr,
    __gm__ uint8_t* wUpNzPtr,
    __gm__ uint8_t* wUpScalePtr,
    __gm__ uint8_t* outPtr,
    uint32_t rows,
    uint32_t hcCount,
    uint32_t groupDim,
    uint32_t lowrank,
    float invHc) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();

    constexpr uint32_t NT = 8U;         // 8 * 16 = 128 output cols per group
    constexpr uint32_t COL_BLK = 128U;
    uint32_t colGroups = groupDim / COL_BLK;  // 16 groups for groupDim=2048 -> 2/core!
    if (blockIdx >= colGroups) {
        return;
    }

    uint32_t mStep = (rows <= 16U) ? 16U : 32U;
    uint32_t kTiles = lowrank / 32U;               // 8 tiles for lowrank=256
    uint32_t dim = hcCount * groupDim;             // 8192
    uint32_t nTilesTotal = dim / 16U;              // 512
    uint32_t groupNTiles = groupDim / 16U;         // 128

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inLrQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inXnQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inWScaleQ;
    AscendC::TQue<AscendC::QuePosition::B1, 2> inB1Q;
    AscendC::TQue<AscendC::QuePosition::B2, 1> inB2Q;
    AscendC::TQue<AscendC::QuePosition::CO1, 2> outCO1Q;
    AscendC::TQue<AscendC::QuePosition::CO2, 2> outCO2Q;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outFp16Q;

    AscendC::TBuf<AscendC::TPosition::A1> aL1Buf;
    AscendC::TBuf<AscendC::TPosition::A2> aL0Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> lrF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> lrAbsBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> lrHalfBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> lrI8RowBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> lrI8NzBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maxBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> cF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gateMatBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> xnF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> mixAccBuf;

    uint32_t mTilesMax = mStep / 16U;
    uint32_t aNzBytes = mTilesMax * kTiles * 512U;   // 4 KB (m=16) or 8 KB (m=32)
    uint32_t bTileBytes = kTiles * NT * 512U;        // 32 KB for lowrank=256, NT=8

    pipe.InitBuffer(inLrQ, 1, mStep * lowrank * sizeof(half));        // <= 16 KB UB
    pipe.InitBuffer(inXnQ, 2, mStep * COL_BLK * sizeof(half));        // <= 16 KB UB
    pipe.InitBuffer(inWScaleQ, 2, COL_BLK * sizeof(float));           // 1 KB UB
    pipe.InitBuffer(inB1Q, 2, bTileBytes);                            // 2 * 32 KB = 64 KB L1
    pipe.InitBuffer(inB2Q, 1, bTileBytes);                            // 32 KB L0B
    pipe.InitBuffer(outCO1Q, 2, mStep * COL_BLK * sizeof(int32_t));   // <= 32 KB L0C
    pipe.InitBuffer(outCO2Q, 2, mStep * COL_BLK * sizeof(int32_t));   // <= 32 KB UB
    pipe.InitBuffer(outFp16Q, 1, mStep * COL_BLK * sizeof(half));     // <= 8 KB UB

    pipe.InitBuffer(aL1Buf, aNzBytes);                                // <= 8 KB L1
    pipe.InitBuffer(aL0Buf, aNzBytes);                                // <= 8 KB L0A
    pipe.InitBuffer(lrF32Buf, mStep * lowrank * sizeof(float));       // <= 32 KB UB
    pipe.InitBuffer(lrAbsBuf, lowrank * sizeof(float));               // 1 KB UB
    pipe.InitBuffer(lrHalfBuf, lowrank * sizeof(half));               // 0.5 KB UB
    pipe.InitBuffer(lrI8RowBuf, lowrank * sizeof(int8_t));            // 0.25 KB UB
    pipe.InitBuffer(lrI8NzBuf, aNzBytes);                             // <= 8 KB UB
    pipe.InitBuffer(workBuf, WORK_FLOATS * sizeof(float));            // 1 KB UB
    pipe.InitBuffer(maxBuf, SCALAR_FLOATS * sizeof(float));           // 32 B UB
    pipe.InitBuffer(cF32Buf, mStep * COL_BLK * sizeof(float));        // <= 16 KB UB
    pipe.InitBuffer(gateMatBuf, mStep * COL_BLK * sizeof(float));     // <= 16 KB UB
    pipe.InitBuffer(xnF32Buf, mStep * COL_BLK * sizeof(float));       // <= 16 KB UB
    pipe.InitBuffer(mixAccBuf, mStep * COL_BLK * sizeof(float));      // <= 16 KB UB

    AscendC::GlobalTensor<half> lrGm;
    AscendC::GlobalTensor<half> xnGm;
    AscendC::GlobalTensor<int8_t> wGm;
    AscendC::GlobalTensor<float> wScaleGm;
    AscendC::GlobalTensor<half> outGm;

    lrGm.SetGlobalBuffer((__gm__ half*)lowrankSiluPtr, static_cast<uint64_t>(rows) * lowrank);
    xnGm.SetGlobalBuffer((__gm__ half*)xnPtr, static_cast<uint64_t>(rows) * dim);
    wGm.SetGlobalBuffer((__gm__ int8_t*)wUpNzPtr, static_cast<uint64_t>(kTiles) * nTilesTotal * 512ULL);
    wScaleGm.SetGlobalBuffer((__gm__ float*)wUpScalePtr, static_cast<uint64_t>(dim));
    outGm.SetGlobalBuffer((__gm__ half*)outPtr, static_cast<uint64_t>(rows) * groupDim);

    AscendC::LocalTensor<int8_t> aL1 = aL1Buf.Get<int8_t>();
    AscendC::LocalTensor<int8_t> aL0 = aL0Buf.Get<int8_t>();
    AscendC::LocalTensor<float> lrF32 = lrF32Buf.Get<float>();
    AscendC::LocalTensor<float> lrAbs = lrAbsBuf.Get<float>();
    AscendC::LocalTensor<half> lrHalf = lrHalfBuf.Get<half>();
    AscendC::LocalTensor<int8_t> lrI8Row = lrI8RowBuf.Get<int8_t>();
    AscendC::LocalTensor<int8_t> lrI8Nz = lrI8NzBuf.Get<int8_t>();
    AscendC::LocalTensor<float> workL = workBuf.Get<float>();
    AscendC::LocalTensor<float> maxL = maxBuf.Get<float>();
    AscendC::LocalTensor<float> cF32 = cF32Buf.Get<float>();
    AscendC::LocalTensor<float> gateMat = gateMatBuf.Get<float>();
    AscendC::LocalTensor<float> xnF32 = xnF32Buf.Get<float>();
    AscendC::LocalTensor<float> mixAcc = mixAccBuf.Get<float>();

    float aScaleArr[32];

    for (uint32_t mBase = 0; mBase < rows; mBase += mStep) {
        uint32_t curM = (mBase + mStep <= rows) ? mStep : (rows - mBase);
        uint32_t curMTiles = (curM + 15U) / 16U;
        uint32_t curMPad = curMTiles * 16U;
        uint32_t curANzBytes = curMTiles * kTiles * 512U;

        // 1. Load lowrank_silu [curM, lowrank] FP16 -> quantize to INT8 zZ on-chip!
        AscendC::LocalTensor<half> lrL = inLrQ.AllocTensor<half>();
        AscendC::DataCopy(lrL, lrGm[static_cast<uint64_t>(mBase) * lowrank], curM * lowrank);
        inLrQ.EnQue(lrL);
        lrL = inLrQ.DeQue<half>();
        AscendC::Cast(lrF32, lrL, AscendC::RoundMode::CAST_NONE, curM * lowrank);
        inLrQ.FreeTensor(lrL);
        AscendC::PipeBarrier<PIPE_V>();

        for (uint32_t t = 0; t < curM; ++t) {
            AscendC::LocalTensor<float> rowSrc = lrF32[t * lowrank];
            AscendC::Abs(lrAbs, rowSrc, lowrank);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceMax<float>(maxL, lrAbs, workL, lowrank, false);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

            float amax = maxL.GetValue(0);
            float clampedMax = (amax > 1e-8f) ? amax : 1e-8f;
            aScaleArr[t] = clampedMax * (1.0f / 127.0f);
            float invScale = 127.0f / clampedMax;

            AscendC::Muls(rowSrc, rowSrc, invScale, lowrank);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(rowSrc, rowSrc, 127.0f, lowrank);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(rowSrc, rowSrc, -127.0f, lowrank);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(lrHalf, rowSrc, AscendC::RoundMode::CAST_NONE, lowrank);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(lrI8Row, lrHalf, AscendC::RoundMode::CAST_ROUND, lowrank);
            AscendC::PipeBarrier<PIPE_V>();

            // Pack row t into lrI8Nz [curMTiles, kTiles, 16, 32] (zZ!)
            uint32_t mt = t / 16U;
            uint32_t mi = t % 16U;
            AscendC::DataCopyParams packDc;
            packDc.blockCount = static_cast<uint16_t>(kTiles);
            packDc.blockLen = 1;     // 32B
            packDc.srcStride = 0;
            packDc.dstStride = 15;   // 512B fractal stride
            AscendC::DataCopy(lrI8Nz[mt * kTiles * 512U + mi * 32U], lrI8Row, packDc);
            AscendC::PipeBarrier<PIPE_V>();
        }

        // Move packed A [curMTiles, kTiles, 16, 32] on-chip: UB -> L1 -> L0A
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
        AscendC::DataCopy(aL1, lrI8Nz, curANzBytes);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID4);

        AscendC::LoadData2DParams aLp;
        aLp.startIndex = 0;
        aLp.repeatTimes = static_cast<uint8_t>(curMTiles * kTiles);
        aLp.srcStride = 1;
        aLp.dstGap = 0;
        aLp.ifTranspose = false;
        AscendC::LoadData(aL0, aL1, aLp);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID4);

        // 2. Software-pipelined loop over colGroups and streams:
        //    Issue B1 DMA + Cube Mmad for s+1 BEFORE Vector sigmoid on s!
        for (uint32_t cg = blockIdx; cg < colGroups; cg += blockNum) {
            uint32_t c0 = cg * COL_BLK;

            // Prologue: issue s = 0 B1 + wScale + xn DMA and Mmad!
            {
                uint32_t nTileStart0 = cg * NT;
                uint64_t colAbs0 = c0;
                AscendC::LocalTensor<int8_t> bL1 = inB1Q.AllocTensor<int8_t>();
                AscendC::DataCopyParams bDc;
                bDc.blockCount = static_cast<uint16_t>(kTiles);
                bDc.blockLen = static_cast<uint16_t>(NT * 16U);
                bDc.srcStride = static_cast<uint16_t>((nTilesTotal - NT) * 16U);
                bDc.dstStride = 0;
                AscendC::DataCopy(bL1, wGm[static_cast<uint64_t>(nTileStart0) * 512ULL], bDc);
                inB1Q.EnQue(bL1);

                AscendC::LocalTensor<float> wsL = inWScaleQ.AllocTensor<float>();
                AscendC::DataCopy(wsL, wScaleGm[colAbs0], COL_BLK);
                inWScaleQ.EnQue(wsL);

                AscendC::LocalTensor<half> xnL = inXnQ.AllocTensor<half>();
                AscendC::DataCopyParams xnDc;
                xnDc.blockCount = static_cast<uint16_t>(curM);
                xnDc.blockLen = 8;  // 256B = 128 FP16
                xnDc.srcStride = static_cast<uint16_t>((dim - COL_BLK) / 16U);
                xnDc.dstStride = 0;
                AscendC::DataCopy(xnL, xnGm[static_cast<uint64_t>(mBase) * dim + colAbs0], xnDc);
                inXnQ.EnQue(xnL);

                bL1 = inB1Q.DeQue<int8_t>();
                AscendC::LocalTensor<int8_t> bL0 = inB2Q.AllocTensor<int8_t>();
                AscendC::LoadData2DParams bLp;
                bLp.startIndex = 0;
                bLp.repeatTimes = static_cast<uint8_t>(kTiles * NT);
                bLp.srcStride = 1;
                bLp.dstGap = 0;
                bLp.ifTranspose = false;
                AscendC::LoadData(bL0, bL1, bLp);
                inB1Q.FreeTensor(bL1);
                inB2Q.EnQue(bL0);

                bL0 = inB2Q.DeQue<int8_t>();
                AscendC::LocalTensor<int32_t> cL0 = outCO1Q.AllocTensor<int32_t>();
                AscendC::MmadParams mmParams;
                mmParams.m = static_cast<uint16_t>(curMPad);
                mmParams.n = COL_BLK;
                mmParams.k = static_cast<uint16_t>(lowrank);
                mmParams.cmatrixInitVal = true;
                AscendC::Mmad(cL0, aL0, bL0, mmParams);
                inB2Q.FreeTensor(bL0);
                outCO1Q.EnQue(cL0);
            }

            for (uint32_t s = 0; s < hcCount; ++s) {
                // Move current s result from L0C -> UB
                AscendC::LocalTensor<int32_t> cL0 = outCO1Q.DeQue<int32_t>();
                AscendC::LocalTensor<int32_t> cUb = outCO2Q.AllocTensor<int32_t>();
                AscendC::DataCopyParams dcMat;
                dcMat.blockCount = 1;
                dcMat.blockLen = static_cast<uint16_t>(NT * curMTiles);
                dcMat.srcStride = 0;
                dcMat.dstStride = 0;
                AscendC::DataCopyEnhancedParams enhParams;
                enhParams.blockMode = AscendC::BlockMode::BLOCK_MODE_MATRIX;
                AscendC::DataCopy(cUb, cL0, dcMat, enhParams);
                outCO1Q.FreeTensor(cL0);
                outCO2Q.EnQue(cUb);

                // Immediately kick off s+1 HBM DMA + Cube Mmad BEFORE Vector runs on s!
                if (s + 1U < hcCount) {
                    uint32_t ns = s + 1U;
                    uint32_t nTileStartN = ns * groupNTiles + cg * NT;
                    uint64_t colAbsN = static_cast<uint64_t>(ns) * groupDim + c0;

                    AscendC::LocalTensor<int8_t> bL1 = inB1Q.AllocTensor<int8_t>();
                    AscendC::DataCopyParams bDc;
                    bDc.blockCount = static_cast<uint16_t>(kTiles);
                    bDc.blockLen = static_cast<uint16_t>(NT * 16U);
                    bDc.srcStride = static_cast<uint16_t>((nTilesTotal - NT) * 16U);
                    bDc.dstStride = 0;
                    AscendC::DataCopy(bL1, wGm[static_cast<uint64_t>(nTileStartN) * 512ULL], bDc);
                    inB1Q.EnQue(bL1);

                    AscendC::LocalTensor<float> wsL = inWScaleQ.AllocTensor<float>();
                    AscendC::DataCopy(wsL, wScaleGm[colAbsN], COL_BLK);
                    inWScaleQ.EnQue(wsL);

                    AscendC::LocalTensor<half> xnL = inXnQ.AllocTensor<half>();
                    AscendC::DataCopyParams xnDc;
                    xnDc.blockCount = static_cast<uint16_t>(curM);
                    xnDc.blockLen = 8;  // 256B = 128 FP16
                    xnDc.srcStride = static_cast<uint16_t>((dim - COL_BLK) / 16U);
                    xnDc.dstStride = 0;
                    AscendC::DataCopy(xnL, xnGm[static_cast<uint64_t>(mBase) * dim + colAbsN], xnDc);
                    inXnQ.EnQue(xnL);

                    bL1 = inB1Q.DeQue<int8_t>();
                    AscendC::LocalTensor<int8_t> bL0 = inB2Q.AllocTensor<int8_t>();
                    AscendC::LoadData2DParams bLp;
                    bLp.startIndex = 0;
                    bLp.repeatTimes = static_cast<uint8_t>(kTiles * NT);
                    bLp.srcStride = 1;
                    bLp.dstGap = 0;
                    bLp.ifTranspose = false;
                    AscendC::LoadData(bL0, bL1, bLp);
                    inB1Q.FreeTensor(bL1);
                    inB2Q.EnQue(bL0);

                    bL0 = inB2Q.DeQue<int8_t>();
                    AscendC::LocalTensor<int32_t> cL0Next = outCO1Q.AllocTensor<int32_t>();
                    AscendC::MmadParams mmParams;
                    mmParams.m = static_cast<uint16_t>(curMPad);
                    mmParams.n = COL_BLK;
                    mmParams.k = static_cast<uint16_t>(lowrank);
                    mmParams.cmatrixInitVal = true;
                    AscendC::Mmad(cL0Next, aL0, bL0, mmParams);
                    inB2Q.FreeTensor(bL0);
                    outCO1Q.EnQue(cL0Next);
                }

                // Vector epilogue on s (runs concurrently with s+1 MTE2/MTE1/Cube!)
                cUb = outCO2Q.DeQue<int32_t>();
                AscendC::Cast(cF32, cUb, AscendC::RoundMode::CAST_NONE, NT * curMPad * 16U);
                outCO2Q.FreeTensor(cUb);
                AscendC::PipeBarrier<PIPE_V>();

                // Transpose [8, curMPad, 16] -> gateMat [curM, 128]
                AscendC::DataCopyParams trDc;
                trDc.blockCount = static_cast<uint16_t>(curM);
                trDc.blockLen = 2;     // 64B = 16 floats
                trDc.srcStride = 0;
                trDc.dstStride = 14;   // skip 7 * 64B = 448B -> stride 128 floats
                for (uint32_t nt = 0; nt < NT; ++nt) {
                    AscendC::DataCopy(gateMat[nt * 16U], cF32[nt * curMPad * 16U], trDc);
                }
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::LocalTensor<float> wsL = inWScaleQ.DeQue<float>();
                for (uint32_t t = 0; t < curM; ++t) {
                    AscendC::Muls(gateMat[t * COL_BLK], gateMat[t * COL_BLK], aScaleArr[t], COL_BLK);
                }
                AscendC::PipeBarrier<PIPE_V>();
                for (uint32_t t = 0; t < curM; ++t) {
                    AscendC::Mul(gateMat[t * COL_BLK], gateMat[t * COL_BLK], wsL, COL_BLK);
                }
                inWScaleQ.FreeTensor(wsL);
                AscendC::PipeBarrier<PIPE_V>();

                uint32_t curElems = curM * COL_BLK;
                VectorSigmoidF32(gateMat, gateMat, curElems);

                AscendC::LocalTensor<half> xnL = inXnQ.DeQue<half>();
                AscendC::Cast(xnF32, xnL, AscendC::RoundMode::CAST_NONE, curElems);
                inXnQ.FreeTensor(xnL);
                AscendC::PipeBarrier<PIPE_V>();

                if (s == 0U) {
                    AscendC::Mul(mixAcc, xnF32, gateMat, curElems);
                } else {
                    AscendC::Mul(xnF32, xnF32, gateMat, curElems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(mixAcc, mixAcc, xnF32, curElems);
                }
                AscendC::PipeBarrier<PIPE_V>();
            }

            uint32_t curElems = curM * COL_BLK;
            AscendC::Muls(mixAcc, mixAcc, invHc, curElems);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::LocalTensor<half> outL = outFp16Q.AllocTensor<half>();
            AscendC::Cast(outL, mixAcc, AscendC::RoundMode::CAST_NONE, curElems);
            outFp16Q.EnQue(outL);
            outL = outFp16Q.DeQue<half>();

            AscendC::DataCopyParams outDc;
            outDc.blockCount = static_cast<uint16_t>(curM);
            outDc.blockLen = 8;  // 256B = 128 FP16
            outDc.srcStride = 0;
            outDc.dstStride = static_cast<uint16_t>((groupDim - COL_BLK) / 16U);
            AscendC::DataCopy(outGm[static_cast<uint64_t>(mBase) * groupDim + c0], outL, outDc);
            outFp16Q.FreeTensor(outL);
        }

        if (mBase + mStep < rows) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID5);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID5);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Prefill Fused ND Quant Kernels (eliminates npu_dynamic_quant at T > 32!)
//    - hc_combine_norm_quant_nd_fp16 : combine + RMSNorm + flat ND [T, D] INT8
//                                      + [T_pad8] FP32 per-row scale (8 rows/group,
//                                      norm weights cached once in UB!)
//    - hc_silu_quant_nd_fp16         : silu(x/hcCount) + flat ND [T, 256] INT8
//                                      + [T_pad8] FP32 per-row scale (8 rows/group)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void hc_combine_norm_quant_nd_fp16_kernel(
    __gm__ uint8_t* residualPtr,
    __gm__ uint8_t* blockOutPtr,
    __gm__ uint8_t* injPtr,
    __gm__ uint8_t* weightPtr,
    __gm__ uint8_t* combOutPtr,
    __gm__ uint8_t* normOutPtr,
    __gm__ uint8_t* quantNdPtr,
    __gm__ uint8_t* scaleOutPtr,
    uint32_t rows,
    uint32_t hcCount,
    uint32_t groupDim,
    uint32_t injRowStride,
    float invHc,
    float invDim,
    float eps,
    uint32_t hasCombine,
    uint32_t injMode,
    uint32_t weightShared) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint32_t numGroups = (rows + 7U) / 8U;
    if (blockIdx >= numGroups) {
        return;
    }

    uint32_t dim = hcCount * groupDim;
    uint32_t bytes16 = groupDim * sizeof(half);
    uint32_t bytes32 = groupDim * sizeof(float);
    uint32_t dimBytes16 = dim * sizeof(half);
    uint32_t dimBytes32 = dim * sizeof(float);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inResQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inBlkQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inWQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outCombQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outNormQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQuantQ;

    AscendC::TBuf<AscendC::TPosition::VECCALC> wPlus1Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> normF32AllBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> f32ResBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> f32TmpBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> f32BlkBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> qHalfAllBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sumBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maxBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scalarBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scaleOutBuf;

    pipe.InitBuffer(inResQ, 1, bytes16);
    if (hasCombine) {
        pipe.InitBuffer(inBlkQ, 1, bytes16);
        pipe.InitBuffer(outCombQ, 1, bytes16);
        pipe.InitBuffer(f32BlkBuf, bytes32);
    }
    uint32_t wBytes16 = weightShared ? bytes16 : dimBytes16;
    uint32_t wBytes32 = weightShared ? bytes32 : dimBytes32;
    pipe.InitBuffer(inWQ, 1, wBytes16);
    pipe.InitBuffer(outNormQ, 1, bytes16);
    pipe.InitBuffer(outQuantQ, 1, dim * sizeof(int8_t));
    pipe.InitBuffer(wPlus1Buf, wBytes32);
    pipe.InitBuffer(normF32AllBuf, dimBytes32);
    pipe.InitBuffer(f32ResBuf, bytes32);
    pipe.InitBuffer(f32TmpBuf, bytes32);
    pipe.InitBuffer(qHalfAllBuf, dimBytes16);
    pipe.InitBuffer(workBuf, WORK_FLOATS * sizeof(float));
    pipe.InitBuffer(sumBuf, SCALAR_FLOATS * sizeof(float));
    pipe.InitBuffer(maxBuf, SCALAR_FLOATS * sizeof(float));
    pipe.InitBuffer(scalarBuf, SCALAR_FLOATS * sizeof(float));
    pipe.InitBuffer(scaleOutBuf, SCALAR_FLOATS * sizeof(float));

    uint64_t totalElems = static_cast<uint64_t>(rows) * dim;
    uint64_t wElems = weightShared ? static_cast<uint64_t>(groupDim) : static_cast<uint64_t>(dim);

    AscendC::GlobalTensor<half> resGm;
    AscendC::GlobalTensor<half> blkGm;
    AscendC::GlobalTensor<half> injGm;
    AscendC::GlobalTensor<half> wGm;
    AscendC::GlobalTensor<half> combOutGm;
    AscendC::GlobalTensor<half> normOutGm;
    AscendC::GlobalTensor<int8_t> quantNdGm;
    AscendC::GlobalTensor<float> scaleOutGm;

    resGm.SetGlobalBuffer((__gm__ half*)residualPtr, totalElems);
    if (hasCombine) {
        blkGm.SetGlobalBuffer((__gm__ half*)blockOutPtr, static_cast<uint64_t>(rows) * groupDim);
        combOutGm.SetGlobalBuffer((__gm__ half*)combOutPtr, totalElems);
        if (injMode != 0) {
            injGm.SetGlobalBuffer((__gm__ half*)injPtr, static_cast<uint64_t>(rows) * injRowStride);
        }
    }
    wGm.SetGlobalBuffer((__gm__ half*)weightPtr, wElems);
    normOutGm.SetGlobalBuffer((__gm__ half*)normOutPtr, totalElems);
    quantNdGm.SetGlobalBuffer((__gm__ int8_t*)quantNdPtr, totalElems);
    scaleOutGm.SetGlobalBuffer((__gm__ float*)scaleOutPtr, static_cast<uint64_t>(numGroups) * SCALAR_FLOATS);

    AscendC::LocalTensor<float> wPlus1 = wPlus1Buf.Get<float>();
    AscendC::LocalTensor<float> normF32All = normF32AllBuf.Get<float>();
    AscendC::LocalTensor<float> f32Res = f32ResBuf.Get<float>();
    AscendC::LocalTensor<float> f32Tmp = f32TmpBuf.Get<float>();
    AscendC::LocalTensor<half> qHalfAll = qHalfAllBuf.Get<half>();
    AscendC::LocalTensor<float> workL = workBuf.Get<float>();
    AscendC::LocalTensor<float> sumL = sumBuf.Get<float>();
    AscendC::LocalTensor<float> maxL = maxBuf.Get<float>();
    AscendC::LocalTensor<float> scalarL = scalarBuf.Get<float>();
    AscendC::LocalTensor<float> scaleOutL = scaleOutBuf.Get<float>();

    AscendC::Duplicate<float>(scalarL, 1.0f, SCALAR_FLOATS);
    AscendC::PipeBarrier<PIPE_V>();

    // Load and pre-add 1.0f to norm weights ONCE per core across ALL rows!
    {
        uint32_t wLen = weightShared ? groupDim : dim;
        AscendC::LocalTensor<half> wL = inWQ.AllocTensor<half>();
        AscendC::DataCopy(wL, wGm[0], wLen);
        inWQ.EnQue(wL);
        wL = inWQ.DeQue<half>();
        AscendC::Cast(wPlus1, wL, AscendC::RoundMode::CAST_NONE, wLen);
        inWQ.FreeTensor(wL);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(wPlus1, wPlus1, 1.0f, wLen);
        AscendC::PipeBarrier<PIPE_V>();
    }

    for (uint32_t g = blockIdx; g < numGroups; g += blockNum) {
        uint32_t rowStart = g * 8U;
        uint32_t rowEnd = (rowStart + 8U <= rows) ? (rowStart + 8U) : rows;
        AscendC::Duplicate<float>(scaleOutL, 0.0f, SCALAR_FLOATS);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);

        for (uint32_t row = rowStart; row < rowEnd; ++row) {
            if (hasCombine) {
                AscendC::LocalTensor<half> blkL = inBlkQ.AllocTensor<half>();
                AscendC::DataCopy(blkL, blkGm[static_cast<uint64_t>(row) * groupDim], groupDim);
                inBlkQ.EnQue(blkL);
                blkL = inBlkQ.DeQue<half>();
                AscendC::LocalTensor<float> f32Blk = f32BlkBuf.Get<float>();
                AscendC::Cast(f32Blk, blkL, AscendC::RoundMode::CAST_NONE, groupDim);
                inBlkQ.FreeTensor(blkL);
                AscendC::PipeBarrier<PIPE_V>();
            }

            float rowMax = 0.0f;
            for (uint32_t s = 0; s < hcCount; ++s) {
                uint64_t streamOffset = (static_cast<uint64_t>(row) * hcCount + s) * groupDim;
                AscendC::LocalTensor<half> resL = inResQ.AllocTensor<half>();
                AscendC::DataCopy(resL, resGm[streamOffset], groupDim);
                inResQ.EnQue(resL);

                float scale = 1.0f;
                if (hasCombine && injMode != 0U) {
                    uint64_t injIdx = static_cast<uint64_t>(row) * injRowStride + s;
                    float val = static_cast<float>(injGm.GetValue(injIdx));
                    scale = (injMode == 1U) ? (2.0f * ComputeScalarSigmoidF32(val * invHc, scalarL)) : val;
                }

                resL = inResQ.DeQue<half>();
                AscendC::Cast(f32Res, resL, AscendC::RoundMode::CAST_NONE, groupDim);
                inResQ.FreeTensor(resL);
                AscendC::PipeBarrier<PIPE_V>();

                if (hasCombine) {
                    AscendC::LocalTensor<float> f32Blk = f32BlkBuf.Get<float>();
                    if (injMode == 0U) {
                        AscendC::Add(f32Res, f32Res, f32Blk, groupDim);
                    } else {
                        AscendC::Axpy(f32Res, f32Blk, scale, groupDim);
                    }
                    AscendC::PipeBarrier<PIPE_V>();

                    AscendC::LocalTensor<half> combOutL = outCombQ.AllocTensor<half>();
                    AscendC::Cast(combOutL, f32Res, AscendC::RoundMode::CAST_NONE, groupDim);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(f32Res, combOutL, AscendC::RoundMode::CAST_NONE, groupDim);
                    AscendC::PipeBarrier<PIPE_V>();
                    outCombQ.EnQue(combOutL);
                    combOutL = outCombQ.DeQue<half>();
                    AscendC::DataCopy(combOutGm[streamOffset], combOutL, groupDim);
                    outCombQ.FreeTensor(combOutL);
                }

                AscendC::Mul(f32Tmp, f32Res, f32Res, groupDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceSum<float>(sumL, f32Tmp, workL, groupDim);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

                float meanSq = sumL.GetValue(0) * invDim;
                float invRms = ComputeScalarInvRmsF32(meanSq + eps, scalarL);

                AscendC::LocalTensor<float> dstNorm = normF32All[s * groupDim];
                AscendC::LocalTensor<float> wSlice = weightShared ? wPlus1[0] : wPlus1[s * groupDim];
                AscendC::Muls(dstNorm, f32Res, invRms, groupDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(dstNorm, dstNorm, wSlice, groupDim);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::LocalTensor<half> normOutL = outNormQ.AllocTensor<half>();
                AscendC::Cast(normOutL, dstNorm, AscendC::RoundMode::CAST_NONE, groupDim);
                outNormQ.EnQue(normOutL);
                normOutL = outNormQ.DeQue<half>();
                AscendC::DataCopy(normOutGm[streamOffset], normOutL, groupDim);
                outNormQ.FreeTensor(normOutL);

                AscendC::Abs(f32Tmp, dstNorm, groupDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceMax<float>(maxL, f32Tmp, workL, groupDim, false);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                float sm = maxL.GetValue(0);
                if (sm > rowMax) {
                    rowMax = sm;
                }
            }

            float clampedMax = (rowMax > 1e-8f) ? rowMax : 1e-8f;
            float qScale = clampedMax * (1.0f / 127.0f);
            float invQScale = 127.0f / clampedMax;
            scaleOutL.SetValue(row - rowStart, qScale);

            AscendC::Muls(normF32All, normF32All, invQScale, dim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(normF32All, normF32All, 127.0f, dim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(normF32All, normF32All, -127.0f, dim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(qHalfAll, normF32All, AscendC::RoundMode::CAST_NONE, dim);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::LocalTensor<int8_t> qI8L = outQuantQ.AllocTensor<int8_t>();
            AscendC::Cast(qI8L, qHalfAll, AscendC::RoundMode::CAST_ROUND, dim);
            outQuantQ.EnQue(qI8L);
            qI8L = outQuantQ.DeQue<int8_t>();
            AscendC::DataCopy(quantNdGm[static_cast<uint64_t>(row) * dim], qI8L, dim);
            outQuantQ.FreeTensor(qI8L);
        }

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
        AscendC::DataCopy(scaleOutGm[static_cast<uint64_t>(g) * SCALAR_FLOATS], scaleOutL, SCALAR_FLOATS);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
    }
}

extern "C" __global__ __aicore__ void hc_silu_quant_nd_fp16_kernel(
    __gm__ uint8_t* xPtr,
    __gm__ uint8_t* quantNdPtr,
    __gm__ uint8_t* scaleOutPtr,
    uint32_t rows,
    uint32_t dim,
    uint32_t srcRowStride,
    float invHc) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint32_t numGroups = (rows + 7U) / 8U;
    if (blockIdx >= numGroups) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> xF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sigBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> absBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> halfBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maxBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scaleOutBuf;

    pipe.InitBuffer(inQ, 1, dim * sizeof(half));
    pipe.InitBuffer(outQ, 1, dim * sizeof(int8_t));
    pipe.InitBuffer(xF32Buf, dim * sizeof(float));
    pipe.InitBuffer(sigBuf, dim * sizeof(float));
    pipe.InitBuffer(absBuf, dim * sizeof(float));
    pipe.InitBuffer(halfBuf, dim * sizeof(half));
    pipe.InitBuffer(workBuf, WORK_FLOATS * sizeof(float));
    pipe.InitBuffer(maxBuf, SCALAR_FLOATS * sizeof(float));
    pipe.InitBuffer(scaleOutBuf, SCALAR_FLOATS * sizeof(float));

    AscendC::GlobalTensor<half> xGm;
    AscendC::GlobalTensor<int8_t> qGm;
    AscendC::GlobalTensor<float> scaleGm;
    xGm.SetGlobalBuffer((__gm__ half*)xPtr, static_cast<uint64_t>(rows) * srcRowStride);
    qGm.SetGlobalBuffer((__gm__ int8_t*)quantNdPtr, static_cast<uint64_t>(rows) * dim);
    scaleGm.SetGlobalBuffer((__gm__ float*)scaleOutPtr, static_cast<uint64_t>(numGroups) * SCALAR_FLOATS);

    AscendC::LocalTensor<float> xF32 = xF32Buf.Get<float>();
    AscendC::LocalTensor<float> sigL = sigBuf.Get<float>();
    AscendC::LocalTensor<float> absL = absBuf.Get<float>();
    AscendC::LocalTensor<half> halfL = halfBuf.Get<half>();
    AscendC::LocalTensor<float> workL = workBuf.Get<float>();
    AscendC::LocalTensor<float> maxL = maxBuf.Get<float>();
    AscendC::LocalTensor<float> scaleOutL = scaleOutBuf.Get<float>();

    for (uint32_t g = blockIdx; g < numGroups; g += blockNum) {
        uint32_t rowStart = g * 8U;
        uint32_t rowEnd = (rowStart + 8U <= rows) ? (rowStart + 8U) : rows;
        AscendC::Duplicate<float>(scaleOutL, 0.0f, SCALAR_FLOATS);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);

        for (uint32_t row = rowStart; row < rowEnd; ++row) {
            AscendC::LocalTensor<half> xL = inQ.AllocTensor<half>();
            AscendC::DataCopy(xL, xGm[static_cast<uint64_t>(row) * srcRowStride], dim);
            inQ.EnQue(xL);
            xL = inQ.DeQue<half>();
            AscendC::Cast(xF32, xL, AscendC::RoundMode::CAST_NONE, dim);
            inQ.FreeTensor(xL);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Muls(xF32, xF32, invHc, dim);
            AscendC::PipeBarrier<PIPE_V>();
            VectorSigmoidF32(sigL, xF32, dim);
            AscendC::Mul(xF32, xF32, sigL, dim);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Abs(absL, xF32, dim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceMax<float>(maxL, absL, workL, dim, false);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

            float amax = maxL.GetValue(0);
            float clampedMax = (amax > 1e-8f) ? amax : 1e-8f;
            float qScale = clampedMax * (1.0f / 127.0f);
            float invQScale = 127.0f / clampedMax;
            scaleOutL.SetValue(row - rowStart, qScale);

            AscendC::Muls(xF32, xF32, invQScale, dim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(xF32, xF32, 127.0f, dim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(xF32, xF32, -127.0f, dim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(halfL, xF32, AscendC::RoundMode::CAST_NONE, dim);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::LocalTensor<int8_t> qL = outQ.AllocTensor<int8_t>();
            AscendC::Cast(qL, halfL, AscendC::RoundMode::CAST_ROUND, dim);
            outQ.EnQue(qL);
            qL = outQ.DeQue<int8_t>();
            AscendC::DataCopy(qGm[static_cast<uint64_t>(row) * dim], qL, dim);
            outQ.FreeTensor(qL);
        }

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
        AscendC::DataCopy(scaleGm[static_cast<uint64_t>(g) * SCALAR_FLOATS], scaleOutL, SCALAR_FLOATS);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
    }
}

// ---------------------------------------------------------------------------
// C ABI Host Launch Wrappers for Fused Cube W8A8 & Prefill ND HC Pipeline
// ---------------------------------------------------------------------------
extern "C" int launch_hc_combine_norm_quant_nz_fp16(
    void* stream,
    void* residual,
    void* block_output,
    void* injection,
    void* weight,
    void* comb_out,
    void* norm_out,
    void* quant_nz_out,
    void* scale_out,
    uint32_t rows,
    uint32_t hc_count,
    uint32_t group_dim,
    uint32_t inj_row_stride,
    float eps,
    uint32_t has_combine,
    uint32_t inj_mode,
    uint32_t weight_shared) {
    if (rows == 0 || hc_count == 0 || group_dim == 0) {
        return 0;
    }
    uint32_t totalTasks = rows * hc_count;
    uint32_t blockDim = totalTasks < MAX_310P_CORES ? totalTasks : MAX_310P_CORES;
    float invHc = 1.0f / static_cast<float>(hc_count);
    float invDim = 1.0f / static_cast<float>(group_dim);
    hc_combine_norm_quant_nz_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(residual),
        reinterpret_cast<uint8_t*>(block_output),
        reinterpret_cast<uint8_t*>(injection),
        reinterpret_cast<uint8_t*>(weight),
        reinterpret_cast<uint8_t*>(comb_out),
        reinterpret_cast<uint8_t*>(norm_out),
        reinterpret_cast<uint8_t*>(quant_nz_out),
        reinterpret_cast<uint8_t*>(scale_out),
        rows,
        hc_count,
        group_dim,
        inj_row_stride,
        invHc,
        invDim,
        eps,
        has_combine,
        inj_mode,
        weight_shared);
    return 0;
}

// ---------------------------------------------------------------------------
// 4B. Row-Wise Fused HC Combine + Grouped Gemma RMSNorm + Per-Stream INT8 NZ (#22538)
//     For rows >= 8 (e.g. B=4 MTP rows=16, rows=8..32): loads block_output[row]
//     ONCE per row and preloads norm weight + 1.0f ONCE per core!
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void hc_combine_norm_quant_nz_rowwise_fp16_kernel(
    __gm__ uint8_t* residualPtr,
    __gm__ uint8_t* blockOutPtr,
    __gm__ uint8_t* injPtr,
    __gm__ uint8_t* weightPtr,
    __gm__ uint8_t* combOutPtr,
    __gm__ uint8_t* normOutPtr,
    __gm__ uint8_t* quantNzPtr,
    __gm__ uint8_t* scaleOutPtr,
    uint32_t rows,
    uint32_t hcCount,
    uint32_t groupDim,
    uint32_t injRowStride,
    float invHc,
    float invDim,
    float eps,
    uint32_t hasCombine,
    uint32_t injMode,
    uint32_t weightShared) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    if (blockIdx >= rows) {
        return;
    }

    uint32_t dim = hcCount * groupDim;
    uint32_t bytes16 = groupDim * sizeof(half);
    uint32_t bytes32 = groupDim * sizeof(float);
    uint32_t bytes8 = groupDim * sizeof(int8_t);
    uint32_t wElemsU32 = weightShared ? groupDim : dim;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inResQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inBlkQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inWQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outCombQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outNormQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQuantQ;

    AscendC::TBuf<AscendC::TPosition::VECCALC> f32ResBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> f32BlkBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> f32TmpBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> wPlus1Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> qHalfBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sumBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maxBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scalarBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scaleOutBuf;

    pipe.InitBuffer(inResQ, 1, bytes16);
    if (hasCombine) {
        pipe.InitBuffer(inBlkQ, 1, bytes16);
        pipe.InitBuffer(outCombQ, 1, bytes16);
        pipe.InitBuffer(f32BlkBuf, bytes32);
    }
    pipe.InitBuffer(inWQ, 1, wElemsU32 * sizeof(half));
    pipe.InitBuffer(outNormQ, 1, bytes16);
    pipe.InitBuffer(outQuantQ, 1, bytes8);
    pipe.InitBuffer(f32ResBuf, bytes32);
    pipe.InitBuffer(f32TmpBuf, bytes32);
    pipe.InitBuffer(wPlus1Buf, wElemsU32 * sizeof(float));
    pipe.InitBuffer(qHalfBuf, bytes16);
    pipe.InitBuffer(workBuf, WORK_FLOATS * sizeof(float));
    pipe.InitBuffer(sumBuf, SCALAR_FLOATS * sizeof(float));
    pipe.InitBuffer(maxBuf, SCALAR_FLOATS * sizeof(float));
    pipe.InitBuffer(scalarBuf, SCALAR_FLOATS * sizeof(float));
    pipe.InitBuffer(scaleOutBuf, SCALAR_FLOATS * sizeof(float));

    uint32_t numMTiles = (rows + 15U) / 16U;
    uint32_t kTilesStream = groupDim / 32U;
    uint32_t kTilesTotal = hcCount * kTilesStream;
    uint64_t totalElems = static_cast<uint64_t>(rows) * dim;

    AscendC::GlobalTensor<half> resGm;
    AscendC::GlobalTensor<half> blkGm;
    AscendC::GlobalTensor<half> injGm;
    AscendC::GlobalTensor<half> wGm;
    AscendC::GlobalTensor<half> combOutGm;
    AscendC::GlobalTensor<half> normOutGm;
    AscendC::GlobalTensor<int8_t> quantNzGm;
    AscendC::GlobalTensor<float> scaleOutGm;

    resGm.SetGlobalBuffer((__gm__ half*)residualPtr, totalElems);
    if (hasCombine) {
        blkGm.SetGlobalBuffer((__gm__ half*)blockOutPtr, static_cast<uint64_t>(rows) * groupDim);
        combOutGm.SetGlobalBuffer((__gm__ half*)combOutPtr, totalElems);
        if (injMode != 0) {
            injGm.SetGlobalBuffer((__gm__ half*)injPtr, static_cast<uint64_t>(rows) * injRowStride);
        }
    }
    wGm.SetGlobalBuffer((__gm__ half*)weightPtr, static_cast<uint64_t>(wElemsU32));
    normOutGm.SetGlobalBuffer((__gm__ half*)normOutPtr, totalElems);
    quantNzGm.SetGlobalBuffer((__gm__ int8_t*)quantNzPtr, static_cast<uint64_t>(numMTiles) * kTilesTotal * 512ULL);
    scaleOutGm.SetGlobalBuffer((__gm__ float*)scaleOutPtr, static_cast<uint64_t>(rows) * hcCount * SCALAR_FLOATS);

    AscendC::LocalTensor<float> f32Res = f32ResBuf.Get<float>();
    AscendC::LocalTensor<float> f32Tmp = f32TmpBuf.Get<float>();
    AscendC::LocalTensor<float> wPlus1 = wPlus1Buf.Get<float>();
    AscendC::LocalTensor<half> qHalfL = qHalfBuf.Get<half>();
    AscendC::LocalTensor<float> workL = workBuf.Get<float>();
    AscendC::LocalTensor<float> sumL = sumBuf.Get<float>();
    AscendC::LocalTensor<float> maxL = maxBuf.Get<float>();
    AscendC::LocalTensor<float> scalarL = scalarBuf.Get<float>();
    AscendC::LocalTensor<float> scaleOutL = scaleOutBuf.Get<float>();

    AscendC::Duplicate<float>(scalarL, 1.0f, SCALAR_FLOATS);
    AscendC::Duplicate<float>(scaleOutL, 0.0f, SCALAR_FLOATS);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);

    // Preload (weight + 1.0f) ONCE per core across ALL rows!
    {
        AscendC::LocalTensor<half> wL = inWQ.AllocTensor<half>();
        AscendC::DataCopy(wL, wGm[0], wElemsU32);
        inWQ.EnQue(wL);
        wL = inWQ.DeQue<half>();
        AscendC::Cast(wPlus1, wL, AscendC::RoundMode::CAST_NONE, wElemsU32);
        inWQ.FreeTensor(wL);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(wPlus1, wPlus1, 1.0f, wElemsU32);
        AscendC::PipeBarrier<PIPE_V>();
    }

    for (uint32_t row = blockIdx; row < rows; row += blockNum) {
        if (hasCombine) {
            AscendC::LocalTensor<half> blkL = inBlkQ.AllocTensor<half>();
            AscendC::DataCopy(blkL, blkGm[static_cast<uint64_t>(row) * groupDim], groupDim);
            inBlkQ.EnQue(blkL);
            blkL = inBlkQ.DeQue<half>();
            AscendC::LocalTensor<float> f32Blk = f32BlkBuf.Get<float>();
            AscendC::Cast(f32Blk, blkL, AscendC::RoundMode::CAST_NONE, groupDim);
            inBlkQ.FreeTensor(blkL);
            AscendC::PipeBarrier<PIPE_V>();
        }

        uint32_t mTile = row / 16U;
        uint32_t mIn = row % 16U;
        for (uint32_t stream = 0; stream < hcCount; ++stream) {
            uint64_t task = static_cast<uint64_t>(row) * hcCount + stream;
            uint64_t streamOffset = task * groupDim;

            AscendC::LocalTensor<half> resL = inResQ.AllocTensor<half>();
            AscendC::DataCopy(resL, resGm[streamOffset], groupDim);
            inResQ.EnQue(resL);

            float scale = 1.0f;
            if (hasCombine && injMode != 0) {
                uint64_t injIdx = static_cast<uint64_t>(row) * injRowStride + stream;
                float val = static_cast<float>(injGm.GetValue(injIdx));
                scale = (injMode == 1) ? (2.0f * ComputeScalarSigmoidF32(val * invHc, scalarL)) : val;
            }

            resL = inResQ.DeQue<half>();
            AscendC::Cast(f32Res, resL, AscendC::RoundMode::CAST_NONE, groupDim);
            inResQ.FreeTensor(resL);
            AscendC::PipeBarrier<PIPE_V>();

            if (hasCombine) {
                AscendC::LocalTensor<float> f32Blk = f32BlkBuf.Get<float>();
                if (injMode == 0) {
                    AscendC::Add(f32Res, f32Res, f32Blk, groupDim);
                } else {
                    AscendC::Axpy(f32Res, f32Blk, scale, groupDim);
                }
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::LocalTensor<half> combOutL = outCombQ.AllocTensor<half>();
                AscendC::Cast(combOutL, f32Res, AscendC::RoundMode::CAST_NONE, groupDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(f32Res, combOutL, AscendC::RoundMode::CAST_NONE, groupDim);
                AscendC::PipeBarrier<PIPE_V>();
                outCombQ.EnQue(combOutL);
                combOutL = outCombQ.DeQue<half>();
                AscendC::DataCopy(combOutGm[streamOffset], combOutL, groupDim);
                outCombQ.FreeTensor(combOutL);
            }

            AscendC::Mul(f32Tmp, f32Res, f32Res, groupDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceSum<float>(sumL, f32Tmp, workL, groupDim);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

            float meanSq = sumL.GetValue(0) * invDim;
            float invRms = ComputeScalarInvRmsF32(meanSq + eps, scalarL);

            AscendC::LocalTensor<float> wSlice = weightShared ? wPlus1[0] : wPlus1[stream * groupDim];
            AscendC::Muls(f32Res, f32Res, invRms, groupDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(f32Res, f32Res, wSlice, groupDim);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::LocalTensor<half> normOutL = outNormQ.AllocTensor<half>();
            AscendC::Cast(normOutL, f32Res, AscendC::RoundMode::CAST_NONE, groupDim);
            outNormQ.EnQue(normOutL);
            normOutL = outNormQ.DeQue<half>();
            AscendC::DataCopy(normOutGm[streamOffset], normOutL, groupDim);
            outNormQ.FreeTensor(normOutL);

            AscendC::Abs(f32Tmp, f32Res, groupDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceMax<float>(maxL, f32Tmp, workL, groupDim, false);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);

            float amax = maxL.GetValue(0);
            float clampedMax = (amax > 1e-8f) ? amax : 1e-8f;
            float qScale = clampedMax * (1.0f / 127.0f);
            float invQScale = 127.0f / clampedMax;

            scaleOutL.SetValue(0, qScale);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
            AscendC::DataCopy(scaleOutGm[task * SCALAR_FLOATS], scaleOutL, SCALAR_FLOATS);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);

            AscendC::Muls(f32Res, f32Res, invQScale, groupDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(f32Res, f32Res, 127.0f, groupDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(f32Res, f32Res, -127.0f, groupDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(qHalfL, f32Res, AscendC::RoundMode::CAST_NONE, groupDim);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::LocalTensor<int8_t> qI8L = outQuantQ.AllocTensor<int8_t>();
            AscendC::Cast(qI8L, qHalfL, AscendC::RoundMode::CAST_ROUND, groupDim);
            outQuantQ.EnQue(qI8L);
            qI8L = outQuantQ.DeQue<int8_t>();

            uint64_t kTileStart = static_cast<uint64_t>(stream) * kTilesStream;
            uint64_t dstOff =
                (static_cast<uint64_t>(mTile) * kTilesTotal + kTileStart) * 512ULL +
                static_cast<uint64_t>(mIn) * 32ULL;
            AscendC::DataCopyParams nzDc;
            nzDc.blockCount = static_cast<uint16_t>(kTilesStream);
            nzDc.blockLen = 1;
            nzDc.srcStride = 0;
            nzDc.dstStride = 15;
            AscendC::DataCopy(quantNzGm[dstOff], qI8L, nzDc);
            outQuantQ.FreeTensor(qI8L);
        }
    }
}

extern "C" int launch_hc_combine_norm_quant_nz_rowwise_fp16(
    void* stream,
    void* residual,
    void* block_output,
    void* injection,
    void* weight,
    void* comb_out,
    void* norm_out,
    void* quant_nz_out,
    void* scale_out,
    uint32_t rows,
    uint32_t hc_count,
    uint32_t group_dim,
    uint32_t inj_row_stride,
    float eps,
    uint32_t has_combine,
    uint32_t inj_mode,
    uint32_t weight_shared) {
    if (rows == 0 || hc_count == 0 || group_dim == 0) {
        return 0;
    }
    if (hc_count * group_dim > 16384U) {
        return launch_hc_combine_norm_quant_nz_fp16(
            stream, residual, block_output, injection, weight, comb_out, norm_out, quant_nz_out, scale_out,
            rows, hc_count, group_dim, inj_row_stride, eps, has_combine, inj_mode, weight_shared);
    }
    uint32_t blockDim = rows < MAX_310P_CORES ? rows : MAX_310P_CORES;
    float invHc = 1.0f / static_cast<float>(hc_count);
    float invDim = 1.0f / static_cast<float>(group_dim);
    hc_combine_norm_quant_nz_rowwise_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(residual),
        reinterpret_cast<uint8_t*>(block_output),
        reinterpret_cast<uint8_t*>(injection),
        reinterpret_cast<uint8_t*>(weight),
        reinterpret_cast<uint8_t*>(comb_out),
        reinterpret_cast<uint8_t*>(norm_out),
        reinterpret_cast<uint8_t*>(quant_nz_out),
        reinterpret_cast<uint8_t*>(scale_out),
        rows,
        hc_count,
        group_dim,
        inj_row_stride,
        invHc,
        invDim,
        eps,
        has_combine,
        inj_mode,
        weight_shared);
    return 0;
}

extern "C" int launch_hc_down_silu_w8a8_cube(
    void* stream,
    void* a_nz,
    void* a_scale,
    void* w_nz,
    void* w_scale,
    void* lowrank_silu_out,
    void* inj_out,
    uint32_t rows,
    uint32_t hc_count,
    uint32_t group_dim,
    uint32_t lowrank,
    uint32_t n_tiles_total,
    uint32_t use_combine) {
    if (rows == 0 || hc_count == 0 || group_dim == 0 || lowrank == 0) {
        return 0;
    }
    uint32_t numChunks = lowrank / 32U;
    uint32_t blockDim = numChunks < MAX_310P_CORES ? numChunks : MAX_310P_CORES;
    float invHc = 1.0f / static_cast<float>(hc_count);
    hc_down_silu_w8a8_cube_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(a_nz),
        reinterpret_cast<uint8_t*>(a_scale),
        reinterpret_cast<uint8_t*>(w_nz),
        reinterpret_cast<uint8_t*>(w_scale),
        reinterpret_cast<uint8_t*>(lowrank_silu_out),
        reinterpret_cast<uint8_t*>(inj_out),
        rows,
        hc_count,
        group_dim,
        lowrank,
        n_tiles_total,
        use_combine,
        invHc);
    return 0;
}

extern "C" int launch_hc_up_gate_mix_w8a8_cube(
    void* stream,
    void* lowrank_silu,
    void* xn,
    void* w_up_nz,
    void* w_up_scale,
    void* out,
    uint32_t rows,
    uint32_t hc_count,
    uint32_t group_dim,
    uint32_t lowrank) {
    if (rows == 0 || hc_count == 0 || group_dim == 0 || lowrank == 0) {
        return 0;
    }
    uint32_t colGroups = group_dim / 128U;
    uint32_t blockDim = colGroups < MAX_310P_CORES ? colGroups : MAX_310P_CORES;
    float invHc = 1.0f / static_cast<float>(hc_count);
    hc_up_gate_mix_w8a8_cube_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(lowrank_silu),
        reinterpret_cast<uint8_t*>(xn),
        reinterpret_cast<uint8_t*>(w_up_nz),
        reinterpret_cast<uint8_t*>(w_up_scale),
        reinterpret_cast<uint8_t*>(out),
        rows,
        hc_count,
        group_dim,
        lowrank,
        invHc);
    return 0;
}

extern "C" int launch_hc_combine_norm_quant_nd_fp16(
    void* stream,
    void* residual,
    void* block_output,
    void* injection,
    void* weight,
    void* comb_out,
    void* norm_out,
    void* quant_nd_out,
    void* scale_out,
    uint32_t rows,
    uint32_t hc_count,
    uint32_t group_dim,
    uint32_t inj_row_stride,
    float eps,
    uint32_t has_combine,
    uint32_t inj_mode,
    uint32_t weight_shared) {
    if (rows == 0 || hc_count == 0 || group_dim == 0) {
        return 0;
    }
    uint32_t numGroups = (rows + 7U) / 8U;
    uint32_t blockDim = numGroups < MAX_310P_CORES ? numGroups : MAX_310P_CORES;
    float invHc = 1.0f / static_cast<float>(hc_count);
    float invDim = 1.0f / static_cast<float>(group_dim);
    hc_combine_norm_quant_nd_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(residual),
        reinterpret_cast<uint8_t*>(block_output),
        reinterpret_cast<uint8_t*>(injection),
        reinterpret_cast<uint8_t*>(weight),
        reinterpret_cast<uint8_t*>(comb_out),
        reinterpret_cast<uint8_t*>(norm_out),
        reinterpret_cast<uint8_t*>(quant_nd_out),
        reinterpret_cast<uint8_t*>(scale_out),
        rows,
        hc_count,
        group_dim,
        inj_row_stride,
        invHc,
        invDim,
        eps,
        has_combine,
        inj_mode,
        weight_shared);
    return 0;
}

extern "C" int launch_hc_silu_quant_nd_fp16(
    void* stream,
    void* x,
    void* quant_nd_out,
    void* scale_out,
    uint32_t rows,
    uint32_t dim,
    uint32_t src_row_stride,
    uint32_t hc_count) {
    if (rows == 0 || dim == 0 || hc_count == 0) {
        return 0;
    }
    uint32_t numGroups = (rows + 7U) / 8U;
    uint32_t blockDim = numGroups < MAX_310P_CORES ? numGroups : MAX_310P_CORES;
    float invHc = 1.0f / static_cast<float>(hc_count);
    hc_silu_quant_nd_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x),
        reinterpret_cast<uint8_t*>(quant_nd_out),
        reinterpret_cast<uint8_t*>(scale_out),
        rows,
        dim,
        src_row_stride,
        invHc);
    return 0;
}
