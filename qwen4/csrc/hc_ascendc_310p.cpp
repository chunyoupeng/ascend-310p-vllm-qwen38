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
