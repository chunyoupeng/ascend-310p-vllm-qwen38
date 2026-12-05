// SPDX-License-Identifier: Apache-2.0
// Native Ascend C (dav-m200 / Atlas 300I Pro 310P3) UB-resident fused kernels
// for Qwen4-35B-A3B Prefill Acceleration:
//   1. gdn_prefill_wy_prep_fp16      : burst-tiled 8-core fused L2Norm + pad + transpose +
//                                      head-expand + cumsum(g) + k_beta/v_beta/k_beta_exp_g
//   2. gdn_solve_tril_diag16_fp16    : 8-core vectorized 4096-elem lower decay + 4x 16x16
//                                      diagonal exact FP32 tril solve (feeds 16->32->64 Cube merge)
//   3. qsa_prefill_reduce_topk_fp16  : 8-core vectorized ReLU+head-sum + RpSort16/MrgSort4 Top-512
//                                      + residual tail packing (zero scalar GM reads when allBlkValid=1)
//   4. qsa_sparse_mask_310p          : 8-core exact additive FP32 sparse attention mask builder
//                                      supporting direct striped [tokStart, tokStart+kvLen) up to 16K+

#include "kernel_operator.h"

namespace {

constexpr uint32_t MAX_310P_CORES = 8;
constexpr uint32_t SCALAR_FLOATS = 8;   // 32B aligned
constexpr uint32_t WORK_FLOATS = 256;

// GDN chunk constants
constexpr uint32_t GDN_CHUNK_SIZE = 64;
constexpr uint32_t GDN_CHUNK_ELEMS = GDN_CHUNK_SIZE * GDN_CHUNK_SIZE;  // 4096
constexpr uint32_t GDN_DIAG_BLK = 16;
constexpr uint32_t GDN_DIAG_ELEMS = GDN_DIAG_BLK * GDN_DIAG_BLK;       // 256
constexpr uint32_t GDN_MAX_HEAD_DIM = 128;                             // burst-tiled 16 KB UB

// QSA prefill indexer Top-512 constants (RpSort16 + MrgSort4)
constexpr uint32_t IDX_BLOCK_TOPK = 512;
constexpr uint32_t IDX_PROP_STRIDE = 8;
constexpr uint32_t IDX_TILE_M = 512;
constexpr float IDX_NEG_INF = -1.0e30f;

// QSA sparse attention mask constants
constexpr uint32_t QSA_COMPRESS_RATIO = 4;
constexpr uint32_t QSA_MAX_MASK_KV = 6144;
constexpr float QSA_MASK_NEG_INF = -1.0e9f;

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

// Sort 512 (score, float-encoded-idx) pairs descending using hardware RpSort16 + MrgSort4.
// Writes final sorted 512 proposals directly into propDst with ZERO trailing DataCopy.
__aicore__ inline void Sort512ProposalsF32(
    AscendC::LocalTensor<float>& propDst,
    AscendC::LocalTensor<float>& propScratch,
    AscendC::LocalTensor<float>& scores512,
    AscendC::LocalTensor<float>& idxF32) {
    AscendC::ProposalConcat(propDst, scores512, 32, 4);
    AscendC::ProposalConcat(propDst, idxF32, 32, 5);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::RpSort16(propScratch, propDst, 32);
    AscendC::PipeBarrier<PIPE_V>();

    {
        AscendC::MrgSortSrcList<float> sList(
            propScratch[0], propScratch[16 * IDX_PROP_STRIDE],
            propScratch[32 * IDX_PROP_STRIDE], propScratch[48 * IDX_PROP_STRIDE]);
        uint16_t lens[4] = {16, 16, 16, 16};
        AscendC::MrgSort4(propDst, sList, AscendC::MrgSort4Info(lens, false, 0b1111, 8));
        AscendC::PipeBarrier<PIPE_V>();
    }
    {
        AscendC::MrgSortSrcList<float> sList(
            propDst[0], propDst[64 * IDX_PROP_STRIDE],
            propDst[128 * IDX_PROP_STRIDE], propDst[192 * IDX_PROP_STRIDE]);
        uint16_t lens[4] = {64, 64, 64, 64};
        AscendC::MrgSort4(propScratch, sList, AscendC::MrgSort4Info(lens, false, 0b1111, 2));
        AscendC::PipeBarrier<PIPE_V>();
    }
    {
        AscendC::MrgSortSrcList<float> sList(
            propScratch[0], propScratch[256 * IDX_PROP_STRIDE], propScratch[0], propScratch[0]);
        uint16_t lens[4] = {256, 256, 0, 0};
        AscendC::MrgSort4(propDst, sList, AscendC::MrgSort4Info(lens, false, 0b0011, 1));
        AscendC::PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline uint32_t Popcount32(uint32_t x) {
    x = x - ((x >> 1) & 0x55555555U);
    x = (x & 0x33333333U) + ((x >> 2) & 0x33333333U);
    return (((x + (x >> 4)) & 0x0F0F0F0FU) * 0x01010101U) >> 24;
}

__aicore__ inline uint32_t Ctz32(uint32_t x) {
    return static_cast<uint32_t>(__builtin_ctz(x));
}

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

// Cacheline-safe multi-core packed indexer row write.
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
    uint32_t padBefore = static_cast<uint32_t>(rowBase - clStart);
    uint32_t packedCopyLen = 536;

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
        if (alignedEnd < clEnd) {
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint64_t p = alignedEnd; p < clEnd; ++p) {
                outGm.SetValue(p, -1);
            }
            AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(outGm[alignedEnd]);
        }
    } else {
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

}  // namespace

// ===========================================================================
// 1. Burst-Tiled GDN Prefill WY Prep (30 layers/prefill)
//    Issues ONE 16 KB contiguous MTE3 DataCopy per output tensor per 64-token
//    chunk (64x fewer MTE3 DMAs than per-token writes!) and loads g/beta in
//    chunk bursts (zero uncached scalar GM reads!).
// ===========================================================================
extern "C" __global__ __aicore__ void gdn_prefill_wy_prep_fp16_kernel(
    __gm__ uint8_t* qInPtr,
    __gm__ uint8_t* kInPtr,
    __gm__ uint8_t* vInPtr,
    __gm__ uint8_t* gInPtr,
    __gm__ uint8_t* betaInPtr,
    __gm__ uint8_t* chunkMapPtr,
    __gm__ uint8_t* qKernelPtr,
    __gm__ uint8_t* kKernelPtr,
    __gm__ uint8_t* kExpPtr,
    __gm__ uint8_t* kBetaPtr,
    __gm__ uint8_t* vBetaPtr,
    __gm__ uint8_t* kBetaExpGPtr,
    __gm__ uint8_t* gKernelPtr,
    uint32_t totalTokens,
    uint32_t numChunks,
    uint32_t numKHeads,
    uint32_t numVHeads,
    uint32_t headDim,
    uint32_t doL2Norm,
    uint32_t betaIsFp32,
    float eps) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint32_t totalTasks = numVHeads * numChunks;
    if (blockIdx >= totalTasks) return;

    uint32_t groupSize = numVHeads / numKHeads;
    uint32_t tPad = numChunks * GDN_CHUNK_SIZE;
    uint32_t chunkElems = GDN_CHUNK_SIZE * headDim;  // 8192 halfs = 16 KB for D=128

    AscendC::GlobalTensor<half> qInGm;
    AscendC::GlobalTensor<half> kInGm;
    AscendC::GlobalTensor<half> vInGm;
    AscendC::GlobalTensor<float> gInGm;
    AscendC::GlobalTensor<half> betaHalfGm;
    AscendC::GlobalTensor<float> betaF32Gm;
    AscendC::GlobalTensor<int32_t> chunkMapGm;

    AscendC::GlobalTensor<half> qKernelGm;
    AscendC::GlobalTensor<half> kKernelGm;
    AscendC::GlobalTensor<half> kExpGm;
    AscendC::GlobalTensor<half> kBetaGm;
    AscendC::GlobalTensor<half> vBetaGm;
    AscendC::GlobalTensor<half> kBetaExpGGm;
    AscendC::GlobalTensor<float> gKernelGm;

    qInGm.SetGlobalBuffer((__gm__ half*)qInPtr, static_cast<uint64_t>(totalTokens) * numKHeads * headDim);
    kInGm.SetGlobalBuffer((__gm__ half*)kInPtr, static_cast<uint64_t>(totalTokens) * numKHeads * headDim);
    vInGm.SetGlobalBuffer((__gm__ half*)vInPtr, static_cast<uint64_t>(totalTokens) * numVHeads * headDim);
    gInGm.SetGlobalBuffer((__gm__ float*)gInPtr, static_cast<uint64_t>(totalTokens) * numVHeads);
    if (betaIsFp32) {
        betaF32Gm.SetGlobalBuffer((__gm__ float*)betaInPtr, static_cast<uint64_t>(totalTokens) * numVHeads);
    } else {
        betaHalfGm.SetGlobalBuffer((__gm__ half*)betaInPtr, static_cast<uint64_t>(totalTokens) * numVHeads);
    }
    chunkMapGm.SetGlobalBuffer((__gm__ int32_t*)chunkMapPtr, static_cast<uint64_t>(numChunks) * 2);

    qKernelGm.SetGlobalBuffer((__gm__ half*)qKernelPtr, static_cast<uint64_t>(numKHeads) * tPad * headDim);
    kKernelGm.SetGlobalBuffer((__gm__ half*)kKernelPtr, static_cast<uint64_t>(numKHeads) * tPad * headDim);
    kExpGm.SetGlobalBuffer((__gm__ half*)kExpPtr, static_cast<uint64_t>(totalTasks) * chunkElems);
    kBetaGm.SetGlobalBuffer((__gm__ half*)kBetaPtr, static_cast<uint64_t>(totalTasks) * chunkElems);
    vBetaGm.SetGlobalBuffer((__gm__ half*)vBetaPtr, static_cast<uint64_t>(totalTasks) * chunkElems);
    kBetaExpGGm.SetGlobalBuffer((__gm__ half*)kBetaExpGPtr, static_cast<uint64_t>(totalTasks) * chunkElems);
    gKernelGm.SetGlobalBuffer((__gm__ float*)gKernelPtr, static_cast<uint64_t>(numVHeads) * tPad);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inChunkQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outChunkQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outGQ;

    AscendC::TBuf<AscendC::TPosition::VECCALC> f32ChunkBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> f32WorkBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> f32ScaleBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gBurstBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> betaBurstBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> invNormBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gCumBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> betaHalfBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> betaF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> expGBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> betaExpGBuf;

    // Total UB for D=128: 16KB*4 + 32KB*3 + 8KB + 4KB + ~5KB = ~177 KB << 248 KB!
    constexpr uint32_t WY_MAX_GB_BURST = GDN_CHUNK_SIZE * 16U;  // up to 16 v-heads per token
    pipe.InitBuffer(inChunkQ, 2, chunkElems * sizeof(half));
    pipe.InitBuffer(outChunkQ, 2, chunkElems * sizeof(half));
    pipe.InitBuffer(outGQ, 2, GDN_CHUNK_SIZE * sizeof(float));

    pipe.InitBuffer(f32ChunkBuf, chunkElems * sizeof(float));
    pipe.InitBuffer(f32WorkBuf, chunkElems * sizeof(float));
    pipe.InitBuffer(f32ScaleBuf, chunkElems * sizeof(float));
    pipe.InitBuffer(gBurstBuf, WY_MAX_GB_BURST * sizeof(float));
    pipe.InitBuffer(betaBurstBuf, WY_MAX_GB_BURST * sizeof(float));
    pipe.InitBuffer(workBuf, GDN_CHUNK_SIZE * 16U * sizeof(float));   // 16 floats per row for disjoint ReduceSum
    pipe.InitBuffer(invNormBuf, GDN_CHUNK_SIZE * 8U * sizeof(float)); // 8 floats (32B) stride per row
    pipe.InitBuffer(gCumBuf, GDN_CHUNK_SIZE * sizeof(float));
    pipe.InitBuffer(betaHalfBuf, GDN_CHUNK_SIZE * sizeof(half));
    pipe.InitBuffer(betaF32Buf, GDN_CHUNK_SIZE * sizeof(float));
    pipe.InitBuffer(expGBuf, GDN_CHUNK_SIZE * sizeof(float));
    pipe.InitBuffer(betaExpGBuf, GDN_CHUNK_SIZE * sizeof(float));

    AscendC::LocalTensor<float> f32Chunk = f32ChunkBuf.Get<float>();
    AscendC::LocalTensor<float> f32Work = f32WorkBuf.Get<float>();
    AscendC::LocalTensor<float> f32Scale = f32ScaleBuf.Get<float>();
    AscendC::LocalTensor<float> gBurstL = gBurstBuf.Get<float>();
    AscendC::LocalTensor<float> betaBurstF32 = betaBurstBuf.Get<float>();
    AscendC::LocalTensor<half> betaBurstF16 = betaBurstBuf.Get<half>();
    AscendC::LocalTensor<float> workL = workBuf.Get<float>();
    AscendC::LocalTensor<float> invNormL = invNormBuf.Get<float>();
    AscendC::LocalTensor<float> gCumL = gCumBuf.Get<float>();
    AscendC::LocalTensor<half> betaHalfL = betaHalfBuf.Get<half>();
    AscendC::LocalTensor<float> betaF32L = betaF32Buf.Get<float>();
    AscendC::LocalTensor<float> expGL = expGBuf.Get<float>();
    AscendC::LocalTensor<float> betaExpGL = betaExpGBuf.Get<float>();

    float betaArr[GDN_CHUNK_SIZE];
    float betaExpGArr[GDN_CHUNK_SIZE];
    const bool fastVec128 = (headDim == 128U);

    uint16_t kBlockLen = static_cast<uint16_t>((headDim * sizeof(half)) / 32);
    uint16_t kSrcStride = static_cast<uint16_t>(((numKHeads - 1) * headDim * sizeof(half)) / 32);
    uint16_t vSrcStride = static_cast<uint16_t>(((numVHeads - 1) * headDim * sizeof(half)) / 32);
    uint64_t totalGbElems = static_cast<uint64_t>(totalTokens) * numVHeads;

    for (uint32_t task = blockIdx; task < totalTasks; task += blockNum) {
        uint32_t hv = task / numChunks;
        uint32_t c = task % numChunks;
        uint32_t hk = hv / groupSize;
        bool isFirstInGroup = ((hv % groupSize) == 0);

        int32_t srcStartI = chunkMapGm.GetValue(static_cast<uint64_t>(c) * 2);
        int32_t validLenI = chunkMapGm.GetValue(static_cast<uint64_t>(c) * 2 + 1);
        uint32_t srcStart = srcStartI > 0 ? static_cast<uint32_t>(srcStartI) : 0U;
        uint32_t validLen = validLenI > 0 ? static_cast<uint32_t>(validLenI) : 0U;
        if (validLen > GDN_CHUNK_SIZE) validLen = GDN_CHUNK_SIZE;

        // 1. Burst-load g & beta for all validLen tokens (zero uncached scalar GM reads when aligned!)
        uint64_t gbBase = static_cast<uint64_t>(srcStart) * numVHeads;
        uint32_t gbElems = validLen * numVHeads;
        bool burstG = (validLen > 0 && numVHeads <= 16U && (gbBase % 8U) == 0U &&
                       ((gbElems + 7U) / 8U) * 8U <= WY_MAX_GB_BURST &&
                       gbBase + ((gbElems + 7U) / 8U) * 8U <= totalGbElems);
        bool burstB = (validLen > 0 && numVHeads <= 16U &&
                       (betaIsFp32 ? ((gbBase % 8U) == 0U && ((gbElems + 7U) / 8U) * 8U <= WY_MAX_GB_BURST &&
                                      gbBase + ((gbElems + 7U) / 8U) * 8U <= totalGbElems)
                                   : ((gbBase % 16U) == 0U && ((gbElems + 15U) / 16U) * 16U <= WY_MAX_GB_BURST * 2U &&
                                      gbBase + ((gbElems + 15U) / 16U) * 16U <= totalGbElems)));
        if (burstG) {
            AscendC::DataCopy(gBurstL, gInGm[gbBase], ((gbElems + 7U) / 8U) * 8U);
        }
        if (burstB) {
            if (betaIsFp32) {
                AscendC::DataCopy(betaBurstF32, betaF32Gm[gbBase], ((gbElems + 7U) / 8U) * 8U);
            } else {
                AscendC::DataCopy(betaBurstF16, betaHalfGm[gbBase], ((gbElems + 15U) / 16U) * 16U);
            }
        }
        if (burstG || burstB) {
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        }

        float runningG = 0.0f;
        for (uint32_t t = 0; t < GDN_CHUNK_SIZE; ++t) {
            if (t < validLen) {
                uint32_t locIdx = t * numVHeads + hv;
                uint64_t gbIdx = gbBase + locIdx;
                runningG += burstG ? gBurstL.GetValue(locIdx) : gInGm.GetValue(gbIdx);
                if (betaIsFp32) {
                    betaF32L.SetValue(t, burstB ? betaBurstF32.GetValue(locIdx) : betaF32Gm.GetValue(gbIdx));
                } else {
                    betaHalfL.SetValue(t, burstB ? betaBurstF16.GetValue(locIdx) : betaHalfGm.GetValue(gbIdx));
                }
            } else {
                if (betaIsFp32) {
                    betaF32L.SetValue(t, 0.0f);
                } else {
                    betaHalfL.SetValue(t, static_cast<half>(0.0f));
                }
            }
            gCumL.SetValue(t, runningG);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

        if (!betaIsFp32) {
            AscendC::Cast(betaF32L, betaHalfL, AscendC::RoundMode::CAST_NONE, GDN_CHUNK_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
        }

        AscendC::LocalTensor<float> gOutL = outGQ.AllocTensor<float>();
        AscendC::DataCopy(gOutL, gCumL, GDN_CHUNK_SIZE);
        outGQ.EnQue(gOutL);
        gOutL = outGQ.DeQue<float>();
        AscendC::DataCopy(gKernelGm[(static_cast<uint64_t>(hv) * numChunks + c) * GDN_CHUNK_SIZE], gOutL, GDN_CHUNK_SIZE);
        outGQ.FreeTensor(gOutL);

        AscendC::Mins(expGL, gCumL, 20.0f, GDN_CHUNK_SIZE);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(expGL, expGL, GDN_CHUNK_SIZE);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(betaExpGL, betaF32L, expGL, GDN_CHUNK_SIZE);
        if (!fastVec128) {
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            for (uint32_t t = 0; t < GDN_CHUNK_SIZE; ++t) {
                betaArr[t] = betaF32L.GetValue(t);
                betaExpGArr[t] = betaExpGL.GetValue(t);
            }
        } else {
            AscendC::PipeBarrier<PIPE_V>();
        }

        uint64_t dstTaskBase = static_cast<uint64_t>(task) * chunkElems;
        uint64_t dstHkBase = (static_cast<uint64_t>(hk) * numChunks + c) * chunkElems;
        uint64_t srcKBase = (static_cast<uint64_t>(srcStart) * numKHeads + hk) * headDim;
        uint64_t srcVBase = (static_cast<uint64_t>(srcStart) * numVHeads + hv) * headDim;

        // 2. K: ONE strided MTE2 burst -> full-vector L2Norm (ZERO 64-iter loops, ZERO V_S stalls!) -> 3x 16 KB MTE3 bursts!
        if (validLen > 0) {
            AscendC::LocalTensor<half> inL = inChunkQ.AllocTensor<half>();
            AscendC::DataCopyParams cpK(static_cast<uint16_t>(validLen), kBlockLen, kSrcStride, 0);
            AscendC::DataCopy(inL, kInGm[srcKBase], cpK);
            inChunkQ.EnQue(inL);
            // Prefetch V right into double-buffered inChunkQ[1] while Vector processes K!
            AscendC::LocalTensor<half> inVPrefetch = inChunkQ.AllocTensor<half>();
            AscendC::DataCopyParams cpV(static_cast<uint16_t>(validLen), kBlockLen, vSrcStride, 0);
            AscendC::DataCopy(inVPrefetch, vInGm[srcVBase], cpV);
            inChunkQ.EnQue(inVPrefetch);

            inL = inChunkQ.DeQue<half>();
            AscendC::Cast(f32Chunk, inL, AscendC::RoundMode::CAST_NONE, validLen * headDim);
            inChunkQ.FreeTensor(inL);
            AscendC::PipeBarrier<PIPE_V>();

            if (doL2Norm) {
                AscendC::Mul(f32Work, f32Chunk, f32Chunk, validLen * headDim);
                AscendC::PipeBarrier<PIPE_V>();
                if (fastVec128) {
                    // 3-op batch L2Norm across all validLen rows: [v, 128] -> [v, 64] -> [v, 8] -> [v]
                    AscendC::Add(f32Scale, f32Work[0], f32Work[64], 64, static_cast<uint8_t>(validLen),
                                 AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::BlockReduceSum<float>(f32Work, f32Scale, static_cast<uint8_t>(validLen), 64, 1, 1, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                    uint8_t r2 = static_cast<uint8_t>((validLen + 7U) / 8U);
                    AscendC::BlockReduceSum<float>(invNormL, f32Work, r2, 64, 1, 1, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Adds(invNormL, invNormL, eps, GDN_CHUNK_SIZE);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Rsqrt(invNormL, invNormL, GDN_CHUNK_SIZE);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t b = 0; b < 16U; ++b) {
                        AscendC::Brcb(f32Scale[b * 8U], invNormL, 8, AscendC::BrcbRepeatParams(16, 128));
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(f32Chunk, f32Chunk, f32Scale, validLen * headDim);
                    AscendC::PipeBarrier<PIPE_V>();
                } else {
                    for (uint32_t t = 0; t < validLen; ++t) {
                        AscendC::ReduceSum<float>(invNormL[t * 8U], f32Work[t * headDim], workL[t * 16U], headDim);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Adds(invNormL, invNormL, eps, validLen * 8U);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Rsqrt(invNormL, invNormL, validLen * 8U);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                    for (uint32_t t = 0; t < validLen; ++t) {
                        float invN = invNormL.GetValue(t * 8U);
                        AscendC::Muls(f32Chunk[t * headDim], f32Chunk[t * headDim], invN, headDim);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }
            if (validLen < GDN_CHUNK_SIZE) {
                AscendC::Duplicate<float>(f32Chunk[validLen * headDim], 0.0f, (GDN_CHUNK_SIZE - validLen) * headDim);
                AscendC::PipeBarrier<PIPE_V>();
            }
        } else {
            AscendC::Duplicate<float>(f32Chunk, 0.0f, chunkElems);
            AscendC::PipeBarrier<PIPE_V>();
        }

        // Write kExp (+ kKernel if first in group): ONE 16 KB MTE3 burst!
        {
            AscendC::LocalTensor<half> oL = outChunkQ.AllocTensor<half>();
            AscendC::Cast(oL, f32Chunk, AscendC::RoundMode::CAST_NONE, chunkElems);
            outChunkQ.EnQue(oL);
            oL = outChunkQ.DeQue<half>();
            AscendC::DataCopy(kExpGm[dstTaskBase], oL, chunkElems);
            if (isFirstInGroup) {
                AscendC::DataCopy(kKernelGm[dstHkBase], oL, chunkElems);
            }
            outChunkQ.FreeTensor(oL);
        }

        // kBeta = k * beta and kBetaExpG = k * beta * exp(g): single full-vector Mul(8192)!
        if (fastVec128) {
            // Broadcast betaF32L -> f32Scale [64, 128] (reused below for V!)
            for (uint32_t b = 0; b < 16U; ++b) {
                AscendC::Brcb(f32Scale[b * 8U], betaF32L, 8, AscendC::BrcbRepeatParams(16, 128));
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(f32Work, f32Chunk, f32Scale, chunkElems);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::LocalTensor<half> oL = outChunkQ.AllocTensor<half>();
            AscendC::Cast(oL, f32Work, AscendC::RoundMode::CAST_NONE, chunkElems);
            outChunkQ.EnQue(oL);
            oL = outChunkQ.DeQue<half>();
            AscendC::DataCopy(kBetaGm[dstTaskBase], oL, chunkElems);
            outChunkQ.FreeTensor(oL);

            // kBetaExpG = kBeta * exp(g) — broadcast expGL into f32Chunk so f32Scale STILL holds beta for V!
            for (uint32_t b = 0; b < 16U; ++b) {
                AscendC::Brcb(f32Chunk[b * 8U], expGL, 8, AscendC::BrcbRepeatParams(16, 128));
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(f32Work, f32Work, f32Chunk, chunkElems);
            AscendC::PipeBarrier<PIPE_V>();
            oL = outChunkQ.AllocTensor<half>();
            AscendC::Cast(oL, f32Work, AscendC::RoundMode::CAST_NONE, chunkElems);
            outChunkQ.EnQue(oL);
            oL = outChunkQ.DeQue<half>();
            AscendC::DataCopy(kBetaExpGGm[dstTaskBase], oL, chunkElems);
            outChunkQ.FreeTensor(oL);
        } else {
            for (uint32_t t = 0; t < validLen; ++t) {
                AscendC::Muls(f32Work[t * headDim], f32Chunk[t * headDim], betaArr[t], headDim);
            }
            if (validLen < GDN_CHUNK_SIZE) {
                AscendC::Duplicate<float>(f32Work[validLen * headDim], 0.0f, (GDN_CHUNK_SIZE - validLen) * headDim);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::LocalTensor<half> oL = outChunkQ.AllocTensor<half>();
            AscendC::Cast(oL, f32Work, AscendC::RoundMode::CAST_NONE, chunkElems);
            outChunkQ.EnQue(oL);
            oL = outChunkQ.DeQue<half>();
            AscendC::DataCopy(kBetaGm[dstTaskBase], oL, chunkElems);
            outChunkQ.FreeTensor(oL);

            for (uint32_t t = 0; t < validLen; ++t) {
                AscendC::Muls(f32Work[t * headDim], f32Chunk[t * headDim], betaExpGArr[t], headDim);
            }
            if (validLen < GDN_CHUNK_SIZE) {
                AscendC::Duplicate<float>(f32Work[validLen * headDim], 0.0f, (GDN_CHUNK_SIZE - validLen) * headDim);
            }
            AscendC::PipeBarrier<PIPE_V>();
            oL = outChunkQ.AllocTensor<half>();
            AscendC::Cast(oL, f32Work, AscendC::RoundMode::CAST_NONE, chunkElems);
            outChunkQ.EnQue(oL);
            oL = outChunkQ.DeQue<half>();
            AscendC::DataCopy(kBetaExpGGm[dstTaskBase], oL, chunkElems);
            outChunkQ.FreeTensor(oL);
        }

        // 3. V (already prefetched into inChunkQ!) -> scale by beta (reusing f32Scale!) -> ONE 16 KB MTE3 burst!
        if (validLen > 0) {
            if (isFirstInGroup) {
                // Prefetch Q into double-buffered inChunkQ while Vector scales V!
                AscendC::LocalTensor<half> inQPrefetch = inChunkQ.AllocTensor<half>();
                AscendC::DataCopyParams cpQ(static_cast<uint16_t>(validLen), kBlockLen, kSrcStride, 0);
                AscendC::DataCopy(inQPrefetch, qInGm[srcKBase], cpQ);
                inChunkQ.EnQue(inQPrefetch);
            }
            AscendC::LocalTensor<half> inL = inChunkQ.DeQue<half>();
            AscendC::Cast(f32Chunk, inL, AscendC::RoundMode::CAST_NONE, validLen * headDim);
            inChunkQ.FreeTensor(inL);
            AscendC::PipeBarrier<PIPE_V>();

            if (fastVec128) {
                if (validLen < GDN_CHUNK_SIZE) {
                    AscendC::Duplicate<float>(f32Chunk[validLen * headDim], 0.0f, (GDN_CHUNK_SIZE - validLen) * headDim);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::Mul(f32Chunk, f32Chunk, f32Scale, chunkElems);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                for (uint32_t t = 0; t < validLen; ++t) {
                    AscendC::Muls(f32Chunk[t * headDim], f32Chunk[t * headDim], betaArr[t], headDim);
                }
                if (validLen < GDN_CHUNK_SIZE) {
                    AscendC::Duplicate<float>(f32Chunk[validLen * headDim], 0.0f, (GDN_CHUNK_SIZE - validLen) * headDim);
                }
                AscendC::PipeBarrier<PIPE_V>();
            }
        } else {
            AscendC::Duplicate<float>(f32Chunk, 0.0f, chunkElems);
            AscendC::PipeBarrier<PIPE_V>();
        }
        {
            AscendC::LocalTensor<half> oL = outChunkQ.AllocTensor<half>();
            AscendC::Cast(oL, f32Chunk, AscendC::RoundMode::CAST_NONE, chunkElems);
            outChunkQ.EnQue(oL);
            oL = outChunkQ.DeQue<half>();
            AscendC::DataCopy(vBetaGm[dstTaskBase], oL, chunkElems);
            outChunkQ.FreeTensor(oL);
        }

        // 4. Q (already prefetched into inChunkQ when validLen > 0!) -> full-vector L2Norm -> ONE 16 KB MTE3 burst!
        if (isFirstInGroup) {
            if (validLen > 0) {
                AscendC::LocalTensor<half> inL = inChunkQ.DeQue<half>();
                AscendC::Cast(f32Chunk, inL, AscendC::RoundMode::CAST_NONE, validLen * headDim);
                inChunkQ.FreeTensor(inL);
                AscendC::PipeBarrier<PIPE_V>();

                if (doL2Norm) {
                    AscendC::Mul(f32Work, f32Chunk, f32Chunk, validLen * headDim);
                    AscendC::PipeBarrier<PIPE_V>();
                    if (fastVec128) {
                        AscendC::Add(f32Scale, f32Work[0], f32Work[64], 64, static_cast<uint8_t>(validLen),
                                     AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::BlockReduceSum<float>(f32Work, f32Scale, static_cast<uint8_t>(validLen), 64, 1, 1, 8);
                        AscendC::PipeBarrier<PIPE_V>();
                        uint8_t r2 = static_cast<uint8_t>((validLen + 7U) / 8U);
                        AscendC::BlockReduceSum<float>(invNormL, f32Work, r2, 64, 1, 1, 8);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Adds(invNormL, invNormL, eps, GDN_CHUNK_SIZE);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Rsqrt(invNormL, invNormL, GDN_CHUNK_SIZE);
                        AscendC::PipeBarrier<PIPE_V>();
                        for (uint32_t b = 0; b < 16U; ++b) {
                            AscendC::Brcb(f32Scale[b * 8U], invNormL, 8, AscendC::BrcbRepeatParams(16, 128));
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mul(f32Chunk, f32Chunk, f32Scale, validLen * headDim);
                        AscendC::PipeBarrier<PIPE_V>();
                    } else {
                        for (uint32_t t = 0; t < validLen; ++t) {
                            AscendC::ReduceSum<float>(invNormL[t * 8U], f32Work[t * headDim], workL[t * 16U], headDim);
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Adds(invNormL, invNormL, eps, validLen * 8U);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Rsqrt(invNormL, invNormL, validLen * 8U);
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                        for (uint32_t t = 0; t < validLen; ++t) {
                            float invN = invNormL.GetValue(t * 8U);
                            AscendC::Muls(f32Chunk[t * headDim], f32Chunk[t * headDim], invN, headDim);
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                }
                if (validLen < GDN_CHUNK_SIZE) {
                    AscendC::Duplicate<float>(f32Chunk[validLen * headDim], 0.0f, (GDN_CHUNK_SIZE - validLen) * headDim);
                    AscendC::PipeBarrier<PIPE_V>();
                }
            } else {
                AscendC::Duplicate<float>(f32Chunk, 0.0f, chunkElems);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::LocalTensor<half> oL = outChunkQ.AllocTensor<half>();
            AscendC::Cast(oL, f32Chunk, AscendC::RoundMode::CAST_NONE, chunkElems);
            outChunkQ.EnQue(oL);
            oL = outChunkQ.DeQue<half>();
            AscendC::DataCopy(qKernelGm[dstHkBase], oL, chunkElems);
            outChunkQ.FreeTensor(oL);
        }
    }
}

extern "C" int launch_gdn_prefill_wy_prep_fp16(
    void* stream,
    void* q_in,
    void* k_in,
    void* v_in,
    void* g_in,
    void* beta_in,
    void* chunk_map,
    void* q_kernel,
    void* k_kernel,
    void* k_exp,
    void* k_beta,
    void* v_beta,
    void* k_beta_exp_g,
    void* g_kernel,
    uint32_t total_tokens,
    uint32_t num_chunks,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t head_dim,
    uint32_t do_l2norm,
    uint32_t beta_is_fp32,
    float eps) {
    if (num_chunks == 0 || num_v_heads == 0 || num_k_heads == 0) return 0;
    if ((num_v_heads % num_k_heads) != 0 || head_dim == 0 || (head_dim % 16) != 0 || head_dim > GDN_MAX_HEAD_DIM) {
        return -1;
    }
    uint32_t totalTasks = num_v_heads * num_chunks;
    uint32_t blockDim = totalTasks < MAX_310P_CORES ? totalTasks : MAX_310P_CORES;
    gdn_prefill_wy_prep_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q_in),
        reinterpret_cast<uint8_t*>(k_in),
        reinterpret_cast<uint8_t*>(v_in),
        reinterpret_cast<uint8_t*>(g_in),
        reinterpret_cast<uint8_t*>(beta_in),
        reinterpret_cast<uint8_t*>(chunk_map),
        reinterpret_cast<uint8_t*>(q_kernel),
        reinterpret_cast<uint8_t*>(k_kernel),
        reinterpret_cast<uint8_t*>(k_exp),
        reinterpret_cast<uint8_t*>(k_beta),
        reinterpret_cast<uint8_t*>(v_beta),
        reinterpret_cast<uint8_t*>(k_beta_exp_g),
        reinterpret_cast<uint8_t*>(g_kernel),
        total_tokens,
        num_chunks,
        num_k_heads,
        num_v_heads,
        head_dim,
        do_l2norm,
        beta_is_fp32,
        eps);
    return 0;
}

// ===========================================================================
// 2. Vectorized 4096-Elem Lower-Decay + 4x 16x16 Diagonal Exact FP32 Solve
//    Outputs:
//      aMatOut : [numBlocks, 64, 64] FP16 where the 4 diagonal 16x16 blocks
//                hold exact (I - A_bb)^{-1} and the strict lower off-diagonal
//                blocks hold A_ij = -kk_ij * exp(g_i - g_j) for 16->32->64 Cube merge!
// ===========================================================================
extern "C" __global__ __aicore__ void gdn_solve_tril_diag16_fp16_kernel(
    __gm__ uint8_t* kkRawPtr,
    __gm__ uint8_t* gCumPtr,
    __gm__ uint8_t* aMatOutPtr,
    uint32_t numBlocks) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    if (blockIdx >= numBlocks) return;

    AscendC::GlobalTensor<half> kkRawGm;
    AscendC::GlobalTensor<float> gCumGm;
    AscendC::GlobalTensor<half> aOutGm;
    kkRawGm.SetGlobalBuffer((__gm__ half*)kkRawPtr, static_cast<uint64_t>(numBlocks) * GDN_CHUNK_ELEMS);
    gCumGm.SetGlobalBuffer((__gm__ float*)gCumPtr, static_cast<uint64_t>(numBlocks) * GDN_CHUNK_SIZE);
    aOutGm.SetGlobalBuffer((__gm__ half*)aMatOutPtr, static_cast<uint64_t>(numBlocks) * GDN_CHUNK_ELEMS);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inKKQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inGQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outMatQ;

    AscendC::TBuf<AscendC::TPosition::VECCALC> aMatBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> lowerMaskBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> negLowerMaskBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gColBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gRowBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> acc0Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> acc1Buf;

    // Total UB: 16KB*5 + 8KB*4 + 1KB = ~113 KB << 256 KB
    pipe.InitBuffer(inKKQ, 2, GDN_CHUNK_ELEMS * sizeof(half));
    pipe.InitBuffer(inGQ, 2, GDN_CHUNK_SIZE * sizeof(float));
    pipe.InitBuffer(outMatQ, 2, GDN_CHUNK_ELEMS * sizeof(half));

    pipe.InitBuffer(aMatBuf, GDN_CHUNK_ELEMS * sizeof(float));
    pipe.InitBuffer(lowerMaskBuf, GDN_CHUNK_ELEMS * sizeof(float));
    pipe.InitBuffer(negLowerMaskBuf, GDN_CHUNK_ELEMS * sizeof(float));
    pipe.InitBuffer(gColBuf, GDN_CHUNK_ELEMS * sizeof(float));
    pipe.InitBuffer(gRowBuf, GDN_CHUNK_ELEMS * sizeof(float));
    pipe.InitBuffer(gBuf, GDN_CHUNK_SIZE * sizeof(float));
    pipe.InitBuffer(acc0Buf, 4U * GDN_DIAG_BLK * sizeof(float));
    pipe.InitBuffer(acc1Buf, 4U * GDN_DIAG_BLK * sizeof(float));

    AscendC::LocalTensor<float> aMat = aMatBuf.Get<float>();
    AscendC::LocalTensor<float> lowerMask = lowerMaskBuf.Get<float>();
    AscendC::LocalTensor<float> negLowerMask = negLowerMaskBuf.Get<float>();
    AscendC::LocalTensor<float> gCol = gColBuf.Get<float>();
    AscendC::LocalTensor<float> gRow = gRowBuf.Get<float>();
    AscendC::LocalTensor<float> gL = gBuf.Get<float>();
    AscendC::LocalTensor<float> acc0 = acc0Buf.Get<float>();
    AscendC::LocalTensor<float> acc1 = acc1Buf.Get<float>();

    // Prebuild strict lower-triangular masks once per core
    AscendC::Duplicate<float>(lowerMask, 0.0f, GDN_CHUNK_ELEMS);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    for (uint32_t i = 1; i < GDN_CHUNK_SIZE; ++i) {
        uint32_t base = i * GDN_CHUNK_SIZE;
        for (uint32_t j = 0; j < i; ++j) {
            lowerMask.SetValue(base + j, 1.0f);
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::Muls(negLowerMask, lowerMask, -1.0f, GDN_CHUNK_ELEMS);
    AscendC::PipeBarrier<PIPE_V>();

    float gScalar[GDN_CHUNK_SIZE];
    float rowA[4][GDN_DIAG_BLK];

    for (uint32_t blk = blockIdx; blk < numBlocks; blk += blockNum) {
        AscendC::LocalTensor<float> gInL = inGQ.AllocTensor<float>();
        AscendC::DataCopy(gInL, gCumGm[static_cast<uint64_t>(blk) * GDN_CHUNK_SIZE], GDN_CHUNK_SIZE);
        inGQ.EnQue(gInL);

        AscendC::LocalTensor<half> kkInL = inKKQ.AllocTensor<half>();
        AscendC::DataCopy(kkInL, kkRawGm[static_cast<uint64_t>(blk) * GDN_CHUNK_ELEMS], GDN_CHUNK_ELEMS);
        inKKQ.EnQue(kkInL);

        gInL = inGQ.DeQue<float>();
        AscendC::DataCopy(gL, gInL, GDN_CHUNK_SIZE);
        inGQ.FreeTensor(gInL);
        AscendC::PipeBarrier<PIPE_V>();

        // Broadcast g into 64x64 gCol (8 Brcb calls, ZERO V_S stall!) and gRow
        for (uint32_t b = 0; b < 8U; ++b) {
            AscendC::Brcb(gCol[b * 8U], gL, 8, AscendC::BrcbRepeatParams(8, 64));
        }
        for (uint32_t i = 0; i < GDN_CHUNK_SIZE; ++i) {
            AscendC::DataCopy(gRow[i * GDN_CHUNK_SIZE], gL, GDN_CHUNK_SIZE);
        }
        kkInL = inKKQ.DeQue<half>();
        AscendC::Cast(aMat, kkInL, AscendC::RoundMode::CAST_NONE, GDN_CHUNK_ELEMS);
        inKKQ.FreeTensor(kkInL);
        AscendC::PipeBarrier<PIPE_V>();

        // Vectorized 4096-element lower-decay in just 6 Vector ops!
        AscendC::Sub(gCol, gCol, gRow, GDN_CHUNK_ELEMS);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(gCol, gCol, lowerMask, GDN_CHUNK_ELEMS);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(gCol, gCol, 20.0f, GDN_CHUNK_ELEMS);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(gCol, gCol, GDN_CHUNK_ELEMS);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(gCol, gCol, negLowerMask, GDN_CHUNK_ELEMS);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(aMat, aMat, gCol, GDN_CHUNK_ELEMS);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);

        // Solve all 4 diagonal 16x16 blocks IN PARALLEL across db=0..3 (4x fewer PipeBarriers!)
        for (uint32_t i = 2; i < GDN_DIAG_BLK; ++i) {
            for (uint32_t db = 0; db < 4U; ++db) {
                uint32_t base = db * GDN_DIAG_BLK;
                uint32_t rowOff = (base + i) * GDN_CHUNK_SIZE + base;
                for (uint32_t k = 1; k < i; ++k) {
                    rowA[db][k] = aMat.GetValue(rowOff + k);
                }
                AscendC::DataCopy(acc0[db * GDN_DIAG_BLK], aMat[rowOff], GDN_DIAG_BLK);
            }
            AscendC::Duplicate<float>(acc1, 0.0f, 4U * GDN_DIAG_BLK);
            AscendC::PipeBarrier<PIPE_V>();

            uint32_t k = 1;
            for (; k + 1 < i; k += 2) {
                for (uint32_t db = 0; db < 4U; ++db) {
                    uint32_t base = db * GDN_DIAG_BLK;
                    AscendC::Axpy(acc0[db * GDN_DIAG_BLK], aMat[(base + k) * GDN_CHUNK_SIZE + base], rowA[db][k], GDN_DIAG_BLK);
                    AscendC::Axpy(acc1[db * GDN_DIAG_BLK], aMat[(base + k + 1U) * GDN_CHUNK_SIZE + base], rowA[db][k + 1U], GDN_DIAG_BLK);
                }
                AscendC::PipeBarrier<PIPE_V>();
            }
            if (k < i) {
                for (uint32_t db = 0; db < 4U; ++db) {
                    uint32_t base = db * GDN_DIAG_BLK;
                    AscendC::Axpy(acc0[db * GDN_DIAG_BLK], aMat[(base + k) * GDN_CHUNK_SIZE + base], rowA[db][k], GDN_DIAG_BLK);
                }
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Add(acc0, acc0, acc1, 4U * GDN_DIAG_BLK);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t db = 0; db < 4U; ++db) {
                uint32_t base = db * GDN_DIAG_BLK;
                uint32_t rowOff = (base + i) * GDN_CHUNK_SIZE + base;
                AscendC::DataCopy(aMat[rowOff], acc0[db * GDN_DIAG_BLK], GDN_DIAG_BLK);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }

        // Set identity diagonal on the 4 diagonal 16x16 blocks
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        for (uint32_t i = 0; i < GDN_CHUNK_SIZE; ++i) {
            aMat.SetValue(i * GDN_CHUNK_SIZE + i, 1.0f);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);

        AscendC::LocalTensor<half> outL = outMatQ.AllocTensor<half>();
        AscendC::Cast(outL, aMat, AscendC::RoundMode::CAST_NONE, GDN_CHUNK_ELEMS);
        outMatQ.EnQue(outL);
        outL = outMatQ.DeQue<half>();
        AscendC::DataCopy(aOutGm[static_cast<uint64_t>(blk) * GDN_CHUNK_ELEMS], outL, GDN_CHUNK_ELEMS);
        outMatQ.FreeTensor(outL);
    }
}

extern "C" int launch_gdn_solve_tril_diag16_fp16(
    void* stream,
    void* kk_raw,
    void* g_cum,
    void* a_mat_out,
    uint32_t num_blocks) {
    if (num_blocks == 0) return 0;
    uint32_t blockDim = num_blocks < MAX_310P_CORES ? num_blocks : MAX_310P_CORES;
    gdn_solve_tril_diag16_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(kk_raw),
        reinterpret_cast<uint8_t*>(g_cum),
        reinterpret_cast<uint8_t*>(a_mat_out),
        num_blocks);
    return 0;
}

// ===========================================================================
// 3. QSA Prefill Indexer Reduce + Hardware RpSort16/MrgSort4 Top-512 + Pack
//    Vectorized index generation (Adds(idxBase, mStart)) + zero scalar GM
//    reads when allBlkValid == 1!
// ===========================================================================
extern "C" __global__ __aicore__ void qsa_prefill_reduce_topk_fp16_kernel(
    __gm__ uint8_t* rawScoresPtr,
    __gm__ uint8_t* blkValidPtr,
    __gm__ uint8_t* logPosPtr,
    __gm__ uint8_t* outPackedPtr,
    uint32_t rows,
    uint32_t numIdxHeads,
    uint32_t mValid,
    uint32_t mPad,
    uint32_t reqSeqLen,
    uint32_t compressRatio,
    uint32_t outputWidth,
    uint32_t skipTopkWhenAllVisible,
    uint32_t allBlkValid,
    float scale) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    if (blockIdx >= rows) return;

    AscendC::GlobalTensor<half> scoresGm;
    AscendC::GlobalTensor<int32_t> blkValidGm;
    AscendC::GlobalTensor<int64_t> logPosGm;
    AscendC::GlobalTensor<int32_t> outGm;

    scoresGm.SetGlobalBuffer((__gm__ half*)rawScoresPtr,
                             static_cast<uint64_t>(rows) * numIdxHeads * mPad);
    if (!allBlkValid) {
        blkValidGm.SetGlobalBuffer((__gm__ int32_t*)blkValidPtr, mPad);
    }
    logPosGm.SetGlobalBuffer((__gm__ int64_t*)logPosPtr, rows);
    outGm.SetGlobalBuffer((__gm__ int32_t*)outPackedPtr,
                          static_cast<uint64_t>(rows) * outputWidth);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inScoreQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outRowQ;

    AscendC::TBuf<AscendC::TPosition::VECCALC> tileF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sum512Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> idxBaseBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> idxF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> accPropBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> candPropBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> propScratchBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> mergeTmpBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> extScoreBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> extIdxF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> row520Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> survScoreBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> survIdxBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> cmpMaskBuf;

    pipe.InitBuffer(inScoreQ, 2, IDX_TILE_M * sizeof(half));
    pipe.InitBuffer(outRowQ, 1, 536 * sizeof(int32_t));

    pipe.InitBuffer(tileF32Buf, IDX_TILE_M * sizeof(float));
    pipe.InitBuffer(sum512Buf, IDX_TILE_M * sizeof(float));
    pipe.InitBuffer(idxBaseBuf, IDX_TILE_M * sizeof(float));
    pipe.InitBuffer(idxF32Buf, IDX_TILE_M * sizeof(float));
    pipe.InitBuffer(accPropBuf, IDX_BLOCK_TOPK * IDX_PROP_STRIDE * sizeof(float));
    pipe.InitBuffer(candPropBuf, IDX_BLOCK_TOPK * IDX_PROP_STRIDE * sizeof(float));
    pipe.InitBuffer(propScratchBuf, IDX_BLOCK_TOPK * IDX_PROP_STRIDE * sizeof(float));
    pipe.InitBuffer(mergeTmpBuf, 2 * IDX_BLOCK_TOPK * IDX_PROP_STRIDE * sizeof(float));
    pipe.InitBuffer(extScoreBuf, IDX_BLOCK_TOPK * sizeof(float));
    pipe.InitBuffer(extIdxF32Buf, IDX_BLOCK_TOPK * sizeof(float));
    pipe.InitBuffer(row520Buf, 520 * sizeof(int32_t));
    pipe.InitBuffer(survScoreBuf, IDX_BLOCK_TOPK * sizeof(float));
    pipe.InitBuffer(survIdxBuf, IDX_BLOCK_TOPK * sizeof(float));
    pipe.InitBuffer(cmpMaskBuf, 64);  // 512 bits = 64 bytes = 16 uint32

    AscendC::LocalTensor<float> tileF32 = tileF32Buf.Get<float>();
    AscendC::LocalTensor<float> sum512 = sum512Buf.Get<float>();
    AscendC::LocalTensor<float> idxBase = idxBaseBuf.Get<float>();
    AscendC::LocalTensor<float> idxF32 = idxF32Buf.Get<float>();
    AscendC::LocalTensor<float> accProp = accPropBuf.Get<float>();
    AscendC::LocalTensor<float> candProp = candPropBuf.Get<float>();
    AscendC::LocalTensor<float> propScratch = propScratchBuf.Get<float>();
    AscendC::LocalTensor<float> mergeTmp = mergeTmpBuf.Get<float>();
    AscendC::LocalTensor<float> extScore = extScoreBuf.Get<float>();
    AscendC::LocalTensor<float> extIdxF32 = extIdxF32Buf.Get<float>();
    AscendC::LocalTensor<int32_t> row520 = row520Buf.Get<int32_t>();
    AscendC::LocalTensor<float> survScore = survScoreBuf.Get<float>();
    AscendC::LocalTensor<float> survIdx = survIdxBuf.Get<float>();
    AscendC::LocalTensor<uint8_t> cmpMaskU8 = cmpMaskBuf.Get<uint8_t>();
    AscendC::LocalTensor<uint32_t> cmpMaskU32 = cmpMaskBuf.Get<uint32_t>();

    // Prebuild [0.0f .. 511.0f] ONCE per core!
    for (uint32_t j = 0; j < IDX_TILE_M; ++j) {
        idxBase.SetValue(j, static_cast<float>(static_cast<int32_t>(j)));
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);

    int32_t maxSeqBlocks = static_cast<int32_t>(reqSeqLen / compressRatio);

    for (uint32_t r = blockIdx; r < rows; r += blockNum) {
        int64_t qPos = logPosGm.GetValue(r);
        int64_t curVis64 = qPos + 1;
        if (curVis64 < 0) curVis64 = 0;
        if (curVis64 > static_cast<int64_t>(reqSeqLen)) curVis64 = static_cast<int64_t>(reqSeqLen);
        int32_t curVis = static_cast<int32_t>(curVis64);
        int32_t visBlocks = curVis / static_cast<int32_t>(compressRatio);
        if (visBlocks > maxSeqBlocks) visBlocks = maxSeqBlocks;
        if (visBlocks > static_cast<int32_t>(mValid)) visBlocks = static_cast<int32_t>(mValid);
        if (visBlocks < 0) visBlocks = 0;

        AscendC::Duplicate<int32_t>(row520, -1, 520);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

        if (visBlocks == 0) {
            // Only tail tokens possible
        } else if (skipTopkWhenAllVisible && visBlocks <= static_cast<int32_t>(IDX_BLOCK_TOPK)) {
            for (int32_t b = 0; b < visBlocks; ++b) {
                row520.SetValue(static_cast<uint32_t>(b), b);
            }
        } else {
            uint32_t uVis = static_cast<uint32_t>(visBlocks);
            bool hasAcc = false;
            float minTop512 = IDX_NEG_INF;
            uint32_t survCount = 0;
            for (uint32_t mStart = 0; mStart < uVis; mStart += IDX_TILE_M) {
                uint32_t remainValid = uVis - mStart;
                uint32_t tileValid = remainValid < IDX_TILE_M ? remainValid : IDX_TILE_M;
                uint32_t remainPad = mPad - mStart;
                uint32_t copyLen = remainPad < IDX_TILE_M ? remainPad : IDX_TILE_M;

                // Prime double-buffered head 0 load
                {
                    uint64_t srcOff0 = (static_cast<uint64_t>(r) * numIdxHeads) * mPad + mStart;
                    AscendC::LocalTensor<half> sIn0 = inScoreQ.AllocTensor<half>();
                    AscendC::DataCopy(sIn0, scoresGm[srcOff0], copyLen);
                    inScoreQ.EnQue(sIn0);
                }
                for (uint32_t h = 0; h < numIdxHeads; ++h) {
                    if (h + 1 < numIdxHeads) {
                        uint64_t srcOffNext = (static_cast<uint64_t>(r) * numIdxHeads + (h + 1)) * mPad + mStart;
                        AscendC::LocalTensor<half> sInNext = inScoreQ.AllocTensor<half>();
                        AscendC::DataCopy(sInNext, scoresGm[srcOffNext], copyLen);
                        inScoreQ.EnQue(sInNext);
                    }
                    AscendC::LocalTensor<half> sInL = inScoreQ.DeQue<half>();
                    if (copyLen < IDX_TILE_M) {
                        AscendC::Duplicate<float>(tileF32, 0.0f, IDX_TILE_M);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    AscendC::Cast(tileF32, sInL, AscendC::RoundMode::CAST_NONE, copyLen);
                    inScoreQ.FreeTensor(sInL);
                    AscendC::PipeBarrier<PIPE_V>();
                    if (h == 0) {
                        AscendC::Maxs(sum512, tileF32, 0.0f, IDX_TILE_M);
                    } else {
                        AscendC::Maxs(tileF32, tileF32, 0.0f, IDX_TILE_M);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(sum512, sum512, tileF32, IDX_TILE_M);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                }
                if (scale <= 0.0f) {
                    AscendC::Muls(sum512, sum512, scale, IDX_TILE_M);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                // Apply causal/block validity mask to sum512
                if (!allBlkValid || tileValid < IDX_TILE_M) {
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                    if (!allBlkValid) {
                        for (uint32_t j = 0; j < tileValid; ++j) {
                            if (blkValidGm.GetValue(mStart + j) == 0) {
                                sum512.SetValue(j, IDX_NEG_INF);
                            }
                        }
                    }
                    for (uint32_t j = tileValid; j < IDX_TILE_M; ++j) {
                        sum512.SetValue(j, IDX_NEG_INF);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                }

                // Hybrid Lossless Top-512:
                // - Early tiles (mStart < 4096, <= 16K tok): dense survivors -> hardware RpSort16/MrgSort4.
                // - Deep tiles (mStart >= 4096, 16K..128K tok): strict GT (> minTop512) avoids tie-storms
                //   on repeated prompts (0 hits -> immediate skip!); bounded popcount (<= 96) ensures
                //   worst-case tiles fall back to vectorized RpSort16/MrgSort4 instead of scalar loops!
                if (hasAcc && mStart >= 4096U && minTop512 > -1.0e29f) {
                    AscendC::CompareScalar(cmpMaskU8, sum512, minTop512, AscendC::CMPMODE::GT, IDX_TILE_M);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
                    uint32_t tileHits = 0;
                    for (uint32_t w = 0; w < 16U; ++w) {
                        uint32_t word = cmpMaskU32.GetValue(w);
                        if (word != 0U) tileHits += Popcount32(word);
                    }
                    if (tileHits == 0U) {
                        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
                        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
                        continue;
                    }
                    if (tileHits <= 96U) {
                        for (uint32_t w = 0; w < 16U; ++w) {
                            uint32_t word = cmpMaskU32.GetValue(w);
                            if (word == 0U) continue;
                            uint32_t baseJ = w << 5;
                            while (word != 0U) {
                                uint32_t bit = Ctz32(word);
                                word &= (word - 1U);
                                uint32_t j = baseJ + bit;
                                float sc = sum512.GetValue(j);
                                if (sc > minTop512) {
                                    survScore.SetValue(survCount, sc);
                                    survIdx.SetValue(survCount, static_cast<float>(static_cast<int32_t>(mStart + j)));
                                    ++survCount;
                                    if (survCount == IDX_BLOCK_TOPK) {
                                        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
                                        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
                                        Sort512ProposalsF32(candProp, propScratch, survScore, survIdx);
                                        MergeTop512F32(accProp, candProp, mergeTmp);
                                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
                                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
                                        minTop512 = accProp.GetValue((IDX_BLOCK_TOPK - 1) * IDX_PROP_STRIDE + 4);
                                        survCount = 0;
                                    }
                                }
                            }
                        }
                        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
                        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
                        continue;
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
                }

                AscendC::Adds(idxF32, idxBase, static_cast<float>(static_cast<int32_t>(mStart)), IDX_TILE_M);
                AscendC::PipeBarrier<PIPE_V>();
                if (!allBlkValid || tileValid < IDX_TILE_M) {
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                    if (!allBlkValid) {
                        for (uint32_t j = 0; j < tileValid; ++j) {
                            if (blkValidGm.GetValue(mStart + j) == 0) {
                                idxF32.SetValue(j, -1.0f);
                            }
                        }
                    }
                    for (uint32_t j = tileValid; j < IDX_TILE_M; ++j) {
                        idxF32.SetValue(j, -1.0f);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                }

                if (!hasAcc) {
                    Sort512ProposalsF32(accProp, propScratch, sum512, idxF32);
                    hasAcc = true;
                } else {
                    Sort512ProposalsF32(candProp, propScratch, sum512, idxF32);
                    MergeTop512F32(accProp, candProp, mergeTmp);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
                minTop512 = accProp.GetValue((IDX_BLOCK_TOPK - 1) * IDX_PROP_STRIDE + 4);
            }

            // Flush any remaining buffered survivors into accProp
            if (survCount > 0) {
                for (uint32_t k = survCount; k < IDX_BLOCK_TOPK; ++k) {
                    survScore.SetValue(k, IDX_NEG_INF);
                    survIdx.SetValue(k, -1.0f);
                }
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
                Sort512ProposalsF32(candProp, propScratch, survScore, survIdx);
                MergeTop512F32(accProp, candProp, mergeTmp);
            }

            if (hasAcc) {
                AscendC::ProposalExtract(extScore, accProp, 32, 4);
                AscendC::ProposalExtract(extIdxF32, accProp, 32, 5);
                AscendC::PipeBarrier<PIPE_V>();
                // Vectorized FP32 -> INT32 cast of all 512 indices in ONE op!
                AscendC::Cast(row520, extIdxF32, AscendC::RoundMode::CAST_RINT, IDX_BLOCK_TOPK);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
                // Only check trailing invalid slots if visBlocks < 512 or !allBlkValid
                if (!allBlkValid || visBlocks < static_cast<int32_t>(IDX_BLOCK_TOPK)) {
                    for (uint32_t k = 0; k < IDX_BLOCK_TOPK; ++k) {
                        if (extScore.GetValue(k) <= -1.0e29f) {
                            row520.SetValue(k, -1);
                        }
                    }
                }
            }
        }

        int32_t tailStart = (curVis / static_cast<int32_t>(compressRatio)) * static_cast<int32_t>(compressRatio);
        for (uint32_t t = 0; t < compressRatio - 1 && t < 3; ++t) {
            int32_t tok = tailStart + static_cast<int32_t>(t);
            row520.SetValue(IDX_BLOCK_TOPK + t, tok < curVis ? tok : -1);
        }

        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        WritePackedIndexerRow(outGm, outRowQ, row520, r, rows, outputWidth);
    }
}

extern "C" int launch_qsa_prefill_reduce_topk_fp16(
    void* stream,
    void* raw_scores,
    void* blk_valid,
    void* logical_pos,
    void* out_packed,
    uint32_t rows,
    uint32_t num_idx_heads,
    uint32_t m_valid,
    uint32_t m_pad,
    uint32_t req_seq_len,
    uint32_t compress_ratio,
    uint32_t output_width,
    uint32_t skip_topk_when_all_visible,
    uint32_t all_blk_valid,
    float scale) {
    if (rows == 0) return 0;
    if (num_idx_heads == 0 || num_idx_heads > 8) return -1;
    if (compress_ratio != 4 || (m_pad % 16) != 0 || m_pad < m_valid || output_width < 515) return -1;
    uint32_t blockDim = rows < MAX_310P_CORES ? rows : MAX_310P_CORES;
    qsa_prefill_reduce_topk_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(raw_scores),
        reinterpret_cast<uint8_t*>(blk_valid),
        reinterpret_cast<uint8_t*>(logical_pos),
        reinterpret_cast<uint8_t*>(out_packed),
        rows,
        num_idx_heads,
        m_valid,
        m_pad,
        req_seq_len,
        compress_ratio,
        output_width,
        skip_topk_when_all_visible,
        all_blk_valid,
        scale);
    return 0;
}

// ===========================================================================
// 4. QSA Sparse Attention Additive Mask Builder (8-core UB-resident)
//    Builds [rows, kvLenAligned] FP32 mask for stripe [tokStart, tokStart + kvLen)
//    directly from compact_indices (zero host sync, zero union remap!).
// ===========================================================================
extern "C" __global__ __aicore__ void qsa_sparse_mask_310p_kernel(
    __gm__ uint8_t* ciPtr,
    __gm__ uint8_t* logPosPtr,
    __gm__ uint8_t* kvValidPtr,
    __gm__ uint8_t* maskOutPtr,
    __gm__ uint8_t* rowValidOutPtr,
    uint32_t rows,
    uint32_t groups,
    uint32_t ciStride0,
    uint32_t reqSeqLen,
    uint32_t tokStart,
    uint32_t kvLen,
    uint32_t kvLenAligned,
    uint32_t maskFlags,
    uint32_t rowsAligned) {
    uint32_t hasKvValid = maskFlags & 1U;
    uint32_t isRemapped = (maskFlags >> 1) & 1U;
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    if (blockIdx >= rows) return;

    AscendC::GlobalTensor<int32_t> ciGm;
    AscendC::GlobalTensor<int64_t> logPosGm;
    AscendC::GlobalTensor<int32_t> kvValidGm;
    AscendC::GlobalTensor<float> maskOutGm;
    AscendC::GlobalTensor<float> rowValidGm;

    ciGm.SetGlobalBuffer((__gm__ int32_t*)ciPtr, static_cast<uint64_t>(rows) * ciStride0);
    if (!isRemapped) {
        logPosGm.SetGlobalBuffer((__gm__ int64_t*)logPosPtr, rows);
    }
    if (hasKvValid) {
        kvValidGm.SetGlobalBuffer((__gm__ int32_t*)kvValidPtr, kvLenAligned);
    }
    maskOutGm.SetGlobalBuffer((__gm__ float*)maskOutPtr, static_cast<uint64_t>(rows) * kvLenAligned);
    rowValidGm.SetGlobalBuffer((__gm__ float*)rowValidOutPtr, rowsAligned);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inCiQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inKvValidQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outMaskQ;

    uint32_t ciBufCap = ((groups + 17) / 8) * 8;
    if (ciBufCap < 16) ciBufCap = 16;
    pipe.InitBuffer(inCiQ, 1, ciBufCap * sizeof(int32_t));
    if (hasKvValid) {
        pipe.InitBuffer(inKvValidQ, 1, kvLenAligned * sizeof(int32_t));
    }
    pipe.InitBuffer(outMaskQ, 2, kvLenAligned * sizeof(float));

    // Preload kvValid into UB ONCE per core if needed (eliminates scalar GM reads)
    AscendC::LocalTensor<int32_t> kvValidL;
    if (hasKvValid) {
        kvValidL = inKvValidQ.AllocTensor<int32_t>();
        AscendC::DataCopy(kvValidL, kvValidGm, kvLenAligned);
        inKvValidQ.EnQue(kvValidL);
        kvValidL = inKvValidQ.DeQue<int32_t>();
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    }

    uint64_t totalCiElems = static_cast<uint64_t>(rows) * ciStride0;
    uint32_t tokEnd = tokStart + kvLen;
    uint32_t minGrp = tokStart / QSA_COMPRESS_RATIO;
    uint32_t maxGrp = (tokEnd + QSA_COMPRESS_RATIO - 1) / QSA_COMPRESS_RATIO;

    for (uint32_t r = blockIdx; r < rows; r += blockNum) {
        uint64_t ciBase = static_cast<uint64_t>(r) * ciStride0;
        uint64_t ciStartAligned = (ciBase / 8) * 8;
        uint32_t ciOff = static_cast<uint32_t>(ciBase - ciStartAligned);
        uint32_t ciCopyLen = ((ciOff + groups + 3 + 7) / 8) * 8;
        bool useBurstCi = (ciCopyLen <= ciBufCap) && (ciStartAligned + ciCopyLen <= totalCiElems);

        AscendC::LocalTensor<int32_t> ciL;
        if (useBurstCi) {
            ciL = inCiQ.AllocTensor<int32_t>();
            AscendC::DataCopy(ciL, ciGm[ciStartAligned], ciCopyLen);
            inCiQ.EnQue(ciL);
        }

        AscendC::LocalTensor<float> mL = outMaskQ.AllocTensor<float>();
        AscendC::Duplicate<float>(mL, QSA_MASK_NEG_INF, kvLenAligned);
        if (useBurstCi) {
            ciL = inCiQ.DeQue<int32_t>();
        }
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        bool anyValid = false;
        int32_t tailToks[3];
        bool validTail[3];
        int32_t visGroups = 0;

        if (isRemapped) {
            visGroups = static_cast<int32_t>(reqSeqLen / QSA_COMPRESS_RATIO);
            for (uint32_t t = 0; t < 3; ++t) {
                int32_t tok = useBurstCi ? ciL.GetValue(ciOff + groups + t) : ciGm.GetValue(ciBase + groups + t);
                tailToks[t] = tok;
                validTail[t] = (tok >= 0 && tok < static_cast<int32_t>(reqSeqLen));
            }
        } else {
            int64_t lPos = logPosGm.GetValue(r);
            int64_t curVis = lPos + 1;
            if (curVis < 0) curVis = 0;
            if (curVis > static_cast<int64_t>(reqSeqLen)) curVis = static_cast<int64_t>(reqSeqLen);

            bool anyTail = false;
            int32_t tailEnd = 0;
            for (uint32_t t = 0; t < 3; ++t) {
                int32_t tok = useBurstCi ? ciL.GetValue(ciOff + groups + t) : ciGm.GetValue(ciBase + groups + t);
                tailToks[t] = tok;
                bool ok = (tok >= 0 && tok < static_cast<int32_t>(reqSeqLen));
                validTail[t] = ok;
                if (ok) {
                    anyTail = true;
                    if (tok + 1 > tailEnd) tailEnd = tok + 1;
                }
            }
            int32_t vis = anyTail
                ? tailEnd
                : static_cast<int32_t>((curVis / static_cast<int64_t>(QSA_COMPRESS_RATIO)) *
                                       static_cast<int64_t>(QSA_COMPRESS_RATIO));
            visGroups = vis / static_cast<int32_t>(QSA_COMPRESS_RATIO);
        }

        for (uint32_t j = 0; j < groups; ++j) {
            int32_t gId = useBurstCi ? ciL.GetValue(ciOff + j) : ciGm.GetValue(ciBase + j);
            if (gId < 0 || gId >= visGroups) continue;
            uint32_t ug = static_cast<uint32_t>(gId);
            if (ug < minGrp || ug >= maxGrp) continue;
            uint32_t tokBase = ug * QSA_COMPRESS_RATIO;
            for (uint32_t dt = 0; dt < QSA_COMPRESS_RATIO; ++dt) {
                uint32_t pos = tokBase + dt;
                if (pos >= tokStart && pos < tokEnd) {
                    uint32_t localPos = pos - tokStart;
                    if (!hasKvValid || kvValidL.GetValue(localPos) != 0) {
                        mL.SetValue(localPos, 0.0f);
                        anyValid = true;
                    }
                }
            }
        }
        for (uint32_t t = 0; t < 3; ++t) {
            if (!validTail[t]) continue;
            uint32_t pos = static_cast<uint32_t>(tailToks[t]);
            if (pos >= tokStart && pos < tokEnd) {
                uint32_t localPos = pos - tokStart;
                if (!hasKvValid || kvValidL.GetValue(localPos) != 0) {
                    mL.SetValue(localPos, 0.0f);
                    anyValid = true;
                }
            }
        }

        if (useBurstCi) {
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            inCiQ.FreeTensor(ciL);
        }

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        outMaskQ.EnQue(mL);
        mL = outMaskQ.DeQue<float>();
        AscendC::DataCopy(maskOutGm[static_cast<uint64_t>(r) * kvLenAligned], mL, kvLenAligned);
        outMaskQ.FreeTensor(mL);

        rowValidGm.SetValue(static_cast<uint64_t>(r) * 16, anyValid ? 1.0f : 0.0f);
        AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::SINGLE_CACHE_LINE>(
            rowValidGm[static_cast<uint64_t>(r) * 16]);
    }
    if (hasKvValid) {
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
        inKvValidQ.FreeTensor(kvValidL);
    }
}

extern "C" int launch_qsa_sparse_mask_310p(
    void* stream,
    void* compact_indices,
    void* logical_pos,
    void* kv_valid,
    void* mask_out,
    void* row_valid_out,
    uint32_t rows,
    uint32_t groups,
    uint32_t ci_stride0,
    uint32_t req_seq_len,
    uint32_t tok_start,
    uint32_t kv_len,
    uint32_t kv_len_aligned,
    uint32_t has_kv_valid) {
    if (rows == 0 || kv_len == 0) return 0;
    if (kv_len_aligned < kv_len || (kv_len_aligned % 8) != 0 || kv_len_aligned > QSA_MAX_MASK_KV) return -1;
    uint32_t blockDim = rows < MAX_310P_CORES ? rows : MAX_310P_CORES;
    qsa_sparse_mask_310p_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(compact_indices),
        reinterpret_cast<uint8_t*>(logical_pos),
        reinterpret_cast<uint8_t*>(kv_valid),
        reinterpret_cast<uint8_t*>(mask_out),
        reinterpret_cast<uint8_t*>(row_valid_out),
        rows,
        groups,
        ci_stride0,
        req_seq_len,
        tok_start,
        kv_len,
        kv_len_aligned,
        has_kv_valid,
        rows * 16);
    return 0;
}


// ===========================================================================
// 5. 8-Core UB-Bitset QSA Union Deduplication & Remapping (up to 131,072 tok)
//    Processes numChunks Q-chunks in parallel across 8 cores:
//      - 4 KB UB bitset (32,768 compressed 4-token blocks = 131,072 tokens)
//      - 64 KB UB uint16 LUT (global block -> compact local block [0..U-1])
//      - Includes residual tail block (tok >> 2) so tails live inside U*4 KV!
//      - Outputs uCounts[c*16], uniqueBlocks[c, 0..U-1], remappedCi[r, 0..519]
// ===========================================================================
constexpr uint32_t QSA_UNION_MAX_GROUPS = 32768;
constexpr uint32_t QSA_UNION_BITSET_WORDS = QSA_UNION_MAX_GROUPS / 32;  // 1024 uint32 = 4 KB
constexpr uint32_t QSA_UNION_UNIQ_TILE = 256;
constexpr uint32_t QSA_REMAP_ROW_STRIDE = 520;  // 32B aligned (>= 515)

extern "C" __global__ __aicore__ void qsa_union_dedup_batch_310p_kernel(
    __gm__ uint8_t* ciPtr,
    __gm__ uint8_t* logPosPtr,
    __gm__ uint8_t* uCountsOutPtr,
    __gm__ uint8_t* uniqueBlocksOutPtr,
    __gm__ uint8_t* remappedCiOutPtr,
    uint32_t totalRows,
    uint32_t qChunk,
    uint32_t numChunks,
    uint32_t groups,
    uint32_t ciStride0,
    uint32_t reqSeqLen,
    uint32_t maxGroups,
    uint32_t maxUnionBlocks) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    if (blockIdx >= numChunks) return;

    AscendC::GlobalTensor<int32_t> ciGm;
    AscendC::GlobalTensor<int64_t> logPosGm;
    AscendC::GlobalTensor<int32_t> uCountsGm;
    AscendC::GlobalTensor<int32_t> uniqGm;
    AscendC::GlobalTensor<int32_t> remapGm;

    uint64_t totalCiElems = static_cast<uint64_t>(totalRows) * ciStride0;
    ciGm.SetGlobalBuffer((__gm__ int32_t*)ciPtr, totalCiElems);
    logPosGm.SetGlobalBuffer((__gm__ int64_t*)logPosPtr, totalRows);
    uCountsGm.SetGlobalBuffer((__gm__ int32_t*)uCountsOutPtr, static_cast<uint64_t>(numChunks) * 16);
    uniqGm.SetGlobalBuffer((__gm__ int32_t*)uniqueBlocksOutPtr, static_cast<uint64_t>(numChunks) * maxUnionBlocks);
    remapGm.SetGlobalBuffer((__gm__ int32_t*)remappedCiOutPtr, static_cast<uint64_t>(totalRows) * QSA_REMAP_ROW_STRIDE);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inCiQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outUniqQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outRemapQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bitsetBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> g2LocalBuf;

    uint32_t ciBufCap = ((groups + 17) / 8) * 8;
    if (ciBufCap < 16) ciBufCap = 16;
    pipe.InitBuffer(inCiQ, 1, ciBufCap * sizeof(int32_t));
    pipe.InitBuffer(outUniqQ, 1, QSA_UNION_UNIQ_TILE * sizeof(int32_t));
    pipe.InitBuffer(outRemapQ, 1, QSA_REMAP_ROW_STRIDE * sizeof(int32_t));
    pipe.InitBuffer(bitsetBuf, QSA_UNION_BITSET_WORDS * sizeof(uint32_t));
    pipe.InitBuffer(g2LocalBuf, QSA_UNION_MAX_GROUPS * sizeof(uint16_t));

    AscendC::LocalTensor<uint32_t> bitsetL = bitsetBuf.Get<uint32_t>();
    AscendC::LocalTensor<uint16_t> g2LocalL = g2LocalBuf.Get<uint16_t>();

    uint32_t numWords = (maxGroups + 31U) / 32U;
    if (numWords > QSA_UNION_BITSET_WORDS) numWords = QSA_UNION_BITSET_WORDS;
    uint32_t numWordsAligned = ((numWords + 7U) / 8U) * 8U;
    if (numWordsAligned > QSA_UNION_BITSET_WORDS) numWordsAligned = QSA_UNION_BITSET_WORDS;

    for (uint32_t c = blockIdx; c < numChunks; c += blockNum) {
        uint32_t rStart = c * qChunk;
        uint32_t rEnd = rStart + qChunk;
        if (rEnd > totalRows) rEnd = totalRows;

        AscendC::Duplicate<uint32_t>(bitsetL, 0U, numWordsAligned);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        // Pass 1: Build bitset of all valid selected groups + tail token blocks
        for (uint32_t r = rStart; r < rEnd; ++r) {
            uint64_t ciBase = static_cast<uint64_t>(r) * ciStride0;
            uint64_t ciStartAligned = (ciBase / 8U) * 8U;
            uint32_t ciOff = static_cast<uint32_t>(ciBase - ciStartAligned);
            uint32_t ciCopyLen = ((ciOff + groups + 3U + 7U) / 8U) * 8U;
            bool useBurstCi = (ciCopyLen <= ciBufCap) && (ciStartAligned + ciCopyLen <= totalCiElems);

            AscendC::LocalTensor<int32_t> ciL;
            if (useBurstCi) {
                ciL = inCiQ.AllocTensor<int32_t>();
                AscendC::DataCopy(ciL, ciGm[ciStartAligned], ciCopyLen);
                inCiQ.EnQue(ciL);
                ciL = inCiQ.DeQue<int32_t>();
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            }

            int64_t lPos = logPosGm.GetValue(r);
            int64_t curVis = lPos + 1;
            if (curVis < 0) curVis = 0;
            if (curVis > static_cast<int64_t>(reqSeqLen)) curVis = static_cast<int64_t>(reqSeqLen);

            int32_t tailToks[3];
            bool validTail[3];
            bool anyTail = false;
            int32_t tailEnd = 0;
            for (uint32_t t = 0; t < 3; ++t) {
                int32_t tok = useBurstCi ? ciL.GetValue(ciOff + groups + t) : ciGm.GetValue(ciBase + groups + t);
                tailToks[t] = tok;
                bool ok = (tok >= 0 && tok < static_cast<int32_t>(reqSeqLen));
                validTail[t] = ok;
                if (ok) {
                    anyTail = true;
                    if (tok + 1 > tailEnd) tailEnd = tok + 1;
                }
            }
            int32_t vis = anyTail
                ? tailEnd
                : static_cast<int32_t>((curVis / static_cast<int64_t>(QSA_COMPRESS_RATIO)) *
                                       static_cast<int64_t>(QSA_COMPRESS_RATIO));
            int32_t visGroups = vis / static_cast<int32_t>(QSA_COMPRESS_RATIO);

            for (uint32_t j = 0; j < groups; ++j) {
                int32_t gId = useBurstCi ? ciL.GetValue(ciOff + j) : ciGm.GetValue(ciBase + j);
                if (gId >= 0 && gId < visGroups) {
                    uint32_t ug = static_cast<uint32_t>(gId);
                    if (ug < maxGroups) {
                        uint32_t wIdx = ug >> 5;
                        bitsetL.SetValue(wIdx, bitsetL.GetValue(wIdx) | (1U << (ug & 31U)));
                    }
                }
            }
            for (uint32_t t = 0; t < 3; ++t) {
                if (validTail[t]) {
                    uint32_t tg = static_cast<uint32_t>(tailToks[t]) >> 2;
                    if (tg < maxGroups) {
                        uint32_t wIdx = tg >> 5;
                        bitsetL.SetValue(wIdx, bitsetL.GetValue(wIdx) | (1U << (tg & 31U)));
                    }
                }
            }

            if (useBurstCi) {
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                inCiQ.FreeTensor(ciL);
            }
        }

        // Compact bitset -> uniqueBlocksOut[c, 0..uCount-1] + g2Local[g]
        uint32_t uCount = 0;
        uint32_t tilePos = 0;
        uint64_t uniqRowBase = static_cast<uint64_t>(c) * maxUnionBlocks;
        AscendC::LocalTensor<int32_t> uTile = outUniqQ.AllocTensor<int32_t>();

        for (uint32_t w = 0; w < numWords; ++w) {
            uint32_t word = bitsetL.GetValue(w);
            if (word == 0U) continue;
            uint32_t baseG = w << 5;
            while (word != 0U) {
                uint32_t bit = Ctz32(word);
                word &= (word - 1U);
                uint32_t g = baseG + bit;
                if (g < maxGroups && uCount < maxUnionBlocks) {
                    g2LocalL.SetValue(g, static_cast<uint16_t>(uCount));
                    uTile.SetValue(tilePos, static_cast<int32_t>(g));
                    ++tilePos;
                    ++uCount;
                    if (tilePos == QSA_UNION_UNIQ_TILE) {
                        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
                        outUniqQ.EnQue(uTile);
                        uTile = outUniqQ.DeQue<int32_t>();
                        AscendC::DataCopy(uniqGm[uniqRowBase + (uCount - QSA_UNION_UNIQ_TILE)], uTile, QSA_UNION_UNIQ_TILE);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
                        outUniqQ.FreeTensor(uTile);
                        uTile = outUniqQ.AllocTensor<int32_t>();
                        tilePos = 0;
                    }
                }
            }
        }
        if (tilePos > 0) {
            uint32_t alignedPos = ((tilePos + 7U) / 8U) * 8U;
            for (uint32_t k = tilePos; k < alignedPos; ++k) {
                uTile.SetValue(k, -1);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
            outUniqQ.EnQue(uTile);
            uTile = outUniqQ.DeQue<int32_t>();
            AscendC::DataCopy(uniqGm[uniqRowBase + (uCount - tilePos)], uTile, alignedPos);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
            outUniqQ.FreeTensor(uTile);
        } else {
            outUniqQ.FreeTensor(uTile);
        }

        uCountsGm.SetValue(static_cast<uint64_t>(c) * 16U, static_cast<int32_t>(uCount));
        AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(
            uCountsGm[static_cast<uint64_t>(c) * 16U]);

        // Pass 2: Remap compact_indices & residual tails into [0..uCount-1] / [0..uCount*4-1]
        for (uint32_t r = rStart; r < rEnd; ++r) {
            uint64_t ciBase = static_cast<uint64_t>(r) * ciStride0;
            uint64_t ciStartAligned = (ciBase / 8U) * 8U;
            uint32_t ciOff = static_cast<uint32_t>(ciBase - ciStartAligned);
            uint32_t ciCopyLen = ((ciOff + groups + 3U + 7U) / 8U) * 8U;
            bool useBurstCi = (ciCopyLen <= ciBufCap) && (ciStartAligned + ciCopyLen <= totalCiElems);

            AscendC::LocalTensor<int32_t> ciL;
            if (useBurstCi) {
                ciL = inCiQ.AllocTensor<int32_t>();
                AscendC::DataCopy(ciL, ciGm[ciStartAligned], ciCopyLen);
                inCiQ.EnQue(ciL);
            }
            AscendC::LocalTensor<int32_t> remL = outRemapQ.AllocTensor<int32_t>();
            AscendC::Duplicate<int32_t>(remL, -1, QSA_REMAP_ROW_STRIDE);
            if (useBurstCi) {
                ciL = inCiQ.DeQue<int32_t>();
            }
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

            int64_t lPos = logPosGm.GetValue(r);
            int64_t curVis = lPos + 1;
            if (curVis < 0) curVis = 0;
            if (curVis > static_cast<int64_t>(reqSeqLen)) curVis = static_cast<int64_t>(reqSeqLen);

            int32_t tailToks[3];
            bool validTail[3];
            bool anyTail = false;
            int32_t tailEnd = 0;
            for (uint32_t t = 0; t < 3; ++t) {
                int32_t tok = useBurstCi ? ciL.GetValue(ciOff + groups + t) : ciGm.GetValue(ciBase + groups + t);
                tailToks[t] = tok;
                bool ok = (tok >= 0 && tok < static_cast<int32_t>(reqSeqLen));
                validTail[t] = ok;
                if (ok) {
                    anyTail = true;
                    if (tok + 1 > tailEnd) tailEnd = tok + 1;
                }
            }
            int32_t vis = anyTail
                ? tailEnd
                : static_cast<int32_t>((curVis / static_cast<int64_t>(QSA_COMPRESS_RATIO)) *
                                       static_cast<int64_t>(QSA_COMPRESS_RATIO));
            int32_t visGroups = vis / static_cast<int32_t>(QSA_COMPRESS_RATIO);

            for (uint32_t j = 0; j < groups; ++j) {
                int32_t gId = useBurstCi ? ciL.GetValue(ciOff + j) : ciGm.GetValue(ciBase + j);
                if (gId >= 0 && gId < visGroups) {
                    uint32_t ug = static_cast<uint32_t>(gId);
                    if (ug < maxGroups) {
                        remL.SetValue(j, static_cast<int32_t>(g2LocalL.GetValue(ug)));
                    }
                }
            }
            for (uint32_t t = 0; t < 3; ++t) {
                if (validTail[t]) {
                    uint32_t tok = static_cast<uint32_t>(tailToks[t]);
                    uint32_t tg = tok >> 2;
                    if (tg < maxGroups) {
                        uint32_t localBlk = static_cast<uint32_t>(g2LocalL.GetValue(tg));
                        remL.SetValue(groups + t, static_cast<int32_t>((localBlk << 2) | (tok & 3U)));
                    }
                }
            }

            if (useBurstCi) {
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                inCiQ.FreeTensor(ciL);
            }

            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
            outRemapQ.EnQue(remL);
            remL = outRemapQ.DeQue<int32_t>();
            AscendC::DataCopy(remapGm[static_cast<uint64_t>(r) * QSA_REMAP_ROW_STRIDE], remL, QSA_REMAP_ROW_STRIDE);
            outRemapQ.FreeTensor(remL);
        }

        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    }
}

extern "C" int launch_qsa_union_dedup_batch_310p(
    void* stream,
    void* compact_indices,
    void* logical_pos,
    void* u_counts_out,
    void* unique_blocks_out,
    void* remapped_ci_out,
    uint32_t total_rows,
    uint32_t q_chunk,
    uint32_t num_chunks,
    uint32_t groups,
    uint32_t ci_stride0,
    uint32_t req_seq_len,
    uint32_t max_groups,
    uint32_t max_union_blocks) {
    if (total_rows == 0 || num_chunks == 0) return 0;
    if (groups == 0 || groups + 3U > QSA_REMAP_ROW_STRIDE) return -1;
    if (max_groups == 0 || max_groups > QSA_UNION_MAX_GROUPS) return -1;
    if (max_union_blocks == 0 || (max_union_blocks % 8U) != 0) return -1;
    uint32_t blockDim = num_chunks < MAX_310P_CORES ? num_chunks : MAX_310P_CORES;
    qsa_union_dedup_batch_310p_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(compact_indices),
        reinterpret_cast<uint8_t*>(logical_pos),
        reinterpret_cast<uint8_t*>(u_counts_out),
        reinterpret_cast<uint8_t*>(unique_blocks_out),
        reinterpret_cast<uint8_t*>(remapped_ci_out),
        total_rows,
        q_chunk,
        num_chunks,
        groups,
        ci_stride0,
        req_seq_len,
        max_groups,
        max_union_blocks);
    return 0;
}

// ===========================================================================
// 6. 8-Core Burst-DMA Paged 4-Token KV Block Gather
//    Gathers ONLY the U unique 4-token blocks from paged key_cache/value_cache
//    [numPages, pageSize, numKvHeads, headDim] -> [numKvHeads, U*4, headDim]
//    with UB-preloaded block_table & double-buffered 2KB MTE2/MTE3 transfers!
// ===========================================================================
constexpr uint32_t QSA_GATHER_BT_UB_CAP = 2048;  // covers up to 256K context (pageSize=128)
constexpr uint32_t QSA_GATHER_UNIQ_TILE = 256;

extern "C" __global__ __aicore__ void qsa_gather_kv_blocks_fp16_kernel(
    __gm__ uint8_t* keyCachePtr,
    __gm__ uint8_t* valCachePtr,
    __gm__ uint8_t* btRowPtr,
    __gm__ uint8_t* uniqueBlocksPtr,
    __gm__ uint8_t* kOutPtr,
    __gm__ uint8_t* vOutPtr,
    uint32_t uCount,
    uint32_t numPages,
    uint32_t pageSize,
    uint32_t maxTablePages,
    uint32_t numKvHeads,
    uint32_t headDim,
    uint64_t kStride0,
    uint64_t vStride0) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    if (blockIdx >= uCount) return;

    uint32_t perCore = (uCount + blockNum - 1U) / blockNum;
    uint32_t uStart = blockIdx * perCore;
    uint32_t uEnd = uStart + perCore;
    if (uStart >= uCount) return;
    if (uEnd > uCount) uEnd = uCount;

    uint64_t kTotalElems = static_cast<uint64_t>(numPages) * kStride0;
    uint64_t vTotalElems = static_cast<uint64_t>(numPages) * vStride0;
    uint64_t outHeadStride = static_cast<uint64_t>(uCount) * QSA_COMPRESS_RATIO * headDim;
    uint32_t blkElems = QSA_COMPRESS_RATIO * headDim;  // 1024 halfs = 2 KB for D=256

    AscendC::GlobalTensor<half> kCacheGm;
    AscendC::GlobalTensor<half> vCacheGm;
    AscendC::GlobalTensor<int32_t> btGm;
    AscendC::GlobalTensor<int32_t> uniqGm;
    AscendC::GlobalTensor<half> kOutGm;
    AscendC::GlobalTensor<half> vOutGm;

    kCacheGm.SetGlobalBuffer((__gm__ half*)keyCachePtr, kTotalElems);
    vCacheGm.SetGlobalBuffer((__gm__ half*)valCachePtr, vTotalElems);
    btGm.SetGlobalBuffer((__gm__ int32_t*)btRowPtr, maxTablePages);
    uniqGm.SetGlobalBuffer((__gm__ int32_t*)uniqueBlocksPtr, uCount);
    kOutGm.SetGlobalBuffer((__gm__ half*)kOutPtr, static_cast<uint64_t>(numKvHeads) * outHeadStride);
    vOutGm.SetGlobalBuffer((__gm__ half*)vOutPtr, static_cast<uint64_t>(numKvHeads) * outHeadStride);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inKvQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outKvQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> btBuf;

    pipe.InitBuffer(inKvQ, 2, blkElems * sizeof(half));
    pipe.InitBuffer(outKvQ, 2, blkElems * sizeof(half));
    bool preloadBt = (maxTablePages <= QSA_GATHER_BT_UB_CAP);
    if (preloadBt) {
        pipe.InitBuffer(btBuf, QSA_GATHER_BT_UB_CAP * sizeof(int32_t));
    }

    AscendC::LocalTensor<int32_t> btL;
    if (preloadBt) {
        btL = btBuf.Get<int32_t>();
        uint32_t alignedBt = (maxTablePages / 8U) * 8U;
        if (alignedBt > 0) {
            AscendC::DataCopy(btL, btGm, alignedBt);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        }
        for (uint32_t p = alignedBt; p < maxTablePages; ++p) {
            btL.SetValue(p, btGm.GetValue(p));
        }
    }

    uint16_t headBlockLen = static_cast<uint16_t>((headDim * sizeof(half)) / 32U);
    uint16_t headSrcStride = static_cast<uint16_t>(((numKvHeads - 1U) * headDim * sizeof(half)) / 32U);

    for (uint32_t u = uStart; u < uEnd; ++u) {
        int32_t g = uniqGm.GetValue(u);
        int32_t physPage = -1;
        uint32_t tokInPage = 0;
        if (g >= 0) {
            uint32_t tok0 = static_cast<uint32_t>(g) * QSA_COMPRESS_RATIO;
            uint32_t pageIdx = tok0 / pageSize;
            tokInPage = tok0 - pageIdx * pageSize;
            if (pageIdx < maxTablePages) {
                int32_t p = preloadBt ? btL.GetValue(pageIdx) : btGm.GetValue(pageIdx);
                if (p >= 0 && static_cast<uint32_t>(p) < numPages) {
                    physPage = p;
                }
            }
        }

        if (numKvHeads == 1U) {
            uint64_t dstOff = static_cast<uint64_t>(u) * blkElems;
            if (physPage >= 0) {
                uint64_t tokOff = static_cast<uint64_t>(tokInPage) * headDim;
                uint64_t kSrcOff = static_cast<uint64_t>(physPage) * kStride0 + tokOff;
                uint64_t vSrcOff = static_cast<uint64_t>(physPage) * vStride0 + tokOff;
                // Double-buffered K then V 2KB burst copies
                AscendC::LocalTensor<half> inK = inKvQ.AllocTensor<half>();
                AscendC::DataCopy(inK, kCacheGm[kSrcOff], blkElems);
                inKvQ.EnQue(inK);

                AscendC::LocalTensor<half> inV = inKvQ.AllocTensor<half>();
                AscendC::DataCopy(inV, vCacheGm[vSrcOff], blkElems);
                inKvQ.EnQue(inV);

                inK = inKvQ.DeQue<half>();
                AscendC::LocalTensor<half> outK = outKvQ.AllocTensor<half>();
                AscendC::DataCopy(outK, inK, blkElems);
                inKvQ.FreeTensor(inK);
                outKvQ.EnQue(outK);

                inV = inKvQ.DeQue<half>();
                AscendC::LocalTensor<half> outV = outKvQ.AllocTensor<half>();
                AscendC::DataCopy(outV, inV, blkElems);
                inKvQ.FreeTensor(inV);
                outKvQ.EnQue(outV);

                outK = outKvQ.DeQue<half>();
                AscendC::DataCopy(kOutGm[dstOff], outK, blkElems);
                outKvQ.FreeTensor(outK);

                outV = outKvQ.DeQue<half>();
                AscendC::DataCopy(vOutGm[dstOff], outV, blkElems);
                outKvQ.FreeTensor(outV);
            } else {
                AscendC::LocalTensor<half> outZ = outKvQ.AllocTensor<half>();
                AscendC::Duplicate<half>(outZ, static_cast<half>(0.0f), blkElems);
                outKvQ.EnQue(outZ);
                outZ = outKvQ.DeQue<half>();
                AscendC::DataCopy(kOutGm[dstOff], outZ, blkElems);
                AscendC::DataCopy(vOutGm[dstOff], outZ, blkElems);
                outKvQ.FreeTensor(outZ);
            }
        } else {
            for (uint32_t h = 0; h < numKvHeads; ++h) {
                uint64_t dstOff = static_cast<uint64_t>(h) * outHeadStride + static_cast<uint64_t>(u) * blkElems;
                if (physPage >= 0) {
                    uint64_t tokHeadOff = (static_cast<uint64_t>(tokInPage) * numKvHeads + h) * headDim;
                    uint64_t kSrcOff = static_cast<uint64_t>(physPage) * kStride0 + tokHeadOff;
                    uint64_t vSrcOff = static_cast<uint64_t>(physPage) * vStride0 + tokHeadOff;
                    AscendC::DataCopyParams cp(QSA_COMPRESS_RATIO, headBlockLen, headSrcStride, 0);

                    AscendC::LocalTensor<half> inK = inKvQ.AllocTensor<half>();
                    AscendC::DataCopy(inK, kCacheGm[kSrcOff], cp);
                    inKvQ.EnQue(inK);

                    AscendC::LocalTensor<half> inV = inKvQ.AllocTensor<half>();
                    AscendC::DataCopy(inV, vCacheGm[vSrcOff], cp);
                    inKvQ.EnQue(inV);

                    inK = inKvQ.DeQue<half>();
                    AscendC::LocalTensor<half> outK = outKvQ.AllocTensor<half>();
                    AscendC::DataCopy(outK, inK, blkElems);
                    inKvQ.FreeTensor(inK);
                    outKvQ.EnQue(outK);

                    inV = inKvQ.DeQue<half>();
                    AscendC::LocalTensor<half> outV = outKvQ.AllocTensor<half>();
                    AscendC::DataCopy(outV, inV, blkElems);
                    inKvQ.FreeTensor(inV);
                    outKvQ.EnQue(outV);

                    outK = outKvQ.DeQue<half>();
                    AscendC::DataCopy(kOutGm[dstOff], outK, blkElems);
                    outKvQ.FreeTensor(outK);

                    outV = outKvQ.DeQue<half>();
                    AscendC::DataCopy(vOutGm[dstOff], outV, blkElems);
                    outKvQ.FreeTensor(outV);
                } else {
                    AscendC::LocalTensor<half> outZ = outKvQ.AllocTensor<half>();
                    AscendC::Duplicate<half>(outZ, static_cast<half>(0.0f), blkElems);
                    outKvQ.EnQue(outZ);
                    outZ = outKvQ.DeQue<half>();
                    AscendC::DataCopy(kOutGm[dstOff], outZ, blkElems);
                    AscendC::DataCopy(vOutGm[dstOff], outZ, blkElems);
                    outKvQ.FreeTensor(outZ);
                }
            }
        }
    }
}

extern "C" int launch_qsa_gather_kv_blocks_fp16(
    void* stream,
    void* key_cache,
    void* val_cache,
    void* bt_row,
    void* unique_blocks,
    void* k_out,
    void* v_out,
    uint32_t u_count,
    uint32_t num_pages,
    uint32_t page_size,
    uint32_t max_table_pages,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint64_t k_stride0,
    uint64_t v_stride0) {
    if (u_count == 0) return 0;
    if (num_kv_heads == 0 || head_dim == 0 || (head_dim % 16U) != 0 || (page_size % QSA_COMPRESS_RATIO) != 0) {
        return -1;
    }
    uint32_t blockDim = u_count < MAX_310P_CORES ? u_count : MAX_310P_CORES;
    qsa_gather_kv_blocks_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(key_cache),
        reinterpret_cast<uint8_t*>(val_cache),
        reinterpret_cast<uint8_t*>(bt_row),
        reinterpret_cast<uint8_t*>(unique_blocks),
        reinterpret_cast<uint8_t*>(k_out),
        reinterpret_cast<uint8_t*>(v_out),
        u_count,
        num_pages,
        page_size,
        max_table_pages,
        num_kv_heads,
        head_dim,
        k_stride0,
        v_stride0);
    return 0;
}

// ===========================================================================
// Kernel 7: Fused Cube (Mmad) Paged Sparse GQA for 16K–128K Ultra-Long Prefill
//   O(1) in context length up to 131K+, zero union-size dependence, zero
//   intermediate K/V HBM writes! Uses dav-m200 Cube Mmad for both Q@K^T
//   (16x256x64) and P@V (16x64x256) with exact FP32 online softmax in UB.
// ===========================================================================

constexpr uint32_t CUBE_GQA_HEAD_DIM = 256;
constexpr uint32_t CUBE_GQA_M_PAD = 16;
constexpr uint32_t CUBE_GQA_TILE_TOK = 64;     // 16 compressed blocks x 4 tokens
constexpr uint32_t CUBE_GQA_MAX_GROUPS = 8;
constexpr uint32_t CUBE_GQA_CI_CAP = 544;      // >= 515 + 7 alignment
constexpr uint32_t CUBE_GQA_BT_CAP = 1024;     // 4 KB UB (covers 131K @ page128, 393K @ page384)
constexpr float CUBE_GQA_NEG_INF = -1.0e30f;

__aicore__ inline float CubeScalarExpF32(float x, AscendC::LocalTensor<float>& scBuf) {
    scBuf.SetValue(0, x);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID5);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID5);
    AscendC::Exp(scBuf, scBuf, 8);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
    return scBuf.GetValue(0);
}

__aicore__ inline void CubeLoadBlock4(
    AscendC::LocalTensor<half>& kUb,
    AscendC::LocalTensor<half>& vUb,
    AscendC::GlobalTensor<half>& kGm,
    AscendC::GlobalTensor<half>& vGm,
    uint32_t dstTok,
    uint32_t physPage,
    uint32_t tokInPage,
    uint32_t kvH,
    uint32_t numKvHeads,
    uint64_t kStride0,
    uint64_t vStride0) {
    uint32_t dstOff = dstTok * CUBE_GQA_HEAD_DIM;
    if (numKvHeads == 1U) {
        uint64_t tokOff = static_cast<uint64_t>(tokInPage) * CUBE_GQA_HEAD_DIM;
        AscendC::DataCopy(kUb[dstOff], kGm[static_cast<uint64_t>(physPage) * kStride0 + tokOff],
                          QSA_COMPRESS_RATIO * CUBE_GQA_HEAD_DIM);
        AscendC::DataCopy(vUb[dstOff], vGm[static_cast<uint64_t>(physPage) * vStride0 + tokOff],
                          QSA_COMPRESS_RATIO * CUBE_GQA_HEAD_DIM);
    } else {
        uint64_t tokHeadOff = (static_cast<uint64_t>(tokInPage) * numKvHeads + kvH) * CUBE_GQA_HEAD_DIM;
        uint16_t blkLen = static_cast<uint16_t>((CUBE_GQA_HEAD_DIM * sizeof(half)) / 32U);
        uint16_t srcStr = static_cast<uint16_t>(((numKvHeads - 1U) * CUBE_GQA_HEAD_DIM * sizeof(half)) / 32U);
        AscendC::DataCopyParams cp(QSA_COMPRESS_RATIO, blkLen, srcStr, 0);
        AscendC::DataCopy(kUb[dstOff], kGm[static_cast<uint64_t>(physPage) * kStride0 + tokHeadOff], cp);
        AscendC::DataCopy(vUb[dstOff], vGm[static_cast<uint64_t>(physPage) * vStride0 + tokHeadOff], cp);
    }
}

__aicore__ inline void CubeLoadSingleTok(
    AscendC::LocalTensor<half>& kUb,
    AscendC::LocalTensor<half>& vUb,
    AscendC::GlobalTensor<half>& kGm,
    AscendC::GlobalTensor<half>& vGm,
    uint32_t dstTok,
    uint32_t physPage,
    uint32_t tokInPage,
    uint32_t kvH,
    uint32_t numKvHeads,
    uint64_t kStride0,
    uint64_t vStride0) {
    uint32_t dstOff = dstTok * CUBE_GQA_HEAD_DIM;
    uint64_t tokHeadOff = (static_cast<uint64_t>(tokInPage) * numKvHeads + kvH) * CUBE_GQA_HEAD_DIM;
    AscendC::DataCopy(kUb[dstOff], kGm[static_cast<uint64_t>(physPage) * kStride0 + tokHeadOff], CUBE_GQA_HEAD_DIM);
    AscendC::DataCopy(vUb[dstOff], vGm[static_cast<uint64_t>(physPage) * vStride0 + tokHeadOff], CUBE_GQA_HEAD_DIM);
}

__aicore__ inline void CubeProcessTile64(
    AscendC::LocalTensor<half>& kUb,
    AscendC::LocalTensor<half>& vUb,
    AscendC::LocalTensor<half>& qA1,
    AscendC::LocalTensor<half>& pA1,
    AscendC::LocalTensor<half>& b1,
    AscendC::LocalTensor<half>& a2,
    AscendC::LocalTensor<half>& b2,
    AscendC::LocalTensor<float>& co1,
    AscendC::LocalTensor<float>& co2,
    AscendC::LocalTensor<half>& pPadUb,
    AscendC::LocalTensor<float>& sAll,
    AscendC::LocalTensor<float>& pAll,
    AscendC::LocalTensor<float>& pvAll,
    AscendC::LocalTensor<float>& workL,
    AscendC::LocalTensor<float>& redOut,
    AscendC::LocalTensor<float>& scBuf,
    AscendC::LocalTensor<float>& oAcc,
    float* mArr,
    float* lArr,
    uint32_t numGroups,
    uint32_t nTok) {
    // 1. Copy K_ub [64, 256] ND -> b1 [16_kf, 64_n, 16_kin] NZ (UB -> L1 via MTE3)
    AscendC::DataCopyParams nd2nz64(CUBE_GQA_TILE_TOK, 1, 15, 0);
    for (uint32_t kf = 0; kf < 16U; ++kf) {
        AscendC::DataCopy(b1[kf * (CUBE_GQA_TILE_TOK * 16U)], kUb[kf * 16U], nd2nz64);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID0);

    // 2. Load Q (A1->A2) and K^T (B1->B2)
    AscendC::LoadData2DParams ldQ(0, 16, 1, 0, 0, false, 0);
    AscendC::LoadData2DParams ldKt(0, 64, 1, 0, 0, false, 0);
    AscendC::LoadData(a2, qA1, ldQ);
    AscendC::LoadData(b2, b1, ldKt);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);

    // 3. Cube Mmad: S = Q @ K^T ([16, 256] @ [256, 64] -> [16, 64] FP32 in CO1)
    AscendC::MmadParams mmQK(CUBE_GQA_M_PAD, CUBE_GQA_TILE_TOK, CUBE_GQA_HEAD_DIM, false, 0, false, false, false);
    AscendC::Mmad(co1, a2, b2, mmQK);
    AscendC::SetFlag<AscendC::HardEvent::M_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::M_V>(EVENT_ID0);

    // 4. Copy S from CO1 (L0C) -> CO2 (UB): 4 fractals of [16m, 16n] FP32
    AscendC::DataCopyEnhancedParams enhMat;
    enhMat.blockMode = AscendC::BlockMode::BLOCK_MODE_MATRIX;
    AscendC::DataCopy(co2, co1, AscendC::DataCopyParams(1, 4, 0, 0), enhMat);
    AscendC::PipeBarrier<PIPE_V>();

    // Release CO1/A2/B2/B1 for P@V stage
    AscendC::SetFlag<AscendC::HardEvent::V_M>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);

    // 5. Batched FP32 online softmax across ALL numGroups heads simultaneously (3 scalar stalls instead of 16!)
    const uint32_t grpTileElems = numGroups * CUBE_GQA_TILE_TOK;
    AscendC::DataCopyParams extractS(4, 2, 30, 0);
    for (uint32_t h = 0; h < numGroups; ++h) {
        AscendC::DataCopy(sAll[h * CUBE_GQA_TILE_TOK], co2[h * 16U], extractS);
    }
    AscendC::PipeBarrier<PIPE_V>();

    if (nTok < CUBE_GQA_TILE_TOK) {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        for (uint32_t h = 0; h < numGroups; ++h) {
            uint32_t hBase = h * CUBE_GQA_TILE_TOK;
            for (uint32_t t = nTok; t < CUBE_GQA_TILE_TOK; ++t) {
                sAll.SetValue(hBase + t, CUBE_GQA_NEG_INF);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
    }

    for (uint32_t h = 0; h < numGroups; ++h) {
        AscendC::ReduceMax(redOut[h * 8U], sAll[h * CUBE_GQA_TILE_TOK], workL[h * 16U], CUBE_GQA_TILE_TOK, false);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

    float mNewArr[CUBE_GQA_MAX_GROUPS];
    bool anyPrev = false;
    for (uint32_t h = 0; h < numGroups; ++h) {
        float mTile = redOut.GetValue(h * 8U);
        float mPrev = mArr[h];
        float mNew = (mPrev > mTile) ? mPrev : mTile;
        mNewArr[h] = mNew;
        if (lArr[h] > 0.0f) {
            scBuf.SetValue(h, mPrev - mNew);
            anyPrev = true;
        } else {
            scBuf.SetValue(h, -80.0f);
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);

    if (anyPrev) {
        AscendC::Exp(scBuf, scBuf, 8U);
    }
    for (uint32_t h = 0; h < numGroups; ++h) {
        AscendC::Adds(pAll[h * CUBE_GQA_TILE_TOK], sAll[h * CUBE_GQA_TILE_TOK], -mNewArr[h], CUBE_GQA_TILE_TOK);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(pAll, pAll, grpTileElems);
    AscendC::PipeBarrier<PIPE_V>();

    if (nTok < CUBE_GQA_TILE_TOK) {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        for (uint32_t h = 0; h < numGroups; ++h) {
            uint32_t hBase = h * CUBE_GQA_TILE_TOK;
            for (uint32_t t = nTok; t < CUBE_GQA_TILE_TOK; ++t) {
                pAll.SetValue(hBase + t, 0.0f);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
    }

    for (uint32_t h = 0; h < numGroups; ++h) {
        AscendC::ReduceSum(redOut[h * 8U], pAll[h * CUBE_GQA_TILE_TOK], workL[h * 16U], CUBE_GQA_TILE_TOK);
    }
    AscendC::Cast(pPadUb, pAll, AscendC::RoundMode::CAST_NONE, grpTileElems);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

    float alphaArr[CUBE_GQA_MAX_GROUPS];
    bool allAlphaPos = true;
    for (uint32_t h = 0; h < numGroups; ++h) {
        float alpha = (lArr[h] > 0.0f) ? scBuf.GetValue(h) : 0.0f;
        alphaArr[h] = alpha;
        if (alpha == 0.0f) allAlphaPos = false;
        lArr[h] = lArr[h] * alpha + redOut.GetValue(h * 8U);
        mArr[h] = mNewArr[h];
    }

    // 6. Copy P_pad [16, 64] -> pA1 [4_kf, 16m, 16k] and V_ub [64, 256] -> b1 [16_nf, 64k, 16n] via MTE3
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::DataCopyParams nd2nzP(CUBE_GQA_M_PAD, 1, 3, 0);
    for (uint32_t kf = 0; kf < 4U; ++kf) {
        AscendC::DataCopy(pA1[kf * 256U], pPadUb[kf * 16U], nd2nzP);
    }
    for (uint32_t nf = 0; nf < 16U; ++nf) {
        AscendC::DataCopy(b1[nf * (CUBE_GQA_TILE_TOK * 16U)], vUb[nf * 16U], nd2nz64);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID1);

    // 7. Load P (pA1 -> A2) and V (b1 -> B2) via MTE1
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
    AscendC::LoadData2DParams ldP(0, 4, 1, 0, 0, false, 0);
    AscendC::LoadData(a2, pA1, ldP);
    AscendC::LoadData2DParams ldV(0, 16, 4, 0, 0, true, 0);
    for (uint32_t kf = 0; kf < 4U; ++kf) {
        AscendC::LoadData(b2[kf * (16U * 256U)], b1[kf * 256U], ldV);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);

    // 8. Cube Mmad: PV = P @ V ([16, 64] @ [64, 256] -> [16, 256] FP32 in CO1)
    AscendC::WaitFlag<AscendC::HardEvent::V_M>(EVENT_ID0);
    AscendC::MmadParams mmPV(CUBE_GQA_M_PAD, CUBE_GQA_HEAD_DIM, CUBE_GQA_TILE_TOK, false, 0, false, false, false);
    AscendC::Mmad(co1, a2, b2, mmPV);
    AscendC::SetFlag<AscendC::HardEvent::M_V>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::M_V>(EVENT_ID1);

    // 9. Copy PV from CO1 -> CO2 (16 fractals of [16m, 16n] FP32)
    AscendC::DataCopy(co2, co1, AscendC::DataCopyParams(1, 16, 0, 0), enhMat);
    AscendC::PipeBarrier<PIPE_V>();

    // Release MTE3 / MTE1 / M resources before next tile
    AscendC::SetFlag<AscendC::HardEvent::V_M>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_M>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID1);

    // 10. Batched O[h] = O[h] * alpha[h] + PV[h] across ALL heads!
    AscendC::DataCopyParams extractPV(16, 2, 30, 0);
    for (uint32_t h = 0; h < numGroups; ++h) {
        AscendC::DataCopy(pvAll[h * CUBE_GQA_HEAD_DIM], co2[h * 16U], extractPV);
    }
    AscendC::PipeBarrier<PIPE_V>();
    if (allAlphaPos) {
        for (uint32_t h = 0; h < numGroups; ++h) {
            AscendC::LocalTensor<float> oH = oAcc[h * CUBE_GQA_HEAD_DIM];
            AscendC::Muls(oH, oH, alphaArr[h], CUBE_GQA_HEAD_DIM);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(oAcc, oAcc, pvAll, numGroups * CUBE_GQA_HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
    } else {
        for (uint32_t h = 0; h < numGroups; ++h) {
            AscendC::LocalTensor<float> oH = oAcc[h * CUBE_GQA_HEAD_DIM];
            if (alphaArr[h] == 0.0f) {
                AscendC::DataCopy(oH, pvAll[h * CUBE_GQA_HEAD_DIM], CUBE_GQA_HEAD_DIM);
            } else {
                AscendC::Muls(oH, oH, alphaArr[h], CUBE_GQA_HEAD_DIM);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(oH, oH, pvAll[h * CUBE_GQA_HEAD_DIM], CUBE_GQA_HEAD_DIM);
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
    }
}

extern "C" __global__ __aicore__ void qsa_sparse_gqa_cube_fp16_kernel(
    __gm__ uint8_t* queryPtr,
    __gm__ uint8_t* keyCachePtr,
    __gm__ uint8_t* valCachePtr,
    __gm__ uint8_t* ciPtr,
    __gm__ uint8_t* btRowPtr,
    __gm__ uint8_t* logPosPtr,
    __gm__ uint8_t* outPtr,
    uint32_t rows,
    uint32_t numQHeads,
    uint32_t numKvHeads,
    uint32_t numPages,
    uint32_t pageSize,
    uint32_t maxTablePages,
    uint32_t groups,
    uint32_t ciStride0,
    uint32_t reqSeqLen,
    uint64_t kStride0,
    uint64_t vStride0,
    float scale) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint32_t totalTasks = rows * numKvHeads;
    if (blockIdx >= totalTasks) return;

    uint32_t numGroups = numQHeads / numKvHeads;
    uint32_t groupsPerPage = pageSize / QSA_COMPRESS_RATIO;
    uint64_t totalCiElems = static_cast<uint64_t>(rows) * ciStride0;

    AscendC::GlobalTensor<half> qGm;
    AscendC::GlobalTensor<half> kGm;
    AscendC::GlobalTensor<half> vGm;
    AscendC::GlobalTensor<int32_t> ciGm;
    AscendC::GlobalTensor<int32_t> btGm;
    AscendC::GlobalTensor<int64_t> lposGm;
    AscendC::GlobalTensor<half> outGm;

    uint64_t minPageElems = static_cast<uint64_t>(pageSize) * numKvHeads * CUBE_GQA_HEAD_DIM;
    uint64_t kTotalElems = (numPages > 0) ? (static_cast<uint64_t>(numPages - 1U) * kStride0 + minPageElems) : 0;
    uint64_t vTotalElems = (numPages > 0) ? (static_cast<uint64_t>(numPages - 1U) * vStride0 + minPageElems) : 0;

    qGm.SetGlobalBuffer((__gm__ half*)queryPtr, static_cast<uint64_t>(rows) * numQHeads * CUBE_GQA_HEAD_DIM);
    kGm.SetGlobalBuffer((__gm__ half*)keyCachePtr, kTotalElems);
    vGm.SetGlobalBuffer((__gm__ half*)valCachePtr, vTotalElems);
    ciGm.SetGlobalBuffer((__gm__ int32_t*)ciPtr, totalCiElems);
    btGm.SetGlobalBuffer((__gm__ int32_t*)btRowPtr, maxTablePages);
    lposGm.SetGlobalBuffer((__gm__ int64_t*)logPosPtr, rows);
    outGm.SetGlobalBuffer((__gm__ half*)outPtr, static_cast<uint64_t>(rows) * numQHeads * CUBE_GQA_HEAD_DIM);

    AscendC::TPipe pipe;
    // UB buffers (~188 KB total <= 256 KB)
    AscendC::TBuf<AscendC::TPosition::VECIN> kUbBuf0, kUbBuf1;
    AscendC::TBuf<AscendC::TPosition::VECIN> vUbBuf0, vUbBuf1;
    AscendC::TBuf<AscendC::TPosition::CO2> co2Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> qPadBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> pPadBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> oAccBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ciBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> btBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> miscF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECOUT> outRowBuf;

    // L1 / L0A / L0B / L0C Cube buffers
    AscendC::TBuf<AscendC::TPosition::A1> qA1Buf;
    AscendC::TBuf<AscendC::TPosition::A1> pA1Buf;
    AscendC::TBuf<AscendC::TPosition::B1> b1Buf;
    AscendC::TBuf<AscendC::TPosition::A2> a2Buf;
    AscendC::TBuf<AscendC::TPosition::B2> b2Buf;
    AscendC::TBuf<AscendC::TPosition::CO1> co1Buf;

    const uint32_t kvTileBytes = CUBE_GQA_TILE_TOK * CUBE_GQA_HEAD_DIM * sizeof(half);  // 32 KB
    pipe.InitBuffer(kUbBuf0, kvTileBytes);
    pipe.InitBuffer(kUbBuf1, kvTileBytes);
    pipe.InitBuffer(vUbBuf0, kvTileBytes);
    pipe.InitBuffer(vUbBuf1, kvTileBytes);
    pipe.InitBuffer(co2Buf, CUBE_GQA_M_PAD * CUBE_GQA_HEAD_DIM * sizeof(float));         // 16 KB
    pipe.InitBuffer(qPadBuf, CUBE_GQA_M_PAD * CUBE_GQA_HEAD_DIM * sizeof(half));         // 8 KB
    pipe.InitBuffer(pPadBuf, CUBE_GQA_M_PAD * CUBE_GQA_TILE_TOK * sizeof(half));         // 2 KB
    pipe.InitBuffer(oAccBuf, CUBE_GQA_MAX_GROUPS * CUBE_GQA_HEAD_DIM * sizeof(float));   // 8 KB
    pipe.InitBuffer(ciBuf, CUBE_GQA_CI_CAP * sizeof(int32_t));                           // 2.2 KB
    pipe.InitBuffer(btBuf, CUBE_GQA_BT_CAP * sizeof(int32_t));                           // 4 KB
    pipe.InitBuffer(miscF32Buf, 3584U * sizeof(float));                                  // 14 KB
    pipe.InitBuffer(outRowBuf, CUBE_GQA_MAX_GROUPS * CUBE_GQA_HEAD_DIM * sizeof(half));  // 4 KB

    pipe.InitBuffer(qA1Buf, CUBE_GQA_M_PAD * CUBE_GQA_HEAD_DIM * sizeof(half));          // 8 KB L1
    pipe.InitBuffer(pA1Buf, CUBE_GQA_M_PAD * CUBE_GQA_TILE_TOK * sizeof(half));          // 2 KB L1
    pipe.InitBuffer(b1Buf, kvTileBytes);                                                 // 32 KB L1
    pipe.InitBuffer(a2Buf, CUBE_GQA_M_PAD * CUBE_GQA_HEAD_DIM * sizeof(half));           // 8 KB L0A
    pipe.InitBuffer(b2Buf, kvTileBytes);                                                 // 32 KB L0B
    pipe.InitBuffer(co1Buf, CUBE_GQA_M_PAD * CUBE_GQA_HEAD_DIM * sizeof(float));         // 16 KB L0C

    AscendC::LocalTensor<half> kUbArr[2] = {kUbBuf0.Get<half>(), kUbBuf1.Get<half>()};
    AscendC::LocalTensor<half> vUbArr[2] = {vUbBuf0.Get<half>(), vUbBuf1.Get<half>()};
    AscendC::LocalTensor<float> co2 = co2Buf.Get<float>();
    AscendC::LocalTensor<half> qPadUb = qPadBuf.Get<half>();
    AscendC::LocalTensor<half> pPadUb = pPadBuf.Get<half>();
    AscendC::LocalTensor<float> oAcc = oAccBuf.Get<float>();
    AscendC::LocalTensor<int32_t> ciL = ciBuf.Get<int32_t>();
    AscendC::LocalTensor<int32_t> btL = btBuf.Get<int32_t>();
    AscendC::LocalTensor<float> miscF32 = miscF32Buf.Get<float>();
    AscendC::LocalTensor<half> outRowL = outRowBuf.Get<half>();

    AscendC::LocalTensor<float> sAll = miscF32[0];      // 512 f32 (8x64)
    AscendC::LocalTensor<float> pAll = miscF32[512];    // 512 f32 (8x64)
    AscendC::LocalTensor<float> workL = miscF32[1024];  // 128 f32 (8x16)
    AscendC::LocalTensor<float> redOut = miscF32[1152]; // 64 f32 (8x8)
    AscendC::LocalTensor<float> scBuf = miscF32[1216];  // 16 f32
    AscendC::LocalTensor<float> pvAll = miscF32[1536];  // 2048 f32 (8x256, also reused as qF32Tmp!)
    // Zero pPadUb once per core (rows [numGroups..15] stay 0 forever!)
    AscendC::Duplicate<half>(pPadUb, static_cast<half>(0.0f), CUBE_GQA_M_PAD * CUBE_GQA_TILE_TOK);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::LocalTensor<half> qA1 = qA1Buf.Get<half>();
    AscendC::LocalTensor<half> pA1 = pA1Buf.Get<half>();
    AscendC::LocalTensor<half> b1 = b1Buf.Get<half>();
    AscendC::LocalTensor<half> a2 = a2Buf.Get<half>();
    AscendC::LocalTensor<half> b2 = b2Buf.Get<half>();
    AscendC::LocalTensor<float> co1 = co1Buf.Get<float>();

    // Preload block_table row ONCE into UB
    bool preloadBt = (maxTablePages <= CUBE_GQA_BT_CAP);
    if (preloadBt) {
        uint32_t alignedBt = (maxTablePages / 8U) * 8U;
        if (alignedBt > 0) {
            AscendC::DataCopy(btL, btGm, alignedBt);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
        }
        for (uint32_t p = alignedBt; p < maxTablePages; ++p) {
            btL.SetValue(p, btGm.GetValue(p));
        }
    }

    for (uint32_t task = blockIdx; task < totalTasks; task += blockNum) {
        uint32_t r = task / numKvHeads;
        uint32_t kvH = task % numKvHeads;
        uint32_t qHeadBase = kvH * numGroups;

        // 1. Burst-load compact_indices row into UB
        uint64_t ciBase = static_cast<uint64_t>(r) * ciStride0;
        uint64_t ciStartAligned = (ciBase / 8U) * 8U;
        uint32_t ciOff = static_cast<uint32_t>(ciBase - ciStartAligned);
        uint32_t ciCopyLen = ((ciOff + groups + 3U + 7U) / 8U) * 8U;
        bool useBurstCi = (ciCopyLen <= CUBE_GQA_CI_CAP) && (ciStartAligned + ciCopyLen <= totalCiElems);
        if (useBurstCi) {
            AscendC::DataCopy(ciL, ciGm[ciStartAligned], ciCopyLen);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
        }

        int64_t lPos = lposGm.GetValue(r);
        int64_t curVis = lPos + 1;
        if (curVis < 0) curVis = 0;
        if (curVis > static_cast<int64_t>(reqSeqLen)) curVis = static_cast<int64_t>(reqSeqLen);

        int32_t tailToks[3];
        bool validTail[3];
        bool anyTail = false;
        int32_t tailEnd = 0;
        for (uint32_t t = 0; t < 3U; ++t) {
            int32_t tok = useBurstCi ? ciL.GetValue(ciOff + groups + t) : ciGm.GetValue(ciBase + groups + t);
            tailToks[t] = tok;
            bool ok = (tok >= 0 && tok < static_cast<int32_t>(reqSeqLen));
            validTail[t] = ok;
            if (ok) {
                anyTail = true;
                if (tok + 1 > tailEnd) tailEnd = tok + 1;
            }
        }
        int32_t vis = anyTail
            ? tailEnd
            : static_cast<int32_t>((curVis / static_cast<int64_t>(QSA_COMPRESS_RATIO)) *
                                   static_cast<int64_t>(QSA_COMPRESS_RATIO));
        int32_t visGroups = vis / static_cast<int32_t>(QSA_COMPRESS_RATIO);

        // 2. Load Q [numGroups, 256] -> scale in FP32 -> qPadUb [16, 256] -> qA1 [16, 16, 16] in L1
        AscendC::Duplicate<half>(qPadUb, static_cast<half>(0.0f), CUBE_GQA_M_PAD * CUBE_GQA_HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::DataCopy(
            outRowL,
            qGm[(static_cast<uint64_t>(r) * numQHeads + qHeadBase) * CUBE_GQA_HEAD_DIM],
            numGroups * CUBE_GQA_HEAD_DIM);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
        for (uint32_t h = 0; h < numGroups; ++h) {
            AscendC::Cast(pvAll[h * CUBE_GQA_HEAD_DIM], outRowL[h * CUBE_GQA_HEAD_DIM], AscendC::RoundMode::CAST_NONE, CUBE_GQA_HEAD_DIM);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(pvAll, pvAll, scale, numGroups * CUBE_GQA_HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(qPadUb, pvAll, AscendC::RoundMode::CAST_NONE, numGroups * CUBE_GQA_HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
        AscendC::DataCopyParams nd2nzQ(CUBE_GQA_M_PAD, 1, 15, 0);
        for (uint32_t kf = 0; kf < 16U; ++kf) {
            AscendC::DataCopy(qA1[kf * 256U], qPadUb[kf * 16U], nd2nzQ);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID4);

        // 3. Init online softmax accumulators
        AscendC::Duplicate<float>(oAcc, 0.0f, numGroups * CUBE_GQA_HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
        float mArr[CUBE_GQA_MAX_GROUPS];
        float lArr[CUBE_GQA_MAX_GROUPS];
        for (uint32_t h = 0; h < numGroups; ++h) {
            mArr[h] = CUBE_GQA_NEG_INF;
            lArr[h] = 0.0f;
        }

        // 4. Double-buffered tile loop (packs up to 64 tokens = 16 blocks per tile, overlapping MTE2 with Cube+V)
        uint32_t j = 0;
        uint32_t tailIdx = 0;
        uint32_t bufCur = 0;
        uint32_t curNTok = 0;
        bool hasCur = false;

        // Helper lambda-equivalent: fill buffer `bIdx` with up to 64 tokens from blocks + tail
        // Prefetch tile 0
        {
            AscendC::LocalTensor<half> kU = kUbArr[0];
            AscendC::LocalTensor<half> vU = vUbArr[0];
            uint32_t nTok = 0;
            while (j < groups && nTok + QSA_COMPRESS_RATIO <= CUBE_GQA_TILE_TOK) {
                int32_t gId = useBurstCi ? ciL.GetValue(ciOff + j) : ciGm.GetValue(ciBase + j);
                ++j;
                if (gId < 0 || gId >= visGroups) continue;
                uint32_t lPage = static_cast<uint32_t>(gId) / groupsPerPage;
                uint32_t gOff = static_cast<uint32_t>(gId) % groupsPerPage;
                if (lPage >= maxTablePages) continue;
                int32_t pPage = preloadBt ? btL.GetValue(lPage) : btGm.GetValue(lPage);
                if (pPage < 0 || static_cast<uint32_t>(pPage) >= numPages) continue;
                CubeLoadBlock4(kU, vU, kGm, vGm, nTok, static_cast<uint32_t>(pPage), gOff * QSA_COMPRESS_RATIO,
                               kvH, numKvHeads, kStride0, vStride0);
                nTok += QSA_COMPRESS_RATIO;
            }
            while (j >= groups && tailIdx < 3U && nTok < CUBE_GQA_TILE_TOK) {
                uint32_t ti = tailIdx++;
                if (!validTail[ti]) continue;
                uint32_t tok = static_cast<uint32_t>(tailToks[ti]);
                uint32_t lPage = tok / pageSize;
                uint32_t tOff = tok % pageSize;
                if (lPage >= maxTablePages) continue;
                int32_t pPage = preloadBt ? btL.GetValue(lPage) : btGm.GetValue(lPage);
                if (pPage < 0 || static_cast<uint32_t>(pPage) >= numPages) continue;
                CubeLoadSingleTok(kU, vU, kGm, vGm, nTok, static_cast<uint32_t>(pPage), tOff,
                                  kvH, numKvHeads, kStride0, vStride0);
                nTok += 1U;
            }
            if (nTok > 0) {
                curNTok = nTok;
                hasCur = true;
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
            }
        }

        while (hasCur) {
            uint32_t bufNext = bufCur ^ 1U;
            uint32_t nextNTok = 0;
            bool hasNext = false;

            // Issue MTE2 prefetch for NEXT tile into bufNext BEFORE running Cube+V on bufCur!
            if (j < groups || tailIdx < 3U) {
                AscendC::LocalTensor<half> kUn = kUbArr[bufNext];
                AscendC::LocalTensor<half> vUn = vUbArr[bufNext];
                while (j < groups && nextNTok + QSA_COMPRESS_RATIO <= CUBE_GQA_TILE_TOK) {
                    int32_t gId = useBurstCi ? ciL.GetValue(ciOff + j) : ciGm.GetValue(ciBase + j);
                    ++j;
                    if (gId < 0 || gId >= visGroups) continue;
                    uint32_t lPage = static_cast<uint32_t>(gId) / groupsPerPage;
                    uint32_t gOff = static_cast<uint32_t>(gId) % groupsPerPage;
                    if (lPage >= maxTablePages) continue;
                    int32_t pPage = preloadBt ? btL.GetValue(lPage) : btGm.GetValue(lPage);
                    if (pPage < 0 || static_cast<uint32_t>(pPage) >= numPages) continue;
                    CubeLoadBlock4(kUn, vUn, kGm, vGm, nextNTok, static_cast<uint32_t>(pPage),
                                   gOff * QSA_COMPRESS_RATIO, kvH, numKvHeads, kStride0, vStride0);
                    nextNTok += QSA_COMPRESS_RATIO;
                }
                while (j >= groups && tailIdx < 3U && nextNTok < CUBE_GQA_TILE_TOK) {
                    uint32_t ti = tailIdx++;
                    if (!validTail[ti]) continue;
                    uint32_t tok = static_cast<uint32_t>(tailToks[ti]);
                    uint32_t lPage = tok / pageSize;
                    uint32_t tOff = tok % pageSize;
                    if (lPage >= maxTablePages) continue;
                    int32_t pPage = preloadBt ? btL.GetValue(lPage) : btGm.GetValue(lPage);
                    if (pPage < 0 || static_cast<uint32_t>(pPage) >= numPages) continue;
                    CubeLoadSingleTok(kUn, vUn, kGm, vGm, nextNTok, static_cast<uint32_t>(pPage), tOff,
                                      kvH, numKvHeads, kStride0, vStride0);
                    nextNTok += 1U;
                }
                if (nextNTok > 0) {
                    hasNext = true;
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(bufNext == 0 ? EVENT_ID2 : EVENT_ID3);
                }
            }

            // Wait for bufCur MTE2 -> MTE3, zero trailing rows if partial tile, then run Cube+V!
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(bufCur == 0 ? EVENT_ID2 : EVENT_ID3);
            if (curNTok < CUBE_GQA_TILE_TOK) {
                uint32_t padStart = curNTok * CUBE_GQA_HEAD_DIM;
                uint32_t padCount = (CUBE_GQA_TILE_TOK - curNTok) * CUBE_GQA_HEAD_DIM;
                AscendC::Duplicate<half>(kUbArr[bufCur][padStart], static_cast<half>(0.0f), padCount);
                AscendC::Duplicate<half>(vUbArr[bufCur][padStart], static_cast<half>(0.0f), padCount);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
            }

            CubeProcessTile64(
                kUbArr[bufCur], vUbArr[bufCur], qA1, pA1, b1, a2, b2, co1, co2, pPadUb,
                sAll, pAll, pvAll, workL, redOut, scBuf, oAcc, mArr, lArr, numGroups, curNTok);

            // Signal MTE3 finished reading bufCur so next iteration can safely overwrite bufCur with MTE2
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);

            bufCur = bufNext;
            curNTok = nextNTok;
            hasCur = hasNext;
        }

        // 5. Finalize output: normalize by 1/lArr[h] -> cast FP16 -> store to outGm
        for (uint32_t h = 0; h < numGroups; ++h) {
            AscendC::LocalTensor<float> oH = oAcc[h * CUBE_GQA_HEAD_DIM];
            if (lArr[h] > 0.0f) {
                AscendC::Muls(oH, oH, 1.0f / lArr[h], CUBE_GQA_HEAD_DIM);
            } else {
                AscendC::Duplicate<float>(oH, 0.0f, CUBE_GQA_HEAD_DIM);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(outRowL[h * CUBE_GQA_HEAD_DIM], oH, AscendC::RoundMode::CAST_NONE, CUBE_GQA_HEAD_DIM);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
        AscendC::DataCopy(
            outGm[(static_cast<uint64_t>(r) * numQHeads + qHeadBase) * CUBE_GQA_HEAD_DIM],
            outRowL,
            numGroups * CUBE_GQA_HEAD_DIM);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
    }
}

extern "C" int launch_qsa_sparse_gqa_cube_fp16(
    void* stream,
    void* query,
    void* key_cache,
    void* val_cache,
    void* compact_indices,
    void* bt_row,
    void* logical_pos,
    void* output,
    uint32_t rows,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t num_pages,
    uint32_t page_size,
    uint32_t max_table_pages,
    uint32_t groups,
    uint32_t ci_stride0,
    uint32_t req_seq_len,
    uint64_t k_stride0,
    uint64_t v_stride0,
    float scale) {
    if (rows == 0) return 0;
    if (num_kv_heads == 0 || num_q_heads == 0 || (num_q_heads % num_kv_heads) != 0) return -1;
    uint32_t num_groups = num_q_heads / num_kv_heads;
    if (num_groups == 0 || num_groups > CUBE_GQA_MAX_GROUPS) return -1;
    if ((page_size % QSA_COMPRESS_RATIO) != 0 || groups == 0 || groups > 512U) return -1;
    uint32_t totalTasks = rows * num_kv_heads;
    uint32_t blockDim = totalTasks < MAX_310P_CORES ? totalTasks : MAX_310P_CORES;
    qsa_sparse_gqa_cube_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(query),
        reinterpret_cast<uint8_t*>(key_cache),
        reinterpret_cast<uint8_t*>(val_cache),
        reinterpret_cast<uint8_t*>(compact_indices),
        reinterpret_cast<uint8_t*>(bt_row),
        reinterpret_cast<uint8_t*>(logical_pos),
        reinterpret_cast<uint8_t*>(output),
        rows,
        num_q_heads,
        num_kv_heads,
        num_pages,
        page_size,
        max_table_pages,
        groups,
        ci_stride0,
        req_seq_len,
        k_stride0,
        v_stride0,
        scale);
    return 0;
}

// ===========================================================================
// Kernel 8: Fused GDN Prefill FwdH + FwdO (dav-m200 Cube Mmad + L1-Resident H)
//   Adapts vllm-ascend#17640 dav-m200 optimizations and fuses FwdH + FwdO into
//   a single kernel so:
//     - Recurrent state H [128, 128] stays PERMANENTLY resident in L1 across all
//       chunks (both FP32 master accumulator and FP16 Cube operand -> zero FP16
//       accumulation drift AND zero intermediate h [num_chunks, H, 128, 128] GM
//       writes/reads!).
//     - v_new and v_upd stay in L1 (zero intermediate v_new GM writes/reads!).
//     - Hand-rolled UB->L1 zN staging avoids dav-m200 Nd2NzParams emulation.
//     - All vector ops (causal decay mask, v_new, o_inter*exp(g)+o_intra, H update)
//       run NZ-native in UB without unnecessary deformats.
//     - Final output O is written directly in [totalTokens, numVHeads, 128] layout
//       (zero post-kernel transpose or unpad!).
// ===========================================================================

namespace {

constexpr uint32_t GDN_HO_CHUNK = 64;
constexpr uint32_t GDN_HO_DIM = 128;
constexpr uint32_t GDN_HO_CHUNK_ELEMS = GDN_HO_CHUNK * GDN_HO_DIM;       // 8192
constexpr uint32_t GDN_HO_ATTN_ELEMS = GDN_HO_CHUNK * GDN_HO_CHUNK;      // 4096
constexpr uint32_t GDN_HO_STATE_ELEMS = GDN_HO_DIM * GDN_HO_DIM;         // 16384
constexpr uint32_t GDN_HO_STATE_HALF = GDN_HO_STATE_ELEMS / 2;           // 8192

// L1 byte layout (total 192 KB << 1024 KB on dav-m200):
constexpr uint32_t GDN_L1_H_F16_OFF   = 0;           // 32 KB: zN(128,128) fp16
constexpr uint32_t GDN_L1_H_F32_OFF   = 32 * 1024;   // 64 KB: zN(128,128) fp32
constexpr uint32_t GDN_L1_W_OFF       = 96 * 1024;   // 16 KB: zN(64,128)  fp16
constexpr uint32_t GDN_L1_Q_OFF       = 112 * 1024;  // 16 KB: zN(64,128)  fp16
constexpr uint32_t GDN_L1_K_OFF       = 128 * 1024;  // 16 KB: zN(64,128)  fp16
constexpr uint32_t GDN_L1_VNEW_OFF    = 144 * 1024;  // 16 KB: zN(64,128)  fp16
constexpr uint32_t GDN_L1_VUPD_OFF    = 160 * 1024;  // 16 KB: zN(64,128)  fp16
constexpr uint32_t GDN_L1_ATTN_OFF    = 176 * 1024;  //  8 KB: zN(64,64)   fp16
constexpr uint32_t GDN_L1_TOTAL_BYTES = 184 * 1024;

// Hand-rolled GM -> UB -> L1 zN(64, 128) staging (avoids 26-42x slow Nd2NzParams on dav-m200).
__aicore__ inline void GdnLoad64x128ToL1Zn(
    AscendC::LocalTensor<half>& l1Dst,
    AscendC::GlobalTensor<half>& gmSrc,
    uint64_t gmOff,
    AscendC::LocalTensor<half>& ubHalf) {
    AscendC::DataCopy(ubHalf, gmSrc[gmOff], GDN_HO_CHUNK_ELEMS);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);

    AscendC::DataCopyParams nd2nz(GDN_HO_CHUNK, 1, (GDN_HO_DIM / 16U) - 1U, 0);
    for (uint32_t nf = 0; nf < (GDN_HO_DIM / 16U); ++nf) {
        AscendC::DataCopy(l1Dst[nf * (GDN_HO_CHUNK * 16U)], ubHalf[nf * 16U], nd2nz);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
}

// Single-tile L1 -> L0A/L0B -> Cube Mmad -> L0C -> UB (NZ FP32).
template <bool A_TRANS, bool B_TRANS>
__aicore__ inline void GdnHandMmadL1ToUbNz(
    AscendC::LocalTensor<float>& ubOutNz,
    AscendC::LocalTensor<half>& l1A,
    AscendC::LocalTensor<half>& l1B,
    AscendC::LocalTensor<half>& l0a,
    AscendC::LocalTensor<half>& l0b,
    AscendC::LocalTensor<float>& l0c,
    uint32_t m,
    uint32_t n,
    uint32_t k) {
    const uint32_t mF = m / 16U;
    const uint32_t nF = n / 16U;
    const uint32_t kF = k / 16U;

    // L1 -> L0A (zZ)
    {
        AscendC::LoadData2DParams p;
        p.startIndex = 0;
        p.sid = 0;
        p.dstGap = 0;
        p.addrMode = 0;
        if constexpr (A_TRANS) {
            p.repeatTimes = static_cast<uint16_t>(mF * kF);
            p.srcStride = 1;
            p.ifTranspose = true;
            AscendC::LoadData(l0a, l1A, p);
        } else {
            p.repeatTimes = static_cast<uint16_t>(kF);
            p.srcStride = static_cast<uint16_t>(mF);
            p.ifTranspose = false;
            const uint32_t dstRowStride = kF * 256U;
            for (uint32_t i = 0; i < mF; ++i) {
                AscendC::LoadData(l0a[i * dstRowStride], l1A[i * 256U], p);
            }
        }
    }
    // L1 -> L0B (nZ)
    {
        AscendC::LoadData2DParams p;
        p.startIndex = 0;
        p.sid = 0;
        p.dstGap = 0;
        p.addrMode = 0;
        if constexpr (B_TRANS) {
            p.repeatTimes = static_cast<uint16_t>(kF * nF);
            p.srcStride = 1;
            p.ifTranspose = false;
            AscendC::LoadData(l0b, l1B, p);
        } else {
            p.repeatTimes = static_cast<uint16_t>(nF);
            p.srcStride = static_cast<uint16_t>(kF);
            p.ifTranspose = true;
            const uint32_t dstRowStride = nF * 256U;
            for (uint32_t i = 0; i < kF; ++i) {
                AscendC::LoadData(l0b[i * dstRowStride], l1B[i * 256U], p);
            }
        }
    }

    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);

    AscendC::MmadParams mp;
    mp.m = static_cast<uint16_t>(m);
    mp.n = static_cast<uint16_t>(n);
    mp.k = static_cast<uint16_t>(k);
    mp.unitFlag = 0;
    mp.cmatrixInitVal = true;
    mp.cmatrixSource = false;
    AscendC::Mmad(l0c, l0a, l0b, mp);

    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::M_V>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::M_V>(EVENT_ID1);

    AscendC::DataCopyParams cp;
    cp.blockCount = static_cast<uint16_t>(nF);
    cp.blockLen = static_cast<uint16_t>(mF);
    cp.srcStride = 0;
    cp.dstStride = 0;
    AscendC::DataCopyEnhancedParams eh;
    eh.blockMode = AscendC::BlockMode::BLOCK_MODE_MATRIX;
    AscendC::DataCopy(ubOutNz, l0c, cp, eh);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::SetFlag<AscendC::HardEvent::V_M>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_M>(EVENT_ID1);
}

// Build persistent causal lower-triangular mask (i >= j) in zN(64, 64) FP32.
__aicore__ inline void GdnInitCausalMask64Nz(AscendC::LocalTensor<float>& maskNz) {
    AscendC::Duplicate<float>(maskNz, 0.0f, GDN_HO_ATTN_ELEMS);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    for (uint32_t nf = 0; nf < 4U; ++nf) {
        for (uint32_t mf = 0; mf < 4U; ++mf) {
            uint32_t base = (nf * 4U + mf) * 256U;
            if (mf > nf) {
                for (uint32_t idx = 0; idx < 256U; ++idx) {
                    maskNz.SetValue(base + idx, 1.0f);
                }
            } else if (mf == nf) {
                for (uint32_t r = 0; r < 16U; ++r) {
                    for (uint32_t c = 0; c <= r; ++c) {
                        maskNz.SetValue(base + r * 16U + c, 1.0f);
                    }
                }
            }
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
}

// Broadcast a 64-element row vector vec[0..63] into zN(64, cols) where cols is 64 or 128.
// Uses 2-instruction hardware Brcb instead of software-emulated Broadcast<float,2,1>.
__aicore__ inline void GdnBroadcastRowVecToNz(
    AscendC::LocalTensor<float>& dstNz,
    AscendC::LocalTensor<float>& vec64,
    AscendC::LocalTensor<uint8_t>& shareTmp,
    uint32_t nFracs) {
    (void)shareTmp;
    AscendC::Brcb(dstNz[0], vec64, 8, AscendC::BrcbRepeatParams(2, 16));
    AscendC::Brcb(dstNz[8], vec64, 8, AscendC::BrcbRepeatParams(2, 16));
    AscendC::PipeBarrier<PIPE_V>();
    constexpr uint32_t FRUN = GDN_HO_CHUNK * 16U;
    for (uint32_t nf = 1U; nf < nFracs; ++nf) {
        AscendC::DataCopy(dstNz[nf * FRUN], dstNz, FRUN);
    }
    AscendC::PipeBarrier<PIPE_V>();
}

}  // namespace

extern "C" __global__ __aicore__ void gdn_chunk_fwd_ho_fp16_kernel(
    __gm__ uint8_t* qPtr,
    __gm__ uint8_t* kPtr,
    __gm__ uint8_t* wPtr,
    __gm__ uint8_t* uPtr,
    __gm__ uint8_t* gPtr,
    __gm__ uint8_t* initStatePtr,
    __gm__ uint8_t* seqInfoPtr,
    __gm__ uint8_t* chunkMapPtr,
    __gm__ uint8_t* outPtr,
    __gm__ uint8_t* finalStatePtr,
    uint32_t totalTokens,
    uint32_t numSeqs,
    uint32_t numChunks,
    uint32_t numKHeads,
    uint32_t numVHeads,
    uint32_t hasInitState,
    uint32_t initStateIsFp32,
    uint32_t outputFinalState,
    float scale) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint32_t totalTasks = numSeqs * numVHeads;
    if (blockIdx >= totalTasks) return;

    uint32_t groupSize = numVHeads / numKHeads;
    uint64_t tPad = static_cast<uint64_t>(numChunks) * GDN_HO_CHUNK;

    AscendC::GlobalTensor<half> qGm;
    AscendC::GlobalTensor<half> kGm;
    AscendC::GlobalTensor<half> wGm;
    AscendC::GlobalTensor<half> uGm;
    AscendC::GlobalTensor<float> gGm;
    AscendC::GlobalTensor<half> initF16Gm;
    AscendC::GlobalTensor<float> initF32Gm;
    AscendC::GlobalTensor<int32_t> seqInfoGm;
    AscendC::GlobalTensor<int32_t> chunkMapGm;
    AscendC::GlobalTensor<half> outGm;
    AscendC::GlobalTensor<float> finalStateGm;

    qGm.SetGlobalBuffer((__gm__ half*)qPtr, static_cast<uint64_t>(numKHeads) * tPad * GDN_HO_DIM);
    kGm.SetGlobalBuffer((__gm__ half*)kPtr, static_cast<uint64_t>(numKHeads) * tPad * GDN_HO_DIM);
    wGm.SetGlobalBuffer((__gm__ half*)wPtr, static_cast<uint64_t>(numVHeads) * tPad * GDN_HO_DIM);
    uGm.SetGlobalBuffer((__gm__ half*)uPtr, static_cast<uint64_t>(numVHeads) * tPad * GDN_HO_DIM);
    gGm.SetGlobalBuffer((__gm__ float*)gPtr, static_cast<uint64_t>(numVHeads) * tPad);
    if (hasInitState) {
        if (initStateIsFp32) {
            initF32Gm.SetGlobalBuffer((__gm__ float*)initStatePtr,
                                      static_cast<uint64_t>(totalTasks) * GDN_HO_STATE_ELEMS);
        } else {
            initF16Gm.SetGlobalBuffer((__gm__ half*)initStatePtr,
                                      static_cast<uint64_t>(totalTasks) * GDN_HO_STATE_ELEMS);
        }
    }
    seqInfoGm.SetGlobalBuffer((__gm__ int32_t*)seqInfoPtr, static_cast<uint64_t>(numSeqs) * 2U);
    chunkMapGm.SetGlobalBuffer((__gm__ int32_t*)chunkMapPtr, static_cast<uint64_t>(numChunks) * 2U);
    outGm.SetGlobalBuffer((__gm__ half*)outPtr, static_cast<uint64_t>(totalTokens) * numVHeads * GDN_HO_DIM);
    if (outputFinalState) {
        finalStateGm.SetGlobalBuffer((__gm__ float*)finalStatePtr,
                                     static_cast<uint64_t>(totalTasks) * GDN_HO_STATE_ELEMS);
    }

    AscendC::TPipe pipe;
    // UB buffers (~194 KB total <= 248 KB)
    AscendC::TBuf<AscendC::TPosition::CO2> ubStageBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubMaskBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubWorkBBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubWorkCBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubHalfABuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubHalfBBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBrcTmpBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubVecBuf;

    // L1 / L0A / L0B / L0C
    AscendC::TBuf<AscendC::TPosition::A1> l1PoolBuf;
    AscendC::TBuf<AscendC::TPosition::A2> l0aBuf;
    AscendC::TBuf<AscendC::TPosition::B2> l0bBuf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0cBuf;

    pipe.InitBuffer(ubStageBuf, GDN_HO_STATE_ELEMS * sizeof(float));   // 64 KB
    pipe.InitBuffer(ubMaskBuf, GDN_HO_ATTN_ELEMS * sizeof(float));     // 16 KB
    pipe.InitBuffer(ubWorkBBuf, GDN_HO_CHUNK_ELEMS * sizeof(float));   // 32 KB
    pipe.InitBuffer(ubWorkCBuf, GDN_HO_CHUNK_ELEMS * sizeof(float));   // 32 KB
    pipe.InitBuffer(ubHalfABuf, GDN_HO_CHUNK_ELEMS * sizeof(half));    // 16 KB
    pipe.InitBuffer(ubHalfBBuf, GDN_HO_CHUNK_ELEMS * sizeof(half));    // 16 KB
    pipe.InitBuffer(ubBrcTmpBuf, 16 * 1024);                           // 16 KB
    pipe.InitBuffer(ubVecBuf, 1024);                                   //  1 KB (g, expG, expDec, sc)

    pipe.InitBuffer(l1PoolBuf, GDN_L1_TOTAL_BYTES);                    // 184 KB L1
    pipe.InitBuffer(l0aBuf, GDN_HO_CHUNK_ELEMS * sizeof(half));        //  16 KB L0A
    pipe.InitBuffer(l0bBuf, GDN_HO_STATE_ELEMS * sizeof(half));        //  32 KB L0B
    pipe.InitBuffer(l0cBuf, GDN_HO_STATE_ELEMS * sizeof(float));       //  64 KB L0C

    AscendC::LocalTensor<float> ubStage = ubStageBuf.Get<float>();
    AscendC::LocalTensor<float> ubMaskNz = ubMaskBuf.Get<float>();
    AscendC::LocalTensor<float> ubWorkB = ubWorkBBuf.Get<float>();
    AscendC::LocalTensor<float> ubWorkC = ubWorkCBuf.Get<float>();
    AscendC::LocalTensor<half> ubHalfA = ubHalfABuf.Get<half>();
    AscendC::LocalTensor<half> ubHalfB = ubHalfBBuf.Get<half>();
    AscendC::LocalTensor<uint8_t> ubBrcTmp = ubBrcTmpBuf.Get<uint8_t>();
    AscendC::LocalTensor<float> ubVec = ubVecBuf.Get<float>();

    AscendC::LocalTensor<float> gUb = ubVec[0];           // 64 f32
    AscendC::LocalTensor<float> expGUb = ubVec[64];       // 64 f32
    AscendC::LocalTensor<float> expDecUb = ubVec[128];    // 64 f32
    AscendC::LocalTensor<float> scUb = ubVec[192];        // 64 f32

    AscendC::LocalTensor<half> l1HF16 = l1PoolBuf.GetWithOffset<half>(GDN_HO_STATE_ELEMS, GDN_L1_H_F16_OFF);
    AscendC::LocalTensor<float> l1HF32 = l1PoolBuf.GetWithOffset<float>(GDN_HO_STATE_ELEMS, GDN_L1_H_F32_OFF);
    AscendC::LocalTensor<half> l1W = l1PoolBuf.GetWithOffset<half>(GDN_HO_CHUNK_ELEMS, GDN_L1_W_OFF);
    AscendC::LocalTensor<half> l1Q = l1PoolBuf.GetWithOffset<half>(GDN_HO_CHUNK_ELEMS, GDN_L1_Q_OFF);
    AscendC::LocalTensor<half> l1K = l1PoolBuf.GetWithOffset<half>(GDN_HO_CHUNK_ELEMS, GDN_L1_K_OFF);
    AscendC::LocalTensor<half> l1VNew = l1PoolBuf.GetWithOffset<half>(GDN_HO_CHUNK_ELEMS, GDN_L1_VNEW_OFF);
    AscendC::LocalTensor<half> l1VUpd = l1PoolBuf.GetWithOffset<half>(GDN_HO_CHUNK_ELEMS, GDN_L1_VUPD_OFF);
    AscendC::LocalTensor<half> l1Attn = l1PoolBuf.GetWithOffset<half>(GDN_HO_ATTN_ELEMS, GDN_L1_ATTN_OFF);

    AscendC::LocalTensor<half> l0a = l0aBuf.Get<half>();
    AscendC::LocalTensor<half> l0b = l0bBuf.Get<half>();
    AscendC::LocalTensor<float> l0c = l0cBuf.Get<float>();

    GdnInitCausalMask64Nz(ubMaskNz);

    for (uint32_t task = blockIdx; task < totalTasks; task += blockNum) {
        uint32_t seqIdx = task / numVHeads;
        uint32_t hv = task % numVHeads;
        uint32_t hk = hv / groupSize;

        int32_t cStartI = seqInfoGm.GetValue(static_cast<uint64_t>(seqIdx) * 2U);
        int32_t cEndI = seqInfoGm.GetValue(static_cast<uint64_t>(seqIdx) * 2U + 1U);
        uint32_t cStart = cStartI > 0 ? static_cast<uint32_t>(cStartI) : 0U;
        uint32_t cEnd = cEndI > cStartI ? static_cast<uint32_t>(cEndI) : cStart;

        uint64_t stateBase = static_cast<uint64_t>(task) * GDN_HO_STATE_ELEMS;

        // 1. Seed L1-resident H (both FP32 master and FP16 Cube copy) in zN(128, 128)
        if (!hasInitState) {
            AscendC::Duplicate<float>(ubWorkB, 0.0f, GDN_HO_STATE_HALF);
            AscendC::Duplicate<half>(ubHalfA, static_cast<half>(0.0f), GDN_HO_STATE_HALF);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::DataCopy(l1HF32[0], ubWorkB, GDN_HO_STATE_HALF);
            AscendC::DataCopy(l1HF32[GDN_HO_STATE_HALF], ubWorkB, GDN_HO_STATE_HALF);
            AscendC::DataCopy(l1HF16[0], ubHalfA, GDN_HO_STATE_HALF);
            AscendC::DataCopy(l1HF16[GDN_HO_STATE_HALF], ubHalfA, GDN_HO_STATE_HALF);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID2);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        } else {
            // Load [128, 128] ND in two 64-row halves -> pack into zN(128, 128) in L1
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            for (uint32_t rowHalf = 0; rowHalf < 2U; ++rowHalf) {
                uint64_t srcOff = stateBase + static_cast<uint64_t>(rowHalf) * GDN_HO_STATE_HALF;
                if (initStateIsFp32) {
                    AscendC::DataCopy(ubWorkB, initF32Gm[srcOff], GDN_HO_STATE_HALF);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                } else {
                    AscendC::DataCopy(ubHalfA, initF16Gm[srcOff], GDN_HO_STATE_HALF);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                    AscendC::Cast(ubWorkB, ubHalfA, AscendC::RoundMode::CAST_NONE, GDN_HO_STATE_HALF);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                // ND [64, 128] FP32 -> zN(64, 128) FP32 in ubStage[0..8191]
                AscendC::DataCopyParams pNd2NzF32(GDN_HO_CHUNK, 2, 14, 0);
                for (uint32_t nf = 0; nf < 8U; ++nf) {
                    AscendC::DataCopy(ubStage[nf * 1024U], ubWorkB[nf * 16U], pNd2NzF32);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(ubHalfA, ubStage, AscendC::RoundMode::CAST_NONE, GDN_HO_STATE_HALF);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);

                // Write 8 column-panels into L1 zN(128,128): rowHalf=0 -> offset 0, rowHalf=1 -> offset 1024
                AscendC::DataCopyParams pH32(8, 128, 0, 128);
                AscendC::DataCopyParams pH16(8, 64, 0, 64);
                AscendC::DataCopy(l1HF32[rowHalf * 1024U], ubStage, pH32);
                AscendC::DataCopy(l1HF16[rowHalf * 1024U], ubHalfA, pH16);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID2);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            }
        }

        // 2. Sequential chunk recurrence (H stays in L1 across all chunks!)
        for (uint32_t c = cStart; c < cEnd; ++c) {
            int32_t srcStartI = chunkMapGm.GetValue(static_cast<uint64_t>(c) * 2U);
            int32_t validLenI = chunkMapGm.GetValue(static_cast<uint64_t>(c) * 2U + 1U);
            uint32_t srcStart = srcStartI > 0 ? static_cast<uint32_t>(srcStartI) : 0U;
            uint32_t validLen = validLenI > 0 ? static_cast<uint32_t>(validLenI) : 0U;
            if (validLen > GDN_HO_CHUNK) validLen = GDN_HO_CHUNK;

            uint64_t qkOff = (static_cast<uint64_t>(hk) * numChunks + c) * GDN_HO_CHUNK_ELEMS;
            uint64_t wuOff = (static_cast<uint64_t>(hv) * numChunks + c) * GDN_HO_CHUNK_ELEMS;
            uint64_t gOff = (static_cast<uint64_t>(hv) * numChunks + c) * GDN_HO_CHUNK;

            // Load g[0..63] FP32 into UB
            AscendC::DataCopy(gUb, gGm[gOff], GDN_HO_CHUNK);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);

            // Compute g_last = g[63] (= g[validLen-1] because wy_prep pads g with runningG),
            // expG = exp(min(g, 20)), expDec = exp(min(g_last - g, 20)), decayScale = exp(min(g_last, 20))
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
            float gLast = gUb.GetValue(GDN_HO_CHUNK - 1U);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);

            AscendC::Mins(expGUb, gUb, 20.0f, GDN_HO_CHUNK);
            AscendC::Duplicate<float>(scUb, gLast, GDN_HO_CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(expGUb, expGUb, GDN_HO_CHUNK);
            AscendC::Sub(expDecUb, scUb, gUb, GDN_HO_CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(expDecUb, expDecUb, 20.0f, GDN_HO_CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(expDecUb, expDecUb, GDN_HO_CHUNK);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
            float hDecayScale = expGUb.GetValue(GDN_HO_CHUNK - 1U);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);

            // Stage W, Q, K from GM -> L1 in zN(64, 128)
            GdnLoad64x128ToL1Zn(l1W, wGm, wuOff, ubHalfA);
            GdnLoad64x128ToL1Zn(l1Q, qGm, qkOff, ubHalfA);
            GdnLoad64x128ToL1Zn(l1K, kGm, qkOff, ubHalfA);

            // --- CUBE 1: v_work = W @ H ([64, 128] @ [128, 128] -> ubStage zN(64,128) FP32) ---
            GdnHandMmadL1ToUbNz<false, false>(
                ubStage, l1W, l1HF16, l0a, l0b, l0c, GDN_HO_CHUNK, GDN_HO_DIM, GDN_HO_DIM);

            // --- VEC 1: v_new = U - v_work (NZ-native) -> L1_VNEW; v_upd = v_new * exp(g_last - g) -> L1_VUPD ---
            AscendC::DataCopy(ubHalfA, uGm[wuOff], GDN_HO_CHUNK_ELEMS);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
            // Convert U from ND [64, 128] -> zN(64, 128) in ubHalfB
            {
                AscendC::DataCopyParams pU(GDN_HO_CHUNK, 1, 7, 0);
                for (uint32_t nf = 0; nf < 8U; ++nf) {
                    AscendC::DataCopy(ubHalfB[nf * 1024U], ubHalfA[nf * 16U], pU);
                }
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(ubWorkB, ubHalfB, AscendC::RoundMode::CAST_NONE, GDN_HO_CHUNK_ELEMS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub(ubWorkB, ubWorkB, ubStage, GDN_HO_CHUNK_ELEMS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(ubHalfA, ubWorkB, AscendC::RoundMode::CAST_NONE, GDN_HO_CHUNK_ELEMS);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
            AscendC::DataCopy(l1VNew, ubHalfA, GDN_HO_CHUNK_ELEMS);

            GdnBroadcastRowVecToNz(ubWorkC, expDecUb, ubBrcTmp, 8U);
            AscendC::Mul(ubWorkB, ubWorkB, ubWorkC, GDN_HO_CHUNK_ELEMS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(ubHalfB, ubWorkB, AscendC::RoundMode::CAST_NONE, GDN_HO_CHUNK_ELEMS);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
            AscendC::DataCopy(l1VUpd, ubHalfB, GDN_HO_CHUNK_ELEMS);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID3);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);

            // --- CUBE 2: o_inter = Q @ H ([64, 128] @ [128, 128] -> ubStage zN(64,128) FP32) ---
            GdnHandMmadL1ToUbNz<false, false>(
                ubStage, l1Q, l1HF16, l0a, l0b, l0c, GDN_HO_CHUNK, GDN_HO_DIM, GDN_HO_DIM);
            // Save o_inter * exp(g) into ubWorkB (zN(64, 128) FP32)
            GdnBroadcastRowVecToNz(ubWorkC, expGUb, ubBrcTmp, 8U);
            AscendC::Mul(ubWorkB, ubStage, ubWorkC, GDN_HO_CHUNK_ELEMS);
            AscendC::PipeBarrier<PIPE_V>();

            // --- CUBE 3: qk = Q @ K^T ([64, 128] @ [128, 64] -> ubStage zN(64,64) FP32) ---
            GdnHandMmadL1ToUbNz<false, true>(
                ubStage, l1Q, l1K, l0a, l0b, l0c, GDN_HO_CHUNK, GDN_HO_CHUNK, GDN_HO_DIM);

            // --- VEC 2: A = tril(qk * exp(min(g_i - g_j, 0))) in zN(64, 64) -> L1_ATTN ---
            // gCol in ubWorkC[0..4095], gRow in ubWorkC[4096..8191]
            {
                AscendC::LocalTensor<float> gColNz = ubWorkC[0];
                AscendC::LocalTensor<float> gRowNz = ubWorkC[GDN_HO_ATTN_ELEMS];
                GdnBroadcastRowVecToNz(gColNz, gUb, ubBrcTmp, 4U);
                for (uint32_t nf = 0; nf < 4U; ++nf) {
                    uint32_t d[2] = {GDN_HO_CHUNK, 16U};
                    uint32_t s[2] = {1U, 16U};
                    AscendC::Broadcast<float, 2, 0>(gRowNz[nf * 1024U], gUb[nf * 16U], d, s, ubBrcTmp);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Sub(gColNz, gColNz, gRowNz, GDN_HO_ATTN_ELEMS);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mins(gColNz, gColNz, 0.0f, GDN_HO_ATTN_ELEMS);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(gColNz, gColNz, GDN_HO_ATTN_ELEMS);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(gColNz, gColNz, ubMaskNz, GDN_HO_ATTN_ELEMS);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(ubStage, ubStage, gColNz, GDN_HO_ATTN_ELEMS);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(ubHalfA, ubStage, AscendC::RoundMode::CAST_NONE, GDN_HO_ATTN_ELEMS);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
                AscendC::DataCopy(l1Attn, ubHalfA, GDN_HO_ATTN_ELEMS);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID3);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            }

            // --- CUBE 4: o_intra = A @ v_new ([64, 64] @ [64, 128] -> ubStage zN(64,128) FP32) ---
            GdnHandMmadL1ToUbNz<false, false>(
                ubStage, l1Attn, l1VNew, l0a, l0b, l0c, GDN_HO_CHUNK, GDN_HO_DIM, GDN_HO_CHUNK);

            // --- VEC 3: o = (o_intra + o_inter * exp(g)) * scale -> deformat ND -> store directly to [T, Hv, 128] ---
            AscendC::Add(ubStage, ubStage, ubWorkB, GDN_HO_CHUNK_ELEMS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(ubStage, ubStage, scale, GDN_HO_CHUNK_ELEMS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(ubHalfA, ubStage, AscendC::RoundMode::CAST_NONE, GDN_HO_CHUNK_ELEMS);
            AscendC::PipeBarrier<PIPE_V>();
            if (validLen > 0) {
                AscendC::DataCopyParams pNz2Nd(static_cast<uint16_t>(validLen), 1, 0, 7);
                for (uint32_t nf = 0; nf < 8U; ++nf) {
                    AscendC::DataCopy(ubHalfB[nf * 16U], ubHalfA[nf * 1024U], pNz2Nd);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
                uint64_t outOff = (static_cast<uint64_t>(srcStart) * numVHeads + hv) * GDN_HO_DIM;
                if (numVHeads == 1U) {
                    AscendC::DataCopy(outGm[outOff], ubHalfB, validLen * GDN_HO_DIM);
                } else {
                    AscendC::DataCopyParams pOut(
                        static_cast<uint16_t>(validLen),
                        static_cast<uint16_t>(GDN_HO_DIM / 16U),
                        0,
                        static_cast<uint16_t>((numVHeads - 1U) * (GDN_HO_DIM / 16U)));
                    AscendC::DataCopy(outGm[outOff], ubHalfB, pOut);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            }

            // --- CUBE 5: dh = K^T @ v_upd ([128, 64] @ [64, 128] -> ubStage zN(128,128) FP32, 64 KB) ---
            GdnHandMmadL1ToUbNz<true, false>(
                ubStage, l1K, l1VUpd, l0a, l0b, l0c, GDN_HO_DIM, GDN_HO_DIM, GDN_HO_CHUNK);

            // --- VEC 4: H_f32 = H_f32 * exp(g_last) + dh; H_f16 = Cast(H_f32) in L1 (two 32KB halves) ---
            for (uint32_t halfIdx = 0; halfIdx < 2U; ++halfIdx) {
                uint32_t hOff = halfIdx * GDN_HO_STATE_HALF;
                AscendC::DataCopy(ubWorkB, l1HF32[hOff], GDN_HO_STATE_HALF);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_V>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_V>(EVENT_ID4);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID4);

                AscendC::Muls(ubWorkB, ubWorkB, hDecayScale, GDN_HO_STATE_HALF);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(ubWorkB, ubWorkB, ubStage[hOff], GDN_HO_STATE_HALF);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(ubHalfA, ubWorkB, AscendC::RoundMode::CAST_NONE, GDN_HO_STATE_HALF);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);

                AscendC::DataCopy(l1HF32[hOff], ubWorkB, GDN_HO_STATE_HALF);
                AscendC::DataCopy(l1HF16[hOff], ubHalfA, GDN_HO_STATE_HALF);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID4);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
        }

        // 3. Store final state [128, 128] ND FP32 if requested
        if (outputFinalState) {
            for (uint32_t rowHalf = 0; rowHalf < 2U; ++rowHalf) {
                AscendC::DataCopyParams pExtract(8, 128, 128, 0);
                AscendC::DataCopy(ubStage, l1HF32[rowHalf * 1024U], pExtract);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_V>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_V>(EVENT_ID4);

                AscendC::DataCopyParams pNz2NdF32(GDN_HO_CHUNK, 2, 0, 14);
                for (uint32_t nf = 0; nf < 8U; ++nf) {
                    AscendC::DataCopy(ubWorkB[nf * 16U], ubStage[nf * 1024U], pNz2NdF32);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                AscendC::DataCopy(finalStateGm[stateBase + static_cast<uint64_t>(rowHalf) * GDN_HO_STATE_HALF],
                                  ubWorkB, GDN_HO_STATE_HALF);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID4);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
            }
        }
    }
}

extern "C" int launch_gdn_chunk_fwd_ho_fp16(
    void* stream,
    void* q_kernel,
    void* k_kernel,
    void* w_kernel,
    void* u_kernel,
    void* g_kernel,
    void* init_state,
    void* seq_info,
    void* chunk_map,
    void* out,
    void* final_state,
    uint32_t total_tokens,
    uint32_t num_seqs,
    uint32_t num_chunks,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t has_init_state,
    uint32_t init_state_is_fp32,
    uint32_t output_final_state,
    float scale) {
    if (num_seqs == 0 || num_v_heads == 0 || num_k_heads == 0) return 0;
    if ((num_v_heads % num_k_heads) != 0) return -1;
    uint32_t totalTasks = num_seqs * num_v_heads;
    uint32_t blockDim = totalTasks < MAX_310P_CORES ? totalTasks : MAX_310P_CORES;
    gdn_chunk_fwd_ho_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q_kernel),
        reinterpret_cast<uint8_t*>(k_kernel),
        reinterpret_cast<uint8_t*>(w_kernel),
        reinterpret_cast<uint8_t*>(u_kernel),
        reinterpret_cast<uint8_t*>(g_kernel),
        reinterpret_cast<uint8_t*>(init_state),
        reinterpret_cast<uint8_t*>(seq_info),
        reinterpret_cast<uint8_t*>(chunk_map),
        reinterpret_cast<uint8_t*>(out),
        reinterpret_cast<uint8_t*>(final_state),
        total_tokens,
        num_seqs,
        num_chunks,
        num_k_heads,
        num_v_heads,
        has_init_state,
        init_state_is_fp32,
        output_final_state,
        scale);
    return 0;
}

// ===========================================================================
// Kernel 9: Ultra-Fast QSA Prefill Indexer Reduce + Hardware Binary-Search
//           Threshold Top-512 (dav-m200 CompareScalar + GatherMask vreduce)
//   Replaces 512-block RpSort16/scalar-hit loop (102 ms/L @ 74K) with:
//     1. 2048-block (4 KB) double-buffered burst reduction across all heads
//        into UB-resident sumAllF16[0..mAligned-1] (covers up to M=32768 = 131K!).
//     2. Bit-exact FP16 binary search (<=15 steps over monotonic uint16 bits)
//        using hardware CompareScalar + GatherMask(rsvdCnt) — ZERO scalar
//        popcount loop, immune to tie-storms on repeated prompts!
//     3. Single sparse bitmask scan emitting exact 512 winners + residual tails.
// ===========================================================================

namespace {

constexpr uint32_t IDX2_MAX_M = 32768;
constexpr uint32_t IDX2_TILE_M = 2048;
constexpr uint32_t IDX2_CHUNK_M = 16384;   // <= 128 repeats of 128 halfs (fits vreduce uint8 repeatTimes)
constexpr uint32_t IDX2_GATHER_STEP = 4096;  // 32 repeats: allows shrinking up to 12288 survivors even at M=32768!
constexpr uint32_t IDX2_BITMASK_U32 = IDX2_MAX_M / 32;  // 1024 uint32 = 4 KB

__aicore__ inline uint16_t HalfToU16(half h) {
    union {
        half hv;
        uint16_t uv;
    } u;
    u.hv = h;
    return u.uv;
}

__aicore__ inline half U16ToHalf(uint16_t bits) {
    union {
        half hv;
        uint16_t uv;
    } u;
    u.uv = bits;
    return u.hv;
}

__aicore__ inline uint64_t CountGtF16(
    AscendC::LocalTensor<half>& srcF16,
    AscendC::LocalTensor<half>& dstF16,
    AscendC::LocalTensor<uint8_t>& cmpMaskU8,
    AscendC::LocalTensor<uint16_t>& cmpMaskU16,
    half thresh,
    uint32_t nAligned,
    uint32_t& dstLenOut) {
    uint64_t totalCnt = 0;
    uint32_t dstOff = 0;
    const half negOneH = static_cast<half>(-1.0f);
    // Skip Duplicate pre-fill when activeN <= 1024 (already tiny, no need to shrink further!)
    const bool allowShrink = (nAligned > 1024U);
    if (allowShrink) {
        uint32_t preFillLen = (nAligned < IDX2_CHUNK_M) ? nAligned : IDX2_CHUNK_M;
        AscendC::Duplicate<half>(dstF16, negOneH, preFillLen);
    }
    // For half (128 elems/repeat -> 16B = 8 uint16 mask/repeat), src1RepeatStride = 8 advances mask per repeat!
    AscendC::GatherMaskParams gmParams(1, 1, 8, 8);
    if (nAligned <= IDX2_CHUNK_M) {
        // Fast single-chunk path: 1 CompareScalar + 1 GatherMask, ZERO scalar stalls!
        AscendC::CompareScalar(cmpMaskU8, srcF16, thresh, AscendC::CMPMODE::GT, nAligned);
        AscendC::PipeBarrier<PIPE_V>();
        uint64_t rsvd = 0;
        AscendC::GatherMask(dstF16, srcF16, cmpMaskU16, true, nAligned, gmParams, rsvd);
        AscendC::PipeBarrier<PIPE_V>();
        totalCnt = rsvd;
        dstLenOut = allowShrink ? static_cast<uint32_t>(rsvd) : 0U;
        return totalCnt;
    }
    // Multi-chunk path (nAligned > 16384): 4096-elem steps so packing succeeds up to 12288 survivors even at M=32768!
    for (uint32_t off = 0; off < nAligned; off += IDX2_GATHER_STEP) {
        uint32_t cnt = nAligned - off;
        if (cnt > IDX2_GATHER_STEP) cnt = IDX2_GATHER_STEP;
        uint32_t maskU8Off = off >> 3;
        uint32_t maskU16Off = off >> 4;
        AscendC::CompareScalar(cmpMaskU8[maskU8Off], srcF16[off], thresh, AscendC::CMPMODE::GT, cnt);
        AscendC::PipeBarrier<PIPE_V>();
        uint64_t rsvd = 0;
        bool canPack = (dstOff + cnt <= IDX2_CHUNK_M);
        uint32_t writeOff = canPack ? dstOff : 0U;
        AscendC::GatherMask(dstF16[writeOff], srcF16[off], cmpMaskU16[maskU16Off], true, cnt, gmParams, rsvd);
        AscendC::PipeBarrier<PIPE_V>();
        totalCnt += rsvd;
        if (canPack) {
            uint32_t r32 = static_cast<uint32_t>(rsvd);
            // Gaps [r32 .. rAl-1] are ALREADY -1.0h from preFillLen Duplicate!
            dstOff += ((r32 + 15U) / 16U) * 16U;
        } else {
            dstOff = IDX2_CHUNK_M + 1U;
        }
    }
    dstLenOut = dstOff;
    return totalCnt;
}

__aicore__ inline uint64_t RunShrinkProbeF16(
    AscendC::LocalTensor<half>& sumAllF16,
    AscendC::LocalTensor<half> candBufs[2],
    AscendC::LocalTensor<uint8_t>& cmpMaskU8,
    AscendC::LocalTensor<uint16_t>& cmpMaskU16,
    uint16_t probeBits,
    uint32_t targetK,
    bool& useCand,
    uint32_t& curCandIdx,
    uint32_t& activeN,
    uint16_t& lastFullCmpBits) {
    uint32_t dstIdx = useCand ? (curCandIdx ^ 1U) : 0U;
    uint32_t dstLen = 0U;
    uint64_t cnt = CountGtF16(
        useCand ? candBufs[curCandIdx] : sumAllF16,
        candBufs[dstIdx],
        cmpMaskU8,
        cmpMaskU16,
        U16ToHalf(probeBits),
        activeN,
        dstLen);
    if (!useCand) {
        lastFullCmpBits = probeBits;
    }
    if (cnt > targetK && dstLen > 0U && dstLen <= IDX2_CHUNK_M) {
        uint32_t newAl = ((dstLen + 255U) / 256U) * 256U;
        if (newAl <= IDX2_CHUNK_M && newAl < activeN) {
            // Tail [dstLen .. newAl-1] is ALREADY -1.0h from preFillLen Duplicate!
            useCand = true;
            curCandIdx = dstIdx;
            activeN = newAl;
        }
    }
    return cnt;
}

__aicore__ inline void CompareScalarChunkedF16(
    AscendC::LocalTensor<uint8_t>& cmpMaskU8,
    AscendC::LocalTensor<half>& sumAllF16,
    half thresh,
    AscendC::CMPMODE mode,
    uint32_t mAligned) {
    for (uint32_t off = 0; off < mAligned; off += IDX2_CHUNK_M) {
        uint32_t cnt = mAligned - off;
        if (cnt > IDX2_CHUNK_M) cnt = IDX2_CHUNK_M;
        AscendC::CompareScalar(cmpMaskU8[off >> 3], sumAllF16[off], thresh, mode, cnt);
    }
    AscendC::PipeBarrier<PIPE_V>();
}

}  // namespace

extern "C" __global__ __aicore__ void qsa_prefill_reduce_topk_v2_fp16_kernel(
    __gm__ uint8_t* rawScoresPtr,
    __gm__ uint8_t* blkValidPtr,
    __gm__ uint8_t* logPosPtr,
    __gm__ uint8_t* outPackedPtr,
    uint32_t rows,
    uint32_t numIdxHeads,
    uint32_t mValid,
    uint32_t mPad,
    uint32_t reqSeqLen,
    uint32_t compressRatio,
    uint32_t outputWidth,
    uint32_t skipTopkWhenAllVisible,
    uint32_t allBlkValid,
    float scale) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    if (blockIdx >= rows) return;

    AscendC::GlobalTensor<half> scoresGm;
    AscendC::GlobalTensor<int32_t> blkValidGm;
    AscendC::GlobalTensor<int64_t> logPosGm;
    AscendC::GlobalTensor<int32_t> outGm;

    scoresGm.SetGlobalBuffer((__gm__ half*)rawScoresPtr,
                             static_cast<uint64_t>(rows) * numIdxHeads * mPad);
    if (!allBlkValid) {
        blkValidGm.SetGlobalBuffer((__gm__ int32_t*)blkValidPtr, mPad);
    }
    logPosGm.SetGlobalBuffer((__gm__ int64_t*)logPosPtr, rows);
    outGm.SetGlobalBuffer((__gm__ int32_t*)outPackedPtr,
                          static_cast<uint64_t>(rows) * outputWidth);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inScoreQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outRowQ;

    AscendC::TBuf<AscendC::TPosition::VECCALC> sumAllF16Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gatherDstABuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gatherDstBBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tileF16Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> cmpMaskBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> redOutBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> row520Buf;

    // Total UB: 64 + 32 + 32 + 16 + 8 + 4 + 1 + 0.1 + 2.1 + 2.1 = ~162 KB << 248 KB!
    constexpr uint32_t IDX2_BURST_M = 4096;  // 8 KB FP16 bursts!
    pipe.InitBuffer(inScoreQ, 2, IDX2_BURST_M * sizeof(half));
    pipe.InitBuffer(outRowQ, 1, 536 * sizeof(int32_t));
    pipe.InitBuffer(sumAllF16Buf, IDX2_MAX_M * sizeof(half));
    pipe.InitBuffer(gatherDstABuf, IDX2_CHUNK_M * sizeof(half));
    pipe.InitBuffer(gatherDstBBuf, IDX2_CHUNK_M * sizeof(half));
    pipe.InitBuffer(tileF16Buf, IDX2_BURST_M * sizeof(half));
    pipe.InitBuffer(cmpMaskBuf, IDX2_BITMASK_U32 * sizeof(uint32_t));
    pipe.InitBuffer(workBuf, 512 * sizeof(half));
    pipe.InitBuffer(redOutBuf, 16 * sizeof(half));
    pipe.InitBuffer(row520Buf, 520 * sizeof(int32_t));

    AscendC::LocalTensor<half> sumAllF16 = sumAllF16Buf.Get<half>();
    AscendC::LocalTensor<half> candBufs[2] = {gatherDstABuf.Get<half>(), gatherDstBBuf.Get<half>()};
    AscendC::LocalTensor<half> tileF16 = tileF16Buf.Get<half>();
    AscendC::LocalTensor<uint8_t> cmpMaskU8 = cmpMaskBuf.Get<uint8_t>();
    AscendC::LocalTensor<uint16_t> cmpMaskU16 = cmpMaskBuf.Get<uint16_t>();
    AscendC::LocalTensor<uint64_t> cmpMaskU64 = cmpMaskBuf.Get<uint64_t>();
    AscendC::LocalTensor<half> workF16 = workBuf.Get<half>();
    AscendC::LocalTensor<half> redOutF16 = redOutBuf.Get<half>();
    AscendC::LocalTensor<int32_t> row520 = row520Buf.Get<int32_t>();

    int32_t maxSeqBlocks = static_cast<int32_t>(reqSeqLen / compressRatio);
    const half zeroH = static_cast<half>(0.0f);
    const half negOneH = static_cast<half>(-1.0f);

    for (uint32_t r = blockIdx; r < rows; r += blockNum) {
        int64_t qPos = logPosGm.GetValue(r);
        int64_t curVis64 = qPos + 1;
        if (curVis64 < 0) curVis64 = 0;
        if (curVis64 > static_cast<int64_t>(reqSeqLen)) curVis64 = static_cast<int64_t>(reqSeqLen);
        int32_t curVis = static_cast<int32_t>(curVis64);
        int32_t visBlocks = curVis / static_cast<int32_t>(compressRatio);
        if (visBlocks > maxSeqBlocks) visBlocks = maxSeqBlocks;
        if (visBlocks > static_cast<int32_t>(mValid)) visBlocks = static_cast<int32_t>(mValid);
        if (visBlocks < 0) visBlocks = 0;

        AscendC::Duplicate<int32_t>(row520, -1, 520);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

        if (visBlocks == 0) {
            // Only tail tokens possible
        } else if (skipTopkWhenAllVisible && visBlocks <= static_cast<int32_t>(IDX_BLOCK_TOPK)) {
            for (int32_t b = 0; b < visBlocks; ++b) {
                row520.SetValue(static_cast<uint32_t>(b), b);
            }
        } else {
            uint32_t uVis = static_cast<uint32_t>(visBlocks);
            uint32_t mAligned = ((uVis + 255U) / 256U) * 256U;
            if (mAligned > IDX2_MAX_M) mAligned = IDX2_MAX_M;

            // 1. Direct FP16 4-head burst reduction into sumAllF16[0..mAligned-1] (8 KB bursts, ZERO Casts!)
            for (uint32_t mStart = 0; mStart < uVis; mStart += IDX2_BURST_M) {
                uint32_t remainPad = mPad - mStart;
                uint32_t copyLen = remainPad < IDX2_BURST_M ? remainPad : IDX2_BURST_M;
                uint32_t remainAl = mAligned - mStart;
                uint32_t tileAl = remainAl < IDX2_BURST_M ? remainAl : IDX2_BURST_M;

                {
                    uint64_t srcOff0 = (static_cast<uint64_t>(r) * numIdxHeads) * mPad + mStart;
                    AscendC::LocalTensor<half> sIn0 = inScoreQ.AllocTensor<half>();
                    AscendC::DataCopy(sIn0, scoresGm[srcOff0], copyLen);
                    inScoreQ.EnQue(sIn0);
                }
                for (uint32_t h = 0; h < numIdxHeads; ++h) {
                    if (h + 1 < numIdxHeads) {
                        uint64_t srcOffNext = (static_cast<uint64_t>(r) * numIdxHeads + (h + 1U)) * mPad + mStart;
                        AscendC::LocalTensor<half> sInNext = inScoreQ.AllocTensor<half>();
                        AscendC::DataCopy(sInNext, scoresGm[srcOffNext], copyLen);
                        inScoreQ.EnQue(sInNext);
                    }
                    AscendC::LocalTensor<half> sInL = inScoreQ.DeQue<half>();
                    if (h == 0) {
                        AscendC::Maxs(sumAllF16[mStart], sInL, zeroH, copyLen);
                        inScoreQ.FreeTensor(sInL);
                    } else {
                        AscendC::Maxs(tileF16, sInL, zeroH, copyLen);
                        inScoreQ.FreeTensor(sInL);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(sumAllF16[mStart], sumAllF16[mStart], tileF16, copyLen);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                }
                if (tileAl > copyLen) {
                    AscendC::Duplicate<half>(sumAllF16[mStart + copyLen], negOneH, tileAl - copyLen);
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }

            // Mask invalid blocks & padding tail [uVis..mAligned-1] to -1.0f (< every valid ReLU sum >= 0.0f)
            if (!allBlkValid || uVis < mAligned) {
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                if (!allBlkValid) {
                    for (uint32_t j = 0; j < uVis; ++j) {
                        if (blkValidGm.GetValue(j) == 0) {
                            sumAllF16.SetValue(j, negOneH);
                        }
                    }
                }
                for (uint32_t j = uVis; j < mAligned; ++j) {
                    sumAllF16.SetValue(j, negOneH);
                }
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
            }

            // 2. Find max score in sumAllF16[0..mAligned-1]
            half maxH = static_cast<half>(0.0f);
            for (uint32_t off = 0; off < mAligned; off += IDX2_CHUNK_M) {
                uint32_t cnt = mAligned - off;
                if (cnt > IDX2_CHUNK_M) cnt = IDX2_CHUNK_M;
                AscendC::ReduceMax(redOutF16, sumAllF16[off], workF16, cnt, false);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                half curM = redOutF16.GetValue(0);
                if (static_cast<float>(curM) > static_cast<float>(maxH)) {
                    maxH = curM;
                }
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
            }

            uint32_t outCnt = 0;
            uint32_t targetK = uVis < IDX_BLOCK_TOPK ? uVis : IDX_BLOCK_TOPK;
            uint16_t hiBits = HalfToU16(maxH);
            // If maxH <= 0 (or negative), all valid scores are 0.0f
            if (static_cast<float>(maxH) <= 0.0f) {
                if (allBlkValid) {
                    for (uint32_t j = 0; j < targetK; ++j) {
                        row520.SetValue(j, static_cast<int32_t>(j));
                    }
                    outCnt = targetK;
                } else {
                    for (uint32_t j = 0; j < uVis && outCnt < targetK; ++j) {
                        if (blkValidGm.GetValue(j) != 0) {
                            row520.SetValue(outCnt++, static_cast<int32_t>(j));
                        }
                    }
                }
            } else {
                // 3. QuickSelect-Shrinking Bit-Exact FP16 Binary Search!
                uint16_t loBits = 0U;
                uint16_t lastFullCmpBits = 0xFFFFU;
                bool useCand = false;
                uint32_t curCandIdx = 0U;
                uint32_t activeN = mAligned;

                // Fast exponential bracket from top (maxH/2, maxH/4)
                if (hiBits > 1024U) {
                    uint16_t probe = static_cast<uint16_t>(hiBits - 1024U);
                    uint64_t pCnt = RunShrinkProbeF16(
                        sumAllF16, candBufs, cmpMaskU8, cmpMaskU16, probe, targetK,
                        useCand, curCandIdx, activeN, lastFullCmpBits);
                    if (pCnt == targetK) {
                        loBits = probe;
                        hiBits = probe;
                    } else if (pCnt > targetK) {
                        loBits = static_cast<uint16_t>(probe + 1U);
                    } else {
                        hiBits = probe;
                        if (hiBits > 1024U) {
                            uint16_t probe2 = static_cast<uint16_t>(hiBits - 1024U);
                            uint64_t pCnt2 = RunShrinkProbeF16(
                                sumAllF16, candBufs, cmpMaskU8, cmpMaskU16, probe2, targetK,
                                useCand, curCandIdx, activeN, lastFullCmpBits);
                            if (pCnt2 == targetK) {
                                loBits = probe2;
                                hiBits = probe2;
                            } else if (pCnt2 > targetK) {
                                loBits = static_cast<uint16_t>(probe2 + 1U);
                            } else {
                                hiBits = probe2;
                            }
                        }
                    }
                }
                while (loBits < hiBits) {
                    uint16_t midBits = static_cast<uint16_t>((static_cast<uint32_t>(loBits) + hiBits) >> 1);
                    uint64_t gtCnt = RunShrinkProbeF16(
                        sumAllF16, candBufs, cmpMaskU8, cmpMaskU16, midBits, targetK,
                        useCand, curCandIdx, activeN, lastFullCmpBits);
                    if (gtCnt == targetK) {
                        loBits = midBits;
                        hiBits = midBits;
                        break;
                    } else if (gtCnt > targetK) {
                        loBits = static_cast<uint16_t>(midBits + 1U);
                    } else {
                        hiBits = midBits;
                    }
                }
                uint16_t tauBits = loBits;
                half tauH = U16ToHalf(tauBits);

                // Pass A: collect all strictly greater (> tau) from full sumAllF16 — guaranteed <= targetK!
                if (useCand || lastFullCmpBits != tauBits) {
                    CompareScalarChunkedF16(cmpMaskU8, sumAllF16, tauH, AscendC::CMPMODE::GT, mAligned);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
                uint32_t nWords64 = (uVis + 63U) >> 6;
                for (uint32_t w = 0; w < nWords64 && outCnt < targetK; ++w) {
                    uint64_t w64 = cmpMaskU64.GetValue(w);
                    if (w64 == 0ULL) continue;
                    uint32_t baseJ = w << 6;
                    uint32_t lo = static_cast<uint32_t>(w64 & 0xFFFFFFFFULL);
                    while (lo != 0U && outCnt < targetK) {
                        uint32_t bit = Ctz32(lo);
                        lo &= (lo - 1U);
                        uint32_t j = baseJ + bit;
                        if (j < uVis) {
                            row520.SetValue(outCnt++, static_cast<int32_t>(j));
                        }
                    }
                    uint32_t hi = static_cast<uint32_t>(w64 >> 32);
                    while (hi != 0U && outCnt < targetK) {
                        uint32_t bit = Ctz32(hi);
                        hi &= (hi - 1U);
                        uint32_t j = baseJ + 32U + bit;
                        if (j < uVis) {
                            row520.SetValue(outCnt++, static_cast<int32_t>(j));
                        }
                    }
                }

                // Pass B: fill remaining ties (== tau) up to targetK
                if (outCnt < targetK) {
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
                    CompareScalarChunkedF16(cmpMaskU8, sumAllF16, tauH, AscendC::CMPMODE::EQ, mAligned);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
                    for (uint32_t w = 0; w < nWords64 && outCnt < targetK; ++w) {
                        uint64_t w64 = cmpMaskU64.GetValue(w);
                        if (w64 == 0ULL) continue;
                        uint32_t baseJ = w << 6;
                        uint32_t lo = static_cast<uint32_t>(w64 & 0xFFFFFFFFULL);
                        while (lo != 0U && outCnt < targetK) {
                            uint32_t bit = Ctz32(lo);
                            lo &= (lo - 1U);
                            uint32_t j = baseJ + bit;
                            if (j < uVis) {
                                row520.SetValue(outCnt++, static_cast<int32_t>(j));
                            }
                        }
                        uint32_t hi = static_cast<uint32_t>(w64 >> 32);
                        while (hi != 0U && outCnt < targetK) {
                            uint32_t bit = Ctz32(hi);
                            hi &= (hi - 1U);
                            uint32_t j = baseJ + 32U + bit;
                            if (j < uVis) {
                                row520.SetValue(outCnt++, static_cast<int32_t>(j));
                            }
                        }
                    }
                }
            }
        }

        int32_t tailStart = (curVis / static_cast<int32_t>(compressRatio)) * static_cast<int32_t>(compressRatio);
        for (uint32_t t = 0; t < compressRatio - 1U && t < 3U; ++t) {
            int32_t tok = tailStart + static_cast<int32_t>(t);
            row520.SetValue(IDX_BLOCK_TOPK + t, tok < curVis ? tok : -1);
        }

        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        WritePackedIndexerRow(outGm, outRowQ, row520, r, rows, outputWidth);
    }
}

extern "C" int launch_qsa_prefill_reduce_topk_v2_fp16(
    void* stream,
    void* raw_scores,
    void* blk_valid,
    void* logical_pos,
    void* out_packed,
    uint32_t rows,
    uint32_t num_idx_heads,
    uint32_t m_valid,
    uint32_t m_pad,
    uint32_t req_seq_len,
    uint32_t compress_ratio,
    uint32_t output_width,
    uint32_t skip_topk_when_all_visible,
    uint32_t all_blk_valid,
    float scale) {
    if (rows == 0) return 0;
    if (num_idx_heads == 0 || num_idx_heads > 8 || m_valid > IDX2_MAX_M) return -1;
    if (compress_ratio != 4 || (m_pad % 16) != 0 || m_pad < m_valid || output_width < 515) return -1;
    if (scale <= 0.0f) return -1;
    uint32_t blockDim = rows < MAX_310P_CORES ? rows : MAX_310P_CORES;
    qsa_prefill_reduce_topk_v2_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(raw_scores),
        reinterpret_cast<uint8_t*>(blk_valid),
        reinterpret_cast<uint8_t*>(logical_pos),
        reinterpret_cast<uint8_t*>(out_packed),
        rows,
        num_idx_heads,
        m_valid,
        m_pad,
        req_seq_len,
        compress_ratio,
        output_width,
        skip_topk_when_all_visible,
        all_blk_valid,
        scale);
    return 0;
}

// ===========================================================================
// Kernel 10: 4-Token Packed Cube (Mmad) Paged Sparse GQA (16x256x64 Cube!)
//   Packs 4 consecutive query tokens x 4 Q-heads = 16 rows into ONE Cube tile
//   (100% M-dimension utilization instead of 25%!), deduplicating their selected
//   512 blocks in UB (aliased inside kUb0 -> zero extra UB!).
//   - On real prompts (~75-90% block overlap across 4 adjacent tokens):
//     3x-3.5x fewer HBM KV reads & 3x-3.5x fewer Cube tiles (~93ms -> ~30ms/L!).
//   - Even on worst-case uncorrelated random blocks: still <=1x HBM, zero regression!
//   - 100% exact per-token sparse mask & residual tails up to 131,072 context!
// ===========================================================================

namespace {

constexpr uint32_t CUBE4_Q_PACK = 4;
constexpr uint32_t CUBE4_HEADS = 4;
constexpr uint32_t CUBE4_ROWS = CUBE4_Q_PACK * CUBE4_HEADS;  // 16
constexpr uint32_t CUBE4_MAX_GROUPS = 32768;                 // 131,072 tokens
constexpr uint32_t CUBE4_BS_WORDS = CUBE4_MAX_GROUPS / 32;   // 1024 uint32 = 4 KB
constexpr uint32_t CUBE4_MAX_UNIQ = 2048;                    // 4 * 512 max

__aicore__ inline void Cube4InitMaskLut16x4(AscendC::LocalTensor<float>& lut16x4) {
    AscendC::Duplicate<float>(lut16x4, CUBE_GQA_NEG_INF, 16U * 64U);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID4);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID4);
    for (uint32_t pat = 0; pat < 16U; ++pat) {
        uint32_t base = pat * 64U;
        for (uint32_t b = 0; b < 4U; ++b) {
            if ((pat & (1U << b)) != 0U) {
                for (uint32_t h = 0; h < 4U; ++h) {
                    uint32_t rowBase = base + h * 16U + b * 4U;
                    lut16x4.SetValue(rowBase + 0U, 0.0f);
                    lut16x4.SetValue(rowBase + 1U, 0.0f);
                    lut16x4.SetValue(rowBase + 2U, 0.0f);
                    lut16x4.SetValue(rowBase + 3U, 0.0f);
                }
            }
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID4);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID4);
}

__aicore__ inline void Cube4Brc16To1024(
    AscendC::LocalTensor<float>& brc1024,
    AscendC::LocalTensor<float>& vec16) {
    AscendC::Brcb(brc1024[0], vec16, 2, AscendC::BrcbRepeatParams(2, 16));
    AscendC::Brcb(brc1024[8], vec16, 2, AscendC::BrcbRepeatParams(2, 16));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::DataCopy(brc1024[256], brc1024, 256U);
    AscendC::DataCopy(brc1024[512], brc1024, 256U);
    AscendC::DataCopy(brc1024[768], brc1024, 256U);
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void Cube4ProcessTile64(
    AscendC::LocalTensor<half>& kUb,
    AscendC::LocalTensor<half>& vUb,
    AscendC::LocalTensor<half>& qA1,
    AscendC::LocalTensor<half>& pA1,
    AscendC::LocalTensor<half>& b1,
    AscendC::LocalTensor<half>& a2,
    AscendC::LocalTensor<half>& b2,
    AscendC::LocalTensor<float>& co1,
    AscendC::LocalTensor<float>& co2,
    AscendC::LocalTensor<half>& pPadNz,
    AscendC::LocalTensor<float>& brc1024,
    AscendC::LocalTensor<float>& sMaskNz,
    AscendC::LocalTensor<float>& lut16x4,
    AscendC::LocalTensor<float>& tmp256A,
    AscendC::LocalTensor<float>& tmp256B,
    AscendC::LocalTensor<float>& vec16A,
    AscendC::LocalTensor<float>& vec16B,
    AscendC::LocalTensor<float>& oAccNz,
    float* mArr,
    float* lArr,
    const uint8_t* tokColMask,
    uint8_t tileOrMask,
    uint8_t tileAndMask,
    bool isBlockOnlyTile,
    uint32_t nTokQ,
    uint32_t nTok) {
    const uint32_t nRows = nTokQ * CUBE4_HEADS;
    const uint8_t fullTokMask = static_cast<uint8_t>((1U << nTokQ) - 1U);

    // 1. Copy K_ub [64, 256] ND -> b1 [16_kf, 64_n, 16_kin] NZ (UB -> L1 via MTE3)
    AscendC::DataCopyParams nd2nz64(CUBE_GQA_TILE_TOK, 1, 15, 0);
    for (uint32_t kf = 0; kf < 16U; ++kf) {
        AscendC::DataCopy(b1[kf * (CUBE_GQA_TILE_TOK * 16U)], kUb[kf * 16U], nd2nz64);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID0);

    // 2. Load Q (A1->A2) and K^T (B1->B2)
    AscendC::LoadData2DParams ldQ(0, 16, 1, 0, 0, false, 0);
    AscendC::LoadData2DParams ldKt(0, 64, 1, 0, 0, false, 0);
    AscendC::LoadData(a2, qA1, ldQ);
    AscendC::LoadData(b2, b1, ldKt);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);

    // 3. Cube Mmad: S = Q @ K^T ([16, 256] @ [256, 64] -> [16, 64] FP32 in CO1)
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
    AscendC::MmadParams mmQK(CUBE_GQA_M_PAD, CUBE_GQA_TILE_TOK, CUBE_GQA_HEAD_DIM, false, 0, false, false, false);
    AscendC::Mmad(co1, a2, b2, mmQK);
    AscendC::SetFlag<AscendC::HardEvent::M_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);

    // Overlap V_ub -> b1 (32 KB on MTE3) CONCURRENTLY with Cube Mmad(Q@K^T) + Vector Softmax!
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
    for (uint32_t nf = 0; nf < 16U; ++nf) {
        AscendC::DataCopy(b1[nf * (CUBE_GQA_TILE_TOK * 16U)], vUb[nf * 16U], nd2nz64);
    }

    // 4. Copy S from CO1 -> CO2 in NZ order: 4 fractals of [16 rows, 16 cols] = 1024 floats!
    AscendC::WaitFlag<AscendC::HardEvent::M_V>(EVENT_ID0);
    AscendC::DataCopyEnhancedParams enhMat;
    enhMat.blockMode = AscendC::BlockMode::BLOCK_MODE_MATRIX;
    AscendC::DataCopy(co2, co1, AscendC::DataCopyParams(1, 4, 0, 0), enhMat);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetFlag<AscendC::HardEvent::V_M>(EVENT_ID0);

    // 5. NZ-NATIVE Online Softmax across ALL 16 rows in-place on co2
    bool needMask = (nTok < CUBE_GQA_TILE_TOK) || ((tileAndMask & fullTokMask) != fullTokMask);
    if (needMask) {
        if (isBlockOnlyTile) {
            // Fast 16x DataCopy(64) from precomputed lut16x4 — ZERO V_S/S_V stalls!
            for (uint32_t nf = 0; nf < 4U; ++nf) {
                uint32_t tBase = nf * 16U;
                uint8_t bm0 = (tBase + 0U < nTok) ? tokColMask[tBase + 0U] : 0U;
                uint8_t bm1 = (tBase + 4U < nTok) ? tokColMask[tBase + 4U] : 0U;
                uint8_t bm2 = (tBase + 8U < nTok) ? tokColMask[tBase + 8U] : 0U;
                uint8_t bm3 = (tBase + 12U < nTok) ? tokColMask[tBase + 12U] : 0U;
                for (uint32_t k = 0; k < CUBE4_Q_PACK; ++k) {
                    uint32_t m4 = (k < nTokQ)
                        ? (((bm0 >> k) & 1U) | (((bm1 >> k) & 1U) << 1) |
                           (((bm2 >> k) & 1U) << 2) | (((bm3 >> k) & 1U) << 3))
                        : 0U;
                    AscendC::DataCopy(sMaskNz[nf * 256U + k * 64U], lut16x4[m4 * 64U], 64U);
                }
            }
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            // Single tail tile (at most 1 per 4 tokens): exact per-token mask
            AscendC::Duplicate<float>(sMaskNz, 0.0f, 1024U);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            for (uint32_t t = 0; t < CUBE_GQA_TILE_TOK; ++t) {
                uint8_t cm = (t < nTok) ? tokColMask[t] : 0U;
                if ((cm & fullTokMask) == fullTokMask) continue;
                uint32_t colOff = (t >> 4) * 256U + (t & 15U);
                for (uint32_t k = 0; k < nTokQ; ++k) {
                    if ((cm & (1U << k)) == 0U) {
                        uint32_t rBase = k * CUBE4_HEADS;
                        sMaskNz.SetValue(colOff + (rBase + 0U) * 16U, CUBE_GQA_NEG_INF);
                        sMaskNz.SetValue(colOff + (rBase + 1U) * 16U, CUBE_GQA_NEG_INF);
                        sMaskNz.SetValue(colOff + (rBase + 2U) * 16U, CUBE_GQA_NEG_INF);
                        sMaskNz.SetValue(colOff + (rBase + 3U) * 16U, CUBE_GQA_NEG_INF);
                    }
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        }
        AscendC::Add(co2, co2, sMaskNz, 1024U);
        AscendC::PipeBarrier<PIPE_V>();
    }

    // ReduceMax across 4 fractals [4, 16, 16] -> [16, 16] -> [16, 8] -> [16] in 5 Vector ops!
    AscendC::Max(tmp256A, co2[0], co2[256], 256U);
    AscendC::Max(tmp256B, co2[512], co2[768], 256U);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Max(tmp256A, tmp256A, tmp256B, 256U);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Max(tmp256B, tmp256A[0], tmp256A[8], 8, 16, AscendC::BinaryRepeatParams(1, 1, 1, 1, 2, 2));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::BlockReduceMax<float>(vec16A, tmp256B, 2, 64, 1, 1, 8);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

    float mNewArr[CUBE4_ROWS];
    bool anyPrev = false;
    for (uint32_t row = 0; row < CUBE4_ROWS; ++row) {
        uint32_t k = row >> 2;
        if (row >= nRows || (tileOrMask & (1U << k)) == 0U) {
            mNewArr[row] = (row < nRows) ? mArr[row] : 0.0f;
            vec16A.SetValue(row, 0.0f);     // co2 is -1e9f -> exp(-1e9f) = 0.0f
            vec16B.SetValue(row, 0.0f);     // exp(0) = 1.0 -> keep oAcc unchanged
        } else {
            float mTile = vec16A.GetValue(row);
            float mPrev = mArr[row];
            float mNew = (mPrev > mTile) ? mPrev : mTile;
            mNewArr[row] = mNew;
            vec16A.SetValue(row, mNew);
            if (lArr[row] > 0.0f) {
                vec16B.SetValue(row, mPrev - mNew);
                anyPrev = true;
            } else {
                vec16B.SetValue(row, -80.0f);
            }
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);

    if (anyPrev) {
        AscendC::Exp(vec16B, vec16B, CUBE4_ROWS);
    } else {
        AscendC::Duplicate<float>(vec16B, 0.0f, CUBE4_ROWS);
    }
    // 2-instruction hardware Brcb broadcast of mNew[16] -> brc1024 [4, 16, 16]!
    Cube4Brc16To1024(brc1024, vec16A);

    // P = exp(S - mNew) in-place in co2 (masked entries have -1e9f -> exp == 0.0f exactly!)
    AscendC::Sub(co2, co2, brc1024, 1024U);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(co2, co2, 1024U);
    AscendC::PipeBarrier<PIPE_V>();
    if (nRows < CUBE4_ROWS) {
        for (uint32_t nf = 0; nf < 4U; ++nf) {
            AscendC::Duplicate<float>(co2[nf * 256U + nRows * 16U], 0.0f, (CUBE4_ROWS - nRows) * 16U);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    // Cast P directly to pPadNz (ALREADY zN(16, 64)!) and release pPadNz -> pA1 immediately!
    AscendC::Cast(pPadNz, co2, AscendC::RoundMode::CAST_NONE, 1024U);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

    // ReduceSum across 4 fractals concurrently while MTE3 finishes V->b1 and P->pA1!
    AscendC::Add(tmp256A, co2[0], co2[256], 256U);
    AscendC::Add(tmp256B, co2[512], co2[768], 256U);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(tmp256A, tmp256A, tmp256B, 256U);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(tmp256B, tmp256A[0], tmp256A[8], 8, 16, AscendC::BinaryRepeatParams(1, 1, 1, 1, 2, 2));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::BlockReduceSum<float>(vec16A, tmp256B, 2, 64, 1, 1, 8);

    // 6. Copy pPadNz -> pA1 (2 KB, queued right after V->b1 on FIFO MTE3!)
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::DataCopy(pA1, pPadNz, 1024U);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);

    // Scalar lArr / alpha update overlaps with MTE3 P->pA1 & MTE1 load!
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    for (uint32_t row = 0; row < nRows; ++row) {
        uint32_t k = row >> 2;
        if ((tileOrMask & (1U << k)) == 0U) {
            vec16B.SetValue(row, 1.0f);
        } else {
            float alpha = (lArr[row] > 0.0f) ? vec16B.GetValue(row) : 0.0f;
            vec16B.SetValue(row, alpha);
            lArr[row] = lArr[row] * alpha + vec16A.GetValue(row);
            mArr[row] = mNewArr[row];
        }
    }
    for (uint32_t row = nRows; row < CUBE4_ROWS; ++row) {
        vec16B.SetValue(row, 0.0f);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);

    // 7. Load P (pA1 -> A2) and V (b1 -> B2) via MTE1
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
    AscendC::LoadData2DParams ldP(0, 4, 1, 0, 0, false, 0);
    AscendC::LoadData(a2, pA1, ldP);
    AscendC::LoadData2DParams ldV(0, 16, 4, 0, 0, true, 0);
    for (uint32_t kf = 0; kf < 4U; ++kf) {
        AscendC::LoadData(b2[kf * (16U * 256U)], b1[kf * 256U], ldV);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);

    // 8. Cube Mmad: PV = P @ V ([16, 64] @ [64, 256] -> [16, 256] FP32 in CO1)
    AscendC::WaitFlag<AscendC::HardEvent::V_M>(EVENT_ID0);
    AscendC::MmadParams mmPV(CUBE_GQA_M_PAD, CUBE_GQA_HEAD_DIM, CUBE_GQA_TILE_TOK, false, 0, false, false, false);
    AscendC::Mmad(co1, a2, b2, mmPV);

    // Overlap 2-instruction Brcb(alpha) + oAccNz *= alpha UNDERNEATH Cube Mmad(P@V)!
    Cube4Brc16To1024(brc1024, vec16B);
    AscendC::Mul(oAccNz[0], oAccNz[0], brc1024, 1024U);
    AscendC::Mul(oAccNz[1024], oAccNz[1024], brc1024, 1024U);
    AscendC::Mul(oAccNz[2048], oAccNz[2048], brc1024, 1024U);
    AscendC::Mul(oAccNz[3072], oAccNz[3072], brc1024, 1024U);

    AscendC::SetFlag<AscendC::HardEvent::M_V>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::M_V>(EVENT_ID1);

    // 9. Copy PV from CO1 -> CO2 (16 fractals of [16, 16] FP32)
    AscendC::DataCopy(co2, co1, AscendC::DataCopyParams(1, 16, 0, 0), enhMat);
    AscendC::PipeBarrier<PIPE_V>();

    // Release MTE3 / MTE1 / M resources before next tile
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::V_M>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_M>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID1);

    // 10. NZ-NATIVE accumulate: ONE Add(4096) — ZERO extractPV!
    AscendC::Add(oAccNz, oAccNz, co2, CUBE4_ROWS * CUBE_GQA_HEAD_DIM);
    AscendC::PipeBarrier<PIPE_V>();
}

}  // namespace

extern "C" __global__ __aicore__ void qsa_sparse_gqa_cube4_fp16_kernel(
    __gm__ uint8_t* queryPtr,
    __gm__ uint8_t* keyCachePtr,
    __gm__ uint8_t* valCachePtr,
    __gm__ uint8_t* ciPtr,
    __gm__ uint8_t* btRowPtr,
    __gm__ uint8_t* logPosPtr,
    __gm__ uint8_t* outPtr,
    uint32_t rows,
    uint32_t numPages,
    uint32_t pageSize,
    uint32_t maxTablePages,
    uint32_t groups,
    uint32_t ciStride0,
    uint32_t reqSeqLen,
    uint64_t kStride0,
    uint64_t vStride0,
    float scale) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint32_t numTasks = (rows + CUBE4_Q_PACK - 1U) / CUBE4_Q_PACK;
    if (blockIdx >= numTasks) return;

    uint32_t groupsPerPage = pageSize / QSA_COMPRESS_RATIO;
    uint64_t totalCiElems = static_cast<uint64_t>(rows) * ciStride0;
    uint32_t maxGroups = (reqSeqLen + QSA_COMPRESS_RATIO - 1U) / QSA_COMPRESS_RATIO;
    if (maxGroups > CUBE4_MAX_GROUPS) maxGroups = CUBE4_MAX_GROUPS;
    uint32_t bsWordsPerTok = (maxGroups + 31U) / 32U;
    uint32_t bsWordsAl = ((bsWordsPerTok + 7U) / 8U) * 8U;
    if (bsWordsAl > CUBE4_BS_WORDS) bsWordsAl = CUBE4_BS_WORDS;

    AscendC::GlobalTensor<half> qGm;
    AscendC::GlobalTensor<half> kGm;
    AscendC::GlobalTensor<half> vGm;
    AscendC::GlobalTensor<int32_t> ciGm;
    AscendC::GlobalTensor<int32_t> btGm;
    AscendC::GlobalTensor<int64_t> lposGm;
    AscendC::GlobalTensor<half> outGm;

    uint64_t minPageElems = static_cast<uint64_t>(pageSize) * CUBE_GQA_HEAD_DIM;
    uint64_t kTotalElems = (numPages > 0) ? (static_cast<uint64_t>(numPages - 1U) * kStride0 + minPageElems) : 0;
    uint64_t vTotalElems = (numPages > 0) ? (static_cast<uint64_t>(numPages - 1U) * vStride0 + minPageElems) : 0;

    qGm.SetGlobalBuffer((__gm__ half*)queryPtr, static_cast<uint64_t>(rows) * CUBE4_HEADS * CUBE_GQA_HEAD_DIM);
    kGm.SetGlobalBuffer((__gm__ half*)keyCachePtr, kTotalElems);
    vGm.SetGlobalBuffer((__gm__ half*)valCachePtr, vTotalElems);
    ciGm.SetGlobalBuffer((__gm__ int32_t*)ciPtr, totalCiElems);
    btGm.SetGlobalBuffer((__gm__ int32_t*)btRowPtr, maxTablePages);
    lposGm.SetGlobalBuffer((__gm__ int64_t*)logPosPtr, rows);
    outGm.SetGlobalBuffer((__gm__ half*)outPtr, static_cast<uint64_t>(rows) * CUBE4_HEADS * CUBE_GQA_HEAD_DIM);

    AscendC::TPipe pipe;
    // UB buffers (~210 KB total <= 248 KB; bitsets alias kUbBuf0 during Pass 1!)
    AscendC::TBuf<AscendC::TPosition::VECIN> kUbBuf0, kUbBuf1;
    AscendC::TBuf<AscendC::TPosition::VECIN> vUbBuf0, vUbBuf1;
    AscendC::TBuf<AscendC::TPosition::CO2> co2Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> qPadBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> pPadBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> oAccBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ciBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> btBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> miscF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> uniqBlkBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> uniqMaskBuf;
    AscendC::TBuf<AscendC::TPosition::VECOUT> outRowBuf;

    // L1 / L0A / L0B / L0C
    AscendC::TBuf<AscendC::TPosition::A1> qA1Buf;
    AscendC::TBuf<AscendC::TPosition::A1> pA1Buf;
    AscendC::TBuf<AscendC::TPosition::B1> b1Buf;
    AscendC::TBuf<AscendC::TPosition::A2> a2Buf;
    AscendC::TBuf<AscendC::TPosition::B2> b2Buf;
    AscendC::TBuf<AscendC::TPosition::CO1> co1Buf;

    const uint32_t kvTileBytes = CUBE_GQA_TILE_TOK * CUBE_GQA_HEAD_DIM * sizeof(half);  // 32 KB
    pipe.InitBuffer(kUbBuf0, kvTileBytes);
    pipe.InitBuffer(kUbBuf1, kvTileBytes);
    pipe.InitBuffer(vUbBuf0, kvTileBytes);
    pipe.InitBuffer(vUbBuf1, kvTileBytes);
    pipe.InitBuffer(co2Buf, CUBE_GQA_M_PAD * CUBE_GQA_HEAD_DIM * sizeof(float));         // 16 KB
    pipe.InitBuffer(qPadBuf, CUBE_GQA_M_PAD * CUBE_GQA_HEAD_DIM * sizeof(half));         // 8 KB
    pipe.InitBuffer(pPadBuf, CUBE_GQA_M_PAD * CUBE_GQA_TILE_TOK * sizeof(half));         // 2 KB
    pipe.InitBuffer(oAccBuf, CUBE4_ROWS * CUBE_GQA_HEAD_DIM * sizeof(float));            // 16 KB
    pipe.InitBuffer(ciBuf, CUBE_GQA_CI_CAP * sizeof(int32_t));                           // 2.2 KB
    pipe.InitBuffer(btBuf, CUBE_GQA_BT_CAP * sizeof(int32_t));                           // 4 KB
    pipe.InitBuffer(miscF32Buf, 4096U * sizeof(float));                                  // 16 KB
    pipe.InitBuffer(uniqBlkBuf, CUBE4_MAX_UNIQ * sizeof(int32_t));                       // 8 KB
    pipe.InitBuffer(uniqMaskBuf, CUBE4_MAX_UNIQ * sizeof(uint8_t));                      // 2 KB
    pipe.InitBuffer(outRowBuf, CUBE4_ROWS * CUBE_GQA_HEAD_DIM * sizeof(half));           // 8 KB

    pipe.InitBuffer(qA1Buf, CUBE_GQA_M_PAD * CUBE_GQA_HEAD_DIM * sizeof(half));          // 8 KB L1
    pipe.InitBuffer(pA1Buf, CUBE_GQA_M_PAD * CUBE_GQA_TILE_TOK * sizeof(half));          // 2 KB L1
    pipe.InitBuffer(b1Buf, kvTileBytes);                                                 // 32 KB L1
    pipe.InitBuffer(a2Buf, CUBE_GQA_M_PAD * CUBE_GQA_HEAD_DIM * sizeof(half));           // 8 KB L0A
    pipe.InitBuffer(b2Buf, kvTileBytes);                                                 // 32 KB L0B
    pipe.InitBuffer(co1Buf, CUBE_GQA_M_PAD * CUBE_GQA_HEAD_DIM * sizeof(float));         // 16 KB L0C

    AscendC::LocalTensor<half> kUbArr[2] = {kUbBuf0.Get<half>(), kUbBuf1.Get<half>()};
    AscendC::LocalTensor<half> vUbArr[2] = {vUbBuf0.Get<half>(), vUbBuf1.Get<half>()};
    // Alias direct 32KB uint8_t mask table inside kUbBuf0 (32 KB) during Pass 1!
    AscendC::LocalTensor<uint32_t> maskArrU32 = kUbBuf0.Get<uint32_t>();
    AscendC::LocalTensor<uint8_t> maskArrU8 = kUbBuf0.Get<uint8_t>();
    // Alias 4-row batched ci buffer (2176 int32) + raw unique list (2048 int32) inside vUbBuf0 (8192 int32)!
    AscendC::LocalTensor<int32_t> ciBatchL = vUbBuf0.Get<int32_t>();
    AscendC::LocalTensor<int32_t> rawListL = ciBatchL[CUBE4_Q_PACK * CUBE_GQA_CI_CAP];
    AscendC::LocalTensor<float> co2 = co2Buf.Get<float>();
    AscendC::LocalTensor<half> qPadUb = qPadBuf.Get<half>();
    AscendC::LocalTensor<half> pPadNz = pPadBuf.Get<half>();
    AscendC::LocalTensor<float> oAccNz = oAccBuf.Get<float>();
    AscendC::LocalTensor<int32_t> ciL = ciBuf.Get<int32_t>();
    AscendC::LocalTensor<int32_t> btL = btBuf.Get<int32_t>();
    AscendC::LocalTensor<float> miscF32 = miscF32Buf.Get<float>();
    AscendC::LocalTensor<int32_t> uniqBlkL = uniqBlkBuf.Get<int32_t>();
    AscendC::LocalTensor<uint8_t> uniqMaskL = uniqMaskBuf.Get<uint8_t>();
    AscendC::LocalTensor<half> outRowL = outRowBuf.Get<half>();

    AscendC::LocalTensor<float> brc1024 = miscF32[0];     // 1024 f32 (4 KB, also qF32Tmp!)
    AscendC::LocalTensor<float> sMaskNz = miscF32[1024];  // 1024 f32 (4 KB)
    AscendC::LocalTensor<float> lut16x4 = miscF32[2048];  // 1024 f32 (4 KB: 16 patterns x 64 f32!)
    AscendC::LocalTensor<float> tmp256A = miscF32[3072];  // 256 f32 (1 KB)
    AscendC::LocalTensor<float> tmp256B = miscF32[3328];  // 256 f32 (1 KB)
    AscendC::LocalTensor<float> vec16A = miscF32[3584];   // 32 f32
    AscendC::LocalTensor<float> vec16B = miscF32[3616];   // 32 f32

    // Precompute bitshift (pow2) OR exact fixed-point reciprocal (e.g. page_size=384 -> gpp=96) -> ZERO divisions!
    bool grpPow2 = (groupsPerPage > 0U) && ((groupsPerPage & (groupsPerPage - 1U)) == 0U);
    uint32_t grpShift = grpPow2 ? Ctz32(groupsPerPage) : 0U;
    uint32_t grpMask = groupsPerPage - 1U;
    uint64_t gppRecip = (!grpPow2 && groupsPerPage > 1U) ? ((1ULL << 32) / groupsPerPage + 1ULL) : 0ULL;
    uint32_t maxMaskU32 = ((maxGroups + 31U) / 32U) * 8U;  // 32B aligned uint32 count covering maxGroups bytes
    if (maxMaskU32 > (CUBE4_MAX_GROUPS / 4U)) maxMaskU32 = CUBE4_MAX_GROUPS / 4U;

    AscendC::LocalTensor<half> qA1 = qA1Buf.Get<half>();
    AscendC::LocalTensor<half> pA1 = pA1Buf.Get<half>();
    AscendC::LocalTensor<half> b1 = b1Buf.Get<half>();
    AscendC::LocalTensor<half> a2 = a2Buf.Get<half>();
    AscendC::LocalTensor<half> b2 = b2Buf.Get<half>();
    AscendC::LocalTensor<float> co1 = co1Buf.Get<float>();

    AscendC::Duplicate<half>(pPadNz, static_cast<half>(0.0f), CUBE_GQA_M_PAD * CUBE_GQA_TILE_TOK);
    AscendC::PipeBarrier<PIPE_V>();
    Cube4InitMaskLut16x4(lut16x4);

    // Preload block_table row ONCE into UB
    bool preloadBt = (maxTablePages <= CUBE_GQA_BT_CAP);
    if (preloadBt) {
        uint32_t alignedBt = (maxTablePages / 8U) * 8U;
        if (alignedBt > 0) {
            AscendC::DataCopy(btL, btGm, alignedBt);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
        }
        for (uint32_t p = alignedBt; p < maxTablePages; ++p) {
            btL.SetValue(p, btGm.GetValue(p));
        }
    }

    for (uint32_t task = blockIdx; task < numTasks; task += blockNum) {
        uint32_t r0 = task * CUBE4_Q_PACK;
        uint32_t nTokQ = rows - r0;
        if (nTokQ > CUBE4_Q_PACK) nTokQ = CUBE4_Q_PACK;
        uint32_t nRows = nTokQ * CUBE4_HEADS;

        // 1. Pass 1: Batch-load ALL nTokQ ci rows in ONE MTE2_S sync + zero-division direct mask table!
        AscendC::Duplicate<uint32_t>(maskArrU32, 0U, maxMaskU32);
        bool useBurstCiArr[CUBE4_Q_PACK];
        uint32_t ciOffArr[CUBE4_Q_PACK];
        uint64_t ciBaseArr[CUBE4_Q_PACK];
        bool anyBurstCi = false;
        for (uint32_t k = 0; k < nTokQ; ++k) {
            uint32_t r = r0 + k;
            uint64_t ciBase = static_cast<uint64_t>(r) * ciStride0;
            uint64_t ciStartAligned = (ciBase / 8U) * 8U;
            uint32_t ciOff = static_cast<uint32_t>(ciBase - ciStartAligned);
            uint32_t ciCopyLen = ((ciOff + groups + 3U + 7U) / 8U) * 8U;
            bool okBurst = (ciCopyLen <= CUBE_GQA_CI_CAP) && (ciStartAligned + ciCopyLen <= totalCiElems);
            useBurstCiArr[k] = okBurst;
            ciOffArr[k] = ciOff;
            ciBaseArr[k] = ciBase;
            if (okBurst) {
                AscendC::DataCopy(ciBatchL[k * CUBE_GQA_CI_CAP], ciGm[ciStartAligned], ciCopyLen);
                anyBurstCi = true;
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID4);
        if (anyBurstCi) {
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
        }

        uint32_t rawUniqCount = 0;
        uint32_t tailTokList[12];
        uint8_t tailTokMask[12];
        uint32_t tCount = 0;

        for (uint32_t k = 0; k < nTokQ; ++k) {
            uint32_t r = r0 + k;
            bool useBurstCi = useBurstCiArr[k];
            uint32_t ciOff = ciOffArr[k];
            uint64_t ciBase = ciBaseArr[k];
            uint32_t batchOff = k * CUBE_GQA_CI_CAP + ciOff;

            int64_t lPos = lposGm.GetValue(r);
            int64_t curVis = lPos + 1;
            if (curVis < 0) curVis = 0;
            if (curVis > static_cast<int64_t>(reqSeqLen)) curVis = static_cast<int64_t>(reqSeqLen);

            int32_t tailToks[3];
            bool validTail[3];
            bool anyTail = false;
            int32_t tailEnd = 0;
            for (uint32_t t = 0; t < 3U; ++t) {
                int32_t tok = useBurstCi ? ciBatchL.GetValue(batchOff + groups + t) : ciGm.GetValue(ciBase + groups + t);
                tailToks[t] = tok;
                bool ok = (tok >= 0 && tok < static_cast<int32_t>(reqSeqLen));
                validTail[t] = ok;
                if (ok) {
                    anyTail = true;
                    if (tok + 1 > tailEnd) tailEnd = tok + 1;
                }
            }
            int32_t vis = anyTail
                ? tailEnd
                : static_cast<int32_t>((curVis / static_cast<int64_t>(QSA_COMPRESS_RATIO)) *
                                       static_cast<int64_t>(QSA_COMPRESS_RATIO));
            int32_t visGroups = vis / static_cast<int32_t>(QSA_COMPRESS_RATIO);
            uint8_t kBit = static_cast<uint8_t>(1U << k);

            if (useBurstCi) {
                for (uint32_t j = 0; j < groups; ++j) {
                    int32_t gId = ciBatchL.GetValue(batchOff + j);
                    if (gId < 0 || gId >= visGroups || static_cast<uint32_t>(gId) >= maxGroups) continue;
                    uint32_t ug = static_cast<uint32_t>(gId);
                    uint8_t prev = maskArrU8.GetValue(ug);
                    if (prev == 0U && rawUniqCount < CUBE4_MAX_UNIQ) {
                        rawListL.SetValue(rawUniqCount++, gId);
                    }
                    maskArrU8.SetValue(ug, static_cast<uint8_t>(prev | kBit));
                }
            } else {
                for (uint32_t j = 0; j < groups; ++j) {
                    int32_t gId = ciGm.GetValue(ciBase + j);
                    if (gId < 0 || gId >= visGroups || static_cast<uint32_t>(gId) >= maxGroups) continue;
                    uint32_t ug = static_cast<uint32_t>(gId);
                    uint8_t prev = maskArrU8.GetValue(ug);
                    if (prev == 0U && rawUniqCount < CUBE4_MAX_UNIQ) {
                        rawListL.SetValue(rawUniqCount++, gId);
                    }
                    maskArrU8.SetValue(ug, static_cast<uint8_t>(prev | kBit));
                }
            }

            for (uint32_t t = 0; t < 3U; ++t) {
                if (!validTail[t]) continue;
                uint32_t tok = static_cast<uint32_t>(tailToks[t]);
                uint32_t lPage = tok / pageSize;
                if (lPage >= maxTablePages) continue;
                int32_t pPage = preloadBt ? btL.GetValue(lPage) : btGm.GetValue(lPage);
                if (pPage < 0 || static_cast<uint32_t>(pPage) >= numPages) continue;
                bool found = false;
                for (uint32_t ti = 0; ti < tCount; ++ti) {
                    if (tailTokList[ti] == tok) {
                        tailTokMask[ti] |= kBit;
                        found = true;
                        break;
                    }
                }
                if (!found && tCount < 12U) {
                    tailTokList[tCount] = tok;
                    tailTokMask[tCount] = kBit;
                    ++tCount;
                }
            }
        }

        // Single-pass compact page resolution + (pPage << 12) | tokInPage pre-packing (ZERO divisions, ZERO 2nd pass!)
        uint32_t uCount = 0;
        for (uint32_t u = 0; u < rawUniqCount; ++u) {
            uint32_t ug = static_cast<uint32_t>(rawListL.GetValue(u));
            uint32_t lPage, gOff;
            if (grpPow2) {
                lPage = ug >> grpShift;
                gOff = ug & grpMask;
            } else if (groupsPerPage > 1U) {
                lPage = static_cast<uint32_t>((static_cast<uint64_t>(ug) * gppRecip) >> 32);
                gOff = ug - lPage * groupsPerPage;
            } else {
                lPage = ug;
                gOff = 0U;
            }
            if (lPage >= maxTablePages) continue;
            int32_t pPage = preloadBt ? btL.GetValue(lPage) : btGm.GetValue(lPage);
            if (pPage < 0 || static_cast<uint32_t>(pPage) >= numPages) continue;
            uint32_t packed = (static_cast<uint32_t>(pPage) << 12) | (gOff * QSA_COMPRESS_RATIO);
            uniqBlkL.SetValue(uCount, static_cast<int32_t>(packed));
            uniqMaskL.SetValue(uCount, maskArrU8.GetValue(ug));
            ++uCount;
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID4);

        // Always run single 4-token packed pass: with Brcb + lut16x4 + V->b1 overlap,
        // per-tile cost matches Cube1 while saving up to 3.5x KV HBM reads!
        {
            uint32_t curTokStart = 0U;
            uint32_t curNTokQ = nTokQ;
            uint32_t curNRows = curNTokQ * CUBE4_HEADS;

            // 2. Load Q [curNRows, 256] -> scale in FP32 -> qPadUb [16, 256] -> qA1 in L1
            if (curNRows < CUBE4_ROWS) {
                AscendC::Duplicate<half>(qPadUb, static_cast<half>(0.0f), CUBE_GQA_M_PAD * CUBE_GQA_HEAD_DIM);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::DataCopy(outRowL, qGm[static_cast<uint64_t>(r0 + curTokStart) * CUBE4_HEADS * CUBE_GQA_HEAD_DIM],
                              curNRows * CUBE_GQA_HEAD_DIM);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
            for (uint32_t k = 0; k < curNTokQ; ++k) {
                uint32_t off = k * CUBE4_HEADS * CUBE_GQA_HEAD_DIM;
                AscendC::Cast(brc1024, outRowL[off], AscendC::RoundMode::CAST_NONE, CUBE4_HEADS * CUBE_GQA_HEAD_DIM);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(brc1024, brc1024, scale, CUBE4_HEADS * CUBE_GQA_HEAD_DIM);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(qPadUb[off], brc1024, AscendC::RoundMode::CAST_NONE, CUBE4_HEADS * CUBE_GQA_HEAD_DIM);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
            AscendC::DataCopyParams nd2nzQ(CUBE_GQA_M_PAD, 1, 15, 0);
            for (uint32_t kf = 0; kf < 16U; ++kf) {
                AscendC::DataCopy(qA1[kf * 256U], qPadUb[kf * 16U], nd2nzQ);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID4);

            // 3. Init NZ-native online softmax accumulators
            AscendC::Duplicate<float>(oAccNz, 0.0f, CUBE4_ROWS * CUBE_GQA_HEAD_DIM);
            AscendC::PipeBarrier<PIPE_V>();
            float mArr[CUBE4_ROWS];
            float lArr[CUBE4_ROWS];
            for (uint32_t row = 0; row < curNRows; ++row) {
                mArr[row] = CUBE_GQA_NEG_INF;
                lArr[row] = 0.0f;
            }

            // 4. Double-buffered tile loop over all unique blocks + tail tokens
            uint32_t uIdx = 0;
            uint32_t tIdx = 0;
            uint32_t bufCur = 0;
            uint32_t curNTok = 0;
            uint8_t colMaskArr[2][CUBE_GQA_TILE_TOK];
            uint8_t orMaskArr[2] = {0, 0};
            uint8_t andMaskArr[2] = {0, 0};
            bool blockOnlyArr[2] = {true, true};
            bool hasCur = false;

            // Prefetch tile 0 into buf 0
            {
                AscendC::LocalTensor<half> kU = kUbArr[0];
                AscendC::LocalTensor<half> vU = vUbArr[0];
                uint32_t nTok = 0;
                uint8_t orM = 0U;
                uint8_t andM = 0xFU;
                bool blkOnly = true;
                while (uIdx < uCount && nTok + QSA_COMPRESS_RATIO <= CUBE_GQA_TILE_TOK) {
                    uint8_t bm = uniqMaskL.GetValue(uIdx);
                    uint32_t pk = static_cast<uint32_t>(uniqBlkL.GetValue(uIdx));
                    ++uIdx;
                    CubeLoadBlock4(kU, vU, kGm, vGm, nTok, pk >> 12, pk & 0xFFFU, 0U, 1U, kStride0, vStride0);
                    colMaskArr[0][nTok + 0U] = bm;
                    colMaskArr[0][nTok + 1U] = bm;
                    colMaskArr[0][nTok + 2U] = bm;
                    colMaskArr[0][nTok + 3U] = bm;
                    orM |= bm;
                    andM &= bm;
                    nTok += QSA_COMPRESS_RATIO;
                }
                while (uIdx >= uCount && tIdx < tCount && nTok < CUBE_GQA_TILE_TOK) {
                    uint32_t tok = tailTokList[tIdx];
                    uint8_t tm = tailTokMask[tIdx];
                    ++tIdx;
                    blkOnly = false;
                    uint32_t lPage = tok / pageSize;
                    uint32_t tOff = tok % pageSize;
                    uint32_t pPage = static_cast<uint32_t>(preloadBt ? btL.GetValue(lPage) : btGm.GetValue(lPage));
                    CubeLoadSingleTok(kU, vU, kGm, vGm, nTok, pPage, tOff, 0U, 1U, kStride0, vStride0);
                    colMaskArr[0][nTok] = tm;
                    orM |= tm;
                    andM &= tm;
                    nTok += 1U;
                }
                if (nTok > 0) {
                    curNTok = nTok;
                    orMaskArr[0] = orM;
                    andMaskArr[0] = andM;
                    blockOnlyArr[0] = blkOnly;
                    hasCur = true;
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
                }
            }

            while (hasCur) {
                uint32_t bufNext = bufCur ^ 1U;
                uint32_t nextNTok = 0;
                bool hasNext = false;

                if (uIdx < uCount || tIdx < tCount) {
                    AscendC::LocalTensor<half> kUn = kUbArr[bufNext];
                    AscendC::LocalTensor<half> vUn = vUbArr[bufNext];
                    uint8_t orM = 0U;
                    uint8_t andM = 0xFU;
                    bool blkOnly = true;
                    while (uIdx < uCount && nextNTok + QSA_COMPRESS_RATIO <= CUBE_GQA_TILE_TOK) {
                        uint8_t bm = uniqMaskL.GetValue(uIdx);
                        uint32_t pk = static_cast<uint32_t>(uniqBlkL.GetValue(uIdx));
                        ++uIdx;
                        CubeLoadBlock4(kUn, vUn, kGm, vGm, nextNTok, pk >> 12, pk & 0xFFFU, 0U, 1U, kStride0, vStride0);
                        colMaskArr[bufNext][nextNTok + 0U] = bm;
                        colMaskArr[bufNext][nextNTok + 1U] = bm;
                        colMaskArr[bufNext][nextNTok + 2U] = bm;
                        colMaskArr[bufNext][nextNTok + 3U] = bm;
                        orM |= bm;
                        andM &= bm;
                        nextNTok += QSA_COMPRESS_RATIO;
                    }
                    while (uIdx >= uCount && tIdx < tCount && nextNTok < CUBE_GQA_TILE_TOK) {
                        uint32_t tok = tailTokList[tIdx];
                        uint8_t tm = tailTokMask[tIdx];
                        ++tIdx;
                        blkOnly = false;
                        uint32_t lPage = tok / pageSize;
                        uint32_t tOff = tok % pageSize;
                        uint32_t pPage = static_cast<uint32_t>(preloadBt ? btL.GetValue(lPage) : btGm.GetValue(lPage));
                        CubeLoadSingleTok(kUn, vUn, kGm, vGm, nextNTok, pPage, tOff, 0U, 1U, kStride0, vStride0);
                        colMaskArr[bufNext][nextNTok] = tm;
                        orM |= tm;
                        andM &= tm;
                        nextNTok += 1U;
                    }
                    if (nextNTok > 0) {
                        orMaskArr[bufNext] = orM;
                        andMaskArr[bufNext] = andM;
                        blockOnlyArr[bufNext] = blkOnly;
                        hasNext = true;
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(bufNext == 0 ? EVENT_ID2 : EVENT_ID3);
                    }
                }

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(bufCur == 0 ? EVENT_ID2 : EVENT_ID3);
                if (curNTok < CUBE_GQA_TILE_TOK) {
                    uint32_t padStart = curNTok * CUBE_GQA_HEAD_DIM;
                    uint32_t padCount = (CUBE_GQA_TILE_TOK - curNTok) * CUBE_GQA_HEAD_DIM;
                    AscendC::Duplicate<half>(kUbArr[bufCur][padStart], static_cast<half>(0.0f), padCount);
                    AscendC::Duplicate<half>(vUbArr[bufCur][padStart], static_cast<half>(0.0f), padCount);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
                }

                Cube4ProcessTile64(
                    kUbArr[bufCur], vUbArr[bufCur], qA1, pA1, b1, a2, b2, co1, co2, pPadNz,
                    brc1024, sMaskNz, lut16x4, tmp256A, tmp256B, vec16A, vec16B, oAccNz, mArr, lArr,
                    colMaskArr[bufCur], orMaskArr[bufCur], andMaskArr[bufCur], blockOnlyArr[bufCur], curNTokQ, curNTok);

                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);

                bufCur = bufNext;
                curNTok = nextNTok;
                hasCur = hasNext;
            }

            // 5. Finalize NZ-native output: normalize by 1/lArr[row] -> Cast FP16 -> Deformat NZ->ND -> burst store!
            for (uint32_t row = 0; row < curNRows; ++row) {
                vec16A.SetValue(row, (lArr[row] > 0.0f) ? (1.0f / lArr[row]) : 0.0f);
            }
            for (uint32_t row = curNRows; row < CUBE4_ROWS; ++row) {
                vec16A.SetValue(row, 0.0f);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID4);
            Cube4Brc16To1024(brc1024, vec16A);
            AscendC::Mul(oAccNz[0], oAccNz[0], brc1024, 1024U);
            AscendC::Mul(oAccNz[1024], oAccNz[1024], brc1024, 1024U);
            AscendC::Mul(oAccNz[2048], oAccNz[2048], brc1024, 1024U);
            AscendC::Mul(oAccNz[3072], oAccNz[3072], brc1024, 1024U);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(qPadUb, oAccNz, AscendC::RoundMode::CAST_NONE, CUBE4_ROWS * CUBE_GQA_HEAD_DIM);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::DataCopyParams pNz2NdOut(static_cast<uint16_t>(curNRows), 1, 0, 15);
            for (uint32_t nf = 0; nf < 16U; ++nf) {
                AscendC::DataCopy(outRowL[nf * 16U], qPadUb[nf * 256U], pNz2NdOut);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
            AscendC::DataCopy(outGm[static_cast<uint64_t>(r0 + curTokStart) * CUBE4_HEADS * CUBE_GQA_HEAD_DIM],
                              outRowL, curNRows * CUBE_GQA_HEAD_DIM);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        }
    }
}

extern "C" int launch_qsa_sparse_gqa_cube4_fp16(
    void* stream,
    void* query,
    void* key_cache,
    void* val_cache,
    void* compact_indices,
    void* bt_row,
    void* logical_pos,
    void* output,
    uint32_t rows,
    uint32_t num_pages,
    uint32_t page_size,
    uint32_t max_table_pages,
    uint32_t groups,
    uint32_t ci_stride0,
    uint32_t req_seq_len,
    uint64_t k_stride0,
    uint64_t v_stride0,
    float scale) {
    if (rows == 0) return 0;
    if ((page_size % QSA_COMPRESS_RATIO) != 0 || page_size > 4096U || groups == 0 || groups > 512U) return -1;
    if (req_seq_len > CUBE4_MAX_GROUPS * QSA_COMPRESS_RATIO || num_pages >= (1U << 20)) return -1;
    uint32_t numTasks = (rows + CUBE4_Q_PACK - 1U) / CUBE4_Q_PACK;
    uint32_t blockDim = numTasks < MAX_310P_CORES ? numTasks : MAX_310P_CORES;
    qsa_sparse_gqa_cube4_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(query),
        reinterpret_cast<uint8_t*>(key_cache),
        reinterpret_cast<uint8_t*>(val_cache),
        reinterpret_cast<uint8_t*>(compact_indices),
        reinterpret_cast<uint8_t*>(bt_row),
        reinterpret_cast<uint8_t*>(logical_pos),
        reinterpret_cast<uint8_t*>(output),
        rows,
        num_pages,
        page_size,
        max_table_pages,
        groups,
        ci_stride0,
        req_seq_len,
        k_stride0,
        v_stride0,
        scale);
    return 0;
}
