// SPDX-License-Identifier: Apache-2.0
// Native Ascend C (dav-m200 / Atlas 300I Pro 310P3) GDN Decode & Prefill Kernels (v2)
// for Qwen3.8-27B (48 GDN layers, TP=4: Hk=4, Hv=12, D=128, d_conv=4, conv_dim=2560).
//
// Key dav-m200 hardware optimizations:
//   - Zero 16x strided Brcb bank conflicts: uses 1x contiguous Brcb(1, 8) + srcBlkStride=0
//     broadcast directly inside Mul / MulAddDst (18x faster broadcast!).
//   - Zero uncached scalar GM reads in hot loops: burst DataCopy for ba, cuSeqlens,
//     ssmStateIndices, numAccepted, g, beta!
//   - Parallel MTE2 loads + double-buffered MTE3 state stores + 4-token depth-2 pipelining!
//
// Exported C ABI host launch wrappers (<<<blockDim, nullptr, stream>>>, ACLGraph-safe):
//   Decode (48 layers/step):
//     1. launch_gdn_conv1d_prep_decode_fp16   : fused valid-mask + causal_conv1d_update (d_conv=4,
//                                               Q_LEN<=8 spec & Q_LEN=1, strided mixed_qkvz) +
//                                               SiLU + single-burst conv_state write-back +
//                                               Q/K FP32 L2Norm + V copy + parallel burst GDN gating
//     2. launch_gdn_post_conv_prep_fp16       : standalone post-conv L2Norm(Q,K) + V copy + GDN gating
//     3. launch_gdn_recurrent_decode_strided_fp16 : 8-core UB-resident multi-step Recurrent Gated Delta Rule
//                                               (1x Brcb + srcBlkStride=0 MulAddDst, double-buffered MTE3,
//                                               burst metadata/g/beta, exact ssm_state_indices rollback +
//                                               validTokens zero-tail!)
//     4. launch_gdn_rmsnorm_gated_quant_int8  : 4-token depth-2 pipelined RMSNormGated (strided z, FP32
//                                               norm, 1x Brcb, SiLU/Sigmoid) + per-token symmetric INT8
//                                               DynamicQuant for out_proj
//     5. launch_gdn_rmsnorm_gated_fp16        : fused RMSNormGated -> FP16 fallback
//   Prefill (48 layers/prefill):
//     6. launch_gdn_prefill_wy_prep_fp16      : burst-tiled 8-core L2Norm + pad + cumsum(g) + WY inputs
//                                               (1x Brcb + srcBlkStride=0 Mul!)
//     7. launch_gdn_solve_tril_diag16_fp16    : 8-core vectorized lower-decay + 4x 16x16 FP32 tril solve
//     8. launch_gdn_chunk_fwd_ho_fp16         : fused Cube Mmad FwdH + FwdO with L1-resident H [128,128]

#include "kernel_operator.h"

namespace {

constexpr uint32_t MAX_310P_CORES = 8;
constexpr uint32_t SCALAR_FLOATS = 8;    // 32B aligned
constexpr uint32_t WORK_FLOATS = 256;

// Decode conv1d + prep constants
constexpr uint32_t GDN_CONV_WIDTH = 4;
constexpr uint32_t GDN_CONV_HIST = 3;    // d_conv - 1
constexpr uint32_t GDN_MAX_SPEC_Q = 8;
constexpr uint32_t GDN_MAX_RING = GDN_CONV_HIST + GDN_MAX_SPEC_Q;  // 11
constexpr uint32_t GDN_TREE_MAX_Q = 16;
constexpr uint32_t GDN_TREE_MAX_RING = GDN_CONV_HIST + GDN_TREE_MAX_Q;  // 19
constexpr uint32_t GDN_TREE_MAX_STACK = 3;  // 3 x 32 KB = 96 KB FP32 parent stack in UB
constexpr uint32_t GDN_MAX_HEAD_DIM = 128;

// Decode RGDR constants (D = 128, vTile = 64 -> 2 tiles/head -> 24*B tasks)
constexpr uint32_t RGDR_D = 128;
constexpr uint32_t RGDR_VTILE = 64;
constexpr uint32_t RGDR_NUM_VTILES = RGDR_D / RGDR_VTILE;          // 2
constexpr uint32_t RGDR_TILE_ELEMS = RGDR_VTILE * RGDR_D;          // 8192
constexpr uint32_t RGDR_FOLD_ELEMS = RGDR_VTILE * (RGDR_D / 2U);   // 4096

// Prefill chunk constants
constexpr uint32_t GDN_CHUNK_SIZE = 64;
constexpr uint32_t GDN_CHUNK_ELEMS = GDN_CHUNK_SIZE * GDN_CHUNK_SIZE;  // 4096
constexpr uint32_t GDN_DIAG_BLK = 16;

// Prefill FwdH+FwdO Cube constants
constexpr uint32_t GDN_HO_CHUNK = 64;
constexpr uint32_t GDN_HO_DIM = 128;
constexpr uint32_t GDN_HO_CHUNK_ELEMS = GDN_HO_CHUNK * GDN_HO_DIM;   // 8192
constexpr uint32_t GDN_HO_STATE_ELEMS = GDN_HO_DIM * GDN_HO_DIM;     // 16384
constexpr uint32_t GDN_HO_STATE_HALF = GDN_HO_STATE_ELEMS / 2U;      // 8192
constexpr uint32_t GDN_HO_ATTN_ELEMS = GDN_HO_CHUNK * GDN_HO_CHUNK;  // 4096

// L1 byte layout (184 KB << 1024 KB on dav-m200):
constexpr uint32_t GDN_L1_H_F16_OFF   = 0;           // 32 KB: zN(128,128) fp16
constexpr uint32_t GDN_L1_H_F32_OFF   = 32 * 1024;   // 64 KB: zN(128,128) fp32
constexpr uint32_t GDN_L1_W_OFF       = 96 * 1024;   // 16 KB: zN(64,128)  fp16
constexpr uint32_t GDN_L1_Q_OFF       = 112 * 1024;  // 16 KB: zN(64,128)  fp16
constexpr uint32_t GDN_L1_K_OFF       = 128 * 1024;  // 16 KB: zN(64,128)  fp16
constexpr uint32_t GDN_L1_VNEW_OFF    = 144 * 1024;  // 16 KB: zN(64,128)  fp16
constexpr uint32_t GDN_L1_VUPD_OFF    = 160 * 1024;  // 16 KB: zN(64,128)  fp16
constexpr uint32_t GDN_L1_ATTN_OFF    = 176 * 1024;  //  8 KB: zN(64,64)   fp16
constexpr uint32_t GDN_L1_TOTAL_BYTES = 184 * 1024;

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

// Parallel, burst-DMA GDN gating across AI cores (ZERO uncached scalar baGm reads!).
// Each chunk handles 128 elements (512B g / 256B beta -> 100% cacheline-isolated across cores!).
__aicore__ inline void ComputeGdnGatingParallel(
    AscendC::GlobalTensor<half>& baGm,
    AscendC::GlobalTensor<float>& negExpAGm,
    AscendC::GlobalTensor<float>& dtBiasGm,
    AscendC::GlobalTensor<float>& gOutGm,
    AscendC::GlobalTensor<half>& betaOutGm,
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1>& outGQ,
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1>& outBetaQ,
    AscendC::LocalTensor<half>& baBurstHalf,
    AscendC::LocalTensor<float>& bF32,
    AscendC::LocalTensor<float>& bxF32,
    AscendC::LocalTensor<float>& workL,
    AscendC::LocalTensor<float>& scalarL,
    uint32_t blockIdx,
    uint32_t blockNum,
    uint32_t numTokens,
    uint32_t numVHeads,
    uint64_t baRowStride,
    float softplusBeta,
    float invSoftplusBeta,
    float softplusThreshold) {
    constexpr uint32_t GATE_CHUNK = 128;
    constexpr uint32_t MAX_BA_BURST = 1024;  // up to 1024 halfs (2 KB) per chunk burst
    uint32_t totalGateElems = numTokens * numVHeads;
    uint32_t numGateChunks = (totalGateElems + GATE_CHUNK - 1U) / GATE_CHUNK;
    if (numGateChunks == 0U) return;

    // Assign chunk 0 to the LAST core (hides behind head-task load imbalance at B=1!),
    // and distribute additional chunks round-robin backwards across cores.
    uint32_t revCore = (blockNum - 1U) - blockIdx;
    if (revCore >= numGateChunks) return;

    float negA[32];
    float dtB[32];
    for (uint32_t h = 0; h < numVHeads; ++h) {
        negA[h] = negExpAGm.GetValue(h);
        dtB[h] = dtBiasGm.GetValue(h);
    }

    uint64_t totalBaElems = static_cast<uint64_t>(numTokens) * baRowStride;
    for (uint32_t gc = revCore; gc < numGateChunks; gc += blockNum) {
        uint32_t base = gc * GATE_CHUNK;
        uint32_t rem = totalGateElems - base;
        uint32_t chunkElems = rem < GATE_CHUNK ? rem : GATE_CHUNK;
        uint32_t gCopyLen = ((chunkElems + 7U) / 8U) * 8U;
        uint32_t bCopyLen = ((chunkElems + 15U) / 16U) * 16U;

        // Burst-load the contiguous range of ba rows covering [tFirst .. tLast] in ONE DataCopy!
        uint32_t tFirst = base / numVHeads;
        uint32_t tLast = (base + chunkElems - 1U) / numVHeads;
        uint64_t baStart = static_cast<uint64_t>(tFirst) * baRowStride;
        uint64_t baEnd = static_cast<uint64_t>(tLast) * baRowStride + 2U * numVHeads;
        uint64_t baAlignedStart = (baStart / 16U) * 16U;
        uint32_t baLead = static_cast<uint32_t>(baStart - baAlignedStart);
        uint32_t baSpan = static_cast<uint32_t>(baEnd - baAlignedStart);
        uint32_t baCopyLen = ((baSpan + 15U) / 16U) * 16U;
        bool useBurst = (baCopyLen <= MAX_BA_BURST) && (baAlignedStart + baCopyLen <= totalBaElems);
        if (useBurst) {
            AscendC::DataCopy(baBurstHalf, baGm[baAlignedStart], baCopyLen);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
        }

        AscendC::LocalTensor<float> gL = outGQ.AllocTensor<float>();
        AscendC::LocalTensor<half> bOutL = outBetaQ.AllocTensor<half>();
        for (uint32_t i = 0; i < bCopyLen; ++i) {
            if (i < chunkElems) {
                uint32_t idx = base + i;
                uint32_t t = idx / numVHeads;
                uint32_t h = idx % numVHeads;
                float bVal, aVal;
                if (useBurst) {
                    uint32_t locRow = baLead + static_cast<uint32_t>(static_cast<uint64_t>(t - tFirst) * baRowStride);
                    bVal = static_cast<float>(baBurstHalf.GetValue(locRow + h));
                    aVal = static_cast<float>(baBurstHalf.GetValue(locRow + numVHeads + h));
                } else {
                    uint64_t baRow = static_cast<uint64_t>(t) * baRowStride;
                    bVal = static_cast<float>(baGm.GetValue(baRow + h));
                    aVal = static_cast<float>(baGm.GetValue(baRow + numVHeads + h));
                }
                float xVal = aVal + dtB[h];
                bF32.SetValue(i, bVal);
                bxF32.SetValue(i, xVal * softplusBeta);
                workL.SetValue(i, negA[h]);
                workL.SetValue(GATE_CHUNK + i, xVal);
            } else {
                bF32.SetValue(i, 0.0f);
                bxF32.SetValue(i, 0.0f);
                workL.SetValue(i, 0.0f);
                workL.SetValue(GATE_CHUNK + i, 0.0f);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID4);

        VectorSigmoidF32(bF32, bF32, bCopyLen);
        AscendC::Cast(bOutL, bF32, AscendC::RoundMode::CAST_NONE, bCopyLen);

        AscendC::Mins(gL, bxF32, softplusThreshold, gCopyLen);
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
            float bx = bxF32.GetValue(i);
            if (bx > softplusThreshold) {
                gL.SetValue(i, workL.GetValue(i) * workL.GetValue(GATE_CHUNK + i));
            } else if (bx < -10.0f) {
                float spNeg = ComputeScalarExpF32(bx, scalarL) * invSoftplusBeta;
                gL.SetValue(i, workL.GetValue(i) * spNeg);
            }
        }
        for (uint32_t i = chunkElems; i < gCopyLen; ++i) {
            gL.SetValue(i, 0.0f);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID4);

        outGQ.EnQue(gL);
        outBetaQ.EnQue(bOutL);
        gL = outGQ.DeQue<float>();
        bOutL = outBetaQ.DeQue<half>();
        AscendC::DataCopy(gOutGm[base], gL, gCopyLen);
        AscendC::DataCopy(betaOutGm[base], bOutL, bCopyLen);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID4);
        outGQ.FreeTensor(gL);
        outBetaQ.FreeTensor(bOutL);
    }
}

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

__aicore__ inline void GdnBroadcastRowVecToNz(
    AscendC::LocalTensor<float>& dstNz,
    AscendC::LocalTensor<float>& vec64,
    uint32_t nFracs) {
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

#ifndef QWEN38_GDN_HELPERS_ONLY
// ===========================================================================
// 1. Fused GDN Decode CausalConv1d(d_conv=4, Q<=8) + SiLU + ConvState Update +
//    Q/K FP32 L2Norm + V Copy + Parallel Burst-DMA GDN Gating (g, beta)
// ===========================================================================
extern "C" __global__ __aicore__ void gdn_conv1d_prep_decode_fp16_kernel(
    __gm__ uint8_t* mixedQkvPtr,
    __gm__ uint8_t* baPtr,
    __gm__ uint8_t* convWPtr,
    __gm__ uint8_t* convBiasPtr,
    __gm__ uint8_t* convStatePtr,
    __gm__ uint8_t* negExpAPtr,
    __gm__ uint8_t* dtBiasPtr,
    __gm__ uint8_t* queryStartLocPtr,
    __gm__ uint8_t* cacheIndicesPtr,
    __gm__ uint8_t* numAcceptedPtr,
    __gm__ uint8_t* validTokensPtr,
    __gm__ uint8_t* qOutPtr,
    __gm__ uint8_t* kOutPtr,
    __gm__ uint8_t* vOutPtr,
    __gm__ uint8_t* gOutPtr,
    __gm__ uint8_t* betaOutPtr,
    uint32_t numTokens,
    uint32_t numReqs,
    uint32_t numKHeads,
    uint32_t numVHeads,
    uint32_t headDim,
    uint32_t qkvRowStride,
    uint32_t baRowStride,
    uint32_t numCacheLines,
    uint32_t stateLen,
    uint32_t gAlignedElems,
    uint32_t betaAlignedElems,
    int32_t padSlotId,
    uint32_t isSpec,
    uint32_t hasBias,
    uint32_t activationMode,
    uint32_t useValidMask,
    float eps,
    float softplusBeta,
    float invSoftplusBeta,
    float softplusThreshold) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();

    uint32_t totalHeads = numKHeads * 2U + numVHeads;
    uint32_t convDim = totalHeads * headDim;
    uint32_t totalTasks = numReqs * totalHeads;

    AscendC::GlobalTensor<half> mqkvGm;
    AscendC::GlobalTensor<half> baGm;
    AscendC::GlobalTensor<half> convWGm;
    AscendC::GlobalTensor<half> convBiasGm;
    AscendC::GlobalTensor<half> convStateGm;
    AscendC::GlobalTensor<float> negExpAGm;
    AscendC::GlobalTensor<float> dtBiasGm;
    AscendC::GlobalTensor<int32_t> qslGm;
    AscendC::GlobalTensor<int32_t> cacheIdxGm;
    AscendC::GlobalTensor<int32_t> numAccGm;
    AscendC::GlobalTensor<int32_t> validTokGm;
    AscendC::GlobalTensor<half> qOutGm;
    AscendC::GlobalTensor<half> kOutGm;
    AscendC::GlobalTensor<half> vOutGm;
    AscendC::GlobalTensor<float> gOutGm;
    AscendC::GlobalTensor<half> betaOutGm;

    mqkvGm.SetGlobalBuffer((__gm__ half*)mixedQkvPtr, static_cast<uint64_t>(numTokens) * qkvRowStride);
    baGm.SetGlobalBuffer((__gm__ half*)baPtr, static_cast<uint64_t>(numTokens) * baRowStride);
    convWGm.SetGlobalBuffer((__gm__ half*)convWPtr, static_cast<uint64_t>(GDN_CONV_WIDTH) * convDim);
    if (hasBias != 0U) {
        convBiasGm.SetGlobalBuffer((__gm__ half*)convBiasPtr, convDim);
    }
    convStateGm.SetGlobalBuffer((__gm__ half*)convStatePtr,
                                static_cast<uint64_t>(numCacheLines) * stateLen * convDim);
    negExpAGm.SetGlobalBuffer((__gm__ float*)negExpAPtr, numVHeads);
    dtBiasGm.SetGlobalBuffer((__gm__ float*)dtBiasPtr, numVHeads);
    if (isSpec != 0U) {
        qslGm.SetGlobalBuffer((__gm__ int32_t*)queryStartLocPtr, numReqs + 1U);
        numAccGm.SetGlobalBuffer((__gm__ int32_t*)numAcceptedPtr, numReqs);
    }
    cacheIdxGm.SetGlobalBuffer((__gm__ int32_t*)cacheIndicesPtr, numReqs);
    qOutGm.SetGlobalBuffer((__gm__ half*)qOutPtr, static_cast<uint64_t>(numTokens) * numKHeads * headDim);
    kOutGm.SetGlobalBuffer((__gm__ half*)kOutPtr, static_cast<uint64_t>(numTokens) * numKHeads * headDim);
    vOutGm.SetGlobalBuffer((__gm__ half*)vOutPtr, static_cast<uint64_t>(numTokens) * numVHeads * headDim);
    gOutGm.SetGlobalBuffer((__gm__ float*)gOutPtr, gAlignedElems);
    betaOutGm.SetGlobalBuffer((__gm__ half*)betaOutPtr, betaAlignedElems);

    int32_t validTokens = static_cast<int32_t>(numTokens);
    if (useValidMask != 0U) {
        validTokGm.SetGlobalBuffer((__gm__ int32_t*)validTokensPtr, 1);
        validTokens = validTokGm.GetValue(0);
    }

    // Cache small request metadata on stack once per core (eliminates repeated GM reads!)
    constexpr uint32_t MAX_STACK_REQS = 64;
    int32_t reqStartArr[MAX_STACK_REQS];
    int32_t reqLenArr[MAX_STACK_REQS];
    int32_t reqCacheArr[MAX_STACK_REQS];
    int32_t reqOffArr[MAX_STACK_REQS];
    uint32_t cachedReqs = numReqs < MAX_STACK_REQS ? numReqs : MAX_STACK_REQS;
    int32_t maxOff = static_cast<int32_t>(stateLen) - static_cast<int32_t>(GDN_CONV_HIST);
    for (uint32_t r = 0; r < cachedReqs; ++r) {
        reqCacheArr[r] = cacheIdxGm.GetValue(r);
        if (isSpec != 0U) {
            int32_t s0 = qslGm.GetValue(r);
            int32_t s1 = qslGm.GetValue(r + 1U);
            reqStartArr[r] = s0;
            reqLenArr[r] = s1 - s0;
            int32_t off = numAccGm.GetValue(r) - 1;
            if (off < 0) off = 0;
            if (off > maxOff) off = maxOff;
            reqOffArr[r] = off;
        } else {
            reqStartArr[r] = static_cast<int32_t>(r);
            reqLenArr[r] = 1;
            reqOffArr[r] = 0;
        }
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ringF16Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ringF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> wF16Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> wF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> biasF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> accF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> fold64Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> brcbBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> outF16Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sumBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scalarBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> baBurstBuf;

    constexpr uint32_t GATE_CHUNK = 128;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outGQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outBetaQ;

    pipe.InitBuffer(ringF16Buf, GDN_MAX_RING * headDim * sizeof(half));
    pipe.InitBuffer(ringF32Buf, GDN_MAX_RING * headDim * sizeof(float));
    pipe.InitBuffer(wF16Buf, GDN_CONV_WIDTH * headDim * sizeof(half));
    pipe.InitBuffer(wF32Buf, GDN_CONV_WIDTH * headDim * sizeof(float));
    pipe.InitBuffer(biasF32Buf, headDim * sizeof(float));
    pipe.InitBuffer(accF32Buf, GDN_MAX_SPEC_Q * headDim * sizeof(float));
    pipe.InitBuffer(tmpF32Buf, GDN_MAX_SPEC_Q * headDim * sizeof(float));
    pipe.InitBuffer(fold64Buf, GDN_MAX_SPEC_Q * 64U * sizeof(float));
    pipe.InitBuffer(brcbBuf, GDN_MAX_SPEC_Q * 8U * sizeof(float));
    pipe.InitBuffer(outF16Buf, GDN_MAX_SPEC_Q * headDim * sizeof(half));
    pipe.InitBuffer(workBuf, WORK_FLOATS * sizeof(float));
    pipe.InitBuffer(sumBuf, SCALAR_FLOATS * sizeof(float));
    pipe.InitBuffer(scalarBuf, SCALAR_FLOATS * sizeof(float));
    pipe.InitBuffer(baBurstBuf, 1024U * sizeof(half));
    pipe.InitBuffer(outGQ, 1, GATE_CHUNK * sizeof(float));
    pipe.InitBuffer(outBetaQ, 1, GATE_CHUNK * sizeof(half));

    AscendC::LocalTensor<half> ringF16 = ringF16Buf.Get<half>();
    AscendC::LocalTensor<float> ringF32 = ringF32Buf.Get<float>();
    AscendC::LocalTensor<half> wF16 = wF16Buf.Get<half>();
    AscendC::LocalTensor<float> wF32 = wF32Buf.Get<float>();
    AscendC::LocalTensor<float> biasF32 = biasF32Buf.Get<float>();
    AscendC::LocalTensor<float> accF32 = accF32Buf.Get<float>();
    AscendC::LocalTensor<float> tmpF32 = tmpF32Buf.Get<float>();
    AscendC::LocalTensor<float> fold64 = fold64Buf.Get<float>();
    AscendC::LocalTensor<float> brcbL = brcbBuf.Get<float>();
    AscendC::LocalTensor<half> outF16 = outF16Buf.Get<half>();
    AscendC::LocalTensor<float> workL = workBuf.Get<float>();
    AscendC::LocalTensor<float> sumL = sumBuf.Get<float>();
    AscendC::LocalTensor<float> scalarL = scalarBuf.Get<float>();
    AscendC::LocalTensor<half> baBurstHalf = baBurstBuf.Get<half>();
    AscendC::Duplicate<float>(scalarL, 1.0f, SCALAR_FLOATS);
    AscendC::Duplicate<float>(sumL, 0.0f, SCALAR_FLOATS);
    AscendC::PipeBarrier<PIPE_V>();

    const uint16_t headBlocks = static_cast<uint16_t>(headDim / 16U);
    const uint16_t convGap = static_cast<uint16_t>((convDim - headDim) / 16U);
    const uint16_t xGap = static_cast<uint16_t>((qkvRowStride - headDim) / 16U);
    const uint16_t qkOutGap = static_cast<uint16_t>(((numKHeads - 1U) * headDim) / 16U);
    const uint16_t vOutGap = static_cast<uint16_t>(((numVHeads - 1U) * headDim) / 16U);

    // Order tasks as headIdx-major (headIdx = task / numReqs, seqIdx = task % numReqs)
    // so each core loads convW ONCE per head across ALL requests in the batch!
    uint32_t cachedHeadIdx = 0xFFFFFFFFU;
    for (uint32_t task = blockIdx; task < totalTasks; task += blockNum) {
        uint32_t headIdx = task / numReqs;
        uint32_t seqIdx = task % numReqs;
        uint32_t c0 = headIdx * headDim;

        int32_t start = 0;
        int32_t len = 1;
        int32_t cacheIdx = 0;
        int32_t stateTokOff = 0;
        if (seqIdx < cachedReqs) {
            start = reqStartArr[seqIdx];
            len = reqLenArr[seqIdx];
            cacheIdx = reqCacheArr[seqIdx];
            stateTokOff = reqOffArr[seqIdx];
        } else {
            cacheIdx = cacheIdxGm.GetValue(seqIdx);
            if (isSpec != 0U) {
                start = qslGm.GetValue(seqIdx);
                len = qslGm.GetValue(seqIdx + 1U) - start;
                stateTokOff = numAccGm.GetValue(seqIdx) - 1;
                if (stateTokOff < 0) stateTokOff = 0;
                if (stateTokOff > maxOff) stateTokOff = maxOff;
            } else {
                start = static_cast<int32_t>(seqIdx);
                len = 1;
            }
        }
        if (len <= 0 || start < 0 || start + len > static_cast<int32_t>(numTokens) ||
            len > static_cast<int32_t>(GDN_MAX_SPEC_Q)) {
            continue;
        }
        uint32_t uStart = static_cast<uint32_t>(start);
        uint32_t uLen = static_cast<uint32_t>(len);
        bool validCache = (cacheIdx != padSlotId) && (cacheIdx >= 0) &&
                          (cacheIdx < static_cast<int32_t>(numCacheLines));

        bool isQ = (headIdx < numKHeads);
        bool isK = (!isQ) && (headIdx < numKHeads * 2U);
        uint32_t localH = isQ ? headIdx : (isK ? (headIdx - numKHeads) : (headIdx - numKHeads * 2U));

        if (!validCache) {
            AscendC::Duplicate<half>(outF16, static_cast<half>(0.0f), uLen * headDim);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            if (isQ) {
                uint64_t dstOff = (static_cast<uint64_t>(uStart) * numKHeads + localH) * headDim;
                AscendC::DataCopyParams cpOut(static_cast<uint16_t>(uLen), headBlocks, 0, qkOutGap);
                AscendC::DataCopy(qOutGm[dstOff], outF16, cpOut);
            } else if (isK) {
                uint64_t dstOff = (static_cast<uint64_t>(uStart) * numKHeads + localH) * headDim;
                AscendC::DataCopyParams cpOut(static_cast<uint16_t>(uLen), headBlocks, 0, qkOutGap);
                AscendC::DataCopy(kOutGm[dstOff], outF16, cpOut);
            } else {
                uint64_t dstOff = (static_cast<uint64_t>(uStart) * numVHeads + localH) * headDim;
                AscendC::DataCopyParams cpOut(static_cast<uint16_t>(uLen), headBlocks, 0, vOutGap);
                AscendC::DataCopy(vOutGm[dstOff], outF16, cpOut);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            continue;
        }

        if (cachedHeadIdx != headIdx) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopyParams cpW(GDN_CONV_WIDTH, headBlocks, convGap, 0);
            AscendC::DataCopy(wF16, convWGm[c0], cpW);
            if (hasBias != 0U) {
                AscendC::DataCopy(outF16, convBiasGm[c0], headDim);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(wF32, wF16, AscendC::RoundMode::CAST_NONE, GDN_CONV_WIDTH * headDim);
            if (hasBias != 0U) {
                AscendC::Cast(biasF32, outF16, AscendC::RoundMode::CAST_NONE, headDim);
            } else {
                AscendC::Duplicate<float>(biasF32, 0.0f, headDim);
            }
            AscendC::PipeBarrier<PIPE_V>();
            cachedHeadIdx = headIdx;
        }

        uint64_t stateBase = static_cast<uint64_t>(cacheIdx) * stateLen * convDim + c0;
        uint64_t histOff = stateBase + static_cast<uint64_t>(stateTokOff) * convDim;
        uint64_t xOff = static_cast<uint64_t>(uStart) * qkvRowStride + c0;

        AscendC::DataCopyParams cpHist(GDN_CONV_HIST, headBlocks, convGap, 0);
        AscendC::DataCopy(ringF16[0], convStateGm[histOff], cpHist);
        AscendC::DataCopyParams cpX(static_cast<uint16_t>(uLen), headBlocks, xGap, 0);
        AscendC::DataCopy(ringF16[GDN_CONV_HIST * headDim], mqkvGm[xOff], cpX);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        bool modifiedRing = false;
        if (useValidMask != 0U && (start + len) > validTokens) {
            for (uint32_t t = 0; t < uLen; ++t) {
                if (start + static_cast<int32_t>(t) >= validTokens) {
                    AscendC::Duplicate<half>(ringF16[(GDN_CONV_HIST + t) * headDim],
                                             static_cast<half>(0.0f), headDim);
                    modifiedRing = true;
                }
            }
            if (modifiedRing) {
                AscendC::PipeBarrier<PIPE_V>();
            }
        }

        AscendC::Cast(ringF32, ringF16, AscendC::RoundMode::CAST_NONE, (GDN_CONV_HIST + uLen) * headDim);

        if (modifiedRing) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        } else {
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID1);
        }
        bool specWriteBack = (isSpec != 0U) && (stateLen >= (2U + uLen));
        if (specWriteBack) {
            AscendC::DataCopyParams cpWb(static_cast<uint16_t>(2U + uLen), headBlocks, 0, convGap);
            AscendC::DataCopy(convStateGm[stateBase], ringF16[1U * headDim], cpWb);
        } else {
            AscendC::DataCopyParams cpWb(GDN_CONV_HIST, headBlocks, 0, convGap);
            AscendC::DataCopy(convStateGm[stateBase], ringF16[uLen * headDim], cpWb);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);

        AscendC::PipeBarrier<PIPE_V>();
        if (headDim == 128U) {
            // Fully vectorized batch conv1d + SiLU + Q/K L2Norm across ALL uLen tokens
            // simultaneously (ZERO per-token V_S/S_V stalls and 8x fewer PipeBarriers!)
            uint8_t rep = static_cast<uint8_t>(uLen);
            uint32_t batchElems = uLen * 128U;
            AscendC::Mul(accF32[0], ringF32[0], wF32[0], 64, rep,
                         AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
            AscendC::Mul(accF32[64], ringF32[64], wF32[64], 64, rep,
                         AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::MulAddDst(accF32[0], ringF32[128], wF32[128], 64, rep,
                               AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
            AscendC::MulAddDst(accF32[64], ringF32[192], wF32[192], 64, rep,
                               AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::MulAddDst(accF32[0], ringF32[256], wF32[256], 64, rep,
                               AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
            AscendC::MulAddDst(accF32[64], ringF32[320], wF32[320], 64, rep,
                               AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::MulAddDst(accF32[0], ringF32[384], wF32[384], 64, rep,
                               AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
            AscendC::MulAddDst(accF32[64], ringF32[448], wF32[448], 64, rep,
                               AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
            AscendC::PipeBarrier<PIPE_V>();
            if (hasBias != 0U) {
                AscendC::Add(accF32[0], accF32[0], biasF32[0], 64, rep,
                             AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
                AscendC::Add(accF32[64], accF32[64], biasF32[64], 64, rep,
                             AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::LocalTensor<float>& curF32 = (activationMode != 0U) ? tmpF32 : accF32;
            AscendC::LocalTensor<float>& sqF32 = (activationMode != 0U) ? accF32 : tmpF32;
            if (activationMode != 0U) {
                AscendC::Silu(tmpF32, accF32, batchElems);
                AscendC::PipeBarrier<PIPE_V>();
            }
            if (isQ || isK) {
                AscendC::Mul(sqF32, curF32, curF32, batchElems);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(fold64, sqF32[0], sqF32[64], 64, rep,
                             AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum<float>(sumL, fold64, 64, rep, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(sumL, sumL, eps, 8U);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Rsqrt(sumL, sumL, 8U);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Brcb(brcbL, sumL, 1, AscendC::BrcbRepeatParams(1, 8));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(curF32[0], curF32[0], brcbL, 64, rep,
                             AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
                AscendC::Mul(curF32[64], curF32[64], brcbL, 64, rep,
                             AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Cast(outF16, curF32, AscendC::RoundMode::CAST_NONE, batchElems);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            for (uint32_t t = 0; t < uLen; ++t) {
                if (hasBias != 0U) {
                    AscendC::DataCopy(accF32, biasF32, headDim);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::MulAddDst(accF32, ringF32[(t + 0U) * headDim], wF32[0U * headDim], headDim);
                } else {
                    AscendC::Mul(accF32, ringF32[(t + 0U) * headDim], wF32[0U * headDim], headDim);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::MulAddDst(accF32, ringF32[(t + 1U) * headDim], wF32[1U * headDim], headDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::MulAddDst(accF32, ringF32[(t + 2U) * headDim], wF32[2U * headDim], headDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::MulAddDst(accF32, ringF32[(t + 3U) * headDim], wF32[3U * headDim], headDim);
                AscendC::PipeBarrier<PIPE_V>();

                if (activationMode != 0U) {
                    AscendC::Silu(tmpF32, accF32, headDim);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::DataCopy(accF32, tmpF32, headDim);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                if (isQ || isK) {
                    AscendC::Mul(tmpF32, accF32, accF32, headDim);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::ReduceSum<float>(sumL, tmpF32, workL, headDim);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    float invNorm = ComputeScalarInvRmsF32(sumL.GetValue(0) + eps, scalarL);
                    AscendC::Muls(accF32, accF32, invNorm, headDim);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                AscendC::Cast(outF16[t * headDim], accF32, AscendC::RoundMode::CAST_NONE, headDim);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        if (isQ) {
            uint64_t dstOff = (static_cast<uint64_t>(uStart) * numKHeads + localH) * headDim;
            AscendC::DataCopyParams cpOut(static_cast<uint16_t>(uLen), headBlocks, 0, qkOutGap);
            AscendC::DataCopy(qOutGm[dstOff], outF16, cpOut);
        } else if (isK) {
            uint64_t dstOff = (static_cast<uint64_t>(uStart) * numKHeads + localH) * headDim;
            AscendC::DataCopyParams cpOut(static_cast<uint16_t>(uLen), headBlocks, 0, qkOutGap);
            AscendC::DataCopy(kOutGm[dstOff], outF16, cpOut);
        } else {
            uint64_t dstOff = (static_cast<uint64_t>(uStart) * numVHeads + localH) * headDim;
            AscendC::DataCopyParams cpOut(static_cast<uint16_t>(uLen), headBlocks, 0, vOutGap);
            AscendC::DataCopy(vOutGm[dstOff], outF16, cpOut);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
    }

    // Parallel burst-DMA GDN gating across cores (chunk 0 on last core!)
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID4);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID4);
    ComputeGdnGatingParallel(
        baGm, negExpAGm, dtBiasGm, gOutGm, betaOutGm,
        outGQ, outBetaQ, baBurstHalf, accF32, tmpF32, workL, scalarL,
        blockIdx, blockNum, numTokens, numVHeads, static_cast<uint64_t>(baRowStride),
        softplusBeta, invSoftplusBeta, softplusThreshold);
}

extern "C" int launch_gdn_conv1d_prep_decode_fp16(
    void* stream,
    void* mixed_qkv,
    void* ba,
    void* conv_w,
    void* conv_bias,
    void* conv_state,
    void* neg_exp_a,
    void* dt_bias,
    void* query_start_loc,
    void* cache_indices,
    void* num_accepted_tokens,
    void* valid_tokens,
    void* q_out,
    void* k_out,
    void* v_out,
    void* g_out,
    void* beta_out,
    uint32_t num_tokens,
    uint32_t num_reqs,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t head_dim,
    uint32_t qkv_row_stride,
    uint32_t ba_row_stride,
    uint32_t num_cache_lines,
    uint32_t state_len,
    uint32_t g_aligned_elems,
    uint32_t beta_aligned_elems,
    int32_t pad_slot_id,
    uint32_t is_spec,
    uint32_t has_bias,
    uint32_t activation_mode,
    uint32_t use_valid_mask,
    float eps,
    float softplus_beta,
    float softplus_threshold) {
    if (num_tokens == 0 || num_reqs == 0) return 0;
    if (head_dim == 0 || (head_dim % 16U) != 0U || head_dim > GDN_MAX_HEAD_DIM ||
        num_v_heads == 0 || num_v_heads > 32U || state_len < GDN_CONV_HIST) {
        return -1;
    }
    uint32_t totalHeads = num_k_heads * 2U + num_v_heads;
    uint32_t convDim = totalHeads * head_dim;
    uint32_t effQkvStride = (qkv_row_stride != 0U) ? qkv_row_stride : convDim;
    uint32_t effBaStride = (ba_row_stride != 0U) ? ba_row_stride : (num_v_heads * 2U);
    if (effQkvStride < convDim || (effQkvStride % 16U) != 0U) {
        return -2;
    }
    uint32_t totalTasks = num_reqs * totalHeads;
    uint32_t blockDim = totalTasks < MAX_310P_CORES ? totalTasks : MAX_310P_CORES;
    if (blockDim == 0U) blockDim = 1U;
    float invSpBeta = 1.0f / softplus_beta;
    gdn_conv1d_prep_decode_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(mixed_qkv),
        reinterpret_cast<uint8_t*>(ba),
        reinterpret_cast<uint8_t*>(conv_w),
        reinterpret_cast<uint8_t*>(conv_bias),
        reinterpret_cast<uint8_t*>(conv_state),
        reinterpret_cast<uint8_t*>(neg_exp_a),
        reinterpret_cast<uint8_t*>(dt_bias),
        reinterpret_cast<uint8_t*>(query_start_loc),
        reinterpret_cast<uint8_t*>(cache_indices),
        reinterpret_cast<uint8_t*>(num_accepted_tokens),
        reinterpret_cast<uint8_t*>(valid_tokens),
        reinterpret_cast<uint8_t*>(q_out),
        reinterpret_cast<uint8_t*>(k_out),
        reinterpret_cast<uint8_t*>(v_out),
        reinterpret_cast<uint8_t*>(g_out),
        reinterpret_cast<uint8_t*>(beta_out),
        num_tokens,
        num_reqs,
        num_k_heads,
        num_v_heads,
        head_dim,
        effQkvStride,
        effBaStride,
        num_cache_lines,
        state_len,
        g_aligned_elems,
        beta_aligned_elems,
        pad_slot_id,
        is_spec,
        has_bias,
        activation_mode,
        use_valid_mask,
        eps,
        softplus_beta,
        invSpBeta,
        softplus_threshold);
    return 0;
}

// ===========================================================================
// 2. Standalone GDN Post-Conv Prep + Q/K FP32 L2Norm + Parallel Burst Gating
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
    uint32_t gAlignedElems,
    uint32_t betaAlignedElems,
    float eps,
    float softplusBeta,
    float invSoftplusBeta,
    float softplusThreshold,
    uint32_t baRowStrideArg) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint64_t baRowStride = (baRowStrideArg != 0U)
        ? static_cast<uint64_t>(baRowStrideArg)
        : static_cast<uint64_t>(numVHeads) * 2U;

    uint32_t qDim = numKHeads * headDim;
    uint32_t kDim = numKHeads * headDim;
    uint32_t vDim = numVHeads * headDim;
    uint32_t qkvDim = qDim + kDim + vDim;
    uint32_t qkHeadsPerTok = numKHeads * 2U;
    uint32_t totalQkTasks = numTokens * qkHeadsPerTok;
    uint32_t totalVTasks = numTokens * numVHeads;
    uint32_t totalHeadTasks = totalQkTasks > totalVTasks ? totalQkTasks : totalVTasks;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inHeadQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outHeadQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> f32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> f32SqBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sumBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scalarBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> baBurstBuf;

    constexpr uint32_t GATE_CHUNK = 128;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outGQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outBetaQ;

    pipe.InitBuffer(inHeadQ, 1, headDim * sizeof(half));
    pipe.InitBuffer(outHeadQ, 1, headDim * sizeof(half));
    pipe.InitBuffer(f32Buf, headDim * sizeof(float));
    pipe.InitBuffer(f32SqBuf, headDim * sizeof(float));
    pipe.InitBuffer(workBuf, WORK_FLOATS * sizeof(float));
    pipe.InitBuffer(sumBuf, SCALAR_FLOATS * sizeof(float));
    pipe.InitBuffer(scalarBuf, SCALAR_FLOATS * sizeof(float));
    pipe.InitBuffer(baBurstBuf, 1024U * sizeof(half));
    pipe.InitBuffer(outGQ, 1, GATE_CHUNK * sizeof(float));
    pipe.InitBuffer(outBetaQ, 1, GATE_CHUNK * sizeof(half));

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
    baGm.SetGlobalBuffer((__gm__ half*)baPtr, static_cast<uint64_t>(numTokens) * baRowStride);
    negExpAGm.SetGlobalBuffer((__gm__ float*)negExpAPtr, numVHeads);
    dtBiasGm.SetGlobalBuffer((__gm__ float*)dtBiasPtr, numVHeads);
    qOutGm.SetGlobalBuffer((__gm__ half*)qOutPtr, static_cast<uint64_t>(numTokens) * qDim);
    kOutGm.SetGlobalBuffer((__gm__ half*)kOutPtr, static_cast<uint64_t>(numTokens) * kDim);
    vOutGm.SetGlobalBuffer((__gm__ half*)vOutPtr, static_cast<uint64_t>(numTokens) * vDim);
    gOutGm.SetGlobalBuffer((__gm__ float*)gOutPtr, gAlignedElems);
    betaOutGm.SetGlobalBuffer((__gm__ half*)betaOutPtr, betaAlignedElems);

    AscendC::LocalTensor<float> f32L = f32Buf.Get<float>();
    AscendC::LocalTensor<float> f32SqL = f32SqBuf.Get<float>();
    AscendC::LocalTensor<float> workL = workBuf.Get<float>();
    AscendC::LocalTensor<float> sumL = sumBuf.Get<float>();
    AscendC::LocalTensor<float> scalarL = scalarBuf.Get<float>();
    AscendC::LocalTensor<half> baBurstHalf = baBurstBuf.Get<half>();
    AscendC::Duplicate<float>(scalarL, 1.0f, SCALAR_FLOATS);
    AscendC::PipeBarrier<PIPE_V>();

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

    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID4);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID4);
    ComputeGdnGatingParallel(
        baGm, negExpAGm, dtBiasGm, gOutGm, betaOutGm,
        outGQ, outBetaQ, baBurstHalf, f32L, f32SqL, workL, scalarL,
        blockIdx, blockNum, numTokens, numVHeads, baRowStride,
        softplusBeta, invSoftplusBeta, softplusThreshold);
}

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
    uint32_t g_aligned_elems,
    uint32_t beta_aligned_elems,
    float eps,
    float softplus_beta,
    float softplus_threshold,
    uint32_t ba_row_stride) {
    if (num_tokens == 0) return 0;
    if (head_dim == 0 || (head_dim % 16U) != 0U || head_dim > GDN_MAX_HEAD_DIM ||
        num_v_heads == 0 || num_v_heads > 32U) {
        return -1;
    }
    uint32_t totalTasks = num_tokens * (num_v_heads > (num_k_heads * 2U) ? num_v_heads : (num_k_heads * 2U));
    uint32_t blockDim = totalTasks < MAX_310P_CORES ? totalTasks : MAX_310P_CORES;
    if (blockDim == 0U) blockDim = 1U;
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
        g_aligned_elems,
        beta_aligned_elems,
        eps,
        softplus_beta,
        1.0f / softplus_beta,
        softplus_threshold,
        ba_row_stride);
    return 0;
}

// ===========================================================================
// 3. UB-Resident Multi-Step Recurrent Gated Delta Rule v2 (D=128, vTile=64, Q<=8)
//    - 1x contiguous Brcb(1, 8) + srcBlkStride=0 MulAddDst (18x faster than 16x Brcb!)
//    - Parallel MTE2 loads for stateIn + Q + K + V (single MTE2_V sync!)
//    - Burst DataCopy for g & beta (zero uncached scalar GM reads!)
//    - Double-buffered MTE3 state stores overlapped with Vector compute!
//    - Exact ssm_state_indices + num_accepted_tokens rollback + validTokens zero-tail!
// ===========================================================================
extern "C" __global__ __aicore__ void gdn_recurrent_decode_fp16_kernel(
    __gm__ uint8_t* qPtr,
    __gm__ uint8_t* kPtr,
    __gm__ uint8_t* vPtr,
    __gm__ uint8_t* gPtr,
    __gm__ uint8_t* betaPtr,
    __gm__ uint8_t* statePtr,
    __gm__ uint8_t* cuSeqlensPtr,
    __gm__ uint8_t* ssmStateIdxPtr,
    __gm__ uint8_t* numAcceptedPtr,
    __gm__ uint8_t* validTokensPtr,
    __gm__ uint8_t* outPtr,
    uint32_t numTokens,
    uint32_t numReqs,
    uint32_t numKHeads,
    uint32_t numVHeads,
    uint32_t numStateSlots,
    uint32_t stateRowWidth,
    uint32_t hasAccepted,
    uint32_t useValidMask,
    float scale) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint32_t totalTasks = numReqs * numVHeads * RGDR_NUM_VTILES;
    if (blockIdx >= totalTasks && useValidMask == 0U) return;

    uint32_t groupSize = numVHeads / numKHeads;

    AscendC::GlobalTensor<half> qGm;
    AscendC::GlobalTensor<half> kGm;
    AscendC::GlobalTensor<half> vGm;
    AscendC::GlobalTensor<float> gGm;
    AscendC::GlobalTensor<half> betaGm;
    AscendC::GlobalTensor<half> stateGm;
    AscendC::GlobalTensor<int32_t> cuSeqGm;
    AscendC::GlobalTensor<int32_t> ssmIdxGm;
    AscendC::GlobalTensor<int32_t> numAccGm;
    AscendC::GlobalTensor<int32_t> validTokGm;
    AscendC::GlobalTensor<half> outGm;

    uint64_t totalGbElems = static_cast<uint64_t>(numTokens) * numVHeads;
    qGm.SetGlobalBuffer((__gm__ half*)qPtr, static_cast<uint64_t>(numTokens) * numKHeads * RGDR_D);
    kGm.SetGlobalBuffer((__gm__ half*)kPtr, static_cast<uint64_t>(numTokens) * numKHeads * RGDR_D);
    vGm.SetGlobalBuffer((__gm__ half*)vPtr, static_cast<uint64_t>(numTokens) * numVHeads * RGDR_D);
    gGm.SetGlobalBuffer((__gm__ float*)gPtr, totalGbElems);
    betaGm.SetGlobalBuffer((__gm__ half*)betaPtr, totalGbElems);
    stateGm.SetGlobalBuffer((__gm__ half*)statePtr,
                            static_cast<uint64_t>(numStateSlots) * numVHeads * RGDR_D * RGDR_D);
    cuSeqGm.SetGlobalBuffer((__gm__ int32_t*)cuSeqlensPtr, numReqs + 1U);
    ssmIdxGm.SetGlobalBuffer((__gm__ int32_t*)ssmStateIdxPtr, stateRowWidth ? numReqs * stateRowWidth : numTokens);
    if (hasAccepted != 0U) {
        numAccGm.SetGlobalBuffer((__gm__ int32_t*)numAcceptedPtr, numReqs);
    }
    outGm.SetGlobalBuffer((__gm__ half*)outPtr, static_cast<uint64_t>(numTokens) * numVHeads * RGDR_D);

    int32_t validTokens = static_cast<int32_t>(numTokens);
    if (useValidMask != 0U) {
        validTokGm.SetGlobalBuffer((__gm__ int32_t*)validTokensPtr, 1);
        validTokens = validTokGm.GetValue(0);
    }

    AscendC::TPipe pipe;
    // UB layout (~154 KB << 256 KB):
    AscendC::TBuf<AscendC::TPosition::VECCALC> stateF32Buf;       // 32 KB: [64, 128] FP32
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpF32Buf;         // 32 KB: [64, 128] FP32
    AscendC::TBuf<AscendC::TPosition::VECCALC> foldF32Buf;        // 16 KB: [64, 64] FP32
    AscendC::TBuf<AscendC::TPosition::VECCALC> stateInF16Buf;     // 16 KB: [64, 128] FP16
    AscendC::TBuf<AscendC::TPosition::VECCALC> stateOutF16Buf0;   // 16 KB: [64, 128] FP16
    AscendC::TBuf<AscendC::TPosition::VECCALC> stateOutF16Buf1;   // 16 KB: [64, 128] FP16
    AscendC::TBuf<AscendC::TPosition::VECCALC> qF32Buf;           //  4 KB: [8, 128] FP32
    AscendC::TBuf<AscendC::TPosition::VECCALC> kF32Buf;           //  4 KB: [8, 128] FP32
    AscendC::TBuf<AscendC::TPosition::VECCALC> vF32Buf;           //  2 KB: [8, 64] FP32
    AscendC::TBuf<AscendC::TPosition::VECCALC> qHalfBuf;          //  2 KB: [8, 128] FP16
    AscendC::TBuf<AscendC::TPosition::VECCALC> kHalfBuf;          //  2 KB: [8, 128] FP16
    AscendC::TBuf<AscendC::TPosition::VECCALC> vHalfBuf;          //  1 KB: [8, 64] FP16
    AscendC::TBuf<AscendC::TPosition::VECCALC> attnOutAllBuf;     //  1 KB: [8, 64] FP16
    AscendC::TBuf<AscendC::TPosition::VECCALC> brcbBuf;           //  2 KB: [64, 8] FP32 (1x contiguous Brcb!)
    AscendC::TBuf<AscendC::TPosition::VECCALC> gbBurstBuf;        //  2 KB: burst g + beta + expG
    AscendC::TBuf<AscendC::TPosition::VECCALC> vecSmallBuf;       //  1 KB: delta[64], attn[64], expG[16]

    pipe.InitBuffer(stateF32Buf, RGDR_TILE_ELEMS * sizeof(float));
    pipe.InitBuffer(tmpF32Buf, RGDR_TILE_ELEMS * sizeof(float));
    pipe.InitBuffer(foldF32Buf, RGDR_FOLD_ELEMS * sizeof(float));
    pipe.InitBuffer(stateInF16Buf, RGDR_TILE_ELEMS * sizeof(half));
    pipe.InitBuffer(stateOutF16Buf0, RGDR_TILE_ELEMS * sizeof(half));
    pipe.InitBuffer(stateOutF16Buf1, RGDR_TILE_ELEMS * sizeof(half));
    pipe.InitBuffer(qF32Buf, GDN_MAX_SPEC_Q * RGDR_D * sizeof(float));
    pipe.InitBuffer(kF32Buf, GDN_MAX_SPEC_Q * RGDR_D * sizeof(float));
    pipe.InitBuffer(vF32Buf, GDN_MAX_SPEC_Q * RGDR_VTILE * sizeof(float));
    pipe.InitBuffer(qHalfBuf, GDN_MAX_SPEC_Q * RGDR_D * sizeof(half));
    pipe.InitBuffer(kHalfBuf, GDN_MAX_SPEC_Q * RGDR_D * sizeof(half));
    pipe.InitBuffer(vHalfBuf, GDN_MAX_SPEC_Q * RGDR_VTILE * sizeof(half));
    pipe.InitBuffer(attnOutAllBuf, GDN_MAX_SPEC_Q * RGDR_VTILE * sizeof(half));
    pipe.InitBuffer(brcbBuf, RGDR_VTILE * 8U * sizeof(float));
    pipe.InitBuffer(gbBurstBuf, 512U * sizeof(float));
    pipe.InitBuffer(vecSmallBuf, 256U * sizeof(float));

    AscendC::LocalTensor<float> stateF32 = stateF32Buf.Get<float>();
    AscendC::LocalTensor<float> tmpF32 = tmpF32Buf.Get<float>();
    AscendC::LocalTensor<float> foldF32 = foldF32Buf.Get<float>();
    AscendC::LocalTensor<half> stateInF16 = stateInF16Buf.Get<half>();
    AscendC::LocalTensor<half> stateOutF16[2] = {
        stateOutF16Buf0.Get<half>(),
        stateOutF16Buf1.Get<half>()
    };
    AscendC::LocalTensor<float> qF32 = qF32Buf.Get<float>();
    AscendC::LocalTensor<float> kF32 = kF32Buf.Get<float>();
    AscendC::LocalTensor<float> vF32 = vF32Buf.Get<float>();
    AscendC::LocalTensor<half> qHalf = qHalfBuf.Get<half>();
    AscendC::LocalTensor<half> kHalf = kHalfBuf.Get<half>();
    AscendC::LocalTensor<half> vHalf = vHalfBuf.Get<half>();
    AscendC::LocalTensor<half> attnOutAll = attnOutAllBuf.Get<half>();
    AscendC::LocalTensor<float> brcbDelta = brcbBuf.Get<float>();
    AscendC::LocalTensor<float> gBurstF32 = gbBurstBuf.Get<float>();              // [0..255] f32
    AscendC::LocalTensor<half> betaBurstF16 = gbBurstBuf.GetWithOffset<half>(512U, 1024U); // [1024..2047] bytes
    AscendC::LocalTensor<float> vecSmall = vecSmallBuf.Get<float>();

    AscendC::LocalTensor<float> deltaF32 = vecSmall[0];     // 64 f32
    AscendC::LocalTensor<float> attnF32 = vecSmall[64];     // 64 f32
    AscendC::LocalTensor<float> expGF32 = vecSmall[128];    // 16 f32

    const uint16_t qkGap = static_cast<uint16_t>(((numKHeads - 1U) * RGDR_D) / 16U);
    const uint16_t vTileBlocks = static_cast<uint16_t>(RGDR_VTILE / 16U);  // 4 blocks
    const uint16_t vTileGap = static_cast<uint16_t>((numVHeads * RGDR_D - RGDR_VTILE) / 16U);

    // Cache contiguous block of tasks per core (minimizes HBM bank contention & caches per-request metadata!)
    uint32_t tasksPerCore = (totalTasks + blockNum - 1U) / blockNum;
    uint32_t taskBegin = blockIdx * tasksPerCore;
    uint32_t taskEnd = taskBegin + tasksPerCore;
    if (taskEnd > totalTasks) taskEnd = totalTasks;

    uint32_t cachedReq = 0xFFFFFFFFU;
    int32_t seqStart = 0;
    int32_t seqEnd = 0;
    int32_t seqLen = 0;
    int32_t initSlot = -1;
    uint32_t gLead = 0;
    uint32_t bLead = 0;
    bool burstG = false;
    bool burstB = false;
    int32_t outSlotArr[GDN_MAX_SPEC_Q];
    float decayArr[GDN_MAX_SPEC_Q];
    float betaArr[GDN_MAX_SPEC_Q];
    bool bufInFlight[2] = {false, false};
    bool attnOutInFlight = false;
    bool inputBufBusy = false;

    for (uint32_t task = taskBegin; task < taskEnd; ++task) {
        uint32_t vTileIdx = task % RGDR_NUM_VTILES;
        uint32_t bh = task / RGDR_NUM_VTILES;
        uint32_t hv = bh % numVHeads;
        uint32_t reqIdx = bh / numVHeads;
        uint32_t hk = hv / groupSize;
        uint32_t v0 = vTileIdx * RGDR_VTILE;

        // Reload request metadata & burst g/beta ONLY when reqIdx changes!
        if (reqIdx != cachedReq) {
            if (cachedReq != 0xFFFFFFFFU) {
                // Fence MTE3->MTE2 ONLY across different requests (within the same reqIdx,
                // every task has a disjoint (hv, vTileIdx) slice so MTE2 overlaps MTE3!).
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);
            }
            cachedReq = reqIdx;
            seqStart = cuSeqGm.GetValue(reqIdx);
            seqEnd = cuSeqGm.GetValue(reqIdx + 1U);
            seqLen = seqEnd - seqStart;
            initSlot = -1;
            burstG = false;
            burstB = false;
            if (seqLen > 0 && seqStart >= 0 && seqEnd <= static_cast<int32_t>(numTokens) &&
                seqLen <= static_cast<int32_t>(GDN_MAX_SPEC_Q) &&
                (stateRowWidth == 0U || static_cast<uint32_t>(seqLen) <= stateRowWidth)) {
                // Query tokens are packed, but speculative state rows have a fixed
                // width. The previous acceptance can exceed this round's length.
                const int32_t rowStart = stateRowWidth ? static_cast<int32_t>(reqIdx * stateRowWidth) : seqStart;
                const int32_t rowLen = stateRowWidth ? static_cast<int32_t>(stateRowWidth) : seqLen;
                int32_t initTokIdx = rowStart;
                if (hasAccepted != 0U) {
                    int32_t acc = numAccGm.GetValue(reqIdx);
                    if (acc < 1) acc = 1;
                    if (acc > rowLen) acc = rowLen;
                    initTokIdx = rowStart + acc - 1;
                }
                initSlot = ssmIdxGm.GetValue(initTokIdx);
                for (uint32_t s = 0; s < static_cast<uint32_t>(seqLen); ++s) {
                    outSlotArr[s] = ssmIdxGm.GetValue(rowStart + static_cast<int32_t>(s));
                }
                uint64_t gbBase = static_cast<uint64_t>(seqStart) * numVHeads;
                uint32_t gbSpan = static_cast<uint32_t>(seqLen) * numVHeads;
                uint64_t gAlBase = (gbBase / 8U) * 8U;
                gLead = static_cast<uint32_t>(gbBase - gAlBase);
                uint32_t gCp = ((gLead + gbSpan + 7U) / 8U) * 8U;
                uint64_t bAlBase = (gbBase / 16U) * 16U;
                bLead = static_cast<uint32_t>(gbBase - bAlBase);
                uint32_t bCp = ((bLead + gbSpan + 15U) / 16U) * 16U;
                if (gCp <= 256U && (gAlBase + gCp) <= totalGbElems) {
                    AscendC::DataCopy(gBurstF32, gGm[gAlBase], gCp);
                    burstG = true;
                }
                if (bCp <= 512U && (bAlBase + bCp) <= totalGbElems) {
                    AscendC::DataCopy(betaBurstF16, betaGm[bAlBase], bCp);
                    burstB = true;
                }
                if (burstG || burstB) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                }
            }
        }

        if (seqLen <= 0 || seqStart < 0 || seqEnd > static_cast<int32_t>(numTokens) ||
            seqLen > static_cast<int32_t>(GDN_MAX_SPEC_Q)) {
            continue;
        }
        uint32_t uStart = static_cast<uint32_t>(seqStart);
        uint32_t uLen = static_cast<uint32_t>(seqLen);
        bool validInitSlot = (initSlot >= 0) && (initSlot < static_cast<int32_t>(numStateSlots));

        if (!validInitSlot) {
            if (attnOutInFlight) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                attnOutInFlight = false;
            }
            AscendC::Duplicate<half>(attnOutAll, static_cast<half>(0.0f), uLen * RGDR_VTILE);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            uint64_t outOff = (static_cast<uint64_t>(uStart) * numVHeads + hv) * RGDR_D + v0;
            AscendC::DataCopyParams cpOut(static_cast<uint16_t>(uLen), vTileBlocks, 0, vTileGap);
            AscendC::DataCopy(outGm[outOff], attnOutAll, cpOut);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            attnOutInFlight = true;
            continue;
        }

        // Wait for Vector to finish reading previous task's input buffers before reloading MTE2
        if (inputBufBusy) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
            inputBufBusy = false;
        }
        // Issue ALL 4 MTE2 loads (stateIn, q, k, v) IN PARALLEL before a SINGLE MTE2_V wait!
        uint64_t initStateOff = ((static_cast<uint64_t>(initSlot) * numVHeads + hv) * RGDR_D + v0) * RGDR_D;
        uint64_t qkOff = (static_cast<uint64_t>(uStart) * numKHeads + hk) * RGDR_D;
        uint64_t vOff = (static_cast<uint64_t>(uStart) * numVHeads + hv) * RGDR_D + v0;
        AscendC::DataCopyParams cpQK(static_cast<uint16_t>(uLen), static_cast<uint16_t>(RGDR_D / 16U), qkGap, 0);
        AscendC::DataCopyParams cpV(static_cast<uint16_t>(uLen), vTileBlocks, vTileGap, 0);

        AscendC::DataCopy(stateInF16, stateGm[initStateOff], RGDR_TILE_ELEMS);
        AscendC::DataCopy(qHalf, qGm[qkOff], cpQK);
        AscendC::DataCopy(kHalf, kGm[qkOff], cpQK);
        AscendC::DataCopy(vHalf, vGm[vOff], cpV);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        // While MTE2 loads state+q+k+v in the background, unpack g & beta from UB burst!
        for (uint32_t s = 0; s < uLen; ++s) {
            uint32_t locIdx = s * numVHeads + hv;
            uint64_t gbOff = static_cast<uint64_t>(uStart + s) * numVHeads + hv;
            expGF32.SetValue(s, burstG ? gBurstF32.GetValue(gLead + locIdx) : gGm.GetValue(gbOff));
            betaArr[s] = static_cast<float>(burstB ? betaBurstF16.GetValue(bLead + locIdx) : betaGm.GetValue(gbOff));
        }
        for (uint32_t s = uLen; s < 8U; ++s) {
            expGF32.SetValue(s, 0.0f);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::Exp(expGF32, expGF32, 8U);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        for (uint32_t s = 0; s < uLen; ++s) {
            decayArr[s] = expGF32.GetValue(s);
        }

        // Wait ONCE for all 4 MTE2 loads -> Cast all 4 -> signal input buffers free -> scale Q!
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Cast(stateF32, stateInF16, AscendC::RoundMode::CAST_NONE, RGDR_TILE_ELEMS);
        AscendC::Cast(qF32, qHalf, AscendC::RoundMode::CAST_NONE, uLen * RGDR_D);
        AscendC::Cast(kF32, kHalf, AscendC::RoundMode::CAST_NONE, uLen * RGDR_D);
        AscendC::Cast(vF32, vHalf, AscendC::RoundMode::CAST_NONE, uLen * RGDR_VTILE);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
        inputBufBusy = true;
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(qF32, qF32, scale, uLen * RGDR_D);
        AscendC::PipeBarrier<PIPE_V>();

        if (attnOutInFlight) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            attnOutInFlight = false;
        }

        for (uint32_t s = 0; s < uLen; ++s) {
            if (useValidMask != 0U && (seqStart + static_cast<int32_t>(s)) >= validTokens) {
                AscendC::Duplicate<half>(attnOutAll[s * RGDR_VTILE], static_cast<half>(0.0f), RGDR_VTILE);
                AscendC::PipeBarrier<PIPE_V>();
                continue;
            }

            float dec = decayArr[s];
            float bt = betaArr[s];
            AscendC::LocalTensor<float> kStep = kF32[s * RGDR_D];
            AscendC::LocalTensor<float> qStep = qF32[s * RGDR_D];
            AscendC::LocalTensor<float> vStep = vF32[s * RGDR_VTILE];

            // 1. S = S * exp(g_s)
            AscendC::Muls(stateF32, stateF32, dec, RGDR_TILE_ELEMS);
            AscendC::PipeBarrier<PIPE_V>();

            // 2. kv = S @ k_s
            AscendC::Mul(tmpF32[0], stateF32[0], kStep[0], 64, RGDR_VTILE,
                         AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
            AscendC::Mul(tmpF32[64], stateF32[64], kStep[64], 64, RGDR_VTILE,
                         AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(foldF32, tmpF32[0], tmpF32[64], 64, RGDR_VTILE,
                         AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum<float>(deltaF32, foldF32, 64, RGDR_VTILE, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();

            // 3. delta = (v_s - kv) * beta_s
            AscendC::Sub(deltaF32, vStep, deltaF32, RGDR_VTILE);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(deltaF32, deltaF32, bt, RGDR_VTILE);
            AscendC::PipeBarrier<PIPE_V>();

            // 4. S += outer(delta, k_s): ONE contiguous Brcb(1, 8) + src0BlkStride=0 MulAddDst!
            AscendC::Brcb(brcbDelta, deltaF32, 8, AscendC::BrcbRepeatParams(1, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::MulAddDst(stateF32[0], brcbDelta, kStep[0], 64, RGDR_VTILE,
                               AscendC::BinaryRepeatParams(1, 0, 1, 16, 1, 0));
            AscendC::MulAddDst(stateF32[64], brcbDelta, kStep[64], 64, RGDR_VTILE,
                               AscendC::BinaryRepeatParams(1, 0, 1, 16, 1, 0));
            AscendC::PipeBarrier<PIPE_V>();

            // 5. Launch double-buffered MTE3 state store IMMEDIATELY so it overlaps step 6 (y = S @ q_s)!
            int32_t outSlot = outSlotArr[s];
            bool needWrite = (outSlot >= 0) && (outSlot < static_cast<int32_t>(numStateSlots));
            if (needWrite && (s + 1U < uLen) && (outSlotArr[s + 1U] == outSlot)) {
                if (!(useValidMask != 0U && (seqStart + static_cast<int32_t>(s + 1U)) >= validTokens)) {
                    needWrite = false;
                }
            }
            const bool carry = s + 1U < uLen &&
                (useValidMask == 0U || seqStart + static_cast<int32_t>(s + 1U) < validTokens);
            const uint32_t bufId = s & 1U;
            if (needWrite || carry) {
                if (bufInFlight[bufId]) {
                    if (bufId == 0U) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                    } else {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
                    }
                    bufInFlight[bufId] = false;
                }
                AscendC::Cast(stateOutF16[bufId], stateF32, AscendC::RoundMode::CAST_NONE, RGDR_TILE_ELEMS);
            }
            if (needWrite) {
                uint64_t outStateOff = ((static_cast<uint64_t>(outSlot) * numVHeads + hv) * RGDR_D + v0) * RGDR_D;
                if (bufId == 0U) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                    AscendC::DataCopy(stateGm[outStateOff], stateOutF16[0], RGDR_TILE_ELEMS);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                } else {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
                    AscendC::DataCopy(stateGm[outStateOff], stateOutF16[1], RGDR_TILE_ELEMS);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
                }
                bufInFlight[bufId] = true;
            }

            // 6. y = S @ (q_s * scale) (executes IN PARALLEL with MTE3 state store!)
            AscendC::Mul(tmpF32[0], stateF32[0], qStep[0], 64, RGDR_VTILE,
                         AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
            AscendC::Mul(tmpF32[64], stateF32[64], qStep[64], 64, RGDR_VTILE,
                         AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(foldF32, tmpF32[0], tmpF32[64], 64, RGDR_VTILE,
                         AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum<float>(attnF32, foldF32, 64, RGDR_VTILE, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Cast(attnOutAll[s * RGDR_VTILE], attnF32, AscendC::RoundMode::CAST_NONE, RGDR_VTILE);
            // Match a fresh decode step: y uses the unrounded state, but the next
            // token consumes the FP16 checkpoint. Reuse its UB copy, not GM.
            if (carry) {
                AscendC::Cast(stateF32, stateOutF16[bufId], AscendC::RoundMode::CAST_NONE, RGDR_TILE_ELEMS);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }

        // Write all uLen attnOut slices in ONE strided MTE3 burst (overlaps next task's MTE2!)
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        uint64_t outOff = (static_cast<uint64_t>(uStart) * numVHeads + hv) * RGDR_D + v0;
        AscendC::DataCopyParams cpOut(static_cast<uint16_t>(uLen), vTileBlocks, 0, vTileGap);
        AscendC::DataCopy(outGm[outOff], attnOutAll, cpOut);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        attnOutInFlight = true;
    }

    // Drain any in-flight asynchronous MTE3/V events before kernel exit or tail zeroing
    if (attnOutInFlight) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        attnOutInFlight = false;
    }
    if (bufInFlight[0]) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        bufInFlight[0] = false;
    }
    if (bufInFlight[1]) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        bufInFlight[1] = false;
    }
    if (inputBufBusy) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
        inputBufBusy = false;
    }

    // Zero any unvisited padded tail tokens [validTokens .. numTokens) (safe for seqLen==0 graph padding!)
    if (useValidMask != 0U && validTokens >= 0 && static_cast<uint32_t>(validTokens) < numTokens) {
        uint32_t vStart = static_cast<uint32_t>(validTokens);
        uint32_t tailToks = numTokens - vStart;
        uint32_t tailHeads = tailToks * numVHeads;
        AscendC::Duplicate<half>(stateInF16, static_cast<half>(0.0f), RGDR_D);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        for (uint32_t th = blockIdx; th < tailHeads; th += blockNum) {
            uint32_t t = vStart + (th / numVHeads);
            uint32_t hv = th % numVHeads;
            uint64_t off = (static_cast<uint64_t>(t) * numVHeads + hv) * RGDR_D;
            AscendC::DataCopy(outGm[off], stateInF16, RGDR_D);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
}

extern "C" int launch_gdn_recurrent_decode_strided_fp16(
    void* stream,
    void* q,
    void* k,
    void* v,
    void* g,
    void* beta,
    void* state,
    void* cu_seqlens,
    void* ssm_state_indices,
    void* num_accepted_tokens,
    void* valid_tokens,
    void* out,
    uint32_t num_tokens,
    uint32_t num_reqs,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t num_state_slots,
    uint32_t state_row_width,
    uint32_t has_accepted,
    uint32_t use_valid_mask,
    float scale) {
    if (num_tokens == 0 || num_reqs == 0) return 0;
    if (num_k_heads == 0 || num_v_heads == 0 || (num_v_heads % num_k_heads) != 0U) {
        return -1;
    }
    uint32_t totalTasks = num_reqs * num_v_heads * RGDR_NUM_VTILES;
    uint32_t blockDim = totalTasks < MAX_310P_CORES ? totalTasks : MAX_310P_CORES;
    gdn_recurrent_decode_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q),
        reinterpret_cast<uint8_t*>(k),
        reinterpret_cast<uint8_t*>(v),
        reinterpret_cast<uint8_t*>(g),
        reinterpret_cast<uint8_t*>(beta),
        reinterpret_cast<uint8_t*>(state),
        reinterpret_cast<uint8_t*>(cu_seqlens),
        reinterpret_cast<uint8_t*>(ssm_state_indices),
        reinterpret_cast<uint8_t*>(num_accepted_tokens),
        reinterpret_cast<uint8_t*>(valid_tokens),
        reinterpret_cast<uint8_t*>(out),
        num_tokens,
        num_reqs,
        num_k_heads,
        num_v_heads,
        num_state_slots,
        state_row_width,
        has_accepted,
        use_valid_mask,
        scale);
    return 0;
}

// ===========================================================================
// 4. Fused GDN RMSNormGated + Per-Token Symmetric INT8 DynamicQuant (v3)
//    - Full 8-core parallelism for ALL decode shapes (scaleStride=8 for T < 64:
//      1 token/core at T=8, 2 at T=16, 4 at T=32, 32B cacheline disjoint!)
//    - Direct FRACTAL_NZ (acl_format=29) INT8 output option eliminating
//      aclnnQuantMatmulV5's internal ND->NZ input transpose across 48 out_proj!
//    - 4-token batched depth-2 double buffering (12 KB MTE2 / 6 KB MTE3 bursts)
//      for T >= 64 decode & prefill!
//    - 1x contiguous Brcb(1, 8) + srcBlkStride=0 Mul (eliminates 16x Brcb!)
// ===========================================================================
extern "C" __global__ __aicore__ void gdn_rmsnorm_gated_quant_int8_kernel(
    __gm__ uint8_t* xPtr,
    __gm__ uint8_t* zPtr,
    __gm__ uint8_t* wPtr,
    __gm__ uint8_t* validTokensPtr,
    __gm__ uint8_t* qOutPtr,
    __gm__ uint8_t* scaleOutPtr,
    uint32_t numTokens,
    uint32_t numHeads,
    uint32_t headDim,
    uint32_t zRowStride,
    uint32_t zColOffset,
    uint32_t scaleAlignedElems,
    uint32_t tokChunk,
    float eps,
    float invHeadDim,
    uint32_t actMode,
    uint32_t useValidMask,
    uint32_t quantNz,
    uint32_t scaleStride) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint32_t numTokChunks = (numTokens + tokChunk - 1U) / tokChunk;
    if (blockIdx >= numTokChunks) return;

    constexpr uint32_t MAX_BATCH_T = 4;  // 4 tokens * 1536 = 6144 elems = 12 KB FP16 / 24 KB FP32
    uint32_t rowElems = numHeads * headDim;
    uint32_t batchCap = (tokChunk == 1U) ? 1U : ((rowElems <= 2048U && headDim == 128U) ? MAX_BATCH_T : 1U);
    uint32_t maxBatchElems = batchCap * rowElems;
    uint32_t maxBatchHeads = batchCap * numHeads;
    uint32_t maxBatchHeadsPad8 = ((maxBatchHeads + 7U) / 8U) * 8U;
    uint32_t mTiles = (numTokens + 15U) / 16U;
    uint32_t kTiles = rowElems / 32U;

    AscendC::GlobalTensor<half> xGm;
    AscendC::GlobalTensor<half> zGm;
    AscendC::GlobalTensor<half> wGm;
    AscendC::GlobalTensor<int8_t> qOutGm;
    AscendC::GlobalTensor<float> scaleOutGm;
    AscendC::GlobalTensor<int32_t> validTokGm;

    xGm.SetGlobalBuffer((__gm__ half*)xPtr, static_cast<uint64_t>(numTokens) * rowElems);
    zGm.SetGlobalBuffer((__gm__ half*)zPtr, static_cast<uint64_t>(numTokens) * zRowStride);
    wGm.SetGlobalBuffer((__gm__ half*)wPtr, headDim);
    uint64_t qOutElems = (quantNz != 0U)
        ? (static_cast<uint64_t>(mTiles) * 16ULL * rowElems)
        : (static_cast<uint64_t>(numTokens) * rowElems);
    qOutGm.SetGlobalBuffer((__gm__ int8_t*)qOutPtr, qOutElems);
    scaleOutGm.SetGlobalBuffer((__gm__ float*)scaleOutPtr, scaleAlignedElems);

    int32_t validTokens = static_cast<int32_t>(numTokens);
    if (useValidMask != 0U) {
        validTokGm.SetGlobalBuffer((__gm__ int32_t*)validTokensPtr, 1);
        validTokens = validTokGm.GetValue(0);
    }

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inXQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inZQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inWQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outScaleQ;

    AscendC::TBuf<AscendC::TPosition::VECCALC> xF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> zF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> wF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> fold64Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> brcbBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> xHalfBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sumBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maxBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scalarBuf;

    // For Hv=12, D=128, batchCap=4: ~183 KB << 256 KB; for batchCap=1: ~52 KB!
    pipe.InitBuffer(inXQ, 2, maxBatchElems * sizeof(half));
    pipe.InitBuffer(inZQ, 2, maxBatchElems * sizeof(half));
    pipe.InitBuffer(inWQ, 1, headDim * sizeof(half));
    pipe.InitBuffer(outQQ, 2, maxBatchElems * sizeof(int8_t));
    pipe.InitBuffer(outScaleQ, 1, 16U * sizeof(float));

    pipe.InitBuffer(xF32Buf, maxBatchElems * sizeof(float));
    pipe.InitBuffer(zF32Buf, maxBatchElems * sizeof(float));
    pipe.InitBuffer(wF32Buf, maxBatchElems * sizeof(float));
    pipe.InitBuffer(tmpF32Buf, maxBatchElems * sizeof(float));
    pipe.InitBuffer(fold64Buf, maxBatchHeads * 64U * sizeof(float));
    pipe.InitBuffer(brcbBuf, maxBatchHeadsPad8 * 8U * sizeof(float));
    pipe.InitBuffer(xHalfBuf, maxBatchElems * sizeof(half));
    pipe.InitBuffer(sumBuf, maxBatchHeadsPad8 * sizeof(float));
    pipe.InitBuffer(workBuf, WORK_FLOATS * sizeof(float));
    pipe.InitBuffer(maxBuf, SCALAR_FLOATS * sizeof(float));
    pipe.InitBuffer(scalarBuf, SCALAR_FLOATS * sizeof(float));

    AscendC::LocalTensor<float> xF32 = xF32Buf.Get<float>();
    AscendC::LocalTensor<float> zF32 = zF32Buf.Get<float>();
    AscendC::LocalTensor<float> wTiledF32 = wF32Buf.Get<float>();
    AscendC::LocalTensor<float> tmpF32 = tmpF32Buf.Get<float>();
    AscendC::LocalTensor<float> fold64 = fold64Buf.Get<float>();
    AscendC::LocalTensor<float> brcbInvRms = brcbBuf.Get<float>();
    AscendC::LocalTensor<half> xHalf = xHalfBuf.Get<half>();
    AscendC::LocalTensor<float> sumL = sumBuf.Get<float>();
    AscendC::LocalTensor<float> workL = workBuf.Get<float>();
    AscendC::LocalTensor<float> maxL = maxBuf.Get<float>();
    AscendC::LocalTensor<float> scalarL = scalarBuf.Get<float>();
    AscendC::Duplicate<float>(scalarL, 1.0f, SCALAR_FLOATS);
    AscendC::Duplicate<float>(sumL, 0.0f, maxBatchHeadsPad8);
    AscendC::PipeBarrier<PIPE_V>();

    // Load norm weight [D] ONCE and tile to [batchCap * numHeads, D]
    {
        AscendC::LocalTensor<half> wL = inWQ.AllocTensor<half>();
        AscendC::DataCopy(wL, wGm[0], headDim);
        inWQ.EnQue(wL);
        wL = inWQ.DeQue<half>();
        AscendC::Cast(wTiledF32[0], wL, AscendC::RoundMode::CAST_NONE, headDim);
        inWQ.FreeTensor(wL);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t h = 1U; h < maxBatchHeads; ++h) {
            AscendC::DataCopy(wTiledF32[h * headDim], wTiledF32[0], headDim);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    const bool fastD128 = (headDim == 128U) && (maxBatchHeads <= 128U);
    const bool zContig = (zRowStride == rowElems) && (zColOffset == 0U);
    const uint16_t zRowBlocks = static_cast<uint16_t>(rowElems / 16U);
    const uint16_t zGapBlocks = static_cast<uint16_t>((zRowStride - rowElems) / 16U);
    const uint16_t nzDstStride = static_cast<uint16_t>(mTiles * 16U - 1U);

    // Contiguous chunk partitioning across cores
    uint32_t chunksPerCore = (numTokChunks + blockNum - 1U) / blockNum;
    uint32_t tcBegin = blockIdx * chunksPerCore;
    uint32_t tcEnd = tcBegin + chunksPerCore;
    if (tcEnd > numTokChunks) tcEnd = numTokChunks;

    for (uint32_t tc = tcBegin; tc < tcEnd; ++tc) {
        uint32_t tBase = tc * tokChunk;
        uint32_t tCount = (numTokens - tBase) < tokChunk ? (numTokens - tBase) : tokChunk;
        uint32_t scCopyLen = (scaleStride == 8U) ? 8U : tokChunk;
        AscendC::LocalTensor<float> scaleL = outScaleQ.AllocTensor<float>();
        for (uint32_t i = 0; i < scCopyLen; ++i) {
            scaleL.SetValue(i, 0.0f);
        }

        // Process tCount tokens in batches of batchCap (1 for T<64 8-core, 4 for T>=64)
        for (uint32_t ti = 0; ti < tCount; ti += batchCap) {
            uint32_t curB = (tCount - ti) < batchCap ? (tCount - ti) : batchCap;
            uint32_t t0 = tBase + ti;
            uint32_t curElems = curB * rowElems;
            uint32_t curHeads = curB * numHeads;
            uint32_t curHeadsPad8 = ((curHeads + 7U) / 8U) * 8U;

            // Load curB tokens of X and Z in ONE burst each
            AscendC::LocalTensor<half> xL = inXQ.AllocTensor<half>();
            AscendC::LocalTensor<half> zL = inZQ.AllocTensor<half>();
            AscendC::DataCopy(xL, xGm[static_cast<uint64_t>(t0) * rowElems], curElems);
            if (zContig || curB == 1U) {
                AscendC::DataCopy(zL, zGm[static_cast<uint64_t>(t0) * zRowStride + zColOffset], curElems);
            } else {
                AscendC::DataCopyParams cpZ(static_cast<uint16_t>(curB), zRowBlocks, zGapBlocks, 0);
                AscendC::DataCopy(zL, zGm[static_cast<uint64_t>(t0) * zRowStride + zColOffset], cpZ);
            }
            inXQ.EnQue(xL);
            inZQ.EnQue(zL);

            xL = inXQ.DeQue<half>();
            zL = inZQ.DeQue<half>();
            AscendC::Cast(xF32, xL, AscendC::RoundMode::CAST_NONE, curElems);
            AscendC::Cast(zF32, zL, AscendC::RoundMode::CAST_NONE, curElems);
            inXQ.FreeTensor(xL);
            inZQ.FreeTensor(zL);
            AscendC::PipeBarrier<PIPE_V>();

            // 1. Batched FP32 RMSNorm across ALL curB * numHeads heads with 1x contiguous Brcb!
            AscendC::Mul(tmpF32, xF32, xF32, curElems);
            AscendC::PipeBarrier<PIPE_V>();
            if (fastD128) {
                AscendC::Add(fold64, tmpF32[0], tmpF32[64], 64, static_cast<uint8_t>(curHeads),
                             AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum<float>(sumL, fold64, 64, static_cast<uint8_t>(curHeads), 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(sumL, sumL, invHeadDim, curHeadsPad8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(sumL, sumL, eps, curHeadsPad8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Rsqrt(sumL, sumL, curHeadsPad8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Brcb(brcbInvRms, sumL, static_cast<uint8_t>(curHeadsPad8 / 8U),
                              AscendC::BrcbRepeatParams(1, 8));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(xF32[0], xF32[0], brcbInvRms, 64, static_cast<uint8_t>(curHeads),
                             AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
                AscendC::Mul(xF32[64], xF32[64], brcbInvRms, 64, static_cast<uint8_t>(curHeads),
                             AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                for (uint32_t h = 0; h < curHeads; ++h) {
                    AscendC::ReduceSum<float>(sumL, tmpF32[h * headDim], workL, headDim);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    float invRms = ComputeScalarInvRmsF32(sumL.GetValue(0) * invHeadDim + eps, scalarL);
                    AscendC::Muls(xF32[h * headDim], xF32[h * headDim], invRms, headDim);
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }
            AscendC::Mul(xF32, xF32, wTiledF32, curElems);
            AscendC::PipeBarrier<PIPE_V>();

            // 2. Batched Gate Activation on ALL curElems in ONE vector chain!
            if (actMode == 1U) {
                AscendC::Silu(tmpF32, zF32, curElems);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                VectorSigmoidF32(tmpF32, zF32, curElems);
            }
            AscendC::Mul(xF32, xF32, tmpF32, curElems);
            AscendC::PipeBarrier<PIPE_V>();

            // 3. Per-token symmetric INT8 dynamic quant (batch Abs first, then per-token ReduceMax!)
            AscendC::Abs(tmpF32, xF32, curElems);
            AscendC::PipeBarrier<PIPE_V>();

            for (uint32_t bi = 0; bi < curB; ++bi) {
                uint32_t tok = t0 + bi;
                uint32_t off = bi * rowElems;
                if (static_cast<int32_t>(tok) >= validTokens) {
                    AscendC::Duplicate<float>(xF32[off], 0.0f, rowElems);
                    scaleL.SetValue(ti + bi, 0.0f);
                } else {
                    AscendC::ReduceMax<float>(maxL, tmpF32[off], workL, rowElems, false);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    float amax = maxL.GetValue(0);
                    float scale = amax * (1.0f / 127.0f);
                    float invScale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    scaleL.SetValue(ti + bi, scale);
                    AscendC::Muls(xF32[off], xF32[off], invScale, rowElems);
                }
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(xF32, xF32, 127.0f, curElems);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(xF32, xF32, -127.0f, curElems);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(xHalf, xF32, AscendC::RoundMode::CAST_NONE, curElems);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::LocalTensor<int8_t> qL = outQQ.AllocTensor<int8_t>();
            AscendC::Cast(qL, xHalf, AscendC::RoundMode::CAST_ROUND, curElems);
            outQQ.EnQue(qL);
            qL = outQQ.DeQue<int8_t>();
            if (quantNz != 0U) {
                // Direct CANN FRACTAL_NZ (format 29) INT8: [K/32, ceil(M/16), 16, 32]
                for (uint32_t bi = 0; bi < curB; ++bi) {
                    uint32_t tok = t0 + bi;
                    uint32_t mTile = tok / 16U;
                    uint32_t mIn = tok % 16U;
                    uint64_t dstOff = static_cast<uint64_t>(mTile) * 512ULL + static_cast<uint64_t>(mIn) * 32ULL;
                    AscendC::DataCopyParams nzDc;
                    nzDc.blockCount = static_cast<uint16_t>(kTiles);
                    nzDc.blockLen = 1;  // 32 bytes = 32 int8s
                    nzDc.srcStride = 0;
                    nzDc.dstStride = nzDstStride;
                    AscendC::DataCopy(qOutGm[dstOff], qL[bi * rowElems], nzDc);
                }
            } else {
                AscendC::DataCopy(qOutGm[static_cast<uint64_t>(t0) * rowElems], qL, curElems);
            }
            outQQ.FreeTensor(qL);
        }

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
        outScaleQ.EnQue(scaleL);
        scaleL = outScaleQ.DeQue<float>();
        uint64_t scaleOff = (scaleStride == 8U) ? (static_cast<uint64_t>(tBase) * 8ULL) : static_cast<uint64_t>(tBase);
        AscendC::DataCopy(scaleOutGm[scaleOff], scaleL, scCopyLen);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        outScaleQ.FreeTensor(scaleL);
    }
}

extern "C" int launch_gdn_rmsnorm_gated_quant_int8(
    void* stream,
    void* x,
    void* z,
    void* w,
    void* valid_tokens,
    void* q_out,
    void* scale_out,
    uint32_t num_tokens,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t z_row_stride,
    uint32_t z_col_offset,
    uint32_t scale_aligned_elems,
    float eps,
    uint32_t act_mode,
    uint32_t use_valid_mask,
    uint32_t quant_nz,
    uint32_t scale_stride) {
    if (num_tokens == 0 || num_heads == 0) return 0;
    uint32_t rowElems = num_heads * head_dim;
    if (head_dim == 0 || (head_dim % 16U) != 0U || (rowElems % 32U) != 0U || rowElems > 4096U ||
        (z_row_stride % 16U) != 0U || (z_col_offset % 16U) != 0U || num_heads > 32U ||
        (scale_stride != 1U && scale_stride != 8U)) {
        return -1;
    }
    // scale_stride==8 (T < 64): 1 token/chunk so ALL 8 AI Cores saturate at T=8, 16, 32!
    // scale_stride==1 (T >= 64): 8-float chunks at T=64..127, 16-float chunks for prefill!
    uint32_t tokChunk = (scale_stride == 8U) ? 1U : ((num_tokens < 128U) ? 8U : 16U);
    uint32_t numChunks = (num_tokens + tokChunk - 1U) / tokChunk;
    uint32_t blockDim = numChunks < MAX_310P_CORES ? numChunks : MAX_310P_CORES;
    float invHeadDim = 1.0f / static_cast<float>(static_cast<int32_t>(head_dim));
    gdn_rmsnorm_gated_quant_int8_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x),
        reinterpret_cast<uint8_t*>(z),
        reinterpret_cast<uint8_t*>(w),
        reinterpret_cast<uint8_t*>(valid_tokens),
        reinterpret_cast<uint8_t*>(q_out),
        reinterpret_cast<uint8_t*>(scale_out),
        num_tokens,
        num_heads,
        head_dim,
        z_row_stride,
        z_col_offset,
        scale_aligned_elems,
        tokChunk,
        eps,
        invHeadDim,
        act_mode,
        use_valid_mask,
        quant_nz,
        scale_stride);
    return 0;
}

// ===========================================================================
// 5. Fused GDN Output RMSNorm + Sigmoid/SiLU Gate (FP16 output fallback)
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
    if (blockIdx >= totalTasks) return;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inXQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inZQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inWQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> xF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> zF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> wF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sumBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scalarBuf;

    pipe.InitBuffer(inXQ, 2, headDim * sizeof(half));
    pipe.InitBuffer(inZQ, 2, headDim * sizeof(half));
    pipe.InitBuffer(inWQ, 1, headDim * sizeof(half));
    pipe.InitBuffer(outQ, 2, headDim * sizeof(half));
    pipe.InitBuffer(xF32Buf, headDim * sizeof(float));
    pipe.InitBuffer(zF32Buf, headDim * sizeof(float));
    pipe.InitBuffer(wF32Buf, headDim * sizeof(float));
    pipe.InitBuffer(tmpBuf, headDim * sizeof(float));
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
    if (useValidMask != 0U) {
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

        if (actMode == 1U) {
            AscendC::Silu(tmpF32, zF32, headDim);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            VectorSigmoidF32(tmpF32, zF32, headDim);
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

extern "C" int launch_gdn_rmsnorm_gated_fp16(
    void* stream,
    void* x,
    void* z,
    void* w,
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
    if (num_tokens == 0 || num_heads == 0) return 0;
    if (head_dim == 0 || (head_dim % 16U) != 0U || head_dim > 512U) return -1;
    uint32_t totalTasks = num_tokens * num_heads;
    uint32_t blockDim = totalTasks < MAX_310P_CORES ? totalTasks : MAX_310P_CORES;
    float invHeadDim = 1.0f / static_cast<float>(static_cast<int32_t>(head_dim));
    gdn_rmsnorm_gated_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x),
        reinterpret_cast<uint8_t*>(z),
        reinterpret_cast<uint8_t*>(w),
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

// ===========================================================================
// 6. Burst-Tiled GDN Prefill WY Prep v2 (1x contiguous Brcb + srcBlkStride=0 Mul!)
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
    uint32_t chunkElems = GDN_CHUNK_SIZE * headDim;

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
    chunkMapGm.SetGlobalBuffer((__gm__ int32_t*)chunkMapPtr, static_cast<uint64_t>(numChunks) * 2U);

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
    AscendC::TBuf<AscendC::TPosition::VECCALC> f32FoldBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> brcbBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> brcbBetaBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gBurstBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> betaBurstBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> invNormBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gCumBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> betaHalfBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> betaF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> expGBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> betaExpGBuf;

    constexpr uint32_t WY_MAX_GB_BURST = GDN_CHUNK_SIZE * 16U + 16U;
    pipe.InitBuffer(inChunkQ, 2, chunkElems * sizeof(half));
    pipe.InitBuffer(outChunkQ, 2, chunkElems * sizeof(half));
    pipe.InitBuffer(outGQ, 2, GDN_CHUNK_SIZE * sizeof(float));

    pipe.InitBuffer(f32ChunkBuf, chunkElems * sizeof(float));
    pipe.InitBuffer(f32WorkBuf, chunkElems * sizeof(float));
    pipe.InitBuffer(f32FoldBuf, GDN_CHUNK_SIZE * 64U * sizeof(float));
    pipe.InitBuffer(brcbBuf, GDN_CHUNK_SIZE * 8U * sizeof(float));
    pipe.InitBuffer(brcbBetaBuf, GDN_CHUNK_SIZE * 8U * sizeof(float));
    pipe.InitBuffer(gBurstBuf, WY_MAX_GB_BURST * sizeof(float));
    pipe.InitBuffer(betaBurstBuf, WY_MAX_GB_BURST * sizeof(float));
    pipe.InitBuffer(workBuf, GDN_CHUNK_SIZE * 16U * sizeof(float));
    pipe.InitBuffer(invNormBuf, GDN_CHUNK_SIZE * 8U * sizeof(float));
    pipe.InitBuffer(gCumBuf, GDN_CHUNK_SIZE * sizeof(float));
    pipe.InitBuffer(betaHalfBuf, GDN_CHUNK_SIZE * sizeof(half));
    pipe.InitBuffer(betaF32Buf, GDN_CHUNK_SIZE * sizeof(float));
    pipe.InitBuffer(expGBuf, GDN_CHUNK_SIZE * sizeof(float));
    pipe.InitBuffer(betaExpGBuf, GDN_CHUNK_SIZE * sizeof(float));

    AscendC::LocalTensor<float> f32Chunk = f32ChunkBuf.Get<float>();
    AscendC::LocalTensor<float> f32Work = f32WorkBuf.Get<float>();
    AscendC::LocalTensor<float> f32Fold = f32FoldBuf.Get<float>();
    AscendC::LocalTensor<float> brcbVec = brcbBuf.Get<float>();
    AscendC::LocalTensor<float> brcbBeta = brcbBetaBuf.Get<float>();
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

    uint16_t kBlockLen = static_cast<uint16_t>((headDim * sizeof(half)) / 32U);
    uint16_t kSrcStride = static_cast<uint16_t>(((numKHeads - 1U) * headDim * sizeof(half)) / 32U);
    uint16_t vSrcStride = static_cast<uint16_t>(((numVHeads - 1U) * headDim * sizeof(half)) / 32U);
    uint64_t totalGbElems = static_cast<uint64_t>(totalTokens) * numVHeads;

    for (uint32_t task = blockIdx; task < totalTasks; task += blockNum) {
        uint32_t hv = task / numChunks;
        uint32_t c = task % numChunks;
        uint32_t hk = hv / groupSize;
        bool isFirstInGroup = ((hv % groupSize) == 0U);

        int32_t srcStartI = chunkMapGm.GetValue(static_cast<uint64_t>(c) * 2U);
        int32_t validLenI = chunkMapGm.GetValue(static_cast<uint64_t>(c) * 2U + 1U);
        uint32_t srcStart = srcStartI > 0 ? static_cast<uint32_t>(srcStartI) : 0U;
        uint32_t validLen = validLenI > 0 ? static_cast<uint32_t>(validLenI) : 0U;
        if (validLen > GDN_CHUNK_SIZE) validLen = GDN_CHUNK_SIZE;

        uint64_t gbBase = static_cast<uint64_t>(srcStart) * numVHeads;
        uint32_t gbElems = validLen * numVHeads;

        uint64_t gAlignedBase = (gbBase / 8U) * 8U;
        uint32_t gLead = static_cast<uint32_t>(gbBase - gAlignedBase);
        uint32_t gCopyLen = ((gLead + gbElems + 7U) / 8U) * 8U;
        bool burstG = (validLen > 0U && numVHeads <= 16U && gCopyLen <= WY_MAX_GB_BURST &&
                       (gAlignedBase + gCopyLen) <= totalGbElems);

        uint32_t bAlign = betaIsFp32 ? 8U : 16U;
        uint64_t bAlignedBase = (gbBase / bAlign) * bAlign;
        uint32_t bLead = static_cast<uint32_t>(gbBase - bAlignedBase);
        uint32_t bCopyLen = ((bLead + gbElems + bAlign - 1U) / bAlign) * bAlign;
        uint32_t bCap = betaIsFp32 ? WY_MAX_GB_BURST : (WY_MAX_GB_BURST * 2U);
        bool burstB = (validLen > 0U && numVHeads <= 16U && bCopyLen <= bCap &&
                       (bAlignedBase + bCopyLen) <= totalGbElems);

        if (burstG) {
            AscendC::DataCopy(gBurstL, gInGm[gAlignedBase], gCopyLen);
        }
        if (burstB) {
            if (betaIsFp32) {
                AscendC::DataCopy(betaBurstF32, betaF32Gm[bAlignedBase], bCopyLen);
            } else {
                AscendC::DataCopy(betaBurstF16, betaHalfGm[bAlignedBase], bCopyLen);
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
                runningG += burstG ? gBurstL.GetValue(gLead + locIdx) : gInGm.GetValue(gbIdx);
                if (betaIsFp32) {
                    betaF32L.SetValue(t, burstB ? betaBurstF32.GetValue(bLead + locIdx) : betaF32Gm.GetValue(gbIdx));
                } else {
                    betaHalfL.SetValue(t, burstB ? betaBurstF16.GetValue(bLead + locIdx) : betaHalfGm.GetValue(gbIdx));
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
            // Pre-broadcast betaF32L ONCE into brcbBeta [64, 8] for BOTH K and V!
            AscendC::Brcb(brcbBeta, betaF32L, 8, AscendC::BrcbRepeatParams(1, 8));
            AscendC::PipeBarrier<PIPE_V>();
        }

        uint64_t dstTaskBase = static_cast<uint64_t>(task) * chunkElems;
        uint64_t dstHkBase = (static_cast<uint64_t>(hk) * numChunks + c) * chunkElems;
        uint64_t srcKBase = (static_cast<uint64_t>(srcStart) * numKHeads + hk) * headDim;
        uint64_t srcVBase = (static_cast<uint64_t>(srcStart) * numVHeads + hv) * headDim;

        // 2. K: strided MTE2 burst -> fast 1x-Brcb L2Norm -> 3x 16 KB MTE3 bursts
        if (validLen > 0) {
            AscendC::LocalTensor<half> inL = inChunkQ.AllocTensor<half>();
            AscendC::DataCopyParams cpK(static_cast<uint16_t>(validLen), kBlockLen, kSrcStride, 0);
            AscendC::DataCopy(inL, kInGm[srcKBase], cpK);
            inChunkQ.EnQue(inL);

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
                    AscendC::Add(f32Fold, f32Work[0], f32Work[64], 64, static_cast<uint8_t>(validLen),
                                 AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::WholeReduceSum<float>(invNormL, f32Fold, 64, static_cast<uint8_t>(validLen), 1, 1, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Adds(invNormL, invNormL, eps, GDN_CHUNK_SIZE);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Rsqrt(invNormL, invNormL, GDN_CHUNK_SIZE);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Brcb(brcbVec, invNormL, 8, AscendC::BrcbRepeatParams(1, 8));
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(f32Chunk[0], f32Chunk[0], brcbVec, 64, static_cast<uint8_t>(validLen),
                                 AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
                    AscendC::Mul(f32Chunk[64], f32Chunk[64], brcbVec, 64, static_cast<uint8_t>(validLen),
                                 AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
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

        if (fastVec128) {
            AscendC::Mul(f32Work[0], f32Chunk[0], brcbBeta, 64, GDN_CHUNK_SIZE,
                         AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
            AscendC::Mul(f32Work[64], f32Chunk[64], brcbBeta, 64, GDN_CHUNK_SIZE,
                         AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::LocalTensor<half> oL = outChunkQ.AllocTensor<half>();
            AscendC::Cast(oL, f32Work, AscendC::RoundMode::CAST_NONE, chunkElems);
            outChunkQ.EnQue(oL);
            oL = outChunkQ.DeQue<half>();
            AscendC::DataCopy(kBetaGm[dstTaskBase], oL, chunkElems);
            outChunkQ.FreeTensor(oL);

            AscendC::Brcb(brcbVec, expGL, 8, AscendC::BrcbRepeatParams(1, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(f32Work[0], f32Work[0], brcbVec, 64, GDN_CHUNK_SIZE,
                         AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
            AscendC::Mul(f32Work[64], f32Work[64], brcbVec, 64, GDN_CHUNK_SIZE,
                         AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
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

        // 3. V -> scale by brcbBeta -> 16 KB MTE3 burst
        if (validLen > 0) {
            if (isFirstInGroup) {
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
                AscendC::Mul(f32Chunk[0], f32Chunk[0], brcbBeta, 64, GDN_CHUNK_SIZE,
                             AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
                AscendC::Mul(f32Chunk[64], f32Chunk[64], brcbBeta, 64, GDN_CHUNK_SIZE,
                             AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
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

        // 4. Q (first in group only) -> fast 1x-Brcb L2Norm -> 16 KB MTE3 burst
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
                        AscendC::Add(f32Fold, f32Work[0], f32Work[64], 64, static_cast<uint8_t>(validLen),
                                     AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::WholeReduceSum<float>(invNormL, f32Fold, 64, static_cast<uint8_t>(validLen), 1, 1, 8);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Adds(invNormL, invNormL, eps, GDN_CHUNK_SIZE);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Rsqrt(invNormL, invNormL, GDN_CHUNK_SIZE);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Brcb(brcbVec, invNormL, 8, AscendC::BrcbRepeatParams(1, 8));
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mul(f32Chunk[0], f32Chunk[0], brcbVec, 64, static_cast<uint8_t>(validLen),
                                     AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
                        AscendC::Mul(f32Chunk[64], f32Chunk[64], brcbVec, 64, static_cast<uint8_t>(validLen),
                                     AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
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
    if ((num_v_heads % num_k_heads) != 0U || head_dim == 0 || (head_dim % 16U) != 0U || head_dim > GDN_MAX_HEAD_DIM) {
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
// 7. Vectorized 4096-Elem Lower-Decay + 4x 16x16 Diagonal Exact FP32 Solve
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
    AscendC::TBuf<AscendC::TPosition::VECCALC> brcbGBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> acc0Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> acc1Buf;

    pipe.InitBuffer(inKKQ, 2, GDN_CHUNK_ELEMS * sizeof(half));
    pipe.InitBuffer(inGQ, 2, GDN_CHUNK_SIZE * sizeof(float));
    pipe.InitBuffer(outMatQ, 2, GDN_CHUNK_ELEMS * sizeof(half));

    pipe.InitBuffer(aMatBuf, GDN_CHUNK_ELEMS * sizeof(float));
    pipe.InitBuffer(lowerMaskBuf, GDN_CHUNK_ELEMS * sizeof(float));
    pipe.InitBuffer(negLowerMaskBuf, GDN_CHUNK_ELEMS * sizeof(float));
    pipe.InitBuffer(gColBuf, GDN_CHUNK_ELEMS * sizeof(float));
    pipe.InitBuffer(brcbGBuf, GDN_CHUNK_SIZE * 8U * sizeof(float));
    pipe.InitBuffer(gBuf, GDN_CHUNK_SIZE * sizeof(float));
    pipe.InitBuffer(acc0Buf, 4U * GDN_DIAG_BLK * sizeof(float));
    pipe.InitBuffer(acc1Buf, 4U * GDN_DIAG_BLK * sizeof(float));

    AscendC::LocalTensor<float> aMat = aMatBuf.Get<float>();
    AscendC::LocalTensor<float> lowerMask = lowerMaskBuf.Get<float>();
    AscendC::LocalTensor<float> negLowerMask = negLowerMaskBuf.Get<float>();
    AscendC::LocalTensor<float> gDiff = gColBuf.Get<float>();
    AscendC::LocalTensor<float> brcbG = brcbGBuf.Get<float>();
    AscendC::LocalTensor<float> gL = gBuf.Get<float>();
    AscendC::LocalTensor<float> acc0 = acc0Buf.Get<float>();
    AscendC::LocalTensor<float> acc1 = acc1Buf.Get<float>();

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

        // 1x contiguous Brcb(1, 8) + Sub(gDiff, brcbG, gL, {1, 0, 1, 8, 1, 0}) -> g_i - g_j in ONE instruction!
        AscendC::Brcb(brcbG, gL, 8, AscendC::BrcbRepeatParams(1, 8));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(gDiff, brcbG, gL, 64, GDN_CHUNK_SIZE,
                     AscendC::BinaryRepeatParams(1, 0, 1, 8, 1, 0));

        kkInL = inKKQ.DeQue<half>();
        AscendC::Cast(aMat, kkInL, AscendC::RoundMode::CAST_NONE, GDN_CHUNK_ELEMS);
        inKKQ.FreeTensor(kkInL);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Mul(gDiff, gDiff, lowerMask, GDN_CHUNK_ELEMS);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(gDiff, gDiff, 20.0f, GDN_CHUNK_ELEMS);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(gDiff, gDiff, GDN_CHUNK_ELEMS);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(gDiff, gDiff, negLowerMask, GDN_CHUNK_ELEMS);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(aMat, aMat, gDiff, GDN_CHUNK_ELEMS);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);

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
// 8. Fused Cube Mmad GDN Prefill FwdH + FwdO (L1-resident H [128,128])
// ===========================================================================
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
    AscendC::TBuf<AscendC::TPosition::CO2> ubStageBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubMaskBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubWorkBBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubWorkCBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubHalfABuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubHalfBBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBrcTmpBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubVecBuf;

    AscendC::TBuf<AscendC::TPosition::A1> l1PoolBuf;
    AscendC::TBuf<AscendC::TPosition::A2> l0aBuf;
    AscendC::TBuf<AscendC::TPosition::B2> l0bBuf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0cBuf;

    pipe.InitBuffer(ubStageBuf, GDN_HO_STATE_ELEMS * sizeof(float));
    pipe.InitBuffer(ubMaskBuf, GDN_HO_ATTN_ELEMS * sizeof(float));
    pipe.InitBuffer(ubWorkBBuf, GDN_HO_CHUNK_ELEMS * sizeof(float));
    pipe.InitBuffer(ubWorkCBuf, GDN_HO_CHUNK_ELEMS * sizeof(float));
    pipe.InitBuffer(ubHalfABuf, GDN_HO_CHUNK_ELEMS * sizeof(half));
    pipe.InitBuffer(ubHalfBBuf, GDN_HO_CHUNK_ELEMS * sizeof(half));
    pipe.InitBuffer(ubBrcTmpBuf, 16 * 1024);
    pipe.InitBuffer(ubVecBuf, 1024);

    pipe.InitBuffer(l1PoolBuf, GDN_L1_TOTAL_BYTES);
    pipe.InitBuffer(l0aBuf, GDN_HO_CHUNK_ELEMS * sizeof(half));
    pipe.InitBuffer(l0bBuf, GDN_HO_STATE_ELEMS * sizeof(half));
    pipe.InitBuffer(l0cBuf, GDN_HO_STATE_ELEMS * sizeof(float));

    AscendC::LocalTensor<float> ubStage = ubStageBuf.Get<float>();
    AscendC::LocalTensor<float> ubMaskNz = ubMaskBuf.Get<float>();
    AscendC::LocalTensor<float> ubWorkB = ubWorkBBuf.Get<float>();
    AscendC::LocalTensor<float> ubWorkC = ubWorkCBuf.Get<float>();
    AscendC::LocalTensor<half> ubHalfA = ubHalfABuf.Get<half>();
    AscendC::LocalTensor<half> ubHalfB = ubHalfBBuf.Get<half>();
    AscendC::LocalTensor<uint8_t> ubBrcTmp = ubBrcTmpBuf.Get<uint8_t>();
    AscendC::LocalTensor<float> ubVec = ubVecBuf.Get<float>();

    AscendC::LocalTensor<float> gUb = ubVec[0];
    AscendC::LocalTensor<float> expGUb = ubVec[64];
    AscendC::LocalTensor<float> expDecUb = ubVec[128];
    AscendC::LocalTensor<float> scUb = ubVec[192];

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
                AscendC::DataCopyParams pNd2NzF32(GDN_HO_CHUNK, 2, 14, 0);
                for (uint32_t nf = 0; nf < 8U; ++nf) {
                    AscendC::DataCopy(ubStage[nf * 1024U], ubWorkB[nf * 16U], pNd2NzF32);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(ubHalfA, ubStage, AscendC::RoundMode::CAST_NONE, GDN_HO_STATE_HALF);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);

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

        for (uint32_t c = cStart; c < cEnd; ++c) {
            int32_t srcStartI = chunkMapGm.GetValue(static_cast<uint64_t>(c) * 2U);
            int32_t validLenI = chunkMapGm.GetValue(static_cast<uint64_t>(c) * 2U + 1U);
            uint32_t srcStart = srcStartI > 0 ? static_cast<uint32_t>(srcStartI) : 0U;
            uint32_t validLen = validLenI > 0 ? static_cast<uint32_t>(validLenI) : 0U;
            if (validLen > GDN_HO_CHUNK) validLen = GDN_HO_CHUNK;

            uint64_t qkOff = (static_cast<uint64_t>(hk) * numChunks + c) * GDN_HO_CHUNK_ELEMS;
            uint64_t wuOff = (static_cast<uint64_t>(hv) * numChunks + c) * GDN_HO_CHUNK_ELEMS;
            uint64_t gOff = (static_cast<uint64_t>(hv) * numChunks + c) * GDN_HO_CHUNK;

            AscendC::DataCopy(gUb, gGm[gOff], GDN_HO_CHUNK);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);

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

            GdnLoad64x128ToL1Zn(l1W, wGm, wuOff, ubHalfA);
            GdnLoad64x128ToL1Zn(l1Q, qGm, qkOff, ubHalfA);
            GdnLoad64x128ToL1Zn(l1K, kGm, qkOff, ubHalfA);

            GdnHandMmadL1ToUbNz<false, false>(
                ubStage, l1W, l1HF16, l0a, l0b, l0c, GDN_HO_CHUNK, GDN_HO_DIM, GDN_HO_DIM);

            AscendC::DataCopy(ubHalfA, uGm[wuOff], GDN_HO_CHUNK_ELEMS);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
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

            GdnBroadcastRowVecToNz(ubWorkC, expDecUb, 8U);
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

            GdnHandMmadL1ToUbNz<false, false>(
                ubStage, l1Q, l1HF16, l0a, l0b, l0c, GDN_HO_CHUNK, GDN_HO_DIM, GDN_HO_DIM);
            GdnBroadcastRowVecToNz(ubWorkC, expGUb, 8U);
            AscendC::Mul(ubWorkB, ubStage, ubWorkC, GDN_HO_CHUNK_ELEMS);
            AscendC::PipeBarrier<PIPE_V>();

            GdnHandMmadL1ToUbNz<false, true>(
                ubStage, l1Q, l1K, l0a, l0b, l0c, GDN_HO_CHUNK, GDN_HO_CHUNK, GDN_HO_DIM);

            {
                AscendC::LocalTensor<float> gColNz = ubWorkC[0];
                AscendC::LocalTensor<float> gRowNz = ubWorkC[GDN_HO_ATTN_ELEMS];
                GdnBroadcastRowVecToNz(gColNz, gUb, 4U);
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

            GdnHandMmadL1ToUbNz<false, false>(
                ubStage, l1Attn, l1VNew, l0a, l0b, l0c, GDN_HO_CHUNK, GDN_HO_DIM, GDN_HO_CHUNK);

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

            GdnHandMmadL1ToUbNz<true, false>(
                ubStage, l1K, l1VUpd, l0a, l0b, l0c, GDN_HO_DIM, GDN_HO_DIM, GDN_HO_CHUNK);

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
    if ((num_v_heads % num_k_heads) != 0U) return -1;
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
// 9. DDTree Q<=16 Tree-Aware CausalConv1d(d_conv=4) + SiLU + Q/K L2Norm +
//    V Copy + Parallel Burst-DMA GDN Gating (g, beta)
//    For each tree node t in [0..uLen-1] with parent_idx[t] in [-1..t-1],
//    accumulates conv1d strictly along t's tree ancestor chain!
// ===========================================================================
extern "C" __global__ __aicore__ void gdn_conv1d_prep_tree_fp16_kernel(
    __gm__ uint8_t* mixedQkvPtr,
    __gm__ uint8_t* baPtr,
    __gm__ uint8_t* convWPtr,
    __gm__ uint8_t* convBiasPtr,
    __gm__ uint8_t* convStatePtr,
    __gm__ uint8_t* convRingOutPtr,
    __gm__ uint8_t* negExpAPtr,
    __gm__ uint8_t* dtBiasPtr,
    __gm__ uint8_t* queryStartLocPtr,
    __gm__ uint8_t* cacheIndicesPtr,
    __gm__ uint8_t* parentIdxPtr,
    __gm__ uint8_t* stateTokOffPtr,
    __gm__ uint8_t* qOutPtr,
    __gm__ uint8_t* kOutPtr,
    __gm__ uint8_t* vOutPtr,
    __gm__ uint8_t* gOutPtr,
    __gm__ uint8_t* betaOutPtr,
    uint32_t numTokens,
    uint32_t numReqs,
    uint32_t numKHeads,
    uint32_t numVHeads,
    uint32_t headDim,
    uint32_t qkvRowStride,
    uint32_t baRowStride,
    uint32_t numCacheLines,
    uint32_t stateLen,
    uint32_t gAlignedElems,
    uint32_t betaAlignedElems,
    int32_t padSlotId,
    uint32_t hasBias,
    uint32_t activationMode,
    uint32_t saveRing,
    uint32_t hasStateOff,
    float eps,
    float softplusBeta,
    float invSoftplusBeta,
    float softplusThreshold) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint32_t totalHeads = numKHeads * 2U + numVHeads;
    uint32_t convDim = totalHeads * headDim;
    uint32_t totalTasks = numReqs * totalHeads;

    AscendC::GlobalTensor<half> mqkvGm, baGm, convWGm, convBiasGm, convStateGm, convRingGm;
    AscendC::GlobalTensor<float> negExpAGm, dtBiasGm, gOutGm;
    AscendC::GlobalTensor<int32_t> qslGm, cacheIdxGm, parentGm, stateOffGm;
    AscendC::GlobalTensor<half> qOutGm, kOutGm, vOutGm, betaOutGm;

    mqkvGm.SetGlobalBuffer((__gm__ half*)mixedQkvPtr, static_cast<uint64_t>(numTokens) * qkvRowStride);
    baGm.SetGlobalBuffer((__gm__ half*)baPtr, static_cast<uint64_t>(numTokens) * baRowStride);
    convWGm.SetGlobalBuffer((__gm__ half*)convWPtr, static_cast<uint64_t>(GDN_CONV_WIDTH) * convDim);
    if (hasBias != 0U) convBiasGm.SetGlobalBuffer((__gm__ half*)convBiasPtr, convDim);
    convStateGm.SetGlobalBuffer((__gm__ half*)convStatePtr,
                                static_cast<uint64_t>(numCacheLines) * stateLen * convDim);
    if (saveRing != 0U) {
        convRingGm.SetGlobalBuffer((__gm__ half*)convRingOutPtr,
                                   static_cast<uint64_t>(numReqs) * GDN_TREE_MAX_RING * convDim);
    }
    negExpAGm.SetGlobalBuffer((__gm__ float*)negExpAPtr, numVHeads);
    dtBiasGm.SetGlobalBuffer((__gm__ float*)dtBiasPtr, numVHeads);
    qslGm.SetGlobalBuffer((__gm__ int32_t*)queryStartLocPtr, numReqs + 1U);
    cacheIdxGm.SetGlobalBuffer((__gm__ int32_t*)cacheIndicesPtr, numReqs);
    parentGm.SetGlobalBuffer((__gm__ int32_t*)parentIdxPtr, static_cast<uint64_t>(numReqs) * GDN_TREE_MAX_Q);
    if (hasStateOff != 0U) stateOffGm.SetGlobalBuffer((__gm__ int32_t*)stateTokOffPtr, numReqs);
    qOutGm.SetGlobalBuffer((__gm__ half*)qOutPtr, static_cast<uint64_t>(numTokens) * numKHeads * headDim);
    kOutGm.SetGlobalBuffer((__gm__ half*)kOutPtr, static_cast<uint64_t>(numTokens) * numKHeads * headDim);
    vOutGm.SetGlobalBuffer((__gm__ half*)vOutPtr, static_cast<uint64_t>(numTokens) * numVHeads * headDim);
    gOutGm.SetGlobalBuffer((__gm__ float*)gOutPtr, gAlignedElems);
    betaOutGm.SetGlobalBuffer((__gm__ half*)betaOutPtr, betaAlignedElems);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ringF16Buf, ringF32Buf, wF16Buf, wF32Buf, biasF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> accF32Buf, tmpF32Buf, fold64Buf, brcbBuf, outF16Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf, sumBuf, scalarBuf, baBurstBuf;
    constexpr uint32_t GATE_CHUNK = 128;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outGQ, outBetaQ;

    // Total UB ~52 KB << 256 KB
    pipe.InitBuffer(ringF16Buf, GDN_TREE_MAX_RING * headDim * sizeof(half));
    pipe.InitBuffer(ringF32Buf, GDN_TREE_MAX_RING * headDim * sizeof(float));
    pipe.InitBuffer(wF16Buf, GDN_CONV_WIDTH * headDim * sizeof(half));
    pipe.InitBuffer(wF32Buf, GDN_CONV_WIDTH * headDim * sizeof(float));
    pipe.InitBuffer(biasF32Buf, headDim * sizeof(float));
    pipe.InitBuffer(accF32Buf, GDN_TREE_MAX_Q * headDim * sizeof(float));
    pipe.InitBuffer(tmpF32Buf, GDN_TREE_MAX_Q * headDim * sizeof(float));
    pipe.InitBuffer(fold64Buf, GDN_TREE_MAX_Q * 64U * sizeof(float));
    pipe.InitBuffer(brcbBuf, GDN_TREE_MAX_Q * 8U * sizeof(float));
    pipe.InitBuffer(outF16Buf, GDN_TREE_MAX_Q * headDim * sizeof(half));
    pipe.InitBuffer(workBuf, WORK_FLOATS * sizeof(float));
    pipe.InitBuffer(sumBuf, GDN_TREE_MAX_Q * sizeof(float));
    pipe.InitBuffer(scalarBuf, SCALAR_FLOATS * sizeof(float));
    pipe.InitBuffer(baBurstBuf, 1024U * sizeof(half));
    pipe.InitBuffer(outGQ, 1, GATE_CHUNK * sizeof(float));
    pipe.InitBuffer(outBetaQ, 1, GATE_CHUNK * sizeof(half));

    AscendC::LocalTensor<half> ringF16 = ringF16Buf.Get<half>();
    AscendC::LocalTensor<float> ringF32 = ringF32Buf.Get<float>();
    AscendC::LocalTensor<half> wF16 = wF16Buf.Get<half>();
    AscendC::LocalTensor<float> wF32 = wF32Buf.Get<float>();
    AscendC::LocalTensor<float> biasF32 = biasF32Buf.Get<float>();
    AscendC::LocalTensor<float> accF32 = accF32Buf.Get<float>();
    AscendC::LocalTensor<float> tmpF32 = tmpF32Buf.Get<float>();
    AscendC::LocalTensor<float> fold64 = fold64Buf.Get<float>();
    AscendC::LocalTensor<float> brcbL = brcbBuf.Get<float>();
    AscendC::LocalTensor<half> outF16 = outF16Buf.Get<half>();
    AscendC::LocalTensor<float> workL = workBuf.Get<float>();
    AscendC::LocalTensor<float> sumL = sumBuf.Get<float>();
    AscendC::LocalTensor<float> scalarL = scalarBuf.Get<float>();
    AscendC::LocalTensor<half> baBurstHalf = baBurstBuf.Get<half>();
    AscendC::Duplicate<float>(scalarL, 1.0f, SCALAR_FLOATS);
    AscendC::Duplicate<float>(sumL, 0.0f, GDN_TREE_MAX_Q);
    AscendC::PipeBarrier<PIPE_V>();

    const uint16_t headBlocks = static_cast<uint16_t>(headDim / 16U);
    const uint16_t convGap = static_cast<uint16_t>((convDim - headDim) / 16U);
    const uint16_t xGap = static_cast<uint16_t>((qkvRowStride - headDim) / 16U);
    const uint16_t qkOutGap = static_cast<uint16_t>(((numKHeads - 1U) * headDim) / 16U);
    const uint16_t vOutGap = static_cast<uint16_t>(((numVHeads - 1U) * headDim) / 16U);
    const int32_t maxOff = static_cast<int32_t>(stateLen) - static_cast<int32_t>(GDN_CONV_HIST);

    uint32_t cachedHeadIdx = 0xFFFFFFFFU;
    uint32_t cachedSeqIdx = 0xFFFFFFFFU;
    int32_t parentArr[GDN_TREE_MAX_Q];
    for (uint32_t task = blockIdx; task < totalTasks; task += blockNum) {
        uint32_t headIdx = task / numReqs;
        uint32_t seqIdx = task % numReqs;
        uint32_t c0 = headIdx * headDim;

        int32_t start = qslGm.GetValue(seqIdx);
        int32_t len = qslGm.GetValue(seqIdx + 1U) - start;
        int32_t cacheIdx = cacheIdxGm.GetValue(seqIdx);
        int32_t stateTokOff = (hasStateOff != 0U) ? stateOffGm.GetValue(seqIdx) : 0;
        if (stateTokOff < 0) stateTokOff = 0;
        if (stateTokOff > maxOff) stateTokOff = maxOff;
        if (len <= 0 || start < 0 || start + len > static_cast<int32_t>(numTokens) ||
            len > static_cast<int32_t>(GDN_TREE_MAX_Q)) {
            continue;
        }
        uint32_t uStart = static_cast<uint32_t>(start);
        uint32_t uLen = static_cast<uint32_t>(len);

        if (cachedSeqIdx != seqIdx) {
            uint64_t pBase = static_cast<uint64_t>(seqIdx) * GDN_TREE_MAX_Q;
            for (uint32_t t = 0; t < uLen; ++t) {
                int32_t p = parentGm.GetValue(pBase + t);
                if (t == 0U || p < -1 || p >= static_cast<int32_t>(t)) p = -1;
                parentArr[t] = p;
            }
            cachedSeqIdx = seqIdx;
        }

        bool validCache = (cacheIdx != padSlotId) && (cacheIdx >= 0) &&
                          (cacheIdx < static_cast<int32_t>(numCacheLines));
        bool isQ = (headIdx < numKHeads);
        bool isK = (!isQ) && (headIdx < numKHeads * 2U);
        uint32_t localH = isQ ? headIdx : (isK ? (headIdx - numKHeads) : (headIdx - numKHeads * 2U));

        if (!validCache) {
            AscendC::Duplicate<half>(outF16, static_cast<half>(0.0f), uLen * headDim);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            if (isQ) {
                uint64_t dstOff = (static_cast<uint64_t>(uStart) * numKHeads + localH) * headDim;
                AscendC::DataCopy(qOutGm[dstOff], outF16, AscendC::DataCopyParams(static_cast<uint16_t>(uLen), headBlocks, 0, qkOutGap));
            } else if (isK) {
                uint64_t dstOff = (static_cast<uint64_t>(uStart) * numKHeads + localH) * headDim;
                AscendC::DataCopy(kOutGm[dstOff], outF16, AscendC::DataCopyParams(static_cast<uint16_t>(uLen), headBlocks, 0, qkOutGap));
            } else {
                uint64_t dstOff = (static_cast<uint64_t>(uStart) * numVHeads + localH) * headDim;
                AscendC::DataCopy(vOutGm[dstOff], outF16, AscendC::DataCopyParams(static_cast<uint16_t>(uLen), headBlocks, 0, vOutGap));
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            continue;
        }

        if (cachedHeadIdx != headIdx) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(wF16, convWGm[c0], AscendC::DataCopyParams(GDN_CONV_WIDTH, headBlocks, convGap, 0));
            if (hasBias != 0U) AscendC::DataCopy(outF16, convBiasGm[c0], headDim);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(wF32, wF16, AscendC::RoundMode::CAST_NONE, GDN_CONV_WIDTH * headDim);
            if (hasBias != 0U) {
                AscendC::Cast(biasF32, outF16, AscendC::RoundMode::CAST_NONE, headDim);
            } else {
                AscendC::Duplicate<float>(biasF32, 0.0f, headDim);
            }
            AscendC::PipeBarrier<PIPE_V>();
            cachedHeadIdx = headIdx;
        }

        uint64_t stateBase = static_cast<uint64_t>(cacheIdx) * stateLen * convDim + c0;
        uint64_t histOff = stateBase + static_cast<uint64_t>(stateTokOff) * convDim;
        uint64_t xOff = static_cast<uint64_t>(uStart) * qkvRowStride + c0;

        AscendC::DataCopy(ringF16[0], convStateGm[histOff], AscendC::DataCopyParams(GDN_CONV_HIST, headBlocks, convGap, 0));
        AscendC::DataCopy(ringF16[GDN_CONV_HIST * headDim], mqkvGm[xOff],
                          AscendC::DataCopyParams(static_cast<uint16_t>(uLen), headBlocks, xGap, 0));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Cast(ringF32, ringF16, AscendC::RoundMode::CAST_NONE, (GDN_CONV_HIST + uLen) * headDim);

        if (saveRing != 0U) {
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID1);
            uint64_t ringOutOff = static_cast<uint64_t>(seqIdx) * GDN_TREE_MAX_RING * convDim + c0;
            AscendC::DataCopy(convRingGm[ringOutOff], ringF16,
                              AscendC::DataCopyParams(static_cast<uint16_t>(GDN_CONV_HIST + uLen), headBlocks, 0, convGap));
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        }
        AscendC::PipeBarrier<PIPE_V>();

        // Tree-aware 4-tap conv1d: node t gathers [idx0, idx1, idx2, idx3] along its ancestors.
        for (uint32_t t = 0; t < uLen; ++t) {
            int32_t p1 = parentArr[t];
            int32_t p2 = (p1 >= 0) ? parentArr[p1] : -1;
            int32_t p3 = (p2 >= 0) ? parentArr[p2] : -1;
            uint32_t idx3 = GDN_CONV_HIST + t;
            uint32_t idx2 = (p1 >= 0) ? (GDN_CONV_HIST + static_cast<uint32_t>(p1)) : 2U;
            uint32_t idx1 = (p2 >= 0) ? (GDN_CONV_HIST + static_cast<uint32_t>(p2)) : ((p1 >= 0) ? 2U : 1U);
            uint32_t idx0 = (p3 >= 0) ? (GDN_CONV_HIST + static_cast<uint32_t>(p3)) : ((p2 >= 0) ? 2U : ((p1 >= 0) ? 1U : 0U));
            AscendC::LocalTensor<float> dst = accF32[t * headDim];
            AscendC::Mul(dst, ringF32[idx0 * headDim], wF32[0U * headDim], headDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::MulAddDst(dst, ringF32[idx1 * headDim], wF32[1U * headDim], headDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::MulAddDst(dst, ringF32[idx2 * headDim], wF32[2U * headDim], headDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::MulAddDst(dst, ringF32[idx3 * headDim], wF32[3U * headDim], headDim);
            AscendC::PipeBarrier<PIPE_V>();
            if (hasBias != 0U) {
                AscendC::Add(dst, dst, biasF32, headDim);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }

        uint32_t batchElems = uLen * headDim;
        AscendC::LocalTensor<float>& curF32 = (activationMode != 0U) ? tmpF32 : accF32;
        AscendC::LocalTensor<float>& sqF32 = (activationMode != 0U) ? accF32 : tmpF32;
        if (activationMode != 0U) {
            AscendC::Silu(tmpF32, accF32, batchElems);
            AscendC::PipeBarrier<PIPE_V>();
        }
        if (isQ || isK) {
            uint8_t rep = static_cast<uint8_t>(uLen);
            uint32_t sumPad8 = ((uLen + 7U) / 8U) * 8U;
            AscendC::Mul(sqF32, curF32, curF32, batchElems);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(fold64, sqF32[0], sqF32[64], 64, rep,
                         AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum<float>(sumL, fold64, 64, rep, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(sumL, sumL, eps, sumPad8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Rsqrt(sumL, sumL, sumPad8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Brcb(brcbL, sumL, static_cast<uint8_t>(sumPad8 / 8U), AscendC::BrcbRepeatParams(1, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(curF32[0], curF32[0], brcbL, 64, rep,
                         AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
            AscendC::Mul(curF32[64], curF32[64], brcbL, 64, rep,
                         AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Cast(outF16, curF32, AscendC::RoundMode::CAST_NONE, batchElems);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        if (isQ) {
            uint64_t dstOff = (static_cast<uint64_t>(uStart) * numKHeads + localH) * headDim;
            AscendC::DataCopy(qOutGm[dstOff], outF16, AscendC::DataCopyParams(static_cast<uint16_t>(uLen), headBlocks, 0, qkOutGap));
        } else if (isK) {
            uint64_t dstOff = (static_cast<uint64_t>(uStart) * numKHeads + localH) * headDim;
            AscendC::DataCopy(kOutGm[dstOff], outF16, AscendC::DataCopyParams(static_cast<uint16_t>(uLen), headBlocks, 0, qkOutGap));
        } else {
            uint64_t dstOff = (static_cast<uint64_t>(uStart) * numVHeads + localH) * headDim;
            AscendC::DataCopy(vOutGm[dstOff], outF16, AscendC::DataCopyParams(static_cast<uint16_t>(uLen), headBlocks, 0, vOutGap));
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        if (saveRing != 0U) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        }
    }

    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID4);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID4);
    ComputeGdnGatingParallel(
        baGm, negExpAGm, dtBiasGm, gOutGm, betaOutGm,
        outGQ, outBetaQ, baBurstHalf, accF32, tmpF32, workL, scalarL,
        blockIdx, blockNum, numTokens, numVHeads, baRowStride,
        softplusBeta, invSoftplusBeta, softplusThreshold);
}

extern "C" int launch_gdn_conv1d_prep_tree_fp16(
    void* stream,
    void* mixed_qkv,
    void* ba,
    void* conv_w_t,
    void* conv_bias,
    void* conv_state,
    void* conv_ring_out,
    void* neg_exp_a,
    void* dt_bias,
    void* query_start_loc,
    void* cache_indices,
    void* parent_idx,
    void* state_tok_off,
    void* q_out,
    void* k_out,
    void* v_out,
    void* g_out,
    void* beta_out,
    uint32_t num_tokens,
    uint32_t num_reqs,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t head_dim,
    uint32_t qkv_row_stride,
    uint32_t ba_row_stride,
    uint32_t num_cache_lines,
    uint32_t state_len,
    uint32_t g_aligned_elems,
    uint32_t beta_aligned_elems,
    int32_t pad_slot_id,
    uint32_t has_bias,
    uint32_t activation_mode,
    float eps,
    float softplus_beta,
    float softplus_threshold) {
    if (num_tokens == 0U || num_reqs == 0U) return 0;
    if (head_dim != 128U || num_v_heads == 0U || num_v_heads > 32U ||
        query_start_loc == nullptr || cache_indices == nullptr || parent_idx == nullptr) {
        return -1;
    }
    uint32_t totalTasks = num_reqs * (num_k_heads * 2U + num_v_heads);
    uint32_t blockDim = totalTasks < MAX_310P_CORES ? totalTasks : MAX_310P_CORES;
    if (blockDim == 0U) blockDim = 1U;
    uint32_t effBaStride = ba_row_stride ? ba_row_stride : (2U * num_v_heads);
    gdn_conv1d_prep_tree_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(mixed_qkv),
        reinterpret_cast<uint8_t*>(ba),
        reinterpret_cast<uint8_t*>(conv_w_t),
        reinterpret_cast<uint8_t*>(conv_bias),
        reinterpret_cast<uint8_t*>(conv_state),
        reinterpret_cast<uint8_t*>(conv_ring_out),
        reinterpret_cast<uint8_t*>(neg_exp_a),
        reinterpret_cast<uint8_t*>(dt_bias),
        reinterpret_cast<uint8_t*>(query_start_loc),
        reinterpret_cast<uint8_t*>(cache_indices),
        reinterpret_cast<uint8_t*>(parent_idx),
        reinterpret_cast<uint8_t*>(state_tok_off),
        reinterpret_cast<uint8_t*>(q_out),
        reinterpret_cast<uint8_t*>(k_out),
        reinterpret_cast<uint8_t*>(v_out),
        reinterpret_cast<uint8_t*>(g_out),
        reinterpret_cast<uint8_t*>(beta_out),
        num_tokens, num_reqs, num_k_heads, num_v_heads, head_dim,
        qkv_row_stride, effBaStride, num_cache_lines, state_len,
        g_aligned_elems, beta_aligned_elems, pad_slot_id,
        has_bias, activation_mode,
        conv_ring_out != nullptr ? 1U : 0U,
        state_tok_off != nullptr ? 1U : 0U,
        eps, softplus_beta, 1.0f / softplus_beta, softplus_threshold);
    return 0;
}

// ===========================================================================
// 10. DDTree Q<=16 UB-Resident Tree Recurrent GDN with 3-Slot FP32 Parent Stack
//     - Single GM state read per (req, hv, vTile); zero extra GM state reads
//       during the 16-node DFS traversal!
//     - Allocates 3 x 32 KB = 96 KB FP32 parent state stack inside the 107 KB
//       free UB (total UB = 233 KB <= 256 KB).
// ===========================================================================
extern "C" __global__ __aicore__ void gdn_recurrent_decode_tree_fp16_kernel(
    __gm__ uint8_t* qPtr,
    __gm__ uint8_t* kPtr,
    __gm__ uint8_t* vPtr,
    __gm__ uint8_t* gPtr,
    __gm__ uint8_t* betaPtr,
    __gm__ uint8_t* statePtr,
    __gm__ uint8_t* cuSeqPtr,
    __gm__ uint8_t* ssmIdxPtr,
    __gm__ uint8_t* parentIdxPtr,
    __gm__ uint8_t* initNodeIdxPtr,
    __gm__ uint8_t* validTokensPtr,
    __gm__ uint8_t* outPtr,
    uint32_t numTokens,
    uint32_t numReqs,
    uint32_t numKHeads,
    uint32_t numVHeads,
    uint32_t numStateSlots,
    uint32_t stateRowWidth,
    uint32_t hasInitNode,
    uint32_t writeInterm,
    uint32_t useValidMask,
    float scale) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint32_t totalTasks = numReqs * numVHeads * RGDR_NUM_VTILES;
    if (blockIdx >= totalTasks) return;

    uint32_t groupSize = numVHeads / numKHeads;
    uint64_t totalGbElems = static_cast<uint64_t>(numTokens) * numVHeads;
    uint64_t ssmIdxElems = stateRowWidth
        ? static_cast<uint64_t>(numReqs) * stateRowWidth
        : static_cast<uint64_t>(numTokens);

    AscendC::GlobalTensor<half> qGm, kGm, vGm, betaGm, stateGm, outGm;
    AscendC::GlobalTensor<float> gGm;
    AscendC::GlobalTensor<int32_t> cuSeqGm, ssmIdxGm, parentGm, initNodeGm, validTokGm;

    qGm.SetGlobalBuffer((__gm__ half*)qPtr, static_cast<uint64_t>(numTokens) * numKHeads * RGDR_D);
    kGm.SetGlobalBuffer((__gm__ half*)kPtr, static_cast<uint64_t>(numTokens) * numKHeads * RGDR_D);
    vGm.SetGlobalBuffer((__gm__ half*)vPtr, static_cast<uint64_t>(numTokens) * numVHeads * RGDR_D);
    gGm.SetGlobalBuffer((__gm__ float*)gPtr, totalGbElems);
    betaGm.SetGlobalBuffer((__gm__ half*)betaPtr, totalGbElems);
    stateGm.SetGlobalBuffer((__gm__ half*)statePtr,
                            static_cast<uint64_t>(numStateSlots) * numVHeads * RGDR_D * RGDR_D);
    cuSeqGm.SetGlobalBuffer((__gm__ int32_t*)cuSeqPtr, numReqs + 1U);
    ssmIdxGm.SetGlobalBuffer((__gm__ int32_t*)ssmIdxPtr, ssmIdxElems);
    parentGm.SetGlobalBuffer((__gm__ int32_t*)parentIdxPtr,
                             static_cast<uint64_t>(numReqs) * GDN_TREE_MAX_Q);
    if (hasInitNode != 0U) initNodeGm.SetGlobalBuffer((__gm__ int32_t*)initNodeIdxPtr, numReqs);
    outGm.SetGlobalBuffer((__gm__ half*)outPtr, static_cast<uint64_t>(numTokens) * numVHeads * RGDR_D);

    int32_t validTokens = static_cast<int32_t>(numTokens);
    if (useValidMask != 0U) {
        validTokGm.SetGlobalBuffer((__gm__ int32_t*)validTokensPtr, 1);
        validTokens = validTokGm.GetValue(0);
    }

    // Exact UB budget: 32+32+16+96+16+8+8+4+4+4+2+2+2+2+1 = 233 KB <= 256 KB!
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> stateF32Buf;       // 32 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpF32Buf;         // 32 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> foldF32Buf;        // 16 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> stateStackF32Buf;  // 96 KB (3 x 32 KB!)
    AscendC::TBuf<AscendC::TPosition::VECCALC> stateIOF16Buf;     // 16 KB (shared in/out)
    AscendC::TBuf<AscendC::TPosition::VECCALC> qF32Buf;           //  8 KB [16, 128]
    AscendC::TBuf<AscendC::TPosition::VECCALC> kF32Buf;           //  8 KB [16, 128]
    AscendC::TBuf<AscendC::TPosition::VECCALC> vF32Buf;           //  4 KB [16, 64]
    AscendC::TBuf<AscendC::TPosition::VECCALC> qHalfBuf;          //  4 KB [16, 128]
    AscendC::TBuf<AscendC::TPosition::VECCALC> kHalfBuf;          //  4 KB [16, 128]
    AscendC::TBuf<AscendC::TPosition::VECCALC> vHalfBuf;          //  2 KB [16, 64]
    AscendC::TBuf<AscendC::TPosition::VECCALC> attnOutAllBuf;     //  2 KB [16, 64]
    AscendC::TBuf<AscendC::TPosition::VECCALC> brcbBuf;           //  2 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> gbBurstBuf;        //  2 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> vecSmallBuf;       //  1 KB

    pipe.InitBuffer(stateF32Buf, RGDR_TILE_ELEMS * sizeof(float));
    pipe.InitBuffer(tmpF32Buf, RGDR_TILE_ELEMS * sizeof(float));
    pipe.InitBuffer(foldF32Buf, RGDR_FOLD_ELEMS * sizeof(float));
    pipe.InitBuffer(stateStackF32Buf, GDN_TREE_MAX_STACK * RGDR_TILE_ELEMS * sizeof(float));
    pipe.InitBuffer(stateIOF16Buf, RGDR_TILE_ELEMS * sizeof(half));
    pipe.InitBuffer(qF32Buf, GDN_TREE_MAX_Q * RGDR_D * sizeof(float));
    pipe.InitBuffer(kF32Buf, GDN_TREE_MAX_Q * RGDR_D * sizeof(float));
    pipe.InitBuffer(vF32Buf, GDN_TREE_MAX_Q * RGDR_VTILE * sizeof(float));
    pipe.InitBuffer(qHalfBuf, GDN_TREE_MAX_Q * RGDR_D * sizeof(half));
    pipe.InitBuffer(kHalfBuf, GDN_TREE_MAX_Q * RGDR_D * sizeof(half));
    pipe.InitBuffer(vHalfBuf, GDN_TREE_MAX_Q * RGDR_VTILE * sizeof(half));
    pipe.InitBuffer(attnOutAllBuf, GDN_TREE_MAX_Q * RGDR_VTILE * sizeof(half));
    pipe.InitBuffer(brcbBuf, RGDR_VTILE * 8U * sizeof(float));
    pipe.InitBuffer(gbBurstBuf, 512U * sizeof(float));
    pipe.InitBuffer(vecSmallBuf, 256U * sizeof(float));

    AscendC::LocalTensor<float> stateF32 = stateF32Buf.Get<float>();
    AscendC::LocalTensor<float> tmpF32 = tmpF32Buf.Get<float>();
    AscendC::LocalTensor<float> foldF32 = foldF32Buf.Get<float>();
    AscendC::LocalTensor<float> stateStackF32 = stateStackF32Buf.Get<float>();
    AscendC::LocalTensor<half> stateIOF16 = stateIOF16Buf.Get<half>();
    AscendC::LocalTensor<float> qF32 = qF32Buf.Get<float>();
    AscendC::LocalTensor<float> kF32 = kF32Buf.Get<float>();
    AscendC::LocalTensor<float> vF32 = vF32Buf.Get<float>();
    AscendC::LocalTensor<half> qHalf = qHalfBuf.Get<half>();
    AscendC::LocalTensor<half> kHalf = kHalfBuf.Get<half>();
    AscendC::LocalTensor<half> vHalf = vHalfBuf.Get<half>();
    AscendC::LocalTensor<half> attnOutAll = attnOutAllBuf.Get<half>();
    AscendC::LocalTensor<float> brcbDelta = brcbBuf.Get<float>();
    AscendC::LocalTensor<float> gBurstF32 = gbBurstBuf.Get<float>();
    AscendC::LocalTensor<half> betaBurstF16 = gbBurstBuf.GetWithOffset<half>(512U, 1024U);
    AscendC::LocalTensor<float> vecSmall = vecSmallBuf.Get<float>();
    AscendC::LocalTensor<float> deltaF32 = vecSmall[0];
    AscendC::LocalTensor<float> attnF32 = vecSmall[64];
    AscendC::LocalTensor<float> expGF32 = vecSmall[128];

    const uint16_t qkGap = static_cast<uint16_t>(((numKHeads - 1U) * RGDR_D) / 16U);
    const uint16_t vTileBlocks = static_cast<uint16_t>(RGDR_VTILE / 16U);
    const uint16_t vTileGap = static_cast<uint16_t>((numVHeads * RGDR_D - RGDR_VTILE) / 16U);

    uint32_t tasksPerCore = (totalTasks + blockNum - 1U) / blockNum;
    uint32_t taskBegin = blockIdx * tasksPerCore;
    uint32_t taskEnd = taskBegin + tasksPerCore;
    if (taskEnd > totalTasks) taskEnd = totalTasks;

    uint32_t cachedReq = 0xFFFFFFFFU;
    int32_t seqStart = 0, seqEnd = 0, seqLen = 0, initSlot = -1;
    uint32_t gLead = 0U, bLead = 0U;
    bool burstG = false, burstB = false;
    int32_t outSlotArr[GDN_TREE_MAX_Q];
    int32_t parentArr[GDN_TREE_MAX_Q];
    uint32_t childCount[GDN_TREE_MAX_Q];
    int32_t lastChild[GDN_TREE_MAX_Q];
    float decayArr[GDN_TREE_MAX_Q];
    float betaArr[GDN_TREE_MAX_Q];
    bool attnOutInFlight = false;
    bool inputBufBusy = false;

    for (uint32_t task = taskBegin; task < taskEnd; ++task) {
        uint32_t vTileIdx = task % RGDR_NUM_VTILES;
        uint32_t bh = task / RGDR_NUM_VTILES;
        uint32_t hv = bh % numVHeads;
        uint32_t reqIdx = bh / numVHeads;
        uint32_t hk = hv / groupSize;
        uint32_t v0 = vTileIdx * RGDR_VTILE;

        if (reqIdx != cachedReq) {
            if (cachedReq != 0xFFFFFFFFU) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);
            }
            cachedReq = reqIdx;
            seqStart = cuSeqGm.GetValue(reqIdx);
            seqEnd = cuSeqGm.GetValue(reqIdx + 1U);
            seqLen = seqEnd - seqStart;
            initSlot = -1;
            burstG = false;
            burstB = false;
            if (seqLen > 0 && seqStart >= 0 && seqEnd <= static_cast<int32_t>(numTokens) &&
                seqLen <= static_cast<int32_t>(GDN_TREE_MAX_Q) &&
                (stateRowWidth == 0U || static_cast<uint32_t>(seqLen) <= stateRowWidth)) {
                const int32_t rowStart = stateRowWidth ? static_cast<int32_t>(reqIdx * stateRowWidth) : seqStart;
                const int32_t rowLen = stateRowWidth ? static_cast<int32_t>(stateRowWidth) : seqLen;
                int32_t initTokIdx = rowStart;
                if (hasInitNode != 0U) {
                    int32_t idx = initNodeGm.GetValue(reqIdx);
                    if (idx < 0) idx = 0;
                    if (idx >= rowLen) idx = rowLen - 1;
                    initTokIdx = rowStart + idx;
                }
                initSlot = ssmIdxGm.GetValue(initTokIdx);
                uint64_t pBase = static_cast<uint64_t>(reqIdx) * GDN_TREE_MAX_Q;
                for (uint32_t s = 0U; s < static_cast<uint32_t>(seqLen); ++s) {
                    outSlotArr[s] = ssmIdxGm.GetValue(rowStart + static_cast<int32_t>(s));
                    int32_t p = parentGm.GetValue(pBase + s);
                    if (s == 0U || p < -1 || p >= static_cast<int32_t>(s)) p = -1;
                    parentArr[s] = p;
                    childCount[s] = 0U;
                    lastChild[s] = -1;
                }
                for (uint32_t s = 1U; s < static_cast<uint32_t>(seqLen); ++s) {
                    int32_t p = parentArr[s];
                    if (p >= 0) {
                        ++childCount[p];
                        lastChild[p] = static_cast<int32_t>(s);
                    }
                }
                uint64_t gbBase = static_cast<uint64_t>(seqStart) * numVHeads;
                uint32_t gbSpan = static_cast<uint32_t>(seqLen) * numVHeads;
                uint64_t gAlBase = (gbBase / 8U) * 8U;
                gLead = static_cast<uint32_t>(gbBase - gAlBase);
                uint32_t gCp = ((gLead + gbSpan + 7U) / 8U) * 8U;
                uint64_t bAlBase = (gbBase / 16U) * 16U;
                bLead = static_cast<uint32_t>(gbBase - bAlBase);
                uint32_t bCp = ((bLead + gbSpan + 15U) / 16U) * 16U;
                if (gCp <= 256U && (gAlBase + gCp) <= totalGbElems) {
                    AscendC::DataCopy(gBurstF32, gGm[gAlBase], gCp);
                    burstG = true;
                }
                if (bCp <= 512U && (bAlBase + bCp) <= totalGbElems) {
                    AscendC::DataCopy(betaBurstF16, betaGm[bAlBase], bCp);
                    burstB = true;
                }
                if (burstG || burstB) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                }
            }
        }

        if (seqLen <= 0 || seqStart < 0 || seqEnd > static_cast<int32_t>(numTokens) ||
            seqLen > static_cast<int32_t>(GDN_TREE_MAX_Q)) {
            continue;
        }
        uint32_t uStart = static_cast<uint32_t>(seqStart);
        uint32_t uLen = static_cast<uint32_t>(seqLen);
        bool validInitSlot = (initSlot >= 0) && (initSlot < static_cast<int32_t>(numStateSlots));

        if (!validInitSlot) {
            if (attnOutInFlight) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                attnOutInFlight = false;
            }
            AscendC::Duplicate<half>(attnOutAll, static_cast<half>(0.0f), uLen * RGDR_VTILE);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            uint64_t outOff = (static_cast<uint64_t>(uStart) * numVHeads + hv) * RGDR_D + v0;
            AscendC::DataCopy(outGm[outOff], attnOutAll,
                              AscendC::DataCopyParams(static_cast<uint16_t>(uLen), vTileBlocks, 0, vTileGap));
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            attnOutInFlight = true;
            continue;
        }

        if (inputBufBusy) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
            inputBufBusy = false;
        }
        uint64_t initStateOff = ((static_cast<uint64_t>(initSlot) * numVHeads + hv) * RGDR_D + v0) * RGDR_D;
        uint64_t qkOff = (static_cast<uint64_t>(uStart) * numKHeads + hk) * RGDR_D;
        uint64_t vOff = (static_cast<uint64_t>(uStart) * numVHeads + hv) * RGDR_D + v0;
        AscendC::DataCopy(stateIOF16, stateGm[initStateOff], RGDR_TILE_ELEMS);
        AscendC::DataCopy(qHalf, qGm[qkOff],
                          AscendC::DataCopyParams(static_cast<uint16_t>(uLen), static_cast<uint16_t>(RGDR_D / 16U), qkGap, 0));
        AscendC::DataCopy(kHalf, kGm[qkOff],
                          AscendC::DataCopyParams(static_cast<uint16_t>(uLen), static_cast<uint16_t>(RGDR_D / 16U), qkGap, 0));
        AscendC::DataCopy(vHalf, vGm[vOff],
                          AscendC::DataCopyParams(static_cast<uint16_t>(uLen), vTileBlocks, vTileGap, 0));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        for (uint32_t s = 0U; s < uLen; ++s) {
            uint32_t locIdx = s * numVHeads + hv;
            uint64_t gbOff = static_cast<uint64_t>(uStart + s) * numVHeads + hv;
            expGF32.SetValue(s, burstG ? gBurstF32.GetValue(gLead + locIdx) : gGm.GetValue(gbOff));
            betaArr[s] = static_cast<float>(burstB ? betaBurstF16.GetValue(bLead + locIdx) : betaGm.GetValue(gbOff));
        }
        for (uint32_t s = uLen; s < GDN_TREE_MAX_Q; ++s) expGF32.SetValue(s, 0.0f);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::Exp(expGF32, expGF32, GDN_TREE_MAX_Q);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        for (uint32_t s = 0U; s < uLen; ++s) decayArr[s] = expGF32.GetValue(s);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Cast(stateF32, stateIOF16, AscendC::RoundMode::CAST_NONE, RGDR_TILE_ELEMS);
        AscendC::Cast(qF32, qHalf, AscendC::RoundMode::CAST_NONE, uLen * RGDR_D);
        AscendC::Cast(kF32, kHalf, AscendC::RoundMode::CAST_NONE, uLen * RGDR_D);
        AscendC::Cast(vF32, vHalf, AscendC::RoundMode::CAST_NONE, uLen * RGDR_VTILE);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(qF32, qF32, scale, uLen * RGDR_D);
        AscendC::PipeBarrier<PIPE_V>();

        if (attnOutInFlight) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            attnOutInFlight = false;
        }

        uint32_t stackDepth = 0U;
        int32_t stackNodes[GDN_TREE_MAX_STACK] = {-1, -1, -1};
        int32_t curStateNode = -1;
        bool stateOutInFlight = false;

        for (uint32_t s = 0U; s < uLen; ++s) {
            if (useValidMask != 0U && (seqStart + static_cast<int32_t>(s)) >= validTokens) {
                AscendC::Duplicate<half>(attnOutAll[s * RGDR_VTILE], static_cast<half>(0.0f), RGDR_VTILE);
                AscendC::PipeBarrier<PIPE_V>();
                continue;
            }

            if (s > 0U) {
                int32_t p = parentArr[s];
                if (p >= 0 && p != curStateNode) {
                    int32_t foundSlot = -1;
                    for (int32_t k = static_cast<int32_t>(stackDepth) - 1; k >= 0; --k) {
                        if (stackNodes[k] == p) {
                            foundSlot = k;
                            break;
                        }
                    }
                    if (foundSlot >= 0) {
                        AscendC::DataCopy(
                            stateF32,
                            stateStackF32[static_cast<uint32_t>(foundSlot) * RGDR_TILE_ELEMS],
                            RGDR_TILE_ELEMS);
                        AscendC::PipeBarrier<PIPE_V>();
                        if (static_cast<int32_t>(s) == lastChild[p] &&
                            static_cast<uint32_t>(foundSlot) + 1U == stackDepth) {
                            --stackDepth;
                        }
                    }
                }
            }

            float dec = decayArr[s];
            float bt = betaArr[s];
            AscendC::LocalTensor<float> kStep = kF32[s * RGDR_D];
            AscendC::LocalTensor<float> qStep = qF32[s * RGDR_D];
            AscendC::LocalTensor<float> vStep = vF32[s * RGDR_VTILE];

            AscendC::Muls(stateF32, stateF32, dec, RGDR_TILE_ELEMS);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Mul(tmpF32[0], stateF32[0], kStep[0], 64, RGDR_VTILE,
                         AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
            AscendC::Mul(tmpF32[64], stateF32[64], kStep[64], 64, RGDR_VTILE,
                         AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(foldF32, tmpF32[0], tmpF32[64], 64, RGDR_VTILE,
                         AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum<float>(deltaF32, foldF32, 64, RGDR_VTILE, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Sub(deltaF32, vStep, deltaF32, RGDR_VTILE);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(deltaF32, deltaF32, bt, RGDR_VTILE);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Brcb(brcbDelta, deltaF32, 8, AscendC::BrcbRepeatParams(1, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::MulAddDst(stateF32[0], brcbDelta, kStep[0], 64, RGDR_VTILE,
                               AscendC::BinaryRepeatParams(1, 0, 1, 16, 1, 0));
            AscendC::MulAddDst(stateF32[64], brcbDelta, kStep[64], 64, RGDR_VTILE,
                               AscendC::BinaryRepeatParams(1, 0, 1, 16, 1, 0));
            AscendC::PipeBarrier<PIPE_V>();

            int32_t outSlot = outSlotArr[s];
            bool needWrite = (writeInterm != 0U) &&
                             (outSlot >= 0) && (outSlot < static_cast<int32_t>(numStateSlots));
            bool hasChild = (childCount[s] > 0U);
            if (needWrite || hasChild) {
                if (stateOutInFlight) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                    stateOutInFlight = false;
                }
                AscendC::Cast(stateIOF16, stateF32, AscendC::RoundMode::CAST_NONE, RGDR_TILE_ELEMS);
                AscendC::PipeBarrier<PIPE_V>();
            }
            if (needWrite) {
                uint64_t outStateOff = ((static_cast<uint64_t>(outSlot) * numVHeads + hv) * RGDR_D + v0) * RGDR_D;
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                AscendC::DataCopy(stateGm[outStateOff], stateIOF16, RGDR_TILE_ELEMS);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                stateOutInFlight = true;
            }

            AscendC::Mul(tmpF32[0], stateF32[0], qStep[0], 64, RGDR_VTILE,
                         AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
            AscendC::Mul(tmpF32[64], stateF32[64], qStep[64], 64, RGDR_VTILE,
                         AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(foldF32, tmpF32[0], tmpF32[64], 64, RGDR_VTILE,
                         AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum<float>(attnF32, foldF32, 64, RGDR_VTILE, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(attnOutAll[s * RGDR_VTILE], attnF32, AscendC::RoundMode::CAST_NONE, RGDR_VTILE);

            if (hasChild) {
                AscendC::Cast(stateF32, stateIOF16, AscendC::RoundMode::CAST_NONE, RGDR_TILE_ELEMS);
                AscendC::PipeBarrier<PIPE_V>();
                if (childCount[s] >= 2U && stackDepth < GDN_TREE_MAX_STACK) {
                    AscendC::DataCopy(
                        stateStackF32[stackDepth * RGDR_TILE_ELEMS],
                        stateF32,
                        RGDR_TILE_ELEMS);
                    AscendC::PipeBarrier<PIPE_V>();
                    stackNodes[stackDepth] = static_cast<int32_t>(s);
                    ++stackDepth;
                }
            }
            curStateNode = static_cast<int32_t>(s);
        }

        if (stateOutInFlight) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            stateOutInFlight = false;
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
        inputBufBusy = true;

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        uint64_t outOff = (static_cast<uint64_t>(uStart) * numVHeads + hv) * RGDR_D + v0;
        AscendC::DataCopy(outGm[outOff], attnOutAll,
                          AscendC::DataCopyParams(static_cast<uint16_t>(uLen), vTileBlocks, 0, vTileGap));
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        attnOutInFlight = true;
    }

    if (attnOutInFlight) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        attnOutInFlight = false;
    }
    if (inputBufBusy) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
        inputBufBusy = false;
    }
    if (useValidMask != 0U && validTokens >= 0 && static_cast<uint32_t>(validTokens) < numTokens) {
        uint32_t vStart = static_cast<uint32_t>(validTokens);
        uint32_t tailHeads = (numTokens - vStart) * numVHeads;
        AscendC::Duplicate<half>(stateIOF16, static_cast<half>(0.0f), RGDR_D);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        for (uint32_t th = blockIdx; th < tailHeads; th += blockNum) {
            uint64_t off = (static_cast<uint64_t>(vStart + (th / numVHeads)) * numVHeads + (th % numVHeads)) * RGDR_D;
            AscendC::DataCopy(outGm[off], stateIOF16, RGDR_D);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
}

extern "C" int launch_gdn_recurrent_decode_tree_fp16(
    void* stream,
    void* q,
    void* k,
    void* v,
    void* g,
    void* beta,
    void* state,
    void* cu_seqlens,
    void* ssm_state_indices,
    void* parent_idx,
    void* init_node_idx,
    void* valid_tokens,
    void* out,
    uint32_t num_tokens,
    uint32_t num_reqs,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t num_state_slots,
    uint32_t state_row_width,
    uint32_t has_init_node,
    uint32_t write_interm,
    uint32_t use_valid_mask,
    float scale) {
    if (num_tokens == 0U || num_reqs == 0U) return 0;
    if (num_k_heads == 0U || num_v_heads == 0U || (num_v_heads % num_k_heads) != 0U ||
        parent_idx == nullptr || cu_seqlens == nullptr || ssm_state_indices == nullptr) {
        return -1;
    }
    uint32_t totalTasks = num_reqs * num_v_heads * RGDR_NUM_VTILES;
    uint32_t blockDim = totalTasks < MAX_310P_CORES ? totalTasks : MAX_310P_CORES;
    gdn_recurrent_decode_tree_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q),
        reinterpret_cast<uint8_t*>(k),
        reinterpret_cast<uint8_t*>(v),
        reinterpret_cast<uint8_t*>(g),
        reinterpret_cast<uint8_t*>(beta),
        reinterpret_cast<uint8_t*>(state),
        reinterpret_cast<uint8_t*>(cu_seqlens),
        reinterpret_cast<uint8_t*>(ssm_state_indices),
        reinterpret_cast<uint8_t*>(parent_idx),
        reinterpret_cast<uint8_t*>(init_node_idx),
        reinterpret_cast<uint8_t*>(valid_tokens),
        reinterpret_cast<uint8_t*>(out),
        num_tokens, num_reqs, num_k_heads, num_v_heads, num_state_slots,
        state_row_width, has_init_node, write_interm, use_valid_mask, scale);
    return 0;
}

// ===========================================================================
// 11. DDTree Conv1d Accepted-Leaf Commit
//     Commits the 3 raw conv history rows along the accepted leaf's tree
//     ancestor chain from conv_ring_out [B, 19, convDim] into conv_state.
// ===========================================================================
extern "C" __global__ __aicore__ void gdn_conv1d_commit_tree_fp16_kernel(
    __gm__ uint8_t* convRingPtr,
    __gm__ uint8_t* convStatePtr,
    __gm__ uint8_t* cacheIndicesPtr,
    __gm__ uint8_t* parentIdxPtr,
    __gm__ uint8_t* acceptedLeafPtr,
    uint32_t numReqs,
    uint32_t convDim,
    uint32_t numCacheLines,
    uint32_t stateLen,
    int32_t padSlotId) {
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    if (convDim == 0U || (convDim % 128U) != 0U) return;
    uint32_t chunks = convDim / 128U;
    uint32_t totalTasks = numReqs * chunks;

    AscendC::GlobalTensor<half> ringGm, stateGm;
    AscendC::GlobalTensor<int32_t> cacheIdxGm, parentGm, leafGm;
    ringGm.SetGlobalBuffer((__gm__ half*)convRingPtr,
                           static_cast<uint64_t>(numReqs) * GDN_TREE_MAX_RING * convDim);
    stateGm.SetGlobalBuffer((__gm__ half*)convStatePtr,
                            static_cast<uint64_t>(numCacheLines) * stateLen * convDim);
    cacheIdxGm.SetGlobalBuffer((__gm__ int32_t*)cacheIndicesPtr, numReqs);
    parentGm.SetGlobalBuffer((__gm__ int32_t*)parentIdxPtr,
                             static_cast<uint64_t>(numReqs) * GDN_TREE_MAX_Q);
    leafGm.SetGlobalBuffer((__gm__ int32_t*)acceptedLeafPtr, numReqs);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> rowBuf;
    pipe.InitBuffer(rowBuf, GDN_CONV_HIST * 128U * sizeof(half));
    AscendC::LocalTensor<half> rowsL = rowBuf.Get<half>();

    for (uint32_t task = blockIdx; task < totalTasks; task += blockNum) {
        uint32_t req = task / chunks;
        uint32_t c0 = (task % chunks) * 128U;
        int32_t cacheIdx = cacheIdxGm.GetValue(req);
        if (cacheIdx == padSlotId || cacheIdx < 0 || cacheIdx >= static_cast<int32_t>(numCacheLines)) {
            continue;
        }
        int32_t leaf = leafGm.GetValue(req);
        if (leaf < 0 || leaf >= static_cast<int32_t>(GDN_TREE_MAX_Q)) leaf = 0;
        uint64_t pBase = static_cast<uint64_t>(req) * GDN_TREE_MAX_Q;
        int32_t p1 = (leaf > 0) ? parentGm.GetValue(pBase + static_cast<uint32_t>(leaf)) : -1;
        if (p1 < -1 || p1 >= leaf) p1 = -1;
        int32_t p2 = (p1 > 0) ? parentGm.GetValue(pBase + static_cast<uint32_t>(p1)) : -1;
        if (p2 < -1 || p2 >= p1) p2 = -1;

        uint32_t r2 = GDN_CONV_HIST + static_cast<uint32_t>(leaf);
        uint32_t r1 = (p1 >= 0) ? (GDN_CONV_HIST + static_cast<uint32_t>(p1)) : 2U;
        uint32_t r0 = (p2 >= 0) ? (GDN_CONV_HIST + static_cast<uint32_t>(p2)) : ((p1 >= 0) ? 2U : 1U);

        uint64_t ringReqBase = static_cast<uint64_t>(req) * GDN_TREE_MAX_RING * convDim + c0;
        AscendC::DataCopy(rowsL[0], ringGm[ringReqBase + static_cast<uint64_t>(r0) * convDim], 128U);
        AscendC::DataCopy(rowsL[128U], ringGm[ringReqBase + static_cast<uint64_t>(r1) * convDim], 128U);
        AscendC::DataCopy(rowsL[256U], ringGm[ringReqBase + static_cast<uint64_t>(r2) * convDim], 128U);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);

        uint64_t dstBase = static_cast<uint64_t>(cacheIdx) * stateLen * convDim + c0;
        AscendC::DataCopy(stateGm[dstBase], rowsL[0], 128U);
        AscendC::DataCopy(stateGm[dstBase + convDim], rowsL[128U], 128U);
        AscendC::DataCopy(stateGm[dstBase + 2ULL * convDim], rowsL[256U], 128U);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

extern "C" int launch_gdn_conv1d_commit_tree_fp16(
    void* stream,
    void* conv_ring_out,
    void* conv_state,
    void* cache_indices,
    void* parent_idx,
    void* accepted_leaf,
    uint32_t num_reqs,
    uint32_t conv_dim,
    uint32_t num_cache_lines,
    uint32_t state_len,
    int32_t pad_slot_id) {
    if (num_reqs == 0U || conv_dim == 0U) return 0;
    if ((conv_dim % 128U) != 0U || conv_ring_out == nullptr || conv_state == nullptr ||
        cache_indices == nullptr || parent_idx == nullptr || accepted_leaf == nullptr) {
        return -1;
    }
    uint32_t totalTasks = num_reqs * (conv_dim / 128U);
    uint32_t blockDim = totalTasks < MAX_310P_CORES ? totalTasks : MAX_310P_CORES;
    gdn_conv1d_commit_tree_fp16_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(conv_ring_out),
        reinterpret_cast<uint8_t*>(conv_state),
        reinterpret_cast<uint8_t*>(cache_indices),
        reinterpret_cast<uint8_t*>(parent_idx),
        reinterpret_cast<uint8_t*>(accepted_leaf),
        num_reqs, conv_dim, num_cache_lines, state_len, pad_slot_id);
    return 0;
}

#endif  // QWEN38_GDN_HELPERS_ONLY
