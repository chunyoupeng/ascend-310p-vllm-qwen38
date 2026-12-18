// SPDX-License-Identifier: Apache-2.0
// dav-m200 B1 prefill only. Original MM helper, order and FP32 state.
// bash build_gdn_27b_310p.sh v11_ho.cpp /tmp/libv11_ho.so
#define QWEN38_GDN_HELPERS_ONLY
#include "gdn_27b_ascendc_310p.cpp"

namespace {
// 8 contiguous 16-column stripes ordered by [stripe, row, lane].
__aicore__ inline void Pack(AscendC::LocalTensor<half> dst,
                            AscendC::LocalTensor<half> src) {
    for (uint32_t nf = 0; nf < 8; ++nf) {
        AscendC::DataCopy(dst[nf * 1024], src[nf * 16], AscendC::DataCopyParams(64, 1, 7, 0));
    }
}

__aicore__ inline void MulRows(AscendC::LocalTensor<float> dst, AscendC::LocalTensor<float> x,
                               AscendC::LocalTensor<float> g, AscendC::LocalTensor<float> scratch) {
    AscendC::Brcb(scratch, g, 8, AscendC::BrcbRepeatParams(2, 16));
    AscendC::Brcb(scratch[8], g, 8, AscendC::BrcbRepeatParams(2, 16));
    AscendC::PipeBarrier<PIPE_V>();
    for (uint32_t nf = 0; nf < 8; ++nf) {
        AscendC::Mul(dst[nf * 1024], x[nf * 1024], scratch, 1024);
    }
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void Prefetch(
    AscendC::GlobalTensor<half>& qGm, AscendC::GlobalTensor<half>& kGm,
    AscendC::GlobalTensor<half>& wGm, AscendC::GlobalTensor<half>& uGm,
    AscendC::GlobalTensor<float>& gGm, AscendC::LocalTensor<half>& wq,
    AscendC::LocalTensor<half>& ku, AscendC::LocalTensor<float>& gUb,
    uint32_t hv, uint32_t numChunks, uint32_t c) {
    const uint32_t hk = hv / 3;
    uint64_t qkOff = (static_cast<uint64_t>(hk) * numChunks + c) * GDN_HO_CHUNK_ELEMS;
    uint64_t wuOff = (static_cast<uint64_t>(hv) * numChunks + c) * GDN_HO_CHUNK_ELEMS;
    uint64_t gOff = (static_cast<uint64_t>(hv) * numChunks + c) * GDN_HO_CHUNK;

    AscendC::DataCopy(gUb, gGm[gOff], GDN_HO_CHUNK);

    // DMA as one group. wq and ku are dead after U packing, freeing
    // their 64 KiB for vector scratch.
    AscendC::DataCopy(wq, wGm[wuOff], GDN_HO_CHUNK_ELEMS);
    AscendC::DataCopy(wq[GDN_HO_CHUNK_ELEMS], qGm[qkOff], GDN_HO_CHUNK_ELEMS);
    AscendC::DataCopy(ku, kGm[qkOff], GDN_HO_CHUNK_ELEMS);
    AscendC::DataCopy(ku[GDN_HO_CHUNK_ELEMS], uGm[wuOff], GDN_HO_CHUNK_ELEMS);
}
}  // namespace

extern "C" __global__ __aicore__ void gdn_v11_ho_fp16_kernel(
    __gm__ uint8_t* qPtr, __gm__ uint8_t* kPtr, __gm__ uint8_t* wPtr,
    __gm__ uint8_t* uPtr, __gm__ uint8_t* gPtr, __gm__ uint8_t* initStatePtr,
    __gm__ uint8_t* outPtr, __gm__ uint8_t* finalStatePtr,
    __gm__ uint8_t* ckptStatePtr, uint32_t rows, uint32_t numChunks,
    uint32_t ckptChunk, float scale) {
    constexpr uint32_t numVHeads = 12, numKHeads = 4;
    const uint32_t tPad = numChunks * 64;
    AscendC::GlobalTensor<half> qGm, kGm, wGm, uGm, outGm;
    AscendC::GlobalTensor<float> gGm, initF32Gm, finalStateGm, ckptStateGm;
    qGm.SetGlobalBuffer((__gm__ half*)qPtr, numKHeads * tPad * 128);
    kGm.SetGlobalBuffer((__gm__ half*)kPtr, numKHeads * tPad * 128);
    wGm.SetGlobalBuffer((__gm__ half*)wPtr, numVHeads * tPad * 128);
    uGm.SetGlobalBuffer((__gm__ half*)uPtr, numVHeads * tPad * 128);
    gGm.SetGlobalBuffer((__gm__ float*)gPtr, numVHeads * tPad);
    initF32Gm.SetGlobalBuffer((__gm__ float*)initStatePtr, numVHeads * GDN_HO_STATE_ELEMS);
    outGm.SetGlobalBuffer((__gm__ half*)outPtr, rows * numVHeads * 128);
    finalStateGm.SetGlobalBuffer((__gm__ float*)finalStatePtr, numVHeads * GDN_HO_STATE_ELEMS);
    if (ckptChunk != 0U && ckptStatePtr != nullptr) {
        ckptStateGm.SetGlobalBuffer((__gm__ float*)ckptStatePtr, numVHeads * GDN_HO_STATE_ELEMS);
    }

    // 241 KiB UB: 64 KiB each FP32 state & Cube result, 2 x 32 KiB
    // working buffers, 32 KiB half, 16 KiB mask and 1 KiB decay vectors.
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::CO2> ubStageBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubMaskBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubWorkBBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubWorkCBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubHalfABuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubVecBuf;

    AscendC::TBuf<AscendC::TPosition::A1> l1PoolBuf;
    AscendC::TBuf<AscendC::TPosition::A2> l0aBuf;
    AscendC::TBuf<AscendC::TPosition::B2> l0bBuf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0cBuf;

    pipe.InitBuffer(ubStageBuf, GDN_HO_STATE_ELEMS * sizeof(float));
    pipe.InitBuffer(ubMaskBuf, GDN_HO_ATTN_ELEMS * sizeof(float));
    pipe.InitBuffer(ubWorkBBuf, GDN_HO_CHUNK_ELEMS * sizeof(float));
    pipe.InitBuffer(ubWorkCBuf, GDN_HO_CHUNK_ELEMS * sizeof(float));
    AscendC::TBuf<AscendC::TPosition::VECCALC> stateBuf;
    pipe.InitBuffer(stateBuf, GDN_HO_STATE_ELEMS * sizeof(float));
    pipe.InitBuffer(ubHalfABuf, GDN_HO_STATE_ELEMS * sizeof(half));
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
    AscendC::LocalTensor<half> ubHalfB = ubHalfA[GDN_HO_CHUNK_ELEMS];
    AscendC::LocalTensor<float> ubVec = ubVecBuf.Get<float>();

    AscendC::LocalTensor<float> gUb = ubVec[0];
    AscendC::LocalTensor<float> expGUb = ubVec[64];
    AscendC::LocalTensor<float> expDecUb = ubVec[128];
    AscendC::LocalTensor<float> scUb = ubVec[192];

    AscendC::LocalTensor<half> l1HF16 = l1PoolBuf.GetWithOffset<half>(GDN_HO_STATE_ELEMS, GDN_L1_H_F16_OFF);
    AscendC::LocalTensor<half> l1W = l1PoolBuf.GetWithOffset<half>(GDN_HO_CHUNK_ELEMS, GDN_L1_W_OFF);
    AscendC::LocalTensor<half> l1Q = l1PoolBuf.GetWithOffset<half>(GDN_HO_CHUNK_ELEMS, GDN_L1_Q_OFF);
    AscendC::LocalTensor<half> l1K = l1PoolBuf.GetWithOffset<half>(GDN_HO_CHUNK_ELEMS, GDN_L1_K_OFF);
    AscendC::LocalTensor<half> l1VNew = l1PoolBuf.GetWithOffset<half>(GDN_HO_CHUNK_ELEMS, GDN_L1_VNEW_OFF);
    AscendC::LocalTensor<half> l1VUpd = l1PoolBuf.GetWithOffset<half>(GDN_HO_CHUNK_ELEMS, GDN_L1_VUPD_OFF);
    AscendC::LocalTensor<half> l1Attn = l1PoolBuf.GetWithOffset<half>(GDN_HO_ATTN_ELEMS, GDN_L1_ATTN_OFF);

    AscendC::LocalTensor<half> l0a = l0aBuf.Get<half>();
    AscendC::LocalTensor<half> l0b = l0bBuf.Get<half>();
    AscendC::LocalTensor<float> l0c = l0cBuf.Get<float>();

    auto ubState = stateBuf.Get<float>();
    auto wq = ubWorkBBuf.Get<half>();
    auto ku = ubWorkCBuf.Get<half>();
    AscendC::Duplicate<float>(ubMaskNz, 0.0f, GDN_HO_ATTN_ELEMS);
    AscendC::PipeBarrier<PIPE_V>();
    for (uint32_t nf = 0; nf < 4; ++nf) {
        for (uint32_t i = 0; i < 16; ++i) {
            AscendC::Duplicate<float>(ubMaskNz[nf * 1280 + i * 16], 1.0f, i + 1);
        }
        if (nf < 3) AscendC::Duplicate<float>(ubMaskNz[nf * 1280 + 256], 1.0f, (3 - nf) * 256);
    }
    AscendC::PipeBarrier<PIPE_V>();

    for (uint32_t hv = AscendC::GetBlockIdx(); hv < numVHeads; hv += 8) {
        const uint32_t stateBase = hv * GDN_HO_STATE_ELEMS;
        AscendC::DataCopy(ubStage, initF32Gm[stateBase], GDN_HO_STATE_ELEMS);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        for (uint32_t nf = 0; nf < 8; ++nf) {
            AscendC::DataCopy(ubState[nf * 2048], ubStage[nf * 16], AscendC::DataCopyParams(128, 2, 14, 0));
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubHalfA, ubState, AscendC::RoundMode::CAST_NONE, GDN_HO_STATE_ELEMS);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
        AscendC::DataCopy(l1HF16, ubHalfA, GDN_HO_STATE_ELEMS);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
        Prefetch(qGm, kGm, wGm, uGm, gGm, wq, ku, gUb, hv, numChunks, 0);
        for (uint32_t c = 0; c < numChunks; ++c) {
            const uint32_t srcStart = 64 * c;
            const uint32_t validLen = (rows - srcStart < 64U) ? (rows - srcStart) : 64U;
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID3);
            Pack(l1W, wq);
            Pack(l1Q, wq[GDN_HO_CHUNK_ELEMS]);
            Pack(l1K, ku);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID3);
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

            GdnHandMmadL1ToUbNz<false, false>(
                ubStage, l1W, l1HF16, l0a, l0b, l0c, GDN_HO_CHUNK, GDN_HO_DIM, GDN_HO_DIM);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            Pack(ubHalfB, ku[GDN_HO_CHUNK_ELEMS]);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(ubWorkB, ubHalfB, AscendC::RoundMode::CAST_NONE, GDN_HO_CHUNK_ELEMS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub(ubWorkB, ubWorkB, ubStage, GDN_HO_CHUNK_ELEMS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(ubHalfA, ubWorkB, AscendC::RoundMode::CAST_NONE, GDN_HO_CHUNK_ELEMS);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
            AscendC::DataCopy(l1VNew, ubHalfA, GDN_HO_CHUNK_ELEMS);

            MulRows(ubWorkB, ubWorkB, expDecUb, ubWorkC);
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
            MulRows(ubWorkB, ubStage, expGUb, ubWorkC);

            GdnHandMmadL1ToUbNz<false, true>(
                ubStage, l1Q, l1K, l0a, l0b, l0c, GDN_HO_CHUNK, GDN_HO_CHUNK, GDN_HO_DIM);

            {
                AscendC::LocalTensor<float> gColNz = ubWorkC[0];
                auto gRow = ubWorkC[GDN_HO_ATTN_ELEMS];
                AscendC::Brcb(gRow, gUb, 8, AscendC::BrcbRepeatParams(1, 8));
                AscendC::PipeBarrier<PIPE_V>();
                for (uint32_t nf = 0; nf < 4; ++nf) {
                    AscendC::Sub(gColNz[nf * 1024], gRow, gUb[nf * 16], 16, 64,
                                 AscendC::BinaryRepeatParams(1, 0, 1, 2, 1, 0));
                }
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
            // WQ, KU and g scratch are dead after the Add. Stage next
            // inputs concurrently with output writeback and FP32 state MM.
            if (c + 1 < numChunks) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
                Prefetch(qGm, kGm, wGm, uGm, gGm, wq, ku, gUb, hv, numChunks, c + 1);
            }
            AscendC::Muls(ubStage, ubStage, scale, GDN_HO_CHUNK_ELEMS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(ubHalfA, ubStage, AscendC::RoundMode::CAST_NONE, GDN_HO_CHUNK_ELEMS);
            AscendC::PipeBarrier<PIPE_V>();
            const AscendC::DataCopyParams pNz2Nd(static_cast<uint16_t>(validLen), 1, 0, 7);
            for (uint32_t nf = 0; nf < 8U; ++nf) {
                AscendC::DataCopy(ubHalfB[nf * 16U], ubHalfA[nf * 1024U], pNz2Nd);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
            const uint32_t outOff = (srcStart * numVHeads + hv) * GDN_HO_DIM;
            AscendC::DataCopy(outGm[outOff], ubHalfB,
                              AscendC::DataCopyParams(static_cast<uint16_t>(validLen), 8, 0, 88));
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);

            GdnHandMmadL1ToUbNz<true, false>(
                ubStage, l1K, l1VUpd, l0a, l0b, l0c, GDN_HO_DIM, GDN_HO_DIM, GDN_HO_CHUNK);

            // No FP32 spill from UB and no recombination of Mul/Add.
            AscendC::Muls(ubState, ubState, hDecayScale, GDN_HO_STATE_ELEMS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(ubState, ubState, ubStage, GDN_HO_STATE_ELEMS);
            AscendC::PipeBarrier<PIPE_V>();
            const bool saveCkpt = (ckptChunk != 0U) && ((c + 1U) == ckptChunk) && (ckptStatePtr != nullptr);
            if (saveCkpt) {
                for (uint32_t nf = 0; nf < 8; ++nf) {
                    AscendC::DataCopy(ubStage[nf * 16], ubState[nf * 2048], AscendC::DataCopyParams(128, 2, 0, 14));
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                AscendC::DataCopy(ckptStateGm[stateBase], ubStage, GDN_HO_STATE_ELEMS);
            }
            if (c + 1 < numChunks) {
                AscendC::Cast(ubHalfA, ubState, AscendC::RoundMode::CAST_NONE, GDN_HO_STATE_ELEMS);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                AscendC::DataCopy(l1HF16, ubHalfA, GDN_HO_STATE_ELEMS);
            }
            if (saveCkpt) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
        }
        for (uint32_t nf = 0; nf < 8; ++nf) {
            AscendC::DataCopy(ubStage[nf * 16], ubState[nf * 2048], AscendC::DataCopyParams(128, 2, 0, 14));
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
        AscendC::DataCopy(finalStateGm[stateBase], ubStage, GDN_HO_STATE_ELEMS);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
    }
}

extern "C" int launch_gdn_v11_ho_ckpt(
    void* stream, void* q, void* k, void* w, void* u, void* g, void* init,
    void* seq, void* map, void* out, void* last, void* ckptState,
    uint32_t rows, uint32_t nseq, uint32_t chunks, uint32_t ckptChunk,
    uint32_t kh, uint32_t vh, uint32_t hasInit, uint32_t fp32,
    uint32_t emit, float scale) {
    if (!q || !k || !w || !u || !g || !init || !out || !last || nseq != 1 ||
        !rows || rows > 4096 || chunks != (rows + 63U) / 64U ||
        ckptChunk > chunks || (ckptChunk != 0U && !ckptState) ||
        kh != 4 || vh != 12 || hasInit != 1 || fp32 != 1 || emit != 1) return -1;
    gdn_v11_ho_fp16_kernel<<<8, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(k),
        reinterpret_cast<uint8_t*>(w), reinterpret_cast<uint8_t*>(u),
        reinterpret_cast<uint8_t*>(g), reinterpret_cast<uint8_t*>(init),
        reinterpret_cast<uint8_t*>(out), reinterpret_cast<uint8_t*>(last),
        reinterpret_cast<uint8_t*>(ckptState), rows, chunks, ckptChunk, scale);
    return 0;
}

extern "C" int launch_gdn_v11_ho(
    void* stream, void* q, void* k, void* w, void* u, void* g, void* init,
    void* seq, void* map, void* out, void* last, uint32_t rows, uint32_t nseq,
    uint32_t chunks, uint32_t kh, uint32_t vh, uint32_t hasInit, uint32_t fp32,
    uint32_t emit, float scale) {
    return launch_gdn_v11_ho_ckpt(
        stream, q, k, w, u, g, init, seq, map, out, last, nullptr,
        rows, nseq, chunks, 0U, kh, vh, hasInit, fp32, emit, scale);
}
