// SPDX-License-Identifier: Apache-2.0
// Experimental, NOT a vLLM backend. dav-m200 / 310P3 only.
// One request, 8 verify tokens x 6 Q heads sharing one D=256 KV head.
// Two 64-token NZ pages per tile, assigned round-robin to eight cores.
// Keep m, sum(exp(x-m)) and unnormalized O in FP32 throughout. Only the
// Cube operands are FP16. The changed summation order is not bit-exact ATB.
#include "kernel_operator.h"

using namespace AscendC;
namespace {
constexpr uint32_t R = 48, D = 256, T = 128, PAGE = 64, SPLITS = 8;
constexpr uint32_t F = R * 16, SCORE = R * T, OUT = R * D, KV = T * D;
constexpr uint32_t STATS = 2 * R, PART = STATS + OUT, TABLE = 3200;
constexpr float NEG = -1.0e30f;

// Each NZ column fractal is [48,16]. Brcb repeats each scale eight times.
__aicore__ inline void Broadcast(LocalTensor<float> dst, LocalTensor<float> src) {
    Brcb(dst, src, 6, BrcbRepeatParams(2, 16));
    Brcb(dst[8], src, 6, BrcbRepeatParams(2, 16));
    PipeBarrier<PIPE_V>();
}

template<bool MAXIMUM>
__aicore__ inline void ReduceRows(LocalTensor<float> dst, LocalTensor<float> x,
                                  LocalTensor<float> tmp) {
    // Reduce eight 16-column NZ fractals, then each row's two FP32 blocks.
    if constexpr (MAXIMUM) {
        Max(tmp, x, x[4*F], 4*F); PipeBarrier<PIPE_V>();
        Max(tmp, tmp, tmp[2*F], 2*F); PipeBarrier<PIPE_V>();
        Max(tmp, tmp, tmp[F], F); PipeBarrier<PIPE_V>();
        Max(tmp[F], tmp, tmp[8], 8, R, BinaryRepeatParams(1, 1, 1, 1, 2, 2));
        PipeBarrier<PIPE_V>();
        BlockReduceMax<float>(dst, tmp[F], 6, 64, 1, 1, 8);
    } else {
        Add(tmp, x, x[4*F], 4*F); PipeBarrier<PIPE_V>();
        Add(tmp, tmp, tmp[2*F], 2*F); PipeBarrier<PIPE_V>();
        Add(tmp, tmp, tmp[F], F); PipeBarrier<PIPE_V>();
        Add(tmp[F], tmp, tmp[8], 8, R, BinaryRepeatParams(1, 1, 1, 1, 2, 2));
        PipeBarrier<PIPE_V>();
        BlockReduceSum<float>(dst, tmp[F], 6, 64, 1, 1, 8);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void Fetch(LocalTensor<half> dst, GlobalTensor<half> k,
                            GlobalTensor<half> v, GlobalTensor<half> zero,
                            LocalTensor<int32_t> table, uint32_t tile,
                            uint32_t length, uint32_t capacity) {
    // K packed as [16,128,16] directly from two NZ pages. V retains its
    // page-major ordering; L1 -> L0B transposes each 16x16 block for PV.
    for (uint32_t j = 0; j < 2; ++j) {
        uint32_t idx = tile * 2 + j;
        uint32_t valid = idx*PAGE < length ? length - idx*PAGE : 0;
        uint32_t page = valid ? static_cast<uint32_t>(table.GetValue(idx)) : capacity;
        if (page >= capacity) valid = 0; // never read page 0 as a fallback
        auto key = dst[j*PAGE*16], val = dst[KV+j*PAGE*D];
        if (valid >= PAGE) {
            DataCopy(key, k[page*PAGE*D], DataCopyParams(16, 64, 0, 64));
            DataCopy(val, v[page*PAGE*D], PAGE*D);
        } else {
            // Never DMA uninitialized tail values. Even exactly masked
            // probability zero cannot prevent NaN propagation through PV.
            if (valid > 0) {
                DataCopy(key, k[page*PAGE*D], DataCopyParams(16, valid, PAGE-valid, T-valid));
                DataCopy(val, v[page*PAGE*D], DataCopyParams(16, valid, PAGE-valid, PAGE-valid));
            }
            DataCopy(key[valid*16], zero, DataCopyParams(16, PAGE-valid, 0, PAGE+valid));
            DataCopy(val[valid*16], zero, DataCopyParams(16, PAGE-valid, 0, valid));
        }
    }
}

__aicore__ inline void Tail(LocalTensor<float> x, uint32_t remain) {
    // At most two tiles. Rows [6q:6q+6) admit the first remain-7+q keys.
    // Mask AFTER QK to overwrite stale slots outside the final partial page.
    for (uint32_t q = 0; q < 8; ++q) {
        uint32_t end = remain + q > 7 ? remain + q - 7 : 0;
        for (uint32_t f = end / 16; f < T / 16; ++f) {
            uint32_t skip = end > 16*f ? end - 16*f : 0;
            uint64_t mask[2] = {0xffffULL << skip & 0xffffULL, 0};
            Duplicate<float>(x[f*F + q*6*16], NEG, mask, 6, 1, 2);
        }
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void ToUB(LocalTensor<float> dst, LocalTensor<float> src, uint16_t blocks) {
    DataCopyEnhancedParams opt;
    opt.blockMode = BlockMode::BLOCK_MODE_MATRIX;
    DataCopy(dst, src, DataCopyParams(1, blocks, 0, 0), opt);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void TreeTail(LocalTensor<float> x, LocalTensor<int32_t> treeMask,
                                uint32_t tileStart, uint32_t prefixLen,
                                uint32_t length, uint32_t qOffset) {
    // Mask any key >= length and any tree key posK in [prefixLen, length) where
    // treeMask[qNode, posK - prefixLen] == 0. Prefix keys < prefixLen stay visible.
    for (uint32_t q = 0; q < 8; ++q) {
        const uint32_t qNode = qOffset + q;
        for (uint32_t f = 0; f < T / 16; ++f) {
            const uint32_t colBase = tileStart + f * 16;
            if (colBase + 16 <= prefixLen) continue;
            uint64_t kill = 0ULL;
            for (uint32_t c = 0; c < 16; ++c) {
                uint32_t posK = colBase + c;
                if (posK >= length) {
                    kill |= (1ULL << c);
                } else if (posK >= prefixLen) {
                    uint32_t kNode = posK - prefixLen;
                    if (treeMask.GetValue(qNode * 16U + kNode) == 0) {
                        kill |= (1ULL << c);
                    }
                }
            }
            if (kill != 0ULL) {
                uint64_t mask[2] = {kill, 0ULL};
                Duplicate<float>(x[f * F + q * 6 * 16], NEG, mask, 6, 1, 2);
            }
        }
    }
    PipeBarrier<PIPE_V>();
}
} // namespace

extern "C" __global__ __aicore__ void split_q8(
    __gm__ uint8_t* qPtr, __gm__ uint8_t* kPtr, __gm__ uint8_t* vPtr,
    __gm__ uint8_t* tablePtr, __gm__ uint8_t* lenPtr, __gm__ uint8_t* workPtr,
    __gm__ uint8_t* zeroPtr, uint32_t capacity, uint32_t tableWidth) {
    const uint32_t core = GetBlockIdx();
    GlobalTensor<half> q, k, v, zero;
    GlobalTensor<int32_t> bt, len;
    GlobalTensor<float> work;
    q.SetGlobalBuffer((__gm__ half*)qPtr, OUT);
    k.SetGlobalBuffer((__gm__ half*)kPtr, capacity * PAGE * D);
    v.SetGlobalBuffer((__gm__ half*)vPtr, capacity * PAGE * D);
    zero.SetGlobalBuffer((__gm__ half*)zeroPtr, PAGE*D);
    bt.SetGlobalBuffer((__gm__ int32_t*)tablePtr, tableWidth);
    len.SetGlobalBuffer((__gm__ int32_t*)lenPtr, 1);
    work.SetGlobalBuffer((__gm__ float*)workPtr + core*PART, PART);
    uint32_t length = len.GetValue(0);
    if (length < 8 || length > TABLE*PAGE || length > tableWidth*PAGE) length = 0;
    uint32_t tiles = (length+T-1)/T, pages = (length+PAGE-1)/PAGE;

    TPipe pipe;
    TBuf<TPosition::A1> qa1, pa1;
    TBuf<TPosition::B1> kv1;
    TBuf<TPosition::A2> ab;
    TBuf<TPosition::B2> bb;
    TBuf<TPosition::CO1> cb;
    TBuf<TPosition::CO2> ub;
    TBuf<TPosition::VECCALC> tmpBuf, halfBuf, btBuf;
    TBuf<TPosition::VECOUT> accBuf;
    pipe.InitBuffer(qa1, OUT*2);
    pipe.InitBuffer(pa1, SCORE*2);
    pipe.InitBuffer(kv1, 4*KV*2); // two pairs of pages per K/V ping-pong
    pipe.InitBuffer(ab, (OUT+SCORE)*2);
    pipe.InitBuffer(bb, KV*2);
    pipe.InitBuffer(cb, (OUT+SCORE)*4);
    pipe.InitBuffer(ub, (OUT+SCORE)*4);
    pipe.InitBuffer(tmpBuf, (4*F+3*R)*4);
    pipe.InitBuffer(halfBuf, SCORE*2);
    pipe.InitBuffer(btBuf, TABLE*4);
    pipe.InitBuffer(accBuf, PART*4);
    auto q1 = qa1.Get<half>(), p1 = pa1.Get<half>(), kv = kv1.Get<half>();
    auto a = ab.Get<half>(), b = bb.Get<half>(), p = halfBuf.Get<half>();
    auto c = cb.Get<float>(), logits = ub.Get<float>(), pv = logits[SCORE];
    auto tmp = tmpBuf.Get<float>(), newMax = tmp[4*F], alpha = newMax[R], sum = alpha[R];
    auto m = accBuf.Get<float>(), l = m[R], o = l[R];
    auto table = btBuf.Get<int32_t>();
    Duplicate<float>(m, NEG, R);
    Duplicate<float>(l, 0.0f, R+OUT);
    PipeBarrier<PIPE_V>();
    if (core >= tiles) {
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(work, m, PART);
        return;
    }
    uint32_t copied = ((pages+7)/8)*8;
    if (copied > tableWidth) copied = (pages/8)*8;
    if (copied) DataCopy(table, bt, copied);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    // Q stays in L0A across all pages; direct ND -> NZ via strided bursts.
    for (uint32_t f = 0; f < 16; ++f)
        DataCopy(q1[f*F], q[f*16], DataCopyParams(R, 1, 15, 0));
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    for (uint32_t i=copied; i<pages; ++i) table.SetValue(i, bt.GetValue(i));
    Fetch(kv, k, v, zero, table, core, length, capacity);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
    LoadData2DParams ldQ(0, 16, 3, 0, 0, false, 0);
    for (uint32_t i = 0; i < 3; ++i) LoadData(a[i*4096], q1[i*256], ldQ);
    LoadData2DParams ldK(0, 128, 1, 0, 0, false, 0);
    LoadData2DParams ldV(0, 16, 4, 0, 0, true, 0);
    LoadData2DParams ldP(0, 8, 3, 0, 0, false, 0);
    MmadParams mmQK, mmPV;
    mmQK.m=R; mmQK.n=T; mmQK.k=D; mmQK.cmatrixInitVal=true; mmQK.cmatrixSource=false;
    mmPV.m=R; mmPV.n=D; mmPV.k=T; mmPV.cmatrixInitVal=true; mmPV.cmatrixSource=false;
    uint32_t offset = 0;
    for (uint32_t tile = core; tile < tiles; tile += SPLITS) {
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        if (tile + SPLITS < tiles) {
            if (tile != core) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            Fetch(kv[2*KV-offset], k, v, zero, table, tile+SPLITS, length, capacity);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        }
        if (tile != core) WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        LoadData(b, kv[offset], ldK);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
        Mmad(c, a, b, mmQK);
        SetFlag<HardEvent::M_V>(EVENT_ID0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        // Stage V while the vector engine performs the stable online softmax.
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        for (uint32_t f = 0; f < 8; ++f)
            LoadData(b[f*4096], kv[offset+KV+(f/4)*PAGE*D+(f%4)*256], ldV);
        if (tile + 2*SPLITS < tiles) SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::M_V>(EVENT_ID0);
        ToUB(logits, c, SCORE/256);
        Muls(logits, logits, 0.0625f, SCORE);
        PipeBarrier<PIPE_V>();
        if (length - tile*T < T + 7) Tail(logits, length - tile*T);
        ReduceRows<true>(newMax, logits, tmp);
        Max(newMax, newMax, m, R); PipeBarrier<PIPE_V>();
        Sub(alpha, m, newMax, R); PipeBarrier<PIPE_V>();
        Exp(alpha, alpha, R);
        DataCopy(m, newMax, R);
        Broadcast(tmp, newMax);
        for (uint32_t f=0; f<8; ++f) Sub(logits[f*F], logits[f*F], tmp, F);
        PipeBarrier<PIPE_V>();
        Exp(logits, logits, SCORE); PipeBarrier<PIPE_V>();
        // Shared power-of-two scale for *both* PV and the FP32 row sum.
        // Otherwise exp(-17.40625) rounds to zero as a half Cube operand
        // but survives in the denominator. The maximum scaled weight is
        // 32768 (finite FP16); the scale cancels in the final FP32 ratio.
        Muls(logits, logits, 32768.0f, SCORE); PipeBarrier<PIPE_V>();
        Cast(p, logits, RoundMode::CAST_NONE, SCORE);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(p1, p, SCORE);
        SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID1);
        for (uint32_t i = 0; i < 3; ++i) LoadData(a[OUT+i*2048], p1[i*256], ldP);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
        Mmad(c[SCORE], a[OUT], b, mmPV);
        SetFlag<HardEvent::M_V>(EVENT_ID1);
        if (tile + SPLITS < tiles) SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
        ReduceRows<false>(sum, logits, tmp);
        Mul(l, l, alpha, R); PipeBarrier<PIPE_V>();
        Add(l, l, sum, R);
        Broadcast(tmp, alpha);
        for (uint32_t f=0; f<16; ++f) Mul(o[f*F], o[f*F], tmp, F);
        WaitFlag<HardEvent::M_V>(EVENT_ID1);
        ToUB(pv, c[SCORE], OUT/256);
        Add(o, o, pv, OUT); PipeBarrier<PIPE_V>();
        offset = 2*KV-offset;
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(work, m, PART);
}

// Each core owns 32 of 256 output columns. Merge in increasing core order
// after a stream-ordered kernel boundary, never via cross-core polling.
extern "C" __global__ __aicore__ void merge_q8(__gm__ uint8_t* workPtr, __gm__ uint8_t* outPtr) {
    uint32_t core = GetBlockIdx();
    GlobalTensor<float> work;
    GlobalTensor<half> out;
    work.SetGlobalBuffer((__gm__ float*)workPtr, SPLITS*PART);
    out.SetGlobalBuffer((__gm__ half*)outPtr, OUT);
    TPipe pipe;
    TBuf<TPosition::VECIN> inBuf;
    TBuf<TPosition::VECCALC> tmpBuf;
    TBuf<TPosition::VECOUT> outBuf;
    pipe.InitBuffer(inBuf, SPLITS*(STATS+2*F)*4);
    pipe.InitBuffer(tmpBuf, (3*F+3*R)*4);
    pipe.InitBuffer(outBuf, 2*F*2);
    auto stats = inBuf.Get<float>(), cols = stats[SPLITS*STATS];
    auto o = tmpBuf.Get<float>(), br = o[2*F], m = br[F], l = m[R], a = l[R];
    auto result = outBuf.Get<half>();
    DataCopy(stats, work, DataCopyParams(SPLITS, STATS/8, OUT/8, 0));
    DataCopy(cols, work[STATS+core*2*F], DataCopyParams(SPLITS, 2*F/8, (PART-2*F)/8, 0));
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Duplicate<float>(o, 0.0f, 2*F);
    Duplicate<float>(l, 0.0f, R);
    Duplicate<float>(m, NEG, R);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    PipeBarrier<PIPE_V>();
    for (uint32_t s=0; s<SPLITS; ++s) {
        Max(m, m, stats[s*STATS], R); PipeBarrier<PIPE_V>();
    }
    for (uint32_t s=0; s<SPLITS; ++s) {
        Sub(a, stats[s*STATS], m, R); PipeBarrier<PIPE_V>();
        Exp(a, a, R); PipeBarrier<PIPE_V>();
        Mul(stats[s*STATS+R], stats[s*STATS+R], a, R);
        Broadcast(br, a);
        Add(l, l, stats[s*STATS+R], R);
        auto x = cols[s*2*F];
        Mul(x, x, br, F); Mul(x[F], x[F], br, F); PipeBarrier<PIPE_V>();
        Add(o, o, x, 2*F); PipeBarrier<PIPE_V>();
    }
    // A nonempty row includes a weight of 32768. Empty dummy captures yield 0.
    Maxs(l, l, 1.0f, R); PipeBarrier<PIPE_V>();
    Reciprocal(a, l, R); PipeBarrier<PIPE_V>();
    // 310P reciprocal is approximate; one FP32 Newton refinement.
    Mul(l, l, a, R); PipeBarrier<PIPE_V>();
    Muls(l, l, -1.0f, R); PipeBarrier<PIPE_V>();
    Adds(l, l, 2.0f, R); PipeBarrier<PIPE_V>();
    Mul(a, a, l, R); PipeBarrier<PIPE_V>();
    Broadcast(br, a);
    Mul(o, o, br, F); Mul(o[F], o[F], br, F); PipeBarrier<PIPE_V>();
    Cast(result, o, RoundMode::CAST_NONE, 2*F);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(out[core*32], result, DataCopyParams(R, 1, 0, 15));
    DataCopy(out[core*32+16], result[F], DataCopyParams(R, 1, 0, 15));
}

extern "C" int launch_dense_v4_split_v2(void* stream, uint8_t* q, uint8_t* k, uint8_t* v,
                                    uint8_t* table, uint8_t* len, uint8_t* work,
                                    uint8_t* out, uint8_t* zero, uint32_t capacity,
                                    uint32_t tableWidth) {
    if (!q || !k || !v || !table || !len || !work || !out || !zero ||
        !capacity || capacity > 65536U || !tableWidth || tableWidth > 65536U) return -1;
    split_q8<<<SPLITS, nullptr, stream>>>(q, k, v, table, len, work, zero, capacity, tableWidth);
    merge_q8<<<SPLITS, nullptr, stream>>>(work, out);
    return 0;
}


// ===========================================================================
// Track D: Generalized Multi-Request (B=1,2,4) & Q=8,16 (M=8,16,32 + DDTree)
// ===========================================================================
namespace {
__aicore__ inline void TailMaskHalf(
    LocalTensor<float> x, uint32_t tileStart, uint32_t length,
    uint32_t queryLen, uint32_t qOffset, const uint16_t* treeBits) {
    const uint32_t treeStart = length >= queryLen ? (length - queryLen) : 0U;
    for (uint32_t q = 0; q < 8; ++q) {
        const uint32_t qGlobal = qOffset + q;
        const uint16_t allowBits = treeBits ? treeBits[qGlobal] : static_cast<uint16_t>((1ULL << (qGlobal + 1U)) - 1ULL);
        for (uint32_t f = 0; f < T / 16; ++f) {
            const uint32_t colBase = tileStart + 16U * f;
            if (colBase + 16U <= treeStart) continue;
            uint64_t badMask = 0ULL;
            for (uint32_t c = 0; c < 16U; ++c) {
                const uint32_t pos = colBase + c;
                bool masked = false;
                if (pos >= length) {
                    masked = true;
                } else if (pos >= treeStart) {
                    const uint32_t kNode = pos - treeStart;
                    masked = ((allowBits >> kNode) & 1U) == 0U;
                }
                if (masked) badMask |= (1ULL << c);
            }
            if (badMask != 0ULL) {
                uint64_t mask[2] = {badMask, 0ULL};
                Duplicate<float>(x[f * F + q * 6 * 16], NEG, mask, 6, 1, 2);
            }
        }
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void OnlineSoftmaxAndPvHalf(
    LocalTensor<float> m, LocalTensor<float> l, LocalTensor<float> o,
    LocalTensor<float> logits, LocalTensor<float> pv, LocalTensor<float> cScore,
    LocalTensor<float> cPv, LocalTensor<half> aPv, LocalTensor<half> bV,
    LocalTensor<half> p1, LocalTensor<half> pHalf, LocalTensor<float> tmp,
    LocalTensor<float> newMax, LocalTensor<float> alpha, LocalTensor<float> sum,
    uint32_t tileStart, uint32_t length, uint32_t queryLen, uint32_t qOffset,
    const uint16_t* treeBits, const LoadData2DParams& ldP, const MmadParams& mmPV) {
    ToUB(logits, cScore, SCORE / 256);
    Muls(logits, logits, 0.0625f, SCORE);
    PipeBarrier<PIPE_V>();
    if (tileStart + T > (length >= queryLen ? length - queryLen : 0U)) {
        TailMaskHalf(logits, tileStart, length, queryLen, qOffset, treeBits);
    }
    ReduceRows<true>(newMax, logits, tmp);
    Max(newMax, newMax, m, R); PipeBarrier<PIPE_V>();
    Sub(alpha, m, newMax, R); PipeBarrier<PIPE_V>();
    Exp(alpha, alpha, R);
    DataCopy(m, newMax, R);
    Broadcast(tmp, newMax);
    for (uint32_t f = 0; f < 8; ++f) Sub(logits[f * F], logits[f * F], tmp, F);
    PipeBarrier<PIPE_V>();
    Exp(logits, logits, SCORE); PipeBarrier<PIPE_V>();
    Muls(logits, logits, 32768.0f, SCORE); PipeBarrier<PIPE_V>();
    Cast(pHalf, logits, RoundMode::CAST_NONE, SCORE);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(p1, pHalf, SCORE);
    SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID1);
    for (uint32_t i = 0; i < 3; ++i) LoadData(aPv[i * 2048], p1[i * 256], ldP);
    SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
    WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
    Mmad(cPv, aPv, bV, mmPV);
    SetFlag<HardEvent::M_V>(EVENT_ID1);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
    ReduceRows<false>(sum, logits, tmp);
    Mul(l, l, alpha, R); PipeBarrier<PIPE_V>();
    Add(l, l, sum, R);
    Broadcast(tmp, alpha);
    for (uint32_t f = 0; f < 16; ++f) Mul(o[f * F], o[f * F], tmp, F);
    WaitFlag<HardEvent::M_V>(EVENT_ID1);
    ToUB(pv, cPv, OUT / 256);
    Add(o, o, pv, OUT); PipeBarrier<PIPE_V>();
}
} // namespace

extern "C" __global__ __aicore__ void split_batch_kernel(
    __gm__ uint8_t* qPtr, __gm__ uint8_t* kPtr, __gm__ uint8_t* vPtr,
    __gm__ uint8_t* tablePtr, __gm__ uint8_t* lenPtr, __gm__ uint8_t* workPtr,
    __gm__ uint8_t* zeroPtr, __gm__ uint8_t* treeMaskPtr,
    uint32_t capacity, uint32_t tableWidth, uint32_t numReqs, uint32_t queryLen) {
    const uint32_t core = GetBlockIdx();
    const uint32_t halves = queryLen / 8U;  // 1 for Q=8, 2 for Q=16
    const uint32_t totalHalfJobs = numReqs * halves;

    GlobalTensor<half> qGm, k, v, zero;
    GlobalTensor<int32_t> btGm, lenGm;
    GlobalTensor<float> workGm;
    GlobalTensor<uint16_t> treeGm;
    qGm.SetGlobalBuffer((__gm__ half*)qPtr, totalHalfJobs * OUT);
    k.SetGlobalBuffer((__gm__ half*)kPtr, static_cast<uint64_t>(capacity) * PAGE * D);
    v.SetGlobalBuffer((__gm__ half*)vPtr, static_cast<uint64_t>(capacity) * PAGE * D);
    zero.SetGlobalBuffer((__gm__ half*)zeroPtr, PAGE * D);
    btGm.SetGlobalBuffer((__gm__ int32_t*)tablePtr, numReqs * tableWidth);
    lenGm.SetGlobalBuffer((__gm__ int32_t*)lenPtr, numReqs);
    workGm.SetGlobalBuffer((__gm__ float*)workPtr, totalHalfJobs * SPLITS * PART);
    if (treeMaskPtr != nullptr) {
        treeGm.SetGlobalBuffer((__gm__ uint16_t*)treeMaskPtr, numReqs * 16U);
    }

    TPipe pipe;
    TBuf<TPosition::A1> qa1, pa1;
    TBuf<TPosition::B1> kv1;
    TBuf<TPosition::A2> ab;
    TBuf<TPosition::B2> bb;
    TBuf<TPosition::CO1> cb;
    TBuf<TPosition::CO2> ub;
    TBuf<TPosition::VECCALC> tmpBuf, halfBuf, btBuf;
    TBuf<TPosition::VECOUT> accBuf;

    pipe.InitBuffer(qa1, 2 * OUT * 2);     // holds up to 2 halves (Q=16 -> 48 KiB in L1)
    pipe.InitBuffer(pa1, SCORE * 2);
    pipe.InitBuffer(kv1, 4 * KV * 2);
    pipe.InitBuffer(ab, (OUT + SCORE) * 2); // 36 KiB <= 64 KiB L0A
    pipe.InitBuffer(bb, KV * 2);            // 64 KiB L0B
    pipe.InitBuffer(cb, (OUT + 2 * SCORE) * 4);
    pipe.InitBuffer(ub, (OUT + SCORE) * 4);
    pipe.InitBuffer(tmpBuf, (4 * F + 3 * R) * 4);
    pipe.InitBuffer(halfBuf, SCORE * 2);
    pipe.InitBuffer(btBuf, TABLE * 4);
    pipe.InitBuffer(accBuf, 2 * PART * 4);  // 96.75 KiB for Q=16; total UB = 205.8 KiB <= 256 KiB

    auto q1 = qa1.Get<half>(), p1 = pa1.Get<half>(), kv = kv1.Get<half>();
    auto a = ab.Get<half>(), b = bb.Get<half>(), p = halfBuf.Get<half>();
    auto c = cb.Get<float>(), logits = ub.Get<float>(), pv = logits[SCORE];
    auto tmp = tmpBuf.Get<float>(), newMax = tmp[4 * F], alpha = newMax[R], sum = alpha[R];
    auto accAll = accBuf.Get<float>();
    auto table = btBuf.Get<int32_t>();

    LoadData2DParams ldQ(0, 16, 3, 0, 0, false, 0);
    LoadData2DParams ldK(0, 128, 1, 0, 0, false, 0);
    LoadData2DParams ldV(0, 16, 4, 0, 0, true, 0);
    LoadData2DParams ldP(0, 8, 3, 0, 0, false, 0);
    MmadParams mmQK, mmPV;
    mmQK.m = R; mmQK.n = T; mmQK.k = D; mmQK.cmatrixInitVal = true; mmQK.cmatrixSource = false;
    mmPV.m = R; mmPV.n = D; mmPV.k = T; mmPV.cmatrixInitVal = true; mmPV.cmatrixSource = false;

    for (uint32_t req = 0; req < numReqs; ++req) {
        int32_t rawLen = lenGm.GetValue(req);
        uint32_t length = (rawLen >= static_cast<int32_t>(queryLen)) ? static_cast<uint32_t>(rawLen) : 0U;
        if (length > TABLE * PAGE || length > tableWidth * PAGE) length = 0U;
        const uint32_t tiles = (length + T - 1U) / T;
        const uint32_t pages = (length + PAGE - 1U) / PAGE;

        for (uint32_t h = 0; h < halves; ++h) {
            auto mH = accAll[h * PART];
            Duplicate<float>(mH, NEG, R);
            Duplicate<float>(mH[R], 0.0f, R + OUT);
        }
        PipeBarrier<PIPE_V>();

        if (core >= tiles) {
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            for (uint32_t h = 0; h < halves; ++h) {
                uint64_t wOff = static_cast<uint64_t>((req * halves + h) * SPLITS + core) * PART;
                DataCopy(workGm[wOff], accAll[h * PART], PART);
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            continue;
        }

        uint16_t localTree[16];
        const uint16_t* treePtr = nullptr;
        if (treeMaskPtr != nullptr) {
            for (uint32_t i = 0; i < 16U; ++i) localTree[i] = treeGm.GetValue(req * 16U + i);
            treePtr = localTree;
        }

        const uint64_t btBase = static_cast<uint64_t>(req) * tableWidth;
        uint32_t copied = ((pages + 7U) / 8U) * 8U;
        if (copied > tableWidth) copied = (pages / 8U) * 8U;
        if (copied) DataCopy(table, btGm[btBase], copied);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);

        for (uint32_t h = 0; h < halves; ++h) {
            const uint64_t qBase = static_cast<uint64_t>(req * halves + h) * OUT;
            for (uint32_t f = 0; f < 16; ++f) {
                DataCopy(q1[h * OUT + f * F], qGm[qBase + f * 16], DataCopyParams(R, 1, 15, 0));
            }
        }
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        for (uint32_t i = copied; i < pages; ++i) table.SetValue(i, btGm.GetValue(btBase + i));

        Fetch(kv, k, v, zero, table, core, length, capacity);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
        if (halves == 1U) {
            for (uint32_t i = 0; i < 3; ++i) LoadData(a[i * 4096], q1[i * 256], ldQ);
        }

        uint32_t offset = 0;
        for (uint32_t tile = core; tile < tiles; tile += SPLITS) {
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            if (tile + SPLITS < tiles) {
                if (tile != core) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                Fetch(kv[2 * KV - offset], k, v, zero, table, tile + SPLITS, length, capacity);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            }
            LoadData(b, kv[offset], ldK);
            for (uint32_t h = 0; h < halves; ++h) {
                if (halves > 1U) {
                    for (uint32_t i = 0; i < 3; ++i) LoadData(a[i * 4096], q1[h * OUT + i * 256], ldQ);
                }
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                Mmad(c[h * SCORE], a, b, mmQK);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            }
            SetFlag<HardEvent::M_V>(EVENT_ID0);
            for (uint32_t f = 0; f < 8; ++f) {
                LoadData(b[f * 4096], kv[offset + KV + (f / 4) * PAGE * D + (f % 4) * 256], ldV);
            }
            if (tile + 2 * SPLITS < tiles) SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::M_V>(EVENT_ID0);

            for (uint32_t h = 0; h < halves; ++h) {
                auto mH = accAll[h * PART];
                OnlineSoftmaxAndPvHalf(
                    mH, mH[R], mH[2 * R], logits, pv, c[h * SCORE], c[2 * SCORE],
                    a[OUT], b, p1, p, tmp, newMax, alpha, sum,
                    tile * T, length, queryLen, h * 8U, treePtr, ldP, mmPV);
            }
            offset = 2 * KV - offset;
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        for (uint32_t h = 0; h < halves; ++h) {
            uint64_t wOff = static_cast<uint64_t>((req * halves + h) * SPLITS + core) * PART;
            DataCopy(workGm[wOff], accAll[h * PART], PART);
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" __global__ __aicore__ void merge_batch_kernel(
    __gm__ uint8_t* workPtr, __gm__ uint8_t* outPtr, uint32_t totalHalfJobs) {
    const uint32_t core = GetBlockIdx();
    GlobalTensor<float> workGm;
    GlobalTensor<half> outGm;
    workGm.SetGlobalBuffer((__gm__ float*)workPtr, static_cast<uint64_t>(totalHalfJobs) * SPLITS * PART);
    outGm.SetGlobalBuffer((__gm__ half*)outPtr, static_cast<uint64_t>(totalHalfJobs) * OUT);

    TPipe pipe;
    TBuf<TPosition::VECIN> inBuf;
    TBuf<TPosition::VECCALC> tmpBuf;
    TBuf<TPosition::VECOUT> outBuf;
    pipe.InitBuffer(inBuf, SPLITS * (STATS + 2 * F) * 4);
    pipe.InitBuffer(tmpBuf, (3 * F + 3 * R) * 4);
    pipe.InitBuffer(outBuf, 2 * F * 2);
    auto stats = inBuf.Get<float>(), cols = stats[SPLITS * STATS];
    auto o = tmpBuf.Get<float>(), br = o[2 * F], m = br[F], l = m[R], a = l[R];
    auto result = outBuf.Get<half>();

    for (uint32_t job = 0; job < totalHalfJobs; ++job) {
        const uint64_t wBase = static_cast<uint64_t>(job) * SPLITS * PART;
        const uint64_t oBase = static_cast<uint64_t>(job) * OUT;
        DataCopy(stats, workGm[wBase], DataCopyParams(SPLITS, STATS / 8, OUT / 8, 0));
        DataCopy(cols, workGm[wBase + STATS + core * 2 * F], DataCopyParams(SPLITS, 2 * F / 8, (PART - 2 * F) / 8, 0));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Duplicate<float>(o, 0.0f, 2 * F);
        Duplicate<float>(l, 0.0f, R);
        Duplicate<float>(m, NEG, R);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        PipeBarrier<PIPE_V>();
        for (uint32_t s = 0; s < SPLITS; ++s) {
            Max(m, m, stats[s * STATS], R); PipeBarrier<PIPE_V>();
        }
        for (uint32_t s = 0; s < SPLITS; ++s) {
            Sub(a, stats[s * STATS], m, R); PipeBarrier<PIPE_V>();
            Exp(a, a, R); PipeBarrier<PIPE_V>();
            Mul(stats[s * STATS + R], stats[s * STATS + R], a, R);
            Broadcast(br, a);
            Add(l, l, stats[s * STATS + R], R);
            auto x = cols[s * 2 * F];
            Mul(x, x, br, F); Mul(x[F], x[F], br, F); PipeBarrier<PIPE_V>();
            Add(o, o, x, 2 * F); PipeBarrier<PIPE_V>();
        }
        Maxs(l, l, 1.0f, R); PipeBarrier<PIPE_V>();
        Reciprocal(a, l, R); PipeBarrier<PIPE_V>();
        Mul(l, l, a, R); PipeBarrier<PIPE_V>();
        Muls(l, l, -1.0f, R); PipeBarrier<PIPE_V>();
        Adds(l, l, 2.0f, R); PipeBarrier<PIPE_V>();
        Mul(a, a, l, R); PipeBarrier<PIPE_V>();
        Broadcast(br, a);
        Mul(o, o, br, F); Mul(o[F], o[F], br, F); PipeBarrier<PIPE_V>();
        Cast(result, o, RoundMode::CAST_NONE, 2 * F);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(outGm[oBase + core * 32], result, DataCopyParams(R, 1, 0, 15));
        DataCopy(outGm[oBase + core * 32 + 16], result[F], DataCopyParams(R, 1, 0, 15));
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }
}

extern "C" int launch_dense_v4_split_batch(
    void* stream, uint8_t* q, uint8_t* k, uint8_t* v,
    uint8_t* table, uint8_t* len, uint8_t* work,
    uint8_t* out, uint8_t* zero, uint8_t* treeMask,
    uint32_t capacity, uint32_t tableWidth, uint32_t numReqs, uint32_t queryLen) {
    if (!q || !k || !v || !table || !len || !work || !out || !zero ||
        !capacity || capacity > 65536U || !tableWidth || tableWidth > 65536U) return -1;
    if (!(queryLen == 8U || queryLen == 16U)) return -1;
    if (!numReqs || numReqs > 4U || (numReqs * queryLen) > 32U) return -1;
    if (numReqs == 1U && queryLen == 8U && treeMask == nullptr) {
        split_q8<<<SPLITS, nullptr, stream>>>(q, k, v, table, len, work, zero, capacity, tableWidth);
        merge_q8<<<SPLITS, nullptr, stream>>>(work, out);
        return 0;
    }
    const uint32_t totalHalfJobs = numReqs * (queryLen / 8U);
    split_batch_kernel<<<SPLITS, nullptr, stream>>>(
        q, k, v, table, len, work, zero, treeMask, capacity, tableWidth, numReqs, queryLen);
    merge_batch_kernel<<<SPLITS, nullptr, stream>>>(work, out, totalHalfJobs);
    return 0;
}


// ===========================================================================
// Track D: Lossless Quest Page-Envelope [K_min, K_max] 1D Top-Page Selection
// ===========================================================================
namespace {
constexpr uint32_t QUEST_ENV_ELEMS = 2 * D;  // [K_min(256), K_max(256)] half = 1 KiB/page
constexpr uint32_t QUEST_PROP_STRIDE = 8;
constexpr float QUEST_PIN_SCORE = 1.0e20f;

__aicore__ inline void UpdateOneQuestPage(
    GlobalTensor<half>& kGm, GlobalTensor<half>& mmGm,
    LocalTensor<half>& kHalf, LocalTensor<float>& kF32,
    LocalTensor<float>& minMaxF32, LocalTensor<half>& outHalf,
    uint32_t physPage, uint32_t valid) {
    if (valid == 0U) return;
    if (valid > PAGE) valid = PAGE;
    // Only DMA valid tokens from NZ64 key_cache [16, 64, 16] so unallocated tail NaNs are never read.
    DataCopy(kHalf, kGm[static_cast<uint64_t>(physPage) * PAGE * D],
             DataCopyParams(16, static_cast<uint16_t>(valid), static_cast<uint16_t>(PAGE - valid), 0));
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    const uint32_t totalElems = 16U * valid * 16U;
    Cast(kF32, kHalf, RoundMode::CAST_NONE, totalElems);
    PipeBarrier<PIPE_V>();

    auto kMin = minMaxF32;
    auto kMax = minMaxF32[D];
    for (uint32_t f = 0; f < 16U; ++f) {
        const uint32_t base = f * valid * 16U;
        DataCopy(kMin[f * 16U], kF32[base], 16U);
        DataCopy(kMax[f * 16U], kF32[base], 16U);
        PipeBarrier<PIPE_V>();
        for (uint32_t t = 1U; t < valid; ++t) {
            Min(kMin[f * 16U], kMin[f * 16U], kF32[base + t * 16U], 16U);
            Max(kMax[f * 16U], kMax[f * 16U], kF32[base + t * 16U], 16U);
            PipeBarrier<PIPE_V>();
        }
    }
    Cast(outHalf, minMaxF32, RoundMode::CAST_NONE, QUEST_ENV_ELEMS);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(mmGm[static_cast<uint64_t>(physPage) * QUEST_ENV_ELEMS], outHalf, QUEST_ENV_ELEMS);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
}

__aicore__ inline void Sort512QuestProposals(
    LocalTensor<float>& propDst, LocalTensor<float>& propScratch,
    LocalTensor<float>& scores512, LocalTensor<float>& idxF32) {
    ProposalConcat(propScratch, scores512, 32, 4);
    ProposalConcat(propScratch, idxF32, 32, 5);
    PipeBarrier<PIPE_V>();
    RpSort16(propDst, propScratch, 32);
    PipeBarrier<PIPE_V>();
    {
        MrgSortSrcList<float> sList(
            propDst[0], propDst[16 * QUEST_PROP_STRIDE],
            propDst[32 * QUEST_PROP_STRIDE], propDst[48 * QUEST_PROP_STRIDE]);
        uint16_t lens[4] = {16, 16, 16, 16};
        MrgSort4(propScratch, sList, MrgSort4Info(lens, false, 0b1111, 8));
        PipeBarrier<PIPE_V>();
    }
    {
        MrgSortSrcList<float> sList(
            propScratch[0], propScratch[64 * QUEST_PROP_STRIDE],
            propScratch[128 * QUEST_PROP_STRIDE], propScratch[192 * QUEST_PROP_STRIDE]);
        uint16_t lens[4] = {64, 64, 64, 64};
        MrgSort4(propDst, sList, MrgSort4Info(lens, false, 0b1111, 2));
        PipeBarrier<PIPE_V>();
    }
    {
        MrgSortSrcList<float> sList(
            propDst[0], propDst[256 * QUEST_PROP_STRIDE], propDst[0], propDst[0]);
        uint16_t lens[4] = {256, 256, 0, 0};
        MrgSort4(propScratch, sList, MrgSort4Info(lens, false, 0b0011, 1));
        PipeBarrier<PIPE_V>();
    }
    DataCopy(propDst, propScratch, 512 * QUEST_PROP_STRIDE);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void MergeTop512QuestProposals(
    LocalTensor<float>& accTop, LocalTensor<float>& cand512, LocalTensor<float>& mergeTmp) {
    MrgSortSrcList<float> sList(accTop[0], cand512[0], accTop[0], accTop[0]);
    uint16_t lens[4] = {512, 512, 0, 0};
    MrgSort4(mergeTmp, sList, MrgSort4Info(lens, false, 0b0011, 1));
    PipeBarrier<PIPE_V>();
    DataCopy(accTop, mergeTmp, 512 * QUEST_PROP_STRIDE);
    PipeBarrier<PIPE_V>();
}
} // namespace

extern "C" __global__ __aicore__ void quest_update_slots_kernel(
    __gm__ uint8_t* kPtr, __gm__ uint8_t* slotPtr, __gm__ uint8_t* mmPtr,
    uint32_t numSlots, uint32_t capacity, uint32_t slotIsInt64) {
    const uint32_t core = GetBlockIdx();
    GlobalTensor<half> kGm, mmGm;
    GlobalTensor<int32_t> slot32;
    GlobalTensor<int64_t> slot64;
    kGm.SetGlobalBuffer((__gm__ half*)kPtr, static_cast<uint64_t>(capacity) * PAGE * D);
    mmGm.SetGlobalBuffer((__gm__ half*)mmPtr, static_cast<uint64_t>(capacity) * QUEST_ENV_ELEMS);
    if (slotIsInt64) slot64.SetGlobalBuffer((__gm__ int64_t*)slotPtr, numSlots);
    else slot32.SetGlobalBuffer((__gm__ int32_t*)slotPtr, numSlots);

    TPipe pipe;
    TBuf<TPosition::VECIN> kHalfBuf;
    TBuf<TPosition::VECCALC> kF32Buf, mmF32Buf;
    TBuf<TPosition::VECOUT> outHalfBuf;
    pipe.InitBuffer(kHalfBuf, PAGE * D * 2);
    pipe.InitBuffer(kF32Buf, PAGE * D * 4);
    pipe.InitBuffer(mmF32Buf, QUEST_ENV_ELEMS * 4);
    pipe.InitBuffer(outHalfBuf, QUEST_ENV_ELEMS * 2);
    auto kHalf = kHalfBuf.Get<half>(), outHalf = outHalfBuf.Get<half>();
    auto kF32 = kF32Buf.Get<float>(), mmF32 = mmF32Buf.Get<float>();

    // Deduplicate physical pages belonging to this core (physPage % SPLITS == core).
    uint32_t pagesSeen[128];
    uint32_t maxOffSeen[128];
    uint32_t countSeen = 0;
    for (uint32_t i = 0; i < numSlots; ++i) {
        int64_t s = slotIsInt64 ? slot64.GetValue(i) : static_cast<int64_t>(slot32.GetValue(i));
        if (s < 0) continue;
        uint32_t physPage = static_cast<uint32_t>(s / static_cast<int64_t>(PAGE));
        uint32_t off = static_cast<uint32_t>(s % static_cast<int64_t>(PAGE)) + 1U;
        if (physPage >= capacity || (physPage % SPLITS) != core) continue;
        uint32_t found = countSeen;
        for (uint32_t j = 0; j < countSeen; ++j) {
            if (pagesSeen[j] == physPage) { found = j; break; }
        }
        if (found < countSeen) {
            if (off > maxOffSeen[found]) maxOffSeen[found] = off;
        } else if (countSeen < 128U) {
            pagesSeen[countSeen] = physPage;
            maxOffSeen[countSeen] = off;
            ++countSeen;
        } else {
            UpdateOneQuestPage(kGm, mmGm, kHalf, kF32, mmF32, outHalf, physPage, PAGE);
        }
    }
    for (uint32_t j = 0; j < countSeen; ++j) {
        UpdateOneQuestPage(kGm, mmGm, kHalf, kF32, mmF32, outHalf, pagesSeen[j], maxOffSeen[j]);
    }
}

extern "C" __global__ __aicore__ void quest_update_decode_kernel(
    __gm__ uint8_t* kPtr, __gm__ uint8_t* tablePtr, __gm__ uint8_t* lenPtr, __gm__ uint8_t* mmPtr,
    uint32_t capacity, uint32_t tableWidth, uint32_t numReqs, uint32_t queryLen) {
    const uint32_t core = GetBlockIdx();
    GlobalTensor<half> kGm, mmGm;
    GlobalTensor<int32_t> btGm, lenGm;
    kGm.SetGlobalBuffer((__gm__ half*)kPtr, static_cast<uint64_t>(capacity) * PAGE * D);
    mmGm.SetGlobalBuffer((__gm__ half*)mmPtr, static_cast<uint64_t>(capacity) * QUEST_ENV_ELEMS);
    btGm.SetGlobalBuffer((__gm__ int32_t*)tablePtr, numReqs * tableWidth);
    lenGm.SetGlobalBuffer((__gm__ int32_t*)lenPtr, numReqs);

    TPipe pipe;
    TBuf<TPosition::VECIN> kHalfBuf;
    TBuf<TPosition::VECCALC> kF32Buf, mmF32Buf;
    TBuf<TPosition::VECOUT> outHalfBuf;
    pipe.InitBuffer(kHalfBuf, PAGE * D * 2);
    pipe.InitBuffer(kF32Buf, PAGE * D * 4);
    pipe.InitBuffer(mmF32Buf, QUEST_ENV_ELEMS * 4);
    pipe.InitBuffer(outHalfBuf, QUEST_ENV_ELEMS * 2);
    auto kHalf = kHalfBuf.Get<half>(), outHalf = outHalfBuf.Get<half>();
    auto kF32 = kF32Buf.Get<float>(), mmF32 = mmF32Buf.Get<float>();

    // Partition by (phys % SPLITS == core) and deduplicate so even aliased dummy-warmup pages
    // have a single unique writer core and are updated at most once.
    uint32_t pagesSeen[8];
    uint32_t maxValidSeen[8];
    uint32_t countSeen = 0;
    for (uint32_t task = 0; task < numReqs * 2U; ++task) {
        const uint32_t req = task / 2U;
        const uint32_t which = task % 2U;
        const int32_t rawLen = lenGm.GetValue(req);
        if (rawLen < static_cast<int32_t>(queryLen)) continue;
        const uint32_t length = static_cast<uint32_t>(rawLen);
        if (length > TABLE * PAGE || length > tableWidth * PAGE) continue;
        const uint32_t pages = (length + PAGE - 1U) / PAGE;
        const uint32_t firstTouched = (length - queryLen) / PAGE;
        const uint32_t logPage = (which == 0U) ? (pages - 1U) : firstTouched;
        if (which == 1U && firstTouched == pages - 1U) continue;
        const int32_t phys = btGm.GetValue(static_cast<uint64_t>(req) * tableWidth + logPage);
        if (phys < 0 || static_cast<uint32_t>(phys) >= capacity) continue;
        const uint32_t p = static_cast<uint32_t>(phys);
        if ((p % SPLITS) != core) continue;
        const uint32_t valid = (logPage + 1U < pages) ? PAGE : (length - logPage * PAGE);
        uint32_t found = countSeen;
        for (uint32_t j = 0; j < countSeen; ++j) {
            if (pagesSeen[j] == p) { found = j; break; }
        }
        if (found < countSeen) {
            if (valid > maxValidSeen[found]) maxValidSeen[found] = valid;
        } else if (countSeen < 8U) {
            pagesSeen[countSeen] = p;
            maxValidSeen[countSeen] = valid;
            ++countSeen;
        }
    }
    for (uint32_t j = 0; j < countSeen; ++j) {
        UpdateOneQuestPage(kGm, mmGm, kHalf, kF32, mmF32, outHalf, pagesSeen[j], maxValidSeen[j]);
    }
}


extern "C" __global__ __aicore__ void quest_score_pages_kernel(
    __gm__ uint8_t* qPtr, __gm__ uint8_t* mmPtr, __gm__ uint8_t* tablePtr,
    __gm__ uint8_t* lenPtr, __gm__ uint8_t* scoreWsPtr,
    uint32_t capacity, uint32_t tableWidth, uint32_t numReqs, uint32_t queryLen,
    uint32_t budgetPages, uint32_t sinkPages, uint32_t localPages) {
    const uint32_t core = GetBlockIdx();
    const uint32_t qRowsPerReq = (queryLen / 8U) * R;  // 48 for Q=8, 96 for Q=16
    GlobalTensor<half> qGm, mmGm;
    GlobalTensor<int32_t> btGm, lenGm;
    GlobalTensor<float> scoreGm;
    qGm.SetGlobalBuffer((__gm__ half*)qPtr, static_cast<uint64_t>(numReqs) * qRowsPerReq * D);
    mmGm.SetGlobalBuffer((__gm__ half*)mmPtr, static_cast<uint64_t>(capacity) * QUEST_ENV_ELEMS);
    btGm.SetGlobalBuffer((__gm__ int32_t*)tablePtr, numReqs * tableWidth);
    lenGm.SetGlobalBuffer((__gm__ int32_t*)lenPtr, numReqs);
    scoreGm.SetGlobalBuffer((__gm__ float*)scoreWsPtr, numReqs * TABLE);

    TPipe pipe;
    TBuf<TPosition::VECIN> inHalfBuf;
    TBuf<TPosition::VECCALC> qEnvBuf, tmpF32Buf, mmF32Buf;
    TBuf<TPosition::VECOUT> outScoreBuf;
    pipe.InitBuffer(inHalfBuf, 16 * QUEST_ENV_ELEMS * 2);  // 16 KiB (reused for Q load & 16-page mm load)
    pipe.InitBuffer(qEnvBuf, QUEST_ENV_ELEMS * 4);         // [Q_neg(256), Q_pos(256)] 2 KiB
    pipe.InitBuffer(tmpF32Buf, D * 4);                     // 1 KiB
    pipe.InitBuffer(mmF32Buf, 16 * QUEST_ENV_ELEMS * 4);   // 32 KiB
    pipe.InitBuffer(outScoreBuf, 16 * 4);                  // 64 B (exact 1 cache line per core!)

    auto inHalf = inHalfBuf.Get<half>();
    auto qEnv = qEnvBuf.Get<float>(), qNeg = qEnv, qPos = qEnv[D];
    auto rowF32 = tmpF32Buf.Get<float>(), mmF32 = mmF32Buf.Get<float>();
    auto outScores = outScoreBuf.Get<float>();

    for (uint32_t req = 0; req < numReqs; ++req) {
        const int32_t rawLen = lenGm.GetValue(req);
        if (rawLen < static_cast<int32_t>(queryLen)) continue;
        const uint32_t length = static_cast<uint32_t>(rawLen);
        if (length > TABLE * PAGE || length > tableWidth * PAGE) continue;
        const uint32_t pages = (length + PAGE - 1U) / PAGE;
        if (pages <= budgetPages) continue;

        const uint32_t tailFixed = (pages & 1U) ? 3U : 2U;
        const uint32_t candPages = pages - tailFixed;
        const uint32_t localExtra = localPages > tailFixed ? (localPages - tailFixed) : 0U;
        const uint32_t localStart = candPages > localExtra ? (candPages - localExtra) : 0U;

        // Build [Q_neg(256), Q_pos(256)] once per request.
        Duplicate<float>(qEnv, 0.0f, QUEST_ENV_ELEMS);
        PipeBarrier<PIPE_V>();
        const uint64_t qReqBase = static_cast<uint64_t>(req) * qRowsPerReq * D;
        for (uint32_t r = 0; r < qRowsPerReq; ++r) {
            DataCopy(inHalf, qGm[qReqBase + static_cast<uint64_t>(r) * D], D);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Cast(rowF32, inHalf, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            Mins(mmF32, rowF32, 0.0f, D);
            Maxs(mmF32[D], rowF32, 0.0f, D);
            PipeBarrier<PIPE_V>();
            Add(qNeg, qNeg, mmF32, D);
            Add(qPos, qPos, mmF32[D], D);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }

        const uint32_t numChunks16 = (candPages + 15U) / 16U;
        const uint64_t btBase = static_cast<uint64_t>(req) * tableWidth;
        for (uint32_t c16 = core; c16 < numChunks16; c16 += SPLITS) {
            const uint32_t pageBase = c16 * 16U;
            Duplicate<half>(inHalf, static_cast<half>(0.0f), 16 * QUEST_ENV_ELEMS);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

            for (uint32_t j = 0; j < 16U; ++j) {
                const uint32_t lp = pageBase + j;
                if (lp >= candPages) break;
                const int32_t phys = btGm.GetValue(btBase + lp);
                if (phys >= 0 && static_cast<uint32_t>(phys) < capacity) {
                    DataCopy(inHalf[j * QUEST_ENV_ELEMS],
                             mmGm[static_cast<uint64_t>(phys) * QUEST_ENV_ELEMS], QUEST_ENV_ELEMS);
                }
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            Cast(mmF32, inHalf, RoundMode::CAST_NONE, 16 * QUEST_ENV_ELEMS);
            PipeBarrier<PIPE_V>();
            for (uint32_t seg = 0; seg < 8U; ++seg) {
                Mul(mmF32[seg * 64], mmF32[seg * 64], qEnv[seg * 64], 64, 16,
                    BinaryRepeatParams(1, 1, 1, 64, 64, 0));
            }
            PipeBarrier<PIPE_V>();
            Add(mmF32, mmF32, mmF32[256], 64, 16, BinaryRepeatParams(1, 1, 1, 64, 64, 64));
            Add(mmF32[64], mmF32[64], mmF32[320], 64, 16, BinaryRepeatParams(1, 1, 1, 64, 64, 64));
            Add(mmF32[128], mmF32[128], mmF32[384], 64, 16, BinaryRepeatParams(1, 1, 1, 64, 64, 64));
            Add(mmF32[192], mmF32[192], mmF32[448], 64, 16, BinaryRepeatParams(1, 1, 1, 64, 64, 64));
            PipeBarrier<PIPE_V>();
            Add(mmF32, mmF32, mmF32[128], 64, 16, BinaryRepeatParams(1, 1, 1, 64, 64, 64));
            Add(mmF32[64], mmF32[64], mmF32[192], 64, 16, BinaryRepeatParams(1, 1, 1, 64, 64, 64));
            PipeBarrier<PIPE_V>();
            Add(mmF32, mmF32, mmF32[64], 64, 16, BinaryRepeatParams(1, 1, 1, 64, 64, 64));
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float>(outScores, mmF32, 64, 16, 1, 1, 64);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);

            for (uint32_t j = 0; j < 16U; ++j) {
                const uint32_t lp = pageBase + j;
                if (lp >= candPages) {
                    outScores.SetValue(j, NEG);
                } else if (lp < sinkPages || lp >= localStart) {
                    outScores.SetValue(j, QUEST_PIN_SCORE);
                }
            }
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            DataCopy(scoreGm[static_cast<uint64_t>(req) * TABLE + pageBase], outScores, 16);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
    }
}

extern "C" __global__ __aicore__ void quest_select_top_pages_kernel(
    __gm__ uint8_t* tablePtr, __gm__ uint8_t* lenPtr, __gm__ uint8_t* scoreWsPtr,
    __gm__ uint8_t* selTablePtr, __gm__ uint8_t* selLenPtr,
    uint32_t tableWidth, uint32_t selTableWidth, uint32_t numReqs,
    uint32_t queryLen, uint32_t budgetPages) {
    if (GetBlockIdx() != 0U) return;

    GlobalTensor<int32_t> btGm, lenGm, selBtGm, selLenGm;
    GlobalTensor<float> scoreGm;
    btGm.SetGlobalBuffer((__gm__ int32_t*)tablePtr, numReqs * tableWidth);
    lenGm.SetGlobalBuffer((__gm__ int32_t*)lenPtr, numReqs);
    scoreGm.SetGlobalBuffer((__gm__ float*)scoreWsPtr, numReqs * TABLE);
    selBtGm.SetGlobalBuffer((__gm__ int32_t*)selTablePtr, numReqs * selTableWidth);
    selLenGm.SetGlobalBuffer((__gm__ int32_t*)selLenPtr, 8U);

    TPipe pipe;
    TBuf<TPosition::VECIN> sInBuf;
    TBuf<TPosition::VECCALC> idxF32Buf, propAccBuf, propCandBuf, propTmpBuf, mergeTmpBuf, idxI32Buf;
    TBuf<TPosition::VECOUT> selOutBuf, lenOutBuf;
    pipe.InitBuffer(sInBuf, 512 * 4);
    pipe.InitBuffer(idxF32Buf, 512 * 4);
    pipe.InitBuffer(propAccBuf, 512 * QUEST_PROP_STRIDE * 4);
    pipe.InitBuffer(propCandBuf, 512 * QUEST_PROP_STRIDE * 4);
    pipe.InitBuffer(propTmpBuf, 512 * QUEST_PROP_STRIDE * 4);
    pipe.InitBuffer(mergeTmpBuf, 1024 * QUEST_PROP_STRIDE * 4);
    pipe.InitBuffer(idxI32Buf, 512 * 4);
    pipe.InitBuffer(selOutBuf, ((TABLE + 15) / 16) * 16 * 4);
    pipe.InitBuffer(lenOutBuf, 8 * 4);  // 32B-aligned MTE3 length output (zero DCache hazard)

    auto sIn = sInBuf.Get<float>(), idxF32 = idxF32Buf.Get<float>();
    auto propAcc = propAccBuf.Get<float>(), propCand = propCandBuf.Get<float>();
    auto propTmp = propTmpBuf.Get<float>(), mergeTmp = mergeTmpBuf.Get<float>();
    auto idxI32 = idxI32Buf.Get<int32_t>(), selOut = selOutBuf.Get<int32_t>();
    auto lenOut = lenOutBuf.Get<int32_t>();
    for (uint32_t i = 0; i < 8U; ++i) lenOut.SetValue(i, 0);

    for (uint32_t req = 0; req < numReqs; ++req) {
        const int32_t rawLen = lenGm.GetValue(req);
        if (rawLen < static_cast<int32_t>(queryLen) || static_cast<uint32_t>(rawLen) > TABLE * PAGE
                || static_cast<uint32_t>(rawLen) > tableWidth * PAGE) {
            lenOut.SetValue(req, 0);
            continue;
        }

        const uint32_t length = static_cast<uint32_t>(rawLen);
        const uint32_t pages = (length + PAGE - 1U) / PAGE;
        const uint64_t btBase = static_cast<uint64_t>(req) * tableWidth;
        const uint64_t selBase = static_cast<uint64_t>(req) * selTableWidth;

        if (pages <= budgetPages) {
            const uint32_t aligned = ((pages + 7U) / 8U) * 8U;
            for (uint32_t i = 0; i < aligned; ++i) {
                selOut.SetValue(i, i < pages ? btGm.GetValue(btBase + i) : 0);
            }
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            DataCopy(selBtGm[selBase], selOut, aligned);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
            lenOut.SetValue(req, static_cast<int32_t>(length));
            continue;
        }

        const uint32_t tailFixed = (pages & 1U) ? 3U : 2U;
        const uint32_t candPages = pages - tailFixed;
        const uint32_t keepPrefix = (budgetPages - 2U) & ~1U;  // even -> pages_dropped % 2 == 0!
        bool hasAcc = false;

        for (uint32_t base = 0; base < candPages; base += 512U) {
            const uint32_t rem = candPages - base < 512U ? (candPages - base) : 512U;
            const uint32_t aligned16 = ((rem + 15U) / 16U) * 16U;
            DataCopy(sIn, scoreGm[static_cast<uint64_t>(req) * TABLE + base], aligned16);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            for (uint32_t i = rem; i < 512U; ++i) sIn.SetValue(i, NEG);
            for (uint32_t i = 0; i < 512U; ++i) idxF32.SetValue(i, static_cast<float>(static_cast<int32_t>(base + i)));
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            if (!hasAcc) {
                Sort512QuestProposals(propAcc, propTmp, sIn, idxF32);
                hasAcc = true;
            } else {
                Sort512QuestProposals(propCand, propTmp, sIn, idxF32);
                MergeTop512QuestProposals(propAcc, propCand, mergeTmp);
            }
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }

        ProposalExtract(idxF32, propAcc, 32, 5);
        PipeBarrier<PIPE_V>();
        Cast(idxI32, idxF32, RoundMode::CAST_RINT, 512);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        uint32_t chosen[512];
        for (uint32_t i = 0; i < keepPrefix; ++i) {
            int32_t v = idxI32.GetValue(i);
            chosen[i] = (v >= 0 && static_cast<uint32_t>(v) < candPages) ? static_cast<uint32_t>(v) : i;
        }
        for (uint32_t i = 1; i < keepPrefix; ++i) {
            uint32_t key = chosen[i];
            uint32_t j = i;
            while (j > 0 && chosen[j - 1] > key) {
                chosen[j] = chosen[j - 1];
                --j;
            }
            chosen[j] = key;
        }

        const uint32_t totalSel = keepPrefix + tailFixed;
        const uint32_t alignedSel = ((totalSel + 7U) / 8U) * 8U;
        for (uint32_t i = 0; i < keepPrefix; ++i) {
            selOut.SetValue(i, btGm.GetValue(btBase + chosen[i]));
        }
        for (uint32_t t = 0; t < tailFixed; ++t) {
            selOut.SetValue(keepPrefix + t, btGm.GetValue(btBase + candPages + t));
        }
        for (uint32_t i = totalSel; i < alignedSel; ++i) selOut.SetValue(i, 0);

        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopy(selBtGm[selBase], selOut, alignedSel);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);

        const uint32_t lastPageTokens = length - (pages - 1U) * PAGE;
        const uint32_t effLen = (totalSel - 1U) * PAGE + lastPageTokens;
        lenOut.SetValue(req, static_cast<int32_t>(effLen));
    }

    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopy(selLenGm, lenOut, 8U);
}

extern "C" int launch_dense_v4_quest_update_slots(
    void* stream, uint8_t* k, uint8_t* slots, uint8_t* kMinMax,
    uint32_t numSlots, uint32_t capacity, uint32_t slotIsInt64) {
    if (!k || !slots || !kMinMax || !capacity || capacity > 65536U) return -1;
    if (numSlots == 0U) return 0;
    quest_update_slots_kernel<<<SPLITS, nullptr, stream>>>(
        k, slots, kMinMax, numSlots, capacity, slotIsInt64 ? 1U : 0U);
    return 0;
}

extern "C" int launch_dense_v4_quest_update_decode(
    void* stream, uint8_t* k, uint8_t* table, uint8_t* len, uint8_t* kMinMax,
    uint32_t capacity, uint32_t tableWidth, uint32_t numReqs, uint32_t queryLen) {
    if (!k || !table || !len || !kMinMax || !capacity || capacity > 65536U || !tableWidth) return -1;
    if (!numReqs || numReqs > 4U || !(queryLen == 8U || queryLen == 16U)) return -1;
    quest_update_decode_kernel<<<SPLITS, nullptr, stream>>>(
        k, table, len, kMinMax, capacity, tableWidth, numReqs, queryLen);
    return 0;
}

extern "C" int launch_dense_v4_split_quest(
    void* stream, uint8_t* q, uint8_t* k, uint8_t* v,
    uint8_t* table, uint8_t* len, uint8_t* kMinMax,
    uint8_t* scoreWs, uint8_t* selTable, uint8_t* selLen,
    uint8_t* work, uint8_t* out, uint8_t* zero, uint8_t* treeMask,
    uint32_t capacity, uint32_t tableWidth, uint32_t selTableWidth,
    uint32_t numReqs, uint32_t queryLen,
    uint32_t budgetPages, uint32_t sinkPages, uint32_t localPages) {
    if (!q || !k || !v || !table || !len || !kMinMax || !scoreWs || !selTable || !selLen ||
        !work || !out || !zero || !capacity || capacity > 65536U ||
        !tableWidth || tableWidth > 65536U || selTableWidth < TABLE) return -1;
    if (!(queryLen == 8U || queryLen == 16U) || !numReqs || numReqs > 4U || (numReqs * queryLen) > 32U) return -1;
    if (budgetPages < 16U || budgetPages > 512U) return -1;
    quest_update_decode_kernel<<<SPLITS, nullptr, stream>>>(
        k, table, len, kMinMax, capacity, tableWidth, numReqs, queryLen);
    quest_score_pages_kernel<<<SPLITS, nullptr, stream>>>(
        q, kMinMax, table, len, scoreWs, capacity, tableWidth, numReqs, queryLen,
        budgetPages, sinkPages, localPages);
    quest_select_top_pages_kernel<<<1, nullptr, stream>>>(
        table, len, scoreWs, selTable, selLen, tableWidth, selTableWidth, numReqs, queryLen, budgetPages);
    const uint32_t totalHalfJobs = numReqs * (queryLen / 8U);
    split_batch_kernel<<<SPLITS, nullptr, stream>>>(
        q, k, v, selTable, selLen, work, zero, treeMask, capacity, selTableWidth, numReqs, queryLen);
    merge_batch_kernel<<<SPLITS, nullptr, stream>>>(work, out, totalHalfJobs);
    return 0;
}


// ===========================================================================
// Track D: Native Symmetric INT8 (offset-128 uint8) NZ64 KV + 16-Fractal Scale
// ===========================================================================
namespace {
constexpr uint32_t INT8_KV_FRAC_ELEMS = PAGE * 16;  // 1024 elements per [64, 16] fractal
constexpr uint32_t INT8_KV_HALF_PAGE = 8 * INT8_KV_FRAC_ELEMS;  // 8192 elements

__aicore__ inline void QuantizeOneNz64PageToU8(
    GlobalTensor<half>& srcGm, GlobalTensor<uint8_t>& dstU8Gm, GlobalTensor<half>& dstScaleGm,
    LocalTensor<half>& hIn, LocalTensor<float>& f32, LocalTensor<float>& absF32,
    LocalTensor<float>& workF32, LocalTensor<float>& maxF32,
    LocalTensor<half>& hQuant, LocalTensor<uint8_t>& u8Out, LocalTensor<half>& sOut,
    uint32_t physPage, uint32_t valid) {
    if (valid == 0U) return;
    if (valid > PAGE) valid = PAGE;

    Duplicate<half>(hIn, static_cast<half>(0.0f), PAGE * D);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

    if (valid == PAGE) {
        DataCopy(hIn, srcGm[static_cast<uint64_t>(physPage) * PAGE * D], PAGE * D);
    } else {
        // Only copy valid tokens per [64, 16] fractal; remaining [valid..63] stay 0.0h (no NaN leak).
        DataCopy(hIn, srcGm[static_cast<uint64_t>(physPage) * PAGE * D],
                 DataCopyParams(16, static_cast<uint16_t>(valid),
                                static_cast<uint16_t>(PAGE - valid),
                                static_cast<uint16_t>(PAGE - valid)));
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    for (uint32_t f = 0; f < 16U; ++f) {
        auto hFrac = hIn[f * INT8_KV_FRAC_ELEMS];
        Cast(f32, hFrac, RoundMode::CAST_NONE, INT8_KV_FRAC_ELEMS);
        PipeBarrier<PIPE_V>();
        Abs(absF32, f32, INT8_KV_FRAC_ELEMS);
        PipeBarrier<PIPE_V>();
        ReduceMax<float>(maxF32, absF32, workF32, INT8_KV_FRAC_ELEMS, false);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        float amax = maxF32.GetValue(0);
        half sHalf = static_cast<half>(amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f);
        sOut.SetValue(f, sHalf);
        float sExact = static_cast<float>(sHalf);
        float invS = sExact > 0.0f ? (1.0f / sExact) : 0.0f;
        Muls(f32, f32, invS, INT8_KV_FRAC_ELEMS);
        PipeBarrier<PIPE_V>();
        Mins(f32, f32, 127.0f, INT8_KV_FRAC_ELEMS);
        PipeBarrier<PIPE_V>();
        Maxs(f32, f32, -127.0f, INT8_KV_FRAC_ELEMS);
        PipeBarrier<PIPE_V>();
        Adds(f32, f32, 128.0f, INT8_KV_FRAC_ELEMS);
        PipeBarrier<PIPE_V>();
        Cast(hQuant, f32, RoundMode::CAST_NONE, INT8_KV_FRAC_ELEMS);
        PipeBarrier<PIPE_V>();
        Cast(u8Out[f * INT8_KV_FRAC_ELEMS], hQuant, RoundMode::CAST_ROUND, INT8_KV_FRAC_ELEMS);
        PipeBarrier<PIPE_V>();
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(dstU8Gm[static_cast<uint64_t>(physPage) * PAGE * D], u8Out, PAGE * D);
    DataCopy(dstScaleGm[static_cast<uint64_t>(physPage) * 16ULL], sOut, 16U);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
}

__aicore__ inline void DequantU8PageToL1(
    LocalTensor<half> l1Dst, GlobalTensor<uint8_t>& u8Gm, GlobalTensor<half>& scaleGm,
    LocalTensor<uint8_t>& u8Buf, LocalTensor<half>& scaleBuf, LocalTensor<half>& deqHalf,
    uint32_t physPage, uint32_t valid, bool isKeyLayout) {
    DataCopy(scaleBuf, scaleGm[static_cast<uint64_t>(physPage) * 16ULL], 16U);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    half sc[16];
    for (uint32_t f = 0; f < 16U; ++f) sc[f] = scaleBuf.GetValue(f);

    for (uint32_t part = 0; part < 2U; ++part) {
        const uint64_t srcOff = static_cast<uint64_t>(physPage) * PAGE * D + part * INT8_KV_HALF_PAGE;
        DataCopy(u8Buf, u8Gm[srcOff], INT8_KV_HALF_PAGE);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(deqHalf, u8Buf, RoundMode::CAST_NONE, INT8_KV_HALF_PAGE);
        PipeBarrier<PIPE_V>();
        Adds(deqHalf, deqHalf, static_cast<half>(-128.0f), INT8_KV_HALF_PAGE);
        PipeBarrier<PIPE_V>();
        for (uint32_t f = 0; f < 8U; ++f) {
            Muls(deqHalf[f * INT8_KV_FRAC_ELEMS], deqHalf[f * INT8_KV_FRAC_ELEMS],
                 sc[part * 8U + f], INT8_KV_FRAC_ELEMS);
        }
        PipeBarrier<PIPE_V>();
        if (valid < PAGE) {
            for (uint32_t f = 0; f < 8U; ++f) {
                Duplicate<half>(deqHalf[f * INT8_KV_FRAC_ELEMS + valid * 16U],
                                static_cast<half>(0.0f), (PAGE - valid) * 16U);
            }
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (isKeyLayout) {
            // Interleave into [16, 128, 16] K layout (64 tokens of this page + 64 tokens gap for sibling page).
            DataCopy(l1Dst[part * 8U * T * 16U], deqHalf, DataCopyParams(8, 64, 0, 64));
        } else {
            DataCopy(l1Dst[part * INT8_KV_HALF_PAGE], deqHalf, INT8_KV_HALF_PAGE);
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }
}

__aicore__ inline void FetchInt8Tile(
    LocalTensor<half> dst, GlobalTensor<uint8_t>& kU8, GlobalTensor<uint8_t>& vU8,
    GlobalTensor<half>& kScale, GlobalTensor<half>& vScale, GlobalTensor<half>& zero,
    LocalTensor<uint8_t>& u8Buf, LocalTensor<half>& scaleBuf, LocalTensor<half>& deqHalf,
    LocalTensor<int32_t>& table, uint32_t tile, uint32_t length, uint32_t capacity) {
    for (uint32_t j = 0; j < 2U; ++j) {
        uint32_t idx = tile * 2U + j;
        uint32_t valid = idx * PAGE < length ? length - idx * PAGE : 0U;
        uint32_t page = valid ? static_cast<uint32_t>(table.GetValue(idx)) : capacity;
        if (page >= capacity) valid = 0U;
        auto key = dst[j * PAGE * 16U], val = dst[KV + j * PAGE * D];
        if (valid > 0U) {
            uint32_t clampValid = valid >= PAGE ? PAGE : valid;
            DequantU8PageToL1(key, kU8, kScale, u8Buf, scaleBuf, deqHalf, page, clampValid, true);
            DequantU8PageToL1(val, vU8, vScale, u8Buf, scaleBuf, deqHalf, page, clampValid, false);
        } else {
            DataCopy(key, zero, DataCopyParams(16, PAGE, 0, PAGE));
            DataCopy(val, zero, PAGE * D);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        }
    }
}
} // namespace

extern "C" __global__ __aicore__ void int8_kv_quant_slots_kernel(
    __gm__ uint8_t* kPtr, __gm__ uint8_t* vPtr, __gm__ uint8_t* slotPtr,
    __gm__ uint8_t* kU8Ptr, __gm__ uint8_t* vU8Ptr,
    __gm__ uint8_t* kScalePtr, __gm__ uint8_t* vScalePtr,
    uint32_t numSlots, uint32_t capacity, uint32_t slotIsInt64) {
    const uint32_t core = GetBlockIdx();
    GlobalTensor<half> kGm, vGm, kScaleGm, vScaleGm;
    GlobalTensor<uint8_t> kU8Gm, vU8Gm;
    GlobalTensor<int32_t> slot32;
    GlobalTensor<int64_t> slot64;
    kGm.SetGlobalBuffer((__gm__ half*)kPtr, static_cast<uint64_t>(capacity) * PAGE * D);
    vGm.SetGlobalBuffer((__gm__ half*)vPtr, static_cast<uint64_t>(capacity) * PAGE * D);
    kU8Gm.SetGlobalBuffer(kU8Ptr, static_cast<uint64_t>(capacity) * PAGE * D);
    vU8Gm.SetGlobalBuffer(vU8Ptr, static_cast<uint64_t>(capacity) * PAGE * D);
    kScaleGm.SetGlobalBuffer((__gm__ half*)kScalePtr, static_cast<uint64_t>(capacity) * 16ULL);
    vScaleGm.SetGlobalBuffer((__gm__ half*)vScalePtr, static_cast<uint64_t>(capacity) * 16ULL);
    if (slotIsInt64) slot64.SetGlobalBuffer((__gm__ int64_t*)slotPtr, numSlots);
    else slot32.SetGlobalBuffer((__gm__ int32_t*)slotPtr, numSlots);

    TPipe pipe;
    TBuf<TPosition::VECIN> hInBuf;
    TBuf<TPosition::VECCALC> f32Buf, absBuf, workBuf, maxBuf, hQuantBuf;
    TBuf<TPosition::VECOUT> u8OutBuf, sOutBuf;
    pipe.InitBuffer(hInBuf, PAGE * D * 2);
    pipe.InitBuffer(f32Buf, INT8_KV_FRAC_ELEMS * 4);
    pipe.InitBuffer(absBuf, INT8_KV_FRAC_ELEMS * 4);
    pipe.InitBuffer(workBuf, 256 * 4);
    pipe.InitBuffer(maxBuf, 16 * 4);
    pipe.InitBuffer(hQuantBuf, INT8_KV_FRAC_ELEMS * 2);
    pipe.InitBuffer(u8OutBuf, PAGE * D);
    pipe.InitBuffer(sOutBuf, 16 * 2);

    auto hIn = hInBuf.Get<half>(), hQuant = hQuantBuf.Get<half>(), sOut = sOutBuf.Get<half>();
    auto f32 = f32Buf.Get<float>(), absF32 = absBuf.Get<float>();
    auto workF32 = workBuf.Get<float>(), maxF32 = maxBuf.Get<float>();
    auto u8Out = u8OutBuf.Get<uint8_t>();

    uint32_t pagesSeen[128];
    uint32_t maxOffSeen[128];
    uint32_t countSeen = 0;
    for (uint32_t i = 0; i < numSlots; ++i) {
        int64_t s = slotIsInt64 ? slot64.GetValue(i) : static_cast<int64_t>(slot32.GetValue(i));
        if (s < 0) continue;
        uint32_t physPage = static_cast<uint32_t>(s / static_cast<int64_t>(PAGE));
        uint32_t off = static_cast<uint32_t>(s % static_cast<int64_t>(PAGE)) + 1U;
        if (physPage >= capacity || (physPage % SPLITS) != core) continue;
        uint32_t found = countSeen;
        for (uint32_t j = 0; j < countSeen; ++j) {
            if (pagesSeen[j] == physPage) { found = j; break; }
        }
        if (found < countSeen) {
            if (off > maxOffSeen[found]) maxOffSeen[found] = off;
        } else if (countSeen < 128U) {
            pagesSeen[countSeen] = physPage;
            maxOffSeen[countSeen] = off;
            ++countSeen;
        } else {
            QuantizeOneNz64PageToU8(kGm, kU8Gm, kScaleGm, hIn, f32, absF32, workF32, maxF32, hQuant, u8Out, sOut, physPage, PAGE);
            QuantizeOneNz64PageToU8(vGm, vU8Gm, vScaleGm, hIn, f32, absF32, workF32, maxF32, hQuant, u8Out, sOut, physPage, PAGE);
        }
    }
    for (uint32_t j = 0; j < countSeen; ++j) {
        QuantizeOneNz64PageToU8(kGm, kU8Gm, kScaleGm, hIn, f32, absF32, workF32, maxF32, hQuant, u8Out, sOut, pagesSeen[j], maxOffSeen[j]);
        QuantizeOneNz64PageToU8(vGm, vU8Gm, vScaleGm, hIn, f32, absF32, workF32, maxF32, hQuant, u8Out, sOut, pagesSeen[j], maxOffSeen[j]);
    }
}

extern "C" __global__ __aicore__ void int8_kv_quant_decode_kernel(
    __gm__ uint8_t* kPtr, __gm__ uint8_t* vPtr, __gm__ uint8_t* tablePtr, __gm__ uint8_t* lenPtr,
    __gm__ uint8_t* kU8Ptr, __gm__ uint8_t* vU8Ptr,
    __gm__ uint8_t* kScalePtr, __gm__ uint8_t* vScalePtr,
    uint32_t capacity, uint32_t tableWidth, uint32_t numReqs, uint32_t queryLen) {
    const uint32_t core = GetBlockIdx();
    GlobalTensor<half> kGm, vGm, kScaleGm, vScaleGm;
    GlobalTensor<uint8_t> kU8Gm, vU8Gm;
    GlobalTensor<int32_t> btGm, lenGm;
    kGm.SetGlobalBuffer((__gm__ half*)kPtr, static_cast<uint64_t>(capacity) * PAGE * D);
    vGm.SetGlobalBuffer((__gm__ half*)vPtr, static_cast<uint64_t>(capacity) * PAGE * D);
    kU8Gm.SetGlobalBuffer(kU8Ptr, static_cast<uint64_t>(capacity) * PAGE * D);
    vU8Gm.SetGlobalBuffer(vU8Ptr, static_cast<uint64_t>(capacity) * PAGE * D);
    kScaleGm.SetGlobalBuffer((__gm__ half*)kScalePtr, static_cast<uint64_t>(capacity) * 16ULL);
    vScaleGm.SetGlobalBuffer((__gm__ half*)vScalePtr, static_cast<uint64_t>(capacity) * 16ULL);
    btGm.SetGlobalBuffer((__gm__ int32_t*)tablePtr, numReqs * tableWidth);
    lenGm.SetGlobalBuffer((__gm__ int32_t*)lenPtr, numReqs);

    TPipe pipe;
    TBuf<TPosition::VECIN> hInBuf;
    TBuf<TPosition::VECCALC> f32Buf, absBuf, workBuf, maxBuf, hQuantBuf;
    TBuf<TPosition::VECOUT> u8OutBuf, sOutBuf;
    pipe.InitBuffer(hInBuf, PAGE * D * 2);
    pipe.InitBuffer(f32Buf, INT8_KV_FRAC_ELEMS * 4);
    pipe.InitBuffer(absBuf, INT8_KV_FRAC_ELEMS * 4);
    pipe.InitBuffer(workBuf, 256 * 4);
    pipe.InitBuffer(maxBuf, 16 * 4);
    pipe.InitBuffer(hQuantBuf, INT8_KV_FRAC_ELEMS * 2);
    pipe.InitBuffer(u8OutBuf, PAGE * D);
    pipe.InitBuffer(sOutBuf, 16 * 2);

    auto hIn = hInBuf.Get<half>(), hQuant = hQuantBuf.Get<half>(), sOut = sOutBuf.Get<half>();
    auto f32 = f32Buf.Get<float>(), absF32 = absBuf.Get<float>();
    auto workF32 = workBuf.Get<float>(), maxF32 = maxBuf.Get<float>();
    auto u8Out = u8OutBuf.Get<uint8_t>();

    uint32_t pagesSeen[8];
    uint32_t maxValidSeen[8];
    uint32_t countSeen = 0;
    for (uint32_t task = 0; task < numReqs * 2U; ++task) {
        const uint32_t req = task / 2U;
        const uint32_t which = task % 2U;
        const int32_t rawLen = lenGm.GetValue(req);
        if (rawLen < static_cast<int32_t>(queryLen)) continue;
        const uint32_t length = static_cast<uint32_t>(rawLen);
        if (length > TABLE * PAGE || length > tableWidth * PAGE) continue;
        const uint32_t pages = (length + PAGE - 1U) / PAGE;
        const uint32_t firstTouched = (length - queryLen) / PAGE;
        const uint32_t logPage = (which == 0U) ? (pages - 1U) : firstTouched;
        if (which == 1U && firstTouched == pages - 1U) continue;
        const int32_t phys = btGm.GetValue(static_cast<uint64_t>(req) * tableWidth + logPage);
        if (phys < 0 || static_cast<uint32_t>(phys) >= capacity) continue;
        const uint32_t p = static_cast<uint32_t>(phys);
        if ((p % SPLITS) != core) continue;
        const uint32_t valid = (logPage + 1U < pages) ? PAGE : (length - logPage * PAGE);
        uint32_t found = countSeen;
        for (uint32_t j = 0; j < countSeen; ++j) {
            if (pagesSeen[j] == p) { found = j; break; }
        }
        if (found < countSeen) {
            if (valid > maxValidSeen[found]) maxValidSeen[found] = valid;
        } else if (countSeen < 8U) {
            pagesSeen[countSeen] = p;
            maxValidSeen[countSeen] = valid;
            ++countSeen;
        }
    }
    for (uint32_t j = 0; j < countSeen; ++j) {
        QuantizeOneNz64PageToU8(kGm, kU8Gm, kScaleGm, hIn, f32, absF32, workF32, maxF32, hQuant, u8Out, sOut, pagesSeen[j], maxValidSeen[j]);
        QuantizeOneNz64PageToU8(vGm, vU8Gm, vScaleGm, hIn, f32, absF32, workF32, maxF32, hQuant, u8Out, sOut, pagesSeen[j], maxValidSeen[j]);
    }
}

extern "C" __global__ __aicore__ void split_int8_batch_kernel(
    __gm__ uint8_t* qPtr, __gm__ uint8_t* kU8Ptr, __gm__ uint8_t* vU8Ptr,
    __gm__ uint8_t* kScalePtr, __gm__ uint8_t* vScalePtr,
    __gm__ uint8_t* tablePtr, __gm__ uint8_t* lenPtr, __gm__ uint8_t* workPtr,
    __gm__ uint8_t* zeroPtr, __gm__ uint8_t* treeMaskPtr,
    uint32_t capacity, uint32_t tableWidth, uint32_t numReqs, uint32_t queryLen) {
    const uint32_t core = GetBlockIdx();
    const uint32_t halves = queryLen / 8U;
    const uint32_t totalHalfJobs = numReqs * halves;

    GlobalTensor<half> qGm, kScale, vScale, zero;
    GlobalTensor<uint8_t> kU8, vU8;
    GlobalTensor<int32_t> btGm, lenGm;
    GlobalTensor<float> workGm;
    GlobalTensor<uint16_t> treeGm;
    qGm.SetGlobalBuffer((__gm__ half*)qPtr, totalHalfJobs * OUT);
    kU8.SetGlobalBuffer(kU8Ptr, static_cast<uint64_t>(capacity) * PAGE * D);
    vU8.SetGlobalBuffer(vU8Ptr, static_cast<uint64_t>(capacity) * PAGE * D);
    kScale.SetGlobalBuffer((__gm__ half*)kScalePtr, static_cast<uint64_t>(capacity) * 16ULL);
    vScale.SetGlobalBuffer((__gm__ half*)vScalePtr, static_cast<uint64_t>(capacity) * 16ULL);
    zero.SetGlobalBuffer((__gm__ half*)zeroPtr, PAGE * D);
    btGm.SetGlobalBuffer((__gm__ int32_t*)tablePtr, numReqs * tableWidth);
    lenGm.SetGlobalBuffer((__gm__ int32_t*)lenPtr, numReqs);
    workGm.SetGlobalBuffer((__gm__ float*)workPtr, totalHalfJobs * SPLITS * PART);
    if (treeMaskPtr != nullptr) treeGm.SetGlobalBuffer((__gm__ uint16_t*)treeMaskPtr, numReqs * 16U);

    TPipe pipe;
    TBuf<TPosition::A1> qa1, pa1;
    TBuf<TPosition::B1> kv1;
    TBuf<TPosition::A2> ab;
    TBuf<TPosition::B2> bb;
    TBuf<TPosition::CO1> cb;
    TBuf<TPosition::CO2> ub;
    TBuf<TPosition::VECIN> u8InBuf, scaleInBuf;
    TBuf<TPosition::VECCALC> tmpBuf, halfBuf, btBuf;
    TBuf<TPosition::VECOUT> deqHalfBuf, accBuf;

    pipe.InitBuffer(qa1, 2 * OUT * 2);
    pipe.InitBuffer(pa1, SCORE * 2);
    pipe.InitBuffer(kv1, 2 * KV * 2);  // 128 KiB L1 slot
    pipe.InitBuffer(ab, (OUT + SCORE) * 2);
    pipe.InitBuffer(bb, KV * 2);
    pipe.InitBuffer(cb, (OUT + 2 * SCORE) * 4);
    pipe.InitBuffer(ub, (OUT + SCORE) * 4);
    pipe.InitBuffer(u8InBuf, INT8_KV_HALF_PAGE);
    pipe.InitBuffer(scaleInBuf, 16 * 2);
    pipe.InitBuffer(tmpBuf, (4 * F + 3 * R) * 4);
    pipe.InitBuffer(halfBuf, SCORE * 2);
    pipe.InitBuffer(btBuf, TABLE * 4);
    pipe.InitBuffer(deqHalfBuf, INT8_KV_HALF_PAGE * 2);
    pipe.InitBuffer(accBuf, 2 * PART * 4);  // Total UB = 229.8 KiB <= 256 KiB!

    auto q1 = qa1.Get<half>(), p1 = pa1.Get<half>(), kv = kv1.Get<half>();
    auto a = ab.Get<half>(), b = bb.Get<half>(), p = halfBuf.Get<half>();
    auto c = cb.Get<float>(), logits = ub.Get<float>(), pv = logits[SCORE];
    auto u8In = u8InBuf.Get<uint8_t>();
    auto scaleIn = scaleInBuf.Get<half>(), deqHalf = deqHalfBuf.Get<half>();
    auto tmp = tmpBuf.Get<float>(), newMax = tmp[4 * F], alpha = newMax[R], sum = alpha[R];
    auto accAll = accBuf.Get<float>();
    auto table = btBuf.Get<int32_t>();

    LoadData2DParams ldQ(0, 16, 3, 0, 0, false, 0);
    LoadData2DParams ldK(0, 128, 1, 0, 0, false, 0);
    LoadData2DParams ldV(0, 16, 4, 0, 0, true, 0);
    LoadData2DParams ldP(0, 8, 3, 0, 0, false, 0);
    MmadParams mmQK, mmPV;
    mmQK.m = R; mmQK.n = T; mmQK.k = D; mmQK.cmatrixInitVal = true; mmQK.cmatrixSource = false;
    mmPV.m = R; mmPV.n = D; mmPV.k = T; mmPV.cmatrixInitVal = true; mmPV.cmatrixSource = false;

    for (uint32_t req = 0; req < numReqs; ++req) {
        int32_t rawLen = lenGm.GetValue(req);
        uint32_t length = (rawLen >= static_cast<int32_t>(queryLen)) ? static_cast<uint32_t>(rawLen) : 0U;
        if (length > TABLE * PAGE || length > tableWidth * PAGE) length = 0U;
        const uint32_t tiles = (length + T - 1U) / T;
        const uint32_t pages = (length + PAGE - 1U) / PAGE;

        for (uint32_t h = 0; h < halves; ++h) {
            auto mH = accAll[h * PART];
            Duplicate<float>(mH, NEG, R);
            Duplicate<float>(mH[R], 0.0f, R + OUT);
        }
        PipeBarrier<PIPE_V>();

        if (core >= tiles) {
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            for (uint32_t h = 0; h < halves; ++h) {
                uint64_t wOff = static_cast<uint64_t>((req * halves + h) * SPLITS + core) * PART;
                DataCopy(workGm[wOff], accAll[h * PART], PART);
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            continue;
        }

        uint16_t localTree[16];
        const uint16_t* treePtr = nullptr;
        if (treeMaskPtr != nullptr) {
            for (uint32_t i = 0; i < 16U; ++i) localTree[i] = treeGm.GetValue(req * 16U + i);
            treePtr = localTree;
        }

        const uint64_t btBase = static_cast<uint64_t>(req) * tableWidth;
        uint32_t copied = ((pages + 7U) / 8U) * 8U;
        if (copied > tableWidth) copied = (pages / 8U) * 8U;
        if (copied) DataCopy(table, btGm[btBase], copied);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        for (uint32_t h = 0; h < halves; ++h) {
            const uint64_t qBase = static_cast<uint64_t>(req * halves + h) * OUT;
            for (uint32_t f = 0; f < 16; ++f) {
                DataCopy(q1[h * OUT + f * F], qGm[qBase + f * 16], DataCopyParams(R, 1, 15, 0));
            }
        }
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        for (uint32_t i = copied; i < pages; ++i) table.SetValue(i, btGm.GetValue(btBase + i));
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
        if (halves == 1U) {
            for (uint32_t i = 0; i < 3; ++i) LoadData(a[i * 4096], q1[i * 256], ldQ);
        }

        for (uint32_t tile = core; tile < tiles; tile += SPLITS) {
            FetchInt8Tile(kv, kU8, vU8, kScale, vScale, zero, u8In, scaleIn, deqHalf, table, tile, length, capacity);
            SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID2);
            WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID2);

            LoadData(b, kv, ldK);
            for (uint32_t h = 0; h < halves; ++h) {
                if (halves > 1U) {
                    for (uint32_t i = 0; i < 3; ++i) LoadData(a[i * 4096], q1[h * OUT + i * 256], ldQ);
                }
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                Mmad(c[h * SCORE], a, b, mmQK);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            }
            SetFlag<HardEvent::M_V>(EVENT_ID0);
            for (uint32_t f = 0; f < 8; ++f) {
                LoadData(b[f * 4096], kv[KV + (f / 4) * PAGE * D + (f % 4) * 256], ldV);
            }
            SetFlag<HardEvent::MTE1_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::MTE1_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::M_V>(EVENT_ID0);

            for (uint32_t h = 0; h < halves; ++h) {
                auto mH = accAll[h * PART];
                OnlineSoftmaxAndPvHalf(
                    mH, mH[R], mH[2 * R], logits, pv, c[h * SCORE], c[2 * SCORE],
                    a[OUT], b, p1, p, tmp, newMax, alpha, sum,
                    tile * T, length, queryLen, h * 8U, treePtr, ldP, mmPV);
            }
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        for (uint32_t h = 0; h < halves; ++h) {
            uint64_t wOff = static_cast<uint64_t>((req * halves + h) * SPLITS + core) * PART;
            DataCopy(workGm[wOff], accAll[h * PART], PART);
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" int launch_dense_v4_int8_kv_update_slots(
    void* stream, uint8_t* k, uint8_t* v, uint8_t* slots,
    uint8_t* kU8, uint8_t* vU8, uint8_t* kScale, uint8_t* vScale,
    uint32_t numSlots, uint32_t capacity, uint32_t slotIsInt64) {
    if (!k || !v || !slots || !kU8 || !vU8 || !kScale || !vScale || !capacity || capacity > 65536U) return -1;
    if (numSlots == 0U) return 0;
    int8_kv_quant_slots_kernel<<<SPLITS, nullptr, stream>>>(
        k, v, slots, kU8, vU8, kScale, vScale, numSlots, capacity, slotIsInt64 ? 1U : 0U);
    return 0;
}

extern "C" int launch_dense_v4_int8_kv_update_decode(
    void* stream, uint8_t* k, uint8_t* v, uint8_t* table, uint8_t* len,
    uint8_t* kU8, uint8_t* vU8, uint8_t* kScale, uint8_t* vScale,
    uint32_t capacity, uint32_t tableWidth, uint32_t numReqs, uint32_t queryLen) {
    if (!k || !v || !table || !len || !kU8 || !vU8 || !kScale || !vScale ||
        !capacity || capacity > 65536U || !tableWidth) return -1;
    if (!numReqs || numReqs > 4U || !(queryLen == 8U || queryLen == 16U)) return -1;
    int8_kv_quant_decode_kernel<<<SPLITS, nullptr, stream>>>(
        k, v, table, len, kU8, vU8, kScale, vScale, capacity, tableWidth, numReqs, queryLen);
    return 0;
}

extern "C" int launch_dense_v4_split_int8(
    void* stream, uint8_t* q, uint8_t* k, uint8_t* v,
    uint8_t* kU8, uint8_t* vU8, uint8_t* kScale, uint8_t* vScale,
    uint8_t* table, uint8_t* len, uint8_t* work,
    uint8_t* out, uint8_t* zero, uint8_t* treeMask,
    uint32_t capacity, uint32_t tableWidth, uint32_t numReqs, uint32_t queryLen,
    uint32_t updateTailFromFp16) {
    if (!q || !kU8 || !vU8 || !kScale || !vScale || !table || !len || !work || !out || !zero ||
        !capacity || capacity > 65536U || !tableWidth || tableWidth > 65536U) return -1;
    if (!(queryLen == 8U || queryLen == 16U) || !numReqs || numReqs > 4U || (numReqs * queryLen) > 32U) return -1;
    if (updateTailFromFp16) {
        if (!k || !v) return -1;
        int8_kv_quant_decode_kernel<<<SPLITS, nullptr, stream>>>(
            k, v, table, len, kU8, vU8, kScale, vScale, capacity, tableWidth, numReqs, queryLen);
    }
    const uint32_t totalHalfJobs = numReqs * (queryLen / 8U);
    split_int8_batch_kernel<<<SPLITS, nullptr, stream>>>(
        q, kU8, vU8, kScale, vScale, table, len, work, zero, treeMask,
        capacity, tableWidth, numReqs, queryLen);
    merge_batch_kernel<<<SPLITS, nullptr, stream>>>(work, out, totalHalfJobs);
    return 0;
}

// ===========================================================================
// Q=16 DDTree Split-KV Attention (16 tree nodes x 6 Q heads = 96 rows).
// Processes two R=48 query halves per 128-token KV tile so K and V are fetched
// from HBM and loaded into L0B ONCE per tile (zero extra KV bandwidth!), while
// keeping L0A <= 36 KiB, L0B = 64 KiB, L0C = 72 KiB, and UB <= 186 KiB.
// Supports arbitrary 16x16 tree causal mask on [length-16 .. length) for ALL
// context lengths 16 <= length <= 204800.
// ===========================================================================
extern "C" __global__ __aicore__ void split_q16_tree(
    __gm__ uint8_t* qPtr, __gm__ uint8_t* kPtr, __gm__ uint8_t* vPtr,
    __gm__ uint8_t* tablePtr, __gm__ uint8_t* lenPtr, __gm__ uint8_t* treeMaskPtr,
    __gm__ uint8_t* workPtr, __gm__ uint8_t* zeroPtr,
    uint32_t capacity, uint32_t tableWidth) {
    const uint32_t core = GetBlockIdx();
    GlobalTensor<half> q, k, v, zero;
    GlobalTensor<int32_t> bt, len, tmGm;
    GlobalTensor<float> work;
    q.SetGlobalBuffer((__gm__ half*)qPtr, 2 * OUT);
    k.SetGlobalBuffer((__gm__ half*)kPtr, capacity * PAGE * D);
    v.SetGlobalBuffer((__gm__ half*)vPtr, capacity * PAGE * D);
    zero.SetGlobalBuffer((__gm__ half*)zeroPtr, PAGE * D);
    bt.SetGlobalBuffer((__gm__ int32_t*)tablePtr, tableWidth);
    len.SetGlobalBuffer((__gm__ int32_t*)lenPtr, 1);
    tmGm.SetGlobalBuffer((__gm__ int32_t*)treeMaskPtr, 256);
    work.SetGlobalBuffer((__gm__ float*)workPtr + core * 2 * PART, 2 * PART);

    uint32_t length = len.GetValue(0);
    if (length < 16U || length > TABLE * PAGE || length > tableWidth * PAGE) length = 0U;
    const uint32_t prefixLen = length >= 16U ? (length - 16U) : 0U;
    const uint32_t tiles = (length + T - 1U) / T;
    const uint32_t pages = (length + PAGE - 1U) / PAGE;

    TPipe pipe;
    TBuf<TPosition::A1> qa1, pa1;
    TBuf<TPosition::B1> kv1;
    TBuf<TPosition::A2> ab;
    TBuf<TPosition::B2> bb;
    TBuf<TPosition::CO1> cb;
    TBuf<TPosition::CO2> ub;
    TBuf<TPosition::VECCALC> tmpBuf, halfBuf, btBuf, tmBuf;
    TBuf<TPosition::VECOUT> accBuf;
    pipe.InitBuffer(qa1, 2 * OUT * 2);        // 48 KiB L1: Q_lo + Q_hi
    pipe.InitBuffer(pa1, 2 * SCORE * 2);      // 24 KiB L1: P_lo + P_hi
    pipe.InitBuffer(kv1, 4 * KV * 2);         // 256 KiB L1: ping-pong K/V
    pipe.InitBuffer(ab, (OUT + SCORE) * 2);   // 36 KiB L0A
    pipe.InitBuffer(bb, KV * 2);              // 64 KiB L0B
    pipe.InitBuffer(cb, (OUT + SCORE) * 4);   // 72 KiB L0C
    pipe.InitBuffer(ub, OUT * 4);             // 48 KiB UB: reused for logits (24 KiB) & pv (48 KiB)
    pipe.InitBuffer(tmpBuf, (4 * F + 3 * R) * 4); // 12.6 KiB UB
    pipe.InitBuffer(halfBuf, SCORE * 2);      // 12 KiB UB
    pipe.InitBuffer(btBuf, TABLE * 4);        // 12.8 KiB UB
    pipe.InitBuffer(tmBuf, 256 * 4);          //  1.0 KiB UB: 16x16 tree mask
    pipe.InitBuffer(accBuf, 2 * PART * 4);    // 99.0 KiB UB: [m,l,o] for both halves

    auto q1 = qa1.Get<half>(), p1 = pa1.Get<half>(), kv = kv1.Get<half>();
    auto a = ab.Get<half>(), b = bb.Get<half>(), p = halfBuf.Get<half>();
    auto c = cb.Get<float>(), logits = ub.Get<float>(), pv = ub.Get<float>();
    auto tmp = tmpBuf.Get<float>(), newMax = tmp[4 * F], alpha = newMax[R], sum = alpha[R];
    auto acc = accBuf.Get<float>();
    auto table = btBuf.Get<int32_t>(), treeMask = tmBuf.Get<int32_t>();

    for (uint32_t h = 0; h < 2U; ++h) {
        Duplicate<float>(acc[h * PART], NEG, R);
        Duplicate<float>(acc[h * PART + R], 0.0f, R + OUT);
    }
    PipeBarrier<PIPE_V>();
    if (core >= tiles) {
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(work, acc, 2 * PART);
        return;
    }

    uint32_t copied = ((pages + 7U) / 8U) * 8U;
    if (copied > tableWidth) copied = (pages / 8U) * 8U;
    if (copied) DataCopy(table, bt, copied);
    DataCopy(treeMask, tmGm, 256);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    for (uint32_t h = 0; h < 2U; ++h) {
        for (uint32_t f = 0; f < 16U; ++f) {
            DataCopy(q1[h * OUT + f * F], q[h * OUT + f * 16U], DataCopyParams(R, 1, 15, 0));
        }
    }
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    for (uint32_t i = copied; i < pages; ++i) table.SetValue(i, bt.GetValue(i));
    Fetch(kv, k, v, zero, table, core, length, capacity);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);

    LoadData2DParams ldQ(0, 16, 3, 0, 0, false, 0);
    LoadData2DParams ldK(0, 128, 1, 0, 0, false, 0);
    LoadData2DParams ldV(0, 16, 4, 0, 0, true, 0);
    LoadData2DParams ldP(0, 8, 3, 0, 0, false, 0);
    MmadParams mmQK, mmPV;
    mmQK.m = R; mmQK.n = T; mmQK.k = D; mmQK.cmatrixInitVal = true; mmQK.cmatrixSource = false;
    mmPV.m = R; mmPV.n = D; mmPV.k = T; mmPV.cmatrixInitVal = true; mmPV.cmatrixSource = false;

    uint32_t offset = 0;
    for (uint32_t tile = core; tile < tiles; tile += SPLITS) {
        const uint32_t tileStart = tile * T;
        const bool needTreeMask = (tileStart + T) > prefixLen;
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        if (tile + SPLITS < tiles) {
            if (tile != core) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            Fetch(kv[2 * KV - offset], k, v, zero, table, tile + SPLITS, length, capacity);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        }

        LoadData(b, kv[offset], ldK);
        for (uint32_t h = 0; h < 2U; ++h) {
            auto m = acc[h * PART], l = m[R], o = l[R];
            for (uint32_t i = 0; i < 3U; ++i) {
                LoadData(a[i * 4096U], q1[h * OUT + i * 256U], ldQ);
            }
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            Mmad(c, a, b, mmQK);
            SetFlag<HardEvent::M_V>(EVENT_ID0);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::M_V>(EVENT_ID0);
            ToUB(logits, c, SCORE / 256U);
            SetFlag<HardEvent::V_M>(EVENT_ID0);
            WaitFlag<HardEvent::V_M>(EVENT_ID0);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);

            Muls(logits, logits, 0.0625f, SCORE);
            PipeBarrier<PIPE_V>();
            if (needTreeMask) {
                TreeTail(logits, treeMask, tileStart, prefixLen, length, h * 8U);
            }
            ReduceRows<true>(newMax, logits, tmp);
            Max(newMax, newMax, m, R); PipeBarrier<PIPE_V>();
            Sub(alpha, m, newMax, R); PipeBarrier<PIPE_V>();
            Exp(alpha, alpha, R);
            DataCopy(m, newMax, R);
            Broadcast(tmp, newMax);
            for (uint32_t f = 0; f < 8U; ++f) Sub(logits[f * F], logits[f * F], tmp, F);
            PipeBarrier<PIPE_V>();
            Exp(logits, logits, SCORE); PipeBarrier<PIPE_V>();
            Muls(logits, logits, 32768.0f, SCORE); PipeBarrier<PIPE_V>();
            Cast(p, logits, RoundMode::CAST_NONE, SCORE);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(p1[h * SCORE], p, SCORE);
            SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID1);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            ReduceRows<false>(sum, logits, tmp);
            Mul(l, l, alpha, R); PipeBarrier<PIPE_V>();
            Add(l, l, sum, R);
            Broadcast(tmp, alpha);
            for (uint32_t f = 0; f < 16U; ++f) Mul(o[f * F], o[f * F], tmp, F);
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID1);
        }

        for (uint32_t f = 0; f < 8U; ++f) {
            LoadData(b[f * 4096U], kv[offset + KV + (f / 4U) * PAGE * D + (f % 4U) * 256U], ldV);
        }
        if (tile + 2 * SPLITS < tiles) SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        for (uint32_t h = 0; h < 2U; ++h) {
            auto o = acc[h * PART + 2 * R];
            for (uint32_t i = 0; i < 3U; ++i) {
                LoadData(a[OUT + i * 2048U], p1[h * SCORE + i * 256U], ldP);
            }
            SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
            Mmad(c[SCORE], a[OUT], b, mmPV);
            SetFlag<HardEvent::M_V>(EVENT_ID1);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
            WaitFlag<HardEvent::M_V>(EVENT_ID1);
            ToUB(pv, c[SCORE], OUT / 256U);
            SetFlag<HardEvent::V_M>(EVENT_ID1);
            WaitFlag<HardEvent::V_M>(EVENT_ID1);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            Add(o, o, pv, OUT);
            PipeBarrier<PIPE_V>();
        }
        offset = 2 * KV - offset;
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(work, acc, 2 * PART);
}

extern "C" __global__ __aicore__ void merge_q16_tree(__gm__ uint8_t* workPtr, __gm__ uint8_t* outPtr) {
    const uint32_t core = GetBlockIdx();
    GlobalTensor<float> work;
    GlobalTensor<half> out;
    work.SetGlobalBuffer((__gm__ float*)workPtr, SPLITS * 2 * PART);
    out.SetGlobalBuffer((__gm__ half*)outPtr, 2 * OUT);

    TPipe pipe;
    TBuf<TPosition::VECIN> inBuf;
    TBuf<TPosition::VECCALC> tmpBuf;
    TBuf<TPosition::VECOUT> outBuf;
    pipe.InitBuffer(inBuf, SPLITS * (STATS + 2 * F) * 4);
    pipe.InitBuffer(tmpBuf, (3 * F + 3 * R) * 4);
    pipe.InitBuffer(outBuf, 2 * F * 2);
    auto stats = inBuf.Get<float>(), cols = stats[SPLITS * STATS];
    auto o = tmpBuf.Get<float>(), br = o[2 * F], m = br[F], l = m[R], a = l[R];
    auto result = outBuf.Get<half>();

    for (uint32_t h = 0; h < 2U; ++h) {
        const uint32_t hOff = h * PART;
        DataCopy(stats, work[hOff], DataCopyParams(SPLITS, STATS / 8U, (2 * PART - STATS) / 8U, 0));
        DataCopy(cols, work[hOff + STATS + core * 2 * F],
                 DataCopyParams(SPLITS, 2 * F / 8U, (2 * PART - 2 * F) / 8U, 0));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Duplicate<float>(o, 0.0f, 2 * F);
        Duplicate<float>(l, 0.0f, R);
        Duplicate<float>(m, NEG, R);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        PipeBarrier<PIPE_V>();
        for (uint32_t s = 0; s < SPLITS; ++s) {
            Max(m, m, stats[s * STATS], R); PipeBarrier<PIPE_V>();
        }
        for (uint32_t s = 0; s < SPLITS; ++s) {
            Sub(a, stats[s * STATS], m, R); PipeBarrier<PIPE_V>();
            Exp(a, a, R); PipeBarrier<PIPE_V>();
            Mul(stats[s * STATS + R], stats[s * STATS + R], a, R);
            Broadcast(br, a);
            Add(l, l, stats[s * STATS + R], R);
            auto x = cols[s * 2 * F];
            Mul(x, x, br, F); Mul(x[F], x[F], br, F); PipeBarrier<PIPE_V>();
            Add(o, o, x, 2 * F); PipeBarrier<PIPE_V>();
        }
        Maxs(l, l, 1.0f, R); PipeBarrier<PIPE_V>();
        Reciprocal(a, l, R); PipeBarrier<PIPE_V>();
        Mul(l, l, a, R); PipeBarrier<PIPE_V>();
        Muls(l, l, -1.0f, R); PipeBarrier<PIPE_V>();
        Adds(l, l, 2.0f, R); PipeBarrier<PIPE_V>();
        Mul(a, a, l, R); PipeBarrier<PIPE_V>();
        Broadcast(br, a);
        Mul(o, o, br, F); Mul(o[F], o[F], br, F); PipeBarrier<PIPE_V>();
        Cast(result, o, RoundMode::CAST_NONE, 2 * F);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(out[h * OUT + core * 32U], result, DataCopyParams(R, 1, 0, 15));
        DataCopy(out[h * OUT + core * 32U + 16U], result[F], DataCopyParams(R, 1, 0, 15));
        if (h == 0U) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
    }
}

extern "C" int launch_dense_v4_split_q16_tree(
    void* stream, uint8_t* q, uint8_t* k, uint8_t* v,
    uint8_t* table, uint8_t* len, uint8_t* treeMask, uint8_t* work,
    uint8_t* out, uint8_t* zero, uint32_t capacity, uint32_t tableWidth) {
    if (!q || !k || !v || !table || !len || !treeMask || !work || !out || !zero ||
        !capacity || capacity > 65536U || !tableWidth || tableWidth > 65536U) return -1;
    split_q16_tree<<<SPLITS, nullptr, stream>>>(
        q, k, v, table, len, treeMask, work, zero, capacity, tableWidth);
    merge_q16_tree<<<SPLITS, nullptr, stream>>>(work, out);
    return 0;
}
