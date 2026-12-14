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
