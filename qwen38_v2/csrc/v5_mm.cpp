// SPDX-License-Identifier: Apache-2.0
// Opt-in Q8 TP4 W8A8 projections for 310P3 / dav-m200.
// patches/v5_mm.py selects order 0; the benchmark probes all three orders.
// x = NZ int8[K/32,16,32], first eight rows live. w = NZ int8[K/32,N,32]
// from format_cast(weight[N,K],29).T. xs = FP32[8,8][:,0], ws = FP32[N].
// No bias, padding in N, offset views, transposition copies or weight repack.
#include "kernel_operator.h"

using namespace AscendC;
namespace {
constexpr uint32_t NT = 64, KT = 1024, CORES = 8;
constexpr uint32_t STEP = NT * CORES;
constexpr uint32_t W4_G = 128, W4_PACK = 2 * NT * 32, W4_UNPACK = 4 * NT * 32;
constexpr uint32_t W4_PAIR_PACK = 2 * W4_PACK, W4_PAIR_UNPACK = 2 * W4_UNPACK;

__aicore__ inline void Fetch(LocalTensor<int8_t> stripe, GlobalTensor<int8_t> w,
                            uint32_t col, uint32_t k, uint32_t n) {
    // Consecutive cores read adjacent 2 KiB runs of the same physical K block.
    DataCopy(stripe, w[col * 32], DataCopyParams(k / 32, NT, n - NT, 0));
}

template <uint32_t MP>
__aicore__ inline void ProjectT(LocalTensor<int32_t> c, LocalTensor<int8_t> a,
                               LocalTensor<int8_t> b, LocalTensor<int8_t> x,
                               LocalTensor<int8_t> stripe, uint32_t k) {
    constexpr uint32_t mF = MP / 16;
    for (uint32_t p = 0; p < k; p += KT) {
        uint32_t width = k - p < KT ? k - p : KT;
        uint32_t kF = width / 32;
        LoadData2DParams la(0, kF, mF, 0, 0, false, 0);
        LoadData2DParams lb(0, width * NT / 512, 1, 0, 0, false, 0);
        for (uint32_t mf = 0; mf < mF; ++mf) {
            LoadData(a[mf * kF * 512], x[p * MP + mf * 512], la);
        }
        LoadData(b, stripe[p * NT], lb);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
        MmadParams mm;
        mm.m = MP;
        mm.n = NT;
        mm.k = width;
        mm.cmatrixInitVal = p == 0;
        mm.cmatrixSource = false;
        // int32 cannot overflow: 5120 * 128**2 < 2**27.
        Mmad(c, a, b, mm);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    }
}

template <uint32_t M>
__aicore__ inline void DequantT(LocalTensor<float> nd, LocalTensor<float> temp,
                               LocalTensor<float> ws, const float* xs, uint32_t order) {
    BinaryRepeatParams broadcast(1, 1, 1, 8, 8, 0);
    if (order == 0) {
        Mul(nd, nd, ws, NT, M, broadcast);
        PipeBarrier<PIPE_V>();
    }
    for (uint32_t row = 0; row < M; ++row) {
        if (order == 2) Muls(temp[row * NT], ws, xs[row], NT);
        else Muls(nd[row * NT], nd[row * NT], xs[row], NT);
    }
    PipeBarrier<PIPE_V>();
    if (order == 1) Mul(nd, nd, ws, NT, M, broadcast);
    if (order == 2) Mul(nd, nd, temp, M * NT);
    PipeBarrier<PIPE_V>();
}

template <uint32_t M, uint32_t MP>
__aicore__ inline void RunQ8NzMm(
    __gm__ uint8_t* xPtr, __gm__ uint8_t* wPtr, __gm__ uint8_t* wsPtr,
    __gm__ uint8_t* xsPtr, __gm__ uint8_t* outPtr,
    uint32_t k, uint32_t n, uint32_t order, uint32_t xsStride) {
    const uint32_t first = GetBlockIdx() * NT;
    const uint32_t tiles = n / STEP;
    const uint32_t xsWords = xsStride == 8 ? (M * 8) : (((M + 7) / 8) * 8);
    GlobalTensor<int8_t> x, w;
    GlobalTensor<float> ws, xs;
    GlobalTensor<half> out;
    x.SetGlobalBuffer((__gm__ int8_t*)xPtr, MP * k);
    w.SetGlobalBuffer((__gm__ int8_t*)wPtr, n * k);
    ws.SetGlobalBuffer((__gm__ float*)wsPtr, n);
    xs.SetGlobalBuffer((__gm__ float*)xsPtr, xsWords);
    out.SetGlobalBuffer((__gm__ half*)outPtr, M * n);

    TPipe pipe;
    TBuf<TPosition::A1> x1Buf;
    TBuf<TPosition::B1> w1Buf;
    TBuf<TPosition::A2> aBuf;
    TBuf<TPosition::B2> bBuf;
    TBuf<TPosition::CO1> cBuf;
    TBuf<TPosition::CO2> dotBuf;
    TBuf<TPosition::VECIN> wsBuf, xsBuf;
    TBuf<TPosition::VECCALC> tmpBuf, ndBuf;
    TBuf<TPosition::VECOUT> outBuf;
    pipe.InitBuffer(x1Buf, MP * k);
    pipe.InitBuffer(w1Buf, 2 * NT * k);  // total L1 <= 800 KiB for MP=32
    pipe.InitBuffer(aBuf, MP * KT);
    pipe.InitBuffer(bBuf, NT * KT);
    pipe.InitBuffer(cBuf, MP * NT * 4);
    pipe.InitBuffer(dotBuf, MP * NT * 4);
    pipe.InitBuffer(wsBuf, tiles * NT * 4);
    pipe.InitBuffer(xsBuf, xsWords * 4);
    pipe.InitBuffer(tmpBuf, MP * NT * 4);
    pipe.InitBuffer(ndBuf, M * NT * 4);
    pipe.InitBuffer(outBuf, M * NT * 2);
    auto x1 = x1Buf.Get<int8_t>(), w1 = w1Buf.Get<int8_t>();
    auto a = aBuf.Get<int8_t>(), b = bBuf.Get<int8_t>();
    auto c = cBuf.Get<int32_t>(), dot = dotBuf.Get<int32_t>();
    auto rowScales = xsBuf.Get<float>(), colScales = wsBuf.Get<float>();
    auto tmp = tmpBuf.Get<float>(), nd = ndBuf.Get<float>();
    auto y = outBuf.Get<half>();

    DataCopy(rowScales, xs, xsWords);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    DataCopy(colScales, ws[first], DataCopyParams(tiles, NT / 8, (STEP - NT) / 8, 0));
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    DataCopy(x1, x, MP * k);
    Fetch(w1, w, first, k, n);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    float tokenScale[M];
    for (uint32_t i = 0; i < M; ++i) tokenScale[i] = rowScales.GetValue(i * xsStride);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    DataCopyEnhancedParams opt;
    opt.blockMode = BlockMode::BLOCK_MODE_MATRIX;
    for (uint32_t t = 0; t < tiles; ++t) {
        const uint32_t col = first + STEP * t;
        const uint32_t offset = (t & 1) * NT * k;
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        if (t + 1 < tiles) {
            if (t > 0) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            Fetch(w1[NT * k - offset], w, col + STEP, k, n);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        }
        if (t > 0) WaitFlag<HardEvent::V_M>(EVENT_ID0);
        ProjectT<MP>(c, a, b, x1, w1[offset], k);
        if (t + 2 < tiles) SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::M_V>(EVENT_ID0);
        WaitFlag<HardEvent::M_V>(EVENT_ID0);
        DataCopy(dot, c, DataCopyParams(1, (MP / 16) * (NT / 16), 0, 0), opt);
        if (t + 1 < tiles) SetFlag<HardEvent::V_M>(EVENT_ID0);
        PipeBarrier<PIPE_V>();
        Cast(tmp, dot, RoundMode::CAST_NONE, MP * NT);
        PipeBarrier<PIPE_V>();
        for (uint32_t f = 0; f < NT / 16; ++f)
            DataCopy(nd[f * 16], tmp[f * MP * 16], DataCopyParams(M, 2, 0, NT / 8 - 2));
        PipeBarrier<PIPE_V>();
        DequantT<M>(nd, tmp, colScales[t * NT], tokenScale, order);
        if (t > 0) WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        Cast(y, nd, RoundMode::CAST_NONE, M * NT);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(out[col], y, DataCopyParams(M, NT / 16, 0, (n - NT) / 16));
        if (t + 1 < tiles) SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
}
// Shift-free universal DaVinci V200 IEEE-754 FP16 exact INT4 unpack (2 groups = 8 KiB -> 16 KiB):
// Each packed uint8 byte b = ((q_hi + 8) << 4) | (q_lo + 8), q_lo/q_hi in [-8, +7].
// Unpacks 2 consecutive K-groups [4, NT, 32] uint8 -> [2, 4, NT, 32] int8 directly in FRACTAL_NZ order.
__aicore__ inline void UnpackW4PairToInt8(
    LocalTensor<int8_t> dstI8, LocalTensor<uint8_t> srcU8,
    LocalTensor<half> hB, LocalTensor<half> hTmp,
    LocalTensor<half> hUhi, LocalTensor<uint8_t> u8Tmp) {
    Cast(hB, srcU8, RoundMode::CAST_NONE, W4_PAIR_PACK);
    PipeBarrier<PIPE_V>();
    Muls(hTmp, hB, static_cast<half>(0.0625f), W4_PAIR_PACK);
    PipeBarrier<PIPE_V>();
    Adds(hTmp, hTmp, static_cast<half>(0.53125f), W4_PAIR_PACK);
    PipeBarrier<PIPE_V>();
    Cast(u8Tmp, hTmp, RoundMode::CAST_ROUND, W4_PAIR_PACK);
    PipeBarrier<PIPE_V>();
    Cast(hUhi, u8Tmp, RoundMode::CAST_NONE, W4_PAIR_PACK);
    PipeBarrier<PIPE_V>();
    Adds(hTmp, hUhi, static_cast<half>(-9.0f), W4_PAIR_PACK);
    Muls(hUhi, hUhi, static_cast<half>(-16.0f), W4_PAIR_PACK);
    PipeBarrier<PIPE_V>();
    Cast(dstI8[W4_PACK], hTmp, RoundMode::CAST_ROUND, W4_PACK);
    Cast(dstI8[3 * W4_PACK], hTmp[W4_PACK], RoundMode::CAST_ROUND, W4_PACK);
    PipeBarrier<PIPE_V>();
    Add(hTmp, hB, hUhi, W4_PAIR_PACK);
    PipeBarrier<PIPE_V>();
    Adds(hTmp, hTmp, static_cast<half>(8.0f), W4_PAIR_PACK);
    PipeBarrier<PIPE_V>();
    Cast(dstI8, hTmp, RoundMode::CAST_ROUND, W4_PACK);
    Cast(dstI8[2 * W4_PACK], hTmp[W4_PACK], RoundMode::CAST_ROUND, W4_PACK);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void FetchW4Pair(
    LocalTensor<uint8_t> dst, GlobalTensor<uint8_t> wPacked,
    uint32_t g0, uint32_t col, uint32_t n) {
    uint64_t base = static_cast<uint64_t>(g0) * 2ULL * n * 32ULL + static_cast<uint64_t>(col) * 32ULL;
    DataCopy(dst, wPacked[base], DataCopyParams(4, NT, n - NT, 0));
}

template <uint32_t MAX_M, uint32_t MP>
__aicore__ inline void RunW4G128NzMm(
    __gm__ uint8_t* xPtr, __gm__ uint8_t* wPtr, __gm__ uint8_t* wsPtr,
    __gm__ uint8_t* xsPtr, __gm__ uint8_t* outPtr,
    uint32_t validM, uint32_t k, uint32_t n, uint32_t xsStride,
    uint32_t rowBase, uint32_t xMpStride) {
    constexpr uint32_t mF = MP / 16;
    const uint32_t first = GetBlockIdx() * NT;
    const uint32_t tiles = n / STEP;
    const uint32_t groups = k / W4_G;
    const uint32_t pairsPerTile = groups / 2U;
    const uint32_t totalPairs = tiles * pairsPerTile;
    const uint32_t xsWords = xsStride == 8 ? (MAX_M * 8) : (((MAX_M + 7) / 8) * 8);

    GlobalTensor<int8_t> x;
    GlobalTensor<uint8_t> w;
    GlobalTensor<float> ws, xs;
    GlobalTensor<half> out;
    x.SetGlobalBuffer((__gm__ int8_t*)xPtr, static_cast<uint64_t>(xMpStride) * k);
    w.SetGlobalBuffer((__gm__ uint8_t*)wPtr, static_cast<uint64_t>(k / 2) * n);
    ws.SetGlobalBuffer((__gm__ float*)wsPtr, static_cast<uint64_t>(groups) * n);
    xs.SetGlobalBuffer((__gm__ float*)xsPtr + static_cast<uint64_t>(rowBase) * xsStride, xsWords);
    out.SetGlobalBuffer((__gm__ half*)outPtr + static_cast<uint64_t>(rowBase) * n, static_cast<uint64_t>(validM) * n);

    TPipe pipe;
    TBuf<TPosition::A1> x1Buf;
    TBuf<TPosition::B1> w1Buf;
    TBuf<TPosition::A2> aBuf;
    TBuf<TPosition::B2> bBuf;
    TBuf<TPosition::CO1> cBuf;
    TBuf<TPosition::CO2> dotBuf;
    TBuf<TPosition::VECIN> packBuf, wsBuf, xsBuf;
    TBuf<TPosition::VECCALC> hBBuf, hTmpBuf, hUhiBuf, u8TmpBuf, grpNdBuf, accNdBuf;
    TBuf<TPosition::VECOUT> unpkBuf, outBuf;

    pipe.InitBuffer(x1Buf, MP * k);               // <= 160 KiB L1
    pipe.InitBuffer(w1Buf, 2 * W4_PAIR_UNPACK);   // 32 KiB L1 (double-buffered 2-group pair)
    pipe.InitBuffer(aBuf, 2 * MP * W4_G);         // <= 8 KiB L0A
    pipe.InitBuffer(bBuf, W4_PAIR_UNPACK);        // 16 KiB L0B
    pipe.InitBuffer(cBuf, 2 * MP * NT * 4);       // <= 16 KiB L0C
    pipe.InitBuffer(dotBuf, 2 * MP * NT * 4);     // <= 16 KiB UB
    pipe.InitBuffer(packBuf, 2 * W4_PAIR_PACK);   // 16 KiB UB (double-buffered 2-group pair)
    pipe.InitBuffer(wsBuf, 2 * 40 * NT * 4);      // 20 KiB UB (double-buffered tile colScales)
    pipe.InitBuffer(xsBuf, xsWords * 4);          // <= 1 KiB UB
    pipe.InitBuffer(hBBuf, W4_PAIR_PACK * 2);     // 16 KiB UB
    pipe.InitBuffer(hTmpBuf, W4_PAIR_PACK * 2);   // 16 KiB UB
    pipe.InitBuffer(hUhiBuf, W4_PAIR_PACK * 2);   // 16 KiB UB
    pipe.InitBuffer(u8TmpBuf, W4_PAIR_PACK);      // 8 KiB UB
    pipe.InitBuffer(grpNdBuf, MAX_M * NT * 4);    // <= 8 KiB UB
    pipe.InitBuffer(accNdBuf, MAX_M * NT * 4);    // <= 8 KiB UB
    pipe.InitBuffer(unpkBuf, 2 * W4_PAIR_UNPACK); // 32 KiB UB (double-buffered 2-group pair)
    pipe.InitBuffer(outBuf, MAX_M * NT * 2);      // <= 4 KiB UB (total UB <= 161 / 256 KiB)

    auto x1 = x1Buf.Get<int8_t>();
    auto w1 = w1Buf.Get<int8_t>();
    auto a = aBuf.Get<int8_t>();
    auto b = bBuf.Get<int8_t>();
    auto c = cBuf.Get<int32_t>();
    auto dot = dotBuf.Get<int32_t>();
    auto pack = packBuf.Get<uint8_t>();
    auto unpk = unpkBuf.Get<int8_t>();
    auto colScales = wsBuf.Get<float>();
    auto rowScales = xsBuf.Get<float>();
    auto hB = hBBuf.Get<half>();
    auto hTmp = hTmpBuf.Get<half>();
    auto hUhi = hUhiBuf.Get<half>();
    auto u8Tmp = u8TmpBuf.Get<uint8_t>();
    auto grpNd = grpNdBuf.Get<float>();
    auto accNd = accNdBuf.Get<float>();
    auto y = outBuf.Get<half>();

    DataCopy(rowScales, xs, xsWords);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    if (xMpStride == MP && rowBase == 0) {
        DataCopy(x1, x, MP * k);
    } else {
        DataCopy(x1, x[static_cast<uint64_t>(rowBase) * 32ULL], DataCopyParams(k / 32, MP, xMpStride - MP, 0));
    }
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    DataCopy(colScales, ws[first], DataCopyParams(groups, NT / 8, (n - NT) / 8, 0));
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);

    FetchW4Pair(pack, w, 0, first, n);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    FetchW4Pair(pack[W4_PAIR_PACK], w, 2, first, n);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    float tokenScale[MAX_M];
    for (uint32_t i = 0; i < MAX_M; ++i) {
        tokenScale[i] = i < validM ? rowScales.GetValue(i * xsStride) : 0.0f;
    }

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    UnpackW4PairToInt8(unpk, pack, hB, hTmp, hUhi, u8Tmp);
    if (totalPairs > 2U) SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(w1, unpk, W4_PAIR_UNPACK);
    SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
    if (totalPairs > 2U) SetFlag<HardEvent::MTE3_V>(EVENT_ID0);

    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

    DataCopyEnhancedParams opt;
    opt.blockMode = BlockMode::BLOCK_MODE_MATRIX;
    UnaryRepeatParams unpackDot(1, 1, NT / 8, 2);
    BinaryRepeatParams broadcast(1, 1, 1, 8, 8, 0);
    LoadData2DParams la(0, W4_G / 32, mF, 0, 0, false, 0);
    LoadData2DParams lb(0, (W4_G * NT) / 512, 1, 0, 0, false, 0);
    MmadParams mm;
    mm.m = MP;
    mm.n = NT;
    mm.k = W4_G;
    mm.cmatrixInitVal = true;
    mm.cmatrixSource = false;

    for (uint32_t p = 0; p < totalPairs; ++p) {
        const uint32_t t = p / pairsPerTile;
        const uint32_t gp = p % pairsPerTile;
        const uint32_t g0 = gp * 2U;
        const uint32_t col = first + STEP * t;
        const uint32_t slot = p & 1U;
        const uint32_t nextSlot = 1U - slot;
        const auto evSlot = slot ? EVENT_ID1 : EVENT_ID0;
        const auto evNext = nextSlot ? EVENT_ID1 : EVENT_ID0;

        if (gp == 0U) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            if (t + 1U < tiles) {
                if (t >= 1U) WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                DataCopy(colScales[((t + 1U) & 1U) * 40U * NT], ws[col + STEP],
                         DataCopyParams(groups, NT / 8, (n - NT) / 8, 0));
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            }
        }

        // 1. Issue Cube (MTE1 + 2x Mmad) for pair p asynchronously while PIPE_V unpacks pair p + 1.
        WaitFlag<HardEvent::MTE3_MTE1>(evSlot);
        if (p > 0U) WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        for (uint32_t sub = 0; sub < 2U; ++sub) {
            const uint32_t g = g0 + sub;
            for (uint32_t mf = 0; mf < mF; ++mf) {
                LoadData(a[(sub * mF + mf) * (W4_G / 32) * 512],
                         x1[(g * W4_G) * MP + mf * 512], la);
            }
            LoadData(b[sub * W4_UNPACK], w1[slot * W4_PAIR_UNPACK + sub * W4_UNPACK], lb);
        }
        if (p + 2U < totalPairs) SetFlag<HardEvent::MTE1_MTE3>(evSlot);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
        if (p > 0U) WaitFlag<HardEvent::V_M>(EVENT_ID0);
        Mmad(c, a, b, mm);
        Mmad(c[MP * NT], a[MP * W4_G], b[W4_UNPACK], mm);
        if (p + 1U < totalPairs) SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        SetFlag<HardEvent::M_V>(EVENT_ID0);

        // 2. Overlap MTE2 prefetch (p + 2) & PIPE_V unpack + MTE3 stage (p + 1) with Cube (p).
        if (p + 2U < totalPairs) {
            WaitFlag<HardEvent::V_MTE2>(evSlot);
            const uint32_t p2 = p + 2U;
            const uint32_t t2 = p2 / pairsPerTile;
            const uint32_t g2 = (p2 % pairsPerTile) * 2U;
            FetchW4Pair(pack[slot * W4_PAIR_PACK], w, g2, first + STEP * t2, n);
            SetFlag<HardEvent::MTE2_V>(evSlot);
        }
        if (p + 1U < totalPairs) {
            WaitFlag<HardEvent::MTE2_V>(evNext);
            if (p >= 1U) WaitFlag<HardEvent::MTE3_V>(evNext);
            UnpackW4PairToInt8(unpk[nextSlot * W4_PAIR_UNPACK], pack[nextSlot * W4_PAIR_PACK],
                               hB, hTmp, hUhi, u8Tmp);
            if (p + 3U < totalPairs) SetFlag<HardEvent::V_MTE2>(evNext);
            SetFlag<HardEvent::V_MTE3>(evNext);
            WaitFlag<HardEvent::V_MTE3>(evNext);
            if (p >= 1U) WaitFlag<HardEvent::MTE1_MTE3>(evNext);
            DataCopy(w1[nextSlot * W4_PAIR_UNPACK], unpk[nextSlot * W4_PAIR_UNPACK], W4_PAIR_UNPACK);
            SetFlag<HardEvent::MTE3_MTE1>(evNext);
            if (p + 3U < totalPairs) SetFlag<HardEvent::MTE3_V>(evNext);
        }

        // 3. Drain pair p L0C -> CO2 and fuse int32->float + NZ->ND unpack + group-scale accumulation.
        if (gp == 0U) {
            Duplicate<float>(accNd, 0.0f, MAX_M * NT);
            PipeBarrier<PIPE_V>();
        }
        WaitFlag<HardEvent::M_V>(EVENT_ID0);
        DataCopy(dot, c, DataCopyParams(1, 2U * mF * (NT / 16), 0, 0), opt);
        if (p + 1U < totalPairs) SetFlag<HardEvent::V_M>(EVENT_ID0);
        PipeBarrier<PIPE_V>();

        const uint32_t wsTileOff = (t & 1U) * 40U * NT;
        for (uint32_t sub = 0; sub < 2U; ++sub) {
            const uint32_t dotBase = sub * MP * NT;
            for (uint32_t f = 0; f < NT / 16; ++f) {
                Cast(grpNd[f * 16], dot[dotBase + f * MP * 16],
                     RoundMode::CAST_NONE, 16, MAX_M, unpackDot);
            }
            PipeBarrier<PIPE_V>();
            Mul(grpNd, grpNd, colScales[wsTileOff + (g0 + sub) * NT], NT, MAX_M, broadcast);
            PipeBarrier<PIPE_V>();
            Add(accNd, accNd, grpNd, MAX_M * NT);
            PipeBarrier<PIPE_V>();
        }

        if (gp + 1U == pairsPerTile) {
            if (t + 2U < tiles) SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
            for (uint32_t row = 0; row < MAX_M; ++row) {
                Muls(accNd[row * NT], accNd[row * NT], tokenScale[row], NT);
            }
            PipeBarrier<PIPE_V>();
            if (t > 0U) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
            Cast(y, accNd, RoundMode::CAST_NONE, MAX_M * NT);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            DataCopy(out[col], y, DataCopyParams(validM, NT / 16, 0, (n - NT) / 16));
            if (t + 1U < tiles) SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        }
    }
}
} // namespace

extern "C" __global__ __aicore__ void q8_nz_mm(
    __gm__ uint8_t* xPtr, __gm__ uint8_t* wPtr, __gm__ uint8_t* wsPtr,
    __gm__ uint8_t* xsPtr, __gm__ uint8_t* outPtr,
    uint32_t k, uint32_t n, uint32_t order) {
    RunQ8NzMm<8, 16>(xPtr, wPtr, wsPtr, xsPtr, outPtr, k, n, order, 8);
}

extern "C" __global__ __aicore__ void q16_nz_mm(
    __gm__ uint8_t* xPtr, __gm__ uint8_t* wPtr, __gm__ uint8_t* wsPtr,
    __gm__ uint8_t* xsPtr, __gm__ uint8_t* outPtr,
    uint32_t k, uint32_t n, uint32_t order) {
    RunQ8NzMm<16, 16>(xPtr, wPtr, wsPtr, xsPtr, outPtr, k, n, order, 8);
}

extern "C" __global__ __aicore__ void q8_nz_mm_ex(
    __gm__ uint8_t* xPtr, __gm__ uint8_t* wPtr, __gm__ uint8_t* wsPtr,
    __gm__ uint8_t* xsPtr, __gm__ uint8_t* outPtr,
    uint32_t m, uint32_t k, uint32_t n, uint32_t order, uint32_t xsStride) {
    if (m == 8) RunQ8NzMm<8, 16>(xPtr, wPtr, wsPtr, xsPtr, outPtr, k, n, order, xsStride);
    else if (m == 16) RunQ8NzMm<16, 16>(xPtr, wPtr, wsPtr, xsPtr, outPtr, k, n, order, xsStride);
    else if (m == 32) RunQ8NzMm<32, 32>(xPtr, wPtr, wsPtr, xsPtr, outPtr, k, n, order, xsStride);
}

extern "C" __global__ __aicore__ void q4_g128_nz_mm(
    __gm__ uint8_t* xPtr, __gm__ uint8_t* wPtr, __gm__ uint8_t* wsPtr,
    __gm__ uint8_t* xsPtr, __gm__ uint8_t* outPtr,
    uint32_t validM, uint32_t chunkMode, uint32_t k, uint32_t n,
    uint32_t xsStride, uint32_t rowBase, uint32_t xMpStride) {
    if (chunkMode == 8) {
        RunW4G128NzMm<8, 16>(xPtr, wPtr, wsPtr, xsPtr, outPtr, validM, k, n, xsStride, rowBase, xMpStride);
    } else if (chunkMode == 16) {
        RunW4G128NzMm<16, 16>(xPtr, wPtr, wsPtr, xsPtr, outPtr, validM, k, n, xsStride, rowBase, xMpStride);
    } else {
        RunW4G128NzMm<32, 32>(xPtr, wPtr, wsPtr, xsPtr, outPtr, validM, k, n, xsStride, rowBase, xMpStride);
    }
}

extern "C" int launch_dense_v5_mm(void* stream, uint8_t* x, uint8_t* w,
                                  uint8_t* ws, uint8_t* xs, uint8_t* out,
                                  uint32_t k, uint32_t n, uint32_t order) {
    if (!x || !w || !ws || !xs || !out || order > 2) return -1;
    if (!((k == 5120 && (n == 8704 || n == 4096 || n == 3584)) ||
          ((k == 4352 || k == 1536) && n == 5120))) return -2;
    q8_nz_mm<<<CORES, nullptr, stream>>>(x, w, ws, xs, out, k, n, order);
    return 0;
}

extern "C" int launch_dense_v5_mm_q16(void* stream, uint8_t* x, uint8_t* w,
                                      uint8_t* ws, uint8_t* xs, uint8_t* out,
                                      uint32_t k, uint32_t n, uint32_t order) {
    if (!x || !w || !ws || !xs || !out || order > 2) return -1;
    if (!((k == 5120 && (n == 8704 || n == 4096 || n == 3584)) ||
          ((k == 4352 || k == 1536) && n == 5120))) return -2;
    q16_nz_mm<<<CORES, nullptr, stream>>>(x, w, ws, xs, out, k, n, order);
    return 0;
}

extern "C" int launch_dense_v5_mm_ex(void* stream, uint8_t* x, uint8_t* w,
                                     uint8_t* ws, uint8_t* xs, uint8_t* out,
                                     uint32_t m, uint32_t k, uint32_t n,
                                     uint32_t order, uint32_t xsStride) {
    if (!x || !w || !ws || !xs || !out || order > 2) return -1;
    if (!(m == 8 || m == 16 || m == 32) || !(xsStride == 1 || xsStride == 8)) return -1;
    if (!((k == 5120 && (n == 8704 || n == 4096 || n == 3584)) ||
          ((k == 4352 || k == 1536) && n == 5120))) return -2;
    q8_nz_mm_ex<<<CORES, nullptr, stream>>>(x, w, ws, xs, out, m, k, n, order, xsStride);
    return 0;
}

extern "C" int launch_dense_v5_w4a8_mm(void* stream, uint8_t* x, uint8_t* w,
                                       uint8_t* ws, uint8_t* xs, uint8_t* out,
                                       uint32_t m, uint32_t k, uint32_t n,
                                       uint32_t xsStride) {
    if (!x || !w || !ws || !xs || !out || !m || m > 65536U) return -1;
    if (!(xsStride == 1 || xsStride == 8)) return -1;
    // Strictly 64-layer MLP shapes ONLY (gate_up [5120,8704], down [4352,5120]).
    if (!((k == 5120 && n == 8704) || (k == 4352 && n == 5120))) return -2;
    const uint32_t xMpStride = ((m + 15U) / 16U) * 16U;
    if (m == 8 || m == 16 || m == 32) {
        q4_g128_nz_mm<<<CORES, nullptr, stream>>>(x, w, ws, xs, out, m, m, k, n, xsStride, 0, xMpStride);
        return 0;
    }
    for (uint32_t rowBase = 0; rowBase < m; rowBase += 32U) {
        const uint32_t validM = (m - rowBase) < 32U ? (m - rowBase) : 32U;
        const uint32_t chunkMode = validM <= 8U ? 8U : (validM <= 16U ? 16U : 32U);
        q4_g128_nz_mm<<<CORES, nullptr, stream>>>(x, w, ws, xs, out, validM, chunkMode, k, n, xsStride, rowBase, xMpStride);
    }
    return 0;
}
