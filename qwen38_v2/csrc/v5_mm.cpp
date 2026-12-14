// SPDX-License-Identifier: Apache-2.0
// Opt-in Q8 TP4 W8A8 projections for 310P3 / dav-m200.
// patches/v5_mm.py selects order 0; the benchmark probes all three orders.
// x = NZ int8[K/32,16,32], first eight rows live. w = NZ int8[K/32,N,32]
// from format_cast(weight[N,K],29).T. xs = FP32[8,8][:,0], ws = FP32[N].
// No bias, padding in N, offset views, transposition copies or weight repack.
#include "kernel_operator.h"

using namespace AscendC;
namespace {
constexpr uint32_t M = 8, MP = 16, NT = 64, KT = 1024, CORES = 8;
constexpr uint32_t STEP = NT * CORES;

__aicore__ inline void Fetch(LocalTensor<int8_t> stripe, GlobalTensor<int8_t> w,
                            uint32_t col, uint32_t k, uint32_t n) {
    // Consecutive cores read adjacent 2 KiB runs of the same physical K block.
    DataCopy(stripe, w[col * 32], DataCopyParams(k / 32, NT, n - NT, 0));
}

__aicore__ inline void Project(LocalTensor<int32_t> c, LocalTensor<int8_t> a,
                              LocalTensor<int8_t> b, LocalTensor<int8_t> x,
                              LocalTensor<int8_t> stripe, uint32_t k) {
    // Load up to 128 fractals (64 KiB in L0B) per step. The actual K on
    // down_proj is 4352, so the last load is only 256. No rounded-up DMA.
    for (uint32_t p = 0; p < k; p += KT) {
        uint32_t width = k - p < KT ? k - p : KT;
        LoadData2DParams la(0, width / 32, 1, 0, 0, false, 0);
        LoadData2DParams lb(0, width * NT / 512, 1, 0, 0, false, 0);
        LoadData(a, x[p * MP], la);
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

__aicore__ inline void Dequant(LocalTensor<float> nd, LocalTensor<float> temp,
                              LocalTensor<float> ws, const float* xs, uint32_t order) {
    BinaryRepeatParams broadcast(1, 1, 1, 8, 8, 0);
    // Multiplication is not associative in FP32. The benchmark discriminates
    // all three orders against npu_quant_matmul; never select by speed.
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
} // namespace

extern "C" __global__ __aicore__ void q8_nz_mm(
    __gm__ uint8_t* xPtr, __gm__ uint8_t* wPtr, __gm__ uint8_t* wsPtr,
    __gm__ uint8_t* xsPtr, __gm__ uint8_t* outPtr,
    uint32_t k, uint32_t n, uint32_t order) {
    const uint32_t first = GetBlockIdx() * NT;
    const uint32_t tiles = n / STEP;
    GlobalTensor<int8_t> x, w;
    GlobalTensor<float> ws, xs;
    GlobalTensor<half> out;
    x.SetGlobalBuffer((__gm__ int8_t*)xPtr, MP * k);
    w.SetGlobalBuffer((__gm__ int8_t*)wPtr, n * k);
    ws.SetGlobalBuffer((__gm__ float*)wsPtr, n);
    xs.SetGlobalBuffer((__gm__ float*)xsPtr, M * 8);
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
    pipe.InitBuffer(w1Buf, 2 * NT * k);  // total L1 <= 720 KiB
    pipe.InitBuffer(aBuf, MP * KT);
    pipe.InitBuffer(bBuf, NT * KT);
    pipe.InitBuffer(cBuf, MP * NT * 4);
    pipe.InitBuffer(dotBuf, MP * NT * 4);
    pipe.InitBuffer(wsBuf, tiles * NT * 4);
    pipe.InitBuffer(xsBuf, M * 8 * 4);
    pipe.InitBuffer(tmpBuf, MP * NT * 4);
    pipe.InitBuffer(ndBuf, M * NT * 4);
    pipe.InitBuffer(outBuf, M * NT * 2);
    auto x1 = x1Buf.Get<int8_t>(), w1 = w1Buf.Get<int8_t>();
    auto a = aBuf.Get<int8_t>(), b = bBuf.Get<int8_t>();
    auto c = cBuf.Get<int32_t>(), dot = dotBuf.Get<int32_t>();
    auto rowScales = xsBuf.Get<float>(), colScales = wsBuf.Get<float>();
    auto tmp = tmpBuf.Get<float>(), nd = ndBuf.Get<float>();
    auto y = outBuf.Get<half>();

    DataCopy(rowScales, xs, M * 8);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    DataCopy(colScales, ws[first], DataCopyParams(tiles, NT / 8, (STEP - NT) / 8, 0));
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    DataCopy(x1, x, MP * k);
    Fetch(w1, w, first, k, n);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    float tokenScale[M];
    for (uint32_t i = 0; i < M; ++i) tokenScale[i] = rowScales.GetValue(i * 8);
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
        Project(c, a, b, x1, w1[offset], k);
        if (t + 2 < tiles) SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::M_V>(EVENT_ID0);
        WaitFlag<HardEvent::M_V>(EVENT_ID0);
        DataCopy(dot, c, DataCopyParams(1, NT / 16, 0, 0), opt);
        if (t + 1 < tiles) SetFlag<HardEvent::V_M>(EVENT_ID0);
        PipeBarrier<PIPE_V>();
        Cast(tmp, dot, RoundMode::CAST_NONE, MP * NT);
        PipeBarrier<PIPE_V>();
        // Unpack the live rows only, [4,16,16] -> [8,64] inside UB.
        for (uint32_t f = 0; f < NT / 16; ++f)
            DataCopy(nd[f * 16], tmp[f * MP * 16], DataCopyParams(M, 2, 0, NT / 8 - 2));
        PipeBarrier<PIPE_V>();
        Dequant(nd, tmp, colScales[t * NT], tokenScale, order);
        if (t > 0) WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        Cast(y, nd, RoundMode::CAST_NONE, M * NT);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(out[col], y, DataCopyParams(M, NT / 16, 0, (n - NT) / 16));
        if (t + 1 < tiles) SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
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
