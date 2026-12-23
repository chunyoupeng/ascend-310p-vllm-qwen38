// SPDX-License-Identifier: Apache-2.0
// Derived from qwen38_v2/csrc/v5_mm.cpp; Muse TP4 weights are directly
// format_cast([N,K],29).T; no padding of gate_up=9984 or QKV=1280.
#include "kernel_operator.h"
using namespace AscendC;
namespace {
constexpr uint32_t KT=1024, CORES=8;
static_assert((16+2*64)*6656 <= 1024*1024 && (32+2*64)*4992 <= 1024*1024);
static_assert((32+2*32)*6656 <= 1024*1024 && KT*64 <= 64*1024);

template <uint32_t NT>
__aicore__ inline void Fetch(LocalTensor<int8_t> stripe, GlobalTensor<int8_t> w,
                            uint32_t col, uint32_t k, uint32_t n) {
    // Consecutive cores read adjacent 2 KiB runs of the same physical K block.
    DataCopy(stripe, w[col * 32], DataCopyParams(k / 32, NT, n - NT, 0));
}

template <uint32_t MP, uint32_t NT>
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
        // int32 cannot overflow: 6656 * 128**2 < 2**27.
        Mmad(c, a, b, mm);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    }
}

template <uint32_t M, uint32_t NT>
__aicore__ inline void DequantT(LocalTensor<float> nd, LocalTensor<float> temp,
                               LocalTensor<float> ws, const float* xs, uint32_t order) {
    BinaryRepeatParams broadcast(1, 1, 1, NT/8, NT/8, 0);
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

template <uint32_t M, uint32_t MP, uint32_t NT>
__aicore__ inline void RunQ8NzMm(
    __gm__ uint8_t* xPtr, __gm__ uint8_t* wPtr, __gm__ uint8_t* wsPtr,
    __gm__ uint8_t* xsPtr, __gm__ uint8_t* outPtr,
    uint32_t k, uint32_t n, uint32_t order, uint32_t xsStride, uint32_t packed) {
    const uint32_t first = GetBlockIdx() * NT;
    // Last interleaved wave can contain just four stripes.
    constexpr uint32_t STEP = NT * CORES;
    const uint32_t tiles = (n - first + STEP - 1) / STEP;
    const uint32_t xsWords = xsStride == 8 ? (M * 8) : (((M + 7) / 8) * 8);
    GlobalTensor<int8_t> x, w;
    GlobalTensor<float> ws, xs;
    GlobalTensor<half> out;
    x.SetGlobalBuffer((__gm__ int8_t*)xPtr, (packed ? MP : M) * k);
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
    pipe.InitBuffer(w1Buf, 2 * NT * k);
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
    if (packed) {
        DataCopy(x1, x, MP * k);
    } else {
        // Scatter each ND row to its L1 NZ stripe. No aclop Identity or
        // format_cast task inside the graph. Padded M=8 rows are not stored.
        for (uint32_t row=0;row<M;++row)
            DataCopy(x1[row*32],x[row*k],DataCopyParams(k/32,1,0,MP-1));
    }
    Fetch<NT>(w1, w, first, k, n);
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
            Fetch<NT>(w1[NT * k - offset], w, col + STEP, k, n);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        }
        if (t > 0) WaitFlag<HardEvent::V_M>(EVENT_ID0);
        ProjectT<MP, NT>(c, a, b, x1, w1[offset], k);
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
        DequantT<M, NT>(nd, tmp, colScales[t * NT], tokenScale, order);
        if (t > 0) WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        Cast(y, nd, RoundMode::CAST_NONE, M * NT);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(out[col], y, DataCopyParams(M, NT / 16, 0, (n - NT) / 16));
        if (t + 1 < tiles) SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
}
} // namespace

extern "C" __global__ __aicore__ void muse_mm(
    __gm__ uint8_t* x, __gm__ uint8_t* w, __gm__ uint8_t* ws,
    __gm__ uint8_t* xs, __gm__ uint8_t* out,
    uint32_t m, uint32_t k, uint32_t n, uint32_t stride, uint32_t packed) {
    if (m == 8) RunQ8NzMm<8,16,64>(x,w,ws,xs,out,k,n,0,stride,packed);
    else if (m == 16) RunQ8NzMm<16,16,64>(x,w,ws,xs,out,k,n,0,stride,packed);
    // 32 x 6656 plus two 64 x 6656 panels would overflow L1 by 16 KiB.
    else if (k == 6656) RunQ8NzMm<32,32,32>(x,w,ws,xs,out,k,n,0,stride,packed);
    else RunQ8NzMm<32,32,64>(x,w,ws,xs,out,k,n,0,stride,packed);
}

static int launch_mm(void* stream, uint8_t* x, uint8_t* w,
    uint8_t* ws, uint8_t* xs, uint8_t* out,
    uint32_t m, uint32_t k, uint32_t n, uint32_t stride, uint32_t packed) {
    if (!x || !w || !ws || !xs || !out || (stride != 1 && stride != 8) ||
        (m != 8 && m != 16 && m != 32)) return -1;
    if (!((k == 6656 && (n == 9984 || n == 1280 || n == 1024)) ||
          ((k == 4992 || k == 1024) && n == 6656))) return -2;
    muse_mm<<<CORES,nullptr,stream>>>(x,w,ws,xs,out,m,k,n,stride,packed);
    return 0;
}

extern "C" int launch_muse_mm(void* stream, uint8_t* x, uint8_t* w,
    uint8_t* ws, uint8_t* xs, uint8_t* out,
    uint32_t m, uint32_t k, uint32_t n, uint32_t stride) {
    return launch_mm(stream,x,w,ws,xs,out,m,k,n,stride,1);
}

extern "C" int launch_muse_mm_nd(void* stream, uint8_t* x, uint8_t* w,
    uint8_t* ws, uint8_t* xs, uint8_t* out,
    uint32_t m, uint32_t k, uint32_t n, uint32_t stride) {
    return launch_mm(stream,x,w,ws,xs,out,m,k,n,stride,0);
}
