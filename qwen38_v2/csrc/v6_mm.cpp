// SPDX-License-Identifier: Apache-2.0
// Standalone 310P3 Q8 W8A8 projection experiment, not a runtime override.
// Same storage as v5_mm.cpp: x NZ[K/32,16,32], w NZ[K/32,N,32],
// ws float[N], xs float[8,8][:,0]. Output ND half[8,N], including down/out
// whose SHM all_reduce already consumes this layout without conversion.
#include "kernel_operator.h"

using namespace AscendC;
namespace {
constexpr uint32_t M = 8, MP = 16, NT = 128, KT = 512, CORES = 8;
constexpr uint32_t SLOT = NT * KT;  // one full L0B, 128 INT8 fractals

// Instead of fetching all K for 64 columns, stream 4 KiB bursts for 128
// columns. Each L1 slot is exactly one Mmad's worth of weights. The last
// gate_up tile has 64 columns/core and the last down slice has K=256.
__aicore__ inline void Fetch(LocalTensor<int8_t> slot, GlobalTensor<int8_t> w,
                            uint32_t col, uint32_t p, uint32_t cols,
                            uint32_t depth, uint32_t n) {
    DataCopy(slot, w[p * n + col * 32], DataCopyParams(depth / 32, cols, n - cols, 0));
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
}

template <uint32_t LIVE_M>
__aicore__ inline void Epilogue(LocalTensor<half> y, LocalTensor<float> nd,
                               LocalTensor<int32_t> dot, LocalTensor<float> ws,
                               const float* xs, uint32_t cols, bool reuse) {
    // Fuse the conversion with the [cols/16,16,16] -> [LIVE_M,cols] unpack:
    // each repeat reads 16 int32 values and skips the padded rows entirely.
    UnaryRepeatParams unpack(1, 1, cols / 8, 2);
    for (uint32_t f = 0; f < cols / 16; ++f)
        Cast(nd[f * 16], dot[f * MP * 16], RoundMode::CAST_NONE, 16, LIVE_M, unpack);
    PipeBarrier<PIPE_V>();
    // Preserve v5 order 0, including both FP32 roundings before FP16.
    BinaryRepeatParams broadcast(1, 1, 1, cols / 8, cols / 8, 0);
    for (uint32_t j = 0; j < cols; j += 64)
        Mul(nd[j], nd[j], ws[j], 64, LIVE_M, broadcast);
    PipeBarrier<PIPE_V>();
    for (uint32_t r = 0; r < LIVE_M; ++r)
        Muls(nd[r * cols], nd[r * cols], xs[r], cols);
    PipeBarrier<PIPE_V>();
    if (reuse) WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    Cast(y, nd, RoundMode::CAST_NONE, LIVE_M * cols);
}

template <uint32_t LIVE_M>
__aicore__ inline void q_nz_stream_mm_impl(
    __gm__ uint8_t* xPtr, __gm__ uint8_t* wPtr, __gm__ uint8_t* wsPtr,
    __gm__ uint8_t* xsPtr, __gm__ uint8_t* outPtr, uint32_t k, uint32_t n) {
    const uint32_t span = n / CORES, first = GetBlockIdx() * span;
    GlobalTensor<int8_t> x, w;
    GlobalTensor<float> ws, xs;
    GlobalTensor<half> out;
    x.SetGlobalBuffer((__gm__ int8_t*)xPtr, MP * k);
    w.SetGlobalBuffer((__gm__ int8_t*)wPtr, n * k);
    ws.SetGlobalBuffer((__gm__ float*)wsPtr, n);
    xs.SetGlobalBuffer((__gm__ float*)xsPtr, LIVE_M * 8);
    out.SetGlobalBuffer((__gm__ half*)outPtr, LIVE_M * n);

    TPipe pipe;
    TBuf<TPosition::A1> x1Buf;
    TBuf<TPosition::B1> w1Buf;
    TBuf<TPosition::A2> aBuf;
    TBuf<TPosition::B2> bBuf;
    TBuf<TPosition::CO1> cBuf;
    TBuf<TPosition::CO2> dotBuf;
    TBuf<TPosition::VECIN> wsBuf, xsBuf;
    TBuf<TPosition::VECCALC> ndBuf;
    TBuf<TPosition::VECOUT> outBuf;
    pipe.InitBuffer(x1Buf, MP * k);
    pipe.InitBuffer(w1Buf, 2 * SLOT); // L1 <= 80 KiB + 128 KiB
    pipe.InitBuffer(aBuf, MP * KT);
    pipe.InitBuffer(bBuf, SLOT);
    pipe.InitBuffer(cBuf, MP * NT * 4);
    pipe.InitBuffer(dotBuf, MP * NT * 4);
    pipe.InitBuffer(wsBuf, span * 4);
    pipe.InitBuffer(xsBuf, LIVE_M * 8 * 4);
    pipe.InitBuffer(ndBuf, LIVE_M * NT * 4);
    pipe.InitBuffer(outBuf, LIVE_M * NT * 2);
    auto x1 = x1Buf.Get<int8_t>(), w1 = w1Buf.Get<int8_t>();
    auto a = aBuf.Get<int8_t>(), b = bBuf.Get<int8_t>();
    auto c = cBuf.Get<int32_t>(), dot = dotBuf.Get<int32_t>();
    auto rowScales = xsBuf.Get<float>(), colScales = wsBuf.Get<float>();
    auto nd = ndBuf.Get<float>();
    auto y = outBuf.Get<half>();

    DataCopy(rowScales, xs, LIVE_M * 8);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    DataCopy(colScales, ws[first], span);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    DataCopy(x1, x, MP * k);
    Fetch(w1, w, first, 0, NT, KT, n);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    float tokenScale[LIVE_M];
    for (uint32_t i = 0; i < LIVE_M; ++i) tokenScale[i] = rowScales.GetValue(i * 8);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    DataCopyEnhancedParams opt;
    opt.blockMode = BlockMode::BLOCK_MODE_MATRIX;
    const uint32_t chunks = ((span + NT - 1) / NT) * ((k + KT - 1) / KT);
    uint32_t chunk = 0;
    for (uint32_t t = 0; t < span; t += NT) {
        const uint32_t cols = span - t < NT ? span - t : NT;
        for (uint32_t p = 0; p < k; p += KT, ++chunk) {
            const uint32_t depth = k - p < KT ? k - p : KT;
            const uint32_t offset = (chunk & 1) * SLOT;
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            if (chunk + 1 < chunks) {
                const uint32_t nextT = p + KT < k ? t : t + NT;
                const uint32_t nextP = p + KT < k ? p + KT : 0;
                if (chunk) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                Fetch(w1[SLOT - offset], w, first + nextT, nextP,
                      span - nextT < NT ? span - nextT : NT,
                      k - nextP < KT ? k - nextP : KT, n);
            }
            if (chunk) WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            LoadData2DParams la(0, depth / 32, 1, 0, 0, false, 0);
            LoadData2DParams lb(0, depth * cols / 512, 1, 0, 0, false, 0);
            LoadData(a, x1[p * MP], la);
            LoadData(b, w1[offset], lb);
            if (chunk + 2 < chunks) SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            if (t && !p) WaitFlag<HardEvent::V_M>(EVENT_ID0);
            MmadParams mm;
            mm.m = MP;
            mm.n = cols;
            mm.k = depth;
            mm.cmatrixInitVal = p == 0;
            mm.cmatrixSource = false;
            Mmad(c, a, b, mm);
            if (chunk + 1 < chunks) SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        }
        SetFlag<HardEvent::M_V>(EVENT_ID0);
        WaitFlag<HardEvent::M_V>(EVENT_ID0);
        DataCopy(dot, c, DataCopyParams(1, cols / 16, 0, 0), opt);
        if (t + NT < span) SetFlag<HardEvent::V_M>(EVENT_ID0);
        PipeBarrier<PIPE_V>();
        Epilogue<LIVE_M>(y, nd, dot, colScales[t], tokenScale, cols, t != 0);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(out[first + t], y, DataCopyParams(LIVE_M, cols / 16, 0, (n - cols) / 16));
        if (t + NT < span) SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
}
} // namespace

extern "C" __global__ __aicore__ void q8_nz_stream_mm(
    __gm__ uint8_t* xPtr, __gm__ uint8_t* wPtr, __gm__ uint8_t* wsPtr,
    __gm__ uint8_t* xsPtr, __gm__ uint8_t* outPtr, uint32_t k, uint32_t n) {
    q_nz_stream_mm_impl<M>(xPtr, wPtr, wsPtr, xsPtr, outPtr, k, n);
}

extern "C" __global__ __aicore__ void q16_nz_stream_mm(
    __gm__ uint8_t* xPtr, __gm__ uint8_t* wPtr, __gm__ uint8_t* wsPtr,
    __gm__ uint8_t* xsPtr, __gm__ uint8_t* outPtr, uint32_t k, uint32_t n) {
    q_nz_stream_mm_impl<MP>(xPtr, wPtr, wsPtr, xsPtr, outPtr, k, n);
}

extern "C" int launch_dense_v6_mm(void* stream, uint8_t* x, uint8_t* w,
                                  uint8_t* ws, uint8_t* xs, uint8_t* out,
                                  uint32_t k, uint32_t n, uint32_t order) {
    if (!x || !w || !ws || !xs || !out || order != 0) return -1;
    if (!((k == 5120 && (n == 8704 || n == 4096)) ||
          ((k == 4352 || k == 1536) && n == 5120))) return -2;
    q8_nz_stream_mm<<<CORES, nullptr, stream>>>(x, w, ws, xs, out, k, n);
    return 0;
}

extern "C" int launch_dense_v6_mm_q16(void* stream, uint8_t* x, uint8_t* w,
                                      uint8_t* ws, uint8_t* xs, uint8_t* out,
                                      uint32_t k, uint32_t n, uint32_t order) {
    if (!x || !w || !ws || !xs || !out || order != 0) return -1;
    if (!((k == 5120 && (n == 8704 || n == 4096)) ||
          ((k == 4352 || k == 1536) && n == 5120))) return -2;
    q16_nz_stream_mm<<<CORES, nullptr, stream>>>(x, w, ws, xs, out, k, n);
    return 0;
}
