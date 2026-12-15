// SPDX-License-Identifier: Apache-2.0
// dav-m200: FP16 full attention + gate -> dynamic INT8 activation and FP32
// per-token scale. Qwen3.8 TP4 large rows only; one complete group per DMA.
#include "kernel_operator.h"
using namespace AscendC;
namespace {
constexpr uint32_t D = 1536, R = 8, N = R*D, STEP = R*8;
using Input = TQue<QuePosition::VECIN, 2>;
__aicore__ inline void Fetch(Input& queue, GlobalTensor<half> attn, GlobalTensor<half> gate,
                            uint32_t row) {
    auto pair = queue.AllocTensor<half>();
    DataCopy(pair, attn[row*D], N);
    DataCopy(pair[N], gate[row*D], N);
    queue.EnQue(pair);
}
}

extern "C" __global__ __aicore__ void v11_attn_gate_kernel(
    __gm__ uint8_t* attnPtr, __gm__ uint8_t* gatePtr, __gm__ uint8_t* quantPtr,
    __gm__ uint8_t* scalePtr, uint32_t rows, uint32_t nz) {
    GlobalTensor<half> attn, gate;
    GlobalTensor<int8_t> quant;
    GlobalTensor<float> scales;
    attn.SetGlobalBuffer((__gm__ half*)attnPtr, rows*D);
    gate.SetGlobalBuffer((__gm__ half*)gatePtr, rows*D);
    quant.SetGlobalBuffer((__gm__ int8_t*)quantPtr, rows*D);
    scales.SetGlobalBuffer((__gm__ float*)scalePtr, rows);
    TPipe pipe;
    Input in;
    TQue<QuePosition::VECOUT, 2> out;
    TBuf<TPosition::VECCALC> data, scratch, halfBuf;
    pipe.InitBuffer(in, 2, 2*N*2);
    pipe.InitBuffer(out, 2, N);
    pipe.InitBuffer(data, (2*N+64)*4);
    pipe.InitBuffer(halfBuf, N*2);
    pipe.InitBuffer(scratch, 512*4);
    auto x = data.Get<float>(), g = x[N+64], tmp = scratch.Get<float>();
    auto peak = tmp[400], sc = peak[32];
    auto x16 = halfBuf.Get<half>();
    const uint32_t first = GetBlockIdx()*R;
    Fetch(in, attn, gate, first);
    for (uint32_t row=first; row<rows; row+=STEP) {
        if (row+STEP<rows) Fetch(in, attn, gate, row+STEP);
        auto pair = in.DeQue<half>();
        Cast(g, pair[N], RoundMode::CAST_NONE, N);
        Cast(x, pair, RoundMode::CAST_NONE, N);
        in.FreeTensor(pair);
        PipeBarrier<PIPE_V>();
        Muls(g, g, -1.0f, N); PipeBarrier<PIPE_V>();
        Mins(g, g, 40.0f, N); PipeBarrier<PIPE_V>();
        Maxs(g, g, -40.0f, N); PipeBarrier<PIPE_V>();
        Exp(g, g, N); PipeBarrier<PIPE_V>();
        Adds(g, g, 1.0f, N); PipeBarrier<PIPE_V>();
        Reciprocal(g, g, N); PipeBarrier<PIPE_V>();
        Mul(x, x, g, N); PipeBarrier<PIPE_V>();
        Abs(g, x, N); PipeBarrier<PIPE_V>();
        // vcmax emits (peak, index) pairs. Ignore the odd index lanes when
        // merging the 24 partial maxima per row into 8 per-token maxima.
        WholeReduceMax<float>(tmp, g, 64, N/64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        uint64_t mask[2] = {0x555555555555ULL, 0};
        WholeReduceMax<float>(peak, tmp, mask, R, 1, 1, 6);
        SetFlag<HardEvent::V_S>(EVENT_ID2);
        WaitFlag<HardEvent::V_S>(EVENT_ID2);
        for (uint32_t j=0; j<R; ++j) {
            float a = peak.GetValue(j*2);
            sc.SetValue(j, a > 0.0f ? a*(1.0f/127.0f) : 0.0f);
            Muls(x[j*D], x[j*D], a > 0.0f ? 127.0f/a : 0.0f, D);
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
        DataCopy(scales[row], sc, R);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
        PipeBarrier<PIPE_V>();
        // For finite gates and attention, |x| <= 127 plus FP32 roundoff.
        // The next half value above 127 is 127.0625, so the v5 clamp to
        // +/-127 before this half cast cannot change any stored bit.
        Cast(x16, x, RoundMode::CAST_NONE, N); PipeBarrier<PIPE_V>();
        auto y = out.AllocTensor<int8_t>();
        if (nz) {
            for (uint32_t j=0; j<R; ++j)
                Cast(y[j*32], x16[j*D], RoundMode::CAST_ROUND,
                     128, D/128, UnaryRepeatParams(R, 1, R*4, 8));
        } else Cast(y, x16, RoundMode::CAST_ROUND, N);
        out.EnQue(y);
        y = out.DeQue<int8_t>();
        if (nz) DataCopy(quant[row*32], y, DataCopyParams(D/32, R, 0, rows-R));
        else DataCopy(quant[row*D], y, N);
        out.FreeTensor(y);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
    }
}

extern "C" int launch_full_attn_v11_gate(void* stream, uint8_t* attn, uint8_t* gate,
    uint8_t* q, uint8_t* scales, uint32_t rows, uint32_t dim, uint32_t emitQuant,
    uint32_t nz, uint32_t stride) {
    if (!attn || !gate || !q || !scales || dim!=D || emitQuant!=1 || nz>1 || stride!=1 ||
        (rows!=1792 && rows!=2048 && rows!=3584 && rows!=4096)) return -1;
    v11_attn_gate_kernel<<<8,nullptr,stream>>>(attn, gate, q, scales, rows, nz);
    return 0;
}
