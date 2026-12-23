// SPDX-License-Identifier: Apache-2.0
// Muse TP4 prefill, derived from the v11_dense4 PairQuant reduction tree.
// A double-buffered pair instead of four rows makes room for FP32 VREC
// refinement and the FP16 SwiGLU activation boundary on 4992-wide shards.
#include "kernel_operator.h"
using namespace AscendC;
namespace {
constexpr uint32_t F=4992, TILE=2;
using In=TQue<QuePosition::VECIN,2>;
using Out=TQue<QuePosition::VECOUT,2>;
using Scratch=TBuf<TPosition::VECCALC>;
static_assert(F%128==0 && (2*4*TILE + 2*TILE + 3*8)*F + 2112 <= 256*1024);
// D/64=78: pad to 96 pairs then reduce three groups of 32 maxima.
template<uint32_t D>
struct PairQuant {
    Out output;
    Scratch work, maximum, scales;
    GlobalTensor<int8_t> q;
    GlobalTensor<float> scale;
    uint32_t m;

    __aicore__ inline void Init(TPipe &pipe, __gm__ uint8_t *qp, __gm__ uint8_t *sp,
                                uint32_t rows) {
        static_assert(D == F);
        m = rows;
        pipe.InitBuffer(output, 2, TILE * D);
        pipe.InitBuffer(work, 512 * 4);
        pipe.InitBuffer(maximum, 32);
        pipe.InitBuffer(scales, 32);
        q.SetGlobalBuffer((__gm__ int8_t *)qp, m * D);
        scale.SetGlobalBuffer((__gm__ float *)sp, m);
    }

    __aicore__ inline void Pair(LocalTensor<int8_t> dst, LocalTensor<float> x,
                               LocalTensor<float> scratch, uint32_t row) {
        auto peaks = maximum.Get<float>();
        auto wk = work.Get<float>();
        auto halfL = scratch.ReinterpretCast<half>();
        uint64_t even[2] = {0x5555555555555555ULL, 0};
        uint64_t last[2] = {0x15, 0};
        Abs(scratch, x, 2*D);
        Duplicate<float>(wk[128], 0.0f, 64);
        Duplicate<float>(wk[320], 0.0f, 64);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(wk, scratch, 64, D/64, 1, 1, 8, ReduceOrder::ORDER_VALUE_INDEX);
        WholeReduceMax(wk[192], scratch[D], 64, D/64, 1, 1, 8, ReduceOrder::ORDER_VALUE_INDEX);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(wk[384], wk, even, 3, 1, 1, 8, ReduceOrder::ORDER_VALUE_INDEX);
        WholeReduceMax(wk[392], wk[192], even, 3, 1, 1, 8, ReduceOrder::ORDER_VALUE_INDEX);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(peaks, wk[384], last, 2, 1, 1, 1, ReduceOrder::ORDER_VALUE_INDEX);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (uint32_t j=0;j<2;++j) {
            const float peak = peaks.GetValue(2*j);
            const float s = peak > 0 ? peak * (1.0f / 127.0f) : 0.0f;
            const float inv = peak > 0 ? 127.0f / peak : 0.0f;
            scales.Get<float>().SetValue(row % 8+j, s);
            Muls(x[D*j], x[D*j], inv, D);
        }
        PipeBarrier<PIPE_V>();
        Cast(halfL, x, RoundMode::CAST_NONE, 2*D);
        PipeBarrier<PIPE_V>();
        // For finite model activations abs(x) <= peak. The two rounded
        // FP32 operations above cannot produce abs(x * inv) >= 127.001,
        // so explicit +/-127 clipping cannot affect the rounded INT8.
        for (uint32_t j = 0; j < 2; ++j) {
            Cast(dst[(row % TILE + j) * 32], halfL[j * D], RoundMode::CAST_ROUND, 128,
                 D / 128, UnaryRepeatParams(TILE, 1, 4 * TILE, 8));
        }
    }

    __aicore__ inline void Store(LocalTensor<int8_t> dst, uint32_t base) {
        output.EnQue(dst);
        auto tile = output.DeQue<int8_t>();
        if (base % 8 == 8-TILE) {
            SetFlag<HardEvent::S_MTE3>(EVENT_ID3);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
            DataCopy(scale[base - (8-TILE)], scales.Get<float>(), 8);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
        }
        DataCopy(q[base * 32], tile, DataCopyParams(D / 32, TILE, 0, m - TILE));
        output.FreeTensor(tile);
        if (base % 8 == 8-TILE) WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
    }
};

__aicore__ inline void LoadGu(In &input, GlobalTensor<half> gu, uint32_t base, uint32_t rows) {
    auto buf=input.AllocTensor<half>();
    DataCopy(buf,gu[base*16],DataCopyParams(2*F/16,TILE,rows-TILE,0));
    input.EnQue(buf);
}
__aicore__ inline void GuPair(LocalTensor<float> dst, LocalTensor<half> in, uint32_t channel) {
    for (uint32_t j=0;j<TILE;++j)
        Cast(dst[j*F],in[j*16 + channel*TILE*F],RoundMode::CAST_NONE,
             64,F/64,UnaryRepeatParams(1,TILE,8,4*TILE));
}
} // namespace

extern "C" __global__ __aicore__ void muse_swiglu(
        __gm__ uint8_t *gp, __gm__ uint8_t *qp, __gm__ uint8_t *sp, uint32_t rows) {
    GlobalTensor<half> gu;
    gu.SetGlobalBuffer((__gm__ half *)gp,rows*2*F);
    TPipe pipe;
    In input;
    Scratch gate,tmp,recip;
    PairQuant<F> quant;
    quant.Init(pipe,qp,sp,rows);
    pipe.InitBuffer(input,2,TILE*4*F);
    pipe.InitBuffer(gate,8*F);
    pipe.InitBuffer(tmp,8*F);
    pipe.InitBuffer(recip,8*F);
    auto val=gate.Get<float>(), t=tmp.Get<float>(), r=recip.Get<float>();
    auto halfVal=recip.Get<half>();
    const uint32_t first=GetBlockIdx()*8;
    LoadGu(input,gu,first,rows);
    for (uint32_t group=first;group<rows;group+=64) {
        for (uint32_t base=group;base<group+8;base+=TILE) {
            const uint32_t next=(base+TILE<group+8) ? base+TILE : group+64;
            if (next<rows) LoadGu(input,gu,next,rows);
            auto in=input.DeQue<half>();
            auto q=quant.output.AllocTensor<int8_t>();
            GuPair(val,in,0); PipeBarrier<PIPE_V>();
            Muls(t,val,-1.0f,2*F); PipeBarrier<PIPE_V>();
            Mins(t,t,40.0f,2*F); PipeBarrier<PIPE_V>();
            Exp(t,t,2*F); PipeBarrier<PIPE_V>();
            Adds(t,t,1.0f,2*F); PipeBarrier<PIPE_V>();
            Reciprocal(r,t,2*F); PipeBarrier<PIPE_V>();
            Mul(t,t,r,2*F); PipeBarrier<PIPE_V>();
            Muls(t,t,-1.0f,2*F); PipeBarrier<PIPE_V>();
            Adds(t,t,2.0f,2*F); PipeBarrier<PIPE_V>();
            Mul(r,r,t,2*F); PipeBarrier<PIPE_V>();
            Mul(val,val,r,2*F); PipeBarrier<PIPE_V>();
            GuPair(t,in,1); PipeBarrier<PIPE_V>();
            input.FreeTensor(in);
            Mul(val,val,t,2*F); PipeBarrier<PIPE_V>();
            Cast(halfVal,val,RoundMode::CAST_NONE,2*F); PipeBarrier<PIPE_V>();
            Cast(val,halfVal,RoundMode::CAST_NONE,2*F); PipeBarrier<PIPE_V>();
            quant.Pair(q,val,t,base);
            quant.Store(q,base);
        }
    }
}

extern "C" int launch_muse_swiglu(void* stream,uint8_t* gu,uint8_t* q,uint8_t* scales,uint32_t rows) {
    if (!gu || !q || !scales || rows<64 || rows>4096 || rows%64) return -1;
    muse_swiglu<<<8,nullptr,stream>>>(gu,q,scales,rows);
    return 0;
}
