// SPDX-License-Identifier: Apache-2.0
// MiniCPM-o 5.5 Qwen3.5-MoE, TP4. Derived from qwen38_v2/csrc/v11_rope.cpp.
// The *frontend* constructs the canvas. This kernel never infers T/H/W from
// sequence length or reads the extra HF text/mask row. No Cube FP32 matmul.
#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr uint32_t D = 256, Q = 4, H = Q+1, W = H*D, CORES = 8;

// Guard padded graph positions as well as the address calculation. The caller
// must size its persistent table to cover the whole valid canvas, not one chunk.
__aicore__ inline uint32_t offset(int64_t p, uint32_t limit) {
    return (p >= 0 && p < static_cast<int64_t>(limit)) ? static_cast<uint32_t>(p)*64 : 0;
}

// R=1 for decode and tails, R=4 for aligned prefill. Five RMS reductions per
// token; [q0,g0,...,q3,g3,k,v] forms two interleaved strided DMA transfers.
template<uint32_t R>
__aicore__ inline void project(__gm__ uint8_t* inPtr, __gm__ uint8_t* qwPtr,
        __gm__ uint8_t* kwPtr, __gm__ uint8_t* csPtr, __gm__ uint8_t* posPtr,
        __gm__ uint8_t* qPtr, __gm__ uint8_t* kPtr, __gm__ uint8_t* vPtr,
        __gm__ uint8_t* gatePtr, uint32_t rows, uint32_t maxPos, uint32_t stride) {
    constexpr uint32_t N = R*H, B = R*W, P = ((N+7)/8)*8;
    constexpr uint32_t scratch = N*8 + P + P*8;
    static_assert(6*B + 2*W + 4*(2*B + W + N*128 + scratch + R*192) < 256*1024);
    GlobalTensor<half> in, qw, kw, q, k, v, gate;
    GlobalTensor<float> cs;
    GlobalTensor<int64_t> pos;
    in.SetGlobalBuffer((__gm__ half*)inPtr, rows*2*W);
    qw.SetGlobalBuffer((__gm__ half*)qwPtr, D);
    kw.SetGlobalBuffer((__gm__ half*)kwPtr, D);
    cs.SetGlobalBuffer((__gm__ float*)csPtr, maxPos*64);
    pos.SetGlobalBuffer((__gm__ int64_t*)posPtr, 2*stride+rows);
    q.SetGlobalBuffer((__gm__ half*)qPtr, rows*Q*D);
    k.SetGlobalBuffer((__gm__ half*)kPtr, rows*D);
    v.SetGlobalBuffer((__gm__ half*)vPtr, rows*D);
    gate.SetGlobalBuffer((__gm__ half*)gatePtr, rows*Q*D);
    TPipe pipe;
    TBuf<TPosition::VECIN> inputBuf, weightBuf, phaseBuf;
    TBuf<TPosition::VECOUT> outBuf;
    TBuf<TPosition::VECCALC> xBuf, sqBuf, wBuf, rotBuf, tmpBuf;
    pipe.InitBuffer(inputBuf, 4*B);
    pipe.InitBuffer(weightBuf, 2*W);
    pipe.InitBuffer(phaseBuf, 4*R*192);
    pipe.InitBuffer(outBuf, 2*B);
    pipe.InitBuffer(xBuf, 4*B);
    pipe.InitBuffer(sqBuf, 4*B);
    pipe.InitBuffer(wBuf, 4*W);
    pipe.InitBuffer(rotBuf, 4*N*128);
    pipe.InitBuffer(tmpBuf, 4*scratch);
    auto x16=inputBuf.Get<half>(), copy=x16[B], weight=weightBuf.Get<half>(), norm=outBuf.Get<half>();
    auto x=xBuf.Get<float>(), sq=sqBuf.Get<float>(), w=wBuf.Get<float>(), phase=phaseBuf.Get<float>();
    auto rot=rotBuf.Get<float>(), tmp=tmpBuf.Get<float>(), inv=tmp[N*8], br=inv[P];
    for (uint32_t i=0; i<Q; ++i) DataCopy(weight[i*D], qw, D);
    DataCopy(weight[Q*D], kw, D);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(w, weight, RoundMode::CAST_NONE, W); PipeBarrier<PIPE_V>();
    Adds(w, w, 1.0f, W);
    Duplicate<float>(inv, 0.0f, P);
    PipeBarrier<PIPE_V>();
    const uint32_t step = GetBlockNum()*R;
    for (uint32_t row=GetBlockIdx()*R; row<rows; row+=step) {
        DataCopy(x16, in[row*2*W], DataCopyParams(N,16,16,0));
        DataCopy(copy, in[row*2*W+D], DataCopyParams(N,16,16,0));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(x,x16,RoundMode::CAST_NONE,B); PipeBarrier<PIPE_V>();
        Mul(sq,x,x,B); PipeBarrier<PIPE_V>();
        // Same 4 x 64 followed by 4 tree as dav-m200 ReduceSum on D=256.
        #pragma unroll
        for (uint32_t h=0; h<N; ++h) WholeReduceSum<float>(tmp[h*8],sq[h*D],64,4,1,1,8);
        PipeBarrier<PIPE_V>();
        WholeReduceSum<float>(inv,tmp,4,N,1,1,1); PipeBarrier<PIPE_V>();
        Muls(inv,inv,1.0f/256,P); PipeBarrier<PIPE_V>();
        Adds(inv,inv,1.e-6f,P); PipeBarrier<PIPE_V>();
        // Correct the hardware rsqrt estimate before applying Gemma scales.
        Rsqrt(tmp,inv,P); PipeBarrier<PIPE_V>();
        Mul(br,tmp,tmp,P); PipeBarrier<PIPE_V>();
        Mul(br,br,inv,P); PipeBarrier<PIPE_V>();
        Muls(br,br,-0.5f,P); PipeBarrier<PIPE_V>();
        Adds(br,br,1.5f,P); PipeBarrier<PIPE_V>();
        Mul(inv,br,tmp,P); PipeBarrier<PIPE_V>();
        Brcb(br,inv,P/8,BrcbRepeatParams(1,8)); PipeBarrier<PIPE_V>();
        for (uint32_t j=0; j<D; j+=64)
            Mul(x[j],x[j],br,64,N,BinaryRepeatParams(1,1,0,32,32,1));
        PipeBarrier<PIPE_V>();
        for (uint32_t r=0; r<R; ++r) Mul(x[r*W],x[r*W],w,W);
        PipeBarrier<PIPE_V>();
        for (uint32_t r=0; r<R; ++r) {
            auto co=phase[r*192], si=co[32];
            uint32_t t=offset(pos.GetValue(row+r), maxPos);
            uint32_t h=stride ? offset(pos.GetValue(stride+row+r), maxPos) : t;
            uint32_t u=stride ? offset(pos.GetValue(2*stride+row+r), maxPos) : t;
            DataCopy(co,cs[t],64);
            if (h!=t) DataCopy(co[64],cs[h],64);
            if (u!=t) DataCopy(co[128],cs[u],64);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            // [11,11,10] = THW x 10 + TH, repeated in both cos and sin.
            // Two constant vector masks replace 64 scalar lane selections.
            uint64_t hmask[2] = {0x9249249292492492ULL,0};
            uint64_t umask[2] = {0x2492492424924924ULL,0};
            if (h!=t) {
                Muls(co,co[64],1.0f,hmask,1,UnaryRepeatParams(1,1,8,8));
                PipeBarrier<PIPE_V>();
            }
            if (u!=t) {
                Muls(co,co[128],1.0f,umask,1,UnaryRepeatParams(1,1,8,8));
                PipeBarrier<PIPE_V>();
            }
            const BinaryRepeatParams param(1,1,1,4,32,0);
            uint32_t a=r*W, b=r*H*32;
            Mul(rot[b],x[a],co,32,H,param);
            Mul(rot[b+N*32],x[a+32],si,32,H,param);
            Mul(rot[b+N*64],x[a+32],co,32,H,param);
            Mul(rot[b+N*96],x[a],si,32,H,param);
        }
        PipeBarrier<PIPE_V>();
        Sub(x,rot,rot[N*32],32,N,BinaryRepeatParams(1,1,1,32,4,4));
        Add(x[32],rot[N*64],rot[N*96],32,N,BinaryRepeatParams(1,1,1,32,4,4));
        PipeBarrier<PIPE_V>();
        Cast(norm,x,RoundMode::CAST_NONE,B);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(q[row*Q*D],norm,DataCopyParams(R,64,16,0));
        DataCopy(k[row*D],norm[Q*D],DataCopyParams(R,16,64,0));
        DataCopy(gate[row*Q*D],copy,DataCopyParams(R,64,16,0));
        DataCopy(v[row*D],copy[Q*D],DataCopyParams(R,16,64,0));
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}
} // namespace

extern "C" __global__ __aicore__ void o55_canvas_kernel(GM_ADDR in, GM_ADDR qw, GM_ADDR kw,
        GM_ADDR cs, GM_ADDR pos, GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR gate,
        uint32_t rows, uint32_t maxPos, uint32_t stride, uint32_t tile) {
    if (tile==4) project<4>(in,qw,kw,cs,pos,q,k,v,gate,rows,maxPos,stride);
    else project<1>(in,qw,kw,cs,pos,q,k,v,gate,rows,maxPos,stride);
}

extern "C" int launch_o55_canvas(void* stream, uint8_t* in, uint8_t* qw, uint8_t* kw,
        uint8_t* cs, uint8_t* pos, uint8_t* q, uint8_t* k, uint8_t* v, uint8_t* gate,
        uint32_t rows, uint32_t maxPos, uint32_t stride) {
    if (!in || !qw || !kw || !cs || !pos || !q || !k || !v || !gate || rows==0 ||
        rows>262144 || maxPos==0 || maxPos>1048576 || (stride && stride<rows) || stride>1048576) return -1;
    uint32_t tile = rows>=32 && rows%4==0 ? 4 : 1;
    uint32_t cores = rows/tile < CORES ? rows/tile : CORES;
    o55_canvas_kernel<<<cores,nullptr,stream>>>(in,qw,kw,cs,pos,q,k,v,gate,rows,maxPos,stride,tile);
    return 0;
}

// The gate belongs *after* attention, not in the QKV kernel. Preserve the
// sigmoid FP16 rounding point of the unquantized o_proj baseline.
extern "C" __global__ __aicore__ void o55_gate_kernel(GM_ADDR attnPtr, GM_ADDR gatePtr,
        GM_ADDR outPtr, uint32_t count, uint32_t tile) {
    GlobalTensor<half> attn, gate, out;
    attn.SetGlobalBuffer((__gm__ half*)attnPtr,count);
    gate.SetGlobalBuffer((__gm__ half*)gatePtr,count);
    out.SetGlobalBuffer((__gm__ half*)outPtr,count);
    TPipe pipe;
    TQue<QuePosition::VECIN,1> in;
    TQue<QuePosition::VECOUT,1> result;
    TBuf<TPosition::VECCALC> work;
    pipe.InitBuffer(in,1,4*tile);
    pipe.InitBuffer(result,1,2*tile);
    pipe.InitBuffer(work,12*tile);
    auto g=work.Get<float>(), r=g[tile], tmp=r[tile];
    for (uint32_t i=GetBlockIdx()*tile; i<count; i+=GetBlockNum()*tile) {
        auto pair=in.AllocTensor<half>();
        DataCopy(pair,attn[i],tile);
        DataCopy(pair[tile],gate[i],tile);
        in.EnQue(pair);
        pair=in.DeQue<half>();
        Cast(g,pair[tile],RoundMode::CAST_NONE,tile); PipeBarrier<PIPE_V>();
        Muls(g,g,-1.f,tile); PipeBarrier<PIPE_V>();
        Mins(g,g,40.f,tile); PipeBarrier<PIPE_V>();
        Maxs(g,g,-40.f,tile); PipeBarrier<PIPE_V>();
        Exp(g,g,tile); PipeBarrier<PIPE_V>();
        Adds(g,g,1.f,tile); PipeBarrier<PIPE_V>();
        // dav-m200 Reciprocal is an approximation (~2e-3 relative).
        // One Newton step r <- r*(2 - g*r) restores FP16 accuracy.
        Reciprocal(r,g,tile); PipeBarrier<PIPE_V>();
        Mul(tmp,g,r,tile); PipeBarrier<PIPE_V>();
        Muls(tmp,tmp,-1.f,tile); PipeBarrier<PIPE_V>();
        Adds(tmp,tmp,2.f,tile); PipeBarrier<PIPE_V>();
        Mul(g,r,tmp,tile); PipeBarrier<PIPE_V>();
        auto y=result.AllocTensor<half>();
        Cast(y,g,RoundMode::CAST_NONE,tile); PipeBarrier<PIPE_V>();
        Mul(y,pair,y,tile);
        in.FreeTensor(pair);
        result.EnQue(y);
        y=result.DeQue<half>();
        DataCopy(out[i],y,tile);
        result.FreeTensor(y);
    }
}

extern "C" int launch_o55_gate(void* stream, uint8_t* attn, uint8_t* gate, uint8_t* out, uint32_t rows) {
    if (!attn || !gate || !out || !rows || rows>262144) return -1;
    uint32_t tile = rows<8 ? 128 : (rows%4==0 && rows>=32 ? 4096 : 1024);
    o55_gate_kernel<<<CORES,nullptr,stream>>>(attn,gate,out,rows*1024,tile);
    return 0;
}
