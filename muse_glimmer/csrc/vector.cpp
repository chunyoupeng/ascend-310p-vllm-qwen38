// SPDX-License-Identifier: Apache-2.0
// Muse Glimmer TP4, dav-m200. All reductions and transcendental ops in FP32.
#include "kernel_operator.h"
using namespace AscendC;
namespace {
constexpr uint32_t H=6656, D=128, Q=8*D, W=Q+2*D, N=Q+D, TILE=4096;
constexpr uint32_t CORES=8, LIMIT=131072;
static_assert(H*20 + 2048 < 256*1024 && TILE*16 < 256*1024);

__aicore__ inline void ReadFence() {
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
}
__aicore__ inline void WriteFence() {
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
}
// VRSQRT is approximate on dav-m200. Two FP32 Newton iterations keep
// subnormal-variance post norms and high-amplitude QK within FP16 roundoff.
__aicore__ inline void InvSqrt(LocalTensor<float> x, LocalTensor<float> tmp, uint32_t n) {
    auto y=tmp[16];
    Rsqrt(y,x,n); PipeBarrier<PIPE_V>();
    for (uint32_t i=0;i<2;++i) {
        Mul(tmp,y,y,n); PipeBarrier<PIPE_V>();
        Mul(tmp,tmp,x,n); PipeBarrier<PIPE_V>();
        Muls(tmp,tmp,-0.5f,n); PipeBarrier<PIPE_V>();
        Adds(tmp,tmp,1.5f,n); PipeBarrier<PIPE_V>();
        Mul(y,y,tmp,n); PipeBarrier<PIPE_V>();
    }
    DataCopy(x,y,n); PipeBarrier<PIPE_V>();
}
// x := 1 / (1 + exp(x)); refine VREC twice for FP32 softcap.
__aicore__ inline void Logistic(LocalTensor<float> x, LocalTensor<float> tmp, uint32_t n) {
    Mins(x,x,40.0f,n); PipeBarrier<PIPE_V>();
    Maxs(x,x,-40.0f,n); PipeBarrier<PIPE_V>();
    Exp(x,x,n); PipeBarrier<PIPE_V>();
    Adds(x,x,1.0f,n); PipeBarrier<PIPE_V>();
    Reciprocal(tmp,x,n); PipeBarrier<PIPE_V>();
    auto err=tmp[TILE];
    for (uint32_t i=0;i<2;++i) {
        Mul(err,x,tmp,n); PipeBarrier<PIPE_V>();
        Muls(err,err,-1.0f,n); PipeBarrier<PIPE_V>();
        Adds(err,err,2.0f,n); PipeBarrier<PIPE_V>();
        Mul(tmp,tmp,err,n); PipeBarrier<PIPE_V>();
    }
    DataCopy(x,tmp,n); PipeBarrier<PIPE_V>();
}
}

extern "C" __global__ __aicore__ void muse_qk(
    __gm__ uint8_t* input, __gm__ uint8_t* rope, __gm__ uint8_t* qPtr,
    __gm__ uint8_t* kPtr, __gm__ uint8_t* vPtr, uint32_t rows, float scale, float eps) {
    GlobalTensor<half> qkv, cs, q, k, v;
    qkv.SetGlobalBuffer((__gm__ half*)input,rows*W);
    if (rope) cs.SetGlobalBuffer((__gm__ half*)rope,rows*D);
    q.SetGlobalBuffer((__gm__ half*)qPtr,rows*Q);
    k.SetGlobalBuffer((__gm__ half*)kPtr,rows*D);
    v.SetGlobalBuffer((__gm__ half*)vPtr,rows*D);
    TPipe pipe;
    TBuf<TPosition::VECIN> in;
    TBuf<TPosition::VECCALC> work;
    TBuf<TPosition::VECOUT> out;
    pipe.InitBuffer(in,(W+D)*2);
    pipe.InitBuffer(work,(N*3+D+256)*4);
    pipe.InitBuffer(out,N*2);
    auto data=in.Get<half>(), y=out.Get<half>();
    auto x=work.Get<float>(), tmp=x[N], other=tmp[N], co=other[N], si=co[64];
    auto part=co[D], inv=part[80], br=inv[16];
    for (uint32_t row=GetBlockIdx();row<rows;row+=CORES) {
        DataCopy(data,qkv[row*W],W);
        if (rope) DataCopy(data[W],cs[row*D],D);
        ReadFence();
        Cast(x,data,RoundMode::CAST_NONE,N);
        if (rope) Cast(co,data[W],RoundMode::CAST_NONE,D);
        Duplicate<float>(inv,0.0f,16); PipeBarrier<PIPE_V>();
        Mul(tmp,x,x,N); PipeBarrier<PIPE_V>();
        #pragma unroll
        for (uint32_t h=0;h<9;++h) WholeReduceSum<float>(part[h*8],tmp[h*D],64,2,1,1,8);
        PipeBarrier<PIPE_V>();
        WholeReduceSum<float>(inv,part,2,9,1,1,1); PipeBarrier<PIPE_V>();
        Muls(inv,inv,1.0f/D,16); PipeBarrier<PIPE_V>();
        Adds(inv,inv,eps,16); PipeBarrier<PIPE_V>();
        InvSqrt(inv,part,16); PipeBarrier<PIPE_V>();
        Brcb(br,inv,2,BrcbRepeatParams(1,8)); PipeBarrier<PIPE_V>();
        for (uint32_t j=0;j<D;j+=64)
            Mul(x[j],x[j],br,64,9,BinaryRepeatParams(1,1,0,16,16,1));
        PipeBarrier<PIPE_V>();
        // Preserve the FP16 norm and pre-scale boundaries in the upstream model.
        Cast(y,x,RoundMode::CAST_NONE,N); PipeBarrier<PIPE_V>();
        Cast(x,y,RoundMode::CAST_NONE,Q); PipeBarrier<PIPE_V>();
        Muls(x,x,scale,Q); PipeBarrier<PIPE_V>();
        Cast(y,x,RoundMode::CAST_NONE,Q); PipeBarrier<PIPE_V>();
        if (rope) {
            Cast(x,y,RoundMode::CAST_NONE,N); PipeBarrier<PIPE_V>();
            const BinaryRepeatParams p(1,1,1,16,16,0);
            Mul(tmp,x,co,64,9,p);
            Mul(tmp[64],x[64],co,64,9,p);
            Mul(other,x[64],si,64,9,p);
            Mul(other[64],x,si,64,9,p); PipeBarrier<PIPE_V>();
            // _apply_neox computes the two products as FP16 tensors before
            // adding them. Preserve these rounding points: a single FP32
            // rotation followed by FP16 rounding changes dynamic-quant bins.
            // Reuse data[0:N], leaving the original V at data[N] untouched.
            Cast(y,tmp,RoundMode::CAST_NONE,N);
            Cast(data,other,RoundMode::CAST_NONE,N); PipeBarrier<PIPE_V>();
            const BinaryRepeatParams pp(1,1,1,8,8,8);
            Sub(y,y,data,64,9,pp);
            Add(y[64],y[64],data[64],64,9,pp); PipeBarrier<PIPE_V>();
        }
        WriteFence();
        DataCopy(q[row*Q],y,Q);
        DataCopy(k[row*D],y[Q],D);
        DataCopy(v[row*D],data[N],D);
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" __global__ __aicore__ void muse_rms(
    __gm__ uint8_t* input, __gm__ uint8_t* weight, __gm__ uint8_t* residual,
    __gm__ uint8_t* output, uint32_t rows, float eps, float offset) {
    GlobalTensor<half> src, w, res, dst;
    src.SetGlobalBuffer((__gm__ half*)input,rows*H);
    dst.SetGlobalBuffer((__gm__ half*)output,rows*H);
    if (weight) w.SetGlobalBuffer((__gm__ half*)weight,H);
    if (residual) res.SetGlobalBuffer((__gm__ half*)residual,rows*H);
    TPipe pipe;
    TBuf<TPosition::VECIN> in;
    TBuf<TPosition::VECCALC> work;
    TBuf<TPosition::VECOUT> out;
    pipe.InitBuffer(in,2*H*2);
    pipe.InitBuffer(work,(3*H+512)*4);
    pipe.InitBuffer(out,H*2);
    auto data=in.Get<half>(), y=out.Get<half>();
    auto x=work.Get<float>(), tmp=x[H], gamma=tmp[H], scratch=gamma[H], inv=scratch[256];
    if (weight) {
        DataCopy(data,w,H); ReadFence();
        Cast(gamma,data,RoundMode::CAST_NONE,H); PipeBarrier<PIPE_V>();
        Adds(gamma,gamma,offset,H); PipeBarrier<PIPE_ALL>();
    }
    for (uint32_t row=GetBlockIdx();row<rows;row+=CORES) {
        DataCopy(data,src[row*H],H);
        if (residual) DataCopy(data[H],res[row*H],H);
        ReadFence();
        Cast(x,data,RoundMode::CAST_NONE,H); PipeBarrier<PIPE_V>();
        Mul(tmp,x,x,H); PipeBarrier<PIPE_V>();
        ReduceSum<float>(inv,tmp,scratch,H); PipeBarrier<PIPE_V>();
        Muls(inv,inv,1.0f/H,8); PipeBarrier<PIPE_V>();
        Adds(inv,inv,eps,8); PipeBarrier<PIPE_V>();
        InvSqrt(inv,scratch,8);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        Muls(x,x,inv.GetValue(0),H); PipeBarrier<PIPE_V>();
        if (weight) { Mul(x,x,gamma,H); PipeBarrier<PIPE_V>(); }
        Cast(y,x,RoundMode::CAST_NONE,H); PipeBarrier<PIPE_V>();
        if (residual) Add(y,y,data[H],H);
        WriteFence();
        DataCopy(dst[row*H],y,H);
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" __global__ __aicore__ void muse_gate(
    __gm__ uint8_t* input, __gm__ uint8_t* gate, __gm__ uint8_t* output, uint32_t rows) {
    GlobalTensor<half> src, g, dst;
    src.SetGlobalBuffer((__gm__ half*)input,rows*Q);
    g.SetGlobalBuffer((__gm__ half*)gate,rows*Q);
    dst.SetGlobalBuffer((__gm__ half*)output,rows*Q);
    TPipe pipe;
    TBuf<TPosition::VECIN> in;
    TBuf<TPosition::VECCALC> work;
    TBuf<TPosition::VECOUT> out;
    pipe.InitBuffer(in,Q*4);
    pipe.InitBuffer(work,(TILE+2*Q)*4);
    pipe.InitBuffer(out,Q*2);
    auto data=in.Get<half>(), y=out.Get<half>();
    auto x=work.Get<float>();
    for (uint32_t row=GetBlockIdx();row<rows;row+=CORES) {
        DataCopy(data,src[row*Q],Q);
        DataCopy(data[Q],g[row*Q],Q); ReadFence();
        Cast(x,data[Q],RoundMode::CAST_NONE,Q); PipeBarrier<PIPE_V>();
        Muls(x,x,-1.0f,Q); PipeBarrier<PIPE_V>();
        Logistic(x,x[Q],Q);
        Cast(y,x,RoundMode::CAST_NONE,Q); PipeBarrier<PIPE_V>();
        Mul(y,y,data,Q); WriteFence();
        DataCopy(dst[row*Q],y,Q);
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" __global__ __aicore__ void muse_softcap(
    __gm__ uint8_t* input, __gm__ uint8_t* output, uint32_t size) {
    GlobalTensor<float> src,dst;
    src.SetGlobalBuffer((__gm__ float*)input,size);
    dst.SetGlobalBuffer((__gm__ float*)output,size);
    TPipe pipe;
    TBuf<TPosition::VECCALC> work;
    pipe.InitBuffer(work,3*TILE*4);
    auto x=work.Get<float>();
    for (uint32_t i=GetBlockIdx()*TILE;i<size;i+=CORES*TILE) {
        uint32_t n=size-i<TILE ? size-i : TILE;
        DataCopy(x,src[i],n); ReadFence();
        // cap * tanh(multiplier * x / cap) = 40 * sigmoid(2 * multiplier * x / 20) - 20
        Muls(x,x,-0.019611613513818404f,n); PipeBarrier<PIPE_V>();
        Logistic(x,x[TILE],n);
        Muls(x,x,40.0f,n); PipeBarrier<PIPE_V>();
        Adds(x,x,-20.0f,n); WriteFence();
        DataCopy(dst[i],x,n);
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" int launch_muse_qk(void* s, uint8_t* x, uint8_t* cs, uint8_t* q,
    uint8_t* k, uint8_t* v, uint32_t rows, float scale, float eps) {
    if (!x || !q || !k || !v || !rows || rows>LIMIT || !(eps>0)) return -1;
    muse_qk<<<CORES,nullptr,s>>>(x,cs,q,k,v,rows,scale,eps);
    return 0;
}
extern "C" int launch_muse_rms(void* s, uint8_t* x, uint8_t* w, uint8_t* res,
    uint8_t* y, uint32_t rows, float eps, float offset) {
    if (!x || !y || !rows || rows>LIMIT || !(eps>0)) return -1;
    muse_rms<<<CORES,nullptr,s>>>(x,w,res,y,rows,eps,offset);
    return 0;
}
extern "C" int launch_muse_gate(void* s, uint8_t* x, uint8_t* g, uint8_t* y, uint32_t rows) {
    if (!x || !g || !y || !rows || rows>LIMIT) return -1;
    muse_gate<<<CORES,nullptr,s>>>(x,g,y,rows);
    return 0;
}
extern "C" int launch_muse_softcap(void* s, uint8_t* x, uint8_t* y, uint32_t size) {
    if (!x || !y || !size || size%8 || size>0x7fffffff) return -1;
    muse_softcap<<<CORES,nullptr,s>>>(x,y,size);
    return 0;
}
