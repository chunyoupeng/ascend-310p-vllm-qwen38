// SPDX-License-Identifier: Apache-2.0
// Optional replacement DSO: retain the exact v5 exports and fallback, except
// group four full-attention rows for Q=4096/3584 and the TP4 text geometry.
#define launch_full_attn_qkv_rmsnorm_mrope_fp16 launch_full_attn_qkv_rmsnorm_mrope_v5
#include "dense_attn_27b_ascendc_310p.cpp"
#undef launch_full_attn_qkv_rmsnorm_mrope_fp16

using namespace AscendC;

extern "C" __global__ __aicore__ void v11_qkv_rope(
    __gm__ uint8_t* qkvPtr, __gm__ uint8_t* qwPtr, __gm__ uint8_t* kwPtr,
    __gm__ uint8_t* csPtr, __gm__ uint8_t* posPtr, __gm__ uint8_t* qPtr,
    __gm__ uint8_t* kPtr, __gm__ uint8_t* vPtr, __gm__ uint8_t* gPtr,
    uint32_t rows, uint32_t maxPos, float eps, uint32_t mrope, uint32_t interleaved,
    uint32_t s0, uint32_t s1, uint32_t s2) {
    constexpr uint32_t D=256, R=4, H=7, N=H*R, W=H*D, B=N*D;
    GlobalTensor<half> input, qw, kw, cs, q, k, v, gate;
    GlobalTensor<int64_t> pos;
    input.SetGlobalBuffer((__gm__ half*)qkvPtr, rows*2*W);
    qw.SetGlobalBuffer((__gm__ half*)qwPtr,D);
    kw.SetGlobalBuffer((__gm__ half*)kwPtr,D);
    cs.SetGlobalBuffer((__gm__ half*)csPtr,maxPos*64);
    pos.SetGlobalBuffer((__gm__ int64_t*)posPtr,rows*(mrope?3:1));
    q.SetGlobalBuffer((__gm__ half*)qPtr,rows*6*D);
    k.SetGlobalBuffer((__gm__ half*)kPtr,rows*D);
    v.SetGlobalBuffer((__gm__ half*)vPtr,rows*D);
    gate.SetGlobalBuffer((__gm__ half*)gPtr,rows*6*D);
    TPipe pipe;
    TBuf<TPosition::VECIN> inputBuf, weightBuf;
    TBuf<TPosition::VECOUT> outBuf;
    TBuf<TPosition::VECCALC> xBuf, sqBuf, wBuf, rotBuf, tmpBuf, csBuf;
    TQue<QuePosition::VECIN,1> csQ;
    pipe.InitBuffer(inputBuf, 2*B*2);
    pipe.InitBuffer(weightBuf, W*2);
    pipe.InitBuffer(outBuf, B*2);
    pipe.InitBuffer(xBuf, B*4);
    pipe.InitBuffer(sqBuf, B*4);
    pipe.InitBuffer(wBuf, W*4);
    pipe.InitBuffer(rotBuf, N*128*4);
    pipe.InitBuffer(tmpBuf, 640*4);
    pipe.InitBuffer(csBuf, (3+R)*64*4);
    pipe.InitBuffer(csQ, 1, 64*2);
    auto x16=inputBuf.Get<half>(), copy=x16[B], weight=weightBuf.Get<half>(), norm=outBuf.Get<half>();
    auto x=xBuf.Get<float>(), sq=sqBuf.Get<float>(), w=wBuf.Get<float>();
    auto rot=rotBuf.Get<float>(), tmp=tmpBuf.Get<float>(), inv=tmp[256], br=inv[32];
    auto c0=csBuf.Get<float>(), c1=c0[64], c2=c1[64], cosine=c2[64], sine=cosine[R*32];
    for (uint32_t i=0;i<6;++i) DataCopy(weight[i*D],qw,D);
    DataCopy(weight[6*D],kw,D);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(w,weight,RoundMode::CAST_NONE,W); PipeBarrier<PIPE_V>();
    Adds(w,w,1.0f,W);
    Duplicate<float>(inv,0.0f,32);
    PipeBarrier<PIPE_V>();
    for(uint32_t row=GetBlockIdx()*R;row<rows;row+=8*R) {
        // Alternating [Q,gate] six times, then [K,V] for each token.
        DataCopy(x16,input[row*2*W],DataCopyParams(N,16,16,0));
        DataCopy(copy,input[row*2*W+D],DataCopyParams(N,16,16,0));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(x,x16,RoundMode::CAST_NONE,B); PipeBarrier<PIPE_V>();
        Mul(sq,x,x,B); PipeBarrier<PIPE_V>();
        // Same [4 x 64] then [4] FP32 reduction tree as dav-m200 ReduceSum.
        #pragma unroll
        for (uint32_t h=0;h<N;++h) WholeReduceSum<float>(tmp[h*8],sq[h*D],64,4,1,1,8);
        PipeBarrier<PIPE_V>();
        WholeReduceSum<float>(inv,tmp,4,N,1,1,1); PipeBarrier<PIPE_V>();
        Muls(inv,inv,1.0f/256,32); PipeBarrier<PIPE_V>();
        Adds(inv,inv,eps,32); PipeBarrier<PIPE_V>();
        Rsqrt(inv,inv,32); PipeBarrier<PIPE_V>();
        Brcb(br,inv,4,BrcbRepeatParams(1,8)); PipeBarrier<PIPE_V>();
        for(uint32_t j=0;j<256;j+=64)
            Mul(x[j],x[j],br,64,N,BinaryRepeatParams(1,1,0,32,32,1));
        PipeBarrier<PIPE_V>();
        for(uint32_t r=0;r<R;++r) Mul(x[r*W],x[r*W],w,W);
        PipeBarrier<PIPE_V>();
        for(uint32_t r=0;r<R;++r) {
            int64_t p0=pos.GetValue(row+r);
            int64_t p1=mrope?pos.GetValue(rows+row+r):p0;
            int64_t p2=mrope?pos.GetValue(2*rows+row+r):p0;
            auto co=cosine[r*32], si=sine[r*32];
            LoadCosSinF32(cs,csQ,c0,c1,c2,co,si,p0,p1,p2,64,maxPos,mrope,interleaved,s0,s1,s2);
            const BinaryRepeatParams param(1,1,1,4,32,0);
            uint32_t a=r*W, b=r*H*32;
            Mul(rot[b],x[a],co,32,H,param);
            Mul(rot[b+N*32],x[a+32],si,32,H,param);
            Mul(rot[b+N*64],x[a+32],co,32,H,param);
            Mul(rot[b+N*96],x[a],si,32,H,param);
            PipeBarrier<PIPE_V>();
        }
        Sub(x,rot,rot[N*32],32,N,BinaryRepeatParams(1,1,1,32,4,4));
        Add(x[32],rot[N*64],rot[N*96],32,N,BinaryRepeatParams(1,1,1,32,4,4));
        PipeBarrier<PIPE_V>();
        Cast(norm,x,RoundMode::CAST_NONE,B);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(q[row*6*D],norm,DataCopyParams(R,96,16,0));
        DataCopy(k[row*D],norm[6*D],DataCopyParams(R,16,96,0));
        DataCopy(gate[row*6*D],copy,DataCopyParams(R,96,16,0));
        DataCopy(v[row*D],copy[6*D],DataCopyParams(R,16,96,0));
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" int launch_full_attn_qkv_rmsnorm_mrope_fp16(
    void* stream, void* qkv, void* qw, void* kw, void* cs, void* pos,
    void* q, void* k, void* v, void* gate, uint32_t rows, uint32_t nq,
    uint32_t nk, uint32_t d, uint32_t rope, uint32_t maxPos, float qeps, float keps,
    uint32_t hasGate, uint32_t mrope, uint32_t interleaved, uint32_t s0, uint32_t s1, uint32_t s2) {
    if (rows < 32 || rows > 4096 || (rows % 32) != 0 || nq!=6 || nk!=1 || d!=256 || rope!=64 || !hasGate || qeps!=keps)
        return launch_full_attn_qkv_rmsnorm_mrope_v5(stream,qkv,qw,kw,cs,pos,q,k,v,gate,rows,nq,nk,
                                                    d,rope,maxPos,qeps,keps,hasGate,mrope,interleaved,s0,s1,s2);
    v11_qkv_rope<<<8,nullptr,stream>>>((uint8_t*)qkv,(uint8_t*)qw,(uint8_t*)kw,(uint8_t*)cs,(uint8_t*)pos,
                                      (uint8_t*)q,(uint8_t*)k,(uint8_t*)v,(uint8_t*)gate,
                                      rows,maxPos,qeps,mrope,interleaved,s0,s1,s2);
    return 0;
}
