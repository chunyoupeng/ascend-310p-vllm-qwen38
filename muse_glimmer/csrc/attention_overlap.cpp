// SPDX-License-Identifier: Apache-2.0
// A/B-only drop-in for attention.cpp. Build in its own DSO (same ABI).
// As in qwen38_v2 v11_attention_prefill, issue QK(t+1) during softmax(t).
// D=128 also lets us partition L0B into independent 32 KiB K and V halves.
// A single core owns one Q head of a tile; no cross-core scratch or split
// merge. Q is already pre-scaled. Cache NZ64/128 [page,8,64|128,16]. No cache writes.
#include "kernel_operator.h"
using namespace AscendC;
namespace {
constexpr uint32_t H=8, D=128, T=128, PAGE=64, KV=T*D, TABLE=8192;
constexpr float NEG=-1.0e30f;

// Zero-fill *both* edges instead of reading stale values in freed SWA
// pages or the incomplete tail. Masked zero probabilities do not stop NaN V.
__aicore__ inline void Fetch(LocalTensor<half> dst, GlobalTensor<half> k,
                            GlobalTensor<half> v, GlobalTensor<half> zero,
                            LocalTensor<int32_t> table, uint32_t tile,
                            uint32_t low, uint32_t high, uint32_t pageSize) {
    for (uint32_t j=0; j<2; ++j) {
        const uint32_t idx=2*tile+j, start=idx*PAGE;
        const uint32_t skip=low<=start ? 0 : (low-start<PAGE ? low-start : PAGE);
        const uint32_t end=high<=start ? 0 : (high-start<PAGE ? high-start : PAGE);
        auto key=dst[j*PAGE*16], val=dst[KV+j*PAGE*D];
        if (skip) {
            DataCopy(key,zero,DataCopyParams(8,skip,0,T-skip));
            DataCopy(val,zero,DataCopyParams(8,skip,0,PAGE-skip));
        }
        if (end>skip) {
            // Load two logical 64-token slabs from two NZ64 pages, or
            // from the two halves of one NZ128 page. L1 layout is identical.
            const uint32_t index=pageSize==PAGE ? idx : tile;
            const uint32_t base=static_cast<uint32_t>(table.GetValue(index))*pageSize*D;
            const uint32_t off=base+((pageSize==PAGE ? 0 : j*PAGE)+skip)*16;
            const uint32_t n=end-skip;
            DataCopy(key[skip*16],k[off],DataCopyParams(8,n,pageSize-n,T-n));
            DataCopy(val[skip*16],v[off],DataCopyParams(8,n,pageSize-n,PAGE-n));
        }
        if (end<PAGE) {
            DataCopy(key[end*16],zero,DataCopyParams(8,PAGE-end,0,PAGE+end));
            DataCopy(val[end*16],zero,DataCopyParams(8,PAGE-end,0,end));
        }
    }
}

// NZ [8,R,16]. In a fractal, rows < k0-pos are entirely future;
// rows >= k0-pos+window+15 are entirely expired. Only at the two
// boundaries do we need a row-specific 16-bit mask.
template<uint32_t R>
__aicore__ inline void Mask(LocalTensor<float> x, uint32_t tile, uint32_t pos,
                            uint32_t window) {
    constexpr uint32_t F=R*16;
    if (tile+T<=pos+1 && (!window || tile+window>=pos+R)) return;
    for (uint32_t f=0;f<8;++f) {
        const uint32_t k0=tile+f*16;
        if (k0>=pos+R) {
            Duplicate<float>(x[f*F],NEG,(8-f)*F);
            break;
        }
        if (k0+15>pos) {
            const uint32_t all=k0>pos ? k0-pos : 0;
            if (all) Duplicate<float>(x[f*F],NEG,all*16);
            for (uint32_t r=all;r<R && r+pos<k0+15;++r) {
                uint64_t bits[2]={0xffffULL << (pos+r+1-k0) & 0xffffULL,0};
                Duplicate<float>(x[f*F+r*16],NEG,bits,1,1,2);
            }
        }
        if (window && k0+window<pos+R) {
            const uint32_t edge=k0+window;
            const uint32_t all=edge+15>pos ? edge+15-pos : 0;
            if (all<R) Duplicate<float>(x[f*F+all*16],NEG,(R-all)*16);
            for (uint32_t r=edge>pos ? edge-pos : 0;r<R && r<all;++r) {
                uint64_t bits[2]={(1ULL << (pos+r+1-edge))-1,0};
                Duplicate<float>(x[f*F+r*16],NEG,bits,1,1,2);
            }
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

template<uint32_t R>
struct Attention {
static constexpr uint32_t F=R*16, SCORE=R*T, OUT=R*D, PART=2*R+OUT;
static_assert((OUT+SCORE)*2<=65536 && 2*KV*2<=65536);
static_assert((OUT+SCORE+4*KV)*2<=1024*1024 && (OUT+SCORE)*4<=256*1024);
static_assert((OUT+SCORE+4*F+3*R+TABLE+PART)*4+SCORE*2<=256*1024);
__aicore__ inline void Broadcast(LocalTensor<float> dst, LocalTensor<float> src) {
    Brcb(dst, src, R/8, BrcbRepeatParams(2, 16));
    Brcb(dst[8], src, R/8, BrcbRepeatParams(2, 16));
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
        BlockReduceMax<float>(dst, tmp[F], R/8, 64, 1, 1, 8);
    } else {
        Add(tmp, x, x[4*F], 4*F); PipeBarrier<PIPE_V>();
        Add(tmp, tmp, tmp[2*F], 2*F); PipeBarrier<PIPE_V>();
        Add(tmp, tmp, tmp[F], F); PipeBarrier<PIPE_V>();
        Add(tmp[F], tmp, tmp[8], 8, R, BinaryRepeatParams(1, 1, 1, 1, 2, 2));
        PipeBarrier<PIPE_V>();
        BlockReduceSum<float>(dst, tmp[F], R/8, 64, 1, 1, 8);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void Run(
    __gm__ uint8_t* qPtr, __gm__ uint8_t* kPtr, __gm__ uint8_t* vPtr,
    __gm__ uint8_t* tablePtr, __gm__ uint8_t* lenPtr, __gm__ uint8_t* outPtr,
    __gm__ uint8_t* zeroPtr, uint32_t capacity, uint32_t tableWidth,
    uint32_t batch, uint32_t rows, uint32_t window, uint32_t pageSize) {
    const uint32_t core=GetBlockIdx();
    GlobalTensor<half> q,k,v,zero,out;
    GlobalTensor<int32_t> bt,len;
    q.SetGlobalBuffer((__gm__ half*)qPtr,batch*rows*H*D);
    k.SetGlobalBuffer((__gm__ half*)kPtr,capacity*pageSize*D);
    v.SetGlobalBuffer((__gm__ half*)vPtr,capacity*pageSize*D);
    out.SetGlobalBuffer((__gm__ half*)outPtr,batch*rows*H*D);
    zero.SetGlobalBuffer((__gm__ half*)zeroPtr,PAGE*D);
    bt.SetGlobalBuffer((__gm__ int32_t*)tablePtr,batch*tableWidth);
    len.SetGlobalBuffer((__gm__ int32_t*)lenPtr,batch);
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
    pipe.InitBuffer(bb, 2*KV*2); // K: [0,KV), V: [KV,2*KV) in L0B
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
    for (uint32_t req=0;req<batch;++req) {
      const uint32_t length=static_cast<uint32_t>(len.GetValue(req));
      bool valid=length>=rows && length<=tableWidth*pageSize;
      if (valid) {
        const uint32_t first=(window && length-rows+1>window) ? (length-rows+1-window)/pageSize : 0;
        const uint32_t pages=(length+pageSize-1)/pageSize;
        // Use scalar reads on misaligned rows/edges. Never read beyond
        // the table or validate entries belonging solely to evicted SWA blocks.
        const uint32_t b=req*tableWidth;
        uint32_t i=first;
        while (i<pages && (i%8 || b%8)) { table.SetValue(i,bt.GetValue(b+i)); ++i; }
        const uint32_t n=(pages-i)/8*8;
        if (n) {
            DataCopy(table[i],bt[b+i],n);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            i+=n;
        }
        for (;i<pages;++i) table.SetValue(i,bt.GetValue(b+i));
        for (i=first;i<pages;++i) {
            if (static_cast<uint32_t>(table.GetValue(i))>=capacity) valid=false;
        }
      }
      for (uint32_t row=0;row<rows;row+=R) {
        const uint32_t count=rows-row<R ? rows-row : R;
        const uint32_t base=((req*rows+row)*H+core)*D;
        if (!valid) {
            Duplicate<half>(p,static_cast<half>(0),OUT);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            for (uint32_t f=0;f<8;++f)
                DataCopy(out[base+f*16],p[f*F],DataCopyParams(count,1,0,H*8-1));
            PipeBarrier<PIPE_ALL>();
            continue;
        }
        const uint32_t pos=length-rows+row;
        const uint32_t low=(window && pos+1>window) ? pos+1-window : 0;
        const uint32_t high=pos+count;
        const uint32_t firstTile=low/T, tiles=(high+T-1)/T;
        Duplicate<float>(m,NEG,R);
        Duplicate<float>(l,0.0f,R+OUT);
        PipeBarrier<PIPE_V>();
        // Do not clear the whole L1 tile before a partial ND->NZ copy:
        // overlapping MTE2 destinations can complete out of order on 310P.
        if (count<R) DataCopy(q1[count*16],zero,DataCopyParams(8,R-count,0,count));
        for (uint32_t f=0;f<8;++f)
            DataCopy(q1[f*F],q[base+f*16],DataCopyParams(count,1,H*8-1,0));
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
        Fetch(kv,k,v,zero,table,firstTile,low,high,pageSize);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
        LoadData2DParams ldQ(0, 8, R/16, 0, 0, false, 0);
        for (uint32_t i = 0; i < R/16; ++i) LoadData(a[i*2048], q1[i*256], ldQ);
        LoadData2DParams ldK(0, 64, 1, 0, 0, false, 0);
        LoadData2DParams ldV(0, 8, 4, 0, 0, true, 0);
        LoadData2DParams ldP(0, 8, R/16, 0, 0, false, 0);
        MmadParams mmQK, mmPV;
        mmQK.m=R; mmQK.n=T; mmQK.k=D; mmQK.cmatrixInitVal=true; mmQK.cmatrixSource=false;
        mmPV.m=R; mmPV.n=D; mmPV.k=T; mmPV.cmatrixInitVal=true; mmPV.cmatrixSource=false;
        // Prime QK once. ID0 = QK, ID1 = PV for M<->MTE1 and M->V.
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        LoadData(b, kv, ldK);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
        Mmad(c, a, b, mmQK);
        SetFlag<HardEvent::M_V>(EVENT_ID0);
        if (firstTile + 1 < tiles) SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        uint32_t offset = 0;
        for (uint32_t tile = firstTile; tile < tiles; tile += 1) {
            if (tile + 1 < tiles) {
                if (tile != firstTile) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                Fetch(kv[2*KV-offset], k, v, zero, table, tile+1, low, high, pageSize);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            }
            // The current L1 slot was acquired with K(t). Stage V(t) while
            // MTE2 fetches the next slot. Never overwrite a live PV operand.
            if (tile != firstTile) WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            for (uint32_t f = 0; f < 8; ++f)
                LoadData(b[KV+f*2048], kv[offset+KV+(f/4)*PAGE*D+(f%4)*256], ldV);
            if (tile + 2 < tiles) SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::M_V>(EVENT_ID0);
            ToUB(logits, c, SCORE/256);
            if (tile + 1 < tiles) {
                // Protect both the L0C score until ToUB completes, and the
                // low half of L0B until QK(t) no longer reads it. The two
                // waits on M order the next QK after ToUB and the K load.
                SetFlag<HardEvent::V_M>(EVENT_ID0);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                LoadData(b, kv[2*KV-offset], ldK);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                WaitFlag<HardEvent::V_M>(EVENT_ID0);
                Mmad(c, a, b, mmQK);
                SetFlag<HardEvent::M_V>(EVENT_ID0);
                if (tile + 2 < tiles) SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
            }
            Muls(logits, logits, 0.08838834764831845f, SCORE);
            PipeBarrier<PIPE_V>();
            Mask<R>(logits,tile*T,pos,window);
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
            for (uint32_t i = 0; i < R/16; ++i) LoadData(a[OUT+i*2048], p1[i*256], ldP);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
            Mmad(c[SCORE], a[OUT], b[KV], mmPV);
            SetFlag<HardEvent::M_V>(EVENT_ID1);
            if (tile + 1 < tiles) SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
            ReduceRows<false>(sum, logits, tmp);
            Mul(l, l, alpha, R); PipeBarrier<PIPE_V>();
            Add(l, l, sum, R);
            Broadcast(tmp, alpha);
            for (uint32_t f=0; f<8; ++f) Mul(o[f*F], o[f*F], tmp, F);
            WaitFlag<HardEvent::M_V>(EVENT_ID1);
            ToUB(pv, c[SCORE], OUT/256);
            Add(o, o, pv, OUT); PipeBarrier<PIPE_V>();
            offset = 2*KV-offset;
        }
        Reciprocal(alpha,l,R); PipeBarrier<PIPE_V>();
        Mul(l,l,alpha,R); PipeBarrier<PIPE_V>();
        Muls(l,l,-1.0f,R); PipeBarrier<PIPE_V>();
        Adds(l,l,2.0f,R); PipeBarrier<PIPE_V>();
        Mul(alpha,alpha,l,R); PipeBarrier<PIPE_V>();
        Broadcast(tmp,alpha);
        for (uint32_t f=0;f<8;++f) Mul(o[f*F],o[f*F],tmp,F);
        PipeBarrier<PIPE_V>();
        Cast(p,o,RoundMode::CAST_NONE,OUT);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        for (uint32_t f=0;f<8;++f)
            DataCopy(out[base+f*16],p[f*F],DataCopyParams(count,1,0,H*8-1));
        PipeBarrier<PIPE_ALL>();
      }
    }
}
};
} // namespace

extern "C" __global__ __aicore__ void muse_attention(
    __gm__ uint8_t* q, __gm__ uint8_t* k, __gm__ uint8_t* v,
    __gm__ uint8_t* table, __gm__ uint8_t* len, __gm__ uint8_t* out,
    __gm__ uint8_t* zero, uint32_t capacity, uint32_t width, uint32_t batch,
    uint32_t rows, uint32_t window, uint32_t pageSize) {
    if (rows<=16) Attention<16>().Run(q,k,v,table,len,out,zero,capacity,width,batch,rows,window,pageSize);
    else Attention<64>().Run(q,k,v,table,len,out,zero,capacity,width,batch,rows,window,pageSize);
}

extern "C" int launch_muse_attention(void* stream, uint8_t* q, uint8_t* k,
    uint8_t* v, uint8_t* table, uint8_t* len, uint8_t* out, uint8_t* zero,
    uint32_t capacity, uint32_t width, uint32_t batch, uint32_t rows, uint32_t window, uint32_t pageSize) {
    if (!q || !k || !v || !table || !len || !out || !zero || !capacity ||
        (pageSize!=64 && pageSize!=128) || capacity>131072 || !width || width>TABLE || !batch || batch>128 ||
        !rows || rows>4096 || (window!=0 && window!=2048)) return -1;
    muse_attention<<<8,nullptr,stream>>>(q,k,v,table,len,out,zero,capacity,width,batch,rows,window,pageSize);
    return 0;
}
