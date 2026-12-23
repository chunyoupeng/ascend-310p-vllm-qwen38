// SPDX-License-Identifier: Apache-2.0
// Muse Glimmer TP4, 310P3 / dav-m200. Standalone RMS-only A/B DSO.
/* Build inside the CANN 9.3 image, from muse_glimmer/csrc:
   root=${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
   tik=$root/aarch64-linux/tikcpp/tikcfw
   bisheng -xcce -std=c++17 --cce-aicore-arch=dav-m200 -O2 -fPIC -shared \
     -I"$tik" -I"$tik/impl" -I"$tik/interface" -I"$root/include" \
     -L"$root/lib64" -Wl,-rpath,"$root/lib64" -lruntime -lascendcl \
     rms_fast.cpp -o /tmp/libmuse_rms_fast.so
*/
// Load both DSOs by handle, NOT by replacing libmuse_vector.so (also QK, gate,
// softcap). Compare launch_muse_rms on the same stream per ops.py:_launch:
// rows 1,2,15,16,17,3616,4095,4096, +/-weight, +/-residual, offset 0/1,
// eps 1e-5/1e-8, including zero, tiny, large and unequal adjacent rows.
// Require identical FP16 bits AND npu_dynamic_quant bytes/scales before timing
// warm graph replays at 3616/4096. Check broadcast lanes and odd-tail guards;
// no assumption that vector Mul matches scalar Muls on every CANN revision.
#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr uint32_t H=6656, PAIR=2*H, CORES=8, LIMIT=131072;
using In = TQue<QuePosition::VECIN, 2>;
// Two x slots, two y slots and a single late-consumed residual slot (FP16);
// FP32 pair, one shared square row, gamma and reduction scratch. 241664 B.
static_assert(5*PAIR*2 + (4*H+512)*4 < 256*1024);
static_assert(H%64==0 && PAIR/64<=255);

__aicore__ inline void Load(In &q, GlobalTensor<half> src, uint32_t row, uint32_t rows) {
    auto data=q.AllocTensor<half>();
    DataCopy(data,src[row*H],row+1<rows ? PAIR : H);
    q.EnQue(data);
}

// Unchanged per-row FP32 ReduceSum, not a reduction over a flattened pair.
__aicore__ inline void SumSquare(LocalTensor<float> sum, LocalTensor<float> x,
                                LocalTensor<float> tmp, LocalTensor<float> scratch) {
    Mul(tmp,x,x,H); PipeBarrier<PIPE_V>();
    ReduceSum<float>(sum,tmp,scratch,H); PipeBarrier<PIPE_V>();
}

// Two independent rows share one vector Newton chain. Only lanes 0 and 8
// matter; Brcb expands them to blocks [0:8] and [64:72], respectively.
__aicore__ inline void Normalize(LocalTensor<float> x, LocalTensor<float> tmp,
                                LocalTensor<float> scratch, float eps, bool pair) {
    auto sum=scratch[256], y=scratch[16], br=scratch[64];
    Duplicate<float>(sum,0.0f,16);
    SumSquare(sum,x,tmp,scratch);
    if (pair) SumSquare(sum[8],x[H],tmp,scratch);
    Muls(sum,sum,1.0f/H,16); PipeBarrier<PIPE_V>();
    Adds(sum,sum,eps,16); PipeBarrier<PIPE_V>();
    Rsqrt(y,sum,16); PipeBarrier<PIPE_V>();
    for (uint32_t i=0;i<2;++i) {
        Mul(scratch,y,y,16); PipeBarrier<PIPE_V>();
        Mul(scratch,scratch,sum,16); PipeBarrier<PIPE_V>();
        Muls(scratch,scratch,-0.5f,16); PipeBarrier<PIPE_V>();
        Adds(scratch,scratch,1.5f,16); PipeBarrier<PIPE_V>();
        Mul(y,y,scratch,16); PipeBarrier<PIPE_V>();
    }
    Brcb(br,y,2,BrcbRepeatParams(1,8)); PipeBarrier<PIPE_V>();
    // Reuse one 32-byte block for every block and repeat of each row.
    const BinaryRepeatParams p(1,1,0,8,8,0);
    Mul(x,x,br,64,H/64,p);
    if (pair) Mul(x[H],x[H],br[64],64,H/64,p);
    PipeBarrier<PIPE_V>();
}
}

extern "C" __global__ __aicore__ void muse_rms_fast(
    __gm__ uint8_t* input, __gm__ uint8_t* weight, __gm__ uint8_t* residual,
    __gm__ uint8_t* output, uint32_t rows, float eps, float offset) {
    const uint32_t first=2*GetBlockIdx();
    if (first>=rows) return;
    GlobalTensor<half> src, w, res, dst;
    src.SetGlobalBuffer((__gm__ half*)input,rows*H);
    dst.SetGlobalBuffer((__gm__ half*)output,rows*H);
    if (weight) w.SetGlobalBuffer((__gm__ half*)weight,H);
    if (residual) res.SetGlobalBuffer((__gm__ half*)residual,rows*H);
    TPipe pipe;
    In in;
    TQue<QuePosition::VECIN,1> skip;
    TQue<QuePosition::VECOUT,2> out;
    TBuf<TPosition::VECCALC> work;
    pipe.InitBuffer(in,2,PAIR*2);
    pipe.InitBuffer(skip,1,PAIR*2);
    pipe.InitBuffer(out,2,PAIR*2);
    pipe.InitBuffer(work,(4*H+512)*4);
    auto x=work.Get<float>(), tmp=x[PAIR], gamma=tmp[H], scratch=gamma[H];
    if (weight) {
        auto data=in.AllocTensor<half>();
        DataCopy(data,w,H);
        in.EnQue(data);
    }
    Load(in,src,first,rows);
    if (weight) {
        auto data=in.DeQue<half>();
        Cast(gamma,data,RoundMode::CAST_NONE,H);
        in.FreeTensor(data);
        PipeBarrier<PIPE_V>();
        Adds(gamma,gamma,offset,H); PipeBarrier<PIPE_V>();
    }
    for (uint32_t row=first;row<rows;row+=2*CORES) {
        const uint32_t next=row+2*CORES;
        const bool pair=row+1<rows;
        const uint32_t n=pair ? PAIR : H;
        // Issue next x before waiting on this pair. The residual need only
        // arrive by the final FP16 add; TQue guards DMA slot reuse.
        if (next<rows) Load(in,src,next,rows);
        if (residual) {
            auto r=skip.AllocTensor<half>();
            DataCopy(r,res[row*H],n);
            skip.EnQue(r);
        }
        auto data=in.DeQue<half>();
        Cast(x,data,RoundMode::CAST_NONE,n);
        in.FreeTensor(data);
        PipeBarrier<PIPE_V>();
        Normalize(x,tmp,scratch,eps,pair);
        if (weight) {
            Mul(x,x,gamma,H);
            if (pair) Mul(x[H],x[H],gamma,H);
            PipeBarrier<PIPE_V>();
        }
        auto y=out.AllocTensor<half>();
        Cast(y,x,RoundMode::CAST_NONE,n); PipeBarrier<PIPE_V>();
        if (residual) {
            auto r=skip.DeQue<half>();
            Add(y,y,r,n);
            skip.FreeTensor(r);
        }
        out.EnQue(y);
        auto tile=out.DeQue<half>();
        DataCopy(dst[row*H],tile,n);
        out.FreeTensor(tile);
    }
}

extern "C" int launch_muse_rms(void* s, uint8_t* x, uint8_t* w, uint8_t* res,
    uint8_t* y, uint32_t rows, float eps, float offset) {
    if (!x || !y || !rows || rows>LIMIT || !(eps>0)) return -1;
    muse_rms_fast<<<CORES,nullptr,s>>>(x,w,res,y,rows,eps,offset);
    return 0;
}
