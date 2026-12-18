// SPDX-License-Identifier: Apache-2.0
// Standalone fused norm + QKVZ input quantization + local TP4 BA.
// Reuse the unchanged v11-A norm arithmetic, cast order and NZ INT8 stores.
#include "v11_dense.cpp"

namespace {
constexpr uint32_t BA_M = 16, BA_N = 32, BA_K = 1024;

// L1 contains X[K/16,16,16] built by UB->L1 row stores; W[K/16,32,16]
// stays resident throughout. Load B in the same order as Q K^T in v4.
struct Ba {
    TBuf<TPosition::A1> xb;
    TBuf<TPosition::B1> wb;
    TBuf<TPosition::A2> ab;
    TBuf<TPosition::B2> bb;
    TBuf<TPosition::CO1> cb;
    TBuf<TPosition::CO2> ub;
    TBuf<TPosition::VECOUT> out;
    GlobalTensor<half> w, y;
    __aicore__ inline void Init(TPipe &p, __gm__ uint8_t *wp, __gm__ uint8_t *yp, uint32_t rows) {
        w.SetGlobalBuffer((__gm__ half*)wp, H*BA_N);
        y.SetGlobalBuffer((__gm__ half*)yp, rows*BA_N);
        p.InitBuffer(xb, BA_M*H*2);
        p.InitBuffer(wb, BA_N*H*2);
        p.InitBuffer(ab, BA_M*BA_K*2);
        p.InitBuffer(bb, BA_N*BA_K*2);
        p.InitBuffer(cb, BA_M*BA_N*4);
        p.InitBuffer(ub, BA_M*BA_N*4);
        p.InitBuffer(out, BA_M*BA_N*2);
        DataCopy(wb.Get<half>(), w, BA_N*H);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
    }
    __aicore__ inline void Stage(LocalTensor<half> x, uint32_t row) {
        // 320 contiguous 32-byte fragments in UB, stride 16 rows in L1.
        DataCopy(xb.Get<half>()[(row%BA_M)*16], x, DataCopyParams(H/16,1,0,BA_M-1));
    }
    __aicore__ inline void Finish(uint32_t base, bool first) {
        SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID5);
        WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID5);
        if (first) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
        auto a = ab.Get<half>(), b = bb.Get<half>();
        auto dot = cb.Get<float>(), v = ub.Get<float>();
        auto dst = out.Get<half>();
        for (uint32_t k = 0; k < H; k += BA_K) {
            LoadData(a, xb.Get<half>()[k*BA_M], LoadData2DParams(0,BA_K/16,1,0,0,false,0));
            LoadData(b, wb.Get<half>()[k*BA_N], LoadData2DParams(0,BA_K/8,1,0,0,false,0));
            SetFlag<HardEvent::MTE1_M>(EVENT_ID5);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID5);
            MmadParams mm;
            mm.m=BA_M; mm.n=BA_N; mm.k=BA_K; mm.cmatrixInitVal=k==0; mm.cmatrixSource=false;
            Mmad(dot, a, b, mm);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
        }
        SetFlag<HardEvent::M_V>(EVENT_ID5);
        WaitFlag<HardEvent::M_V>(EVENT_ID5);
        DataCopyEnhancedParams op;
        op.blockMode = BlockMode::BLOCK_MODE_MATRIX;
        DataCopy(v, dot, DataCopyParams(1, 2, 0, 0), op);
        PipeBarrier<PIPE_V>();
        // Convert and unpack NZ to row-major [16,32]; first 24 are live.
        for (uint32_t f=0; f<2; ++f)
            Cast(dst[f*16], v[f*256], RoundMode::CAST_NONE, 16, BA_M, UnaryRepeatParams(1,1,2,2));
        SetFlag<HardEvent::V_MTE3>(EVENT_ID5);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID5);
        DataCopy(y[base*BA_N], dst, BA_M*BA_N);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID5);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
    }
};
}

extern "C" __global__ __aicore__ void v11_norm_ba(
        __gm__ uint8_t *xp, __gm__ uint8_t *rp, __gm__ uint8_t *wp,
        __gm__ uint8_t *rop, __gm__ uint8_t *yp, __gm__ uint8_t *qp, __gm__ uint8_t *sp,
        __gm__ uint8_t *bwp, uint32_t rows, float invDim, float eps) {
    GlobalTensor<half> x, r, w, ro;
    x.SetGlobalBuffer((__gm__ half *)xp, rows * H);
    r.SetGlobalBuffer((__gm__ half *)rp, rows * H);
    w.SetGlobalBuffer((__gm__ half *)wp, H);
    ro.SetGlobalBuffer((__gm__ half *)rop, rows * H);
    TPipe pipe;
    In input;
    Out output;
    Scratch weights, wf, xf, tmp, sum, scalar;
    QuantTile<H> quant;
    Ba ba;
    quant.Init(pipe, qp, sp, rows, 1);
    pipe.InitBuffer(input, 2, 4 * H);
    pipe.InitBuffer(output, 2, 4 * H);
    pipe.InitBuffer(weights, 2 * H);
    pipe.InitBuffer(wf, 4 * H);
    pipe.InitBuffer(xf, 4 * H);
    pipe.InitBuffer(tmp, 4 * H);
    pipe.InitBuffer(sum, 32);
    pipe.InitBuffer(scalar, 32);
    auto weight = wf.Get<float>(), val = xf.Get<float>(), t = tmp.Get<float>();
    auto s = sum.Get<float>(), a = scalar.Get<float>();
    DataCopy(weights.Get<half>(), w, H);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
    Duplicate<float>(a, 1.0f, 8);
    const uint32_t first = GetBlockIdx() * BA_M;
    LoadNorm(input, x, r, first);
    ba.Init(pipe, bwp, yp, rows);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
    Cast(weight, weights.Get<half>(), RoundMode::CAST_NONE, H);
    PipeBarrier<PIPE_V>();
    Adds(weight, weight, 1.0f, H);
    for (uint32_t group = first; group < rows; group += 128) {
        for (uint32_t base = group; base < group + BA_M; base += TILE) {
            auto q = quant.output.AllocTensor<int8_t>();
            for (uint32_t row = base; row < base + TILE; ++row) {
                const uint32_t next = row % BA_M == BA_M-1 ? group + 128 : row + 1;
                if (next < rows) LoadNorm(input, x, r, next);
                auto in = input.DeQue<half>();
                Cast(val, in, RoundMode::CAST_NONE, H);
                Cast(t, in[H], RoundMode::CAST_NONE, H);
                input.FreeTensor(in);
                PipeBarrier<PIPE_V>();
                auto out = output.AllocTensor<half>();
                Add(val, val, t, H);
                PipeBarrier<PIPE_V>();
                Cast(out, val, RoundMode::CAST_NONE, H);
                PipeBarrier<PIPE_V>();
                Cast(val, out, RoundMode::CAST_NONE, H);
                PipeBarrier<PIPE_V>();
                Mul(t, val, val, H);
                PipeBarrier<PIPE_V>();
                ReduceSum<float>(s, t, quant.work.Get<float>(), H);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                float mean = s.GetValue(0) * invDim;
                float inv = ComputeScalarInvRmsF32(mean + eps, a);
                Muls(val, val, inv, H);
                PipeBarrier<PIPE_V>();
                Mul(val, val, weight, H);
                PipeBarrier<PIPE_V>();
                Cast(out[H], val, RoundMode::CAST_NONE, H);
                output.EnQue(out);
                auto dst = output.DeQue<half>();
                DataCopy(ro[row * H], dst, H);
                ba.Stage(dst[H], row);
                output.FreeTensor(dst);
                quant.Row(q, val, t, row);
            }
            quant.Store(q, base);
        }
        ba.Finish(group, group==first);
    }
}

extern "C" int launch_dense_v11_ba(void *stream, uint8_t *x, uint8_t *r, uint8_t *w,
        uint8_t *ro, uint8_t *y, uint8_t *q, uint8_t *s, uint8_t *bw, uint32_t rows, float eps) {
    if (!x || !r || !w || !ro || !q || !s || !y || !bw ||
        rows < 128 || rows > 4096 || (rows % 128) != 0 || !(eps > 0)) return -1;
    v11_norm_ba<<<8, nullptr, stream>>>(x, r, w, ro, y, q, s, bw, rows, 1.0f / H, eps);
    return 0;
}
