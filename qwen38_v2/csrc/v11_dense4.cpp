// SPDX-License-Identifier: Apache-2.0
// Standalone replacement for the v11-C0 dense3 DSO. Keep the ABI and all
// rarely-used modes of dense3, including ND-output and BA-input materialization.
#define launch_dense_v11_norm launch_dense3_norm
#define launch_dense_v11_norm_nz launch_dense3_norm_nz
#define launch_dense_v11_swiglu launch_dense3_swiglu
#include "v11_dense.cpp"
#undef launch_dense_v11_norm
#undef launch_dense_v11_norm_nz
#undef launch_dense_v11_swiglu

namespace {
// Four packed rows per 128-byte GM burst. Pair the max reductions and the
// final casts; all arithmetic except the unchanged FP16 boundaries is FP32.
// WholeReduceMax outputs (value,index) pairs on dav-m200. Only even lanes
// participate at the next level. D/64 = 68 or 80: pad to 96 pairs, then
// reduce 3 groups of 32 values and finally one group of 3 per token.
template<uint32_t D>
struct PairQuant {
    Out output;
    Scratch work, maximum, scales;
    GlobalTensor<int8_t> q;
    GlobalTensor<float> scale;
    uint32_t m;

    __aicore__ inline void Init(TPipe &pipe, __gm__ uint8_t *qp, __gm__ uint8_t *sp,
                                uint32_t rows) {
        static_assert(D == H || D == F);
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
        if (base % 8 == TILE) {
            SetFlag<HardEvent::S_MTE3>(EVENT_ID3);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
            DataCopy(scale[base - TILE], scales.Get<float>(), 8);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
        }
        DataCopy(q[base * 32], tile, DataCopyParams(D / 32, TILE, 0, m - TILE));
        output.FreeTensor(tile);
        if (base % 8 == TILE) WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
    }
};

__aicore__ inline void LoadPackedPair(In &input, GlobalTensor<half> x, GlobalTensor<half> r,
                                      uint32_t row, bool packed, uint32_t rows) {
    auto src=input.AllocTensor<half>();
    if (packed) DataCopy(src,x[row*16],DataCopyParams(H/16,2,rows-2,0));
    else DataCopy(src,x[row*H],2*H);
    DataCopy(src[2*H],r[row*H],2*H);
    input.EnQue(src);
}

} // namespace

extern "C" __global__ __aicore__ void v11_dense4_swiglu(
        __gm__ uint8_t *gp, __gm__ uint8_t *qp, __gm__ uint8_t *sp,
        uint32_t rows) {
    GlobalTensor<half> gu;
    gu.SetGlobalBuffer((__gm__ half *)gp, rows * 2 * F);
    TPipe pipe;
    In input;
    Scratch gate, tmp;
    PairQuant<F> quant;
    quant.Init(pipe, qp, sp, rows);
    // UB: 139264 input + 69632 FP32 + 34816 output + 2112 scratch.
    pipe.InitBuffer(input, 2, TILE * 4 * F);
    pipe.InitBuffer(gate, 8 * F);
    pipe.InitBuffer(tmp, 8 * F);
    auto val = gate.Get<float>(), t = tmp.Get<float>();
    const uint32_t first = GetBlockIdx() * 8;
    LoadGu(input, gu, first, rows, 1);
    for (uint32_t group = first; group < rows; group += 64) {
        for (uint32_t base = group; base < group + 8; base += TILE) {
            const uint32_t next = base == group ? group + TILE : group + 64;
            if (next < rows) LoadGu(input, gu, next, rows, 1);
            auto in = input.DeQue<half>();
            auto q = quant.output.AllocTensor<int8_t>();
            for (uint32_t j = 0; j < TILE; j += 2) {
                GuPair(val, in, j, 0, 1);
                PipeBarrier<PIPE_V>();
                Muls(t, val, -1.0f, 2 * F);
                PipeBarrier<PIPE_V>();
                Mins(t, t, 40.0f, 2 * F);
                PipeBarrier<PIPE_V>();
                // The opposite clamp is redundant: for -gate < -40,
                // 1+exp(-gate) and 1+exp(-40) both round to 1 in FP32.
                Exp(t, t, 2 * F);
                PipeBarrier<PIPE_V>();
                Adds(t, t, 1.0f, 2 * F);
                PipeBarrier<PIPE_V>();
                Reciprocal(t, t, 2 * F);
                PipeBarrier<PIPE_V>();
                Mul(val, val, t, 2 * F);
                PipeBarrier<PIPE_V>();
                GuPair(t, in, j, 1, 1);
                PipeBarrier<PIPE_V>();
                Mul(val, val, t, 2 * F);
                PipeBarrier<PIPE_V>();
                quant.Pair(q, val, t, base + j);
            }
            input.FreeTensor(in);
            quant.Store(q, base);
        }
    }
}

extern "C" __global__ __aicore__ void v11_dense4_norm(
        __gm__ uint8_t *xp, __gm__ uint8_t *rp, __gm__ uint8_t *wp,
        __gm__ uint8_t *rop, __gm__ uint8_t *qp, __gm__ uint8_t *sp,
        uint32_t rows, float invDim, float eps, uint32_t inNz) {
    GlobalTensor<half> x, r, w, ro;
    x.SetGlobalBuffer((__gm__ half *)xp, rows * H);
    r.SetGlobalBuffer((__gm__ half *)rp, rows * H);
    w.SetGlobalBuffer((__gm__ half *)wp, H);
    ro.SetGlobalBuffer((__gm__ half *)rop, rows * H);
    TPipe pipe;
    In input;
    Out output;
    Scratch wf, xf, tmp, sum;
    PairQuant<H> quant;
    quant.Init(pipe, qp, sp, rows);
    // Two entire residual and hidden rows per queue entry. No delayed
    // single-row DMA dependencies after a strided NZ read. UB 247936 B.
    pipe.InitBuffer(input, 2, 8 * H);
    pipe.InitBuffer(output, 1, 4 * H);
    pipe.InitBuffer(wf, 4 * H);
    pipe.InitBuffer(xf, 8 * H);
    pipe.InitBuffer(tmp, 8 * H);
    pipe.InitBuffer(sum, 64);
    auto weight = wf.Get<float>(), val = xf.Get<float>(), t = tmp.Get<float>();
    auto s = sum.Get<float>();
    auto w16 = input.AllocTensor<half>();
    DataCopy(w16, w, H);
    input.EnQue(w16);
    const uint32_t first = GetBlockIdx() * 8;
    LoadPackedPair(input, x, r, first, inNz, rows);
    w16 = input.DeQue<half>();
    Cast(weight, w16, RoundMode::CAST_NONE, H);
    input.FreeTensor(w16);
    PipeBarrier<PIPE_V>();
    Adds(weight, weight, 1.0f, H);
    for (uint32_t group = first; group < rows; group += 64) {
        for (uint32_t base = group; base < group + 8; base += 4) {
            auto q = quant.output.AllocTensor<int8_t>();
            for (uint32_t row=base; row<base+4; row+=2) {
                const uint32_t next = row%8==6 ? group+64 : row+2;
                if (next<rows) LoadPackedPair(input, x, r, next, inNz, rows);
                auto src = input.DeQue<half>();
                if (inNz) {
                    Cast(val, src, RoundMode::CAST_NONE, 64, H/64, UnaryRepeatParams(1,2,8,8));
                    Cast(val[H], src[16], RoundMode::CAST_NONE, 64, H/64, UnaryRepeatParams(1,2,8,8));
                } else Cast(val, src, RoundMode::CAST_NONE, 2*H);
                Cast(t, src[2*H], RoundMode::CAST_NONE, 2*H);
                input.FreeTensor(src);
                PipeBarrier<PIPE_V>();
                Add(val, val, t, 2*H);
                PipeBarrier<PIPE_V>();
                auto out = output.AllocTensor<half>();
                Cast(out, val, RoundMode::CAST_NONE, 2*H);
                PipeBarrier<PIPE_V>();
                Cast(val, out, RoundMode::CAST_NONE, 2*H);
                output.EnQue(out);
                out=output.DeQue<half>();
                DataCopy(ro[row*H],out,2*H);
                output.FreeTensor(out);
                PipeBarrier<PIPE_V>();
                Mul(t, val, val, 2*H);
                PipeBarrier<PIPE_V>();
                ReduceSum<float>(s, t, quant.work.Get<float>(), H);
                PipeBarrier<PIPE_V>();
                ReduceSum<float>(s[8], t[H], quant.work.Get<float>()[128], H);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                s.SetValue(0, s.GetValue(0)*invDim + eps);
                s.SetValue(8, s.GetValue(8)*invDim + eps);
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
                Rsqrt(s, s, 16);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                Muls(val, val, s.GetValue(0), H);
                Muls(val[H], val[H], s.GetValue(8), H);
                PipeBarrier<PIPE_V>();
                Mul(val, val, weight, H);
                Mul(val[H], val[H], weight, H);
                PipeBarrier<PIPE_V>();
                quant.Pair(q, val, t, row);
            }
            quant.Store(q, base);
        }
    }
}


static bool pair_rows(uint32_t rows) {
    return rows >= 64 && rows <= 4096 && (rows % 64) == 0;
}

extern "C" int launch_dense_v11_norm(void *stream, uint8_t *x, uint8_t *r, uint8_t *w,
        uint8_t *ro, uint8_t *y, uint8_t *q, uint8_t *s, uint32_t rows, float eps, uint32_t nz) {
    if (!pair_rows(rows) || y || nz != 1)
        return launch_dense3_norm(stream, x, r, w, ro, y, q, s, rows, eps, nz);
    if (!x || !r || !w || !ro || !q || !s || !(eps > 0)) return -1;
    v11_dense4_norm<<<8, nullptr, stream>>>(x, r, w, ro, q, s, rows, 1.0f / H, eps, 0);
    return 0;
}

extern "C" int launch_dense_v11_norm_nz(void *stream, uint8_t *x, uint8_t *r, uint8_t *w,
        uint8_t *ro, uint8_t *y, uint8_t *q, uint8_t *s, uint32_t rows, float eps, uint8_t *spill) {
    if (!pair_rows(rows) || y || spill)
        return launch_dense3_norm_nz(stream, x, r, w, ro, y, q, s, rows, eps, spill);
    if (!x || !r || !w || !ro || !q || !s || !(eps > 0)) return -1;
    v11_dense4_norm<<<8, nullptr, stream>>>(x, r, w, ro, q, s, rows, 1.0f / H, eps, 1);
    return 0;
}

extern "C" int launch_dense_v11_swiglu(void *stream, uint8_t *gu, uint8_t *q, uint8_t *s,
        uint32_t rows, uint32_t inNz, uint32_t outNz) {
    if (!pair_rows(rows) || inNz != 1 || outNz != 1)
        return launch_dense3_swiglu(stream, gu, q, s, rows, inNz, outNz);
    if (!gu || !q || !s) return -1;
    v11_dense4_swiglu<<<8, nullptr, stream>>>(gu, q, s, rows);
    return 0;
}
