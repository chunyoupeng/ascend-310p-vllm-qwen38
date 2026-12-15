// SPDX-License-Identifier: Apache-2.0
// Standalone A/B DSO, NOT a drop-in replacement. Include the unchanged A side
// to compare the exact same compiler/CANN, Rsqrt and sigmoid implementations.
#include "dense_attn_27b_ascendc_310p.cpp"

using namespace AscendC;
namespace {
constexpr uint32_t H = 5120, F = 4352, TILE = 4;
using In = TQue<QuePosition::VECIN, 2>;
using Out = TQue<QuePosition::VECOUT, 2>;
using Scratch = TBuf<TPosition::VECCALC>;

// Quantize four rows into one queue item. Preserve both clamps, scalar FP32
// division, FP16 intermediate and CAST_ROUND. For NZ, cast directly into
// [K/32,4,32] in UB, then issue 128 B, not 32 B, bursts to each GM stripe.
template<uint32_t D>
struct QuantTile {
    Out output;
    Scratch tmp16, work, maximum, scales;
    GlobalTensor<int8_t> q;
    GlobalTensor<float> scale;
    uint32_t m, nz;

    __aicore__ inline void Init(TPipe &pipe, __gm__ uint8_t *qp, __gm__ uint8_t *sp,
                                uint32_t rows, uint32_t packed) {
        m = rows;
        nz = packed;
        pipe.InitBuffer(output, 2, TILE * D);
        pipe.InitBuffer(tmp16, D * 2);
        pipe.InitBuffer(work, WORK_FLOATS * 4);
        pipe.InitBuffer(maximum, 32);
        pipe.InitBuffer(scales, 32);
        q.SetGlobalBuffer((__gm__ int8_t *)qp, m * D);
        scale.SetGlobalBuffer((__gm__ float *)sp, m);
    }

    __aicore__ inline void Row(LocalTensor<int8_t> dst, LocalTensor<float> x,
                               LocalTensor<float> scratch, uint32_t row) {
        auto maxL = maximum.Get<float>();
        auto halfL = tmp16.Get<half>();
        Abs(scratch, x, D);
        PipeBarrier<PIPE_V>();
        ReduceMax<float>(maxL, scratch, work.Get<float>(), D, false);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        const float peak = maxL.GetValue(0);
        const float s = peak > 0 ? peak * (1.0f / 127.0f) : 0.0f;
        const float inv = peak > 0 ? 127.0f / peak : 0.0f;
        scales.Get<float>().SetValue(row % 8, s);
        Muls(x, x, inv, D);
        PipeBarrier<PIPE_V>();
        Mins(x, x, 127.0f, D);
        PipeBarrier<PIPE_V>();
        Maxs(x, x, -127.0f, D);
        PipeBarrier<PIPE_V>();
        Cast(halfL, x, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        if (nz) {
            Cast(dst[(row % TILE) * 32], halfL, RoundMode::CAST_ROUND, 128,
                 D / 128, UnaryRepeatParams(TILE, 1, 4 * TILE, 8));
        } else {
            Cast(dst[(row % TILE) * D], halfL, RoundMode::CAST_ROUND, D);
        }
    }

    __aicore__ inline void Store(LocalTensor<int8_t> dst, uint32_t base) {
        output.EnQue(dst);
        auto tile = output.DeQue<int8_t>();
        // Publish full 32 B scales before the large DMA. Nothing can overwrite
        // this UB slot until MTE3_S, and each core owns distinct groups of 8.
        if (base % 8 == TILE) {
            SetFlag<HardEvent::S_MTE3>(EVENT_ID3);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
            DataCopy(scale[base - TILE], scales.Get<float>(), 8);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
        }
        if (nz) {
            DataCopy(q[base * 32], tile, DataCopyParams(D / 32, TILE, 0, m - TILE));
        } else {
            DataCopy(q[base * D], tile, TILE * D);
        }
        output.FreeTensor(tile);
        if (base % 8 == TILE) WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
    }
};

__aicore__ inline void LoadNorm(In &input, GlobalTensor<half> x, GlobalTensor<half> r,
                                uint32_t row) {
    auto buf = input.AllocTensor<half>();
    DataCopy(buf, x[row * H], H);
    DataCopy(buf[H], r[row * H], H);
    input.EnQue(buf);
}

__aicore__ inline void LoadNz(In &input, GlobalTensor<half> x, uint32_t base, uint32_t rows) {
    auto buf = input.AllocTensor<half>();
    DataCopy(buf, x[base * 16], DataCopyParams(H / 16, TILE, rows - TILE, 0));
    input.EnQue(buf);
}

__aicore__ inline void LoadGu(In &input, GlobalTensor<half> gu, uint32_t base,
                              uint32_t rows, uint32_t packed) {
    auto buf = input.AllocTensor<half>();
    if (packed) {
        // FP16 [2F/16,M,16] -> [2F/16,4,16] in UB. 544 DMA bursts.
        DataCopy(buf, gu[base * 16], DataCopyParams(2 * F / 16, TILE, rows - TILE, 0));
    } else {
        DataCopy(buf, gu[base * 2 * F], TILE * 2 * F);
    }
    input.EnQue(buf);
}

__aicore__ inline void GuPair(LocalTensor<float> dst, LocalTensor<half> in,
                              uint32_t first, uint32_t channel, uint32_t packed) {
    for (uint32_t j = 0; j < 2; ++j) {
        if (packed) {
            // Read the four separated 16-half blocks per 64-float repeat.
            Cast(dst[j * F], in[(first + j) * 16 + channel * TILE * F], RoundMode::CAST_NONE,
                 64, F / 64, UnaryRepeatParams(1, TILE, 8, 4 * TILE));
        } else {
            Cast(dst[j * F], in[((first + j) * 2 + channel) * F], RoundMode::CAST_NONE, F);
        }
    }
}
} // namespace

extern "C" __global__ __aicore__ void v11_dense_norm(
        __gm__ uint8_t *xp, __gm__ uint8_t *rp, __gm__ uint8_t *wp,
        __gm__ uint8_t *rop, __gm__ uint8_t *yp, __gm__ uint8_t *qp, __gm__ uint8_t *sp,
        uint32_t rows, float invDim, float eps, uint32_t emit, uint32_t packed,
        uint32_t inNz, __gm__ uint8_t *spill) {
    GlobalTensor<half> x, r, w, ro, y, nd;
    if (spill) nd.SetGlobalBuffer((__gm__ half *)spill, rows * H);
    x.SetGlobalBuffer((__gm__ half *)xp, rows * H);
    r.SetGlobalBuffer((__gm__ half *)rp, rows * H);
    w.SetGlobalBuffer((__gm__ half *)wp, H);
    ro.SetGlobalBuffer((__gm__ half *)rop, rows * H);
    if (emit) y.SetGlobalBuffer((__gm__ half *)yp, rows * H);
    TPipe pipe;
    In input, residual;
    Out output;
    Scratch wf, xf, tmp, sum, scalar;
    QuantTile<H> quant;
    quant.Init(pipe, qp, sp, rows, packed);
    pipe.InitBuffer(input, 2, inNz ? TILE * 2 * H : 4 * H);
    pipe.InitBuffer(residual, inNz ? 2 : 1, 2 * H);
    pipe.InitBuffer(output, (inNz && emit) ? 1 : 2, ((emit ? 4 : 2) + (spill ? 2 : 0)) * H);
    pipe.InitBuffer(wf, 4 * H);
    pipe.InitBuffer(xf, 4 * H);
    pipe.InitBuffer(tmp, 4 * H);
    pipe.InitBuffer(sum, 32);
    pipe.InitBuffer(scalar, 32);
    auto weight = wf.Get<float>(), val = xf.Get<float>(), t = tmp.Get<float>();
    auto s = sum.Get<float>(), a = scalar.Get<float>();
    auto w16 = residual.AllocTensor<half>();
    DataCopy(w16, w, H);
    residual.EnQue(w16);
    Duplicate<float>(a, 1.0f, 8);
    const uint32_t first = GetBlockIdx() * 8;
    if (inNz) LoadNz(input, x, first, rows);
    else LoadNorm(input, x, r, first);
    w16 = residual.DeQue<half>();
    Cast(weight, w16, RoundMode::CAST_NONE, H);
    residual.FreeTensor(w16);
    if (inNz) {
        auto rv = residual.AllocTensor<half>();
        DataCopy(rv, r[first * H], H);
        residual.EnQue(rv);
    }
    PipeBarrier<PIPE_V>();
    Adds(weight, weight, 1.0f, H);
    for (uint32_t group = first; group < rows; group += 64) {
        for (uint32_t base = group; base < group + 8; base += TILE) {
            auto q = quant.output.AllocTensor<int8_t>();
            LocalTensor<half> tile;
            if (inNz) {
                const uint32_t nextBase = base == group ? base + TILE : group + 64;
                if (nextBase < rows) LoadNz(input, x, nextBase, rows);
                tile = input.DeQue<half>();
            }
            for (uint32_t row = base; row < base + TILE; ++row) {
                const uint32_t next = row % 8 == 7 ? group + 64 : row + 1;
                if (inNz) {
                    if (next < rows) {
                        auto nr = residual.AllocTensor<half>();
                        DataCopy(nr, r[next * H], H);
                        residual.EnQue(nr);
                    }
                    Cast(val, tile[(row-base)*16], RoundMode::CAST_NONE, 64, H/64,
                         UnaryRepeatParams(1, TILE, 8, 4*TILE));
                    auto rv = residual.DeQue<half>();
                    Cast(t, rv, RoundMode::CAST_NONE, H);
                    residual.FreeTensor(rv);
                } else {
                    if (next < rows) LoadNorm(input, x, r, next);
                    auto in = input.DeQue<half>();
                    Cast(val, in, RoundMode::CAST_NONE, H);
                    Cast(t, in[H], RoundMode::CAST_NONE, H);
                    input.FreeTensor(in);
                }
                PipeBarrier<PIPE_V>();
                auto out = output.AllocTensor<half>();
                if (spill) {
                    Cast(out[2*H], val, RoundMode::CAST_NONE, H);
                    PipeBarrier<PIPE_V>();
                }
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
                if (emit) Cast(out[H], val, RoundMode::CAST_NONE, H);
                output.EnQue(out);
                auto dst = output.DeQue<half>();
                DataCopy(ro[row * H], dst, H);
                if (emit) DataCopy(y[row * H], dst[H], H);
                if (spill) DataCopy(nd[row*H], dst[2*H], H);
                output.FreeTensor(dst);
                quant.Row(q, val, t, row);
            }
            if (inNz) input.FreeTensor(tile);
            quant.Store(q, base);
        }
    }
}

extern "C" __global__ __aicore__ void v11_dense_swiglu(
        __gm__ uint8_t *gp, __gm__ uint8_t *qp, __gm__ uint8_t *sp,
        uint32_t rows, uint32_t inNz, uint32_t outNz) {
    GlobalTensor<half> gu;
    gu.SetGlobalBuffer((__gm__ half *)gp, rows * 2 * F);
    TPipe pipe;
    In input;
    Scratch gate, tmp;
    QuantTile<F> quant;
    quant.Init(pipe, qp, sp, rows, outNz);
    // UB: 139264 input + 69632 FP32 + 34816 output + 8704 qHalf + 1088 scratch.
    pipe.InitBuffer(input, 2, TILE * 4 * F);
    pipe.InitBuffer(gate, 8 * F);
    pipe.InitBuffer(tmp, 8 * F);
    auto val = gate.Get<float>(), t = tmp.Get<float>();
    const uint32_t first = GetBlockIdx() * 8;
    LoadGu(input, gu, first, rows, inNz);
    for (uint32_t group = first; group < rows; group += 64) {
        for (uint32_t base = group; base < group + 8; base += TILE) {
            const uint32_t next = base == group ? group + TILE : group + 64;
            if (next < rows) LoadGu(input, gu, next, rows, inNz);
            auto in = input.DeQue<half>();
            auto q = quant.output.AllocTensor<int8_t>();
            for (uint32_t j = 0; j < TILE; j += 2) {
                GuPair(val, in, j, 0, inNz);
                PipeBarrier<PIPE_V>();
                VectorSigmoidF32(t, val, 2 * F);
                Mul(val, val, t, 2 * F);
                PipeBarrier<PIPE_V>();
                GuPair(t, in, j, 1, inNz);
                PipeBarrier<PIPE_V>();
                Mul(val, val, t, 2 * F);
                PipeBarrier<PIPE_V>();
                quant.Row(q, val, t, base + j);
                quant.Row(q, val[F], t[F], base + j + 1);
            }
            input.FreeTensor(in);
            quant.Store(q, base);
        }
    }
}

static bool v11_rows(uint32_t rows) {
    return rows == 2048 || rows == 1792 || rows == 4096 || rows == 3584;
}

extern "C" int launch_dense_v11_norm(void *stream, uint8_t *x, uint8_t *r, uint8_t *w,
        uint8_t *ro, uint8_t *y, uint8_t *q, uint8_t *s, uint32_t rows, float eps, uint32_t nz) {
    if (!x || !r || !w || !ro || !q || !s || !v11_rows(rows) || nz > 1 || !(eps > 0)) return -1;
    v11_dense_norm<<<8, nullptr, stream>>>(x, r, w, ro, y, q, s, rows, 1.0f / H, eps, y != nullptr, nz, 0, nullptr);
    return 0;
}

extern "C" int launch_dense_v11_swiglu(void *stream, uint8_t *gu, uint8_t *q, uint8_t *s,
        uint32_t rows, uint32_t inNz, uint32_t outNz) {
    if (!gu || !q || !s || !v11_rows(rows) || inNz > 1 || outNz > 1) return -1;
    v11_dense_swiglu<<<8, nullptr, stream>>>(gu, q, s, rows, inNz, outNz);
    return 0;
}

// x is a single half-batch of physically packed FP16. r, ro, y and optional
// deinterleaved x (needed at DFlash taps) are ND. Never alias x and spill.
extern "C" int launch_dense_v11_norm_nz(void *stream, uint8_t *x, uint8_t *r, uint8_t *w,
        uint8_t *ro, uint8_t *y, uint8_t *q, uint8_t *s, uint32_t rows, float eps, uint8_t *spill) {
    if (!x || !r || !w || !ro || !q || !s || !v11_rows(rows) || !(eps > 0) ||
        (spill && (!y || spill == x))) return -1;
    v11_dense_norm<<<8, nullptr, stream>>>(x, r, w, ro, y, q, s, rows, 1.0f / H, eps, y != nullptr, 1, 1, spill);
    return 0;
}
