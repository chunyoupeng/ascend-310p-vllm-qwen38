// SPDX-License-Identifier: Apache-2.0
// dav-m200: 4x12x128 GDN norm+SiLU/sigmoid+quant, z ND or full NZ QKVZ.
// The v5 ABI is untouched. Compile only this standalone DSO for the overlay.
#define QWEN38_GDN_HELPERS_ONLY
#include "gdn_27b_ascendc_310p.cpp"
using namespace AscendC;
namespace {
constexpr uint32_t D = 1536, N = 4 * D, H = 48;
using Scratch = TBuf<TPosition::VECCALC>;
using In = TQue<QuePosition::VECIN, 2>;

__aicore__ inline void Load(In& xy, GlobalTensor<half>& x, GlobalTensor<half>& z,
                           uint32_t m, uint32_t base, uint32_t pitch) {
    auto pair = xy.AllocTensor<half>();
    DataCopy(pair, x[base*D], N);
    if (pitch) {
        DataCopy(pair[N], z[base*pitch], DataCopyParams(4, D/16, (pitch-D)/16, 0));
    } else {
        DataCopy(pair[N], z[2560*m + 16*base], DataCopyParams(D/16, 4, m-4, 0));
    }
    xy.EnQue(pair);
}
}  // namespace

extern "C" __global__ __aicore__ void v11_gdn_norm_kernel(
    __gm__ uint8_t* xp, __gm__ uint8_t* zp, __gm__ uint8_t* wp, __gm__ uint8_t* qp,
    __gm__ uint8_t* sp, uint32_t m, uint32_t pitch, float eps, uint32_t act, uint32_t nz) {
    GlobalTensor<half> x, z, weight;
    GlobalTensor<int8_t> q;
    GlobalTensor<float> scales;
    x.SetGlobalBuffer((__gm__ half*)xp, m*D);
    z.SetGlobalBuffer((__gm__ half*)zp, pitch ? ((m-1)*pitch + D) : m*4096);
    weight.SetGlobalBuffer((__gm__ half*)wp, 128);
    q.SetGlobalBuffer((__gm__ int8_t*)qp, m*D);
    scales.SetGlobalBuffer((__gm__ float*)sp, m);
    TPipe pipe;
    In xy;
    TQue<QuePosition::VECOUT, 2> oq;
    Scratch a, b, w, tmp, fold, br, sum, fp16, s, peaks, work;
    pipe.InitBuffer(xy, 2, 2*N*2);
    pipe.InitBuffer(oq, 2, N);
    pipe.InitBuffer(a, N*4);
    pipe.InitBuffer(b, N*4);
    pipe.InitBuffer(w, N*4);
    pipe.InitBuffer(tmp, N*4);
    pipe.InitBuffer(fold, H*64*4);
    pipe.InitBuffer(br, H*8*4);
    pipe.InitBuffer(sum, H*4);
    pipe.InitBuffer(fp16, N*2);
    pipe.InitBuffer(s, 32);
    pipe.InitBuffer(peaks, 4*32);
    pipe.InitBuffer(work, 4*WORK_FLOATS*4);
    auto val = a.Get<float>(), gate = b.Get<float>(), wf = w.Get<float>();
    auto t = tmp.Get<float>(), f = fold.Get<float>(), inv = br.Get<float>();
    auto v = sum.Get<float>(), sc = s.Get<float>(), maxima = peaks.Get<float>();
    auto halfL = fp16.Get<half>();
    DataCopy(halfL, weight, 128);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
    const uint32_t first = GetBlockIdx() * 8;
    Load(xy, x, z, m, first, pitch);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
    Cast(wf, halfL, RoundMode::CAST_NONE, 128);
    PipeBarrier<PIPE_V>();
    for (uint32_t i = 1; i < H; ++i) DataCopy(wf[i*128], wf, 128);
    PipeBarrier<PIPE_V>();
    for (uint32_t group = first; group < m; group += 64) {
        for (uint32_t base = group; base < group+8; base += 4) {
            const uint32_t next = base == group ? group+4 : group+64;
            if (next < m) Load(xy, x, z, m, next, pitch);
            auto pair = xy.DeQue<half>();
            Cast(val, pair, RoundMode::CAST_NONE, N);
            if (pitch) Cast(gate, pair[N], RoundMode::CAST_NONE, N);
            else for (uint32_t j = 0; j < 4; ++j) {
                Cast(gate[j*D], pair[N + j*16], RoundMode::CAST_NONE,
                     64, D/64, UnaryRepeatParams(1, 4, 8, 16));
            }
            xy.FreeTensor(pair);
            PipeBarrier<PIPE_V>();
            Mul(t, val, val, N);
            PipeBarrier<PIPE_V>();
            Add(f, t, t[64], 64, H, BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float>(v, f, 64, H, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            Muls(v, v, 1.0f/128.0f, H);
            PipeBarrier<PIPE_V>();
            Adds(v, v, eps, H);
            PipeBarrier<PIPE_V>();
            Rsqrt(v, v, H);
            PipeBarrier<PIPE_V>();
            Brcb(inv, v, H/8, BrcbRepeatParams(1, 8));
            PipeBarrier<PIPE_V>();
            Mul(val, val, inv, 64, H, BinaryRepeatParams(1, 1, 0, 16, 16, 1));
            Mul(val[64], val[64], inv, 64, H, BinaryRepeatParams(1, 1, 0, 16, 16, 1));
            PipeBarrier<PIPE_V>();
            Mul(val, val, wf, N);
            if (act) Silu(t, gate, N);
            else VectorSigmoidF32(t, gate, N);
            PipeBarrier<PIPE_V>();
            Mul(val, val, t, N);
            PipeBarrier<PIPE_V>();
            Abs(t, val, N);
            PipeBarrier<PIPE_V>();
            // Keep the scalar division and exact clamp/rounding contract;
            // the only shared sync is after four independent row reductions.
            for (uint32_t j = 0; j < 4; ++j) {
                ReduceMax<float>(maxima[8*j], t[j*D], work.Get<float>()[j*WORK_FLOATS], D, false);
            }
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            for (uint32_t j = 0; j < 4; ++j) {
                const float peak = maxima.GetValue(8*j);
                sc.SetValue(base - group + j, peak * (1.0f/127.0f));
                Muls(val[j*D], val[j*D], peak > 0.f ? 127.0f / peak : 0.f, D);
            }
            PipeBarrier<PIPE_V>();
            Mins(val, val, 127.f, N);
            PipeBarrier<PIPE_V>();
            Maxs(val, val, -127.f, N);
            PipeBarrier<PIPE_V>();
            Cast(halfL, val, RoundMode::CAST_NONE, N);
            PipeBarrier<PIPE_V>();
            auto out = oq.AllocTensor<int8_t>();
            if (nz) {
                for (uint32_t j = 0; j < 4; ++j) {
                    Cast(out[j*32], halfL[j*D], RoundMode::CAST_ROUND,
                         128, D/128, UnaryRepeatParams(4, 1, 16, 8));
                }
            } else Cast(out, halfL, RoundMode::CAST_ROUND, N);
            oq.EnQue(out);
            auto y = oq.DeQue<int8_t>();
            if (base != group) {
                SetFlag<HardEvent::S_MTE3>(EVENT_ID3);
                WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
                DataCopy(scales[group], sc, 8);
                SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
            }
            if (nz) DataCopy(q[base*32], y, DataCopyParams(D/32, 4, 0, m-4));
            else DataCopy(q[base*D], y, N);
            oq.FreeTensor(y);
            if (base != group) WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
        }
    }
}

extern "C" int launch_gdn_v11_norm(void* stream, void* x, void* z, void* w, void* q, void* s,
                                   uint32_t m, uint32_t pitch, float eps, uint32_t act, uint32_t nz) {
    if (!x || !z || !w || !q || !s || m < 64 || m > 4096 || (m % 64) != 0 || act > 1 || nz > 1 ||
        (pitch && pitch != 4096 && pitch != 1536)) return -1;
    v11_gdn_norm_kernel<<<8, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(z), reinterpret_cast<uint8_t*>(w),
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(s), m, pitch, eps, act, nz);
    return 0;
}
