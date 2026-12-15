// SPDX-License-Identifier: Apache-2.0
// Experimental dav-m200 GDN diagonal solve for v9 half-chunks ONLY.
// bash build_gdn_27b_310p.sh v11_solve.cpp /tmp/libv11_solve.so
#include "kernel_operator.h"

namespace {
constexpr uint32_t N = 64, NN = N * N, PANEL = 16 * N;

// Four 16x16 diagonal tiles as [row, tile, column]. At step k, row k
// is already solved. Update *all* following rows from that one source.
// No reassociation: odd k starts with raw A; even k starts at +0.
// Keep a frozen copy of the original coefficients, not partial sums!
__aicore__ inline void SolvePanel(AscendC::LocalTensor<float>& a,
                                  AscendC::LocalTensor<float>& tmp) {
    auto odd = tmp[0];
    auto even = tmp[PANEL];
    auto solved = tmp[2 * PANEL];
    auto coeff = tmp[3 * PANEL];
    for (uint32_t d = 0; d < 4; ++d) {
        AscendC::DataCopy(odd[16 * d], a[16 * (N + 1) * d],
                          AscendC::DataCopyParams(16, 2, 6, 6));
    }
    AscendC::Duplicate<float>(even, 0.0f, PANEL);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::DataCopy(solved, odd, 2 * N); // rows 0 and 1 are unchanged
    AscendC::Brcb(coeff, odd, PANEL / 8, AscendC::BrcbRepeatParams(1, 9));
    AscendC::PipeBarrier<PIPE_V>();

    // Two 32-element instructions per k. Each visits one 8-float stripe
    // of all four tiles. The 32-byte-block strides for coeff[i,d,k,:]
    // are 18 between tiles, 72 between rows. solved[k] repeats unchanged.
    const AscendC::BinaryRepeatParams p(2, 2, 18, 8, 0, 72);
    for (uint32_t k = 1; k < 15; ++k) {
        const uint32_t dst = (k + 1) * N;
        const uint32_t src = k * N;
        const uint32_t val = (dst + k + (dst + k) / 8) * 8;
        const uint8_t count = static_cast<uint8_t>(15 - k);
        auto partial = (k & 1) ? odd[dst] : even[dst];
        AscendC::MulAddDst(partial, solved[src], coeff[val], 32, count, p);
        AscendC::MulAddDst(partial[8], solved[src + 8], coeff[val], 32, count, p);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(solved[dst], odd[dst], even[dst], N);
        AscendC::PipeBarrier<PIPE_V>();
    }
    for (uint32_t d = 0; d < 4; ++d) {
        AscendC::DataCopy(a[16 * (N + 1) * d], solved[16 * d],
                          AscendC::DataCopyParams(16, 2, 6, 6));
    }
}
}  // namespace

extern "C" __global__ __aicore__ void gdn_v11_solve_fp16_kernel(
    __gm__ uint8_t* kkPtr, __gm__ uint8_t* gPtr, __gm__ uint8_t* aPtr, uint32_t n) {
    AscendC::GlobalTensor<half> kk, out;
    AscendC::GlobalTensor<float> g;
    kk.SetGlobalBuffer((__gm__ half*)kkPtr, n * NN);
    out.SetGlobalBuffer((__gm__ half*)aPtr, n * NN);
    g.SetGlobalBuffer((__gm__ float*)gPtr, n * N);

    // 2*16 KiB in/out + 4*16 KiB matrices + 48 KiB panel + 2.75 KiB gate.
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inK, inG;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> output;
    AscendC::TBuf<AscendC::TPosition::VECCALC> work;
    pipe.InitBuffer(inK, 2, NN * sizeof(half));
    pipe.InitBuffer(inG, 2, N * sizeof(float));
    pipe.InitBuffer(output, 2, NN * sizeof(half));
    pipe.InitBuffer(work, (4 * NN + 12 * PANEL + 9 * N) * sizeof(float));
#ifdef QWEN38_V11_SOLVE64
    Merge64 merge;
    merge.Init(pipe);
#endif
    auto a = work.Get<float>();
    auto mask = a[NN];
    auto neg = a[2 * NN];
    auto diff = a[3 * NN];
    auto gate = a[4 * NN];
    auto broad = gate[N];
    auto panel = broad[8 * N];

    AscendC::Duplicate<float>(mask, 0.0f, NN);
    AscendC::PipeBarrier<PIPE_V>();
    for (uint32_t i = 1; i < N; ++i) {
        AscendC::Duplicate<float>(mask[i * N], 1.0f, i);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(neg, mask, -1.0f, NN);
    AscendC::PipeBarrier<PIPE_V>();

    for (uint32_t b = AscendC::GetBlockIdx(); b < n; b += AscendC::GetBlockNum()) {
        auto gi = inG.AllocTensor<float>();
        AscendC::DataCopy(gi, g[b * N], N);
        inG.EnQue(gi);
        auto ki = inK.AllocTensor<half>();
        AscendC::DataCopy(ki, kk[b * NN], NN);
        inK.EnQue(ki);
        gi = inG.DeQue<float>();
        AscendC::DataCopy(gate, gi, N);
        inG.FreeTensor(gi);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Brcb(broad, gate, 8, AscendC::BrcbRepeatParams(1, 8));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(diff, broad, gate, 64, N, AscendC::BinaryRepeatParams(1, 0, 1, 8, 1, 0));
        ki = inK.DeQue<half>();
        AscendC::Cast(a, ki, AscendC::RoundMode::CAST_NONE, NN);
        inK.FreeTensor(ki);
        AscendC::PipeBarrier<PIPE_V>();
        // Preserve the original mask / clamp / exp / multiply order even for -0.
        AscendC::Mul(diff, diff, mask, NN);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(diff, diff, 20.0f, NN);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(diff, diff, NN);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(diff, diff, neg, NN);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(a, a, diff, NN);
        AscendC::PipeBarrier<PIPE_V>();
        SolvePanel(a, panel);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        for (uint32_t i = 0; i < N; ++i) a.SetValue((N + 1) * i, 1.0f);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
        auto y = output.AllocTensor<half>();
        AscendC::Cast(y, a, AscendC::RoundMode::CAST_NONE, NN);
#ifdef QWEN38_V11_SOLVE64
        merge.Finish(y);
#endif
        output.EnQue(y);
        y = output.DeQue<half>();
        AscendC::DataCopy(out[b * NN], y, NN);
        output.FreeTensor(y);
    }
}

extern "C" int launch_gdn_v11_solve(void* stream, void* kk, void* g, void* a, uint32_t n) {
    if (!kk || !g || !a || (n != 384 && n != 336)) return -1;
    gdn_v11_solve_fp16_kernel<<<8, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(kk), reinterpret_cast<uint8_t*>(g),
        reinterpret_cast<uint8_t*>(a), n);
    return 0;
}
