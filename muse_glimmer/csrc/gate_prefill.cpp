// SPDX-License-Identifier: Apache-2.0
// Muse TP4 eager prefill only, dav-m200. Separate DSO, not vector.cpp.
// Build as in build.sh (vector), substituting gate_prefill for vector;
// exact command and NPU parity gate: ../tests/bench_gate_prefill.py.
// Inputs are finite ND FP16 [rows,1024]; provide a distinct output buffer.
#include "kernel_operator.h"
using namespace AscendC;

// Default: vector.cpp's FP32 sigmoid with two VREC refinements. Different
// torch_npu builds may use a different sigmoid. For isolated parity probes
// only, compile with 0 (FP32 VREC), 1 (one refinement), or -1 (FP16 VREC).
// Never select by speed alone: require exhaustive native half parity first.
#ifndef MUSE_GATE_MATH
#define MUSE_GATE_MATH 2
#endif
static_assert(MUSE_GATE_MATH >= -1 && MUSE_GATE_MATH <= 2);

namespace {
constexpr uint32_t D = 1024, R = 8, N = R * D, CORES = 8, STEP = R * CORES;
constexpr uint32_t MAX_ROWS = 204800;
using Input = TQue<QuePosition::VECIN, 2>;
// Two slots each of input pairs and output; three FP32 scratch planes.
static_assert((2 * 4 + 2 * 2 + 3 * 4) * N <= 256 * 1024 && N / 64 <= 255);

__aicore__ inline uint32_t Count(uint32_t row, uint32_t rows) {
    return rows - row < R ? (rows - row) * D : N;
}

__aicore__ inline void Fetch(Input& in, GlobalTensor<half> x, GlobalTensor<half> g,
                             uint32_t row, uint32_t rows) {
    const uint32_t n = Count(row, rows);
    auto pair = in.AllocTensor<half>();
    DataCopy(pair, x[row * D], n);
    DataCopy(pair[N], g[row * D], n);
    in.EnQue(pair);
}

#if MUSE_GATE_MATH >= 0
__aicore__ inline void SigmoidHalf(LocalTensor<half> y, LocalTensor<half> g,
                                   LocalTensor<float> d, uint32_t n) {
    auto r = d[N], error = d[2 * N];
    Cast(d, g, RoundMode::CAST_NONE, n); PipeBarrier<PIPE_V>();
    Muls(d, d, -1.0f, n); PipeBarrier<PIPE_V>();
    // Avoid inf * 0 in refinement. Both clamps saturate well outside the
    // FP16 sigmoid range; the product must happen AFTER the half cast.
    Mins(d, d, 40.0f, n); PipeBarrier<PIPE_V>();
    Maxs(d, d, -40.0f, n); PipeBarrier<PIPE_V>();
    Exp(d, d, n); PipeBarrier<PIPE_V>();
    Adds(d, d, 1.0f, n); PipeBarrier<PIPE_V>();
    Reciprocal(r, d, n); PipeBarrier<PIPE_V>();
    for (int i = 0; i < MUSE_GATE_MATH; ++i) {
        Mul(error, d, r, n); PipeBarrier<PIPE_V>();
        Muls(error, error, -1.0f, n); PipeBarrier<PIPE_V>();
        Adds(error, error, 2.0f, n); PipeBarrier<PIPE_V>();
        Mul(r, r, error, n); PipeBarrier<PIPE_V>();
    }
    Cast(y, r, RoundMode::CAST_NONE, n);
}
#endif
}  // namespace

extern "C" __global__ __aicore__ void muse_gate_prefill(
        __gm__ uint8_t* xp, __gm__ uint8_t* gp, __gm__ uint8_t* yp, uint32_t rows) {
    GlobalTensor<half> x, g, y;
    x.SetGlobalBuffer((__gm__ half*)xp, rows * D);
    g.SetGlobalBuffer((__gm__ half*)gp, rows * D);
    y.SetGlobalBuffer((__gm__ half*)yp, rows * D);
    TPipe pipe;
    Input in;
    TQue<QuePosition::VECOUT, 2> out;
    pipe.InitBuffer(in, 2, 4 * N);
    pipe.InitBuffer(out, 2, 2 * N);
#if MUSE_GATE_MATH >= 0
    TBuf<TPosition::VECCALC> work;
    pipe.InitBuffer(work, 3 * N * 4);
    auto d = work.Get<float>();
#endif
    const uint32_t first = GetBlockIdx() * R;
    if (first < rows) Fetch(in, x, g, first, rows);
    for (uint32_t row = first; row < rows; row += STEP) {
        if (row + STEP < rows) Fetch(in, x, g, row + STEP, rows);
        const uint32_t n = Count(row, rows);
        auto pair = in.DeQue<half>();
        auto tile = out.AllocTensor<half>();
#if MUSE_GATE_MATH >= 0
        SigmoidHalf(tile, pair[N], d, n);
#else
        Muls(tile, pair[N], (half)-1.0f, n); PipeBarrier<PIPE_V>();
        Exp(tile, tile, n); PipeBarrier<PIPE_V>();
        Adds(tile, tile, (half)1.0f, n); PipeBarrier<PIPE_V>();
        Reciprocal(tile, tile, n);
#endif
        PipeBarrier<PIPE_V>();
        Mul(tile, tile, pair, n);
        in.FreeTensor(pair);
        out.EnQue(tile);
        tile = out.DeQue<half>();
        DataCopy(y[row * D], tile, n);
        out.FreeTensor(tile);
    }
}

extern "C" int launch_muse_gate_prefill(void* stream, uint8_t* x, uint8_t* g,
                                         uint8_t* y, uint32_t rows) {
    if (!x || !g || !y || !rows || rows > MAX_ROWS || x == y || g == y) return -1;
    if (((uintptr_t)x | (uintptr_t)g | (uintptr_t)y) % 32) return -1;
    muse_gate_prefill<<<CORES, nullptr, stream>>>(x, g, y, rows);
    return 0;
}
