// SPDX-License-Identifier: Apache-2.0
// TP4 GDN: v10 stores, v8 FP32 math; full NZ [256,M,16] input ONLY.
// bash build_gdn_27b_310p.sh v11_conv_nz.cpp /tmp/libv11_conv_nz.so
#include "kernel_operator.h"

namespace {
// UB is [32,320] on one core. Across the eight cores only 1 and 3
// straddle a Q/K or K/V boundary. All columns are multiples of 16 halfs.
__aicore__ inline void StoreQkv(AscendC::GlobalTensor<half>& out,
                                AscendC::LocalTensor<half>& tile,
                                uint32_t rows, uint32_t t, uint32_t col, uint32_t n) {
    constexpr uint32_t d = 320;
    for (uint32_t left = col; left < col + d;) {
        const uint32_t base = left < 512 ? 0 : (left < 1024 ? 512 : 1024);
        const uint32_t width = base == 1024 ? 1536 : 512;
        const uint32_t right = col + d < base + width ? col + d : base + width;
        const uint32_t count = right - left;
        AscendC::DataCopy(out[rows * base + t * width + left - base], tile[left - col],
                          AscendC::DataCopyParams(static_cast<uint16_t>(n),
                                                  static_cast<uint16_t>(count / 16),
                                                  static_cast<uint16_t>((d - count) / 16),
                                                  static_cast<uint16_t>((width - count) / 16)));
        left = right;
    }
}
}  // namespace

namespace {
constexpr uint32_t C = 2560;
constexpr uint32_t CORES = 8;
constexpr uint32_t D = C / CORES;  // 320 channels, 5 FP32 vectors per row
constexpr uint32_t TILE = 32;
constexpr uint32_t H = 3;
constexpr uint32_t HALO = (TILE + H) * D;
constexpr uint32_t E = TILE * D;
}  // namespace

extern "C" __global__ __aicore__ void v11_conv_nz_fp16_kernel(
    __gm__ uint8_t* xPtr, __gm__ uint8_t* wPtr, __gm__ uint8_t* statePtr,
    __gm__ uint8_t* slotPtr, __gm__ uint8_t* initialPtr, __gm__ uint8_t* outPtr,
    uint32_t rows, uint32_t nzRows, uint32_t pitch, uint32_t slots, uint32_t stateLen,
    uint32_t ckptRow, __gm__ uint8_t* ckptSlotPtr) {
    // Each core owns disjoint channels for ALL times, including read and
    // writeback of initial state. A time split could race the first tile.
    const uint32_t col = AscendC::GetBlockIdx() * D;
    AscendC::GlobalTensor<int32_t> index;
    AscendC::GlobalTensor<bool> initial;
    index.SetGlobalBuffer((__gm__ int32_t*)slotPtr, 1);
    initial.SetGlobalBuffer((__gm__ bool*)initialPtr, 1);
    const int32_t slot = index.GetValue(0);
    if (slot < 0 || static_cast<uint32_t>(slot) >= slots) return;
    const bool warm = initial.GetValue(0) != 0;
    const uint64_t base = static_cast<uint64_t>(slot) * stateLen * C + col;
    AscendC::GlobalTensor<half> x, w, state, out;
    x.SetGlobalBuffer((__gm__ half*)xPtr, static_cast<uint64_t>(nzRows) * pitch);
    w.SetGlobalBuffer((__gm__ half*)wPtr, 4 * C);
    state.SetGlobalBuffer((__gm__ half*)statePtr, static_cast<uint64_t>(slots) * stateLen * C);
    out.SetGlobalBuffer((__gm__ half*)outPtr, rows * C);

    // ~216 KiB UB. Keep weights and FP32 scratch resident. Double buffer
    // input and output; one 2D DMA per interior tile (also for QKVZ views).
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> input;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> output;
    AscendC::TBuf<AscendC::TPosition::VECCALC> wb, wf, xf, acc, act;
    pipe.InitBuffer(input, 2, HALO * sizeof(half));
    pipe.InitBuffer(output, 2, E * sizeof(half));
    pipe.InitBuffer(wb, 4 * D * sizeof(half));
    pipe.InitBuffer(wf, 4 * D * sizeof(float));
    pipe.InitBuffer(xf, HALO * sizeof(float));
    pipe.InitBuffer(acc, E * sizeof(float));
    pipe.InitBuffer(act, E * sizeof(float));
    auto w16 = wb.Get<half>();
    auto w32 = wf.Get<float>();
    auto x32 = xf.Get<float>();
    auto sum = acc.Get<float>();
    auto y32 = act.Get<float>();
    constexpr uint16_t gap = (C - D) / 16;
    AscendC::DataCopy(w16, w[col], AscendC::DataCopyParams(4, D/16, gap, 0));
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
    AscendC::Cast(w32, w16, AscendC::RoundMode::CAST_NONE, 4 * D);
    AscendC::PipeBarrier<PIPE_V>();

    for (uint32_t t = 0; t < rows; t += TILE) {
        const uint32_t n = rows - t < TILE ? rows - t : TILE;
        const uint32_t start = t == 0 ? 0 : t - H;
        const uint16_t count = static_cast<uint16_t>(t == 0 ? n : n + H);
        auto tile = input.AllocTensor<half>();
        // Contiguous [20,35,16] with three slots in each stripe for the halo.
        if (t == 0 && warm) {
            for (uint32_t h = 0; h < H; ++h) {
                AscendC::DataCopy(tile[h * 16], state[base + h*C],
                                  AscendC::DataCopyParams(D/16, 1, 0, TILE + H - 1));
            }
        }
        AscendC::DataCopy(tile[t ? 0 : 16*H], x[col*nzRows + start*16],
                          AscendC::DataCopyParams(D/16, count, nzRows - count, TILE + H - count));
        input.EnQue(tile);
        auto chunk = input.DeQue<half>();
        const uint32_t skip = t == 0 && !warm ? H * D : 0;
        if (skip) AscendC::Duplicate<float>(x32, 0.0f, H * D);
        for (uint32_t j = 0; j < D; j += 64) {
            AscendC::Cast(x32[skip + j], chunk[(TILE + H)*j + (skip ? H*16 : 0)],
                          AscendC::RoundMode::CAST_NONE, 64, skip ? n : n + H,
                          AscendC::UnaryRepeatParams(1, TILE + H, D/8, 1));
        }
        input.FreeTensor(chunk);
        AscendC::PipeBarrier<PIPE_V>();

        // Repeat over time, broadcasting the same weight vector for each row.
        // No horizontal FP32 reductions or reassociation of taps.
        const uint8_t rep = static_cast<uint8_t>(n);
        const AscendC::BinaryRepeatParams p(1, 1, 1, D/8, D/8, 0);
        AscendC::Duplicate<float>(sum, 0.0f, n * D);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t k = 0; k <= H; ++k) {
            for (uint32_t j = 0; j < D; j += 64) {
                AscendC::MulAddDst(sum[j], x32[k*D+j], w32[k*D+j], 64, rep, p);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Silu(y32, sum, n * D);
        AscendC::PipeBarrier<PIPE_V>();
        auto y16 = output.AllocTensor<half>();
        AscendC::Cast(y16, y32, AscendC::RoundMode::CAST_NONE, n * D);
        AscendC::PipeBarrier<PIPE_V>();
        output.EnQue(y16);
        auto result = output.DeQue<half>();
        static_assert(D == 320 && TILE == 32 && C == 2560);
        StoreQkv(out, result, rows, t, col, n);
        output.FreeTensor(result);
    }
    // Optional mid-chunk 3-row raw input checkpoint saved to the 512-aligned slot.
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
    if (ckptRow >= H && ckptRow <= rows && ckptSlotPtr != nullptr) {
        AscendC::GlobalTensor<int32_t> ckptIndex;
        ckptIndex.SetGlobalBuffer((__gm__ int32_t*)ckptSlotPtr, 1);
        const int32_t ckptSlot = ckptIndex.GetValue(0);
        if (ckptSlot >= 0 && static_cast<uint32_t>(ckptSlot) < slots) {
            const uint64_t ckptBase = static_cast<uint64_t>(ckptSlot) * stateLen * C + col;
            for (uint32_t h = 0; h < H; ++h) {
                AscendC::DataCopy(w16[h*D], x[col*nzRows + (ckptRow - H + h)*16],
                                  AscendC::DataCopyParams(D/16, 1, nzRows - 1, 0));
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID5);
            AscendC::DataCopy(state[ckptBase], w16, AscendC::DataCopyParams(H, D/16, 0, gap));
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);
        }
    }
    // Last three true raw input rows; never read padding rows [rows..nzRows).
    for (uint32_t h = 0; h < H; ++h) {
        AscendC::DataCopy(w16[h*D], x[col*nzRows + (rows - H + h)*16],
                          AscendC::DataCopyParams(D/16, 1, nzRows - 1, 0));
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID5);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID5);
    AscendC::DataCopy(state[base], w16, AscendC::DataCopyParams(H, D/16, 0, gap));
}

extern "C" int launch_gdn_v11_conv_nz_ex(void* stream, void* x, void* w, void* state,
                                         void* slot, void* initial, void* out,
                                         uint32_t rows, uint32_t nzRows, uint32_t pitch,
                                         uint32_t slots, uint32_t stateLen,
                                         uint32_t ckptRow, void* ckptSlot) {
    if (!x || !w || !out || !state || !slot || !initial) return -1;
    if (rows < 32 || rows > 4096 || nzRows < rows || nzRows > 4096 || (nzRows % 16) != 0) return -1;
    if (pitch != 4096 || !slots || stateLen < H) return -1;
    if (ckptRow != 0 && (ckptRow < H || ckptRow > rows || !ckptSlot)) return -1;
    v11_conv_nz_fp16_kernel<<<CORES, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(w),
        reinterpret_cast<uint8_t*>(state), reinterpret_cast<uint8_t*>(slot),
        reinterpret_cast<uint8_t*>(initial), reinterpret_cast<uint8_t*>(out),
        rows, nzRows, pitch, slots, stateLen, ckptRow,
        reinterpret_cast<uint8_t*>(ckptSlot));
    return 0;
}

extern "C" int launch_gdn_v11_conv_nz(void* stream, void* x, void* w, void* state,
                                   void* slot, void* initial, void* out,
                                   uint32_t rows, uint32_t pitch, uint32_t slots, uint32_t stateLen) {
    return launch_gdn_v11_conv_nz_ex(
        stream, x, w, state, slot, initial, out,
        rows, rows, pitch, slots, stateLen, 0U, nullptr);
}
