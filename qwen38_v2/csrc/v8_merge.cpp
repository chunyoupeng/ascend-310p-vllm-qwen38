// SPDX-License-Identifier: Apache-2.0
// TP4 GDN WY merge: DMA only. Four FP16 BMM calls remain in PyTorch.
// bash build_gdn_27b_310p.sh v8_merge.cpp /tmp/libv8_merge.so
#include "kernel_operator.h"

namespace {
constexpr uint32_t CORES = 8;
constexpr uint32_t TILE = 12;  // Every accepted block count is a multiple of TILE.
constexpr uint32_t S16 = 16 * 16;
constexpr uint32_t S32 = 32 * 32;
constexpr uint32_t S64 = 64 * 64;
}  // namespace

// Stage 0: A -> d0,d1,off (in [top half N; bottom half N] batch order).
// Stage 1: A + merged16 -> top,bot,off32 and update A's two 16x16 blocks.
// Stage 2: merged32 -> A's bottom left. All strides in units of 32 bytes.
extern "C" __global__ __aicore__ void gdn_v8_merge_fp16_kernel(
    __gm__ uint8_t* aPtr, __gm__ uint8_t* d0Ptr, __gm__ uint8_t* d1Ptr,
    __gm__ uint8_t* offPtr, __gm__ uint8_t* mergedPtr, uint32_t n, uint32_t stage) {
    AscendC::GlobalTensor<half> a, d0, d1, off, merged;
    a.SetGlobalBuffer((__gm__ half*)aPtr, n * S64);
    const uint32_t elems = n * (stage == 0 ? 2 * S16 : S32);
    if (stage != 2) {
        d0.SetGlobalBuffer((__gm__ half*)d0Ptr, elems);
        d1.SetGlobalBuffer((__gm__ half*)d1Ptr, elems);
        off.SetGlobalBuffer((__gm__ half*)offPtr, elems);
    }
    if (stage != 0) {
        merged.SetGlobalBuffer((__gm__ half*)mergedPtr, n * (stage == 1 ? 2 * S16 : S32));
    }
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
    constexpr uint32_t pitch = TILE * S32;
    pipe.InitBuffer(buf, 3 * pitch * sizeof(half));
    auto u = buf.Get<half>();
    const AscendC::DataCopyParams read16(16, 1, 3, 0);
    const AscendC::DataCopyParams read32(32, 2, 2, 0);
    const AscendC::DataCopyParams write16(16, 1, 1, 3);
    const AscendC::DataCopyParams write32(32, 2, 0, 2);
    for (uint32_t b = AscendC::GetBlockIdx() * TILE; b < n; b += CORES * TILE) {
        if (stage == 0) {
            for (uint32_t h = 0; h < 2; ++h) {
                for (uint32_t i = 0; i < TILE; ++i) {
                    const uint32_t src = (b+i)*S64 + h*(32*64+32);
                    const uint32_t dst = (h*TILE+i)*S16;
                    AscendC::DataCopy(u[dst], a[src], read16);
                    AscendC::DataCopy(u[pitch+dst], a[src+16*64+16], read16);
                    AscendC::DataCopy(u[2*pitch+dst], a[src+16*64], read16);
                }
            }
        } else if (stage == 1) {
            for (uint32_t i = 0; i < TILE; ++i) {
                const uint32_t base = (b+i)*S64;
                for (uint32_t h = 0; h < 2; ++h) {
                    const uint32_t src = base + h*(32*64+32);
                    const uint32_t dst = h*pitch + i*S32;
                    // Three disjoint pieces, including the original upper-right.
                    AscendC::DataCopy(u[dst], a[src], AscendC::DataCopyParams(16, 2, 2, 0));
                    AscendC::DataCopy(u[dst+16*32+16], a[src+16*64+16], AscendC::DataCopyParams(16, 1, 3, 1));
                    AscendC::DataCopy(u[dst+16*32], merged[(h*n+b+i)*S16], AscendC::DataCopyParams(16, 1, 0, 1));
                }
                AscendC::DataCopy(u[2*pitch+i*S32], a[base+32*64], read32);
            }
        } else {
            AscendC::DataCopy(u, merged[b*S32], pitch);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        if (stage == 0) {
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t dst = (h*n+b)*S16;
                const uint32_t src = h*TILE*S16;
                AscendC::DataCopy(d0[dst], u[src], TILE*S16);
                AscendC::DataCopy(d1[dst], u[pitch+src], TILE*S16);
                AscendC::DataCopy(off[dst], u[2*pitch+src], TILE*S16);
            }
        } else if (stage == 1) {
            AscendC::DataCopy(d0[b*S32], u, pitch);
            AscendC::DataCopy(d1[b*S32], u[pitch], pitch);
            AscendC::DataCopy(off[b*S32], u[2*pitch], pitch);
            for (uint32_t i = 0; i < TILE; ++i) {
                const uint32_t dst = (b+i)*S64 + 16*64;
                const uint32_t src = i*S32 + 16*32;
                AscendC::DataCopy(a[dst], u[src], write16);
                AscendC::DataCopy(a[dst+32*64+32], u[pitch+src], write16);
            }
        } else {
            for (uint32_t i = 0; i < TILE; ++i) {
                AscendC::DataCopy(a[(b+i)*S64+32*64], u[i*S32], write32);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

extern "C" int launch_gdn_v8_merge(void* stream, void* a, void* d0, void* d1,
                                   void* off, void* merged, uint32_t n, uint32_t stage) {
    if ((n != 336 && n != 384 && n != 672 && n != 768) || stage > 2 || !a ||
        (stage < 2 && (!d0 || !d1 || !off)) || (stage > 0 && !merged)) return -1;
    gdn_v8_merge_fp16_kernel<<<CORES, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(a), reinterpret_cast<uint8_t*>(d0),
        reinterpret_cast<uint8_t*>(d1), reinterpret_cast<uint8_t*>(off),
        reinterpret_cast<uint8_t*>(merged), n, stage);
    return 0;
}
