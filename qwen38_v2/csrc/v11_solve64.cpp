// SPDX-License-Identifier: Apache-2.0
// dav-m200, B1. v11 diagonal solve + both WY merges, no intermediate GM.
// bash build_gdn_27b_310p.sh v11_solve64.cpp /tmp/libv11_solve64.so
#define QWEN38_GDN_HELPERS_ONLY
#include "gdn_27b_ascendc_310p.cpp"

namespace {
using namespace AscendC;

// The two 16x16 products are independent. Stack left operands vertically
// and right operands horizontally, and retain only the two diagonal tiles.
// K stays 16 (never pad a reduction), and every intermediate product is
// rounded to half before its second MM, as in the original torch.bmm pair.
struct Merge64 {
    TBuf<TPosition::A1> l1;
    TBuf<TPosition::A2> l0a;
    TBuf<TPosition::B2> l0b;
    TBuf<TPosition::CO1> l0c;
    TBuf<TPosition::CO2> result;
    TBuf<TPosition::VECCALC> halfTmp;

    __aicore__ inline void Init(TPipe& pipe) {
        pipe.InitBuffer(l1, 3 * 1024 * sizeof(half));
        pipe.InitBuffer(l0a, 1024 * sizeof(half));
        pipe.InitBuffer(l0b, 1024 * sizeof(half));
        pipe.InitBuffer(l0c, 1024 * sizeof(float));
        pipe.InitBuffer(result, 1024 * sizeof(float));
        pipe.InitBuffer(halfTmp, 1024 * sizeof(half));
    }

    template<uint32_t K>
    __aicore__ inline void Product(LocalTensor<half> lhs, LocalTensor<half> rhs) {
        auto a = l0a.Get<half>();
        auto b = l0b.Get<half>();
        auto c = l0c.Get<float>();
        auto out = result.Get<float>();
        SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID5);
        WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID5);
        GdnHandMmadL1ToUbNz<false, false>(out, lhs, rhs, a, b, c, 32, 32, K);
    }

    template<uint32_t K>
    __aicore__ inline void Level(LocalTensor<half> y) {
        auto bot = l1.Get<half>();
        auto off = bot[1024];
        auto top = bot[2048];
        auto c = result.Get<float>();
        auto h = halfTmp.Get<half>();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID5);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID5);
        const DataCopyParams stripe(K, 1, 3, 0);
        for (uint32_t i = 0; i < 2; ++i) {
            // 16: two 16x16 tiles (rows/cols 0 and 32); 32: two
            // consecutive NZ slabs for the columns of a 32x32 matrix.
            uint32_t base = i * (K == 16 ? 32 * 65 : 16);
            uint32_t dst = i * 16 * K;
            DataCopy(bot[dst], y[base + K*65], stripe);
            DataCopy(off[dst], y[base + K*64], stripe);
            DataCopy(top[dst], y[base], stripe);
        }
        Product<K>(bot, off);
        if constexpr (K == 16) {
            Cast(h, c, RoundMode::CAST_NONE, 256);
            Cast(h[256], c[768], RoundMode::CAST_NONE, 256);
        } else {
            Cast(h, c, RoundMode::CAST_NONE, 1024);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID5);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID5);
        DataCopy(bot, h, 32*K);
        Product<K>(bot, top);
        for (uint32_t i = 0; i < 2; ++i) {
            uint32_t base = i * (K == 16 ? 32 * 65 : 16);
            uint32_t src = i * (K == 16 ? 768 : 512);
            Cast(y[base + K*64], c[src], RoundMode::CAST_NONE, 16, K,
                 UnaryRepeatParams(1, 1, 4, 2));
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Finish(LocalTensor<half> y) {
        Level<16>(y);
        Level<32>(y);
    }
};
}  // namespace

#define QWEN38_V11_SOLVE64
#define launch_gdn_v11_solve launch_gdn_v11_solve64
#define gdn_v11_solve_fp16_kernel gdn_v11_solve64_fp16_kernel
#include "v11_solve.cpp"
