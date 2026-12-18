// SPDX-License-Identifier: Apache-2.0
// bash build_gdn_27b_310p.sh v10_conv.cpp /tmp/libv10_conv.so
// Recompile only the v8 output store. Keep the original DSO for all other calls.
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

#define QWEN38_V10_QKV_STORE
#define v8_conv_prefill_fp16_kernel v10_conv_qkv_fp16_kernel
#define launch_gdn_v8_conv launch_gdn_v10_conv_qkv
#define launch_gdn_v8_conv_ckpt launch_gdn_v10_conv_qkv_ckpt
#include "v8_conv.cpp"
