// SPDX-License-Identifier: Apache-2.0
// Adapted from qwen38_v2/csrc/v11_qbm.cpp. Call CANN's QuantBatchMatmulV3 directly, bypassing the aclnn ND output path.
#include <acl/acl.h>
#include <acl/acl_op_compiler.h>
#include <cstdint>

namespace {
struct Call {
    aclTensorDesc *d[7] = {};
    aclDataBuffer *b[7] = {};
    aclopAttr *attr = aclopCreateAttr();

    ~Call() {
        for (int i = 0; i < 7; ++i) {
            if (b[i]) aclDestroyDataBuffer(b[i]);
            if (d[i]) aclDestroyTensorDesc(d[i]);
        }
        if (attr) aclopDestroyAttr(attr);
    }

    int bind(int i, const char *name, void *ptr, int64_t m, int64_t k, aclDataType type) {
        const int64_t shape[] = {m, k};
        const int block = type == ACL_INT8 ? 32 : 16;
        const int64_t storage[] = {k / block, m / 16, 16, block};
        if (!ptr) {
            d[i] = aclCreateTensorDesc(ACL_DT_UNDEFINED, 0, nullptr, ACL_FORMAT_UNDEFINED);
            b[i] = aclCreateDataBuffer(nullptr, 0);
        } else if (type == ACL_FLOAT) {
            d[i] = aclCreateTensorDesc(type, 1, shape, ACL_FORMAT_ND);
            b[i] = aclCreateDataBuffer(ptr, m * 4);
        } else {
            d[i] = aclCreateTensorDesc(type, 2, shape, ACL_FORMAT_ND);
            if (!d[i] || aclSetTensorStorageFormat(d[i], ACL_FORMAT_FRACTAL_NZ) ||
                aclSetTensorStorageShape(d[i], 4, storage)) return -10-i;
            b[i] = aclCreateDataBuffer(ptr, m * k * (32 / block));
        }
        if (!d[i] || !b[i]) return -20-i;
        aclSetTensorDescName(d[i], name);
        return 0;
    }
};
}

extern "C" int launch_muse_qbm(void *stream, void *x, void *w, void *ws, void *xs,
                               void *y, uint32_t m, uint32_t k, uint32_t n) {
    if (!x || !w || !ws || !xs || !y || m < 64 || m > 4096 || (m % 64) != 0
        || !((k == 6656 && (n == 9984 || n == 1280)) ||
             ((k == 4992 || k == 1024) && n == 6656))) return -1;
    Call c;
    if (!c.attr) return -2;
    int rc;
    if ((rc = c.bind(0, "x1", x, m, k, ACL_INT8)) ||
        (rc = c.bind(1, "x2", w, n, k, ACL_INT8)) ||
        (rc = c.bind(2, "scale", ws, n, 1, ACL_FLOAT)) ||
        (rc = c.bind(3, "offset", nullptr, 0, 0, ACL_FLOAT)) ||
        (rc = c.bind(4, "bias", nullptr, 0, 0, ACL_FLOAT)) ||
        (rc = c.bind(5, "pertoken_scale", xs, m, 1, ACL_FLOAT)) ||
        (rc = c.bind(6, "y", y, m, n, ACL_FLOAT16)) ||
        (rc = aclopSetAttrInt(c.attr, "dtype", 1)) ||
        (rc = aclopSetAttrBool(c.attr, "transpose_x1", false)) ||
        (rc = aclopSetAttrBool(c.attr, "transpose_x2", true)) ||
        (rc = aclopSetAttrInt(c.attr, "group_size", 0))) return rc;
    return aclopCompileAndExecute("QuantBatchMatmulV3", 6, c.d, c.b, 1, c.d+6, c.b+6,
                                  c.attr, ACL_ENGINE_SYS, ACL_COMPILE_SYS, nullptr, stream);
}
