// SPDX-License-Identifier: Apache-2.0
// Experimental v11/v12 prefill. Opt-in only, see patches/v11_attn_prefill.py.
// dav-m200. One request, 6 Q heads sharing one K/V, D=256. Arbitrary single-seq
// rows (1..4096) and kv_len (rows..204800). Input/output ND [Q,6,256], cache NZ64
// [capacity,16,64,16]. Caller supplies the current INT32[3200] block table.
#include "kernel_operator.h"

using namespace AscendC;
namespace {
constexpr uint32_t CORES = 8, H = 6, R = 64, T = 256, D = 256, PAGE = 64, TABLE = 3200;
constexpr uint32_t F = R * 16, S = R * T, KV = T * D, P = PAGE * D;
constexpr float NEG = -1.0e30f;
// UB: logits/PV and O ping-pong (128 KiB), cast (32), tree (36),
// diagonal (16), stats (1.25), table (12.5), bank/mask padding (1.0). No GM scratch.
static_assert(2*S*4 + S*2 + (9*F + R*R + 5*R + TABLE + 256)*4 <= 256*1024);
static_assert((2*S + 4*KV)*2 <= 1024*1024); // L1
static_assert(2*S*2 <= 64*1024 && KV <= 64*1024 && 2*S*4 <= 256*1024); // L0A/B/C

__aicore__ inline void Broadcast(LocalTensor<float> dst, LocalTensor<float> src) {
    Brcb(dst, src, 8, BrcbRepeatParams(2, 16));
    Brcb(dst[8], src, 8, BrcbRepeatParams(2, 16));
    PipeBarrier<PIPE_V>();
}

// Each NZ column fractal has R rows of 16. Compact the maximum via
// [16,R,16] -> [16,R,8] -> [16,R] first. Keep the original FP32 sum tree
// (16 fractals first) so reordering does not perturb the denominator.
template<bool MAXIMUM>
__aicore__ inline void ReduceRows(LocalTensor<float> dst, LocalTensor<float> x,
                                  LocalTensor<float> tmp) {
    if constexpr (MAXIMUM) {
        Max(tmp,x,x[8],64,128,BinaryRepeatParams(1,2,2,8,16,16)); PipeBarrier<PIPE_V>();
        auto w=tmp[8*F];
        BlockReduceMax<float>(w,tmp,128,64,1,1,8); PipeBarrier<PIPE_V>();
        Max(w,w,w[512],512); PipeBarrier<PIPE_V>();
        Max(w,w,w[256],256); PipeBarrier<PIPE_V>();
        Max(w,w,w[128],128); PipeBarrier<PIPE_V>();
        Max(dst,w,w[64],64);
    } else {
        Add(tmp, x, x[8*F], 8*F); PipeBarrier<PIPE_V>();
        Add(tmp, tmp, tmp[4*F], 4*F); PipeBarrier<PIPE_V>();
        Add(tmp, tmp, tmp[2*F], 2*F); PipeBarrier<PIPE_V>();
        Add(tmp, tmp, tmp[F], F); PipeBarrier<PIPE_V>();
        Add(tmp[F], tmp, tmp[8], 8, R, BinaryRepeatParams(1, 1, 1, 1, 2, 2));
        PipeBarrier<PIPE_V>();
        BlockReduceSum<float>(dst, tmp[F], 8, 64, 1, 1, 8);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void InitMask(LocalTensor<float> mask) {
    Duplicate<float>(mask, 0.0f, R*R);
    PipeBarrier<PIPE_V>();
    for (uint32_t f = 0; f < R/16; ++f) {
        if (f) Duplicate<float>(mask[f*F], NEG, f*256);
        for (uint32_t r = 0; r < 15; ++r) {
            uint64_t bits[2] = {(0xffffULL << (r+1)) & 0xffffULL, 0};
            Duplicate<float>(mask[f*F + f*256 + r*16], NEG, bits, 1, 1, 2);
        }
    }
    PipeBarrier<PIPE_V>();
}

// Exact causal + tail-page mask on NZ score tile x[16, R, 16] for unaligned
// start positions or partial last Q-tiles: keep iff pos_k < length and
// pos_k <= pos + r. Overwrites masked lanes directly with NEG.
__aicore__ inline void ApplyExactMask(LocalTensor<float> x, uint32_t tileStart,
                                      uint32_t pos, uint32_t validRows, uint32_t length) {
    const uint32_t lastPos = pos + validRows - 1;
    for (uint32_t f = 0; f < 16; ++f) {
        const uint32_t k0 = tileStart + f * 16;
        if (k0 + 15 <= pos) continue;
        if (k0 > lastPos) {
            Duplicate<float>(x[f * F], NEG, (16 - f) * F);
            break;
        }
        const uint32_t fullMask = (k0 > pos) ? ((k0 - pos < validRows) ? (k0 - pos) : validRows) : 0;
        if (fullMask) Duplicate<float>(x[f * F], NEG, fullMask * 16);
        const uint32_t partialEnd = (k0 + 15 > pos)
            ? ((k0 + 15 - pos < validRows) ? (k0 + 15 - pos) : validRows)
            : 0;
        for (uint32_t r = fullMask; r < partialEnd; ++r) {
            const uint32_t keep = (pos + r) - k0 + 1;
            uint64_t bits[2] = {(0xffffULL << keep) & 0xffffULL, 0};
            Duplicate<float>(x[f * F + r * 16], NEG, bits, 1, 1, 2);
        }
        if (validRows < R) {
            if (k0 >= length) {
                Duplicate<float>(x[f * F + validRows * 16], NEG, (R - validRows) * 16);
            } else if (k0 + 15 >= length) {
                const uint32_t keep = length - k0;
                uint64_t bits[2] = {(0xffffULL << keep) & 0xffffULL, 0};
                Duplicate<float>(x[f * F + validRows * 16], NEG, bits,
                                 static_cast<uint8_t>(R - validRows), 1, 2);
            }
        }
    }
    PipeBarrier<PIPE_V>();
}

// Two [16,128,16] K slabs plus four page-major V pages in each L1 slot.
// Clamp out-of-range logical page indices on the tail tile to numPages - 1.
__aicore__ inline void Fetch(LocalTensor<half> slot, GlobalTensor<half> k,
                            GlobalTensor<half> v, LocalTensor<int32_t> bt,
                            uint32_t tile, uint32_t numPages) {
    for (uint32_t j = 0; j < 4; ++j) {
        const uint32_t pageIdx = tile * 4 + j;
        const uint32_t clamped = pageIdx < numPages ? pageIdx : (numPages - 1);
        uint32_t page = static_cast<uint32_t>(bt.GetValue(clamped));
        auto key = slot[(j/2)*2*P + (j%2)*PAGE*16];
        DataCopy(key, k[page*P], DataCopyParams(16, 64, 0, 64));
        DataCopy(slot[KV+j*P], v[page*P], P);
    }
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
}

__aicore__ inline void LoadV(LocalTensor<half> b, LocalTensor<half> val) {
    LoadData2DParams ld(0, 16, 4, 0, 0, true, 0);
    for (uint32_t f = 0; f < 8; ++f)
        LoadData(b[f*4096], val[(f/4)*P+(f%4)*256], ld);
}

// Q stays in the low 32 KiB of L0A. Two N=128 MMADs fill one score tile.
// While softmax consumes that tile, MTE1 transposes the first half of V.
__aicore__ inline void StartQK(LocalTensor<float> c, LocalTensor<half> a,
                              LocalTensor<half> b, LocalTensor<half> slot) {
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    MmadParams mm;
    mm.m=R; mm.n=128; mm.k=D; mm.cmatrixInitVal=true; mm.cmatrixSource=false;
    LoadData2DParams ld(0, 128, 1, 0, 0, false, 0);
    for (uint32_t i = 0; i < 2; ++i) {
        LoadData(b, slot[i*KV/2], ld);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
        Mmad(c[i*S/2], a, b, mm);
        if (i == 1) SetFlag<HardEvent::M_V>(EVENT_ID0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    }
}

// Compute each 128-key half of P just before its MMAD. After PV0 starts,
// vector Exp1 and cast1 overlap the Cube and second V transpose. Both
// halves share the same FP32 maximum and unrounded probability sum.
template<uint32_t I>
__aicore__ inline void StartPV(LocalTensor<float> x, LocalTensor<half> p,
                              LocalTensor<float> c, LocalTensor<half> a,
                              LocalTensor<half> b, LocalTensor<half> p1,
                              LocalTensor<half> slot) {
    constexpr uint32_t off = I*S/2;
    Exp(x[off], x[off], S/2); PipeBarrier<PIPE_V>();
    Muls(x[off], x[off], 32768.0f, S/2); PipeBarrier<PIPE_V>();
    Cast(p[off], x[off], RoundMode::CAST_NONE, S/2);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(p1[off], p[off], S/2);
    SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
    MmadParams mm;
    mm.m=R; mm.n=D; mm.k=128; mm.cmatrixSource=false;
    LoadData2DParams ld(0, 8, 4, 0, 0, false, 0);
    WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
    auto pa = a[S+off];
    for (uint32_t j = 0; j < 4; ++j)
        LoadData(pa[j*2048], p1[off+j*256], ld);
    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
    mm.cmatrixInitVal = I == 0;
    Mmad(c[S], pa, b, mm);
    if constexpr (I == 1) SetFlag<HardEvent::M_V>(EVENT_ID1);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    if constexpr (I == 0) LoadV(b, slot[KV+KV/2]);
}

__aicore__ inline void ToUB(LocalTensor<float> dst, LocalTensor<float> src) {
    DataCopyEnhancedParams opt;
    opt.blockMode = BlockMode::BLOCK_MODE_MATRIX;
    DataCopy(dst, src, DataCopyParams(1, S/256, 0, 0), opt);
    PipeBarrier<PIPE_V>();
}
} // namespace

extern "C" __global__ __aicore__ void v11_prefill_nz64(
    __gm__ uint8_t* qPtr, __gm__ uint8_t* kPtr, __gm__ uint8_t* vPtr,
    __gm__ uint8_t* tablePtr, __gm__ uint8_t* outPtr,
    uint32_t capacity, uint32_t rows, uint32_t length) {
    GlobalTensor<half> q, k, v, out;
    GlobalTensor<int32_t> table;
    q.SetGlobalBuffer((__gm__ half*)qPtr, rows*H*D);
    k.SetGlobalBuffer((__gm__ half*)kPtr, capacity*P);
    v.SetGlobalBuffer((__gm__ half*)vPtr, capacity*P);
    table.SetGlobalBuffer((__gm__ int32_t*)tablePtr, TABLE);
    out.SetGlobalBuffer((__gm__ half*)outPtr, rows*H*D);
    TPipe pipe;
    TBuf<TPosition::A1> qa1, pa1;
    TBuf<TPosition::B1> kv1;
    TBuf<TPosition::A2> ab;
    TBuf<TPosition::B2> bb;
    TBuf<TPosition::CO1> cb;
    TBuf<TPosition::CO2> ub;
    TBuf<TPosition::VECCALC> tmpBuf, btBuf, diagBuf;
    TBuf<TPosition::VECOUT> halfBuf;
    pipe.InitBuffer(qa1, S*2);
    pipe.InitBuffer(pa1, S*2);
    pipe.InitBuffer(kv1, 4*KV*2);
    pipe.InitBuffer(ab, 2*S*2);
    pipe.InitBuffer(bb, KV);
    pipe.InitBuffer(cb, 2*S*4);
    pipe.InitBuffer(ub, (2*S+128)*4);
    pipe.InitBuffer(tmpBuf, (9*F+5*R+128)*4);
    pipe.InitBuffer(btBuf, TABLE*4);
    pipe.InitBuffer(diagBuf, R*R*4);
    pipe.InitBuffer(halfBuf, S*2);
    auto q1 = qa1.Get<half>(), p1 = pa1.Get<half>(), kv = kv1.Get<half>();
    auto a = ab.Get<half>(), b = bb.Get<half>(), p = halfBuf.Get<half>();
    auto c = cb.Get<float>(), pair = ub.Get<float>(), diag = diagBuf.Get<float>();
    auto tmp = tmpBuf.Get<float>()[64], m = tmp[9*F], l = m[R], alpha = l[R];
    auto newMax = alpha[R], sum = newMax[R];
    auto bt = btBuf.Get<int32_t>();
    DataCopy(bt, table, TABLE);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    InitMask(diag);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    const uint32_t numPages = (length + PAGE - 1) / PAGE;
    const uint32_t qBlocks = (rows + R - 1) / R;
    for (uint32_t i=0; i<numPages; ++i) {
        if (static_cast<uint32_t>(bt.GetValue(i)) >= capacity) {
            // Invalid block metadata is outside the backend contract. Never
            // dereference that page, or return uninitialized allocator data.
            Duplicate<half>(p, static_cast<half>(0.0f), S);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            for (uint32_t job=GetBlockIdx(); job<qBlocks*H; job+=CORES) {
                const uint32_t start = (job / H) * R;
                const uint32_t validRows = rows - start < R ? rows - start : R;
                const uint32_t base = (start * H + job % H) * D;
                for (uint32_t f=0; f<16; ++f)
                    DataCopy(out[base+f*16], p[f*F], DataCopyParams(validRows, 1, 0, H*16-1));
            }
            return;
        }
    }

    // Every group of T consecutive query tokens gives 24 equal-size jobs:
    // three per core, visiting the same logical pages for L2 reuse.
    for (uint32_t job = GetBlockIdx(); job < qBlocks*H; job += CORES) {
        const uint32_t start = (job / H) * R;
        const uint32_t validRows = rows - start < R ? rows - start : R;
        const uint32_t base = (start * H + job % H) * D;
        const uint32_t pos = length - rows + start;
        const uint32_t lastPos = pos + validRows - 1;
        const uint32_t tiles = lastPos / T + 1;
        if (validRows < R) {
            Duplicate<half>(p, static_cast<half>(0.0f), S);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(q1, p, S);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        for (uint32_t f=0; f<16; ++f)
            DataCopy(q1[f*F], q[base+f*16], DataCopyParams(validRows, 1, H*16-1, 0));
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
        Fetch(kv, k, v, bt, 0, numPages);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
        LoadData2DParams ldQ(0, 16, 4, 0, 0, false, 0);
        for (uint32_t i = 0; i < 4; ++i) LoadData(a[i*4096], q1[i*256], ldQ);
        StartQK(c, a, b, kv);
        Duplicate<float>(m, NEG, R);
        Duplicate<float>(l, 0.0f, R);
        PipeBarrier<PIPE_V>();
        for (uint32_t t = 0; t < tiles; ++t) {
            const uint32_t off = (t%2)*2*KV;
            auto x = pair[(t%2)*(S+64)], prev = pair[((t+1)%2)*(S+64)];
            if (t+1 < tiles) {
                if (t) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                Fetch(kv[2*KV-off], k, v, bt, t+1, numPages);
            }
            WaitFlag<HardEvent::M_V>(EVENT_ID0);
            ToUB(x, c);
            // M may reuse the score region in L0C only after ToUB. Issue
            // QK(t+1) here so it overlaps the FP32 softmax for tile t.
            if (t+1 < tiles) {
                SetFlag<HardEvent::V_M>(EVENT_ID0);
                WaitFlag<HardEvent::V_M>(EVENT_ID0);
                StartQK(c, a, b, kv[2*KV-off]);
            }
            LoadV(b, kv[off+KV]);
            Muls(x, x, 0.0625f, S);
            PipeBarrier<PIPE_V>();
            const uint32_t tileStart = t * T;
            if (tileStart + T - 1 > pos) {
                if ((pos % R) == 0 && validRows == R) {
                    uint32_t begin = (pos%T)*R;
                    Add(x[begin], x[begin], diag, R*R);
                    if (begin+R*R < S) Duplicate<float>(x[begin+R*R], NEG, S-begin-R*R);
                    PipeBarrier<PIPE_V>();
                } else {
                    ApplyExactMask(x, tileStart, pos, validRows, length);
                }
            }
            ReduceRows<true>(newMax, x, tmp);
            Max(newMax, newMax, m, R); PipeBarrier<PIPE_V>();
            Sub(alpha, m, newMax, R); PipeBarrier<PIPE_V>();
            Exp(alpha, alpha, R);
            DataCopy(m, newMax, R);
            Broadcast(tmp, newMax);
            #pragma unroll
            for (uint32_t f=0; f<16; ++f) Sub(x[f*F], x[f*F], tmp, 64, 16, BinaryRepeatParams(1,1,1,8,8,8));
            PipeBarrier<PIPE_V>();
            StartPV<0>(x, p, c, a, b, p1, kv[off]);
            StartPV<1>(x, p, c, a, b, p1, kv[off]);
            if (t+2 < tiles) SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            // During PV(t) reduce the unrounded probabilities and rescale
            // O(t-1). The score buffer is reused only after that reduction.
            ReduceRows<false>(sum, x, tmp);
            Mul(l, l, alpha, R); PipeBarrier<PIPE_V>();
            Add(l, l, sum, R);
            Broadcast(tmp, alpha);
            if (t) {
                #pragma unroll
                for (uint32_t f=0; f<16; ++f) Mul(prev[f*F], prev[f*F], tmp, 64, 16, BinaryRepeatParams(1,1,1,8,8,8));
                PipeBarrier<PIPE_V>();
            }
            WaitFlag<HardEvent::M_V>(EVENT_ID1);
            ToUB(x, c[S]);
            if (t) { Add(x,x,prev,S); PipeBarrier<PIPE_V>(); }
        }
        auto result = pair[((tiles-1)%2)*(S+64)];
        Reciprocal(alpha, l, R); PipeBarrier<PIPE_V>();
        Mul(l, l, alpha, R); PipeBarrier<PIPE_V>();
        Muls(l, l, -1.0f, R); PipeBarrier<PIPE_V>();
        Adds(l, l, 2.0f, R); PipeBarrier<PIPE_V>();
        Mul(alpha, alpha, l, R); PipeBarrier<PIPE_V>();
        Broadcast(tmp, alpha);
        for (uint32_t f=0; f<16; ++f) Mul(result[f*F], result[f*F], tmp, F);
        PipeBarrier<PIPE_V>();
        Cast(p, result, RoundMode::CAST_NONE, S/2);
        Cast(p[S/2], result[S/2], RoundMode::CAST_NONE, S/2);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        for (uint32_t f=0; f<16; ++f)
            DataCopy(out[base+f*16], p[f*F], DataCopyParams(validRows, 1, 0, H*16-1));
        PipeBarrier<PIPE_ALL>(); // next job may overwrite Q, K/V, and output scratch
    }
}

extern "C" int launch_full_attn_v11_prefill(void* stream, uint8_t* q, uint8_t* k,
    uint8_t* v, uint8_t* table, uint8_t* out, uint32_t capacity,
    uint32_t rows, uint32_t length) {
    const uint32_t numPages = (length + PAGE - 1) / PAGE;
    if (!q || !k || !v || !table || !out || !capacity || capacity > 65536 ||
        !rows || rows > 4096 || length < rows ||
        length > TABLE*PAGE || numPages > capacity) return -1;
    v11_prefill_nz64<<<CORES, nullptr, stream>>>(q, k, v, table, out, capacity, rows, length);
    return 0;
}
