// Experimental TP4 eager FP16 SUM, default 4096 x 5120. Build in an isolated
// directory with this revision's v7 source. Do not replace the release library.
//   bash build_shm.sh shm_hccl_v8.cpp /tmp/libshm_hccl_v8.so
// Run bench_v7_large.py with SHM_HCCL_V8_PIPE=1 and the above library.
// Set SHM_HCCL_V8_PIPE=2 instead for direct DMA to/from tmpfs without staging.
// Set SHM_HCCL_V8_MIN_ROWS=512 (512..4096) for 512..4096 x 5120 (element count only).
// SHM_HCCL_V8_THREADS=4,8,10 overrides only the pipeline's OpenMP team.
// For PIPE=1 only: SHM_HCCL_V8_SLOTS=1 or 2 reuses shared scratch. Default 0.
// SHM_HCCL_V8_LANE_GATHER=1 stripes gather across ranks for PIPE=1, SLOTS=1.
// Compare with bench_v8_rows.py --slots 1 --lane-gather (same library).
// SHM_HCCL_V11_LOCAL=1 with both options uses own shard in the DMA buffer.
// SHM_HCCL_FUSED_TP4=1 fuses publication, pairwise FP32 SUM and gather in V11 local mode.
// SHM_HCCL_STATS=1 logs exclusive critical-path phases on rank 0, not DMA times.
// A uses the pipeline, B/C are unchanged. Try SHM_HCCL_V8_TILES=4,8,16,32 or
// direct-only 10 (1 MiB SUM shards match the first-touch stripes of out_buf).
#define SHM_BUILD_V8
#include "shm_hccl_v7.cpp"

constexpr unsigned kDirect = 0x80;  // part of the per-rank vote, not an independent toggle
constexpr size_t kPipeBytes = 4096UL * 5120 * 2;
constexpr size_t kBlock = 64UL * 1024;
static_assert(kPipeBytes + kPipeBytes / 4 <= SLOT_SIZE, "rank-local input + SUM shard");
static_assert(kPipeBytes % (32 * 4 * kBlock) == 0, "integral blocks for 4096 rows");

static bool pipe_ready(DmaWorker *w) {
    if (!w->running) return false;
    int status;
    while (!(status = __atomic_load_n(&w->initialized, __ATOMIC_ACQUIRE))) sched_yield();
    return status == 1;
}

static void pipe_stop(DmaWorker *w) {
    if (!w->running) return;
    __atomic_store_n(&w->shutdown, 1, __ATOMIC_RELEASE);
    pthread_mutex_lock(&w->mu);
    pthread_cond_signal(&w->cv);
    pthread_mutex_unlock(&w->mu);
    pthread_join(w->thread, nullptr);
    pthread_cond_destroy(&w->cv);
    pthread_mutex_destroy(&w->mu);
    w->running = 0;
}

// Vote before v7's init_seq release. Zero means even v7 overlap is unsafe:
// a missing DMA worker would use one 20 MiB slot for a 40 MiB transfer.
// One means v7 overlap only; otherwise vote for the exact mode + tile count.
static void pipe_prepare(ShmComm *c) {
    if (c->world_size != 4 || !c->large_overlap || !c->local_h2d_buf ||
        !pipe_ready(&c->dma_worker)) return;
    uint32_t &vote = c->region->rank_sync[c->rank].pipe_vote;
    vote = 1;
    const char *on = getenv("SHM_HCCL_V8_PIPE");
    const bool direct = on && !strcmp(on, "2");
    if (!on || (!direct && strcmp(on, "1")) || c->fp16_reduce ||
        (!direct && (!c->local_h2d_pinned || c->local_h2d_size < kPipeBytes))) return;
    const char *s = getenv("SHM_HCCL_V8_TILES");
    unsigned tiles = 8;
    if (s && !strcmp(s, "4")) tiles = 4;
    else if (s && !strcmp(s, "16")) tiles = 16;
    else if (s && !strcmp(s, "32")) tiles = 32;
    else if (s && direct && !strcmp(s, "10")) tiles = 10;
    else if (s && strcmp(s, "8")) return;
    const char *rows = getenv("SHM_HCCL_V8_MIN_ROWS");
    unsigned min_rows = 4096;
    if (rows) {
        const size_t len = strlen(rows);
        if (len < 3 || len > 4 || strspn(rows, "0123456789") != len) return;
        min_rows = (unsigned)atoi(rows);
        if (min_rows < 512 || min_rows > 4096) return;
    }
    const char *reuse = getenv("SHM_HCCL_V8_SLOTS");
    unsigned slots = 0;
    if (!direct && reuse && !strcmp(reuse, "1")) slots = 1;
    if (!direct && reuse && !strcmp(reuse, "2")) slots = 2;
    const char *gather = getenv("SHM_HCCL_V8_LANE_GATHER");
    const unsigned striped = slots == 1 && gather && !strcmp(gather, "1");
    const char *local = getenv("SHM_HCCL_V11_LOCAL");
    const unsigned bypass = striped && local && !strcmp(local, "1");
    DmaWorker *w = &c->pipe_h2d;
    w->acl_ctx = c->acl_ctx;
    if (pthread_mutex_init(&w->mu, nullptr)) return;
    if (pthread_cond_init(&w->cv, nullptr)) {
        pthread_mutex_destroy(&w->mu);
        return;
    }
    if (pthread_create(&w->thread, nullptr, dma_worker_main, w)) {
        pthread_cond_destroy(&w->cv);
        pthread_mutex_destroy(&w->mu);
        return;
    }
    w->running = 1;
    // Encode the lower bound too: differing bounds could otherwise deadlock tails.
    if (pipe_ready(w)) vote = tiles | (direct ? kDirect : 0) | ((4096 - min_rows) << 8)
                              | (slots << 20) | (striped << 22) | (bypass << 23);
}

// The vote is immutable after initialization. A disagreement disables the pipe.
extern "C" unsigned shm_v8_slots(const ShmComm *c) {
    return c->pipe_tiles ? (c->region->rank_sync[c->rank].pipe_vote >> 20) & 3 : 0;
}

extern "C" unsigned shm_v8_lane_gather(const ShmComm *c) {
    return c->pipe_tiles ? (c->region->rank_sync[c->rank].pipe_vote >> 22) & 1 : 0;
}

extern "C" unsigned shm_v11_local(const ShmComm *c) {
    return c->pipe_tiles ? (c->region->rank_sync[c->rank].pipe_vote >> 23) & 1 : 0;
}

static void pipe_commit(ShmComm *c) {
    if (c->world_size != 4) return;
    const RankSync *rs = c->region->rank_sync;
    unsigned choice = rs[0].pipe_vote;
    for (int r = 0; r < 4; ++r) {
        if (!rs[r].pipe_vote) c->large_overlap = 0;
        if (rs[r].pipe_vote != choice) choice = 1;
    }
    if (c->large_overlap && choice > 1) {
        c->pipe_tiles = choice & 255;
        c->pipe_min_rows = 4096 - ((choice >> 8) & 0xfff);
    } else pipe_stop(&c->pipe_h2d);
    if (!c->rank) fprintf(stderr, "[shm_v8] TP4 tiles=%u direct=%d min_rows=%u votes=%u,%u,%u,%u large_overlap=%d\n",
        c->pipe_tiles & ~kDirect, !!(c->pipe_tiles & kDirect), c->pipe_min_rows, rs[0].pipe_vote,
        rs[1].pipe_vote, rs[2].pipe_vote, rs[3].pipe_vote, c->large_overlap);
}

// A failed synchronous worker copy can be retried before releasing its slot.
// Never restart an entire in-place AR: earlier tiles may already be overwritten.
static void pipe_wait(DmaWorker *w, bool callback) {
    dma_worker_wait(w);
    if (!w->result) return;
    if (callback) {
        // A host callback must not call ACL itself, including on retry.
        dma_worker_start(w, w->dst, w->src, w->bytes, w->kind);
        dma_worker_wait(w);
    } else {
        w->result = aclrtMemcpy(w->dst, w->bytes, w->src, w->bytes, w->kind);
    }
    if (w->result) {
        fprintf(stderr, "[shm_v8] DMA failed twice, kind=%d\n", w->kind);
        abort();
    }
}

static inline void pipe_publish(RankSync *rs, int rank, uint64_t RankSync::*field, uint64_t seq) {
    __atomic_store_n(&(rs[rank].*field), seq, __ATOMIC_RELEASE);
    for (int r = 0; r < 4; ++r) {
        unsigned spins = 0;
        while (__atomic_load_n(&(rs[r].*field), __ATOMIC_ACQUIRE) < seq) {
            if (++spins % 200000 == 0) sched_yield();
            else __asm__ volatile("yield" ::: "memory");
        }
    }
}

// Kunpeng 920: contiguous writes to pinned output, read next by H2D, not
// the local CPU. Each nonempty gather lane spans whole 128-byte lines.
// Leave shared input publication on ordinary memcpy: peers consume it soon.
static inline void gather_to_pin(uint8_t *dst, const uint8_t *src, size_t n) {
    for (size_t i = 0; i < n; i += 128) {
        if (i + 512 < n) __builtin_prefetch(src + i + 512, 0, 3);
        __asm__ volatile(
            "ldp q0, q1, [%[p]]\n"
            "ldp q2, q3, [%[p], #32]\n"
            "ldp q4, q5, [%[p], #64]\n"
            "ldp q6, q7, [%[p], #96]\n"
            "stnp q0, q1, [%[d]]\n"
            "stnp q2, q3, [%[d], #32]\n"
            "stnp q4, q5, [%[d], #64]\n"
            "stnp q6, q7, [%[d], #96]\n"
            :: [p] "r"(src+i), [d] "r"(dst+i)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "memory");
    }
    __asm__ volatile("dmb ishst" ::: "memory");
}

// Consume 8 half lanes. Round only after the same (0+1)+(2+3) tree as v7.
static inline float16x8_t sum4_half(const float16_t *a, const float16_t *b,
                                   const float16_t *c, const float16_t *d) {
    const auto x = vld1q_f16(a), y = vld1q_f16(b), z = vld1q_f16(c), w = vld1q_f16(d);
    const auto lo = vaddq_f32(
        vaddq_f32(vcvt_f32_f16(vget_low_f16(x)), vcvt_f32_f16(vget_low_f16(y))),
        vaddq_f32(vcvt_f32_f16(vget_low_f16(z)), vcvt_f32_f16(vget_low_f16(w))));
    const auto hi = vaddq_f32(
        vaddq_f32(vcvt_high_f32_f16(x), vcvt_high_f32_f16(y)),
        vaddq_f32(vcvt_high_f32_f16(z), vcvt_high_f32_f16(w)));
    return vcombine_f16(vcvt_f16_f32(lo), vcvt_f16_f32(hi));
}

// V11 local has one shared scratch slot. Keep both inter-rank publications
// unchanged so a peer can still use the original path or a smaller OMP team.
// Store our own SUM to the shared shard and pinned H2D buffer from registers;
// only the three remote shards need gathering after the second publication.
template<class Lap>
static void fused_tp4_tile(ShmRegion *reg, int rank, int nt, const uint8_t *input,
                           uint8_t *output, size_t part, uint64_t seq, Lap &lap) {
    const float16_t *src[4];
    for (int r = 0; r < 4; ++r)
        src[r] = reinterpret_cast<const float16_t *>((r == rank ? input : reg->in_buf[r]) + rank * part);
    auto *shared = reinterpret_cast<float16_t *>(reg->in_buf[rank] + kPipeBytes);
    auto *local = reinterpret_cast<float16_t *>(output + rank * part);
    #pragma omp parallel num_threads(nt)
    {
        const size_t tid = omp_get_thread_num(), team = omp_get_num_threads();
        const size_t stride = ((part + team * 128 - 1) / (team * 128)) * 128;
        const size_t i = tid * stride;
        const size_t n = i >= part ? 0 : (part - i < stride ? part - i : stride);
        if (n) {
            for (unsigned j = 1; j < 4; ++j) {
                const size_t at = (rank ^ j) * part + i;
                memcpy(reg->in_buf[rank] + at, input + at, n);
            }
        }
        #pragma omp barrier
        #pragma omp master
        {
            lap(1);
            pipe_publish(reg->rank_sync, rank, &RankSync::pipe_input, seq);
            lap(2);
        }
        #pragma omp barrier
        for (size_t k = i / 2; k < (i + n) / 2; k += 16) {
            if (k + 128 < (i + n) / 2) {
                __builtin_prefetch(src[rank ^ 2] + k + 128, 0, 0);
                __builtin_prefetch(src[rank ^ 3] + k + 128, 0, 0);
            }
            const auto x = sum4_half(src[0]+k, src[1]+k, src[2]+k, src[3]+k);
            const auto y = sum4_half(src[0]+k+8, src[1]+k+8, src[2]+k+8, src[3]+k+8);
            vst1q_f16(shared + k, x);
            vst1q_f16(shared + k + 8, y);
            __asm__ volatile("stnp %q0, %q1, [%2]" :: "w"(x), "w"(y), "r"(local + k) : "memory");
        }
        #pragma omp barrier
        #pragma omp master
        {
            lap(3);
            pipe_publish(reg->rank_sync, rank, &RankSync::pipe_sum, seq);
            lap(4);
        }
        #pragma omp barrier
        if (n) {
            for (unsigned j = 0; j < 3; ++j) {
                const unsigned r = rank ^ (1 + (tid + j) % 3);
                gather_to_pin(output + r * part + i, reg->in_buf[r] + kPipeBytes + i, n);
            }
        }
    }
}

static void pipe_impl(ShmComm *c, void *out, const void *in, size_t total, bool callback) {
    const int rank = c->rank;
    const char *threads = getenv("SHM_HCCL_V8_THREADS");
    int nt = c->max_omp_threads;
    if (threads && !strcmp(threads, "4")) nt = 4;
    else if (threads && !strcmp(threads, "8")) nt = 8;
    else if (threads && !strcmp(threads, "10")) nt = 10;
    const bool direct = (c->pipe_tiles & kDirect) != 0;
    unsigned tiles = c->pipe_tiles & ~kDirect;
    const unsigned slots = shm_v8_slots(c);
    const bool striped = shm_v8_lane_gather(c);
    const bool bypass = shm_v11_local(c);
    const char *fuse = getenv("SHM_HCCL_FUSED_TP4");
    const bool fused = bypass && fuse && !strcmp(fuse, "1");
    // With the Y 16-tile vote, use ~0.85 MiB DMA slices on the two
    // common halves only. All peers have the same bypass vote and size.
    if (bypass && tiles == 16) {
        if (total == 1792UL * 10240) tiles = 20;
        if (total == 2048UL * 10240) tiles = 24;
    }
    const bool trace = c->stats_mode >= 2 || (c->stats_mode == 1 && !rank);
    const uint64_t begin = trace ? mono_ns() : 0;
    uint64_t prev = begin, elapsed[8] = {};
    auto lap = [&](unsigned phase) {
        if (trace) {
            const uint64_t now = mono_ns();
            elapsed[phase] += now - prev;
            prev = now;
        }
    };
    // Each rank's shard starts on a 128 B line (64 FP16 elements), even
    // on the last tile: total is a multiple of 5120 * 2, hence of 4 * 128.
    // At >=512 rows and <=32 tiles, rounding up adds <16 KiB overall;
    // the last tile is nonempty (>=148 KiB) and 4*pitch fits 40 MiB of scratch.
    const size_t pitch = ((total + tiles * 512 - 1) / (tiles * 512)) * 512;
    auto tile_bytes = [&](unsigned t) { return t + 1 == tiles ? total - t * pitch : pitch; };
    auto *reg = c->region;
    auto *d2h = &c->dma_worker, *h2d = &c->pipe_h2d;
    auto *pin = static_cast<uint8_t *>(c->local_h2d_buf);
    auto *dst = static_cast<uint8_t *>(out);
    auto *src = static_cast<const uint8_t *>(in);
    // Retain v7's two-step footprint. Private tile sequences never overwrite
    // arrive/mid/done; a final global barrier protects reuse by other collectives.
    const uint64_t step = __atomic_add_fetch(&c->step, 2, __ATOMIC_SEQ_CST);
    auto input_slot = [&](unsigned t) {
        return direct ? reg->in_buf[rank] + t * pitch : pin + (t % 2) * pitch;
    };
    dma_worker_start(d2h, input_slot(0), src, pitch, ACL_MEMCPY_DEVICE_TO_HOST);
    for (unsigned t = 0; t < tiles; ++t) {
        const uint64_t seq = (step << 5) + t;
        const size_t off = t * pitch, bytes = tile_bytes(t), part = bytes / 4;
        uint8_t *input = input_slot(t);
        uint8_t *output = direct ? reg->out_buf + off : input + 2 * pitch;
        pipe_wait(d2h, callback);
        if (t + 1 < tiles) dma_worker_start(d2h, input_slot(t + 1),
            src + off + pitch, tile_bytes(t + 1), ACL_MEMCPY_DEVICE_TO_HOST);

        lap(0);  // exposed D2H wait + launch; overlaps the prior CPU tile
        // Pinned mode only. Even one shared slot is safe: pipe_sum(t-1)
        // finishes all reads of input t-1 before copy-in t; pipe_input(t)
        // finishes all gathers of sum t-1 before SUM t. DMA still uses its
        // original ping-pong buffers, never the recycled shared bytes.
        const size_t scratch = slots ? (t & (slots - 1)) * pitch : off;
        auto submit = [&]() {
            lap(5);
            if (t) pipe_wait(h2d, callback);
            dma_worker_start(h2d, dst + off, output, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
            lap(6);
        };
        if (fused) {
            fused_tp4_tile(reg, rank, nt, input, output, part, seq, lap);
            submit();
            continue;
        }
        if (bypass) {
            // Each rank sums only its own shard. Its own contribution can
            // remain in the completed D2H slot through the end of this SUM:
            // the next D2H writes the opposite slot. Other ranks read only
            // the other three quarters. No peer sees a private pointer.
            #pragma omp parallel num_threads(nt)
            {
                const size_t tid = omp_get_thread_num(), team = omp_get_num_threads();
                const size_t stride = ((part + team * 128 - 1) / (team * 128)) * 128;
                const size_t i = tid * stride;
                if (i < part) {
                    const size_t n = part - i < stride ? part - i : stride;
                    for (unsigned j = 1; j < 4; ++j) {
                        const size_t at = (rank ^ j) * part + i;
                        memcpy(reg->in_buf[rank] + scratch + at, input + at, n);
                    }
                }
            }
        } else if (!direct) {
            size_t pub_blk = kBlock;
            if (bytes < static_cast<size_t>(nt) * kBlock) {
                pub_blk = ((bytes / static_cast<size_t>(nt) + 127) / 128) * 128;
                if (pub_blk < 128) pub_blk = 128;
                if (pub_blk > kBlock) pub_blk = kBlock;
            }
            const size_t pub_blocks = (bytes + pub_blk - 1) / pub_blk;
            #pragma omp parallel for schedule(static) num_threads(nt)
            for (size_t b = 0; b < pub_blocks; ++b) {
                const size_t i = b * pub_blk;
                memcpy(reg->in_buf[rank] + scratch + i, input + i,
                       bytes - i < pub_blk ? bytes - i : pub_blk);
            }
        }
        lap(1);
        pipe_publish(reg->rank_sync, rank, &RankSync::pipe_input, seq);
        lap(2);
        const uint8_t *inputs[4];
        for (int r = 0; r < 4; ++r) inputs[r] = reg->in_buf[r] + scratch + rank * part;
        if (bypass) inputs[rank] = input + rank * part;
        const size_t sum_off = kPipeBytes + scratch / 4;
        uint8_t *shard = direct ? output + rank * part : reg->in_buf[rank] + sum_off;
        // Keep the same team for both copies and SUM even on a short tail.
        // With v7 thresholds a 10->4->10 cycle respawns 6 libgomp workers per tile.
        reduce_ptrs_to_dst(shard, inputs, 4, rank, 0, part / 2, 0, 0, 0, nt, 1, 1);
        lap(3);
        pipe_publish(reg->rank_sync, rank, &RankSync::pipe_sum, seq);
        lap(4);
        if (striped) {
            // Match the 64-element aligned SUM split. Each thread reads the
            // same slice from all four ranks, rotating which source goes first.
            // Slice boundaries are local: peers may have smaller OpenMP teams.
            #pragma omp parallel num_threads(nt)
            {
                const size_t tid = omp_get_thread_num(), team = omp_get_num_threads();
                const size_t stride = ((part + team * 128 - 1) / (team * 128)) * 128;
                const size_t i = tid * stride;
                if (i < part) {
                    const size_t n = part - i < stride ? part - i : stride;
                    for (unsigned j = 0; j < 4; ++j) {
                        const unsigned r = rank ^ ((tid + j) & 3);
                        if (bypass) gather_to_pin(output + r * part + i, reg->in_buf[r] + sum_off + i, n);
                        else memcpy(output + r * part + i, reg->in_buf[r] + sum_off + i, n);
                    }
                }
            }
        } else if (!direct) {
            size_t gath_blk = kBlock;
            if (4 * part < static_cast<size_t>(nt) * kBlock) {
                gath_blk = ((4 * part / static_cast<size_t>(nt) + 127) / 128) * 128;
                if (gath_blk < 128) gath_blk = 128;
                if (gath_blk > kBlock) gath_blk = kBlock;
            }
            const size_t blocks = (part + gath_blk - 1) / gath_blk;
            #pragma omp parallel for schedule(static) num_threads(nt)
            for (size_t b = 0; b < 4 * blocks; ++b) {
                const size_t r = b / blocks, i = (b % blocks) * gath_blk;
                memcpy(output + r * part + i, reg->in_buf[r] + sum_off + i,
                       part - i < gath_blk ? part - i : gath_blk);
            }
        }
        submit();
    }
    pipe_wait(h2d, callback);
    lap(6);
    __atomic_store_n(&reg->rank_sync[rank].arrive_seq, step, __ATOMIC_RELEASE);
    wait_arrive(reg->rank_sync, 4, rank, step);
    lap(7);
    const auto call = __atomic_add_fetch(&c->pipe_calls, 1, __ATOMIC_RELAXED);
    if (trace) fprintf(stderr, "[shm_v8_us] rank=%d call=%llu rows=%zu slots=%u body=%.2f "
                       "d2h_exposed=%.2f publish_copy=%.2f input_wait=%.2f sum=%.2f sum_wait=%.2f "
                       "gather=%.2f h2d_exposed=%.2f barrier=%.2f local=%d\n",
                       rank, (unsigned long long)call, total / 10240, slots, (prev - begin) / 1e3,
                       elapsed[0]/1e3, elapsed[1]/1e3, elapsed[2]/1e3, elapsed[3]/1e3,
                       elapsed[4]/1e3, elapsed[5]/1e3, elapsed[6]/1e3, elapsed[7]/1e3, bypass);
    if (call == 1 && !rank && fused) fprintf(stderr, "[shm_v8] fused TP4 NEON enabled\n");
    if (call == 1 && !rank)
        fprintf(stderr, "[shm_v8] pipeline dispatched, rows=%zu tiles=%u direct=%d requested_threads=%d slots=%u lane_gather=%d local=%d\n",
                total / 10240, tiles, direct, nt, slots, striped, bypass);
}

static void pipe_reduce(ShmComm *c, void *out, const void *in, size_t total) {
    pipe_impl(c, out, in, total, false);
}

extern "C" uint64_t shm_v8_pipe_count(const ShmComm *c) {
    return __atomic_load_n(&c->pipe_calls, __ATOMIC_RELAXED);
}

// V11 opt-in eager pipeline only. This callback runs the exact v8 SUM,
// including both persistent DMA workers and the final rank rendezvous.
// Python must fence input readiness, output consumers and buffer lifetimes.
// No callback may overlap another collective on the same communicator.
struct PipeJob {
    ShmComm *comm;
    void *dst;
    const void *src;
    size_t bytes;
};

static void pipe_job(void *arg) {
    auto *job = static_cast<PipeJob *>(arg);
    pipe_impl(job->comm, job->dst, job->src, job->bytes, true);
    free(job);
}

extern "C" int shm_v11_kick(ShmComm *c, void *dst, const void *src, size_t rows) {
    if (!c || !dst || !src || !shm_v8_lane_gather(c) || c->world_size != 4 || c->fp16_reduce ||
        rows > 2048 || (rows % 16) != 0 || rows < c->pipe_min_rows) return -1;
    void *stream = flush_npu_stream();  // drain torch_npu's submission queue, not device
    auto *job = static_cast<PipeJob *>(malloc(sizeof(PipeJob)));
    if (!job) return -1;
    *job = {c, dst, src, rows * 10240};
    const int rc = aclrtLaunchHostFunc(stream, pipe_job, job);
    if (rc) free(job);
    return rc;
}
