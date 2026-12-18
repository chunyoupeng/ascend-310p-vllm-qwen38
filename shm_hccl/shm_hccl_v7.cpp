#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sched.h>
#include <time.h>
#include <omp.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define MAX_RANKS 8
#define SLOT_SIZE (80UL * 1024UL * 1024UL)
#define RING_SLOTS 4
#define RING_SLOT_BYTES (1024UL * 1024UL)
#define SMALL_SLOT_BYTES (512UL * 1024UL)
// 4-slot large ring (each slot up to 20 MB per rank -> 4 slots x 4 active ranks x 20 MB = 320 MB in /dev/shm)
// Supports 2-half synchronous-DMA + OpenMP overlap up to 40 MB with ZERO mid_seq and ZERO done_seq barriers!
#define LARGE_RING_SLOTS 4
#define LARGE_SLOT_BYTES (20UL * 1024UL * 1024UL)

typedef struct __attribute__((aligned(128))) {
    volatile uint64_t init_seq;
    volatile uint64_t arrive_seq;
    volatile uint64_t mid_seq;
    volatile uint64_t done_seq;
#ifdef SHM_BUILD_V8
    uint64_t pipe_input, pipe_sum;
    uint32_t pipe_vote;
    uint32_t v7_vote;
    uint8_t pad[128 - 32 - 24];
#else
    uint32_t v7_vote;
    uint8_t pad[128 - 32 - 4];
#endif
} RankSync;

typedef struct {
    RankSync rank_sync[MAX_RANKS];
    uint8_t pad[4096 - sizeof(RankSync) * MAX_RANKS];
    uint8_t __attribute__((aligned(4096))) small_ring[RING_SLOTS][MAX_RANKS][SMALL_SLOT_BYTES];
    uint8_t __attribute__((aligned(4096))) ring_buf[RING_SLOTS][MAX_RANKS][RING_SLOT_BYTES];
    uint8_t __attribute__((aligned(4096))) ring_out[RING_SLOTS][RING_SLOT_BYTES];
    uint8_t __attribute__((aligned(4096))) large_ring[LARGE_RING_SLOTS][MAX_RANKS][LARGE_SLOT_BYTES];
    uint8_t __attribute__((aligned(4096))) in_buf[MAX_RANKS][SLOT_SIZE];
    uint8_t __attribute__((aligned(4096))) out_buf[SLOT_SIZE * MAX_RANKS];
} ShmRegion;

static_assert(sizeof(RankSync) == 128, "RankSync must be exactly one 128 B L3 line");
static_assert(sizeof(RankSync) * MAX_RANKS < 4096, "rank_sync[] must leave room for pad[]");
static_assert((RING_SLOTS & (RING_SLOTS - 1)) == 0, "RING_SLOTS must be a power of two");
static_assert((LARGE_RING_SLOTS & (LARGE_RING_SLOTS - 1)) == 0, "LARGE_RING_SLOTS must be a power of two");

typedef void (*aclrtHostFunc)(void *args);

namespace c10_npu {
struct NPUStream {
    uint64_t data[2];
    ~NPUStream() {}
    void* stream(bool need_empty) const;
};
NPUStream getCurrentNPUStream(signed char device_index);
}

static inline void* flush_npu_stream() {
    c10_npu::NPUStream s = c10_npu::getCurrentNPUStream(-1);
    return s.stream(true);
}

extern "C" {

extern int aclrtSynchronizeStream(void *stream);
extern int aclrtMemcpy(void *dst, size_t destMax, const void *src, size_t count, int kind);
extern int aclrtMallocHost(void **hostPtr, size_t size);
extern int aclrtFreeHost(void *hostPtr);
extern int aclrtLaunchHostFunc(void *stream, aclrtHostFunc fn, void *args);
extern int aclrtGetCurrentContext(void **context);
extern int aclrtSetCurrentContext(void *context);

#define ACL_MEMCPY_HOST_TO_HOST 0
#define ACL_MEMCPY_HOST_TO_DEVICE 1
#define ACL_MEMCPY_DEVICE_TO_HOST 2
#define ACL_MEMCPY_DEVICE_TO_DEVICE 3

static inline void wait_init(RankSync *rs, int world_size, uint64_t step) {
    for (int i = 0; i < world_size; i++) {
        uint64_t spins = 0;
        while (__atomic_load_n(&rs[i].init_seq, __ATOMIC_ACQUIRE) < step) {
            if (++spins > 200000) {
                sched_yield();
                spins = 0;
            } else {
                __asm__ volatile("yield" ::: "memory");
            }
        }
    }
}

static inline void wait_arrive_rank(RankSync *rs, int target_rank, uint64_t step) {
    uint64_t spins = 0;
    while (__atomic_load_n(&rs[target_rank].arrive_seq, __ATOMIC_ACQUIRE) < step) {
        if (++spins > 200000) {
            sched_yield();
            spins = 0;
        } else {
            __asm__ volatile("yield" ::: "memory");
        }
    }
}

static inline void wait_arrive(RankSync *rs, int world_size, int self_rank, uint64_t step) {
    for (int i = 0; i < world_size; i++) {
        if (i == self_rank) continue;
        wait_arrive_rank(rs, i, step);
    }
}

static inline void wait_mid(RankSync *rs, int world_size, int self_rank, uint64_t step) {
    for (int i = 0; i < world_size; i++) {
        if (i == self_rank) continue;
        uint64_t spins = 0;
        while (__atomic_load_n(&rs[i].mid_seq, __ATOMIC_ACQUIRE) < step) {
            if (++spins > 200000) {
                sched_yield();
                spins = 0;
            } else {
                __asm__ volatile("yield" ::: "memory");
            }
        }
    }
}

static inline void wait_done(RankSync *rs, int world_size, int self_rank, uint64_t step) {
    for (int i = 0; i < world_size; i++) {
        if (i == self_rank) continue;
        uint64_t spins = 0;
        while (__atomic_load_n(&rs[i].done_seq, __ATOMIC_ACQUIRE) < step) {
            if (++spins > 200000) {
                sched_yield();
                spins = 0;
            } else {
                __asm__ volatile("yield" ::: "memory");
            }
        }
    }
}

#define EAGER_TASK_RING 512

struct ShmGraphTask;

// Persistent background DMA worker for synchronous aclrtMemcpy overlap with CPU NEON reduction
typedef struct {
    pthread_t thread;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    void *acl_ctx;
    void *dst;
    const void *src;
    size_t bytes;
    int kind;
    int running;
    int shutdown;
    volatile int job_ready;
    volatile int job_done;
#ifdef SHM_BUILD_V8
    int initialized, result;
#endif
} DmaWorker;

typedef struct {
    ShmRegion *region;
    void *host_bounce;
    void *local_h2d_buf;  // 40 MB local-NUMA aclrtMallocHost pinned buffer for fast H2D!
    float *pair_f32_buf;
    void *acl_ctx;
    DmaWorker dma_worker;
    struct ShmGraphTask *eager_tasks;
    size_t bounce_size;
    size_t local_h2d_size;
    size_t part_reduce_min_bytes;
    size_t omp_min_elems;
    size_t omp_max_elems;
    uint64_t step;
    uint64_t eager_task_idx;
    int world_size;
    int rank;
    int bounce_pinned;
    int local_h2d_pinned;
    int async_eager;
    int part_reduce;
    int fp16_reduce;
    int pinned_d2h;
    int pair_overlap;
    int q8_early_team;
    int v11_local_small;
    int large_overlap;   // 1 = 2-half sync-DMA + OpenMP overlap into local pinned H2D!
    int max_omp_threads;
    int stats_mode;
    uint64_t q8_early_calls;
    uint64_t v11_local_small_calls;
    uint64_t ar_calls;
    uint64_t ar_bytes;
    uint64_t ar_d2h_ns;
    uint64_t ar_wait_ns;
    uint64_t ar_red_ns;
    uint64_t ar_h2d_ns;
    uint64_t lg_calls;
    uint64_t lg_bytes;
    uint64_t lg_tot_ns;
    uint64_t ag_calls;
    uint64_t ag_bytes;
    uint64_t ag_tot_ns;
#ifdef SHM_BUILD_V8
    DmaWorker pipe_h2d;
    unsigned pipe_tiles, pipe_min_rows;
    uint64_t pipe_calls;
#endif
} ShmComm;

#ifdef SHM_BUILD_V8
static void pipe_prepare(ShmComm *comm);
static void pipe_commit(ShmComm *comm);
static void pipe_stop(DmaWorker *w);
static void pipe_reduce(ShmComm *comm, void *out, const void *in, size_t total);
#endif

// Read after stream synchronization to verify actual dispatch, not just config.
uint64_t shm_q8_early_count(const ShmComm *comm) {
    return __atomic_load_n(&comm->q8_early_calls, __ATOMIC_RELAXED);
}

uint64_t shm_v11_local_small_count(const ShmComm *comm) {
    return __atomic_load_n(&comm->v11_local_small_calls, __ATOMIC_RELAXED);
}

static inline uint64_t mono_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

typedef struct ShmGraphTask {
    ShmComm *comm;
    const void *in_dev_ptr;
    void *out_dev_ptr;
    size_t numel;
    size_t bytes;
    int dtype;
    int op;
} ShmGraphTask;

static __thread void *tls_acl_ctx = NULL;
static inline void ensure_acl_ctx(ShmComm *comm) {
    if (comm->acl_ctx != NULL && tls_acl_ctx != comm->acl_ctx) {
        aclrtSetCurrentContext(comm->acl_ctx);
        tls_acl_ctx = comm->acl_ctx;
    }
}

static void* dma_worker_main(void *arg) {
    DmaWorker *w = (DmaWorker*)arg;
#ifdef SHM_BUILD_V8
    int ok = w->acl_ctx && aclrtSetCurrentContext(w->acl_ctx) == 0;
    __atomic_store_n(&w->initialized, ok ? 1 : -1, __ATOMIC_RELEASE);
#else
    if (w->acl_ctx != NULL) {
        aclrtSetCurrentContext(w->acl_ctx);
    }
#endif
    while (true) {
        // Hybrid short spin + condwait for sub-microsecond wakeup during back-to-back prefill ARs
        uint64_t spins = 0;
        while (!__atomic_load_n(&w->job_ready, __ATOMIC_ACQUIRE) && !__atomic_load_n(&w->shutdown, __ATOMIC_ACQUIRE)) {
            if (++spins > 50000) {
                pthread_mutex_lock(&w->mu);
                while (!__atomic_load_n(&w->job_ready, __ATOMIC_ACQUIRE) && !__atomic_load_n(&w->shutdown, __ATOMIC_ACQUIRE)) {
                    pthread_cond_wait(&w->cv, &w->mu);
                }
                pthread_mutex_unlock(&w->mu);
                spins = 0;
            } else {
                __asm__ volatile("yield" ::: "memory");
            }
        }
        if (__atomic_load_n(&w->shutdown, __ATOMIC_ACQUIRE)) break;
        __atomic_store_n(&w->job_ready, 0, __ATOMIC_RELAXED);
#ifdef SHM_BUILD_V8
        w->result =
#endif
        aclrtMemcpy(w->dst, w->bytes, w->src, w->bytes, w->kind);
        __atomic_store_n(&w->job_done, 1, __ATOMIC_RELEASE);
    }
    return NULL;
}

static inline void dma_worker_start(DmaWorker *w, void *dst, const void *src, size_t bytes, int kind) {
    w->dst = dst;
    w->src = src;
    w->bytes = bytes;
    w->kind = kind;
    __atomic_store_n(&w->job_done, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&w->job_ready, 1, __ATOMIC_RELEASE);
    pthread_mutex_lock(&w->mu);
    pthread_cond_signal(&w->cv);
    pthread_mutex_unlock(&w->mu);
}

static inline void dma_worker_wait(DmaWorker *w) {
    uint64_t spins = 0;
    while (!__atomic_load_n(&w->job_done, __ATOMIC_ACQUIRE)) {
        if (++spins > 200000) {
            sched_yield();
            spins = 0;
        } else {
            __asm__ volatile("yield" ::: "memory");
        }
    }
}

static void warn_capture_unsupported(const char *fn, size_t bytes) {
    static int warned = 0;
    if (__atomic_exchange_n(&warned, 1, __ATOMIC_SEQ_CST)) return;
    fprintf(stderr,
            "[shm_hccl_v7] %s: %zu bytes while capturing exceeds max %zu.\n",
            fn, bytes, (size_t)SLOT_SIZE);
    fflush(stderr);
}

// Opt-in only on the replicated TP4 NEON path; no extra shared state.
static bool q8_early_enabled(const ShmComm *comm) {
#if defined(__aarch64__)
    const char *early = getenv("SHM_HCCL_Q8_EARLY_TEAM");
    return early && !strcmp(early, "1") && comm->world_size == 4 &&
        !comm->part_reduce && !comm->fp16_reduce && comm->max_omp_threads > 1 &&
        (comm->omp_min_elems <= 40960 || comm->omp_max_elems <= 40960);
#else
    return false;
#endif
}

ShmComm* shm_comm_init(const char *name, int world_size, int rank, int create_fresh) {
    if (world_size <= 0 || world_size > MAX_RANKS || rank < 0 || rank >= world_size) {
        return NULL;
    }
    char path[256];
    snprintf(path, sizeof(path), "/dev/shm/vllm_shm_%s", name);
    int fd = open(path, O_RDWR | O_CREAT, 0666);
    if (fd < 0) return NULL;
    size_t total_size = sizeof(ShmRegion);
    if (ftruncate(fd, total_size) != 0) {
        close(fd);
        return NULL;
    }
    void *ptr = mmap(NULL, total_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (ptr == MAP_FAILED) return NULL;

    ShmComm *comm = (ShmComm*)calloc(1, sizeof(ShmComm));
    comm->region = (ShmRegion*)ptr;
    comm->eager_tasks = (ShmGraphTask*)calloc(EAGER_TASK_RING, sizeof(ShmGraphTask));
    comm->world_size = world_size;
    comm->rank = rank;
    comm->bounce_size = RING_SLOT_BYTES * (size_t)world_size;
    if (comm->bounce_size < 4UL * 1024UL * 1024UL) comm->bounce_size = 4UL * 1024UL * 1024UL;
    comm->local_h2d_size = 2UL * LARGE_SLOT_BYTES;  // 40 MB local-NUMA pinned H2D buffer!

    const char *ae_env = getenv("SHM_HCCL_ASYNC_EAGER");
    comm->async_eager = (ae_env == NULL || ae_env[0] != '0') ? 1 : 0;
    const char *pr_env = getenv("SHM_HCCL_PART_REDUCE");
    comm->part_reduce = (pr_env == NULL || pr_env[0] != '0') ? 1 : 0;
    const char *fp16_env = getenv("SHM_HCCL_FP16_REDUCE");
    comm->fp16_reduce = (fp16_env != NULL && fp16_env[0] == '1') ? 1 : 0;
    const char *pd2h_env = getenv("SHM_HCCL_PINNED_D2H");
    comm->pinned_d2h = (pd2h_env == NULL || pd2h_env[0] != '0') ? 1 : 0;
    const char *po_env = getenv("SHM_HCCL_PAIR_OVERLAP");
    comm->pair_overlap = (po_env != NULL && po_env[0] == '1') ? 1 : 0;  // 1-pass NEON is faster on decode
    const char *lo_env = getenv("SHM_HCCL_LARGE_OVERLAP");
    comm->large_overlap = (lo_env == NULL || lo_env[0] != '0') ? 1 : 0;
    const char *st_env = getenv("SHM_HCCL_STATS");
    comm->stats_mode = (st_env != NULL && st_env[0] != '\0') ? atoi(st_env) : 0;

    const char *prmin_env = getenv("SHM_HCCL_PART_REDUCE_MIN_BYTES");
    if (prmin_env == NULL || prmin_env[0] == '\0') prmin_env = getenv("SHM_HCCL_PART_MIN");
    comm->part_reduce_min_bytes = (prmin_env != NULL && prmin_env[0] != '\0') ? (size_t)strtoull(prmin_env, NULL, 10) : 65536UL;

    const char *omp_min_env = getenv("SHM_HCCL_OMP_MIN_ELEMS");
    comm->omp_min_elems = (omp_min_env != NULL && omp_min_env[0] != '\0') ? (size_t)strtoull(omp_min_env, NULL, 10) : 65536UL;
    const char *omp_max_env = getenv("SHM_HCCL_OMP_MAX_ELEMS");
    comm->omp_max_elems = (omp_max_env != NULL && omp_max_env[0] != '\0') ? (size_t)strtoull(omp_max_env, NULL, 10) : 262144UL;

    const char *omp_env = getenv("SHM_HCCL_OMP_THREADS");
    int max_t = (omp_env != NULL && omp_env[0] != '\0') ? atoi(omp_env) : 10;
    if (max_t < 1) max_t = 1;
    if (max_t > 11) max_t = 11;  // leave 1 core out of 12 for DMA worker!
    comm->max_omp_threads = max_t;

    comm->q8_early_team = q8_early_enabled(comm);
    if (rank == 0 && comm->q8_early_team) {
        fprintf(stderr, "[shm_hccl_v7] Q8 early team enabled (wait includes OMP launch until primary ready)\n");
    }

    aclrtGetCurrentContext(&comm->acl_ctx);
    if (aclrtMallocHost(&comm->host_bounce, comm->bounce_size) == 0 && comm->host_bounce != NULL) {
        comm->bounce_pinned = 1;
    } else if (posix_memalign(&comm->host_bounce, 128, comm->bounce_size) != 0) {
        comm->host_bounce = NULL;
    }
    if (aclrtMallocHost(&comm->local_h2d_buf, comm->local_h2d_size) == 0 && comm->local_h2d_buf != NULL) {
        comm->local_h2d_pinned = 1;
        memset(comm->local_h2d_buf, 0, comm->local_h2d_size);
    } else if (posix_memalign(&comm->local_h2d_buf, 128, comm->local_h2d_size) == 0) {
        memset(comm->local_h2d_buf, 0, comm->local_h2d_size);
    }
    if (posix_memalign((void**)&comm->pair_f32_buf, 128, (SMALL_SLOT_BYTES / 2UL) * sizeof(float)) != 0) {
        comm->pair_f32_buf = NULL;
    }

    // Spawn persistent DMA helper pthread inheriting this rank's NUMA CPU affinity
    if (comm->large_overlap) {
        DmaWorker *w = &comm->dma_worker;
        pthread_mutex_init(&w->mu, NULL);
        pthread_cond_init(&w->cv, NULL);
        w->acl_ctx = comm->acl_ctx;
        w->job_ready = 0;
        w->job_done = 0;
        w->shutdown = 0;
        if (pthread_create(&w->thread, NULL, dma_worker_main, w) == 0) {
            w->running = 1;
        }
    }

    // First-touch rank-local NUMA pages across small_ring, ring_buf, ring_out, large_ring, in_buf, out_buf
    memset(&comm->region->rank_sync[rank], 0, sizeof(RankSync));
    size_t r_part = RING_SLOT_BYTES / (size_t)world_size;
    for (int s = 0; s < RING_SLOTS; s++) {
        memset(comm->region->small_ring[s][rank], 0, SMALL_SLOT_BYTES);
        memset(comm->region->ring_buf[s][rank], 0, RING_SLOT_BYTES);
        memset(comm->region->ring_out[s] + (size_t)rank * r_part, 0, r_part);
    }
    for (int s = 0; s < LARGE_RING_SLOTS; s++) {
        memset(comm->region->large_ring[s][rank], 0, LARGE_SLOT_BYTES);
    }
    memset(comm->region->in_buf[rank], 0, SLOT_SIZE);
    const size_t stripe = 1024UL * 1024UL;
    for (size_t off = (size_t)rank * stripe; off < SLOT_SIZE; off += (size_t)world_size * stripe) {
        size_t len = SLOT_SIZE - off;
        if (len > stripe) len = stripe;
        memset(comm->region->out_buf + off, 0, len);
    }

    comm->region->rank_sync[rank].arrive_seq = 0;
    comm->region->rank_sync[rank].mid_seq = 0;
    comm->region->rank_sync[rank].done_seq = 0;
    {
        const char *sl_env = getenv("SHM_HCCL_SMALL_LOCAL");
        if (sl_env == NULL || sl_env[0] == '\0') sl_env = getenv("SHM_HCCL_V11_LOCAL");
        const bool want_sl = (sl_env == NULL || sl_env[0] != '0');
        const bool can_sl = want_sl && world_size == 4 && comm->pinned_d2h && comm->bounce_pinned &&
                            comm->host_bounce != NULL &&
                            (comm->bounce_size >= 2UL * SMALL_SLOT_BYTES || comm->local_h2d_buf != NULL) &&
                            !comm->fp16_reduce && !comm->q8_early_team && !comm->pair_overlap;
        comm->region->rank_sync[rank].v7_vote = can_sl ? 1U : 0U;
    }
#ifdef SHM_BUILD_V8
    pipe_prepare(comm);
#endif
    uint64_t next_init = __atomic_load_n(&comm->region->rank_sync[rank].init_seq, __ATOMIC_SEQ_CST) + 1;
    __atomic_store_n(&comm->region->rank_sync[rank].init_seq, next_init, __ATOMIC_SEQ_CST);
    wait_init(comm->region->rank_sync, world_size, next_init);
    if (world_size == 4) {
        int all_sl = 1;
        for (int r = 0; r < 4; r++) {
            if (comm->region->rank_sync[r].v7_vote != 1U) all_sl = 0;
        }
        comm->v11_local_small = all_sl;
    }
#ifdef SHM_BUILD_V8
    pipe_commit(comm);
#endif

    if (rank == 0 && create_fresh) {
        unlink(path);
    }
    if (rank == 0) {
        fprintf(stderr,
                "[shm_hccl_v7] init name=%s ws=%d small_kb=%lu pinned_d2h=%d v11_local_small=%d pair_ov=%d large_ov=%d(dma_thr=%d,h2d_pin=%d) fp16_red=%d part=%d part_min=%zu omp=%d(min=%zu,max=%zu) stats=%d\n",
                name, world_size, (unsigned long)(SMALL_SLOT_BYTES / 1024UL), comm->pinned_d2h,
                comm->v11_local_small, comm->pair_overlap,
                comm->large_overlap, comm->dma_worker.running, comm->local_h2d_pinned,
                comm->fp16_reduce, comm->part_reduce, comm->part_reduce_min_bytes,
                comm->max_omp_threads, comm->omp_min_elems, comm->omp_max_elems, comm->stats_mode);
        fflush(stderr);
    }
    return comm;
}

void shm_comm_destroy(ShmComm *comm) {
    if (!comm) return;
#ifdef SHM_BUILD_V8
    pipe_stop(&comm->pipe_h2d);
#endif
    if (comm->dma_worker.running) {
        DmaWorker *w = &comm->dma_worker;
        __atomic_store_n(&w->shutdown, 1, __ATOMIC_RELEASE);
        pthread_mutex_lock(&w->mu);
        pthread_cond_signal(&w->cv);
        pthread_mutex_unlock(&w->mu);
        pthread_join(w->thread, NULL);
        pthread_cond_destroy(&w->cv);
        pthread_mutex_destroy(&w->mu);
        w->running = 0;
    }
    if (comm->pair_f32_buf) free(comm->pair_f32_buf);
    if (comm->eager_tasks) free(comm->eager_tasks);
    if (comm->local_h2d_buf) {
        if (comm->local_h2d_pinned) aclrtFreeHost(comm->local_h2d_buf);
        else free(comm->local_h2d_buf);
    }
    if (comm->host_bounce) {
        if (comm->bounce_pinned) aclrtFreeHost(comm->host_bounce);
        else free(comm->host_bounce);
    }
    if (comm->region) munmap(comm->region, sizeof(ShmRegion));
    free(comm);
}

int shm_barrier(ShmComm *comm) {
    if (!comm) return 0;
    ShmRegion *reg = comm->region;
    int rank = comm->rank;
    int ws = comm->world_size;
    uint64_t step = __atomic_add_fetch(&comm->step, 1, __ATOMIC_SEQ_CST);
    __atomic_store_n(&reg->rank_sync[rank].arrive_seq, step, __ATOMIC_RELEASE);
    wait_arrive(reg->rank_sync, ws, rank, step);
    return 0;
}

static size_t dtype_size(int dtype) {
    switch (dtype) {
        case 0: return 2;
        case 1: return 4;
        case 2: return 8;
        case 3: return 4;
        case 4: return 1;
        case 5: return 1;
        case 6: return 2;
        default: return 1;
    }
}

static inline float bf16_to_fp32(uint16_t u) {
    uint32_t bits = ((uint32_t)u) << 16;
    float f;
    memcpy(&f, &bits, sizeof(float));
    return f;
}

static inline uint16_t fp32_to_bf16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    uint32_t rounding_bias = ((bits >> 16) & 1) + 0x7FFF;
    return (uint16_t)((bits + rounding_bias) >> 16);
}

#if defined(__aarch64__)
static inline void reduce_pair_fp16_to_f32(
    float * __restrict__ dst_f32,
    const float16_t * __restrict__ p0,
    const float16_t * __restrict__ p1,
    size_t count
) {
    size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        float16x8_t u0 = vld1q_f16(p0 + i);
        float16x8_t u1 = vld1q_f16(p1 + i);
        float16x8_t w0 = vld1q_f16(p0 + i + 8);
        float16x8_t w1 = vld1q_f16(p1 + i + 8);
        vst1q_f32(dst_f32 + i,      vaddq_f32(vcvt_f32_f16(vget_low_f16(u0)),  vcvt_f32_f16(vget_low_f16(u1))));
        vst1q_f32(dst_f32 + i + 4,  vaddq_f32(vcvt_f32_f16(vget_high_f16(u0)), vcvt_f32_f16(vget_high_f16(u1))));
        vst1q_f32(dst_f32 + i + 8,  vaddq_f32(vcvt_f32_f16(vget_low_f16(w0)),  vcvt_f32_f16(vget_low_f16(w1))));
        vst1q_f32(dst_f32 + i + 12, vaddq_f32(vcvt_f32_f16(vget_high_f16(w0)), vcvt_f32_f16(vget_high_f16(w1))));
    }
    for (; i + 8 <= count; i += 8) {
        float16x8_t v0 = vld1q_f16(p0 + i);
        float16x8_t v1 = vld1q_f16(p1 + i);
        vst1q_f32(dst_f32 + i,     vaddq_f32(vcvt_f32_f16(vget_low_f16(v0)),  vcvt_f32_f16(vget_low_f16(v1))));
        vst1q_f32(dst_f32 + i + 4, vaddq_f32(vcvt_f32_f16(vget_high_f16(v0)), vcvt_f32_f16(vget_high_f16(v1))));
    }
    for (; i < count; i++) {
        dst_f32[i] = (float)p0[i] + (float)p1[i];
    }
}

static inline void reduce_finish_fp16_from_f32(
    float16_t * __restrict__ dst_fp16,
    const float * __restrict__ local_f32,
    const float16_t * __restrict__ p2,
    const float16_t * __restrict__ p3,
    size_t count
) {
    __builtin_prefetch(p2, 0, 0);
    __builtin_prefetch(p3, 0, 0);
    if (count > 64) {
        __builtin_prefetch(p2 + 64, 0, 0);
        __builtin_prefetch(p3 + 64, 0, 0);
    }
    size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        if ((i & 63) == 0 && i + 128 < count) {
            __builtin_prefetch(p2 + i + 128, 0, 0);
            __builtin_prefetch(p3 + i + 128, 0, 0);
        }
        float16x8_t u2 = vld1q_f16(p2 + i);
        float16x8_t u3 = vld1q_f16(p3 + i);
        float16x8_t w2 = vld1q_f16(p2 + i + 8);
        float16x8_t w3 = vld1q_f16(p3 + i + 8);
        float32x4_t lo0 = vaddq_f32(vld1q_f32(local_f32 + i),      vaddq_f32(vcvt_f32_f16(vget_low_f16(u2)),  vcvt_f32_f16(vget_low_f16(u3))));
        float32x4_t hi0 = vaddq_f32(vld1q_f32(local_f32 + i + 4),  vaddq_f32(vcvt_f32_f16(vget_high_f16(u2)), vcvt_f32_f16(vget_high_f16(u3))));
        float32x4_t lo1 = vaddq_f32(vld1q_f32(local_f32 + i + 8),  vaddq_f32(vcvt_f32_f16(vget_low_f16(w2)),  vcvt_f32_f16(vget_low_f16(w3))));
        float32x4_t hi1 = vaddq_f32(vld1q_f32(local_f32 + i + 12), vaddq_f32(vcvt_f32_f16(vget_high_f16(w2)), vcvt_f32_f16(vget_high_f16(w3))));
        vst1q_f16(dst_fp16 + i,     vcombine_f16(vcvt_f16_f32(lo0), vcvt_f16_f32(hi0)));
        vst1q_f16(dst_fp16 + i + 8, vcombine_f16(vcvt_f16_f32(lo1), vcvt_f16_f32(hi1)));
    }
    for (; i + 8 <= count; i += 8) {
        float16x8_t v2 = vld1q_f16(p2 + i);
        float16x8_t v3 = vld1q_f16(p3 + i);
        float32x4_t lo = vaddq_f32(vld1q_f32(local_f32 + i),     vaddq_f32(vcvt_f32_f16(vget_low_f16(v2)),  vcvt_f32_f16(vget_low_f16(v3))));
        float32x4_t hi = vaddq_f32(vld1q_f32(local_f32 + i + 4), vaddq_f32(vcvt_f32_f16(vget_high_f16(v2)), vcvt_f32_f16(vget_high_f16(v3))));
        vst1q_f16(dst_fp16 + i, vcombine_f16(vcvt_f16_f32(lo), vcvt_f16_f32(hi)));
    }
    for (; i < count; i++) {
        float acc = local_f32[i] + ((float)p2[i] + (float)p3[i]);
        dst_fp16[i] = (float16_t)acc;
    }
}

static inline void stnp_store_f16x16(float16_t *dst, float16x8_t v0, float16x8_t v1) {
    if ((((uintptr_t)dst) & 15UL) == 0UL) {
        __asm__ volatile(
            "stnp %q[a], %q[b], [%[d]]\n"
            :: [a] "w"(v0), [b] "w"(v1), [d] "r"(dst)
            : "memory");
    } else {
        vst1q_f16(dst, v0);
        vst1q_f16(dst + 8, v1);
    }
}

// Non-temporal copy into local-NUMA pinned H2D output buffer (read next by PCIe DMA, not CPU).
static inline void stnp_copy_bytes(uint8_t *dst, const uint8_t *src, size_t n) {
    size_t i = 0;
    if ((((uintptr_t)dst) & 15UL) == 0UL && (((uintptr_t)src) & 7UL) == 0UL) {
        for (; i + 128UL <= n; i += 128UL) {
            if (i + 512UL < n) __builtin_prefetch(src + i + 512UL, 0, 3);
            __asm__ volatile(
                "ldp q0, q1, [%[p]]\n"
                "ldp q2, q3, [%[p], #32]\n"
                "ldp q4, q5, [%[p], #64]\n"
                "ldp q6, q7, [%[p], #96]\n"
                "stnp q0, q1, [%[d]]\n"
                "stnp q2, q3, [%[d], #32]\n"
                "stnp q4, q5, [%[d], #64]\n"
                "stnp q6, q7, [%[d], #96]\n"
                :: [p] "r"(src + i), [d] "r"(dst + i)
                : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "memory");
        }
        for (; i + 32UL <= n; i += 32UL) {
            __asm__ volatile(
                "ldp q0, q1, [%[p]]\n"
                "stnp q0, q1, [%[d]]\n"
                :: [p] "r"(src + i), [d] "r"(dst + i)
                : "v0", "v1", "memory");
        }
    }
    if (i < n) {
        memcpy(dst + i, src + i, n - i);
    }
    __asm__ volatile("dmb ishst" ::: "memory");
}
#else
static inline void stnp_copy_bytes(uint8_t *dst, const uint8_t *src, size_t n) {
    if (n > 0) memcpy(dst, src, n);
}
#endif

// Stack-local for the duration of one synchronous OMP region.
struct TeamArrival {
    RankSync *sync;
    uint64_t step;
    uint64_t *primary_ready_ns;
};

static inline void reduce_ptrs_to_dst(
    uint8_t * __restrict__ dst_ptr,
    const uint8_t * const * __restrict__ srcs,
    int world_size,
    int rank,
    size_t start_elem,
    size_t end_elem,
    int dtype,
    int op,
    int fp16_reduce,
    int max_threads,
    size_t omp_min_elems = 65536UL,
    size_t omp_max_elems = 262144UL,
    const TeamArrival *arrival = nullptr,
    bool stnp_dst = false
) {
    if (start_elem >= end_elem) return;
    size_t count = end_elem - start_elem;

    int nt = 1;
    if (max_threads > 1) {
        if (count >= omp_max_elems) nt = max_threads;
        else if (count >= omp_min_elems) nt = (max_threads < 4) ? max_threads : 4;
    }

#if defined(__aarch64__)
    if (dtype == 0 && op == 0) {
        float16_t * __restrict__ dst_all = (float16_t*)dst_ptr;
        if (world_size == 4) {
            const float16_t *p0_all, *p1_all, *p2_all, *p3_all;
            if (rank < 2) {
                p0_all = (const float16_t*)srcs[0] + start_elem;
                p1_all = (const float16_t*)srcs[1] + start_elem;
                p2_all = (const float16_t*)srcs[2] + start_elem;
                p3_all = (const float16_t*)srcs[3] + start_elem;
            } else {
                p0_all = (const float16_t*)srcs[2] + start_elem;
                p1_all = (const float16_t*)srcs[3] + start_elem;
                p2_all = (const float16_t*)srcs[0] + start_elem;
                p3_all = (const float16_t*)srcs[1] + start_elem;
            }
            #pragma omp parallel num_threads(nt) if(nt > 1)
            {
                // Overlap team startup with peer D2H. Every worker (including
                // the primary in a shrunk team) acquires ALL remote slots before
                // even prefetching. The implicit join still precedes H2D.
                if (arrival) {
                    wait_arrive(arrival->sync, world_size, rank, arrival->step);
                    if (arrival->primary_ready_ns && omp_get_thread_num() == 0)
                        *arrival->primary_ready_ns = mono_ns();
                }
                // num_threads is a request: nested regions, OMP_DYNAMIC or
                // OMP_THREAD_LIMIT can shrink the team. Cover the entire tail.
                const size_t team = (size_t)omp_get_num_threads();
                const size_t blk_per_t = ((count + team - 1) / team + 63UL) & ~63UL;
                const size_t ts = (size_t)omp_get_thread_num() * blk_per_t;
                if (ts < count) {
                    size_t tc = count - ts;
                    if (tc > blk_per_t) tc = blk_per_t;
                    float16_t * __restrict__ dst = dst_all + ts;
                    const float16_t * __restrict__ p0 = p0_all + ts;
                    const float16_t * __restrict__ p1 = p1_all + ts;
                    const float16_t * __restrict__ p2 = p2_all + ts;
                    const float16_t * __restrict__ p3 = p3_all + ts;

                    __builtin_prefetch(p2, 0, 0);
                    __builtin_prefetch(p3, 0, 0);
                    if (tc > 64) {
                        __builtin_prefetch(p2 + 64, 0, 0);
                        __builtin_prefetch(p3 + 64, 0, 0);
                    }
                    size_t i = 0;
                    if (fp16_reduce) {
                        for (; i + 16 <= tc; i += 16) {
                            if ((i & 63) == 0 && i + 128 < tc) {
                                __builtin_prefetch(p2 + i + 128, 0, 0);
                                __builtin_prefetch(p3 + i + 128, 0, 0);
                                __builtin_prefetch(p0 + i + 128, 0, 0);
                                __builtin_prefetch(p1 + i + 128, 0, 0);
                            }
                            float16x8_t a0 = vaddq_f16(vld1q_f16(p0 + i), vld1q_f16(p1 + i));
                            float16x8_t a1 = vaddq_f16(vld1q_f16(p0 + i + 8), vld1q_f16(p1 + i + 8));
                            float16x8_t b0 = vaddq_f16(vld1q_f16(p2 + i), vld1q_f16(p3 + i));
                            float16x8_t b1 = vaddq_f16(vld1q_f16(p2 + i + 8), vld1q_f16(p3 + i + 8));
                            vst1q_f16(dst + i, vaddq_f16(a0, b0));
                            vst1q_f16(dst + i + 8, vaddq_f16(a1, b1));
                        }
                        for (; i + 8 <= tc; i += 8) {
                            float16x8_t a0 = vaddq_f16(vld1q_f16(p0 + i), vld1q_f16(p1 + i));
                            float16x8_t b0 = vaddq_f16(vld1q_f16(p2 + i), vld1q_f16(p3 + i));
                            vst1q_f16(dst + i, vaddq_f16(a0, b0));
                        }
                    } else {
                        for (; i + 16 <= tc; i += 16) {
                            if ((i & 63) == 0 && i + 128 < tc) {
                                __builtin_prefetch(p2 + i + 128, 0, 0);
                                __builtin_prefetch(p3 + i + 128, 0, 0);
                                __builtin_prefetch(p0 + i + 128, 0, 0);
                                __builtin_prefetch(p1 + i + 128, 0, 0);
                            }
                            float16x8_t u0 = vld1q_f16(p0 + i);
                            float16x8_t u1 = vld1q_f16(p1 + i);
                            float16x8_t w0 = vld1q_f16(p0 + i + 8);
                            float16x8_t w1 = vld1q_f16(p1 + i + 8);
                            float32x4_t lo0 = vaddq_f32(vcvt_f32_f16(vget_low_f16(u0)), vcvt_f32_f16(vget_low_f16(u1)));
                            float32x4_t hi0 = vaddq_f32(vcvt_f32_f16(vget_high_f16(u0)), vcvt_f32_f16(vget_high_f16(u1)));
                            float32x4_t lo1 = vaddq_f32(vcvt_f32_f16(vget_low_f16(w0)), vcvt_f32_f16(vget_low_f16(w1)));
                            float32x4_t hi1 = vaddq_f32(vcvt_f32_f16(vget_high_f16(w0)), vcvt_f32_f16(vget_high_f16(w1)));

                            float16x8_t u2 = vld1q_f16(p2 + i);
                            float16x8_t u3 = vld1q_f16(p3 + i);
                            float16x8_t w2 = vld1q_f16(p2 + i + 8);
                            float16x8_t w3 = vld1q_f16(p3 + i + 8);
                            lo0 = vaddq_f32(lo0, vaddq_f32(vcvt_f32_f16(vget_low_f16(u2)), vcvt_f32_f16(vget_low_f16(u3))));
                            hi0 = vaddq_f32(hi0, vaddq_f32(vcvt_f32_f16(vget_high_f16(u2)), vcvt_f32_f16(vget_high_f16(u3))));
                            lo1 = vaddq_f32(lo1, vaddq_f32(vcvt_f32_f16(vget_low_f16(w2)), vcvt_f32_f16(vget_low_f16(w3))));
                            hi1 = vaddq_f32(hi1, vaddq_f32(vcvt_f32_f16(vget_high_f16(w2)), vcvt_f32_f16(vget_high_f16(w3))));

                            float16x8_t out0 = vcombine_f16(vcvt_f16_f32(lo0), vcvt_f16_f32(hi0));
                            float16x8_t out1 = vcombine_f16(vcvt_f16_f32(lo1), vcvt_f16_f32(hi1));
                            if (stnp_dst) {
                                stnp_store_f16x16(dst + i, out0, out1);
                            } else {
                                vst1q_f16(dst + i, out0);
                                vst1q_f16(dst + i + 8, out1);
                            }
                        }
                        for (; i + 8 <= tc; i += 8) {
                            float16x8_t v0 = vld1q_f16(p0 + i);
                            float16x8_t v1 = vld1q_f16(p1 + i);
                            float16x8_t v2 = vld1q_f16(p2 + i);
                            float16x8_t v3 = vld1q_f16(p3 + i);
                            float32x4_t lo = vaddq_f32(
                                vaddq_f32(vcvt_f32_f16(vget_low_f16(v0)), vcvt_f32_f16(vget_low_f16(v1))),
                                vaddq_f32(vcvt_f32_f16(vget_low_f16(v2)), vcvt_f32_f16(vget_low_f16(v3)))
                            );
                            float32x4_t hi = vaddq_f32(
                                vaddq_f32(vcvt_f32_f16(vget_high_f16(v0)), vcvt_f32_f16(vget_high_f16(v1))),
                                vaddq_f32(vcvt_f32_f16(vget_high_f16(v2)), vcvt_f32_f16(vget_high_f16(v3)))
                            );
                            vst1q_f16(dst + i, vcombine_f16(vcvt_f16_f32(lo), vcvt_f16_f32(hi)));
                        }
                    }
                    for (; i < tc; i++) {
                        float acc = ((float)p0[i] + (float)p1[i]) + ((float)p2[i] + (float)p3[i]);
                        dst[i] = (float16_t)acc;
                    }
                }
            }
            if (stnp_dst) {
                __asm__ volatile("dmb ishst" ::: "memory");
            }
            return;
        } else if (world_size == 2) {
            const float16_t *s0 = (const float16_t*)srcs[0] + start_elem;
            const float16_t *s1 = (const float16_t*)srcs[1] + start_elem;
            size_t i = 0;
            if (fp16_reduce) {
                for (; i + 8 <= count; i += 8) {
                    vst1q_f16(dst_all + i, vaddq_f16(vld1q_f16(s0 + i), vld1q_f16(s1 + i)));
                }
            } else {
                for (; i + 8 <= count; i += 8) {
                    float16x8_t v0 = vld1q_f16(s0 + i);
                    float16x8_t v1 = vld1q_f16(s1 + i);
                    float32x4_t lo = vaddq_f32(vcvt_f32_f16(vget_low_f16(v0)), vcvt_f32_f16(vget_low_f16(v1)));
                    float32x4_t hi = vaddq_f32(vcvt_f32_f16(vget_high_f16(v0)), vcvt_f32_f16(vget_high_f16(v1)));
                    vst1q_f16(dst_all + i, vcombine_f16(vcvt_f16_f32(lo), vcvt_f16_f32(hi)));
                }
            }
            for (; i < count; i++) {
                dst_all[i] = (float16_t)((float)s0[i] + (float)s1[i]);
            }
            return;
        }
    } else if (dtype == 1 && op == 0 && world_size == 4) {
        float * __restrict__ dst = (float*)dst_ptr;
        const float *s0 = (const float*)srcs[0] + start_elem;
        const float *s1 = (const float*)srcs[1] + start_elem;
        const float *s2 = (const float*)srcs[2] + start_elem;
        const float *s3 = (const float*)srcs[3] + start_elem;
        #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1)
        for (size_t i = 0; i < (count & ~3UL); i += 4) {
            float32x4_t v = vaddq_f32(
                vaddq_f32(vld1q_f32(s0 + i), vld1q_f32(s1 + i)),
                vaddq_f32(vld1q_f32(s2 + i), vld1q_f32(s3 + i))
            );
            vst1q_f32(dst + i, v);
        }
        for (size_t i = (count & ~3UL); i < count; i++) {
            dst[i] = (s0[i] + s1[i]) + (s2[i] + s3[i]);
        }
        return;
    }
#endif

    if (dtype == 0) {
        __fp16 *dst = (__fp16*)dst_ptr;
        #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1)
        for (size_t idx = 0; idx < count; idx++) {
            size_t i = start_elem + idx;
            float acc = (float)(((const __fp16*)srcs[0])[i]);
            for (int r = 1; r < world_size; r++) {
                float v = (float)(((const __fp16*)srcs[r])[i]);
                if (op == 0) acc += v;
                else if (op == 1) { if (v > acc) acc = v; }
                else if (op == 2) { if (v < acc) acc = v; }
                else if (op == 3) acc *= v;
            }
            dst[idx] = (__fp16)acc;
        }
    } else if (dtype == 1) {
        float *dst = (float*)dst_ptr;
        #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1)
        for (size_t idx = 0; idx < count; idx++) {
            size_t i = start_elem + idx;
            float acc = ((const float*)srcs[0])[i];
            for (int r = 1; r < world_size; r++) {
                float v = ((const float*)srcs[r])[i];
                if (op == 0) acc += v;
                else if (op == 1) { if (v > acc) acc = v; }
                else if (op == 2) { if (v < acc) acc = v; }
                else if (op == 3) acc *= v;
            }
            dst[idx] = acc;
        }
    } else if (dtype == 2) {
        int64_t *dst = (int64_t*)dst_ptr;
        for (size_t idx = 0; idx < count; idx++) {
            size_t i = start_elem + idx;
            int64_t acc = ((const int64_t*)srcs[0])[i];
            for (int r = 1; r < world_size; r++) {
                int64_t v = ((const int64_t*)srcs[r])[i];
                if (op == 0) acc += v;
                else if (op == 1) { if (v > acc) acc = v; }
                else if (op == 2) { if (v < acc) acc = v; }
                else if (op == 3) acc *= v;
            }
            dst[idx] = acc;
        }
    } else if (dtype == 3) {
        int32_t *dst = (int32_t*)dst_ptr;
        for (size_t idx = 0; idx < count; idx++) {
            size_t i = start_elem + idx;
            int32_t acc = ((const int32_t*)srcs[0])[i];
            for (int r = 1; r < world_size; r++) {
                int32_t v = ((const int32_t*)srcs[r])[i];
                if (op == 0) acc += v;
                else if (op == 1) { if (v > acc) acc = v; }
                else if (op == 2) { if (v < acc) acc = v; }
                else if (op == 3) acc *= v;
            }
            dst[idx] = acc;
        }
    } else if (dtype == 4 || dtype == 5) {
        uint8_t *dst = (uint8_t*)dst_ptr;
        for (size_t idx = 0; idx < count; idx++) {
            size_t i = start_elem + idx;
            uint8_t acc = srcs[0][i];
            for (int r = 1; r < world_size; r++) {
                uint8_t v = srcs[r][i];
                if (op == 0) acc += v;
                else if (op == 1) { if (v > acc) acc = v; }
                else if (op == 2) { if (v < acc) acc = v; }
            }
            dst[idx] = acc;
        }
    } else if (dtype == 6) {
        uint16_t *dst = (uint16_t*)dst_ptr;
        for (size_t idx = 0; idx < count; idx++) {
            size_t i = start_elem + idx;
            float acc = bf16_to_fp32(((const uint16_t*)srcs[0])[i]);
            for (int r = 1; r < world_size; r++) {
                float v = bf16_to_fp32(((const uint16_t*)srcs[r])[i]);
                if (op == 0) acc += v;
                else if (op == 1) { if (v > acc) acc = v; }
                else if (op == 2) { if (v < acc) acc = v; }
                else if (op == 3) acc *= v;
            }
            dst[idx] = fp32_to_bf16(acc);
        }
    }
}

static inline void maybe_log_ar_stats(ShmComm *comm, size_t chunk_bytes, uint64_t t0, uint64_t t1, uint64_t t2, uint64_t t3, uint64_t t4) {
    comm->ar_calls++;
    comm->ar_bytes += chunk_bytes;
    comm->ar_d2h_ns += (t1 - t0);
    comm->ar_wait_ns += (t2 - t1);
    comm->ar_red_ns += (t3 - t2);
    comm->ar_h2d_ns += (t4 - t3);
    if ((comm->ar_calls % 2000ULL) == 0ULL) {
        double n = (double)comm->ar_calls;
        fprintf(stderr,
                "[shm_hccl_v7 stats rank=%d] AR calls=%llu avg_B=%.0f | d2h=%.1fus wait=%.1fus red=%.1fus h2d=%.1fus tot=%.1fus\n",
                comm->rank, (unsigned long long)comm->ar_calls, (double)comm->ar_bytes / n,
                (double)comm->ar_d2h_ns / (1000.0 * n), (double)comm->ar_wait_ns / (1000.0 * n),
                (double)comm->ar_red_ns / (1000.0 * n), (double)comm->ar_h2d_ns / (1000.0 * n),
                (double)(comm->ar_d2h_ns + comm->ar_wait_ns + comm->ar_red_ns + comm->ar_h2d_ns) / (1000.0 * n));
        fflush(stderr);
    }
}

static inline void do_ring_all_reduce(
    ShmComm *comm,
    const void *in_dev_ptr,
    void *out_dev_ptr,
    size_t chunk_elems,
    size_t chunk_bytes,
    int dtype,
    int op
) {
    int rank = comm->rank;
    int ws = comm->world_size;
    ShmRegion *reg = comm->region;
    uint64_t step = __atomic_add_fetch(&comm->step, 1, __ATOMIC_SEQ_CST);
    uint64_t slot_idx = step & (RING_SLOTS - 1);

    const bool use_small = (chunk_bytes <= SMALL_SLOT_BYTES);
    uint8_t *my_slot = use_small ? reg->small_ring[slot_idx][rank] : reg->ring_buf[slot_idx][rank];
    const uint8_t *srcs[MAX_RANKS];
    if (use_small) {
        for (int r = 0; r < ws; r++) srcs[r] = reg->small_ring[slot_idx][r];
    } else {
        for (int r = 0; r < ws; r++) srcs[r] = reg->ring_buf[slot_idx][r];
    }

    uint64_t t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0;
    int track = (comm->stats_mode >= 2) || (comm->stats_mode == 1 && rank == 0);
    if (track) t0 = mono_ns();

    const bool pinned_ok = comm->pinned_d2h && comm->bounce_pinned && comm->host_bounce != NULL && use_small;
    uint8_t *d2h_pin = (uint8_t*)comm->host_bounce;
    uint8_t *h2d_pin = NULL;
    if (comm->host_bounce != NULL && comm->bounce_size >= 2UL * SMALL_SLOT_BYTES && chunk_bytes <= SMALL_SLOT_BYTES) {
        h2d_pin = d2h_pin + SMALL_SLOT_BYTES;
    } else if (comm->local_h2d_buf != NULL && comm->local_h2d_pinned && comm->local_h2d_size >= chunk_bytes) {
        h2d_pin = (uint8_t*)comm->local_h2d_buf;
    }

    // V11_LOCAL small-packet path (<= 512 KiB, covering Q=8 80 KiB, Q=16 160 KiB & M=32/B=4 320 KiB):
    // Pinned D2H -> skip writing own 1/4 shard to /dev/shm -> feed own shard directly
    // from local pinned d2h_pin into NEON FP32 accumulator -> STNP writeback to pinned h2d_pin.
    const bool use_v11_local = (ws == 4 && comm->v11_local_small && pinned_ok && h2d_pin != NULL &&
                                dtype == 0 && op == 0 && !comm->fp16_reduce &&
                                !comm->q8_early_team && !comm->pair_overlap && chunk_elems >= 256UL);
    if (use_v11_local) {
        const size_t per_rank = (((chunk_elems + 3UL) / 4UL) + 63UL) & ~63UL;
        size_t own_s = (size_t)rank * per_rank;
        if (own_s > chunk_elems) own_s = chunk_elems;
        size_t own_e = own_s + per_rank;
        if (own_e > chunk_elems) own_e = chunk_elems;
        const size_t own_off = own_s * 2UL;
        const size_t own_end = own_e * 2UL;

        aclrtMemcpy(d2h_pin, chunk_bytes, in_dev_ptr, chunk_bytes, ACL_MEMCPY_DEVICE_TO_HOST);
        if (own_off > 0UL) {
            memcpy(my_slot, d2h_pin, own_off);
        }
        if (own_end < chunk_bytes) {
            memcpy(my_slot + own_end, d2h_pin + own_end, chunk_bytes - own_end);
        }
        if (track) t1 = mono_ns();
        __atomic_store_n(&reg->rank_sync[rank].arrive_seq, step, __ATOMIC_RELEASE);
        wait_arrive(reg->rank_sync, 4, rank, step);
        if (track) t2 = mono_ns();

        srcs[rank] = d2h_pin;
        uint8_t *ring_out = reg->ring_out[slot_idx];
        const size_t shard_omp_min = (comm->omp_min_elems > 4UL) ? (comm->omp_min_elems / 4UL) : 1UL;
        const size_t shard_omp_max = (comm->omp_max_elems > 4UL) ? (comm->omp_max_elems / 4UL) : 1UL;
        reduce_ptrs_to_dst(
            ring_out + own_off, srcs, 4, rank, own_s, own_e,
            0, 0, 0, comm->max_omp_threads, shard_omp_min, shard_omp_max);

        __atomic_store_n(&reg->rank_sync[rank].mid_seq, step, __ATOMIC_RELEASE);
        if (own_end > own_off) {
            stnp_copy_bytes(h2d_pin + own_off, ring_out + own_off, own_end - own_off);
        }
        wait_mid(reg->rank_sync, 4, rank, step);

        for (int j = 1; j < 4; j++) {
            const int r = rank ^ j;
            size_t rs = (size_t)r * per_rank;
            if (rs >= chunk_elems) continue;
            size_t re = rs + per_rank;
            if (re > chunk_elems) re = chunk_elems;
            stnp_copy_bytes(h2d_pin + rs * 2UL, ring_out + rs * 2UL, (re - rs) * 2UL);
        }
        if (track) t3 = mono_ns();

        __atomic_add_fetch(&comm->v11_local_small_calls, 1, __ATOMIC_RELAXED);
        aclrtMemcpy(out_dev_ptr, chunk_bytes, h2d_pin, chunk_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
        if (track) {
            t4 = mono_ns();
            maybe_log_ar_stats(comm, chunk_bytes, t0, t1, t2, t3, t4);
        }
        return;
    }

    if (pinned_ok) {
        aclrtMemcpy(d2h_pin, chunk_bytes, in_dev_ptr, chunk_bytes, ACL_MEMCPY_DEVICE_TO_HOST);
        memcpy(my_slot, d2h_pin, chunk_bytes);
        srcs[rank] = d2h_pin;
    } else {
        aclrtMemcpy(my_slot, chunk_bytes, in_dev_ptr, chunk_bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    }
    if (track) t1 = mono_ns();
    __atomic_store_n(&reg->rank_sync[rank].arrive_seq, step, __ATOMIC_RELEASE);

#if defined(__aarch64__)
    // NUMA-overlapped 4-rank FP16 SUM for decode payloads <= 32 KB (4KB T=1 & 16KB T=4):
    if (chunk_bytes <= 32768UL && comm->pair_overlap && ws == 4 && dtype == 0 && op == 0 && !comm->fp16_reduce
        && comm->pair_f32_buf != NULL && comm->host_bounce != NULL
        && !(comm->part_reduce && chunk_bytes >= comm->part_reduce_min_bytes)) {
        int partner = rank ^ 1;
        int rem0 = (rank < 2) ? 2 : 0;
        int rem1 = rem0 + 1;
        wait_arrive_rank(reg->rank_sync, partner, step);
        if (track) t2 = mono_ns();
        const float16_t *p_self = (comm->pinned_d2h && comm->bounce_pinned)
            ? (const float16_t*)comm->host_bounce
            : (const float16_t*)srcs[rank];
        reduce_pair_fp16_to_f32(comm->pair_f32_buf, p_self, (const float16_t*)srcs[partner], chunk_elems);
        wait_arrive_rank(reg->rank_sync, rem0, step);
        wait_arrive_rank(reg->rank_sync, rem1, step);
        uint16_t *pair_dst = (uint16_t*)(h2d_pin != NULL ? h2d_pin : d2h_pin);
        reduce_finish_fp16_from_f32(
            (float16_t*)pair_dst,
            comm->pair_f32_buf,
            (const float16_t*)srcs[rem0],
            (const float16_t*)srcs[rem1],
            chunk_elems);
        if (track) t3 = mono_ns();
        aclrtMemcpy(out_dev_ptr, chunk_bytes, pair_dst, chunk_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
        if (track) {
            t4 = mono_ns();
            maybe_log_ar_stats(comm, chunk_bytes, t0, t1, t2, t3, t4);
        }
        return;
    }
#endif

    // D2H was published *before* the fork: no peer needs a worker to run
    // in order to make progress. Keep one arrive_seq and one step per AR.
    const bool early = comm->q8_early_team && chunk_elems == 40960 && dtype == 0 && op == 0;
    TeamArrival arrival{reg->rank_sync, step, track ? &t2 : nullptr};
    if (early) {
        __atomic_add_fetch(&comm->q8_early_calls, 1, __ATOMIC_RELAXED);
    } else {
        wait_arrive(reg->rank_sync, ws, rank, step);
        if (track) t2 = mono_ns();
    }

    if (comm->part_reduce && ws > 1 && chunk_bytes >= comm->part_reduce_min_bytes) {
        size_t el_sz = dtype_size(dtype);
        size_t align = (el_sz > 0 && el_sz <= 128) ? (128 / el_sz) : 1;
        if (align == 0) align = 1;
        size_t per_rank = (chunk_elems + (size_t)ws - 1) / (size_t)ws;
        per_rank = (per_rank + align - 1) & ~(align - 1);
        size_t s = (size_t)rank * per_rank;
        size_t e = s + per_rank;
        if (s > chunk_elems) s = chunk_elems;
        if (e > chunk_elems) e = chunk_elems;

        uint8_t *ring_out = reg->ring_out[slot_idx];
        reduce_ptrs_to_dst(ring_out + s * el_sz, srcs, ws, rank, s, e, dtype, op, comm->fp16_reduce, comm->max_omp_threads, comm->omp_min_elems, comm->omp_max_elems);

        __atomic_store_n(&reg->rank_sync[rank].mid_seq, step, __ATOMIC_RELEASE);
        wait_mid(reg->rank_sync, ws, rank, step);
        if (h2d_pin != NULL) {
            stnp_copy_bytes(h2d_pin, ring_out, chunk_bytes);
        }
        if (track) t3 = mono_ns();

        aclrtMemcpy(out_dev_ptr, chunk_bytes, h2d_pin != NULL ? h2d_pin : ring_out, chunk_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
        if (track) {
            t4 = mono_ns();
            maybe_log_ar_stats(comm, chunk_bytes, t0, t1, t2, t3, t4);
        }
        return;
    }

    uint8_t *h2d_dst = (h2d_pin != NULL) ? h2d_pin : d2h_pin;
    reduce_ptrs_to_dst(h2d_dst, srcs, ws, rank, 0, chunk_elems, dtype, op, comm->fp16_reduce, comm->max_omp_threads, comm->omp_min_elems, comm->omp_max_elems,
                       early ? &arrival : nullptr, h2d_pin != NULL);
    if (track) t3 = mono_ns();
    aclrtMemcpy(out_dev_ptr, chunk_bytes, h2d_dst, chunk_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (track) {
        t4 = mono_ns();
        maybe_log_ar_stats(comm, chunk_bytes, t0, t1, t2, t3, t4);
    }
}

// Fast Prefill All-Reduce (> 1 MB .. <= 40 MB):
// Uses 4-slot large_ring + local-NUMA pinned H2D buffer + persistent pthread synchronous aclrtMemcpy
// to overlap D2H(Half1) || Reduce(Half0) and H2D(Half0) || Reduce(Half1) with ZERO mid_seq/done_seq barriers!
static void do_overlapped_large_all_reduce(
    ShmComm *comm,
    void *out_dev_ptr,
    const void *in_dev_ptr,
    size_t numel,
    size_t total_bytes,
    int dtype,
    int op
) {
    int rank = comm->rank;
    int ws = comm->world_size;
    ShmRegion *reg = comm->region;
    size_t el_sz = dtype_size(dtype);
    uint8_t *h2d_buf = (uint8_t*)comm->local_h2d_buf;

    int track = (comm->stats_mode >= 2) || (comm->stats_mode == 1 && rank == 0);
    uint64_t t0 = track ? mono_ns() : 0;

    // For 1 MB < total_bytes < 4 MB (e.g., 2 MB): single-slot large_ring -> local pinned H2D (1 barrier only!)
    if (total_bytes < 4UL * 1024UL * 1024UL || !comm->dma_worker.running) {
        uint64_t step = __atomic_add_fetch(&comm->step, 1, __ATOMIC_SEQ_CST);
        uint64_t slot = step & (LARGE_RING_SLOTS - 1);
        aclrtMemcpy(reg->large_ring[slot][rank], total_bytes, in_dev_ptr, total_bytes, ACL_MEMCPY_DEVICE_TO_HOST);
        __atomic_store_n(&reg->rank_sync[rank].arrive_seq, step, __ATOMIC_RELEASE);
        wait_arrive(reg->rank_sync, ws, rank, step);

        const uint8_t *srcs[MAX_RANKS];
        for (int r = 0; r < ws; r++) srcs[r] = reg->large_ring[slot][r];
        reduce_ptrs_to_dst(h2d_buf, srcs, ws, rank, 0, numel, dtype, op, comm->fp16_reduce, comm->max_omp_threads);

        aclrtMemcpy(out_dev_ptr, total_bytes, h2d_buf, total_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
        if (track) {
            uint64_t t_end = mono_ns();
            comm->lg_calls++;
            comm->lg_bytes += total_bytes;
            comm->lg_tot_ns += (t_end - t0);
        }
        return;
    }

    // 2-Half Synchronous-DMA + OpenMP Overlap (>= 4 MB .. <= 40 MB, e.g. 8MB, 13.8MB, 16MB!):
    size_t half_elems = ((numel / 2UL) + 63UL) & ~63UL;
    if (half_elems >= numel) half_elems = numel / 2UL;
    size_t elems0 = half_elems;
    size_t elems1 = numel - half_elems;
    size_t bytes0 = elems0 * el_sz;
    size_t bytes1 = elems1 * el_sz;

    uint64_t step0 = __atomic_fetch_add(&comm->step, 2ULL, __ATOMIC_SEQ_CST) + 1ULL;
    uint64_t step1 = step0 + 1ULL;
    uint64_t slot0 = step0 & (LARGE_RING_SLOTS - 1);
    uint64_t slot1 = step1 & (LARGE_RING_SLOTS - 1);

    // Stage 1: D2H(Half0) -> arrive(step0)
    aclrtMemcpy(reg->large_ring[slot0][rank], bytes0, in_dev_ptr, bytes0, ACL_MEMCPY_DEVICE_TO_HOST);
    __atomic_store_n(&reg->rank_sync[rank].arrive_seq, step0, __ATOMIC_RELEASE);
    wait_arrive(reg->rank_sync, ws, rank, step0);

    // Stage 2 (OVERLAP #1): Worker runs D2H(Half1) WHILE Main+OpenMP reduces Half0 -> local pinned h2d_buf[0]!
    dma_worker_start(&comm->dma_worker, reg->large_ring[slot1][rank],
                     (const uint8_t*)in_dev_ptr + bytes0, bytes1, ACL_MEMCPY_DEVICE_TO_HOST);
    const uint8_t *srcs0[MAX_RANKS];
    for (int r = 0; r < ws; r++) srcs0[r] = reg->large_ring[slot0][r];
    reduce_ptrs_to_dst(h2d_buf, srcs0, ws, rank, 0, elems0, dtype, op, comm->fp16_reduce, comm->max_omp_threads);

    // Wait D2H(Half1) -> arrive(step1)
    dma_worker_wait(&comm->dma_worker);
    __atomic_store_n(&reg->rank_sync[rank].arrive_seq, step1, __ATOMIC_RELEASE);
    wait_arrive(reg->rank_sync, ws, rank, step1);

    // Stage 3 (OVERLAP #2): Worker runs H2D(Half0) from local pinned h2d_buf[0] WHILE Main+OpenMP reduces Half1 -> h2d_buf[bytes0]!
    dma_worker_start(&comm->dma_worker, out_dev_ptr, h2d_buf, bytes0, ACL_MEMCPY_HOST_TO_DEVICE);
    const uint8_t *srcs1[MAX_RANKS];
    for (int r = 0; r < ws; r++) srcs1[r] = reg->large_ring[slot1][r];
    reduce_ptrs_to_dst(h2d_buf + bytes0, srcs1, ws, rank, 0, elems1, dtype, op, comm->fp16_reduce, comm->max_omp_threads);

    // Stage 4: Wait H2D(Half0), then H2D(Half1) from local pinned h2d_buf[bytes0]
    dma_worker_wait(&comm->dma_worker);
    aclrtMemcpy((uint8_t*)out_dev_ptr + bytes0, bytes1, h2d_buf + bytes0, bytes1, ACL_MEMCPY_HOST_TO_DEVICE);

    if (track) {
        uint64_t t_end = mono_ns();
        comm->lg_calls++;
        comm->lg_bytes += total_bytes;
        comm->lg_tot_ns += (t_end - t0);
        if ((comm->lg_calls % 20ULL) == 0ULL) {
            fprintf(stderr,
                    "[shm_hccl_v7 overlap rank=%d] bytes=%zu tot=%.2fms (81x=%.1fms)\n",
                    rank, total_bytes, (double)(t_end - t0) / 1e6, 81.0 * (double)(t_end - t0) / 1e6);
            fflush(stderr);
        }
    }
}

static void host_all_reduce_cb(void *arg) {
    ShmGraphTask *t = (ShmGraphTask*)arg;
    ShmComm *comm = t->comm;
    ensure_acl_ctx(comm);
    int rank = comm->rank;
    int ws = comm->world_size;
    ShmRegion *reg = comm->region;
    size_t chunk_elems = t->numel;
    size_t chunk_bytes = t->bytes;

    if (chunk_bytes <= RING_SLOT_BYTES) {
        do_ring_all_reduce(comm, t->in_dev_ptr, t->out_dev_ptr, chunk_elems, chunk_bytes, t->dtype, t->op);
        return;
    }

    uint64_t step = __atomic_add_fetch(&comm->step, 1, __ATOMIC_SEQ_CST);
    aclrtMemcpy(reg->in_buf[rank], chunk_bytes, t->in_dev_ptr, chunk_bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    __atomic_store_n(&reg->rank_sync[rank].arrive_seq, step, __ATOMIC_RELEASE);
    wait_arrive(reg->rank_sync, ws, rank, step);

    const uint8_t *srcs[MAX_RANKS];
    for (int r = 0; r < ws; r++) srcs[r] = reg->in_buf[r];
    size_t el_sz = dtype_size(t->dtype);
    size_t per_rank = (chunk_elems + ws - 1) / ws;
    size_t s = rank * per_rank;
    size_t e = s + per_rank;
    if (s > chunk_elems) s = chunk_elems;
    if (e > chunk_elems) e = chunk_elems;
    reduce_ptrs_to_dst(reg->out_buf + s * el_sz, srcs, ws, rank, s, e, t->dtype, t->op, comm->fp16_reduce, comm->max_omp_threads);

    __atomic_store_n(&reg->rank_sync[rank].mid_seq, step, __ATOMIC_RELEASE);
    wait_mid(reg->rank_sync, ws, rank, step);

    aclrtMemcpy(t->out_dev_ptr, chunk_bytes, reg->out_buf, chunk_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    __atomic_store_n(&reg->rank_sync[rank].done_seq, step, __ATOMIC_RELEASE);
    wait_done(reg->rank_sync, ws, rank, step);
}

static void host_all_gather_cb(void *arg) {
    ShmGraphTask *t = (ShmGraphTask*)arg;
    ShmComm *comm = t->comm;
    ensure_acl_ctx(comm);
    int rank = comm->rank;
    int ws = comm->world_size;
    ShmRegion *reg = comm->region;
    size_t in_bytes = t->bytes;
    size_t out_bytes = in_bytes * (size_t)ws;

    uint64_t t0 = 0;
    int track = (comm->stats_mode >= 2) || (comm->stats_mode == 1 && rank == 0);
    if (track) t0 = mono_ns();
    uint64_t step = __atomic_add_fetch(&comm->step, 1, __ATOMIC_SEQ_CST);
    if (in_bytes <= RING_SLOT_BYTES) {
        uint64_t slot_idx = step & (RING_SLOTS - 1);
        const bool use_small = (in_bytes <= SMALL_SLOT_BYTES);
        uint8_t *my_slot = use_small ? reg->small_ring[slot_idx][rank] : reg->ring_buf[slot_idx][rank];
        if (comm->pinned_d2h && comm->bounce_pinned && comm->host_bounce != NULL && use_small) {
            aclrtMemcpy(comm->host_bounce, in_bytes, t->in_dev_ptr, in_bytes, ACL_MEMCPY_DEVICE_TO_HOST);
            memcpy(my_slot, comm->host_bounce, in_bytes);
        } else {
            aclrtMemcpy(my_slot, in_bytes, t->in_dev_ptr, in_bytes, ACL_MEMCPY_DEVICE_TO_HOST);
        }
        __atomic_store_n(&reg->rank_sync[rank].arrive_seq, step, __ATOMIC_RELEASE);
        wait_arrive(reg->rank_sync, ws, rank, step);
        for (int r = 0; r < ws; r++) {
            const uint8_t *src_r = use_small ? reg->small_ring[slot_idx][r] : reg->ring_buf[slot_idx][r];
            memcpy((uint8_t*)comm->host_bounce + (size_t)r * in_bytes, src_r, in_bytes);
        }
        aclrtMemcpy(t->out_dev_ptr, out_bytes, comm->host_bounce, out_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
        if (track) {
            comm->ag_calls++;
            comm->ag_bytes += in_bytes;
            comm->ag_tot_ns += (mono_ns() - t0);
        }
        return;
    }

    aclrtMemcpy(reg->in_buf[rank], in_bytes, t->in_dev_ptr, in_bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    __atomic_store_n(&reg->rank_sync[rank].arrive_seq, step, __ATOMIC_RELEASE);
    wait_arrive(reg->rank_sync, ws, rank, step);

    for (int r = 0; r < ws; r++) {
        uint8_t *dst = (uint8_t*)t->out_dev_ptr + (size_t)r * in_bytes;
        aclrtMemcpy(dst, in_bytes, reg->in_buf[r], in_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    }

    __atomic_store_n(&reg->rank_sync[rank].done_seq, step, __ATOMIC_RELEASE);
    wait_done(reg->rank_sync, ws, rank, step);
}

static void host_reduce_scatter_cb(void *arg) {
    ShmGraphTask *t = (ShmGraphTask*)arg;
    ShmComm *comm = t->comm;
    ensure_acl_ctx(comm);
    int rank = comm->rank;
    int ws = comm->world_size;
    ShmRegion *reg = comm->region;
    size_t total_elems = t->numel;
    size_t total_bytes = t->bytes;
    size_t out_elems = total_elems / ws;
    size_t out_bytes = total_bytes / ws;

    uint64_t step = __atomic_add_fetch(&comm->step, 1, __ATOMIC_SEQ_CST);
    if (total_bytes <= RING_SLOT_BYTES) {
        uint64_t slot_idx = step & (RING_SLOTS - 1);
        const bool use_small = (total_bytes <= SMALL_SLOT_BYTES);
        uint8_t *my_slot = use_small ? reg->small_ring[slot_idx][rank] : reg->ring_buf[slot_idx][rank];
        const uint8_t *srcs[MAX_RANKS];
        for (int r = 0; r < ws; r++) srcs[r] = use_small ? reg->small_ring[slot_idx][r] : reg->ring_buf[slot_idx][r];
        aclrtMemcpy(my_slot, total_bytes, t->in_dev_ptr, total_bytes, ACL_MEMCPY_DEVICE_TO_HOST);
        __atomic_store_n(&reg->rank_sync[rank].arrive_seq, step, __ATOMIC_RELEASE);
        wait_arrive(reg->rank_sync, ws, rank, step);
        size_t s = rank * out_elems;
        size_t e = s + out_elems;
        reduce_ptrs_to_dst((uint8_t*)comm->host_bounce, srcs, ws, rank, s, e, t->dtype, t->op, comm->fp16_reduce, comm->max_omp_threads);
        aclrtMemcpy(t->out_dev_ptr, out_bytes, comm->host_bounce, out_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
        return;
    }

    aclrtMemcpy(reg->in_buf[rank], total_bytes, t->in_dev_ptr, total_bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    __atomic_store_n(&reg->rank_sync[rank].arrive_seq, step, __ATOMIC_RELEASE);
    wait_arrive(reg->rank_sync, ws, rank, step);

    const uint8_t *srcs[MAX_RANKS];
    for (int r = 0; r < ws; r++) srcs[r] = reg->in_buf[r];
    size_t el_sz = dtype_size(t->dtype);
    size_t s = rank * out_elems;
    size_t e = s + out_elems;
    reduce_ptrs_to_dst(reg->out_buf + s * el_sz, srcs, ws, rank, s, e, t->dtype, t->op, comm->fp16_reduce, comm->max_omp_threads);
    aclrtMemcpy(t->out_dev_ptr, out_bytes, reg->out_buf + s * el_sz, out_bytes, ACL_MEMCPY_HOST_TO_DEVICE);

    __atomic_store_n(&reg->rank_sync[rank].done_seq, step, __ATOMIC_RELEASE);
    wait_done(reg->rank_sync, ws, rank, step);
}

static inline void ensure_bounce(ShmComm *comm) {
    if (comm->host_bounce == NULL) {
        if (aclrtMallocHost(&comm->host_bounce, comm->bounce_size) == 0 && comm->host_bounce != NULL) {
            comm->bounce_pinned = 1;
        } else if (posix_memalign(&comm->host_bounce, 128, comm->bounce_size) != 0) {
            comm->host_bounce = NULL;
        }
    }
}

int shm_all_reduce(ShmComm *comm, void *out_dev_ptr, const void *in_dev_ptr, size_t numel, int dtype, int op, void *stream, int is_capturing) {
    stream = flush_npu_stream();
    size_t el_sz = dtype_size(dtype);
    size_t total_bytes = numel * el_sz;
    if (is_capturing && total_bytes <= SLOT_SIZE) {
        ensure_bounce(comm);
        if (comm->host_bounce != NULL) {
            if (comm->acl_ctx == NULL) aclrtGetCurrentContext(&comm->acl_ctx);
            ShmGraphTask *t = (ShmGraphTask*)malloc(sizeof(ShmGraphTask));
            t->comm = comm;
            t->in_dev_ptr = in_dev_ptr;
            t->out_dev_ptr = out_dev_ptr;
            t->numel = numel;
            t->bytes = total_bytes;
            t->dtype = dtype;
            t->op = op;
            aclrtLaunchHostFunc(stream, host_all_reduce_cb, t);
            return 0;
        }
    }
    if (is_capturing) warn_capture_unsupported("shm_all_reduce", total_bytes);

    int rank = comm->rank;
    int ws = comm->world_size;
    ShmRegion *reg = comm->region;

    if (total_bytes <= RING_SLOT_BYTES) {
        ensure_bounce(comm);
        if (comm->host_bounce != NULL) {
            if (comm->async_eager && comm->eager_tasks != NULL) {
                if (comm->acl_ctx == NULL) aclrtGetCurrentContext(&comm->acl_ctx);
                uint64_t idx = __atomic_fetch_add(&comm->eager_task_idx, 1, __ATOMIC_RELAXED) & (EAGER_TASK_RING - 1);
                ShmGraphTask *t = &comm->eager_tasks[idx];
                t->comm = comm;
                t->in_dev_ptr = in_dev_ptr;
                t->out_dev_ptr = out_dev_ptr;
                t->numel = numel;
                t->bytes = total_bytes;
                t->dtype = dtype;
                t->op = op;
                aclrtLaunchHostFunc(stream, host_all_reduce_cb, t);
                return 0;
            }
            aclrtSynchronizeStream(stream);
            do_ring_all_reduce(comm, in_dev_ptr, out_dev_ptr, numel, total_bytes, dtype, op);
            return 0;
        }
    }

#ifdef SHM_BUILD_V8
    if (comm->pipe_tiles && !is_capturing && dtype == 0 && op == 0 &&
        numel >= comm->pipe_min_rows * 5120UL && numel <= 4096UL * 5120UL && numel % 5120UL == 0) {
        if (aclrtSynchronizeStream(stream)) {
            fprintf(stderr, "[shm_v8] stream synchronization failed\n");
            abort();  // vLLM does not check the return code of this C API.
        }
        pipe_reduce(comm, out_dev_ptr, in_dev_ptr, total_bytes);
        return 0;
    }
#endif
    aclrtSynchronizeStream(stream);

    // Fast 2-half synchronous-DMA + OpenMP overlap into local-NUMA pinned H2D (1 MB < bytes <= 40 MB)
    if (comm->large_overlap && comm->local_h2d_buf != NULL && total_bytes <= comm->local_h2d_size) {
        do_overlapped_large_all_reduce(comm, out_dev_ptr, in_dev_ptr, numel, total_bytes, dtype, op);
        return 0;
    }

    size_t max_elems = SLOT_SIZE / el_sz;
    size_t offset_elems = 0;
    while (offset_elems < numel) {
        size_t chunk_elems = numel - offset_elems;
        if (chunk_elems > max_elems) chunk_elems = max_elems;
        size_t chunk_bytes = chunk_elems * el_sz;
        const uint8_t *cur_in = (const uint8_t*)in_dev_ptr + offset_elems * el_sz;
        uint8_t *cur_out = (uint8_t*)out_dev_ptr + offset_elems * el_sz;

        uint64_t step = __atomic_add_fetch(&comm->step, 1, __ATOMIC_SEQ_CST);
        aclrtMemcpy(reg->in_buf[rank], chunk_bytes, cur_in, chunk_bytes, ACL_MEMCPY_DEVICE_TO_HOST);
        __atomic_store_n(&reg->rank_sync[rank].arrive_seq, step, __ATOMIC_RELEASE);
        wait_arrive(reg->rank_sync, ws, rank, step);

        const uint8_t *srcs[MAX_RANKS];
        for (int r = 0; r < ws; r++) srcs[r] = reg->in_buf[r];
        size_t align_e = (el_sz > 0 && el_sz <= 128) ? (128 / el_sz) : 1;
        if (align_e == 0) align_e = 1;
        size_t per_rank = (chunk_elems + (size_t)ws - 1) / (size_t)ws;
        per_rank = (per_rank + align_e - 1) & ~(align_e - 1);
        size_t s = (size_t)rank * per_rank;
        size_t e = s + per_rank;
        if (s > chunk_elems) s = chunk_elems;
        if (e > chunk_elems) e = chunk_elems;

        reduce_ptrs_to_dst(reg->out_buf + s * el_sz, srcs, ws, rank, s, e, dtype, op, comm->fp16_reduce, comm->max_omp_threads);

        __atomic_store_n(&reg->rank_sync[rank].mid_seq, step, __ATOMIC_RELEASE);
        wait_mid(reg->rank_sync, ws, rank, step);

        aclrtMemcpy(cur_out, chunk_bytes, reg->out_buf, chunk_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
        __atomic_store_n(&reg->rank_sync[rank].done_seq, step, __ATOMIC_RELEASE);
        wait_done(reg->rank_sync, ws, rank, step);

        offset_elems += chunk_elems;
    }
    return 0;
}

int shm_all_gather(ShmComm *comm, void *out_dev_ptr, const void *in_dev_ptr, size_t in_bytes, void *stream, int is_capturing) {
    stream = flush_npu_stream();
    if (is_capturing && in_bytes <= SLOT_SIZE) {
        ensure_bounce(comm);
        if (comm->host_bounce != NULL) {
            if (comm->acl_ctx == NULL) aclrtGetCurrentContext(&comm->acl_ctx);
            ShmGraphTask *t = (ShmGraphTask*)malloc(sizeof(ShmGraphTask));
            t->comm = comm;
            t->in_dev_ptr = in_dev_ptr;
            t->out_dev_ptr = out_dev_ptr;
            t->numel = 0;
            t->bytes = in_bytes;
            t->dtype = 4;
            t->op = 0;
            aclrtLaunchHostFunc(stream, host_all_gather_cb, t);
            return 0;
        }
    }
    if (is_capturing) warn_capture_unsupported("shm_all_gather", in_bytes);

    int rank = comm->rank;
    int ws = comm->world_size;
    ShmRegion *reg = comm->region;

    if (in_bytes <= RING_SLOT_BYTES) {
        ensure_bounce(comm);
        if (comm->host_bounce != NULL) {
            if (comm->async_eager && comm->eager_tasks != NULL) {
                if (comm->acl_ctx == NULL) aclrtGetCurrentContext(&comm->acl_ctx);
                uint64_t idx = __atomic_fetch_add(&comm->eager_task_idx, 1, __ATOMIC_RELAXED) & (EAGER_TASK_RING - 1);
                ShmGraphTask *t = &comm->eager_tasks[idx];
                t->comm = comm;
                t->in_dev_ptr = in_dev_ptr;
                t->out_dev_ptr = out_dev_ptr;
                t->numel = 0;
                t->bytes = in_bytes;
                t->dtype = 4;
                t->op = 0;
                aclrtLaunchHostFunc(stream, host_all_gather_cb, t);
                return 0;
            }
            size_t out_bytes = in_bytes * (size_t)ws;
            aclrtSynchronizeStream(stream);
            uint64_t step = __atomic_add_fetch(&comm->step, 1, __ATOMIC_SEQ_CST);
            uint64_t slot_idx = step & (RING_SLOTS - 1);
            const bool use_small = (in_bytes <= SMALL_SLOT_BYTES);
            uint8_t *my_slot = use_small ? reg->small_ring[slot_idx][rank] : reg->ring_buf[slot_idx][rank];
            if (comm->pinned_d2h && comm->bounce_pinned && comm->host_bounce != NULL && use_small) {
                aclrtMemcpy(comm->host_bounce, in_bytes, in_dev_ptr, in_bytes, ACL_MEMCPY_DEVICE_TO_HOST);
                memcpy(my_slot, comm->host_bounce, in_bytes);
            } else {
                aclrtMemcpy(my_slot, in_bytes, in_dev_ptr, in_bytes, ACL_MEMCPY_DEVICE_TO_HOST);
            }
            __atomic_store_n(&reg->rank_sync[rank].arrive_seq, step, __ATOMIC_RELEASE);
            wait_arrive(reg->rank_sync, ws, rank, step);
            for (int r = 0; r < ws; r++) {
                const uint8_t *src_r = use_small ? reg->small_ring[slot_idx][r] : reg->ring_buf[slot_idx][r];
                memcpy((uint8_t*)comm->host_bounce + (size_t)r * in_bytes, src_r, in_bytes);
            }
            aclrtMemcpy(out_dev_ptr, out_bytes, comm->host_bounce, out_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
            return 0;
        }
    }

    aclrtSynchronizeStream(stream);
    size_t offset = 0;
    while (offset < in_bytes) {
        size_t chunk = in_bytes - offset;
        if (chunk > SLOT_SIZE) chunk = SLOT_SIZE;
        uint64_t step = __atomic_add_fetch(&comm->step, 1, __ATOMIC_SEQ_CST);
        aclrtMemcpy(reg->in_buf[rank], chunk, (const uint8_t*)in_dev_ptr + offset, chunk, ACL_MEMCPY_DEVICE_TO_HOST);
        __atomic_store_n(&reg->rank_sync[rank].arrive_seq, step, __ATOMIC_RELEASE);
        wait_arrive(reg->rank_sync, ws, rank, step);
        for (int r = 0; r < ws; r++) {
            uint8_t *dst = (uint8_t*)out_dev_ptr + (size_t)r * in_bytes + offset;
            aclrtMemcpy(dst, chunk, reg->in_buf[r], chunk, ACL_MEMCPY_HOST_TO_DEVICE);
        }
        __atomic_store_n(&reg->rank_sync[rank].done_seq, step, __ATOMIC_RELEASE);
        wait_done(reg->rank_sync, ws, rank, step);
        offset += chunk;
    }
    return 0;
}

int shm_reduce_scatter(ShmComm *comm, void *out_dev_ptr, const void *in_dev_ptr, size_t total_numel, int dtype, int op, void *stream, int is_capturing) {
    stream = flush_npu_stream();
    size_t el_sz = dtype_size(dtype);
    size_t total_bytes = total_numel * el_sz;
    int ws = comm->world_size;
    int rank = comm->rank;
    size_t out_bytes = total_bytes / ws;
    size_t out_numel = total_numel / ws;

    if (is_capturing && total_bytes <= SLOT_SIZE) {
        ensure_bounce(comm);
        if (comm->host_bounce != NULL) {
            if (comm->acl_ctx == NULL) aclrtGetCurrentContext(&comm->acl_ctx);
            ShmGraphTask *t = (ShmGraphTask*)malloc(sizeof(ShmGraphTask));
            t->comm = comm;
            t->in_dev_ptr = in_dev_ptr;
            t->out_dev_ptr = out_dev_ptr;
            t->numel = total_numel;
            t->bytes = total_bytes;
            t->dtype = dtype;
            t->op = op;
            aclrtLaunchHostFunc(stream, host_reduce_scatter_cb, t);
            return 0;
        }
    }
    if (is_capturing) warn_capture_unsupported("shm_reduce_scatter", total_bytes);

    ShmRegion *reg = comm->region;
    if (total_bytes <= RING_SLOT_BYTES) {
        ensure_bounce(comm);
        if (comm->host_bounce != NULL) {
            if (comm->async_eager && comm->eager_tasks != NULL) {
                if (comm->acl_ctx == NULL) aclrtGetCurrentContext(&comm->acl_ctx);
                uint64_t idx = __atomic_fetch_add(&comm->eager_task_idx, 1, __ATOMIC_RELAXED) & (EAGER_TASK_RING - 1);
                ShmGraphTask *t = &comm->eager_tasks[idx];
                t->comm = comm;
                t->in_dev_ptr = in_dev_ptr;
                t->out_dev_ptr = out_dev_ptr;
                t->numel = total_numel;
                t->bytes = total_bytes;
                t->dtype = dtype;
                t->op = op;
                aclrtLaunchHostFunc(stream, host_reduce_scatter_cb, t);
                return 0;
            }
            aclrtSynchronizeStream(stream);
            uint64_t step = __atomic_add_fetch(&comm->step, 1, __ATOMIC_SEQ_CST);
            uint64_t slot_idx = step & (RING_SLOTS - 1);
            const bool use_small = (total_bytes <= SMALL_SLOT_BYTES);
            uint8_t *my_slot = use_small ? reg->small_ring[slot_idx][rank] : reg->ring_buf[slot_idx][rank];
            const uint8_t *srcs[MAX_RANKS];
            for (int r = 0; r < ws; r++) srcs[r] = use_small ? reg->small_ring[slot_idx][r] : reg->ring_buf[slot_idx][r];
            aclrtMemcpy(my_slot, total_bytes, in_dev_ptr, total_bytes, ACL_MEMCPY_DEVICE_TO_HOST);
            __atomic_store_n(&reg->rank_sync[rank].arrive_seq, step, __ATOMIC_RELEASE);
            wait_arrive(reg->rank_sync, ws, rank, step);
            size_t s = rank * out_numel;
            size_t e = s + out_numel;
            reduce_ptrs_to_dst((uint8_t*)comm->host_bounce, srcs, ws, rank, s, e, dtype, op, comm->fp16_reduce, comm->max_omp_threads);
            aclrtMemcpy(out_dev_ptr, out_bytes, comm->host_bounce, out_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
            return 0;
        }
    }

    aclrtSynchronizeStream(stream);
    if (total_bytes <= SLOT_SIZE) {
        uint64_t step = __atomic_add_fetch(&comm->step, 1, __ATOMIC_SEQ_CST);
        aclrtMemcpy(reg->in_buf[rank], total_bytes, in_dev_ptr, total_bytes, ACL_MEMCPY_DEVICE_TO_HOST);
        __atomic_store_n(&reg->rank_sync[rank].arrive_seq, step, __ATOMIC_RELEASE);
        wait_arrive(reg->rank_sync, ws, rank, step);
        const uint8_t *srcs[MAX_RANKS];
        for (int r = 0; r < ws; r++) srcs[r] = reg->in_buf[r];
        size_t s = rank * out_numel;
        size_t e = s + out_numel;
        reduce_ptrs_to_dst(reg->out_buf + s * el_sz, srcs, ws, rank, s, e, dtype, op, comm->fp16_reduce, comm->max_omp_threads);
        aclrtMemcpy(out_dev_ptr, out_bytes, reg->out_buf + s * el_sz, out_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
        __atomic_store_n(&reg->rank_sync[rank].done_seq, step, __ATOMIC_RELEASE);
        wait_done(reg->rank_sync, ws, rank, step);
        return 0;
    }

    for (int target_r = 0; target_r < ws; target_r++) {
        size_t offset_elems = 0;
        size_t max_elems = SLOT_SIZE / el_sz;
        while (offset_elems < out_numel) {
            size_t chunk_elems = out_numel - offset_elems;
            if (chunk_elems > max_elems) chunk_elems = max_elems;
            size_t chunk_bytes = chunk_elems * el_sz;
            size_t global_elem_offset = (size_t)target_r * out_numel + offset_elems;

            uint64_t step = __atomic_add_fetch(&comm->step, 1, __ATOMIC_SEQ_CST);
            aclrtMemcpy(reg->in_buf[rank], chunk_bytes, (const uint8_t*)in_dev_ptr + global_elem_offset * el_sz, chunk_bytes, ACL_MEMCPY_DEVICE_TO_HOST);
            __atomic_store_n(&reg->rank_sync[rank].arrive_seq, step, __ATOMIC_RELEASE);
            wait_arrive(reg->rank_sync, ws, rank, step);

            const uint8_t *srcs[MAX_RANKS];
            for (int r = 0; r < ws; r++) srcs[r] = reg->in_buf[r];
            size_t per_rank = (chunk_elems + ws - 1) / ws;
            size_t s = rank * per_rank;
            size_t e = s + per_rank;
            if (s > chunk_elems) s = chunk_elems;
            if (e > chunk_elems) e = chunk_elems;
            reduce_ptrs_to_dst(reg->out_buf + s * el_sz, srcs, ws, rank, s, e, dtype, op, comm->fp16_reduce, comm->max_omp_threads);

            __atomic_store_n(&reg->rank_sync[rank].mid_seq, step, __ATOMIC_RELEASE);
            wait_mid(reg->rank_sync, ws, rank, step);

            if (rank == target_r) {
                aclrtMemcpy((uint8_t*)out_dev_ptr + offset_elems * el_sz, chunk_bytes, reg->out_buf, chunk_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
            }
            __atomic_store_n(&reg->rank_sync[rank].done_seq, step, __ATOMIC_RELEASE);
            wait_done(reg->rank_sync, ws, rank, step);
            offset_elems += chunk_elems;
        }
    }
    return 0;
}

int shm_broadcast(ShmComm *comm, void *dev_ptr, size_t total_bytes, int root, void *stream, int is_capturing) {
    stream = flush_npu_stream();
    if (is_capturing) warn_capture_unsupported("shm_broadcast", total_bytes);
    int rank = comm->rank;
    int ws = comm->world_size;
    ShmRegion *reg = comm->region;
    aclrtSynchronizeStream(stream);
    size_t offset = 0;
    while (offset < total_bytes) {
        size_t chunk = total_bytes - offset;
        if (chunk > SLOT_SIZE) chunk = SLOT_SIZE;
        uint64_t step = __atomic_add_fetch(&comm->step, 1, __ATOMIC_SEQ_CST);
        if (rank == root) {
            aclrtMemcpy(reg->out_buf, chunk, (const uint8_t*)dev_ptr + offset, chunk, ACL_MEMCPY_DEVICE_TO_HOST);
        }
        __atomic_store_n(&reg->rank_sync[rank].arrive_seq, step, __ATOMIC_RELEASE);
        wait_arrive(reg->rank_sync, ws, rank, step);
        if (rank != root) {
            aclrtMemcpy((uint8_t*)dev_ptr + offset, chunk, reg->out_buf, chunk, ACL_MEMCPY_HOST_TO_DEVICE);
        }
        __atomic_store_n(&reg->rank_sync[rank].done_seq, step, __ATOMIC_RELEASE);
        wait_done(reg->rank_sync, ws, rank, step);
        offset += chunk;
    }
    return 0;
}

int shm_gather(ShmComm *comm, void *out_dev_ptr, const void *in_dev_ptr, size_t in_bytes, int dst, void *stream, int is_capturing) {
    stream = flush_npu_stream();
    if (is_capturing) warn_capture_unsupported("shm_gather", in_bytes);
    int rank = comm->rank;
    int ws = comm->world_size;
    ShmRegion *reg = comm->region;
    aclrtSynchronizeStream(stream);
    size_t offset = 0;
    while (offset < in_bytes) {
        size_t chunk = in_bytes - offset;
        if (chunk > SLOT_SIZE) chunk = SLOT_SIZE;
        uint64_t step = __atomic_add_fetch(&comm->step, 1, __ATOMIC_SEQ_CST);
        aclrtMemcpy(reg->in_buf[rank], chunk, (const uint8_t*)in_dev_ptr + offset, chunk, ACL_MEMCPY_DEVICE_TO_HOST);
        __atomic_store_n(&reg->rank_sync[rank].arrive_seq, step, __ATOMIC_RELEASE);
        wait_arrive(reg->rank_sync, ws, rank, step);
        if (rank == dst && out_dev_ptr != NULL) {
            for (int r = 0; r < ws; r++) {
                uint8_t *dst_ptr = (uint8_t*)out_dev_ptr + (size_t)r * in_bytes + offset;
                aclrtMemcpy(dst_ptr, chunk, reg->in_buf[r], chunk, ACL_MEMCPY_HOST_TO_DEVICE);
            }
        }
        __atomic_store_n(&reg->rank_sync[rank].done_seq, step, __ATOMIC_RELEASE);
        wait_done(reg->rank_sync, ws, rank, step);
        offset += chunk;
    }
    return 0;
}

} // extern "C"
