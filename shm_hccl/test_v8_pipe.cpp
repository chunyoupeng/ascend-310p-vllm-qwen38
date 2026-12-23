// CPU-only AArch64: real eager dispatcher, NEON, OpenMP, two pthread DMA workers.
// No ACL, torch, shared files or NPU. Uses <1.5 GiB resident. Build with GCC:
// g++ -O3 -march=armv8.2-a+fp16 -fopenmp test_v8_pipe.cpp -o /tmp/test_v8_pipe
// for n in 1 4 10; do OMP_THREAD_LIMIT=$n /tmp/test_v8_pipe || exit 1; done
#include "shm_hccl_v8.cpp"
#include <thread>
#include <vector>

namespace c10_npu {
NPUStream getCurrentNPUStream(signed char) { return {}; }
void *NPUStream::stream(bool) const { return nullptr; }
}

static int good_ctx, bad_ctx, retry_ctx, slow_ctx;
static thread_local bool fail_once, slow;
static unsigned failures;
extern "C" int aclrtSynchronizeStream(void *) { return 0; }
extern "C" int aclrtGetCurrentContext(void **) { abort(); }
extern "C" int aclrtSetCurrentContext(void *p) {
    fail_once = p == &retry_ctx;
    slow = p == &slow_ctx;
    return p == &bad_ctx;
}
extern "C" int aclrtLaunchHostFunc(void *, aclrtHostFunc fn, void *arg) {
    fn(arg);
    if (fn != pipe_job) free(arg);
    return 0;
}
extern "C" int aclrtMallocHost(void **, size_t) { abort(); }
extern "C" int aclrtFreeHost(void *) { abort(); }
extern "C" int aclrtMemcpy(void *dst, size_t cap, const void *src, size_t n, int kind) {
    if (n > cap || (kind != ACL_MEMCPY_DEVICE_TO_HOST && kind != ACL_MEMCPY_HOST_TO_DEVICE)) abort();
    memcpy(dst, src, n / 2);
    if (fail_once) {
        fail_once = false;
        __atomic_add_fetch(&failures, 1, __ATOMIC_RELAXED);
        return 1;
    }
    usleep(slow ? 250 : 50); // consumers must wait for both halves
    memcpy((char *)dst + n / 2, (const char *)src + n / 2, n - n / 2);
    return 0;
}

namespace {
constexpr size_t N = kPipeBytes / 2;
using Vec = std::vector<float16_t>;
Vec x[4], expected;

enum Case { Off, On, MissingD2H, FailedH2D, NoPin, Mismatch, MixedMode, MixedThreshold, Retry, MixedSlots, MixedGather, MixedLocal };

void test_rank(ShmRegion *reg, int rank, unsigned tiles, Case scenario, bool direct, unsigned slots, bool striped, unsigned req_min_rows) {
    Vec pin(N + 1), result(N + 1), bounce(5120 * 8);
    ShmComm c{};
    c.region = reg;
    c.rank = rank;
    c.world_size = 4;
    c.host_bounce = bounce.data();
    c.max_omp_threads = 10;
    c.large_overlap = 1;
    c.local_h2d_buf = pin.data();
    c.local_h2d_size = kPipeBytes;
    c.local_h2d_pinned = !(scenario == NoPin && rank == 1);
    c.acl_ctx = scenario == Retry ? &retry_ctx : slots && rank == 2 ? &slow_ctx : &good_ctx;
    c.stats_mode = getenv("SHM_HCCL_STATS") ? atoi(getenv("SHM_HCCL_STATS")) : 0;
    if (!(scenario == MissingD2H && rank == 3)) {
        auto &w = c.dma_worker;
        w.acl_ctx = c.acl_ctx;
        pthread_mutex_init(&w.mu, nullptr);
        pthread_cond_init(&w.cv, nullptr);
        if (pthread_create(&w.thread, nullptr, dma_worker_main, &w)) abort();
        w.running = 1;
    }
    if (scenario == FailedH2D && rank == 2) c.acl_ctx = &bad_ctx;
    pipe_prepare(&c);
    c.acl_ctx = &good_ctx; // inject only in workers, not on the capture callback caller
    RankSync &me = reg->rank_sync[rank];
    if (scenario == Mismatch && rank == 0) me.pipe_vote = 16;
    if (scenario == MixedMode && rank == 0) me.pipe_vote ^= kDirect;
    if (scenario == MixedThreshold && rank == 2) me.pipe_vote ^= 1U << 8;
    if (scenario == MixedSlots && rank == 3) me.pipe_vote ^= 1U << 20;
    if (scenario == MixedGather && rank == 1) me.pipe_vote ^= 1U << 22;
    if (scenario == MixedLocal && rank == 0) me.pipe_vote ^= 1U << 23;
    __atomic_store_n(&me.init_seq, 1, __ATOMIC_RELEASE);
    wait_init(reg->rank_sync, 4, 1);
    pipe_commit(&c);
    const bool enabled = scenario == On || scenario == Retry || (direct && scenario == NoPin);
    const unsigned wanted = enabled ? (tiles | (direct ? kDirect : 0)) : 0;
    const unsigned min_rows = req_min_rows ? req_min_rows : (slots || tiles == 32 || tiles == 10 ? 1024 : 4096);
    const unsigned active = enabled && !direct ? slots : 0;
    if (shm_v8_lane_gather(&c) != (active == 1 && striped)) abort();
    const bool local = active == 1 && striped && getenv("SHM_HCCL_V11_LOCAL");
    if (shm_v11_local(&c) != local) abort();
    if (shm_v8_slots(&c) != active || c.pipe_min_rows != (enabled ? min_rows : 0) ||
        c.pipe_tiles != wanted || c.large_overlap != (scenario != MissingD2H) ||
        c.pipe_h2d.running != enabled) abort();
    uint64_t steps = 0, calls = 0;
    pin[N] = result[N] = 1234;
    auto check = [&](size_t count, bool inplace, bool capture, bool negate) {
        for (size_t i = 0; i < count; ++i)
            result[i] = !inplace ? (float16_t)0 : negate ? -x[rank][i] : x[rank][i];
        result[count] = 1234;
        const bool hit = enabled && count >= min_rows * 5120UL && count % 5120 == 0 && !capture;
        // Neither publication nor SUM may touch even the first byte beyond
        // the recycled region, including a shorter, non-block-aligned tail.
        unsigned slices = tiles;
        if (local && tiles == 16 && count == 1792 * 5120UL) slices = 20;
        if (local && tiles == 16 && count == 2048 * 5120UL) slices = 24;
        const size_t limit = active * ((count * 2 + slices * 512 - 1) / (slices * 512)) * 512;
        auto *buf = reg->in_buf[rank];
        if (hit && active) {
            buf[limit] = 0xa5;
            buf[kPipeBytes + limit / 4] = 0x5a;
        }
        const auto *src = inplace ? result.data() : x[rank].data();
        const size_t rows = count / 5120;
        if (local && hit && rows <= 2048 && (rows % 16) == 0) {
            if (shm_v11_kick(&c, result.data(), src, rows)) abort();
        } else {
            if ((rows == 4096 || !enabled) && !shm_v11_kick(&c, result.data(), src, rows)) abort();
            if (shm_all_reduce(&c, result.data(), src, count, 0, 0, nullptr, capture)) abort();
        }
        steps += !capture && c.large_overlap && count * 2 >= (4UL << 20) ? 2 : 1;
        if (hit && active && (buf[limit] != 0xa5 || buf[kPipeBytes + limit / 4] != 0x5a)) abort();
        calls += hit;
        uint64_t last = (steps << 5) + slices - 1;
        bool bad = c.step != steps || me.arrive_seq != steps || shm_v8_pipe_count(&c) != calls ||
                   (hit && (me.pipe_input != last || me.pipe_sum != last)) ||
                   result[count] != 1234 || result[N] != 1234 || pin[N] != 1234;
        if (!negate) bad |= memcmp(result.data(), expected.data(), count * 2) != 0;
        else for (size_t i = 0; i < count; ++i) bad |= result[i] != -expected[i];
        if (bad) {
            fprintf(stderr, "FAIL rank=%d case=%d tiles=%u count=%zu step=%llu\n", rank,
                    scenario, tiles, count, (unsigned long long)steps);
            abort();
        }
    };
    if (scenario == Retry && local) check(2048 * 5120, false, false, false);
    check(N, false, false, false);
    if (enabled) {
        check(N, true, false, true); // changed input and in-place overwrite
        if (scenario == On) {
            check(2048 * 5120, false, false, false);
            if (active) {
                check(2048 * 5120, true, false, true);
                check(1792 * 5120, false, false, false);
            }
            if (min_rows == 512) {
                for (size_t rows : {511, 512, 513, 640, 768, 896, 1023, 1024, 1152, 1235, 1792, 1824, 2387, 3616})
                    check(rows * 5120, rows % 2, false, rows % 2);
            } else if (min_rows == 1024) {
                for (size_t rows : {1023, 1024, 1025, 1328, 1808, 3584, 3616, 4095})
                    check(rows * 5120, rows % 2, false, rows % 2);
            }
        }
        check(N - 1, false, false, false); // old overlap
        check(8 * 5120, false, false, false); // decode
        check(N, false, true, false); // captured fallback
        check(N, false, false, false);
    }
    pipe_stop(&c.pipe_h2d);
    pipe_stop(&c.dma_worker);
}

void test(unsigned tiles, Case scenario, bool direct = false, unsigned slots = 0, bool striped = false, unsigned req_min_rows = 0) {
    if (scenario == Off) unsetenv("SHM_HCCL_V8_PIPE");
    else setenv("SHM_HCCL_V8_PIPE", direct ? "2" : "1", 1);
    if (striped) setenv("SHM_HCCL_V8_LANE_GATHER", "1", 1);
    else unsetenv("SHM_HCCL_V8_LANE_GATHER");
    if (slots) setenv("SHM_HCCL_V8_SLOTS", slots == 1 ? "1" : "2", 1);
    else unsetenv("SHM_HCCL_V8_SLOTS");
    char buf[16];
    snprintf(buf, sizeof(buf), "%u", tiles);
    setenv("SHM_HCCL_V8_TILES", buf, 1);
    if (req_min_rows) {
        snprintf(buf, sizeof(buf), "%u", req_min_rows);
        setenv("SHM_HCCL_V8_MIN_ROWS", buf, 1);
    } else if (slots || tiles == 32 || tiles == 10) {
        setenv("SHM_HCCL_V8_MIN_ROWS", "1024", 1);
    } else {
        unsetenv("SHM_HCCL_V8_MIN_ROWS");
    }
    void *mem = mmap(nullptr, sizeof(ShmRegion), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (mem == MAP_FAILED) abort();
    std::thread ranks[4];
    for (int r = 0; r < 4; ++r) ranks[r] = std::thread(test_rank, (ShmRegion *)mem, r, tiles, scenario, direct, slots, striped, req_min_rows);
    for (auto &t : ranks) t.join();
    munmap(mem, sizeof(ShmRegion));
}
} // namespace

int main() {
    alarm(180);
    unsetenv("SHM_HCCL_V11_LOCAL");
    unsigned seed = 6251;
    for (auto &v : x) v.resize(N);
    expected.resize(N);
    for (size_t i = 0; i < N; ++i) {
        for (int r = 0; r < 4; ++r) {
            seed = 1664525U * seed + 1013904223U;
            x[r][i] = (float16_t)(((int)(seed >> 19) - 4096) * (r % 2 ? 0.0001220703125f : 0.125f));
        }
        if (i % 4096 == 0) {
            x[0][i] = 32768;
            x[2][i] = -32768;
            x[1][i] = x[3][i] = 0.00048828125f; // pairwise = 0; left-fold = 2^-11
        }
        float a = (float)x[0][i] + (float)x[1][i], b = (float)x[2][i] + (float)x[3][i];
        expected[i] = (float16_t)(a + b);
    }
    for (Case scenario : {Off, MissingD2H, FailedH2D, NoPin, Mismatch, MixedMode, MixedThreshold, Retry}) test(8, scenario);
    for (unsigned tiles : {4, 8, 16, 32}) test(tiles, On);
    for (Case scenario : {MixedMode, MissingD2H, FailedH2D, NoPin, Retry}) test(10, scenario, true);
    for (unsigned tiles : {4, 8, 10, 16, 32}) test(tiles, On, true);
    for (unsigned slots : {1, 2}) {
        for (unsigned tiles : {4, 8, 16, 32}) test(tiles, On, false, slots);
        test(16, MixedSlots, false, slots);
        test(16, On, true, slots); // direct must ignore SLOTS
    }
    for (unsigned tiles : {4, 8, 16, 32}) test(tiles, On, false, 1, true);
    test(16, MixedGather, false, 1, true);
    test(16, On, false, 0, true); // disabled without one-slot mode
    test(16, On, false, 2, true);
    test(16, On, true, 1, true);
    setenv("SHM_HCCL_V11_LOCAL", "1", 1);
    test(16, MixedLocal, false, 1, true);
    test(16, On, false, 1, false);  // local requires striped gather
    for (unsigned tiles : {4, 16, 32}) test(tiles, On, false, 1, true);
    // Lowered SHM_HCCL_V8_MIN_ROWS=512 across pinned, direct, slots, lane gather, and V11_LOCAL
    unsetenv("SHM_HCCL_V11_LOCAL");
    for (unsigned tiles : {4, 16, 32}) test(tiles, On, false, 0, false, 512);
    test(16, On, true, 0, false, 512);
    test(16, On, false, 1, true, 512);
    test(16, MixedThreshold, false, 1, true, 512);
    setenv("SHM_HCCL_V11_LOCAL", "1", 1);
    for (unsigned tiles : {4, 16, 32}) test(tiles, On, false, 1, true, 512);
    test(16, Retry, false, 1, true);
    // Also exercise the opt-in kernel in the standard CPU test invocation.
    setenv("SHM_HCCL_FUSED_TP4", "1", 1);
    test(16, On, false, 1, true, 512);
    if (failures != 24) abort();
    puts("PASS TP4 512..4096 pinned + direct, scratch slots 0/1/2, lane gather, local + kick: 4/8/10/16/20/24/32 tiles, FP32 SUM, in-place, retry, votes, mixed fallbacks");
}
