// AArch64 CPU only. Four concurrent ranks, real v7 ring/NEON/OpenMP, memcpy for ACL.
// g++ -O3 -march=armv8.2-a+fp16 -fopenmp -ffunction-sections -Wl,--gc-sections test_v7_q8_team.cpp -o /tmp/check_q8
// for n in 1 2 4; do OMP_THREAD_LIMIT=$n /tmp/check_q8 || exit 1; done
// On arm64 macOS with Homebrew GCC use -Wl,-dead_strip instead of --gc-sections.
#include "shm_hccl_v7.cpp"
#include <thread>
#include <vector>

static thread_local bool slow_dma;
extern "C" int aclrtMemcpy(void *dst, size_t cap, const void *src, size_t n, int kind) {
    if (n > cap) abort();
    if (kind == ACL_MEMCPY_DEVICE_TO_HOST && slow_dma) {
        // A premature read can observe a mix of two different generations.
        memcpy(dst, src, n / 2);
        usleep(100);
        memcpy((char*)dst + n / 2, (const char*)src + n / 2, n - n / 2);
    } else {
        memcpy(dst, src, n);
    }
    return 0;
}

namespace {
static_assert(SMALL_SLOT_BYTES == 512UL * 1024UL, "SMALL_SLOT_BYTES must be 512 KiB for Q=8/Q=16/M=32");
constexpr size_t N = 8 * 5120;
constexpr size_t MaxN = 64 * 5120;  // covers Q=8 (80KB), Q=16 (160KB), M=32 (320KB), 512KB, and M=64 (640KB fallback)
constexpr unsigned Patterns = 11, Rounds = 137;
using Vec = std::vector<float16_t>;
Vec inputs[Patterns][4], expected[Patterns];

void prepare() {
    unsigned seed = 38;
    for (unsigned k = 0; k < Patterns; ++k) {
        auto &x = inputs[k];
        for (unsigned r = 0; r < 4; ++r) {
            x[r].resize(MaxN + 4);
            for (auto &v : x[r])
                v = (float16_t)(((int)(rand_r(&seed) % 8193) - 4096) *
                                (r % 2 ? 0.0001220703125f : 0.125f));
        }
        // Pairwise FP32 gives zero; left-associated FP32 gives 2^-11.
        for (size_t idx : {size_t(0), size_t(10240), size_t(20480), size_t(40960), size_t(81920), size_t(163840), size_t(262144)}) {
            x[0][idx] = 32768;
            x[1][idx] = x[3][idx] = 0.00048828125f;
            x[2][idx] = -32768;
        }
        expected[k].resize(MaxN + 4);
        for (size_t i = 0; i < MaxN + 4; ++i) {
            float a = (float)x[0][i] + (float)x[1][i];
            float b = (float)x[2][i] + (float)x[3][i];
            expected[k][i] = (float16_t)(a + b);
        }
    }
}

void check_gate() {
    ShmComm c{};
    c.world_size = 4;
    c.max_omp_threads = 10;
    c.omp_min_elems = 16384;
    c.omp_max_elems = 65536;
    const char *key = "SHM_HCCL_Q8_EARLY_TEAM";
    unsetenv(key);
    if (q8_early_enabled(&c)) abort();
    setenv(key, "1", 1);
    if (!q8_early_enabled(&c)) abort();
    for (int *flag : {&c.part_reduce, &c.fp16_reduce, &c.world_size, &c.max_omp_threads}) {
        int old = *flag;
        *flag = 1;
        if (q8_early_enabled(&c)) abort();
        *flag = old;
    }
    c.omp_min_elems = 65536;
    if (q8_early_enabled(&c)) abort();
}

void rank_test(ShmRegion *region, int r) {
    Vec out(N + 2), bounce(N + 1);
    ShmComm c{};
    c.rank = r;
    c.world_size = 4;
    c.region = region;
    c.host_bounce = bounce.data();
    c.max_omp_threads = 10;
    c.omp_min_elems = 16384;
    c.omp_max_elems = 65536;
    uint64_t actions = 0, tracked = 0;
    for (unsigned it = 0; it < Rounds; ++it) {
        // Mix baseline and candidate ranks, including adjacent fallback sizes.
        // A fast rank must not reuse a slot while a peer is still consuming it.
        c.q8_early_team = it % 10 != (unsigned)r;
        c.stats_mode = it % 3;
        tracked += c.stats_mode == 2 || (c.stats_mode == 1 && r == 0);
        const size_t n = it % 7 == 0 ? N + 1 : N;
        const unsigned k = it % Patterns;
        slow_dma = (it % 8 == (unsigned)r);
        out[n] = (float16_t)1234;
        do_ring_all_reduce(&c, inputs[k][r].data(), out.data(), n, n * 2, 0, 0);
        actions += c.q8_early_team && n == N;
        if (memcmp(out.data(), expected[k].data(), n * 2) || out[n] != (float16_t)1234 ||
            shm_q8_early_count(&c) != actions || c.step != it + 1 || c.ar_calls != tracked ||
            c.ar_wait_ns > 30000000000ULL || c.ar_red_ns > 30000000000ULL) {
            fprintf(stderr, "Q8 ring mismatch rank=%d it=%u\n", r, it);
            abort();
        }
    }
}

void rank_test_v11_local(ShmRegion *region, int r) {
    // 128B-aligned pinned bounce simulator covering 2 * SMALL_SLOT_BYTES (1024 KiB) + M=64 (640 KiB)
    void *aligned_bounce = nullptr;
    if (posix_memalign(&aligned_bounce, 128, 4UL * SMALL_SLOT_BYTES) != 0) abort();
    Vec out(MaxN + 8);
    ShmComm c{};
    c.rank = r;
    c.world_size = 4;
    c.region = region;
    c.host_bounce = aligned_bounce;
    c.bounce_size = 4UL * SMALL_SLOT_BYTES;
    c.bounce_pinned = 1;
    c.pinned_d2h = 1;
    c.v11_local_small = 1;
    c.max_omp_threads = 10;
    c.omp_min_elems = 16384;
    c.omp_max_elems = 262144;

    const size_t shapes[] = {
        8 * 5120,       // Q=8 (80 KiB)
        8 * 5120 + 1,   // unaligned Q=8+1
        16 * 5120,      // Q=16 / B=2 (160 KiB)
        16 * 5120 + 3,  // unaligned Q=16+3
        32 * 5120,      // M=32 / B=4 / B=2 DDTree (320 KiB, 163,840 elems)
        32 * 5120 + 5,  // unaligned M=32+5
        262144,         // exact 512 KiB SMALL_SLOT_BYTES boundary
        64 * 5120,      // M=64 (640 KiB > 512 KiB fallback to ring_buf)
    };
    constexpr unsigned NumShapes = sizeof(shapes) / sizeof(shapes[0]);
    uint64_t expected_local = 0;

    for (unsigned it = 0; it < Rounds; ++it) {
        const size_t n = shapes[it % NumShapes];
        const size_t bytes = n * 2UL;
        const unsigned k = (it + 3) % Patterns;
        slow_dma = ((it + 2) % 6 == (unsigned)r);
        // Every 11th round test 1-barrier pinned local-src + STNP mode across all 4 ranks uniformly.
        c.v11_local_small = (it % 11 != 0) ? 1 : 0;
        c.stats_mode = it % 3;

        const uint64_t next_slot = (c.step + 1ULL) & (RING_SLOTS - 1);
        const size_t per_rank = (((n + 3UL) / 4UL) + 63UL) & ~63UL;
        size_t own_s = (size_t)r * per_rank;
        if (own_s > n) own_s = n;
        size_t own_e = own_s + per_rank;
        if (own_e > n) own_e = n;
        const bool expect_v11 = c.v11_local_small && bytes <= SMALL_SLOT_BYTES;
        if (expect_v11 && own_e > own_s) {
            // Poison own 1/4 shard in /dev/shm small_ring to prove V11_LOCAL skips writing it
            // and reads own shard directly from local pinned buffer into NEON FP32 accumulator.
            memset(region->small_ring[next_slot][r] + own_s * 2UL, 0x7e, (own_e - own_s) * 2UL);
        }

        out[n] = (float16_t)1234;
        do_ring_all_reduce(&c, inputs[k][r].data(), out.data(), n, bytes, 0, 0);
        expected_local += expect_v11 ? 1ULL : 0ULL;

        bool poison_intact = true;
        if (expect_v11 && own_e > own_s) {
            const uint8_t *slot_own = region->small_ring[next_slot][r] + own_s * 2UL;
            poison_intact = (slot_own[0] == 0x7e && slot_own[(own_e - own_s) * 2UL - 1] == 0x7e);
        }
        if (!poison_intact || memcmp(out.data(), expected[k].data(), bytes) ||
            out[n] != (float16_t)1234 || shm_v11_local_small_count(&c) != expected_local ||
            c.step != it + 1) {
            fprintf(stderr, "V11_LOCAL mismatch rank=%d it=%u n=%zu poison=%d cnt=%llu/%llu\n",
                    r, it, n, (int)poison_intact,
                    (unsigned long long)shm_v11_local_small_count(&c),
                    (unsigned long long)expected_local);
            abort();
        }
    }
    free(aligned_bounce);
}
}  // namespace

int main() {
    alarm(30);  // bounded failure for a broken wait protocol
    void *mem = mmap(nullptr, sizeof(ShmRegion), PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANON, -1, 0);
    if (mem == MAP_FAILED) return 2;
    check_gate();
    prepare();
    std::thread workers[4];
    for (int r = 0; r < 4; ++r) workers[r] = std::thread(rank_test, (ShmRegion*)mem, r);
    for (auto &w : workers) w.join();
    memset(mem, 0, sizeof(RankSync) * MAX_RANKS);
    for (int r = 0; r < 4; ++r) workers[r] = std::thread(rank_test_v11_local, (ShmRegion*)mem, r);
    for (auto &w : workers) w.join();
    munmap(mem, sizeof(ShmRegion));
    printf("PASS TP4 Q8/Q16/M32/512KB V11_LOCAL + STNP: %u mixed rounds x2, staggered DMA, bitwise FP32 SUM\n", Rounds);
}
