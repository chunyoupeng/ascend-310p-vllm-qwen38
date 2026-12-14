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
constexpr size_t N = 8 * 5120;
constexpr unsigned Patterns = 11, Rounds = 137;
using Vec = std::vector<float16_t>;
Vec inputs[Patterns][4], expected[Patterns];

void prepare() {
    unsigned seed = 38;
    for (unsigned k = 0; k < Patterns; ++k) {
        auto &x = inputs[k];
        for (unsigned r = 0; r < 4; ++r) {
            x[r].resize(N + 1);
            for (auto &v : x[r])
                v = (float16_t)(((int)(rand_r(&seed) % 8193) - 4096) *
                                (r % 2 ? 0.0001220703125f : 0.125f));
        }
        // Pairwise FP32 gives zero; left-associated FP32 gives 2^-11.
        x[0][0] = 32768;
        x[1][0] = x[3][0] = 0.00048828125f;
        x[2][0] = -32768;
        expected[k].resize(N + 1);
        for (size_t i = 0; i <= N; ++i) {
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
}  // namespace

int main() {
    alarm(30);  // bounded failure for a broken wait protocol
    void *mem = mmap(nullptr, sizeof(ShmRegion), PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANON, -1, 0);  // only the Q8 slots are touched
    if (mem == MAP_FAILED) return 2;
    check_gate();
    prepare();
    std::thread workers[4];
    for (int r = 0; r < 4; ++r) workers[r] = std::thread(rank_test, (ShmRegion*)mem, r);
    for (auto &w : workers) w.join();
    munmap(mem, sizeof(ShmRegion));
    printf("PASS TP4 Q8: %u mixed ring rounds, staggered DMA, bitwise FP32 SUM\n", Rounds);
}
