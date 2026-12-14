/* CPU-only test of the production TP4 NEON FP16 -> FP32 pairwise SUM.
 * AArch64, no ACL/torch dependency (unused entry points are discarded):
 *   g++ -O3 -march=armv8.2-a+fp16 -fopenmp -ffunction-sections \
 *       -Wl,--gc-sections test_v7_fp32.cpp -o /tmp/test_v7_fp32
 *   OMP_THREAD_LIMIT=2 /tmp/test_v7_fp32   # smaller teams than requested
 *   /tmp/test_v7_fp32                     # normal teams
 *   /tmp/test_v7_fp32 --bench-920         # optional, requires 64 idle cores
 */
#include "shm_hccl_v7.cpp"
#include <algorithm>
#include <thread>
#include <vector>

namespace {
constexpr size_t kCapacity = 64 * 5120;
constexpr size_t kThresholds[] = {65536, 40960};

bool check() {
    constexpr size_t offset = 13;
    constexpr size_t capacity = offset + kCapacity + 1;
    std::vector<float16_t> input[4];
    const uint8_t *srcs[4];
    unsigned seed = 27;
    for (int r = 0; r < 4; ++r) {
        input[r].resize(capacity);
        for (auto &x : input[r]) {
            // Cancellation and different magnitudes expose accidental FP16 adds.
            x = (float16_t)(((int)(rand_r(&seed) % 8193) - 4096) *
                            (r % 2 ? 0.0001220703125f : 0.125f));
        }
        srcs[r] = (const uint8_t*)input[r].data();
    }
    std::vector<float16_t> expected(capacity);
    for (size_t i = 0; i < capacity; ++i) {
        float a = (float)input[0][i] + (float)input[1][i];
        float b = (float)input[2][i] + (float)input[3][i];
        expected[i] = (float16_t)(a + b);
    }
    for (size_t threshold : kThresholds) {
        for (int rank = 0; rank < 4; ++rank) {
            for (size_t count : {7, 123, 16383, 16384, 40959, 40960, 65535, 65536,
                                 81920, 122880, 163840, 245760, 327680, 327681}) {
                std::vector<float16_t> dst(count + 1, (float16_t)2048);
                reduce_ptrs_to_dst((uint8_t*)dst.data(), srcs, 4, rank, offset, offset + count,
                                   0, 0, 0, 10, 16384, threshold);
                if (memcmp(dst.data(), expected.data() + offset, count * sizeof(float16_t)) ||
                    dst[count] != (float16_t)2048) {
                    fprintf(stderr, "TP4 SUM failed: threshold=%zu rank=%d count=%zu\n",
                            threshold, rank, count);
                    return false;
                }
            }
        }
    }
    puts("TP4 FP32 SUM bitwise OK: all ranks, both thresholds, nonzero offset and tail guard");
    return true;
}

// Measure only reduce_ptrs_to_dst, not DMA, rank arrival, ACL or model time.
// Each rank first-touches and refreshes its own ring slots before publication.
constexpr int kSamples = 138;
RankSync syncs[4] = {};
alignas(65536) float16_t ring[4][4][kCapacity];
uint64_t elapsed[4][kSamples];
pthread_barrier_t barrier;

void bench_rank(int rank) {
    cpu_set_t cpus;
    CPU_ZERO(&cpus);
    for (int cpu = 2; cpu <= 13; ++cpu) CPU_SET(rank * 16 + cpu, &cpus);
    if (sched_setaffinity(0, sizeof(cpus), &cpus)) {
        perror("Kunpeng-920 rank affinity");
        abort();
    }
    std::vector<float16_t> dst(kCapacity), input(kCapacity);
    for (size_t i = 0; i < kCapacity; ++i)
        input[i] = (float16_t)(((int)(i * 17 % 16381) - 8192) * (rank + 1) / 512.0f);
    uint64_t step = 0;
    for (int tokens : {8, 16, 24, 32, 48, 64}) {
        size_t count = tokens * 5120;
        // ABBA and a longer warm-up for T=8 to limit CPU frequency bias.
        // T>=16 selects 10 threads with either threshold, so report it once.
        for (int idx : {0, 1, 1, 0}) {
            const size_t threshold = kThresholds[idx];
            const int warmup = tokens == 8 ? 512 : 20;
            for (int it = -warmup; it < kSamples; ++it) {
                auto &slot = ring[++step % 4];
                const uint8_t *srcs[4];
                for (int r = 0; r < 4; ++r) srcs[r] = (const uint8_t*)slot[r];
                memcpy(slot[rank], input.data(), count * sizeof(float16_t));
                __atomic_store_n(&syncs[rank].arrive_seq, step, __ATOMIC_RELEASE);
                wait_arrive(syncs, 4, rank, step);
                auto start = mono_ns();
                reduce_ptrs_to_dst((uint8_t*)dst.data(), srcs, 4, rank, 0, count,
                                   0, 0, 0, 10, 16384, threshold);
                if (it >= 0) elapsed[rank][it] = mono_ns() - start;
            }
            pthread_barrier_wait(&barrier);
            if (rank == 0) {
                uint64_t slowest[kSamples] = {};
                for (auto &times : elapsed) {
                    for (int i = 0; i < kSamples; ++i)
                        slowest[i] = std::max(slowest[i], times[i]);
                }
                std::sort(slowest, slowest + kSamples);
                printf("T=%d OMP_MAX_ELEMS=%zu max-rank reduction p50=%.2fus p90=%.2fus\n",
                       tokens, threshold, slowest[kSamples/2] / 1000., slowest[kSamples*9/10] / 1000.);
            }
            pthread_barrier_wait(&barrier);
            if (tokens >= 16) break;
        }
    }
}
}  // namespace

int main(int argc, char **argv) {
    if (argc == 1) return check() ? 0 : 1;
    if (argc != 2 || strcmp(argv[1], "--bench-920")) {
        fprintf(stderr, "usage: %s [--bench-920]\n", argv[0]);
        return 2;
    }
    pthread_barrier_init(&barrier, nullptr, 4);
    std::thread ranks[4];
    for (int r = 0; r < 4; ++r) ranks[r] = std::thread(bench_rank, r);
    for (auto &t : ranks) t.join();
    pthread_barrier_destroy(&barrier);
}
