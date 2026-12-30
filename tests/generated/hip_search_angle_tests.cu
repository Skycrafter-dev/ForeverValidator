// Generated from tests/cuda_search_angle_tests.cu by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// The searches' atan2 and asin have the same bits on the card as on the
// processor: 8 kinds of arguments, 2^24 of each (or as many as argument 1 says).
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#include <hip/hip_runtime.h>

#include "search_angle_cases.h"

namespace {

constexpr std::uint32_t Threads = 1u << 16u;

__global__ void SumMarks(unsigned kind, std::uint64_t from, std::uint32_t each, std::uint64_t *sums) {
    const std::uint32_t own = blockIdx.x * blockDim.x + threadIdx.x;
    std::uint64_t sum = 0u;
    for (std::uint32_t turn = 0u; turn < each; ++turn)
        sum += search_angle_cases::MarkOf(kind, from + static_cast<std::uint64_t>(turn) * Threads + own);
    sums[own] = sum;
}

bool Failed(hipError_t error) {
    if (error == hipSuccess) return false;
    std::printf("%s\n", hipGetErrorString(error));
    return true;
}

}  // namespace

int main(int argc, char **argv) {
    int cards = 0;
    if (hipGetDeviceCount(&cards) != hipSuccess || cards == 0) {
        std::puts("no card");
        return 77;
    }
    const std::uint64_t count = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1u << 24u;
    constexpr std::uint32_t Each = 16u;
    constexpr std::uint64_t Launch = static_cast<std::uint64_t>(Threads) * Each;
    const std::uint64_t launches = (count + Launch - 1u) / Launch;
    std::uint64_t *onCard = nullptr;
    if (Failed(hipMalloc(&onCard, Threads * sizeof(std::uint64_t)))) return 1;
    std::vector<std::uint64_t> sums(Threads);
    int failures = 0;
    for (unsigned kind = 0u; kind < search_angle_cases::Kinds; ++kind) {
        std::uint64_t card = 0u;
        for (std::uint64_t launch = 0u; launch < launches; ++launch) {
            SumMarks<<<Threads / 128u, 128u>>>(kind, launch * Launch, Each, onCard);
            if (Failed(hipMemcpy(sums.data(), onCard, Threads * sizeof(std::uint64_t), hipMemcpyDeviceToHost))) return 1;
            for (const std::uint64_t sum : sums) card += sum;
        }
        const unsigned workers = std::thread::hardware_concurrency() > 1u ? std::thread::hardware_concurrency() : 1u;
        std::vector<std::uint64_t> parts(workers);
        std::vector<std::thread> threads;
        for (unsigned worker = 0u; worker < workers; ++worker) {
            threads.emplace_back([&, worker] {
                std::uint64_t sum = 0u;
                for (std::uint64_t index = worker; index < launches * Launch; index += workers)
                    sum += search_angle_cases::MarkOf(kind, index);
                parts[worker] = sum;
            });
        }
        for (std::thread &thread : threads) thread.join();
        std::uint64_t processor = 0u;
        for (const std::uint64_t part : parts) processor += part;
        std::printf("kind %u: %llu arguments, %s\n", kind, static_cast<unsigned long long>(launches * Launch),
                    card == processor ? "same" : "DIFFERENT");
        failures += card != processor ? 1 : 0;
    }
    hipFree(onCard);
    return failures == 0 ? 0 : 1;
}
