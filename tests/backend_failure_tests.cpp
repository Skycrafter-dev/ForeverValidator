// What the GPU hosts keep right when the system refuses them something: a
// thread that does not start, a buffer the card has no memory for.
#include "simulation/backends/run_on_threads.h"
#include "twin/gpu/tw_gpu_capacity.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <system_error>
#include <vector>

namespace {

bool Check(bool condition, const char *message) {
    if (!condition) std::fprintf(stderr, "%s\n", message);
    return condition;
}

// Starts two threads, then the system has none left.
struct ScarceThread {
    static inline int left = 0;
    std::thread thread;
    template<typename Work>
    ScarceThread(const Work &work, std::size_t part) {
        if (left-- <= 0) {
            throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
        }
        thread = std::thread(work, part);
    }
    ScarceThread(ScarceThread &&) = default;
    void join() { thread.join(); }
};

template<typename Thread>
bool EveryPartOnce(std::size_t parts) {
    std::vector<std::atomic<int>> ran(parts);
    forevervalidator::simulation::RunOnThreads<Thread>(parts, [&](std::size_t part) { ++ran[part]; });
    for (const auto &count : ran) {
        if (count != 1) return false;
    }
    return true;
}

bool Threads() {
    bool okay = Check(EveryPartOnce<std::thread>(0u) && EveryPartOnce<std::thread>(1u) &&
                              EveryPartOnce<std::thread>(8u),
                      "a part did not run once");
    ScarceThread::left = 2;
    okay &= Check(EveryPartOnce<ScarceThread>(8u), "parts whose threads did not start were lost");
    std::atomic<int> ran{0};
    bool thrown = false;
    try {
        forevervalidator::simulation::RunOnThreads(4u, [&](std::size_t part) {
            ++ran;
            if (part != 3u) throw std::runtime_error("part");
        });
    } catch (const std::runtime_error &) {
        thrown = true;
    }
    return okay & Check(thrown && ran == 4, "a part's exception did not come back after all parts");
}

// A pool that grew into a card without memory, asked again for fewer jobs.
bool Capacity() {
    struct Pool {
        std::uint32_t capacity = 0u;
        std::uint32_t rows = 0u;   // the buffer: 0 when it is gone
        bool Reserve(std::uint32_t jobs, std::uint32_t memory) {
            if (jobs <= capacity) return true;
            return tw::gpu::GrowCapacity(capacity, jobs, [&] {
                rows = 0u;   // (an allocation frees the old buffer first)
                if (jobs > memory) return false;
                rows = jobs;
                return true;
            });
        }
    } pool;
    bool okay = Check(pool.Reserve(1u, 100u) && pool.rows == 1u, "the first allocation");
    okay &= Check(!pool.Reserve(200u, 100u), "an allocation without memory succeeded");
    okay &= Check(pool.Reserve(1u, 100u) && pool.rows == 1u, "a size held before was taken as still there");
    okay &= Check(!pool.Reserve(200u, 100u) && pool.Reserve(97u, 100u) && pool.rows == 97u,
                  "a smaller size after a refusal was not allocated");
    return okay;
}

// The scratch of a lanes kernel's thread on AMD: sizes measured on an RX 9070 XT, entries of the release targets, and one
// of two entries a shift apart always safe.
bool ScratchSizes() {
    using tw::gpu::SafeScratchEntry;
    using tw::gpu::ScratchSizeSafe;
    bool okay = true;
    for (const std::size_t slow : {15740u, 15868u, 15996u, 16124u}) {
        okay &= Check(!ScratchSizeSafe(slow), "a size measured slow was taken as safe");
    }
    for (const std::size_t fast : {15660u, 15756u, 15772u, 15788u, 15804u, 15820u, 15884u, 15932u, 16012u}) {
        okay &= Check(ScratchSizeSafe(fast), "a size measured fast was refused");
    }
    okay &= Check(!ScratchSizeSafe(0u), "an unknown size was taken as safe");
    okay &= Check(SafeScratchEntry({15740u, 15788u}) == 1, "gfx12: the shifted entry");
    okay &= Check(SafeScratchEntry({16896u, 16944u}) == 1, "gfx10-3, gfx11: the shifted entry");
    okay &= Check(SafeScratchEntry({15952u, 16000u}) == 0, "gfx1100, gfx1101: the plain entry");
    okay &= Check(SafeScratchEntry({17816u, 17864u}) == 0, "gfx10-1: the plain entry");
    okay &= Check(SafeScratchEntry({15740u, 15868u}) == -1 && SafeScratchEntry({0u, 0u}) == -1, "two unsafe entries: none");
    okay &= Check(SafeScratchEntry({21376u, 21504u, 21568u}) == 2, "gfx1100, gfx1101 on Windows, scripts: the entry with two shifts");
    okay &= Check(tw::gpu::kScratchShift % 64u == 0u, "a kernel whose size is rounded to 64 bytes can have two equal entries");
    // (what the shift really adds: itself and up to a few 16-byte steps of the stack's layout)
    for (std::size_t size = 4u; size <= 65536u; size += 4u) {
        for (std::size_t added = tw::gpu::kScratchShift; added <= 96u; added += 4u) {
            if (SafeScratchEntry({size, size + added}) < 0) return Check(false, "neither entry is safe");
        }
    }
    return okay;
}

}  // namespace

int main() {
    const bool threads = Threads();
    const bool capacity = Capacity();
    const bool scratch = ScratchSizes();
    return threads && capacity && scratch ? 0 : 1;
}
