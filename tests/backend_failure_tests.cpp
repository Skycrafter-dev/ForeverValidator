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

}  // namespace

int main() {
    const bool threads = Threads();
    const bool capacity = Capacity();
    return threads && capacity ? 0 : 1;
}
