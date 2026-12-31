// What the GPU hosts keep right when the system refuses them something (a
// thread that does not start), and the scratch sizes AMD's cards run with.
#include "simulation/backends/run_on_threads.h"
#include "simulation/backends/hip/hip_scratch_size.h"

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

// The scratch of a kernel's thread on AMD: sizes measured on an RX 9070 XT.
bool ScratchSizes() {
    using forevervalidator::simulation::hip_scratch::ScratchSizeSafe;
    bool okay = true;
    for (const std::size_t slow : {15740u, 15868u, 15996u, 16124u}) {
        okay &= Check(!ScratchSizeSafe(slow), "a size measured slow was taken as safe");
    }
    for (const std::size_t fast : {15660u, 15756u, 15772u, 15788u, 15804u, 15820u, 15884u, 15932u, 16012u}) {
        okay &= Check(ScratchSizeSafe(fast), "a size measured fast was refused");
    }
    okay &= Check(!ScratchSizeSafe(0u), "an unknown size was taken as safe");
    return okay;
}

}  // namespace

int main() {
    const bool threads = Threads();
    const bool scratch = ScratchSizes();
    return threads && scratch ? 0 : 1;
}
