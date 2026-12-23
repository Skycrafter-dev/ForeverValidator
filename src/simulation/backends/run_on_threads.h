#ifndef FOREVERVALIDATOR_SIMULATION_BACKENDS_RUN_ON_THREADS_H
#define FOREVERVALIDATOR_SIMULATION_BACKENDS_RUN_ON_THREADS_H

#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace forevervalidator::simulation {

// work(0) .. work(parts - 1), each on a thread of its own, part 0 on the
// calling one; returns when all have returned. A part whose thread the system
// does not start runs on the calling thread. The first exception of a part is
// thrown again here, after the join.
template<typename Thread = std::thread, typename Work>
void RunOnThreads(std::size_t parts, Work &&work) {
    std::mutex lock;
    std::exception_ptr error;
    const auto run = [&](std::size_t part) noexcept {
        try {
            work(part);
        } catch (...) {
            std::lock_guard<std::mutex> guard(lock);
            if (!error) error = std::current_exception();
        }
    };
    std::vector<Thread> threads;
    std::size_t next = 1u;
    try {
        if (parts > 1u) threads.reserve(parts - 1u);
        for (; next < parts; ++next) threads.emplace_back(run, next);
    } catch (...) {
        // (parts next .. run below)
    }
    if (parts != 0u) run(0u);
    for (; next < parts; ++next) run(next);
    for (Thread &thread : threads) thread.join();
    if (error) std::rethrow_exception(error);
}

}  // namespace forevervalidator::simulation

#endif
