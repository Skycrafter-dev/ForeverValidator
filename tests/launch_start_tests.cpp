// How long a launch lasts that has more blocks than the card runs at once (launch_start.h): a card with so many places, whose blocks drive ticks
// until their time is up.
#include "simulation/backends/launch_start.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <queue>
#include <vector>

using forevervalidator::simulation::LaunchBegan;
using forevervalidator::simulation::LaunchMark;

namespace {
// The milliseconds of a launch, and the ticks that its blocks drove. shared: they all go by the first one's beginning.
std::pair<double, std::uint64_t> Launch(std::uint32_t blocks, std::uint32_t places, std::uint64_t clock, std::uint64_t unitsPerMillisecond, bool shared) {
    const std::uint64_t slice = 30u * unitsPerMillisecond, tick = unitsPerMillisecond / 2u;
    std::priority_queue<std::uint64_t, std::vector<std::uint64_t>, std::greater<std::uint64_t>> free;
    for (std::uint32_t place = 0u; place < places; ++place) free.push(clock + place % 7u);
    std::uint32_t word = 0u;
    std::uint64_t end = clock, ticks = 0u;
    for (std::uint32_t block = 0u; block < blocks; ++block) {
        std::uint64_t now = free.top();
        free.pop();
        std::uint64_t began = now;
        if (shared) {
            began = LaunchBegan(now, word);
            if (word == 0u) word = LaunchMark(now);
        }
        do { now += tick; ++ticks; } while (now - began < slice);
        free.push(now);
        end = std::max(end, now);
    }
    return {static_cast<double>(end - clock) / static_cast<double>(unitsPerMillisecond), ticks};
}
}  // namespace

int main() {
    int failures = 0;
    const auto expect = [&](bool is, const char *what) { if (!is) { std::printf("FAILED: %s\n", what); ++failures; } };
    // (NVIDIA's clock counts nanoseconds, AMD's 100 MHz; the lower half of either turns over while a launch runs)
    for (const std::uint64_t units : {std::uint64_t{1000000u}, std::uint64_t{100000u}}) {
        for (const std::uint64_t clock : {std::uint64_t{5u}, std::uint64_t{1u} << 40u, (std::uint64_t{7u} << 32u) - 10u * units, (std::uint64_t{7u} << 32u) - 1u, std::uint64_t{7u} << 32u}) {
            const auto own = Launch(384u, 192u, clock, units, false), shared = Launch(384u, 192u, clock, units, true);
            expect(own.first > 59.0, "the card that this is made after: two rounds of blocks, twice the time");
            expect(shared.first < 32.0, "a launch with two rounds of blocks lasts longer than its slice");
            expect(shared.second >= 192u * 60u, "the blocks of the first round lost time");
            expect(Launch(192u, 192u, clock, units, true) == Launch(192u, 192u, clock, units, false), "a launch with room for all of its blocks has changed");
        }
    }
    expect(LaunchBegan(1000u, 0u) == 1000u && LaunchBegan(1000u, LaunchMark(1004u)) == 1000u && LaunchBegan(1000u, LaunchMark(500u)) == 500u, "when a launch began");
    std::printf(failures == 0 ? "launch start: all as expected\n" : "launch start: %d failed\n", failures);
    return failures == 0 ? 0 : 1;
}
