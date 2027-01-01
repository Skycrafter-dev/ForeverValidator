#include "validation/planning/search_event_capacity.h"
#include "simulation/backends/gpu_memory_budget.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <string>

using namespace forevervalidator::experimental;

int main() {
    std::size_t capacity = 0;
    const auto limit = kMaximumSearchInputEvents;
    bool okay = true;
    const auto check = [&](bool condition, const char *message) {
        if (!condition) std::cerr << message << '\n';
        okay &= condition;
    };
    using forevervalidator::simulation::GpuAllocationFitsBudget;
    constexpr std::uint64_t gib = 1024ull * 1024 * 1024;
    check(GpuAllocationFitsBudget(gib, 8 * gib, 8 * gib), "ordinary GPU allocation rejected");
    check(!GpuAllocationFitsBudget(gib, gib, 8 * gib), "low VRAM allocation accepted");
    check(!GpuAllocationFitsBudget(7 * gib, 8 * gib, 8 * gib), "GPU headroom consumed");
    check(!GpuAllocationFitsBudget(UINT64_MAX, UINT64_MAX, UINT64_MAX), "GPU byte arithmetic overflowed");
    check(!GpuAllocationFitsBudget(1, 0, 8 * gib), "missing GPU budget accepted");
    // (an 8 GB card of which others hold 6: the kernels' stacks take 1.1 GB of the 2 left, and the batch has to fit beside them)
    check(!GpuAllocationFitsBudget(gib / 4, 7 * gib / 8, 8 * gib) && GpuAllocationFitsBudget(gib / 4, 7 * gib / 8, 8 * gib, 2 * gib) &&
                  !GpuAllocationFitsBudget(gib / 2, 7 * gib / 8, 8 * gib, 2 * gib),
          "a card that others fill: a search leaves 512 MiB free, not all that there is");
    check(forevervalidator::simulation::GpuMemoryKeptFree(8 * gib, 3 * gib) == 3 * gib / 4 &&
                  forevervalidator::simulation::GpuMemoryKeptFree(8 * gib, 7 * gib) == forevervalidator::simulation::GpuMemoryKeptFree(8 * gib, UINT64_MAX),
          "a card that others leave alone: what a search leaves free has changed");
    // (1.5 and 1 GB free on that card: the stacks of an RTX 5060's kernels, 30 x 1,536 threads, and then a session of some ten to hundred MB)
    using forevervalidator::simulation::GpuStackBytes;
    using forevervalidator::simulation::GpuStacksLeaveRoom;
    constexpr std::uint64_t mib = 1024ull * 1024, threads = 30ull * 1536;
    check(GpuStackBytes(19408, threads) / mib == 852 && GpuStackBytes(28176, threads) / mib == 1238, "the stacks' memory is not what was measured (843 and 1,254 MiB)");
    check(GpuAllocationFitsBudget(100 * mib, 290 * mib, 8 * gib, 290 * mib) && GpuAllocationFitsBudget(50 * mib, 143 * mib, 8 * gib, 143 * mib) &&
                  !GpuAllocationFitsBudget(80 * mib, 143 * mib, 8 * gib, 143 * mib),
          "a search waits for the memory that its own kernels' stacks take");
    check(GpuStacksLeaveRoom(28176, 0, 18496, threads, 1344 * mib) && !GpuStacksLeaveRoom(28176, 0, 18496, threads, 1280 * mib) &&
                  GpuStacksLeaveRoom(28176, 28176, 18496, threads, 0) && !GpuStacksLeaveRoom(28176, 19408, 18496, threads, 400 * mib) &&
                  // (1,008 MiB free less the process's own 90: the plain core runs, the one that measures finishes does not)
                  GpuStacksLeaveRoom(19408, 0, 18496, threads, 918 * mib) && !GpuStacksLeaveRoom(21560, 0, 18496, threads, 918 * mib),
          "the kernel with the large stack runs where it leaves too little memory, or not where there is enough");
#if !defined(_WIN32)   // (Linux only: Windows has no such files, and refuses their names)
    {
        // the card's own count (amdgpu's sysfs files, by PCI bus id)
        using forevervalidator::simulation::CardFreeMemoryBytes;
        const auto devices = std::filesystem::temp_directory_path() /
                ("fv-card-memory-" + std::to_string(std::random_device{}()));
        std::filesystem::create_directories(devices / "0000:03:00.0");
        std::ofstream(devices / "0000:03:00.0/mem_info_vram_total") << 16 * gib << '\n';
        std::ofstream(devices / "0000:03:00.0/mem_info_vram_used") << 6 * gib << '\n';
        check(CardFreeMemoryBytes("0000:03:00.0", devices.string()) == 10 * gib,
              "the card's free memory was misread");
        std::filesystem::create_directories(devices / "0000:0a:00.0");
        std::ofstream(devices / "0000:0a:00.0/mem_info_vram_total") << 8 * gib << '\n';
        std::ofstream(devices / "0000:0a:00.0/mem_info_vram_used") << 3 * gib << '\n';
        check(CardFreeMemoryBytes("0000:0A:00.0", devices.string()) == 5 * gib,
              "a bus id in capitals missed the card's files");
        check(!CardFreeMemoryBytes("0000:04:00.0", devices.string()),
              "a card without the driver's count had one");
        std::filesystem::remove_all(devices);
    }
#endif
    const std::vector<PhysicsSandboxCudaModifier> noGrowth{
        PhysicsSandboxCudaRandomSteeringModifier{}, PhysicsSandboxCudaInputDeletionModifier{}};
    for (const auto baseline : {limit - 1, limit, limit + 1, std::numeric_limits<std::size_t>::max()}) {
        check(search_limits::MaximumEventCapacity(baseline, noGrowth, 10, &capacity) ==
                      (baseline <= limit), "baseline capacity boundary failed");
    }
    capacity = limit + 1;
    check(!search_limits::AddEventCapacity(0, &capacity), "oversized capacity subtraction underflowed");
    capacity = limit;
    check(search_limits::AddEventCapacity(0, &capacity) &&
          !search_limits::AddEventCapacity(1, &capacity), "growth boundary failed");
    check(!search_limits::MaximumEventCapacity(0, {}, 0, &capacity), "zero tick was accepted");
    PhysicsSandboxCudaInputInsertionModifier insertion;
    insertion.steering.enabled = true;
    insertion.steering.maximumCount = 1;
    check(search_limits::MaximumEventCapacity(limit - 2, {insertion}, 10, &capacity) &&
                  capacity == limit, "exact-limit insertion failed");
    check(!search_limits::MaximumEventCapacity(limit - 1, {insertion}, 10, &capacity),
          "insertion above limit passed");
    insertion.steering.maximumCount = 0x80000000u;
    insertion.accelerate.enabled = true;
    insertion.accelerate.maximumCount = 0x80000000u;
    check(!search_limits::MaximumEventCapacity(0, {insertion}, 10, &capacity),
          "insertion operation sum overflowed at 32 bits");
    PhysicsSandboxCudaSmoothSteeringModifier smooth;
    smooth.radiusMs = std::numeric_limits<std::int64_t>::max();
    smooth.deformationCount = 1;
    check(!search_limits::MaximumEventCapacity(0, {smooth}, 1, &capacity),
          "smooth radius overflowed at 64 bits");
    smooth.radiusMs = 10;
    smooth.deformationCount = 1;
    insertion.steering.maximumCount = 1;
    insertion.accelerate.enabled = false;
    check(search_limits::MaximumEventCapacity(limit - 8, {smooth, insertion, insertion}, 10, &capacity) &&
                  capacity == limit, "multiple pass capacities were not accumulated");
    check(!search_limits::MaximumEventCapacity(limit - 7, {smooth, insertion, insertion}, 10, &capacity),
          "multiple pass capacity exceeded the limit");
    return okay ? 0 : 1;
}
