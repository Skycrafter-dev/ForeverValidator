// Copies of a sandbox on a map with large meshes: they use the original's
// triangle grids (several hundred MB there) instead of building their own, and
// copies that drive in several threads at once get the original's states.
// Before that, without packs: threads that query one search tree at once (the
// grids' way for meshes of an unusual build, which no replay here has) find what
// a look at every box finds.
//
//   sandbox_copies_tests FOLDER   the replays' folder, packs from
//                                 FOREVERVALIDATOR_TEST_PACKS (not set:
//                                 skipped, exit 77)
#include <forevervalidator/experimental/physics_sandbox.h>
#include <forevervalidator/native.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <new>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "simulation/backends/optimized_cpu/optimized_cpu_static_bounds_overlap.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_static_bvh.h"
#include "simulation/runtime/replay_simulation_session.h"
#include "validation/api/physics_sandbox_twin_test_access.h"

namespace {

// All that was asked for with new, whether it was freed again or not.
std::atomic<std::uint64_t> allocatedBytes{0u};

}  // namespace

void *operator new(std::size_t size) {
    allocatedBytes.fetch_add(size, std::memory_order_relaxed);
    if (void *memory = std::malloc(size != 0u ? size : 1u)) return memory;
    throw std::bad_alloc();
}
void operator delete(void *memory) noexcept { std::free(memory); }
void operator delete(void *memory, std::size_t) noexcept { std::free(memory); }

namespace {

using namespace forevervalidator;
using namespace forevervalidator::experimental;
using Access = twin_test::PhysicsSandboxTwinTestAccess;

constexpr const char *ReplayFileName = "tmunlimiter-20-script-curve.Replay.Gbx";
constexpr std::uint32_t Ticks = 400u;
constexpr std::size_t Copies = 3u;
constexpr std::uint64_t MostBytesOfACopy = 200u * 1024u * 1024u;

bool Fail(const std::string &problem) {
    std::cerr << "copies of a sandbox: " << problem << '\n';
    return false;
}

GmBoxAligned RandomBox(std::mt19937 &random, float largest) {
    std::uniform_real_distribution<float> place(-500.0f, 500.0f);
    std::uniform_real_distribution<float> size(0.0f, largest);
    GmBoxAligned box{};
    box.center = {place(random), place(random), place(random)};
    box.halfExtents = {size(random), size(random), size(random)};
    return box;
}

bool ThreadsShareATree() {
    std::mt19937 random(1u);
    std::vector<OptimizedCpuStaticBvh::Entry> boxes;
    for (u32 index = 0u; index < 3000u; ++index) {
        boxes.push_back({index, RandomBox(random, 20.0f)});
    }
    OptimizedCpuStaticBvh tree;
    if (!tree.TryBuild(boxes, boxes.size())) return Fail("no search tree");

    std::atomic<std::uint32_t> wrong{0u};
    std::atomic<std::uint64_t> found{0u};
    std::vector<std::thread> threads;
    for (std::uint32_t seed = 2u; seed < 6u; ++seed) {
        threads.emplace_back([&, seed]() {
            std::mt19937 own(seed);
            OptimizedCpuStaticBvh::Scratch scratch;
            for (std::uint32_t query = 0u; query < 1000u; ++query) {
                const GmBoxAligned box = RandomBox(own, 60.0f);
                std::vector<u32> expected;
                for (const OptimizedCpuStaticBvh::Entry &entry : boxes) {
                    if (simulation::OptimizedCpuStaticBoundsOverlap(
                                box, entry.bounds)) {
                        expected.push_back(entry.sourceIndex);
                    }
                }
                OptimizedCpuStaticUniformGrid::CandidateSpan span;
                if (!tree.CandidateSpanFor(box, scratch, &span) ||
                    std::vector<u32>(span.data, span.data + span.size) !=
                            expected ||
                    tree.OverlapsAny(box, scratch) != !expected.empty()) {
                    ++wrong;
                }
                found += expected.size();
            }
        });
    }
    for (std::thread &thread : threads) thread.join();
    if (found == 0u) return Fail("no query meets a box");
    return wrong == 0u || Fail("a query of a shared tree finds other boxes");
}

// The state after every tick; shorter when one fails.
std::vector<std::uint64_t> Drive(PhysicsSandbox &sandbox) {
    std::vector<std::uint64_t> hashes;
    for (std::uint32_t tick = 0u; tick < Ticks; ++tick) {
        if (!sandbox.AdvanceTicks(1u)) break;
        const auto state = sandbox.CaptureState();
        if (!state) break;
        const auto clone = Access::RuntimeClone(state.Value());
        if (clone == nullptr) break;
        hashes.push_back(ReplaySimulationInstanceSemanticHash(*clone));
    }
    return hashes;
}

bool Run(const std::string &packs, const std::string &path) {
    const auto bytes = ReadNativeReplayFile(path, ReplayIdentity{path});
    auto source = OpenInstalledPackDirectory(packs);
    if (!bytes || !source) return Fail("cannot read the replay or the packs");
    PhysicsSandboxOptions options;
    options.backend = SimulationBackend::OptimizedCpu;
    auto created = CreatePhysicsSandbox(std::move(source).Value(), options);
    if (!created) return Fail(created.Error().diagnostic);
    std::optional<PhysicsSandbox> original = std::move(created).Value();
    const auto loaded = original->LoadReplay(
            {bytes.Value().data(), bytes.Value().size()}, ReplayIdentity{path});
    if (!loaded) return Fail(loaded.Error().diagnostic);

    std::vector<PhysicsSandbox> copies;
    for (std::size_t copy = 0u; copy < Copies; ++copy) {
        const std::uint64_t before = allocatedBytes.load();
        auto made = ClonePhysicsSandbox(*original);
        if (!made) return Fail(made.Error().diagnostic);
        const std::uint64_t used = allocatedBytes.load() - before;
        std::cout << "copy " << copy + 1u << ": " << used / 1048576u << " MB\n";
        if (used > MostBytesOfACopy) return Fail("a copy takes too much memory");
        copies.push_back(std::move(made).Value());
    }

    const std::vector<std::uint64_t> expected = Drive(*original);
    if (expected.size() != Ticks) return Fail("the original does not drive");
    original.reset();   // the copies do not need it

    std::vector<std::vector<std::uint64_t>> driven(Copies);
    std::vector<std::thread> threads;
    for (std::size_t copy = 0u; copy < Copies; ++copy) {
        threads.emplace_back([&, copy]() { driven[copy] = Drive(copies[copy]); });
    }
    for (std::thread &thread : threads) thread.join();
    for (const std::vector<std::uint64_t> &hashes : driven) {
        if (hashes != expected) return Fail("a copy's states differ from the original's");
    }
    return true;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    if (!ThreadsShareATree()) return 1;
    const char *packs = std::getenv("FOREVERVALIDATOR_TEST_PACKS");
    if (packs == nullptr || *packs == '\0') {
        std::cerr << "FOREVERVALIDATOR_TEST_PACKS is not set\n";
        return 77;
    }
    return Run(packs, std::string(argv[1]) + "/" + ReplayFileName) ? 0 : 1;
}
