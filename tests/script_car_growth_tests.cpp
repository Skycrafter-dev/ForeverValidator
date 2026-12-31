// A car that a map's script makes larger as it drives, along all axes alike or
// each by itself, on both CPU engines: the same state after every tick, bit for
// bit.
//
//   script_car_growth_tests FOLDER   the replays' folder, packs from
//                                    FOREVERVALIDATOR_TEST_PACKS (not set:
//                                    skipped, exit 77)
//
// No recording at hand has a script that makes the Stadium car larger, so this
// takes a Stadium map with scripts and writes the size where a script's call
// leaves it, into a state that the race goes on from.
#include <forevervalidator/experimental/physics_sandbox.h>
#include <forevervalidator/native.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <iterator>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "engine/game/race_script_frame.h"
#include "simulation/runtime/replay_simulation_session.h"
#include "validation/api/physics_sandbox_runtime_test_access.h"

namespace {

using namespace forevervalidator;
using namespace forevervalidator::experimental;
using Access = runtime_test::PhysicsSandboxRuntimeTestAccess;

constexpr const char *ReplayFileName =
        "tmunlimiter-20-block-groups.Replay.Gbx";
// The car gets a new size each GrowTicks, from 1 on.
constexpr std::uint32_t GrowTicks = 50u;
constexpr std::uint32_t Sizes = 20u;
constexpr float Growth = 0.05f;
// Then these, that differ along the car's x, y and z.
constexpr Vector3 UnevenSizes[] = {
        {2.0f, 1.0f, 1.0f}, {1.0f, 1.5f, 1.0f}, {1.0f, 1.0f, 2.5f},
        {0.5f, 1.25f, 3.0f}, {1.0f, 1.0f, 1.0f}};

bool Same(const Vector3 &left, const Vector3 &right) {
    return left.x == right.x && left.y == right.y && left.z == right.z;
}

bool Fail(const std::string &problem) {
    std::cerr << "a car that grows: " << problem << '\n';
    return false;
}

std::optional<PhysicsSandbox> Load(const std::string &packs,
                                   const std::string &path,
                                   SimulationBackend backend) {
    const auto bytes = ReadNativeReplayFile(path, ReplayIdentity{path});
    auto source = OpenInstalledPackDirectory(packs);
    if (!bytes || !source) {
        Fail("cannot read the replay or the packs");
        return std::nullopt;
    }
    PhysicsSandboxOptions options;
    options.backend = backend;
    auto created = CreatePhysicsSandbox(std::move(source).Value(), options);
    if (!created) {
        Fail(created.Error().diagnostic);
        return std::nullopt;
    }
    PhysicsSandbox sandbox = std::move(created).Value();
    const auto loaded = sandbox.LoadReplay(
            {bytes.Value().data(), bytes.Value().size()},
            ReplayIdentity{path});
    if (!loaded) {
        Fail(loaded.Error().diagnostic);
        return std::nullopt;
    }
    const ReplaySimulationDefinition *definition = Access::Definition(sandbox);
    if (definition == nullptr || definition->raceClips.scripts == nullptr ||
        !definition->optimizedCpuStadiumSpecializationsEnabled) {
        Fail("not a Stadium map with scripts");
        return std::nullopt;
    }
    // As on a map whose scripts have the call.
    const_cast<ReplaySimulationDefinition *>(definition)
            ->raceClips.changesScale = true;
    return sandbox;
}

bool Resize(PhysicsSandbox &sandbox, const Vector3 &size) {
    auto captured = sandbox.CaptureState();
    if (!captured) return Fail(captured.Error().diagnostic);
    PhysicsSandboxState state = std::move(captured).Value();
    const auto clone = Access::RuntimeClone(state);
    if (clone == nullptr) return Fail("no state");
    ReplaySimulationInstanceClone changed = *clone;
    std::vector<std::uint32_t> &memory = changed.runtime.vehicle.scripts.memory;
    const std::size_t place =
            (Access::Definition(sandbox)->raceClips.scripts->facts.hostMemory -
             scripts::MemoryBase + scripts::host_memory::CarScale) / 4u;
    if (place + 3u > memory.size()) return Fail("no place for the size");
    const float sizes[] = {size.x, size.y, size.z};
    std::memcpy(memory.data() + place, sizes, sizeof(sizes));
    if (!Access::ReplaceRuntimeClone(state, changed)) {
        return Fail("the state cannot be changed");
    }
    const auto restored = sandbox.RestoreState(state);
    return restored || Fail(restored.Error().diagnostic);
}

std::optional<std::uint64_t> Hash(const PhysicsSandbox &sandbox) {
    const auto state = sandbox.CaptureState();
    if (!state) return std::nullopt;
    const auto clone = Access::RuntimeClone(state.Value());
    if (clone == nullptr) return std::nullopt;
    return ReplaySimulationInstanceSemanticHash(*clone);
}

// States with cars of different sizes, kept and gone back to in any order, with
// all ticks after them in one call.
bool SameAfterRestores(PhysicsSandbox &reference, PhysicsSandbox &optimized) {
    constexpr Vector3 KeptSizes[] = {{1.0f, 1.0f, 1.0f}, {2.0f, 2.0f, 2.0f},
                                     {1.3f, 1.6f, 1.1f}, {1.7f, 1.2f, 1.9f}};
    constexpr std::size_t Order[] = {0u, 1u, 0u, 3u, 2u, 1u, 3u, 0u, 2u, 2u, 1u};
    std::vector<PhysicsSandboxState> expectedStates;
    std::vector<PhysicsSandboxState> states;
    for (const Vector3 &size : KeptSizes) {
        if (!Resize(reference, size) || !Resize(optimized, size)) return false;
        auto expected = reference.CaptureState();
        auto got = optimized.CaptureState();
        if (!expected || !got) return Fail("no state");
        expectedStates.push_back(std::move(expected).Value());
        states.push_back(std::move(got).Value());
    }
    std::uint32_t number = 0u;
    for (const std::size_t kept : Order) {
        const std::uint32_t ticks = 1u + 23u * (number++ % 4u);
        if (!reference.RestoreState(expectedStates[kept]) ||
            !optimized.RestoreState(states[kept]) ||
            !reference.AdvanceTicks(ticks) || !optimized.AdvanceTicks(ticks)) {
            return Fail("cannot go on from a kept state");
        }
        const auto expectedHash = Hash(reference);
        const auto hash = Hash(optimized);
        if (!expectedHash || !hash) return Fail("no state");
        if (*expectedHash != *hash) {
            return Fail("the engines differ " + std::to_string(ticks) +
                        " ticks after a kept state with size " +
                        std::to_string(KeptSizes[kept].x));
        }
    }
    return true;
}

bool SameOnBothEngines(const std::string &packs, const std::string &path) {
    auto reference = Load(packs, path, SimulationBackend::Reference);
    auto optimized = Load(packs, path, SimulationBackend::OptimizedCpu);
    if (!reference || !optimized) return false;

    for (std::uint32_t number = 0u; number <= Sizes + std::size(UnevenSizes);
         ++number) {
        const float even = 1.0f + Growth * static_cast<float>(number);
        const Vector3 size = number <= Sizes
                ? Vector3{even, even, even}
                : UnevenSizes[number - Sizes - 1u];
        if (number != 0u &&
            (!Resize(*reference, size) || !Resize(*optimized, size))) {
            return false;
        }
        for (std::uint32_t tick = 1u; tick <= GrowTicks; ++tick) {
            const auto expected = reference->AdvanceTicks(1u);
            const auto got = optimized->AdvanceTicks(1u);
            if (!expected) return Fail(expected.Error().diagnostic);
            if (!got) return Fail(got.Error().diagnostic);
            if (!Same(expected.Value().carScale, size) ||
                !Same(got.Value().carScale, size)) {
                return Fail("it does not have the size it was given");
            }
            const auto expectedHash = Hash(*reference);
            const auto hash = Hash(*optimized);
            if (!expectedHash || !hash) return Fail("no state");
            if (*expectedHash != *hash) {
                return Fail("the engines differ " + std::to_string(tick) +
                            " ticks after the car got size " +
                            std::to_string(size.x) + ' ' +
                            std::to_string(size.y) + ' ' +
                            std::to_string(size.z));
            }
        }
    }
    return SameAfterRestores(*reference, *optimized);
}

}  // namespace

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    const char *packs = std::getenv("FOREVERVALIDATOR_TEST_PACKS");
    if (packs == nullptr || *packs == '\0') {
        std::cerr << "FOREVERVALIDATOR_TEST_PACKS is not set\n";
        return 77;
    }
    return SameOnBothEngines(packs, std::string(argv[1]) + "/" + ReplayFileName)
            ? 0
            : 1;
}
