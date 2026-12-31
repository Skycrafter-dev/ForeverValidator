// Ticks run many at a time, on the optimized CPU engine: the same state as the
// Reference engine's after as many ticks one by one, bit for bit.
//
//   many_ticks_tests [--packs DIR] REPLAY...
//
// Without --packs the packs are in FOREVERVALIDATOR_TEST_PACKS; if that is not
// set either, the test is skipped (exit 77).
//
// Such ticks keep some of the car's state to themselves until a call ends. So
// two sandboxes of a race take turns with calls of all lengths, and go back to
// states that either of them left, or become a copy of the other.
#include <forevervalidator/experimental/physics_sandbox.h>
#include <forevervalidator/native.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "simulation/runtime/replay_simulation_session.h"
#include "validation/api/physics_sandbox_runtime_test_access.h"

namespace {

using namespace forevervalidator;
using namespace forevervalidator::experimental;
using Access = runtime_test::PhysicsSandboxRuntimeTestAccess;

constexpr std::uint32_t MostTicks = 3000u;
constexpr std::uint32_t Calls = 120u;

bool Fail(const std::string &problem) {
    std::cerr << "long calls: " << problem << '\n';
    return false;
}

std::optional<PhysicsSandbox> Load(const std::string &packs,
                                   const std::string &path,
                                   SimulationBackend backend) {
    const auto bytes = ReadNativeReplayFile(path, ReplayIdentity{path});
    auto source = OpenInstalledPackDirectory(packs);
    if (!bytes || !source) {
        Fail("cannot read " + path + " or the packs");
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
    return sandbox;
}

std::uint64_t Hash(const PhysicsSandboxState &state) {
    const auto clone = Access::RuntimeClone(state);
    return clone != nullptr ? ReplaySimulationInstanceSemanticHash(*clone)
                            : 0u;
}

std::optional<std::uint64_t> Hash(const PhysicsSandbox &sandbox) {
    const auto state = sandbox.CaptureState();
    if (!state) return std::nullopt;
    return Hash(state.Value());
}

// The same numbers with every compiler.
struct Numbers {
    std::uint64_t state = 1u;

    std::uint32_t Below(std::uint32_t limit) {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<std::uint32_t>((state >> 33u) % limit);
    }
};

bool SameInLongCalls(const std::string &packs, const std::string &path) {
    auto reference = Load(packs, path, SimulationBackend::Reference);
    std::vector<PhysicsSandbox> races;
    for (int number = 0; number < 2; ++number) {
        auto race = Load(packs, path, SimulationBackend::OptimizedCpu);
        if (!race) return false;
        races.push_back(std::move(*race));
    }
    if (!reference) return false;

    std::vector<std::uint64_t> expected;
    for (std::uint32_t tick = 0u; tick <= MostTicks; ++tick) {
        if (tick != 0u && !reference->AdvanceTicks(1u)) break;
        const auto hash = Hash(*reference);
        if (!hash) return Fail("no state");
        expected.push_back(*hash);
    }
    const std::uint64_t end = expected.size() - 1u;

    std::vector<PhysicsSandboxState> left;
    Numbers numbers;
    const auto isRight = [&](const PhysicsSandbox &race) {
        const auto state = race.CaptureState();
        if (!state) return Fail(state.Error().diagnostic);
        const std::uint64_t tick = state.Value().View().tick;
        if (Hash(state.Value()) != expected[tick]) {
            return Fail(path + ": the engines differ at tick " +
                        std::to_string(tick));
        }
        if (left.size() < 8u) {
            left.push_back(state.Value());
        } else {
            left[numbers.Below(8u)] = state.Value();
        }
        return true;
    };
    if (!isRight(races[0])) return false;
    for (std::uint32_t call = 0u; call < Calls; ++call) {
        const std::size_t number = numbers.Below(2u);
        PhysicsSandbox &race = races[number];
        if (numbers.Below(16u) == 0u) {
            auto copy = ClonePhysicsSandbox(race);
            if (!copy) return Fail(copy.Error().diagnostic);
            races[1u - number] = std::move(copy).Value();
        }
        const auto now = race.ReadState();
        if (!now) return Fail(now.Error().diagnostic);
        const std::uint64_t rest = end - now.Value().tick;
        if (rest == 0u || numbers.Below(4u) == 0u) {
            const auto restored = race.RestoreState(
                    left[numbers.Below(static_cast<std::uint32_t>(
                            left.size()))]);
            if (!restored) return Fail(restored.Error().diagnostic);
            continue;
        }
        constexpr std::uint32_t Lengths[] = {3u, 12u, 100u, 1500u};
        const std::uint64_t length = std::min<std::uint64_t>(
                rest, 1u + numbers.Below(Lengths[numbers.Below(4u)]));
        const auto done =
                race.AdvanceTicks(static_cast<std::uint32_t>(length));
        if (!done) return Fail(done.Error().diagnostic);
        if (!isRight(race)) return false;
    }
    return true;
}

}  // namespace

int main(int argc, char **argv) {
    std::vector<std::string> replays(argv + 1, argv + argc);
    const char *packs = std::getenv("FOREVERVALIDATOR_TEST_PACKS");
    if (replays.size() > 1u && replays[0] == "--packs") {
        packs = argv[2];
        replays.erase(replays.begin(), replays.begin() + 2);
    }
    if (replays.empty()) return 2;
    if (packs == nullptr || *packs == '\0') {
        std::cerr << "FOREVERVALIDATOR_TEST_PACKS is not set\n";
        return 77;
    }
    int result = 0;
    for (const std::string &replay : replays) {
        if (!SameInLongCalls(packs, replay)) result = 1;
    }
    if (result == 0) {
        std::cout << replays.size() << " replays, 0 differences\n";
    }
    return result;
}
