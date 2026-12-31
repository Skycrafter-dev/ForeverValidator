// What the tests of searches in one process share: a replay's race with the
// inputs its driver gave, on any engine.
#pragma once

#include <forevervalidator/experimental/physics_sandbox.h>
#include <forevervalidator/native.h>
#include <forevervalidator/validation.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace search_replay {

using namespace forevervalidator;
using namespace forevervalidator::experimental;

template <class Result>
inline auto Require(Result result) {
    if (!result) throw std::runtime_error(result.Error().diagnostic);
    return std::move(result).Value();
}

inline std::string ReadFile(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file),
            std::istreambuf_iterator<char>()};
}

inline PhysicsSandbox Load(const std::string &packs, const std::string &bytes,
                    const char *replay, std::uint32_t untilMs,
                    SimulationBackend backend,
                    PhysicsSandboxTimelineMode timeline) {
    PhysicsSandboxOptions options;
    options.backend = backend;
    options.timelineMode = timeline;
    if (timeline == PhysicsSandboxTimelineMode::Canonical) {
        options.simulationHorizonMs = untilMs;
    }
    auto box = Require(CreatePhysicsSandbox(
            Require(OpenInstalledPackDirectory(packs)), options));
    ReplayIdentity identity;
    identity.name = replay;
    static_cast<void>(Require(box.LoadReplay(
            {reinterpret_cast<const std::byte *>(bytes.data()), bytes.size()},
            identity)));
    return box;
}

// The race's own inputs, then what the replay's driver did.
inline std::vector<PhysicsSandboxInputEvent> Inputs(const std::string &packs,
                                             const std::string &bytes,
                                             const char *replay,
                                             std::uint32_t untilMs,
                                             const PhysicsSandbox &box) {
    auto inputs = Require(box.ReadInputs());
    const auto recorded = Load(packs, bytes, replay, untilMs,
                               SimulationBackend::OptimizedCpu,
                               PhysicsSandboxTimelineMode::RecordedReplay);
    for (auto input : Require(recorded.ReadInputs())) {
        if (input.action == PhysicsSandboxInputAction::RaceRunning ||
            input.timeMs >= static_cast<std::int64_t>(untilMs) ||
            (input.timeMs < 0 &&
             (input.action == PhysicsSandboxInputAction::Horn ||
              input.action == PhysicsSandboxInputAction::TMUnlimiterKey1 ||
              input.action == PhysicsSandboxInputAction::TMUnlimiterKey2))) {
            continue;
        }
        input.timeMs = std::max(input.timeMs, 0);
        inputs.push_back(input);
    }
    return inputs;
}

}  // namespace search_replay
