#include "validation/evaluation/replay_invalid_cause.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include "engine/game/game_random_sequence.h"
#include "format/replay/replay_file.h"
#include "simulation/control/replay_control_plan.h"
#include "simulation/runtime/replay_deterministic_execution.h"
#include "simulation/runtime/replay_simulation_definition.h"
#include "simulation/runtime/replay_simulation_session.h"
#include "validation/evaluation/replay_recorded_run.h"
#include "validation/evaluation/replay_validation_result.h"

namespace {

// So many positions in a row are the same to the last bit only when all of the
// car's state is.
constexpr std::size_t SamplesOfState = 10u;
// The run leaves the recording no later than this many positions after a jump,
// and a respawn no longer before one can be what moved the car.
constexpr std::size_t SamplesNear = 3u;
// No car drives this far from one recorded position to the next, compared with
// the way it makes before and after that.
constexpr float JumpMeters = 20.0f;
constexpr float JumpFactor = 3.0f;

float Way(const ReplayGhostTrajectory &path, std::size_t to) {
    const GmVec3 &from = path.PositionAt(to - 1u);
    const GmVec3 &position = path.PositionAt(to);
    return std::hypot(position.x - from.x, position.y - from.y,
                      position.z - from.z);
}

// The first position after a jump, looked for around `sample`.
std::optional<std::size_t> JumpNear(const ReplayGhostTrajectory &path,
                                    std::size_t sample) {
    const std::size_t first =
            std::max(sample, SamplesNear + 1u) - SamplesNear + 1u;
    for (std::size_t at = first;
         at <= sample + 1u && at + 1u < path.SampleCount(); ++at) {
        if (Way(path, at) >
            JumpMeters +
                    JumpFactor * std::max(Way(path, at - 1u), Way(path, at + 1u))) {
            return at;
        }
    }
    return std::nullopt;
}

bool RespawnsBetween(const ReplayFile &replay, std::size_t fromMs,
                     std::size_t toMs) {
    const auto &events = replay.InputTimeline().Events();
    return std::any_of(events.begin(), events.end(), [&](const auto &event) {
        return event.action == ReplayInputActionKind::Respawn &&
               event.timeMs >= fromMs && event.timeMs <= toMs;
    });
}

// The simulated positions, one for each tick, and which of them are compared
// with the recording.
struct SimulatedPath {
    std::vector<GmVec3> positions;
    std::vector<std::size_t> samples;
};

SimulatedPath Simulate(const ReplayFile &replay,
                       ReplayValidationMode validationMode,
                       const ReplaySimulationSession &prepared,
                       const ReplaySimulationDefinition &definition,
                       const ReplayValidationConfiguration &configuration,
                       std::size_t samples) {
    SimulatedPath path;
    ReplayControlPlan plan;
    if (!BuildRecordedControlPlan(replay, validationMode, configuration,
                                  &plan)) {
        return path;
    }
    const std::unique_ptr<ReplaySimulationSession> session =
            prepared.ClonePrepared(
                    forevervalidator::SimulationBackend::OptimizedCpu);
    if (!session) return path;
    ConfigureRecordedRace(replay, *session);
    std::optional<tmnf::simulation::DeterministicExecutionScope> scope;
    if (!tmnf::simulation::DeterministicExecutionScope::IsActive()) {
        scope.emplace();
        if (!scope->Established()) return path;
    }
    const std::uint32_t randomState =
            tmnf::simulation::CaptureGameRandomState();
    if (session->StartIncremental(definition, plan.ticks.front(),
                                  RecordedValidationSeed(replay)) ==
        ReplaySimulationRunResult::Success) {
        for (std::size_t tick = 0u;
             tick < plan.ticks.size() && path.samples.size() < samples;
             ++tick) {
            if (tick != 0u && plan.ticks[tick].comparisonTarget.has_value()) {
                path.samples.push_back(tick);
            }
            if (session->AdvanceIncremental(plan.ticks, tick, 1u).result !=
                ReplaySimulationRunResult::Success) {
                break;
            }
            path.positions.push_back(session->RecordedPosition());
        }
    }
    tmnf::simulation::RestoreGameRandomState(randomState);
    return path;
}

// Whether the recording goes on from `sample` as the run did at some other
// time.
bool IsStateOf(const SimulatedPath &run, const ReplayGhostTrajectory &path,
               std::size_t sample) {
    if (sample + SamplesOfState > path.SampleCount() ||
        run.samples.size() < 2u) {
        return false;
    }
    const std::size_t step = run.samples[1] - run.samples[0];
    for (std::size_t tick = 0u;
         tick + step * (SamplesOfState - 1u) < run.positions.size(); ++tick) {
        std::size_t same = 0u;
        while (same < SamplesOfState &&
               std::memcmp(&run.positions[tick + step * same],
                           &path.PositionAt(sample + same),
                           sizeof(GmVec3)) == 0) {
            ++same;
        }
        if (same == SamplesOfState) return true;
    }
    return false;
}

// Whether a version is from before 2.11.11, the first one that was released.
bool IsBeforeRelease(const std::string &version) {
    unsigned major = 0u;
    unsigned minor = 0u;
    unsigned build = 0u;
    if (std::sscanf(version.c_str(), "%u.%u.%u", &major, &minor, &build) !=
        3) {
        return false;
    }
    return major == 2u && minor == 11u && build < 11u;
}

}  // namespace

std::optional<ReplayInvalidCause> FindInvalidCause(
        const ReplayFile &replay,
        ReplayValidationMode validationMode,
        const ReplaySimulationSession &prepared,
        const ReplaySimulationDefinition &simulationDefinition,
        const ReplayValidationConfiguration &configuration,
        const ReplayValidationResult &validation) {
    if (!validation.firstDivergence.has_value()) return std::nullopt;
    const ReplayGhostTrajectory &path = replay.GhostTrajectory();
    // What a map's clips and scripts do can move a car as well.
    if (!path.HasOwnTimes() && !simulationDefinition.raceClips.Active() &&
        simulationDefinition.raceClips.scripts == nullptr) {
        const std::size_t left =
                path.CountThrough(validation.firstDivergence->ghostTimeMs);
        const std::optional<std::size_t> jump =
                left != 0u ? JumpNear(path, left - 1u) : std::nullopt;
        if (jump.has_value() &&
            !RespawnsBetween(replay,
                             path.SampleTimeMs(
                                     *jump > SamplesNear ? *jump - SamplesNear
                                                         : 0u),
                             path.SampleTimeMs(*jump))) {
            const SimulatedPath run = Simulate(
                    replay, validationMode, prepared, simulationDefinition,
                    configuration, *jump + SamplesOfState);
            return ReplayInvalidCause{
                    IsStateOf(run, path, *jump)
                            ? ReplayInvalidCauseKind::StateReloaded
                            : ReplayInvalidCauseKind::PositionWritten,
                    static_cast<std::uint32_t>(path.SampleTimeMs(*jump)),
                    {}};
        }
    }
    const std::string &program =
            replay.InputTimeline().Metadata().gameVersion;
    const std::size_t number = program.find_first_of("0123456789");
    if (number != std::string::npos &&
        IsBeforeRelease(program.substr(number))) {
        return ReplayInvalidCause{ReplayInvalidCauseKind::OtherGameVersion, 0u,
                                  program.substr(number)};
    }
    return std::nullopt;
}
