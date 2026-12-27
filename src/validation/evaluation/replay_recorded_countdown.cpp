#include "validation/evaluation/replay_recorded_countdown.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

#include "engine/game/game_random_sequence.h"
#include "format/replay/replay_file.h"
#include "simulation/control/replay_control_plan.h"
#include "simulation/runtime/replay_deterministic_execution.h"
#include "simulation/runtime/replay_simulation_session.h"
#include "validation/evaluation/replay_recorded_run.h"
#include "validation/evaluation/replay_validation_result.h"
#include "validation/evaluation/replay_validation_session.h"

namespace {

// The recorded positions that tell countdowns apart: a car that starts even
// one tick off never has the same positions again once it drives.
constexpr std::uint32_t StartSamples = 20u;

struct CountdownState {
    std::uint32_t timeMs = 0u;
    ReplayDynaFrameState frame{};
};

bool SamePosition(const GmVec3 &left, const GmVec3 &right) {
    return left.x == right.x && left.y == right.y && left.z == right.z;
}

bool SameMotion(const ReplayDynaFrameState &left,
                const ReplayDynaFrameState &right) {
    return SamePosition(left.position, right.position) &&
           SamePosition(left.linearSpeed, right.linearSpeed) &&
           SamePosition(left.angularSpeed, right.angularSpeed) &&
           left.rotationQuaternion.w == right.rotationQuaternion.w &&
           left.rotationQuaternion.x == right.rotationQuaternion.x &&
           left.rotationQuaternion.y == right.rotationQuaternion.y &&
           left.rotationQuaternion.z == right.rotationQuaternion.z;
}

class CountdownSearch {
public:
    CountdownSearch(const ReplayFile &replayFile,
                    ReplayValidationMode validationMode,
                    ReplaySimulationSession &session,
                    const ReplaySimulationDefinition &definition,
                    const ReplayValidationConfiguration &configuration)
        : replayFile_(replayFile),
          validationMode_(validationMode),
          session_(session),
          definition_(definition),
          configuration_(configuration) {
        ConfigureRecordedRace(replayFile, session_);
    }

    // How many of the first `samples` recorded positions the inputs give
    // exactly, up to the first that differs.
    std::uint32_t ExactSamples(std::uint32_t countdownMs,
                               std::uint32_t samples) {
        ReplayControlPlan plan;
        if (!BuildPlan(countdownMs, samples, &plan)) return 0u;
        const ReplaySimulationTimelineResult result =
                session_.SimulateTimeline(definition_, plan.ticks, Seed());
        std::uint32_t exact = 0u;
        for (const ReplayTrajectoryObservation &observation :
             result.observations) {
            if (!observation.comparison.has_value()) continue;
            if (!(observation.comparison->distance == 0.0f)) break;
            ++exact;
        }
        return exact;
    }

    // The car after every tick of a countdown that long, and of the race up to
    // the recorded position `samples`.
    std::vector<CountdownState> Countdown(std::uint32_t countdownMs,
                                          std::uint32_t samples = 1u) {
        std::vector<CountdownState> states;
        ReplayControlPlan plan;
        if (!BuildPlan(countdownMs, samples, &plan) || plan.ticks.empty() ||
            session_.StartIncremental(definition_, plan.ticks.front(),
                                      Seed()) !=
                    ReplaySimulationRunResult::Success) {
            return states;
        }
        states.reserve(plan.ticks.size());
        for (std::size_t tick = 0u; tick < plan.ticks.size(); ++tick) {
            if (session_.AdvanceIncremental(plan.ticks, tick, 1u).result !=
                ReplaySimulationRunResult::Success) {
                break;
            }
            const std::optional<ReplaySimulationStateView> state =
                    session_.CurrentState();
            if (!state.has_value()) break;
            states.push_back({plan.ticks[tick].timeMs, state->frame});
        }
        return states;
    }

    void SetClock(std::uint32_t clockMs) {
        configuration_.ghostClockMs = clockMs;
    }

private:
    std::uint32_t Seed() const {
        return RecordedValidationSeed(replayFile_);
    }

    bool BuildPlan(std::uint32_t countdownMs,
                   std::uint32_t samples,
                   ReplayControlPlan *plan) const {
        ReplayValidationConfiguration configuration = configuration_;
        configuration.validationPrestartMs = countdownMs;
        configuration.requestedSamples = samples;
        return BuildRecordedControlPlan(replayFile_, validationMode_,
                                        configuration, plan);
    }

    const ReplayFile &replayFile_;
    ReplayValidationMode validationMode_;
    ReplaySimulationSession &session_;
    const ReplaySimulationDefinition &definition_;
    ReplayValidationConfiguration configuration_;
};

std::uint32_t FindCountdownMs(CountdownSearch &search,
                              const ReplayGhostTrajectory &trajectory,
                              std::uint32_t validationMs,
                              std::uint32_t tickMs) {
    const std::uint32_t allSamples = static_cast<std::uint32_t>(
            std::min<std::size_t>(trajectory.SampleCount(), 0xffffffffu));
    const std::uint32_t startSamples = std::min(allSamples, StartSamples);
    if (search.ExactSamples(validationMs, startSamples) == startSamples) {
        return validationMs;
    }

    // The countdown only waits, so one twice as long passes through the start
    // of every shorter one.
    const std::vector<CountdownState> states =
            search.Countdown(validationMs * 2u);
    // The game records the position the last tick started from.
    const auto startOf = [&](std::uint32_t countdownMs) {
        const std::size_t index = countdownMs / tickMs;
        return index >= 2u && index - 2u < states.size()
                       ? &states[index - 2u]
                       : nullptr;
    };
    std::vector<std::uint32_t> countdowns;
    const CountdownState *validationStart = startOf(validationMs);
    for (std::uint32_t countdownMs = 2u * tickMs;
         startOf(countdownMs) != nullptr; countdownMs += tickMs) {
        const CountdownState &start = *startOf(countdownMs);
        if (!SamePosition(start.frame.position, trajectory.PositionAt(0u)) ||
            (validationStart != nullptr &&
             SameMotion(start.frame, validationStart->frame))) {
            continue;
        }
        countdowns.push_back(countdownMs);
    }
    const auto away = [&](std::uint32_t countdownMs) {
        return countdownMs > validationMs ? countdownMs - validationMs
                                          : validationMs - countdownMs;
    };
    std::stable_sort(countdowns.begin(), countdowns.end(),
                     [&](std::uint32_t left, std::uint32_t right) {
                         return away(left) < away(right);
                     });

    std::vector<std::uint32_t> exact;
    for (const std::uint32_t countdownMs : countdowns) {
        if (search.ExactSamples(countdownMs, startSamples) == startSamples) {
            exact.push_back(countdownMs);
        }
    }
    if (exact.empty()) return validationMs;
    if (exact.size() == 1u) return exact.front();
    // Creeping slower than a position can show: the whole recording decides.
    std::uint32_t best = exact.front();
    std::uint32_t bestSamples = 0u;
    for (const std::uint32_t countdownMs : exact) {
        const std::uint32_t samples =
                search.ExactSamples(countdownMs, allSamples);
        if (samples > bestSamples) {
            best = countdownMs;
            bestSamples = samples;
        }
    }
    return best;
}

std::uint32_t FindClockMs(CountdownSearch &search,
                          const ReplayGhostTrajectory &trajectory,
                          std::uint32_t countdownMs,
                          std::uint32_t tickMs) {
    // The first position that is not where the car waits.
    std::size_t moved = 1u;
    while (moved < trajectory.SampleCount() &&
           SamePosition(trajectory.PositionAt(moved),
                        trajectory.PositionAt(0u))) {
        ++moved;
    }
    if (moved + StartSamples > trajectory.SampleCount() ||
        trajectory.SampleTimeMs(moved) > 60000u) {
        return 0u;
    }
    const std::uint32_t movedMs =
            static_cast<std::uint32_t>(trajectory.SampleTimeMs(moved));
    for (const CountdownState &state : search.Countdown(
                 countdownMs, static_cast<std::uint32_t>(moved) + 1u)) {
        // The game records the position the last tick started from.
        const std::uint32_t recordedMs = state.timeMs + tickMs;
        if (!SamePosition(state.frame.position,
                          trajectory.PositionAt(moved)) ||
            countdownMs + movedMs < recordedMs) {
            continue;
        }
        const std::uint32_t clockMs = countdownMs + movedMs - recordedMs;
        search.SetClock(clockMs);
        if (search.ExactSamples(countdownMs, StartSamples) == StartSamples) {
            return clockMs;
        }
    }
    return 0u;
}

// Runs `find`, which returns a time, with a search over the recording's start;
// `fallbackMs` when there is none.
template <typename Find>
std::uint32_t SearchStart(
        const ReplayFile &replayFile,
        ReplayValidationMode validationMode,
        const ReplaySimulationSession &prepared,
        const ReplaySimulationDefinition &simulationDefinition,
        const ReplayValidationConfiguration &configuration,
        std::uint32_t fallbackMs,
        const Find &find) {
    const std::uint32_t validationMs = configuration.validationPrestartMs;
    if (!configuration.IsValid() || !replayFile.HasValidationInput() ||
        !replayFile.CompatibilityMetadata().IsCompatible() ||
        validationMs % configuration.controlTickMs != 0u ||
        validationMs > 60000u) {
        return fallbackMs;
    }
    ReplayGhostTrajectory own;
    const ReplayGhostTrajectory &positions =
            RecordedPositions(replayFile, configuration, &own);
    if (positions.Empty()) return fallbackMs;
    const std::unique_ptr<ReplaySimulationSession> session =
            prepared.ClonePrepared(
                    forevervalidator::SimulationBackend::OptimizedCpu);
    if (!session) return fallbackMs;
    // A validation runs in its own scope already, and scopes do not nest.
    std::optional<tmnf::simulation::DeterministicExecutionScope>
            deterministicScope;
    if (!tmnf::simulation::DeterministicExecutionScope::IsActive()) {
        deterministicScope.emplace();
        if (!deterministicScope->Established()) return fallbackMs;
    }
    const std::uint32_t randomState =
            tmnf::simulation::CaptureGameRandomState();
    CountdownSearch search(replayFile, validationMode, *session,
                           simulationDefinition, configuration);
    const std::uint32_t foundMs = find(search, positions, validationMs,
                                       configuration.controlTickMs);
    tmnf::simulation::RestoreGameRandomState(randomState);
    return foundMs;
}

}  // namespace

std::uint32_t RecordedCountdownMs(
        const ReplayFile &replayFile,
        ReplayValidationMode validationMode,
        const ReplaySimulationSession &prepared,
        const ReplaySimulationDefinition &simulationDefinition,
        const ReplayValidationConfiguration &configuration) {
    return SearchStart(replayFile, validationMode, prepared,
                       simulationDefinition, configuration,
                       configuration.validationPrestartMs, FindCountdownMs);
}

std::uint32_t RecordedClockMs(
        const ReplayFile &replayFile,
        ReplayValidationMode validationMode,
        const ReplaySimulationSession &prepared,
        const ReplaySimulationDefinition &simulationDefinition,
        const ReplayValidationConfiguration &configuration) {
    if (!replayFile.GhostTrajectory().HasOwnTimes()) return 0u;
    return SearchStart(replayFile, validationMode, prepared,
                       simulationDefinition, configuration, 0u, FindClockMs);
}

std::uint32_t RecordedStartLine(const ReplayFile &replayFile,
                                const ReplaySimulationSession &prepared) {
    if (replayFile.GhostTrajectory().Empty()) return 0u;
    const GmVec3 &recorded = replayFile.GhostTrajectory().PositionAt(0u);
    std::uint32_t nearest = 0u;
    float nearestSquare = std::numeric_limits<float>::infinity();
    std::uint32_t number = 0u;
    for (const GmIso4 &spawn : prepared.StartLineSpawnLocations()) {
        const float x = spawn.translation.x - recorded.x;
        const float y = spawn.translation.y - recorded.y;
        const float z = spawn.translation.z - recorded.z;
        const float square = x * x + y * y + z * z;
        if (square < nearestSquare) {
            nearestSquare = square;
            nearest = number;
        }
        ++number;
    }
    return nearest;
}

bool LeavesRecordingAtStart(const ReplayValidationResult &validation) {
    return validation.firstExactDeviation.has_value() &&
           validation.firstExactDeviation->comparisonOrdinal < StartSamples;
}
