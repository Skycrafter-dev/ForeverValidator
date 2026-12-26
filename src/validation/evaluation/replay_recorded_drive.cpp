#include "validation/evaluation/replay_recorded_drive.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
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

// A frame at 10 fps. Below that the game itself slows the race down.
constexpr std::uint8_t MostTicksToFrame = 10u;
// A clip can start without the car's path showing it before the next ones do.
constexpr std::size_t CrossingsBack = 3u;
// The race's clock changes a flight after a respawn, for as long as the clock
// is below the car's air control time. It shows this many positions later at
// most.
constexpr std::size_t ClockSamples = 20u;
// The race's clock when it has been running for longer than any air control
// time.
constexpr std::uint32_t LongRunningClockMs = 0x40000000u;
constexpr std::uint32_t TickMs = 10u;
constexpr std::uint32_t SampleMs = 100u;

using Snapshot = std::shared_ptr<const ReplaySimulationInstanceClone>;

// The car at the last recorded position before it reached a clip. Without a
// snapshot: it did so before the first position, during the countdown.
struct CrossingStart {
    std::size_t sample = 0u;
    Snapshot snapshot;
};

// The samples reproduced from the start on, and where each clip was reached.
struct DriveRun {
    std::size_t exactSamples = 0u;
    std::vector<CrossingStart> crossings;
    // One past the last sample of a flight that the race's clock changes.
    std::size_t clockedSamples = 0u;
};

std::uint32_t AirControlMs(const ReplaySimulationDefinition &definition) {
    std::uint32_t longest = definition.vehicle.tuning.bodyAirResponse
                                    .airControlMemoryTickWindow;
    for (const RaceCarSetup &setup : definition.raceClips.setups) {
        longest = std::max(longest, setup.tuning.bodyAirResponse
                                            .airControlMemoryTickWindow);
    }
    return longest;
}

class DriveSearch {
public:
    DriveSearch(const ReplayFile &replayFile,
                    ReplaySimulationSession &session,
                    const ReplaySimulationDefinition &definition,
                    ReplayControlPlan plan,
                    bool wholeRace)
        : session_(session),
          definition_(definition),
          plan_(std::move(plan)),
          seed_(RecordedValidationSeed(replayFile)) {
        // The game records the position a tick starts from.
        for (std::size_t tick = 1u; tick < plan_.ticks.size(); ++tick) {
            if (!plan_.ticks[tick].comparisonTarget.has_value()) continue;
            samples_.push_back(tick);
            // Without clips only the clock is left to find.
            if (!wholeRace && !definition_.raceClips.Active() &&
                plan_.ticks[tick].timeMs >= AirControlMs(definition_)) {
                ++samplesAfterClock_;
                if (samplesAfterClock_ == ClockSamples) break;
            }
        }
    }

    RecordedDrive Run() {
        RecordedDrive drive{definition_.raceClockMs, {}, false};
        SetDelays({});
        if (samples_.empty() || !Start()) return drive;
        DriveRun best = Follow(0u, 0u, {});
        std::vector<std::uint8_t> &delays = drive.clipStartDelays;
        while (best.exactSamples < samples_.size()) {
            const std::size_t reached = best.crossings.size();
            Improvement better;
            for (std::size_t back = 1u;
                 back <= std::min(reached, CrossingsBack); ++back) {
                TryDelays(best, delays, reached - back, 1u, better);
            }
            // Two clips can start between the same two recorded positions.
            if (!better.found && reached >= 2u) {
                TryDelays(best, delays, reached - 2u, 2u, better);
            }
            if (!better.found &&
                best.exactSamples < best.clockedSamples + ClockSamples) {
                TryClocks(best, delays, better);
            }
            if (!better.found) break;
            drive.raceClockMs = definition_.raceClockMs;
            delays = std::move(better.delays);
            best = std::move(better.run);
        }
        while (!delays.empty() && delays.back() == 0u) delays.pop_back();
        drive.repeats = best.exactSamples == samples_.size();
        return drive;
    }

private:
    struct Improvement {
        bool found = false;
        std::vector<std::uint8_t> delays;
        DriveRun run;
    };

    // Every delay of the crossings from first on, count of them.
    void TryDelays(const DriveRun &best, const std::vector<std::uint8_t> &delays,
                   std::size_t first, std::size_t count,
                   Improvement &better) {
        std::vector<std::uint8_t> tried = delays;
        tried.resize(first + count, 0u);
        const std::vector<std::uint8_t> current = tried;
        std::fill(tried.begin() + static_cast<std::ptrdiff_t>(first),
                  tried.end(), std::uint8_t{0u});
        for (;;) {
            if (tried != current) {
                DriveRun run = Continue(best, first, tried);
                if (run.exactSamples >
                    std::max(best.exactSamples, better.run.exactSamples)) {
                    better = {true, tried, std::move(run)};
                }
            }
            std::size_t crossing = first;
            while (crossing < tried.size() &&
                   tried[crossing] == MostTicksToFrame) {
                tried[crossing++] = 0u;
            }
            if (crossing == tried.size()) break;
            ++tried[crossing];
        }
    }

    // Leaves the best clock in the definition.
    void TryClocks(const DriveRun &best,
                   const std::vector<std::uint8_t> &delays,
                   Improvement &better) {
        const std::uint32_t current = definition_.raceClockMs;
        std::uint32_t found = current;
        SetDelays(delays);
        const auto tryClock = [&](std::uint32_t clockMs) {
            if (clockMs == current) return;
            definition_.raceClockMs = clockMs;
            if (!Start()) return;
            DriveRun run = Follow(0u, 0u, {});
            if (run.exactSamples >
                std::max(best.exactSamples, better.run.exactSamples)) {
                better = {true, delays, std::move(run)};
                found = clockMs;
            }
        };
        tryClock(0u);
        tryClock(LongRunningClockMs);
        if (!better.found) {
            // The time ran out during the flights before the first position
            // that is not given.
            const std::uint32_t airControlMs = AirControlMs(definition_);
            const std::uint32_t lastMs =
                    plan_.ticks[samples_[best.exactSamples]].timeMs;
            const std::uint32_t firstMs =
                    plan_.ticks[samples_[best.exactSamples -
                                         std::min(best.exactSamples,
                                                  ClockSamples)]]
                            .timeMs;
            for (std::uint32_t endMs = lastMs;
                 endMs > firstMs && endMs < airControlMs && !better.found;
                 endMs -= TickMs) {
                tryClock(airControlMs - endMs);
            }
        }
        definition_.raceClockMs = found;
    }

    bool Start() {
        return session_.StartIncremental(definition_, plan_.ticks.front(),
                                         seed_) ==
               ReplaySimulationRunResult::Success;
    }

    void SetDelays(const std::vector<std::uint8_t> &delays) {
        // Every crossing has an entry, so that the car counts them all.
        std::vector<std::uint8_t> &all = definition_.raceClips.startDelays;
        all.assign(std::numeric_limits<std::uint16_t>::max(), 0u);
        std::copy_n(delays.begin(), std::min(delays.size(), all.size()),
                    all.begin());
    }

    DriveRun Continue(const DriveRun &from, std::size_t crossing,
                     const std::vector<std::uint8_t> &delays) {
        const CrossingStart &start = from.crossings[crossing];
        SetDelays(delays);
        std::size_t tick = 0u;
        if (start.snapshot == nullptr) {
            if (!Start()) return {};
        } else {
            if (!session_.PrepareRuntimeCloneRestore(*start.snapshot)) {
                return {};
            }
            session_.RestoreRuntimeClone(*start.snapshot);
            tick = samples_[start.sample];
        }
        return Follow(start.sample, tick,
                      {from.crossings.begin(),
                       from.crossings.begin() +
                               static_cast<std::ptrdiff_t>(crossing)});
    }

    // Drives on from a recorded position to the first one it does not give.
    DriveRun Follow(std::size_t sample, std::size_t tick,
                   std::vector<CrossingStart> crossings) {
        DriveRun run{sample, std::move(crossings)};
        CrossingStart before;
        for (; run.exactSamples < samples_.size(); ++run.exactSamples) {
            const std::size_t end = samples_[run.exactSamples];
            if (end > tick &&
                session_.AdvanceIncremental(plan_.ticks, tick, end - tick)
                                .result !=
                        ReplaySimulationRunResult::Success) {
                break;
            }
            tick = end;
            const Snapshot now = session_.CaptureRuntimeClone();
            if (now == nullptr) break;
            const RaceClipProgress &clips = now->runtime.vehicle.raceClips;
            // Without a contact since the car was reset.
            if (now->runtime.vehicle.car.airControl.memoryTick ==
                0u - definition_.raceClockMs) {
                run.clockedSamples = run.exactSamples + 1u;
            }
            while (run.crossings.size() <
                   clips.crossing + (clips.waited != 0u ? 1u : 0u)) {
                run.crossings.push_back(before);
            }
            // A respawn comes before the recorded position.
            const GmVec3 position =
                    plan_.ticks[end].actions.respawnAtCheckpointCount != 0u &&
                                    now->race.playerSpawnLocation.has_value()
                            ? now->race.player.Info()
                                      .CurrentSpawnLocation()
                                      .translation
                            : session_.CurrentState()->frame.position;
            const GmVec3 &recorded = *plan_.ticks[end].comparisonTarget;
            if (position.x != recorded.x || position.y != recorded.y ||
                position.z != recorded.z) {
                break;
            }
            if (clips.waited == 0u) before = {run.exactSamples, now};
        }
        return run;
    }

    ReplaySimulationSession &session_;
    ReplaySimulationDefinition definition_;
    ReplayControlPlan plan_;
    std::uint32_t seed_ = 0u;
    std::size_t samplesAfterClock_ = 0u;
    // The ticks that start from a recorded position.
    std::vector<std::size_t> samples_;
};

}  // namespace

RecordedDrive FindRecordedDrive(
        const ReplayFile &replayFile,
        ReplayValidationMode validationMode,
        const ReplaySimulationSession &prepared,
        const ReplaySimulationDefinition &simulationDefinition,
        const ReplayValidationConfiguration &configuration,
        bool wholeRace) {
    const RecordedDrive unknown{simulationDefinition.raceClockMs, {}, false};
    if (!configuration.IsValid() || !replayFile.HasValidationInput() ||
        !replayFile.CompatibilityMetadata().IsCompatible() ||
        replayFile.GhostTrajectory().Empty()) {
        return unknown;
    }
    ReplayControlPlan plan;
    if (!BuildRecordedControlPlan(replayFile, validationMode, configuration,
                                  &plan)) {
        return unknown;
    }
    const std::unique_ptr<ReplaySimulationSession> session =
            prepared.ClonePrepared(
                    forevervalidator::SimulationBackend::OptimizedCpu);
    if (!session) return unknown;
    ConfigureRecordedRace(replayFile, *session);
    // A validation runs in its own scope already, and scopes do not nest.
    std::optional<tmnf::simulation::DeterministicExecutionScope>
            deterministicScope;
    if (!tmnf::simulation::DeterministicExecutionScope::IsActive()) {
        deterministicScope.emplace();
        if (!deterministicScope->Established()) return unknown;
    }
    const std::uint32_t randomState =
            tmnf::simulation::CaptureGameRandomState();
    RecordedDrive drive =
            DriveSearch(replayFile, *session, simulationDefinition,
                            std::move(plan), wholeRace)
                    .Run();
    tmnf::simulation::RestoreGameRandomState(randomState);
    return drive;
}

bool CouldBeAnotherDrive(
        const ReplayValidationResult &validation,
        const ReplaySimulationDefinition &simulationDefinition) {
    if (!validation.firstExactDeviation.has_value()) return false;
    return simulationDefinition.raceClips.Active() ||
           validation.firstExactDeviation->comparisonOrdinal <
                   AirControlMs(simulationDefinition) / SampleMs +
                           ClockSamples;
}
