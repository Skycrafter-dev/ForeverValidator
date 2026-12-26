#include "validation/evaluation/replay_recorded_clip_frames.h"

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
namespace {

// A frame at 10 fps. Below that the game itself slows the race down.
constexpr std::uint8_t MostTicksToFrame = 10u;
// A clip can start without the car's path showing it before the next ones do.
constexpr std::size_t CrossingsBack = 3u;

using Snapshot = std::shared_ptr<const ReplaySimulationInstanceClone>;

// The car at the last recorded position before it reached a clip. Without a
// snapshot: it did so before the first position, during the countdown.
struct CrossingStart {
    std::size_t sample = 0u;
    Snapshot snapshot;
};

// The samples reproduced from the start on, and where each clip was reached.
struct ClipRun {
    std::size_t exactSamples = 0u;
    std::vector<CrossingStart> crossings;
};

class ClipFrameSearch {
public:
    ClipFrameSearch(const ReplayFile &replayFile,
                    ReplaySimulationSession &session,
                    const ReplaySimulationDefinition &definition,
                    ReplayControlPlan plan)
        : session_(session),
          definition_(definition),
          plan_(std::move(plan)),
          seed_(RecordedValidationSeed(replayFile)) {
        // The game records the position a tick starts from.
        for (std::size_t tick = 1u; tick < plan_.ticks.size(); ++tick) {
            if (plan_.ticks[tick].comparisonTarget.has_value()) {
                samples_.push_back(tick);
            }
        }
    }

    std::vector<std::uint8_t> Run() {
        SetDelays({});
        if (samples_.empty() || !Start()) return {};
        ClipRun best = Follow(0u, 0u, {});
        std::vector<std::uint8_t> delays;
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
            if (!better.found) break;
            delays = std::move(better.delays);
            best = std::move(better.run);
        }
        while (!delays.empty() && delays.back() == 0u) delays.pop_back();
        return delays;
    }

private:
    struct Improvement {
        bool found = false;
        std::vector<std::uint8_t> delays;
        ClipRun run;
    };

    // Every delay of the crossings from first on, count of them.
    void TryDelays(const ClipRun &best, const std::vector<std::uint8_t> &delays,
                   std::size_t first, std::size_t count,
                   Improvement &better) {
        std::vector<std::uint8_t> tried = delays;
        tried.resize(first + count, 0u);
        const std::vector<std::uint8_t> current = tried;
        std::fill(tried.begin() + static_cast<std::ptrdiff_t>(first),
                  tried.end(), std::uint8_t{0u});
        for (;;) {
            if (tried != current) {
                ClipRun run = Continue(best, first, tried);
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

    ClipRun Continue(const ClipRun &from, std::size_t crossing,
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
    ClipRun Follow(std::size_t sample, std::size_t tick,
                   std::vector<CrossingStart> crossings) {
        ClipRun run{sample, std::move(crossings)};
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
    // The ticks that start from a recorded position.
    std::vector<std::size_t> samples_;
};

}  // namespace

std::vector<std::uint8_t> RecordedClipStartDelays(
        const ReplayFile &replayFile,
        ReplayValidationMode validationMode,
        const ReplaySimulationSession &prepared,
        const ReplaySimulationDefinition &simulationDefinition,
        const ReplayValidationConfiguration &configuration) {
    if (!simulationDefinition.raceClips.Active() ||
        !configuration.IsValid() || !replayFile.HasValidationInput() ||
        !replayFile.CompatibilityMetadata().IsCompatible() ||
        replayFile.GhostTrajectory().Empty()) {
        return {};
    }
    ReplayControlPlan plan;
    if (!BuildRecordedControlPlan(replayFile, validationMode, configuration,
                                  &plan)) {
        return {};
    }
    const std::unique_ptr<ReplaySimulationSession> session =
            prepared.ClonePrepared(
                    forevervalidator::SimulationBackend::OptimizedCpu);
    if (!session) return {};
    ConfigureRecordedRace(replayFile, *session);
    // A validation runs in its own scope already, and scopes do not nest.
    std::optional<tmnf::simulation::DeterministicExecutionScope>
            deterministicScope;
    if (!tmnf::simulation::DeterministicExecutionScope::IsActive()) {
        deterministicScope.emplace();
        if (!deterministicScope->Established()) return {};
    }
    const std::uint32_t randomState =
            tmnf::simulation::CaptureGameRandomState();
    std::vector<std::uint8_t> delays =
            ClipFrameSearch(replayFile, *session, simulationDefinition,
                            std::move(plan))
                    .Run();
    tmnf::simulation::RestoreGameRandomState(randomState);
    return delays;
}
