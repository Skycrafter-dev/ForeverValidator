#include "validation/evaluation/replay_recorded_run.h"

#include <algorithm>
#include <cstddef>
#include <functional>

#include "format/replay/replay_file.h"
#include "simulation/control/replay_control_plan.h"
#include "simulation/runtime/replay_simulation_session.h"
#include "validation/evaluation/replay_validation_session.h"

void ConfigureRecordedRace(const ReplayFile &replayFile,
                           ReplaySimulationSession &session) {
    const ReplayChallengeMetadata &challenge = replayFile.ChallengeMetadata();
    session.ConfigureReplayRace(
            challenge.playMode.value_or(EChallengePlayMode::Race),
            challenge.isLapRace,
            challenge.isLapRace ? challenge.lapCount : 1u);
}

std::uint32_t RecordedValidationSeed(const ReplayFile &replayFile) {
    return replayFile.InputTimeline().Metadata().validationSeed;
}

bool BuildRecordedControlPlan(
        const ReplayFile &replayFile,
        ReplayValidationMode validationMode,
        const ReplayValidationConfiguration &configuration,
        ReplayControlPlan *plan) {
    ReplayGhostTrajectory own;
    const ReplayGhostTrajectory &positions =
            RecordedPositions(replayFile, configuration, &own);
    ReplayValidationReplay replay(
            replayFile.InputTimeline(),
            positions,
            replayFile.ChallengeMetadata().stuntsTimeLimitMs);
    const ReplayValidationPlan validation =
            replay.BuildStreamPlan(configuration, validationMode);
    ReplayControlPlanRequest request(replayFile.InputTimeline());
    request.controlTickMs = validation.controlTickMs;
    request.requestedSamples = static_cast<std::uint32_t>(
            std::min<std::size_t>(configuration.requestedSamples,
                                  positions.SampleCount()));
    request.validationDurationMs = -1;
    request.validationPrestartMs = configuration.validationPrestartMs;
    request.inputTimeBaseMs = validation.inputTimeBaseMs;
    request.baseActions = validation.baseActions;
    request.enableRaceSimulationAfterMs =
            validation.enableRaceSimulationAfterMs;
    request.establishRaceSpawnAtMs = validation.establishRaceSpawnAtMs;
    request.trajectory = std::cref(positions);
    return BuildReplayControlPlan(request, plan) ==
           ReplayControlPlanBuildResult::Success;
}
