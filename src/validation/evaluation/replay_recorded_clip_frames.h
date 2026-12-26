#ifndef TMNF_REPLAY_RECORDED_CLIP_FRAMES_H
#define TMNF_REPLAY_RECORDED_CLIP_FRAMES_H

#include <cstdint>
#include <vector>

#include "validation/evaluation/replay_validation_mode.h"
#include "validation/evaluation/replay_validation_model.h"

struct ReplaySimulationDefinition;
class ReplayFile;
class ReplaySimulationSession;

// The game starts the clip a car has reached with the next frame it draws, and
// a replay does not store when those were drawn: only the recorded positions
// show it (see RaceClipPlan::startDelays).
//
// Returns the delays with which the recorded inputs give the most of the
// recorded positions exactly, none when they give all of them without or when
// the map has no clips that change the car. `prepared` is the replay's map, on
// any backend; it is not changed.
std::vector<std::uint8_t> RecordedClipStartDelays(
        const ReplayFile &replayFile,
        ReplayValidationMode validationMode,
        const ReplaySimulationSession &prepared,
        const ReplaySimulationDefinition &simulationDefinition,
        const ReplayValidationConfiguration &configuration);

#endif
