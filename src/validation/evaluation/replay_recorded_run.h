#ifndef TMNF_REPLAY_RECORDED_RUN_H
#define TMNF_REPLAY_RECORDED_RUN_H

#include <cstdint>

#include "validation/evaluation/replay_validation_mode.h"
#include "validation/evaluation/replay_validation_model.h"

class ReplayFile;
class ReplaySimulationSession;
struct ReplayControlPlan;

// Drives a replay's recorded inputs the way its validation does, for what a
// replay does not store and only its recorded positions tell (the countdown,
// the drawn frames).
void ConfigureRecordedRace(const ReplayFile &replayFile,
                           ReplaySimulationSession &session);

std::uint32_t RecordedValidationSeed(const ReplayFile &replayFile);

// The ticks up to recorded position `configuration.requestedSamples`.
bool BuildRecordedControlPlan(
        const ReplayFile &replayFile,
        ReplayValidationMode validationMode,
        const ReplayValidationConfiguration &configuration,
        ReplayControlPlan *plan);

#endif
