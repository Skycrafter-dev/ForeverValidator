#ifndef TMNF_REPLAY_RECORDED_COUNTDOWN_H
#define TMNF_REPLAY_RECORDED_COUNTDOWN_H

#include <cstdint>

#include "validation/evaluation/replay_validation_model.h"
#include "validation/evaluation/replay_validation_mode.h"
struct ReplaySimulationDefinition;
class ReplayFile;
class ReplaySimulationSession;
struct ReplayValidationResult;

// The car is simulated during the countdown too, and on a sloped start it
// creeps. The game validates with a fixed countdown, but the one of a race
// that was driven is some ticks longer or shorter, and the replay does not
// store its length: only the recorded positions show it.
//
// Returns the countdown, in ms, after which the recorded inputs give exactly
// the recorded positions of the start: `configuration.validationPrestartMs`
// when it does or when no other countdown does. `prepared` is the replay's map,
// on any backend; it is not changed.
std::uint32_t RecordedCountdownMs(
        const ReplayFile &replayFile,
        ReplayValidationMode validationMode,
        const ReplaySimulationSession &prepared,
        const ReplaySimulationDefinition &simulationDefinition,
        const ReplayValidationConfiguration &configuration);

// Positions with times of their own come from a server's replay of a player,
// whose clock runs before the race does. Returns what it shows as the race
// starts, for ReplayValidationConfiguration::ghostClockMs: the recorded inputs
// give exactly the recorded positions of the start then. 0 for any other
// recording, and when no clock does.
std::uint32_t RecordedClockMs(
        const ReplayFile &replayFile,
        ReplayValidationMode validationMode,
        const ReplaySimulationSession &prepared,
        const ReplaySimulationDefinition &simulationDefinition,
        const ReplayValidationConfiguration &configuration);

// The start line nearest to where the recording begins, as
// ReplaySimulationDefinition::startLine: TMUnlimiter can have the game or a
// script choose one for every try.
std::uint32_t RecordedStartLine(const ReplayFile &replayFile,
                                const ReplaySimulationSession &prepared);

// Whether a run of an exact engine leaves the recording so early that another
// countdown could be why.
bool LeavesRecordingAtStart(const ReplayValidationResult &validation);

#endif
