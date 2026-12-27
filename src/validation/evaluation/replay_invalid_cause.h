#ifndef TMNF_REPLAY_INVALID_CAUSE_H
#define TMNF_REPLAY_INVALID_CAUSE_H

#include <cstdint>
#include <optional>
#include <string>

#include "validation/evaluation/replay_validation_mode.h"
#include "validation/evaluation/replay_validation_model.h"

class ReplayFile;
class ReplaySimulationSession;
struct ReplaySimulationDefinition;
struct ReplayValidationResult;

enum class ReplayInvalidCauseKind : std::uint8_t {
    // The recorded car jumps, without a respawn, back to a state of its own.
    StateReloaded,
    // It jumps, without a respawn, to another place.
    PositionWritten,
    // Recorded with a version of the game from before its release: the likely
    // cause.
    OtherGameVersion,
};

struct ReplayInvalidCause {
    ReplayInvalidCauseKind kind = ReplayInvalidCauseKind::StateReloaded;
    std::uint32_t atMs = 0u;  // of a jump, in the recording
    std::string version;      // OtherGameVersion: like "2.11.4"
};

// What the file itself shows about why the recorded inputs do not give the
// recorded positions. `validation` is the run of an exact engine that left the
// recording. `prepared` is the replay's map; it is not changed.
std::optional<ReplayInvalidCause> FindInvalidCause(
        const ReplayFile &replay,
        ReplayValidationMode validationMode,
        const ReplaySimulationSession &prepared,
        const ReplaySimulationDefinition &simulationDefinition,
        const ReplayValidationConfiguration &configuration,
        const ReplayValidationResult &validation);

#endif
