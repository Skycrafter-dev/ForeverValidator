#ifndef TMNF_REPLAY_RECORDED_DRIVE_H
#define TMNF_REPLAY_RECORDED_DRIVE_H

#include <cstdint>
#include <memory>
#include <vector>

#include "validation/evaluation/replay_validation_mode.h"
#include "validation/evaluation/replay_validation_model.h"

struct ReplaySimulationDefinition;
class ReplayFile;
class ReplaySimulationSession;
struct ReplayValidationResult;

// About the race's clock when all that shows is that it has been running for
// longer than any air control time.
constexpr std::uint32_t LongRunningClockMs = 0x40000000u;

// What changes a drive, a replay does not store and only its recorded
// positions show.
struct RecordedDrive {
    // ReplaySimulationDefinition::raceClockMs.
    std::uint32_t raceClockMs = 0u;
    // The game starts the clip a car has reached with the next frame it draws
    // (RaceClipPlan::startDelays).
    std::vector<std::uint8_t> clipStartDelays;
    // RaceClipPlan::bodyAsOnGround.
    bool bodyAsOnGround = false;
    // ReplaySimulationDefinition::ticksWithoutFrame.
    std::vector<std::uint32_t> ticksWithoutFrame;
    // ReplaySimulationDefinition::ticksWithMoreFrames.
    std::vector<std::uint32_t> ticksWithMoreFrames;
    // RaceClipPlan::scriptDraws and scriptStart.
    std::vector<std::uint16_t> scriptDraws;
    std::shared_ptr<const std::vector<std::uint32_t>> scriptStart;
    // Whether the map's scripts did something in it that is not simulated.
    bool scriptsStopped = false;
    // Whether the drive gives every recorded position that was looked at.
    bool repeats = false;
};

// Returns the drive with which the recorded inputs give the most of the
// recorded positions exactly: `simulationDefinition`'s clock and no delays when
// they give all of them. `prepared` is the replay's map, on any backend; it is
// not changed. Without clips and moving blocks only the part of the race that
// depends on the clock is looked at, unless `wholeRace`.
RecordedDrive FindRecordedDrive(
        const ReplayFile &replayFile,
        ReplayValidationMode validationMode,
        const ReplaySimulationSession &prepared,
        const ReplaySimulationDefinition &simulationDefinition,
        const ReplayValidationConfiguration &configuration,
        bool wholeRace = false);

// Whether the recorded race leaves the recorded positions, even by the least,
// where another drive could be why.
bool CouldBeAnotherDrive(const ReplayValidationResult &validation,
                         const ReplaySimulationDefinition &simulationDefinition);

#endif
