#ifndef TMNF_REPLAY_SIMULATION_DEFINITION_H
#define TMNF_REPLAY_SIMULATION_DEFINITION_H

#include <cstdint>
#include <optional>
#include <vector>

#include <forevervalidator/result.h>

#include "simulation/runtime/replay_environment_definition.h"
#include "engine/game/race_clip_plan.h"
#include "engine/game/replay_vehicle_simulation_definition.h"
struct ReplayVehicleSourceBundle;

struct ReplaySimulationDefinition {
    ReplayEnvironmentDefinition environment{};
    VehicleSimulationDefinition vehicle{};
    // The cars that triggers can put in its place (RaceCarSetup::car less 1).
    std::vector<RaceCarChoice> otherCars;
    // Without clips unless the map's TMUnlimiter clips change the car.
    RaceClipPlan raceClips{};
    // What the race's clock shows when the simulation starts. The game starts
    // it when a map is opened and lets it run on over every new try; its own
    // validation starts at 0. A car that respawns takes 0 for the time it last
    // touched something, so a flight from there differs in a young race.
    std::uint32_t raceClockMs = 0u;
    // How long the map's moving blocks take for one round, each length once and
    // the shortest first.
    std::vector<std::uint32_t> blockPeriodsMs;
    // The game puts moving blocks in place once per frame, after the frame's
    // ticks. These ticks, in order, were not the last one of theirs.
    std::vector<std::uint32_t> ticksWithoutFrame;
    // The game runs a map's scripts and triggers in every frame. After these
    // ticks, in order, it drew more than one: an entry for each further one.
    std::vector<std::uint32_t> ticksWithMoreFrames;
    // The start line the car starts from: maps can have the game draw one.
    std::uint32_t startLine = 0u;
    // Blocks move by the time of the race and not by its clock.
    bool blocksMoveFromRaceStart = false;
    // Whether one car keeps one tuning for the whole race: the native step's
    // kernels are compared with Reference for each environment's car.
    bool optimizedCpuNativeStepEnabled = true;
    // Only Stadium's stunt-sensitive kernels are certified exact.
    bool optimizedCpuStadiumSpecializationsEnabled = true;
};

enum class ReplaySimulationDefinitionBuildResult : int {
    Success = 0,
    MissingVehicleDefinition = 2,
    InvalidVehiclePhysics = 6,
    InvalidInitialParameters = 27,
    AllocationFailure = 37,
    InvalidEnvironment = 47,
    InvalidMaterials = 67,
};

using ReplaySimulationDefinitionBuild =
        forevervalidator::DiscriminatedResult<
                ReplaySimulationDefinition,
                ReplaySimulationDefinitionBuildResult>;

ReplaySimulationDefinitionBuild BuildReplaySimulationDefinition(
        const ReplayVehicleSourceBundle &sources,
        const std::optional<ReplayWaterDefinition> &water);

#endif
