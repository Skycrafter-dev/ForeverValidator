#ifndef TMNF_REPLAY_SIMULATION_DEFINITION_H
#define TMNF_REPLAY_SIMULATION_DEFINITION_H

#include <optional>

#include <forevervalidator/result.h>

#include "simulation/runtime/replay_environment_definition.h"
#include "engine/game/race_clip_plan.h"
#include "engine/game/replay_vehicle_simulation_definition.h"
struct ReplayVehicleSourceBundle;

struct ReplaySimulationDefinition {
    ReplayEnvironmentDefinition environment{};
    VehicleSimulationDefinition vehicle{};
    // Without clips unless the map's TMUnlimiter clips change the car.
    RaceClipPlan raceClips{};
    // What the race's clock shows when the simulation starts. The game starts
    // it when a map is opened and lets it run on over every new try; its own
    // validation starts at 0. A car that respawns takes 0 for the time it last
    // touched something, so a flight from there differs in a young race.
    std::uint32_t raceClockMs = 0u;
    // Only Stadium's vehicle and stunt-sensitive kernels are certified exact.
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
