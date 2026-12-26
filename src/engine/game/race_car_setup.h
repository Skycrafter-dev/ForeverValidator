#ifndef TMNF_RACE_CAR_SETUP_H
#define TMNF_RACE_CAR_SETUP_H

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "engine/core/gm_types.h"
#include "engine/game/replay_vehicle_tuning_definition.h"
#include "engine/game/tmunlimiter_clips.h"

// A car as a TMUnlimiter map can change it during the race.
struct RaceCarSetup {
    std::uint32_t car = 0u;  // which one of the race's cars it is
    // Which of its tunings that is, changes aside: 0 the one it has at first,
    // else one more than the number in VehicleTuningSet.
    std::uint32_t tuningNumber = 0u;
    ReplayVehicleTuningDefinition tuning{};
    float linearSpeedCap = 0.0f;
    GmVec3 gravity{0.0f, -10.0f, 0.0f};
    // Instead of `gravity`: from every frame on towards the car's floor then.
    bool magnets = false;
    bool strongMagnets = false;  // stronger with the car's speed
    // Of the collision shapes and the places of the wheels.
    float scale = 1.0f;
};

// What a change does to a car besides its setup.
// Free wheeling: the car rolls without its engine.
enum class ERaceCarFreeWheeling : std::uint32_t { Stays, Ends, Starts };

struct RaceCarSideEffects {
    GmVec3 addedSpeed{0.0f, 0.0f, 0.0f};  // in the map's axes
    // The mod works out the car's body (mass, inertia, centre and such) again.
    // Changes that do not affect the body leave it as it is.
    bool updatesBody = false;
    ERaceCarFreeWheeling freeWheeling = ERaceCarFreeWheeling::Stays;
};

// A car the race can be driven with, by the name the map uses for it. The first
// one is the car the race starts with.
struct RaceCarModel {
    std::string name;
    RaceCarSetup original{};
    // All its tunings; null when no change asks for one.
    std::shared_ptr<const VehicleTuningSet> tunings;
};

// Whether a parameter asks for another tuning of the car.
constexpr bool AsksForTuning(std::uint16_t parameter) {
    return parameter == 457u || parameter == 458u;
}

// The parameter that asks for another car by its name.
inline constexpr std::uint16_t ChangeCarParameter = 459u;

// The most cars a race can be driven with; the game has seven.
inline constexpr std::uint32_t MaximumRaceCars = 8u;

// The most cars one frame can put in place of each other.
inline constexpr std::uint32_t MaximumCarChanges = 6u;

// Whether two setups agree in everything a map can change, bit for bit.
bool SameRaceCar(const RaceCarSetup &a, const RaceCarSetup &b);

// A car with a value for everything a map can change, for asking what a map's
// changes lead to before the car is known.
RaceCarSetup AnyRaceCar();

// Applies one change of a version 2.0 parameter set. False: not simulated.
// Each car it puts in place of the one before is added to `carChanges`.
bool ApplyParameter(const TMUnlimiterParameterChange &change,
                    const std::vector<RaceCarModel> &cars, RaceCarSetup &car,
                    RaceCarSideEffects &effects,
                    std::vector<std::uint32_t> &carChanges);

#endif
