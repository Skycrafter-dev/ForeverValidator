#ifndef TMNF_RACE_CAR_SETUP_H
#define TMNF_RACE_CAR_SETUP_H

#include <cstdint>
#include <optional>

#include "engine/core/gm_types.h"
#include "engine/game/replay_vehicle_tuning_definition.h"
#include "engine/game/tmunlimiter_clips.h"

enum class ERaceGravity : std::uint8_t {
    Fixed,
    // "Magnets": always towards the car's floor.
    CarFloor,
    CarFloorBySpeed,
};

// A car as a TMUnlimiter map can change it during the race.
struct RaceCarSetup {
    ReplayVehicleTuningDefinition tuning{};
    float linearSpeedCap = 0.0f;
    ERaceGravity gravityMode = ERaceGravity::Fixed;
    GmVec3 gravity{0.0f, -10.0f, 0.0f};
    // Of the collision shapes and the places of the wheels.
    float scale = 1.0f;
};

// What a change does to a car besides its setup.
struct RaceCarSideEffects {
    GmVec3 addedSpeed{0.0f, 0.0f, 0.0f};  // in the map's axes
};

// Whether two setups agree in everything a map can change, bit for bit.
bool SameRaceCar(const RaceCarSetup &a, const RaceCarSetup &b);

// A car with a value for everything a map can change, for asking what a map's
// changes lead to before the car is known.
RaceCarSetup AnyRaceCar();

// Applies one change of a version 2.0 parameter set. False: not simulated.
// Right after some changes the mod works out the car's body (mass, inertia,
// centre and such) again: `body` is then the car as it is at that moment.
bool ApplyParameter(const TMUnlimiterParameterChange &change,
                    const RaceCarSetup &original, RaceCarSetup &car,
                    RaceCarSideEffects &effects,
                    std::optional<RaceCarSetup> &body);

// Whether the body of `a` is that of `b`, of which only what belongs to the
// body itself is known to be the same: the gravity and the air's friction, that
// the body also takes, can have changed since.
bool SameBodyInAir(const RaceCarSetup &a, const RaceCarSetup &b);

// The numbers of a tuning by where the game keeps them in its own, in bytes.
// False for a place whose number is not simulated or no number.
bool ReadTuningWord(const ReplayVehicleTuningDefinition &tuning,
                    std::uint32_t offset, std::uint32_t *word);
bool WriteTuningWord(std::uint32_t offset, std::uint32_t word,
                     ReplayVehicleTuningDefinition &tuning);

#endif
