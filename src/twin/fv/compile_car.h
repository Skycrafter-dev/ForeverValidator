// Twin FV adapter: StadiumCar force constants from FV's flat static
// configuration (BuildCudaHostStaticConfiguration, called in place).
// Only src/twin/fv/ includes FV headers (design.md §8.3).
#ifndef TW_FV_COMPILE_CAR_H
#define TW_FV_COMPILE_CAR_H

#include <array>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

#include "car_force_consts.h"
#include "engine/game/race_car_setup.h"

namespace forevervalidator::simulation {
struct CudaHostStaticConfiguration;
}

namespace tw::fv {

// Fills `out`. Refuses (returns false, reason in `diag`) anything the kernel
// does not model: a handling model other than GearedDrive (5) or, of a car that
// triggers bring, Lateral (1), wheel force mode != 2, != 4 wheels,
// non-diagonal body inertia, Ball force fields, non-power-of-two fake-contact
// periods, curves above 15 keys or unsorted. Model 6 paths that never fire for
// StadiumCar (side-speed kill for lateralForceScale < 0, large steer angles,
// pointImpulseAngularYScale, slippingAccelScale) are kept, behind per-car flags.
bool CompileCarForceConsts(const forevervalidator::simulation::CudaHostStaticConfiguration &cfg,
                           tw::model::CarForceConsts *out, std::string *diag, std::size_t setup = 0u);

// The cars that a TMUnlimiter map's clips and triggers can make (race_clip_cars.h), the original one first; none
// without clips. A new setup of the car leaves its body and its engine's limit as they are until something updates them:
// each combination that can come up is a car of its own.
struct RaceClipCars {
    struct Car {
        std::uint32_t setup;    // its number in RaceClipPlan
        std::uint32_t body;     // the setup that its mass, centre of mass, inertia and angular damping are from
        std::uint32_t engine;   // the setup that its engine's limit is from
        // The setup (leftAs) that each other car model (RaceCarSetup::car) was left in, when triggers put one in place
        // of another; 0 for its own.
        std::array<std::uint32_t, MaximumRaceCars> left;
        bool operator<(const Car &o) const {
            return std::tie(setup, body, engine, left) < std::tie(o.setup, o.body, o.engine, o.left);
        }
    };
    std::vector<Car> cars;
    std::vector<tw::model::CarForceConsts> constants;   // of each
    std::vector<std::uint32_t> next;                    // [car * actions + action], as RaceClipPlan::nextSetup
    std::vector<std::uint32_t> body;                    // the same, as RaceClipPlan::bodySetup
    std::vector<std::uint32_t> afterRespawn;            // of each; empty: always the original car
    // TwinRaceClips::models and centreHeights; empty unless there are other car models.
    std::vector<std::uint8_t> models;
    std::vector<float> centreHeights;
    std::vector<std::uint32_t> leftAs;                  // of each setup of the plan: the one that Car::left counts it as
    std::size_t modelCount = 1u;                        // the race's own car and the others
};
// always: the original car even without clips (a map whose blocks move).
bool CompileRaceClipCars(const forevervalidator::simulation::CudaHostStaticConfiguration &cfg, bool always, RaceClipCars *out,
                         std::string *diag);

// Water zone cells are copied into `cells` (the zone points into it).
bool CompileWaterZone(const forevervalidator::simulation::CudaHostStaticConfiguration &cfg,
                      tw::model::WaterZone *out, std::vector<std::uint8_t> *cells, std::string *diag);

}  // namespace tw::fv

#endif
