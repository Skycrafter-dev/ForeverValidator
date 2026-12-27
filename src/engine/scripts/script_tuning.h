#ifndef FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_TUNING_H
#define FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_TUNING_H

#include <cstdint>

#include "engine/scripts/script_interface.h"
#include "engine/scripts/script_program.h"

namespace forevervalidator::scripts {

// The number of the game's tuning that a function of VehicleCarTuning returns
// or, right behind that one in the list, sets.
struct TuningFunction {
    static constexpr std::uint32_t None = 0xffffffffu;

    std::uint32_t offset = None;
    std::uint32_t count = 1u;  // so many numbers
    bool sets = false;
    // The game copies it into the car's body, which setting it works out again.
    bool ofBody = false;
    bool bodyAsOnGround = false;  // RaceCarUpdate
};

FV_SCRIPT_HD constexpr TuningFunction TuningFunctionOf(HostFunction function) {
    using F = HostFunction;
    TuningFunction result;
    if (function < F::TuningGetSteerSlowDownCoef ||
        function > F::TuningSetM6MaxRpm) {
        return result;
    }
    const std::uint32_t index =
            static_cast<std::uint32_t>(function) -
            static_cast<std::uint32_t>(F::TuningGetSteerSlowDownCoef);
    result.sets = (index & 1u) != 0u;
    result.ofBody = true;
    switch (static_cast<F>(static_cast<std::uint32_t>(function) -
                           (index & 1u))) {
    case F::TuningGetMass: result.offset = 0x130u; break;
    case F::TuningGetInertiaMass: result.offset = 0x134u; break;
    case F::TuningGetInertiaHalfDiag:
        result.offset = 0x138u;
        result.count = 3u;
        result.bodyAsOnGround = true;
        break;
    case F::TuningGetCmAftFore: result.offset = 0x144u; break;
    case F::TuningGetCmDownUp: result.offset = 0x148u; break;
    case F::TuningGetMaxDistPerStep: result.offset = 0x168u; break;
    case F::TuningGetM6MaxRpm: result.offset = 0x2d0u; break;
    case F::TuningGetSteerSlowDownFadeInDuration: result.offset = 0x88u; break;
    case F::TuningGetSteerSlowDownFadeOutDuration: result.offset = 0x8cu; break;
    case F::TuningGetTireMaterial:
        result.offset = 0x16cu;
        result.ofBody = false;
        break;
    default: result.offset = 0x7cu; break;
    }
    return result;
}

}  // namespace forevervalidator::scripts

#endif
