#ifndef FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_HOST_ADDRESS_H
#define FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_HOST_ADDRESS_H

#include <cstdint>

#include "engine/scripts/script_program.h"

namespace forevervalidator::scripts {

// What a script's pointer to something of the race points to: bits 26 to 30.
// The bits below are an offset in it, for those there are several of an index
// and 10 bits of offset. Everything else a script can point to is a record
// (script_facts.h).
enum class HostObject : std::uint32_t {
    Console,
    Player,
    Car,
    Dyna,
    Tunings,
    Tuning,
    ModelTunings,  // of the car's model, which nothing changes
    ModelTuning,
    PickerGame,
    PickerCustom,
    Wheel,  // several from here on
    Material,
    Count,
};

inline constexpr std::uint32_t HostObjectShift = 26u;
inline constexpr std::uint32_t HostIndexShift = 10u;

FV_SCRIPT_HD constexpr std::uint32_t HostAddress(HostObject object,
                                                 std::uint32_t index = 0u,
                                                 std::uint32_t offset = 0u) {
    return HostBase |
           static_cast<std::uint32_t>(object) << HostObjectShift |
           index << HostIndexShift | offset;
}

FV_SCRIPT_HD constexpr HostObject HostObjectOf(std::uint32_t address) {
    return static_cast<HostObject>((address & ~HostBase) >> HostObjectShift);
}
FV_SCRIPT_HD constexpr std::uint32_t HostOffsetOf(std::uint32_t address) {
    return address & ((1u << HostObjectShift) - 1u);
}

}  // namespace forevervalidator::scripts

#endif
