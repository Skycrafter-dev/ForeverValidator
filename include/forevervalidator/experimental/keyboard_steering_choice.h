#ifndef FOREVERVALIDATOR_EXPERIMENTAL_KEYBOARD_STEERING_CHOICE_H
#define FOREVERVALIDATOR_EXPERIMENTAL_KEYBOARD_STEERING_CHOICE_H

#include <forevervalidator/input_state.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FV_KEYBOARD_STEERING_HD __host__ __device__
#else
#define FV_KEYBOARD_STEERING_HD
#endif

namespace forevervalidator::experimental::keyboard_steering {

inline constexpr std::uint32_t kAllDirections = 7u;
// In the packed insertion modifier only: bit 0 is analog offset and bit 1
// remains the existing redundant-analog-prune flag.
inline constexpr unsigned kInsertionOptionShift = 2u;

FV_KEYBOARD_STEERING_HD constexpr std::uint32_t Count(std::uint32_t mask) {
    return (mask & 1u) + ((mask >> 1u) & 1u) + ((mask >> 2u) & 1u);
}

// A caller uses its existing uniform RNG for one draw in [0, Count - 1].
// The order is the same in exact and Twin searches, including singleton masks.
FV_KEYBOARD_STEERING_HD constexpr AnalogInputState At(std::uint32_t mask, std::uint32_t ordinal) {
    if ((mask & 1u) != 0u) {
        if (ordinal == 0u) return kAnalogInputMinimum;
        --ordinal;
    }
    if ((mask & 2u) != 0u && ordinal == 0u) return 0;
    return kAnalogInputMaximum;
}

}  // namespace forevervalidator::experimental::keyboard_steering

#undef FV_KEYBOARD_STEERING_HD

#endif
