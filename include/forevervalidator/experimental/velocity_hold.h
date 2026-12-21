#ifndef FOREVERVALIDATOR_EXPERIMENTAL_VELOCITY_HOLD_H
#define FOREVERVALIDATOR_EXPERIMENTAL_VELOCITY_HOLD_H

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FV_VELOCITY_HOLD_HD __host__ __device__
#else
#define FV_VELOCITY_HOLD_HD
#endif

namespace forevervalidator::experimental {

inline constexpr std::uint32_t kMaxVelocityHoldTicks = 16u;
inline constexpr std::uint32_t kVelocityHoldOptionFlag = 0x400u;

// A sliding window over eligible observations. A skipped tick (condition or
// alignment) is a gap: it cannot confirm the preceding tick. The score is
// the actual minimum over the requested speed window, never a
// tolerance-adjusted value. The alignment window can independently require
// more consecutive eligible samples without extending the speed window.
// Assigning this value type preserves the unfinished windows at a branch.
struct VelocityHold {
    double scores[kMaxVelocityHoldTicks]{};
    std::uint64_t lastStep = 0u;
    std::uint32_t count = 0u;
    std::uint32_t next = 0u;

    FV_VELOCITY_HOLD_HD bool Observe(
            std::uint64_t step, std::uint32_t ticks, double allowedDrop,
            double &score, std::uint32_t alignmentTicks = 1u) {
        const std::uint32_t required = ticks > alignmentTicks ? ticks : alignmentTicks;
        if (required <= 1u) return true;
        if (required > kMaxVelocityHoldTicks) return false;
        if (count != 0u && step != lastStep + 1u) count = 0u;
        lastStep = step;
        scores[next] = score;
        constexpr std::uint32_t mask = kMaxVelocityHoldTicks - 1u;
        next = (next + 1u) & mask;
        if (count < required) ++count;
        if (count < required) return false;
        if (ticks <= 1u) return true;  // Confirm direction without changing the current score.
        const std::uint32_t oldest = (next + kMaxVelocityHoldTicks - ticks) & mask;
        const double first = scores[oldest];
        const double magnitude = first >= 0.0 ? first : -first;
        const double floor = first - magnitude * allowedDrop;
        double minimum = first;
        for (std::uint32_t i = 1u; i < ticks; ++i) {
            const double later = scores[(oldest + i) & mask];
            if (later < floor) return false;
            if (later < minimum) minimum = later;
        }
        score = minimum;
        return true;
    }
};

}  // namespace forevervalidator::experimental

#undef FV_VELOCITY_HOLD_HD

#endif
