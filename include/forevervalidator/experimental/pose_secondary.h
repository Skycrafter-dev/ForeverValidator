#pragma once

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FV_POSE_SECONDARY_HD __host__ __device__
#else
#define FV_POSE_SECONDARY_HD
#endif

namespace forevervalidator::experimental::pose_secondary {

enum class Mode : std::uint32_t { Off, Speed, Time, Point };

// Kept apart from direction, entry weighting, and sustained-velocity bits.
inline constexpr std::uint32_t kModeShift = 11u;
inline constexpr std::uint32_t kModeMask = 3u << kModeShift;

FV_POSE_SECONDARY_HD constexpr std::uint32_t Flags(Mode mode) {
    return static_cast<std::uint32_t>(mode) << kModeShift;
}

FV_POSE_SECONDARY_HD constexpr Mode FromFlags(std::uint32_t flags) {
    return static_cast<Mode>((flags & kModeMask) >> kModeShift);
}

FV_POSE_SECONDARY_HD constexpr bool Qualifies(Mode mode, double poseError,
                                              double tolerance) {
    return mode != Mode::Off && poseError <= tolerance;
}

struct Vector {
    double x = 0.0, y = 0.0, z = 0.0;
};

FV_POSE_SECONDARY_HD inline double Metric(Mode mode, double timeMs, Vector position,
                                         Vector velocity, Vector point) {
    if (mode == Mode::Time) return timeMs;
    Vector offset = velocity;
    if (mode == Mode::Point)
        offset = {position.x - point.x, position.y - point.y, position.z - point.z};
    return sqrt((offset.x * offset.x + offset.y * offset.y) + offset.z * offset.z);
}

// The existing Pose judge minimizes a nonnegative error. Give only a
// qualifying tick a strictly negative rank, ordered by the physical goal.
// No value reachable by a non-qualifying tick can beat a qualifying one.
FV_POSE_SECONDARY_HD constexpr double Rank(Mode mode, double metric) {
    return mode == Mode::Speed ? -(1.0 + metric) : -1.0 / (1.0 + metric);
}

}  // namespace forevervalidator::experimental::pose_secondary

#undef FV_POSE_SECONDARY_HD
