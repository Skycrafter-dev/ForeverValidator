#pragma once

// Shared CPU/device arithmetic for the opt-in trigger weight evaluator. A
// missed trigger has a nonpositive rank, closer always wins. A hit has a
// rank at least one, independent of how fast the misses were.

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FV_TRIGGER_BLEND_HD __host__ __device__
#else
#define FV_TRIGGER_BLEND_HD
#endif

namespace forevervalidator::experimental::trigger_blend {

inline constexpr int kDisabled = -1;
inline constexpr int kMaximumWeightPercent = 100;
inline constexpr double kEntryTimeScaleMs = 1000.0;
inline constexpr double kEntrySpeedScaleMps = 10.0;

FV_TRIGGER_BLEND_HD inline double EntryScore(int speedWeightPercent,
                                             double timeMs, double speedMps) {
    const double weight = static_cast<double>(speedWeightPercent) / 100.0;
    const double time = timeMs > 0.0 ? timeMs : 0.0;
    const double speed = speedMps > 0.0 ? speedMps : 0.0;
    return 1.0 + ((1.0 - weight) * (kEntryTimeScaleMs / (kEntryTimeScaleMs + time)) +
                  weight * (speed / (kEntrySpeedScaleMps + speed)));
}

FV_TRIGGER_BLEND_HD inline double AxisGap(double point, double minimum,
                                         double maximum) {
    if (point < minimum) return minimum - point;
    if (point > maximum) return point - maximum;
    return 0.0;
}

FV_TRIGGER_BLEND_HD inline double BoxDistanceSquared(
        double x, double y, double z, const double minimum[3],
        const double maximum[3]) {
    const double dx = AxisGap(x, minimum[0], maximum[0]);
    const double dy = AxisGap(y, minimum[1], maximum[1]);
    const double dz = AxisGap(z, minimum[2], maximum[2]);
    return (dx * dx + dy * dy) + dz * dz;
}

FV_TRIGGER_BLEND_HD inline double EdgeDistanceSquared(
        double x, double y, double ax, double ay, double bx, double by) {
    const double ex = bx - ax;
    const double ey = by - ay;
    const double lengthSquared = ex * ex + ey * ey;
    double fraction = lengthSquared > 0.0 ?
            ((x - ax) * ex + (y - ay) * ey) / lengthSquared : 0.0;
    if (fraction < 0.0) fraction = 0.0;
    else if (fraction > 1.0) fraction = 1.0;
    const double dx = x - (ax + ex * fraction);
    const double dy = y - (ay + ey * fraction);
    return dx * dx + dy * dy;
}

}  // namespace forevervalidator::experimental::trigger_blend

#undef FV_TRIGGER_BLEND_HD
