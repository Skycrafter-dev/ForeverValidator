#ifndef FOREVERVALIDATOR_EXPERIMENTAL_TMI_CAR_ANGLES_H
#define FOREVERVALIDATOR_EXPERIMENTAL_TMI_CAR_ANGLES_H

#include <cmath>

namespace forevervalidator::experimental {

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FV_TMI_ANGLES_HD __host__ __device__
#else
#define FV_TMI_ANGLES_HD
#endif

struct GameCarAngles {
    float yaw;
    float pitch;
    float roll;
};

// TrackMania/TMInterface convention, in radians. x/y/z/w is the raw
// physics quaternion's component order at the caller; the game stores WXYZ.
// This is a separate convention, not a replacement for car.yaw/pitch/roll
// in any existing script. In particular its roll, not its pitch, has poles.
FV_TMI_ANGLES_HD inline GameCarAngles GameCarAnglesFromRotation(float x, float y, float z, float w) {
    // Match the original game's binary32 stores, even on a host that
    // evaluates the products in wider precision. Do not normalize/flip q.
    const auto single = [](double value) { return static_cast<float>(value); };
    const auto atan = [&](float numerator, float denominator) {
        return single(::atan2(static_cast<double>(numerator), static_cast<double>(denominator)));
    };
    constexpr float epsilon = 1.0e-5F;
    constexpr float pole = 1.57079637050628662109375F;
    const float s = single(double(w) * z + double(x) * y);
    const float north = single(double(s) - 0.5);
    if (north >= 0.0F || ::fabsf(north) < epsilon)
        return {-2.0F * atan(x, w), 0.0F, pole};
    const float south = single(double(s) + 0.5);
    if (south < 0.0F || ::fabsf(south) < epsilon)
        return {2.0F * atan(x, w), 0.0F, -pole};

    const float zSquare = single(double(z) * z);
    const float yawNumerator = single(2.0 * (double(w) * y - double(z) * x));
    const float yawDenominator = single(1.0 - 2.0 * (double(y) * y + zSquare));
    const float pitchNumerator = single(2.0 * (double(w) * x - double(z) * y));
    const float pitchDenominator = single(1.0 - 2.0 * (double(x) * x + zSquare));
    const float roll = single(::asin(static_cast<double>(single(2.0 * s))));
    return {atan(yawNumerator, yawDenominator), atan(pitchNumerator, pitchDenominator), roll};
}

#undef FV_TMI_ANGLES_HD

}  // namespace forevervalidator::experimental

#endif
