#include "engine/physics/geometry/geometry_helpers.h"
#include <cmath>

#include "engine/core/binary32_math.h"
namespace {

GmVec3 Normalize(const GmVec3 &value, float lengthSquared) {
    return GmMath::Scale(value, 1.0f / CIsqrt(lengthSquared));
}

}  // namespace

namespace GmMath {

GmVec3 NormalizeOr(const GmVec3 &value,
                   const GmVec3 &shortVectorResult,
                   float minimumLengthSquared) {
    const float lengthSquared = LengthSquared(value);
    return lengthSquared > minimumLengthSquared
            ? Normalize(value, lengthSquared)
            : shortVectorResult;
}

bool NearlyEqual(float value, float reference) {
    constexpr float RelativeTolerance = 1.0e-5f;
    const float tolerance = std::fabs(reference) * RelativeTolerance;
    return reference - tolerance <= value &&
           value <= reference + tolerance;
}

}  // namespace GmMath
