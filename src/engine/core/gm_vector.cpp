#include "engine/core/gm_types.h"
#include <cmath>

#include "engine/core/binary32_math.h"
#include "engine/physics/geometry/geometry_helpers.h"
#include "engine/physics/geometry/physics_tolerances.h"

unsigned long GmVec4::PlaneEqIsNearlyEqual(
        const GmVec4 &other,
        float normalDotThreshold,
        float distanceThreshold) const {
    (void)normalDotThreshold;
    (void)distanceThreshold;
    const float normalDot =
            other.y * y + other.x * x + other.z * z;
    return normalDot >= 0.9900000095367432f &&
                   std::fabs(w - other.w) <= 0.10000000149011612f
            ? 1ul
            : 0ul;
}

void GmVec4::PlaneEqMult(const GmIso4 &iso) {
    const GmVec4 source = *this;
    const GmVec3 transformedNormal = {
            (iso.rotation.basisX.y * source.y +
             iso.rotation.basisX.x * source.x) +
                    iso.rotation.basisX.z * source.z,
            (iso.rotation.basisY.x * source.x +
             iso.rotation.basisY.y * source.y) +
                    iso.rotation.basisY.z * source.z,
            (iso.rotation.basisZ.x * source.x +
             iso.rotation.basisZ.y * source.y) +
                    iso.rotation.basisZ.z * source.z,
    };
    x = transformedNormal.x;
    y = transformedNormal.y;
    z = transformedNormal.z;
    w = source.w -
            ((transformedNormal.x * iso.translation.x +
              transformedNormal.y * iso.translation.y) +
             transformedNormal.z * iso.translation.z);
}

GmVec3 GmVec3::NormalizeForCollision(float epsilonSq) const {
    GmVec3 out = *this;
    float lengthSq = out.Dot(out);
    if (epsilonSq < lengthSq) {
        out = out.ScaleForCollision(1.0f / CIsqrt(lengthSq));
    }
    return out;
}

void GmVec3::TransformAndNormalizeDirectionForGmSurf(
        const GmIso4 &iso,
        float epsilonSq) {
    Mult(iso.RotationMatrix());
    *this = NormalizeForCollision(epsilonSq);
}

float GmVec3::PhysicsStep2LinearSpeedLength(void) const {
    const float speedLenSq = (y * y + x * x) + z * z;
    return CIsqrt(speedLenSq);
}

float GmVec3::PhysicsStep2AngularSpeedLength(void) const {
    const float speedLenSq = (x * x + y * y) + z * z;
    return CIsqrt(speedLenSq);
}
void GmVec3::NormalizeIfAboveAngleEpsilon(void) {
    *this = GmMath::NormalizeOr(
            *this,
            *this,
            PhysicsTolerance::SurfaceDirectionLengthSquared);
}

float GmVec3::GetAngle(const GmVec3 &lhs, const GmVec3 &rhs) {
    constexpr float AngleEpsilon = 1.0e-5f;
    const float contractedDot = Binary32::FromDouble(
            static_cast<double>(GmMath::Dot(lhs, rhs)) *
            (1.0 - static_cast<double>(AngleEpsilon)));
    float angle = CIacos(contractedDot);
    if (angle <= AngleEpsilon) {
        return angle;
    }

    const GmVec3 normalizedLhs = GmMath::NormalizeOr(
            lhs,
            lhs,
            PhysicsTolerance::SurfaceDirectionLengthSquared);
    const GmVec3 normalizedRhs = GmMath::NormalizeOr(
            rhs,
            rhs,
            PhysicsTolerance::SurfaceDirectionLengthSquared);
    if (GmMath::Cross(normalizedLhs, normalizedRhs).y < 0.0f) {
        angle = -angle;
    }
    return angle;
}

unsigned long GmVec3::IsNearlyEqual(const GmVec3 &rhs) const {
    return GmMath::NearlyEqual(x, rhs.x) &&
           GmMath::NearlyEqual(y, rhs.y) &&
           GmMath::NearlyEqual(z, rhs.z);
}

