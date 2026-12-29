#pragma once

#include "engine/core/gm_types.h"
float SmoothValue(float current, float target, float maxStep);

namespace SceneVehicleMath {

inline constexpr float Pi = 3.1415927f;
inline constexpr float HalfPi = Pi * 0.5f;
inline constexpr float QuarterPi = Pi * 0.25f;
inline constexpr float SpeedKilometersPerHourScale = 3.6f;
inline constexpr float WheelSpinAnglePeriod = 512.0f * Pi;

GmVec3 NormalizeOr(const GmVec3 &value,
                   const GmVec3 &shortVectorResult,
                   float minimumLengthSquared);
GmVec3 NormalizeIfLongEnough(const GmVec3 &value,
                             float minimumLengthSquared);
float Angle(const GmVec3 &left, const GmVec3 &right);

inline GmVec3 Zero() { return {}; }

inline float SubtractProducts(float a, float b, float c, float d) { return a * b - c * d; }

inline float Reciprocal(float value) { return 1.0f / value; }

inline float LengthSquared(const GmVec3 &value) {
    return GmMath::LengthSquared(value);
}

inline float LengthSquaredYXZ(const GmVec3 &value) {
    return value.y * value.y + value.x * value.x + value.z * value.z;
}

inline float Dot(const GmVec3 &left, const GmVec3 &right) {
    return GmMath::Dot(left, right);
}

inline float DotXYZ(const GmVec3 &left, const GmVec3 &right) {
    return GmMath::Dot(left, right);
}

inline float DotYXZ(const GmVec3 &left, const GmVec3 &right) {
    return left.y * right.y + left.x * right.x + left.z * right.z;
}

inline GmVec3 Scale(const GmVec3 &value, float scale) {
    return GmMath::Scale(value, scale);
}

inline GmVec3 Add(const GmVec3 &left, const GmVec3 &right) {
    return GmMath::Add(left, right);
}

inline GmVec3 Subtract(const GmVec3 &left, const GmVec3 &right) {
    return GmMath::Subtract(left, right);
}

inline GmVec3 Cross(const GmVec3 &left, const GmVec3 &right) {
    return GmMath::Cross(left, right);
}

inline float VerticalComponent(const GmVec3 &value) {
    return value.y;
}

inline float ZeroScaled(float value) {
    (void)value;
    return 0.0f;
}

inline float DirectSpringForce(float restAbsorb, float damperAbsorb, float springCoefficient,
                        float staticSpringScale) {
    return (restAbsorb - damperAbsorb) * (springCoefficient * staticSpringScale);
}

inline float FollowAbsorbForce(float restAbsorb, float damperAbsorb, float springCoefficient,
                        float damperCoefficient, float damperVelocity) {
    const float springForce = (restAbsorb - damperAbsorb) * springCoefficient;
    return springForce - damperCoefficient * damperVelocity;
}

inline float FollowAbsorbTarget(float restAbsorb, float baseAbsorb, float deltaTime,
                         float followCoefficient) {
    const float displacement = restAbsorb - baseAbsorb;
    return displacement * deltaTime * followCoefficient + baseAbsorb;
}

inline void Accumulate(GmVec3 &accumulator, const GmVec3 &value) {
    accumulator = GmMath::Add(accumulator, value);
}

}  // namespace SceneVehicleMath
