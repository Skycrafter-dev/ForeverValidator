#include "engine/scene/scene_vehicle_math.h"
#include "engine/physics/geometry/geometry_helpers.h"
float SmoothValue(float current, float target, float maxStep) {
    if (target + maxStep < current) {
        return current - maxStep;
    }
    if (target - maxStep > current) {
        return current + maxStep;
    }
    return target;
}

namespace SceneVehicleMath {

GmVec3 NormalizeOr(const GmVec3 &value, const GmVec3 &shortVectorResult,
                   float minimumLengthSquared) {
    return GmMath::NormalizeOr(
            value, shortVectorResult, minimumLengthSquared);
}

GmVec3 NormalizeIfLongEnough(const GmVec3 &value, float minimumLengthSquared) {
    return NormalizeOr(value, value, minimumLengthSquared);
}

float Angle(const GmVec3 &left, const GmVec3 &right) { return GmVec3::GetAngle(left, right); }

} // namespace SceneVehicleMath
