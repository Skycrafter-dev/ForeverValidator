#ifndef TMNF_REPLAY_VEHICLE_DYNA_DEFINITION_H
#define TMNF_REPLAY_VEHICLE_DYNA_DEFINITION_H

#include <cstdint>
#include <optional>

#include "engine/physics/dynamics/replay_dyna_parameters.h"
#include "engine/game/replay_vehicle_solid_definition.h"
#include "engine/game/replay_vehicle_tuning_definition.h"
#include "engine/game/replay_vehicle_wheel_definition.h"
#include "engine/core/gm_types.h"

std::optional<ReplayDynaParameters> BuildVehicleDynaDefinition(
        const ReplayVehicleTuningDefinition &tuning,
        const ReplayVehicleSolidDefinition &solid);

// The body the game gives a car with this tuning, on the ground.
// `BodyAirResponse` is the tuning's, as a definition or in the car.
template <typename BodyAirResponse>
ReplayDynaParameters VehicleBodyFromTuning(const BodyAirResponse &body,
                                           const GmVec3 *wheelRestPoints,
                                           const float *rollingRadii,
                                           std::uint32_t wheelCount) {
    GmVec3 minimum = wheelRestPoints[0];
    GmVec3 maximum = minimum;
    float bottomYSum = minimum.y - rollingRadii[0];
    for (std::uint32_t wheel = 1u; wheel < wheelCount; ++wheel) {
        const GmVec3 &point = wheelRestPoints[wheel];
        if (point.x < minimum.x) minimum.x = point.x;
        if (point.y < minimum.y) minimum.y = point.y;
        if (point.z < minimum.z) minimum.z = point.z;
        if (maximum.x < point.x) maximum.x = point.x;
        if (maximum.y < point.y) maximum.y = point.y;
        if (maximum.z < point.z) maximum.z = point.z;
        bottomYSum = bottomYSum + (point.y - rollingRadii[wheel]);
    }
    GmBoxAligned wheelBounds;
    wheelBounds.SetMinMax(minimum, maximum);

    ReplayDynaParameters parameters;
    parameters.mass = body.solidPhysicalMass;
    parameters.linearDampingScale = 0.0f;
    parameters.angularDampingScale = 0.0f;
    parameters.maxStepDistance = body.solidPhysicalResponseCoefB;
    parameters.forceScale = body.groundedSolidFeedback1;
    parameters.localCenterOfMass = wheelBounds.center;
    parameters.localCenterOfMass.y =
            (1.0f / static_cast<float>(wheelCount)) * bottomYSum +
            body.solidCenterYOffset;
    parameters.localCenterOfMass.z =
            wheelBounds.center.z +
            body.solidCenterZHalfExtentScale * wheelBounds.halfExtents.z;

    const float width = body.solidInertiaBoxSize.x * 2.0f;
    const float height = body.solidInertiaBoxSize.y * 2.0f;
    const float length = 2.0f * body.solidInertiaBoxSize.z;
    const float inertiaScale = (1.0f / body.solidInertiaMass) * 12.0f;
    parameters.inverseBodyInertia.SetDiagonal(
            inertiaScale / (height * height + length * length),
            inertiaScale / (length * length + width * width),
            inertiaScale / (width * width + height * height));
    return parameters;
}

ReplayDynaParameters VehicleBodyFromTuning(
        const ReplayVehicleTuningBodyAirResponse &body,
        const VehicleWheelSetDefinition &wheels);

#endif
