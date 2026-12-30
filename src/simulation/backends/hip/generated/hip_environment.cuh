// Generated from src/simulation/backends/cuda/cuda_environment.cuh by tools/hipify_backend.py. Do not edit.
#ifndef FOREVERVALIDATOR_HIP_ENVIRONMENT_CUH
#define FOREVERVALIDATOR_HIP_ENVIRONMENT_CUH

#include "simulation/backends/hip/generated/hip_state_layout.h"
#include "simulation/backends/hip/generated/hip_static_configuration.h"
#include "simulation/backends/hip/generated/hip_tuning.cuh"

namespace forevervalidator::simulation::hip::environment {

__device__ inline void AddScaled(
        GmVec3 &accumulator,
        GmVec3 value,
        float scale) {
    value.x = value.x * scale;
    value.y = value.y * scale;
    value.z = scale * value.z;
    accumulator.x = value.x + accumulator.x;
    accumulator.y = value.y + accumulator.y;
    accumulator.z = value.z + accumulator.z;
}

__device__ inline bool ForceFieldValue(
        const HipForceField &field,
        const GmVec3 &position,
        GmVec3 &value) {
    if (field.type == HipForceFieldType::Uniform) {
        value = field.vector;
        return true;
    }
    const GmVec3 delta = {
            field.vector.x - position.x,
            field.vector.y - position.y,
            field.vector.z - position.z,
    };
    const float distanceSquared =
            (delta.z * delta.z + delta.x * delta.x) +
            delta.y * delta.y;
    const float radiusSquared = field.radius * field.radius;
    if (!(radiusSquared > distanceSquared) ||
        !(distanceSquared > 1.0e-10f)) {
        return false;
    }
    const float scale = exact::Divide(-field.strength, distanceSquared);
    value.x = delta.x * scale;
    value.y = delta.y * scale;
    value.z = scale * delta.z;
    return true;
}

template <bool Seen = true>
__device__ inline void BeginForcePass(
        HipDynamicBodyState &body,
        const HipPackedStaticConfigurationHeader *configuration,
        const GmVec3 &magnetGravity) {
    if constexpr (Seen) {
        body.write = body.current;
    } else {
        // (only a car on a turbo asks how it was turned: MakeVehicleContact)
        body.write.rotation = body.current.rotation;
    }
    GmVec3 accumulatedForce{};
    const float fieldScale =
            body.parameters.forceScale * body.parameters.mass;
    const HipForceField *fields =
            tuning::Section<HipForceField>(
                    configuration, configuration->forceFields);
    for (std::uint32_t index = 0u;
         index < configuration->forceFields.count; ++index) {
        GmVec3 value;
        if (configuration->raceClips.gravityVaries != 0u &&
            fields[index].type == HipForceFieldType::Uniform) {
            AddScaled(accumulatedForce, magnetGravity, fieldScale);
        } else if (ForceFieldValue(
                    fields[index], body.current.position, value)) {
            AddScaled(accumulatedForce, value, fieldScale);
        }
    }
    AddScaled(
            accumulatedForce, body.current.linearSpeed,
            -configuration->zoneLinearDampingCoefficient *
                    body.parameters.linearDampingScale);
    body.current.force = accumulatedForce;

    if (body.dynamicType ==
        static_cast<std::uint32_t>(
                CHmsDyna::EDynamicType_FullAngularDynamics)) {
        GmVec3 dampingTorque = body.current.angularSpeed;
        const float scale =
                -configuration->zoneAngularDampingCoefficient *
                body.parameters.angularDampingScale;
        dampingTorque.x = dampingTorque.x * scale;
        dampingTorque.y = dampingTorque.y * scale;
        dampingTorque.z = scale * dampingTorque.z;
        body.current.torque = dampingTorque;
    }
}

}  // namespace forevervalidator::simulation::hip::environment

#endif
