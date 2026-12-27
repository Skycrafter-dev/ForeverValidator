// Generated from src/simulation/backends/cuda/cuda_clear_padding.h by tools/hipify_backend.py. Do not edit.
#pragma once

#include <cstddef>
#include <cstring>

#include "simulation/backends/hip/generated/hip_scene_layout.h"
#include "simulation/backends/hip/generated/hip_static_configuration.h"

namespace forevervalidator::simulation {

// The bytes between a value's fields, so that equal values have equal hashes.
// Each gap is named here: __builtin_clear_padding of GCC 11 to 13.3 counts wrong
// behind an array of structures and clears bytes of other fields, and other
// compilers have none. hip_static_configuration_tests.cpp knows of every type
// that is uploaded how many bytes these are.
namespace padding {

template<typename T>
void Clear(T &value, std::size_t begin, std::size_t end) {
    if (begin < end) {
        std::memset(reinterpret_cast<unsigned char *>(&value) + begin, 0,
                    end - begin);
    }
}

template<typename T, typename Field>
std::size_t Begin(const T &value, const Field &field) {
    return static_cast<std::size_t>(
            reinterpret_cast<const unsigned char *>(&field) -
            reinterpret_cast<const unsigned char *>(&value));
}

template<typename T, typename Field, typename Next>
void ClearBetween(T &value, const Field &field, const Next &next) {
    Clear(value, Begin(value, field) + sizeof(Field), Begin(value, next));
}

template<typename T, typename Field>
void ClearBehind(T &value, const Field &last) {
    Clear(value, Begin(value, last) + sizeof(Field), sizeof(T));
}

}  // namespace padding

// Of a type without gaps.
template<typename T>
void ClearPadding(T &) {}

inline void ClearPadding(HipVehicleTuning &value) {
    padding::ClearBehind(value.contactResponse,
                         value.contactResponse.singleMaterial);
    padding::ClearBetween(value.slipResponse,
                          value.slipResponse.slipSlowdownEnabled,
                          value.slipResponse.slipSlowdownTicks);
}

inline void ClearPadding(HipPackedStaticConfigurationHeader &value) {
    ClearPadding(value.tuning);
    for (VehicleWheelDefinition &wheel : value.wheels.wheels) {
        padding::ClearBetween(wheel, wheel.axle, wheel.rollingRadius);
        padding::ClearBehind(wheel, wheel.collisionRole);
    }
    padding::ClearBetween(value.water, value.water.present,
                          value.water.cellSize);
    padding::ClearBetween(value.raceClips, value.raceClips.countsDistance,
                          value.raceClips.sideEffects);
    padding::ClearBehind(value.raceClips, value.raceClips.carCount);
    padding::ClearBetween(value, value.wheelLongitudinalSpan, value.scripts);
    padding::ClearBetween(value.scripts, value.scripts.facts,
                          value.scripts.code);
}

inline void ClearPadding(HipVehicleCollisionShape &value) {
    padding::ClearBetween(value, value.localMaterial, value.surfaceMaterial);
}

inline void ClearPadding(VehicleMaterialDefinition &value) {
    padding::ClearBehind(value, value.usesFakeContactTexture);
}

inline void ClearPadding(RaceClipCondition &value) {
    padding::ClearBetween(value, value.condition, value.speed);
    padding::ClearBehind(value, value.startedBit);
}

inline void ClearPadding(RaceClip &value) {
    ClearPadding(value.condition);
    padding::ClearBehind(value, value.startedBit);
}

inline void ClearPadding(RaceTriggerGroup &value) {
    ClearPadding(value.condition);
}

inline void ClearPadding(RaceCarChanges &value) {
    padding::ClearBehind(value, value.bodyAsOnGround);
}

inline void ClearPadding(RaceCarSideEffects &value) {
    padding::ClearBehind(value, value.resetsMaterials);
}

inline void ClearPadding(scripts::ScriptObjectLife &value) {
    padding::ClearBehind(value, value.onHeap);
}

inline void ClearPadding(scripts::ScriptMember &value) {
    padding::ClearBehind(value, value.apart);
}

inline void ClearPadding(HipSceneActor &value) {
    padding::ClearBetween(value.itemProperties,
                          value.itemProperties.shadowTexCastedCount,
                          value.itemProperties.shadowCasterGroupMask);
    padding::ClearBetween(value, value.hasCheckpoint, value.checkpointRole);
    padding::ClearBetween(value, value.hasCheckpointSpawn,
                          value.checkpointSpawn);
}

inline void ClearPadding(HipSceneSurface &value) {
    padding::ClearBetween(value, value.primitiveMaterial, value.sphereRadius);
    padding::ClearBehind(value, value.allowsStaticCollisionRecordAppend);
}

inline void ClearPadding(HipSceneTriangle &value) {
    padding::ClearBehind(value, value.material);
}

}  // namespace forevervalidator::simulation
