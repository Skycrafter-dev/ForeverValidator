// Generated from src/simulation/backends/cuda/cuda_collision.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
#ifndef FOREVERVALIDATOR_HIP_COLLISION_CUH
#define FOREVERVALIDATOR_HIP_COLLISION_CUH

#include <cstdint>

#include "simulation/backends/hip/generated/hip_exact_math.cuh"
#include "simulation/backends/hip/generated/hip_memory.cuh"
#include "simulation/backends/hip/generated/hip_collision_layout.h"
#include "simulation/backends/hip/generated/hip_race_scripts_layout.h"
#include "simulation/backends/hip/generated/hip_scene_storage.h"
#include "simulation/backends/hip/generated/hip_state_layout.h"
#include "simulation/backends/hip/generated/hip_static_configuration.h"
#include "simulation/backends/hip/generated/hip_tuning.cuh"

namespace forevervalidator::simulation::hip::collision {

namespace detail {

constexpr float DirectionEpsilonSquared = 1.0e-10f;
constexpr float CollisionDistance = 1.0e-5f;
constexpr float SphereNormalAlignment = 0.8660254f;
static_assert(
        HipCollisionReplacementOverflowCapacity <=
        ShapeCollisionCapacity * 2u);

__device__ inline HipCollision &CollisionAt(
        HipCollisionScratch &scratch,
        std::uint32_t index) {
    return scratch.collisions[index];
}

__device__ inline const HipCollision &CollisionAt(
        const HipCollisionScratch &scratch,
        std::uint32_t index) {
    return scratch.collisions[index];
}

__device__ inline HipCollisionSearchReference CollisionAt(
        HipCollisionSearchScratch &scratch,
        std::uint32_t index) {
    const std::uint32_t tileStride =
            (scratch.stride + HipCollisionSearchTileWidth - 1u) /
            HipCollisionSearchTileWidth;
    HipCollisionSearchTile &tile =
            scratch.collisionStorage[
                    static_cast<std::uint64_t>(index) * tileStride +
                    scratch.slot / HipCollisionSearchTileWidth];
    const std::uint32_t lane =
            scratch.slot % HipCollisionSearchTileWidth;
    return {
            {tile.separationX[lane], tile.separationY[lane],
             tile.separationZ[lane]},
            {tile.impulseNormalX[lane], tile.impulseNormalY[lane],
             tile.impulseNormalZ[lane]},
            {tile.contactPointX[lane], tile.contactPointY[lane],
             tile.contactPointZ[lane]},
            tile.materialA[lane],
            tile.materialB[lane],
            tile.sphereMergePrimary[lane],
            {tile.extraNegatedX[lane], tile.extraNegatedY[lane],
             tile.extraNegatedZ[lane]},
            tile.movingShapeIndex[lane],
            tile.staticSurfaceIndex[lane],
            tile.staticActorIndex[lane],
    };
}

__device__ inline HipCollisionSearchConstReference CollisionAt(
        const HipCollisionSearchScratch &scratch,
        std::uint32_t index) {
    const std::uint32_t tileStride =
            (scratch.stride + HipCollisionSearchTileWidth - 1u) /
            HipCollisionSearchTileWidth;
    const HipCollisionSearchTile &tile =
            scratch.collisionStorage[
                    static_cast<std::uint64_t>(index) * tileStride +
                    scratch.slot / HipCollisionSearchTileWidth];
    const std::uint32_t lane =
            scratch.slot % HipCollisionSearchTileWidth;
    return {
            {tile.separationX[lane], tile.separationY[lane],
             tile.separationZ[lane]},
            {tile.impulseNormalX[lane], tile.impulseNormalY[lane],
             tile.impulseNormalZ[lane]},
            {tile.contactPointX[lane], tile.contactPointY[lane],
             tile.contactPointZ[lane]},
            tile.materialA[lane],
            tile.materialB[lane],
            tile.sphereMergePrimary[lane],
            {tile.extraNegatedX[lane], tile.extraNegatedY[lane],
             tile.extraNegatedZ[lane]},
            tile.movingShapeIndex[lane],
            tile.staticSurfaceIndex[lane],
            tile.staticActorIndex[lane],
    };
}

__device__ inline HipCollision &ShapeCollisionAt(
        HipCollisionScratch &scratch,
        std::uint32_t index) {
    return scratch.shapeCollisions[index];
}

__device__ inline const HipCollision &ShapeCollisionAt(
        const HipCollisionScratch &scratch,
        std::uint32_t index) {
    return scratch.shapeCollisions[index];
}

__device__ inline HipCollisionSearchReference ShapeCollisionAt(
        HipCollisionSearchScratch &scratch,
        std::uint32_t index) {
    const std::uint32_t tileStride =
            (scratch.stride +
             HipCollisionSearchTileWidth - 1u) /
            HipCollisionSearchTileWidth;
    HipCollisionSearchTile &tile =
            scratch.shapeCollisionStorage[
                    static_cast<std::uint64_t>(index) * tileStride +
                    scratch.slot / HipCollisionSearchTileWidth];
    const std::uint32_t lane =
            scratch.slot % HipCollisionSearchTileWidth;
    return {
            {tile.separationX[lane], tile.separationY[lane],
             tile.separationZ[lane]},
            {tile.impulseNormalX[lane], tile.impulseNormalY[lane],
             tile.impulseNormalZ[lane]},
            {tile.contactPointX[lane], tile.contactPointY[lane],
             tile.contactPointZ[lane]},
            tile.materialA[lane],
            tile.materialB[lane],
            tile.sphereMergePrimary[lane],
            {tile.extraNegatedX[lane], tile.extraNegatedY[lane],
             tile.extraNegatedZ[lane]},
            tile.movingShapeIndex[lane],
            tile.staticSurfaceIndex[lane],
            tile.staticActorIndex[lane],
    };
}

__device__ inline HipCollisionSearchConstReference ShapeCollisionAt(
    const HipCollisionSearchScratch &scratch,
        std::uint32_t index) {
    const std::uint32_t tileStride =
            (scratch.stride +
             HipCollisionSearchTileWidth - 1u) /
            HipCollisionSearchTileWidth;
    const HipCollisionSearchTile &tile =
            scratch.shapeCollisionStorage[
                    static_cast<std::uint64_t>(index) * tileStride +
                    scratch.slot / HipCollisionSearchTileWidth];
    const std::uint32_t lane =
            scratch.slot % HipCollisionSearchTileWidth;
    return {
            {tile.separationX[lane], tile.separationY[lane],
             tile.separationZ[lane]},
            {tile.impulseNormalX[lane], tile.impulseNormalY[lane],
             tile.impulseNormalZ[lane]},
            {tile.contactPointX[lane], tile.contactPointY[lane],
             tile.contactPointZ[lane]},
            tile.materialA[lane],
            tile.materialB[lane],
            tile.sphereMergePrimary[lane],
            {tile.extraNegatedX[lane], tile.extraNegatedY[lane],
             tile.extraNegatedZ[lane]},
            tile.movingShapeIndex[lane],
            tile.staticSurfaceIndex[lane],
            tile.staticActorIndex[lane],
    };
}

__device__ inline GmVec3 &ReplacementOverflowAt(
        HipCollisionScratch &scratch,
        std::uint32_t index) {
    HipCollision &storage =
            ShapeCollisionAt(scratch, index >> 1u);
    return (index & 1u) == 0u
            ? storage.extraNegated
            : storage.contactPoint;
}

__device__ inline const GmVec3 &ReplacementOverflowAt(
        const HipCollisionScratch &scratch,
        std::uint32_t index) {
    const HipCollision &storage =
            ShapeCollisionAt(scratch, index >> 1u);
    return (index & 1u) == 0u
            ? storage.extraNegated
            : storage.contactPoint;
}

__device__ inline HipCollisionSearchVectorReference
ReplacementOverflowAt(
        HipCollisionSearchScratch &scratch,
        std::uint32_t index) {
    const HipCollisionSearchReference storage =
            ShapeCollisionAt(scratch, index >> 1u);
    return (index & 1u) == 0u
            ? storage.extraNegated
            : storage.contactPoint;
}

__device__ inline HipCollisionSearchConstVectorReference
ReplacementOverflowAt(
        const HipCollisionSearchScratch &scratch,
        std::uint32_t index) {
    const HipCollisionSearchConstReference storage =
            ShapeCollisionAt(scratch, index >> 1u);
    return (index & 1u) == 0u
            ? storage.extraNegated
            : storage.contactPoint;
}

template<typename Scratch>
__device__ inline void CaptureReplacementOverflow(
        const Scratch &scratch,
        HipFixedArray<
                GmVec3,
                HipCollisionReplacementOverflowCapacity>
                &destination) {
    const std::uint32_t previousCount = destination.count;
    destination.count = scratch.replacementOverflowCount;
    for (std::uint32_t index = 0u;
         index < destination.count; ++index) {
        destination.values[index] =
                ReplacementOverflowAt(scratch, index);
    }
    for (std::uint32_t index = destination.count;
         index < previousCount; ++index) {
        destination.values[index] = {};
    }
}

__device__ inline GmIso4 &ShapeWorldAt(
        HipCollisionSearchScratch &scratch,
        std::uint32_t traversal) {
    return scratch.shapeWorldStorage[
            static_cast<std::uint64_t>(traversal) *
                    scratch.stride +
            scratch.slot];
}

__device__ inline const GmIso4 &ShapeWorldAt(
        const HipCollisionSearchScratch &scratch,
        std::uint32_t traversal) {
    return scratch.shapeWorldStorage[
            static_cast<std::uint64_t>(traversal) *
                    scratch.stride +
            scratch.slot];
}

// The unified moving bounds occupy the first shape pose slot: the cached
// broad phase recomputes shape poses instead of storing them.
__device__ inline GmBoxAligned UnifiedMovingBoundsAt(
        const HipCollisionSearchScratch &scratch) {
    GmBoxAligned result;
    memory::CopyBytes<sizeof(result)>(
            &result,
            &scratch.shapeWorldStorage[scratch.slot]);
    return result;
}

__device__ inline void StoreUnifiedMovingBounds(
        HipCollisionSearchScratch &scratch,
        const GmBoxAligned &value) {
    memory::CopyBytes<sizeof(value)>(
            &scratch.shapeWorldStorage[scratch.slot],
            &value);
}

__device__ inline GmBoxAligned &MovingBoundsAt(
        HipCollisionSearchScratch &scratch,
        std::uint32_t traversal) {
    return scratch.movingBoundsStorage[
            static_cast<std::uint64_t>(traversal) *
                    scratch.stride +
            scratch.slot];
}

__device__ inline const GmBoxAligned &MovingBoundsAt(
        const HipCollisionSearchScratch &scratch,
        std::uint32_t traversal) {
    return scratch.movingBoundsStorage[
            static_cast<std::uint64_t>(traversal) *
                    scratch.stride +
            scratch.slot];
}

__device__ inline HipCollisionSurfaceHit &SurfaceHitAt(
        HipCollisionSearchScratch &scratch,
        std::uint32_t index) {
    return scratch.surfaceHitStorage[
            static_cast<std::uint64_t>(index) *
                    scratch.stride +
            scratch.slot];
}

__device__ inline HipCollisionMeshRange &MeshRangeAt(
        HipCollisionSearchScratch &scratch,
        std::uint32_t index) {
    return scratch.meshRangeStorage[
            static_cast<std::uint64_t>(index) *
                    scratch.stride +
            scratch.slot];
}

__device__ inline const HipCollisionMeshRange &MeshRangeAt(
        const HipCollisionSearchScratch &scratch,
        std::uint32_t index) {
    return scratch.meshRangeStorage[
            static_cast<std::uint64_t>(index) *
                    scratch.stride +
            scratch.slot];
}

__device__ inline std::uint32_t &MeshCellAt(
        HipCollisionSearchScratch &scratch,
        std::uint32_t index) {
    return scratch.meshCellStorage[
            static_cast<std::uint64_t>(index) *
                    scratch.stride +
            scratch.slot];
}

__device__ inline const std::uint32_t &MeshCellAt(
        const HipCollisionSearchScratch &scratch,
        std::uint32_t index) {
    return scratch.meshCellStorage[
            static_cast<std::uint64_t>(index) *
                    scratch.stride +
            scratch.slot];
}

__device__ inline HipCollision &OrderedCollisionAt(
        HipCollisionScratch &scratch,
        std::uint32_t index) {
    return CollisionAt(scratch, index);
}

__device__ inline HipCollisionSearchReference OrderedCollisionAt(
        HipCollisionSearchScratch &scratch,
        std::uint32_t index) {
    return CollisionAt(
            scratch,
            scratch.responseOrderStorage[
                static_cast<std::uint64_t>(index) *
                            scratch.stride +
                    scratch.slot]);
}

// Contacts that are kept in another form (twin/fv/twin_script_car.cuh).
template <typename Contacts>
__device__ inline auto OrderedCollisionAt(
        const Contacts &contacts,
        std::uint32_t index) -> decltype(contacts.Ordered(index)) {
    return contacts.Ordered(index);
}

__device__ inline void InitializeResponseOrder(
        HipCollisionScratch &) {}

__device__ inline void InitializeResponseOrder(
        HipCollisionSearchScratch &scratch) {
    for (std::uint32_t index = 0u;
         index < scratch.collisionCount; ++index) {
        scratch.responseOrderStorage[
                static_cast<std::uint64_t>(index) *
                        scratch.stride +
                scratch.slot] =
                static_cast<std::uint16_t>(index);
    }
}

__device__ inline void SwapOrdered(
        HipCollisionScratch &scratch,
        std::uint32_t left,
        std::uint32_t right) {
    const HipCollision temporary =
            CollisionAt(scratch, left);
    CollisionAt(scratch, left) =
            CollisionAt(scratch, right);
    CollisionAt(scratch, right) = temporary;
}

__device__ inline void SwapOrdered(
        HipCollisionSearchScratch &scratch,
        std::uint32_t left,
        std::uint32_t right) {
    std::uint16_t &leftIndex =
            scratch.responseOrderStorage[
                    static_cast<std::uint64_t>(left) *
                            scratch.stride +
                    scratch.slot];
    std::uint16_t &rightIndex =
            scratch.responseOrderStorage[
                    static_cast<std::uint64_t>(right) *
                            scratch.stride +
                    scratch.slot];
    const std::uint16_t temporary = leftIndex;
    leftIndex = rightIndex;
    rightIndex = temporary;
}

template <bool TrackDiagnostics, typename Scratch>
__device__ inline void Clear(Scratch &scratch) {
    scratch.collisionCount = 0u;
    scratch.shapeCollisionCount = 0u;
    if constexpr (TrackDiagnostics) {
        scratch.accelerationCellVisits = 0u;
        scratch.accelerationSurfaceVisits = 0u;
        scratch.meshCellVisits = 0u;
        scratch.meshCellIntersections = 0u;
        scratch.meshTriangleCells = 0u;
        scratch.triangleTests = 0u;
        scratch.triangleHits = 0u;
        scratch.firstVisitedShape = UINT32_MAX;
        scratch.firstVisitedSurface = UINT32_MAX;
    }
    scratch.overflow = false;
    scratch.overflowReason = OverflowReason::None;
    scratch.contactBlocks.count = 0u;
}

template <typename Scratch>
__device__ inline std::uint32_t AddShape(
        Scratch &scratch) {
    if (scratch.shapeCollisionCount >=
        ShapeCollisionCapacity) {
        scratch.overflow = true;
        scratch.overflowReason =
                OverflowReason::ShapeCollisionCapacity;
        return UINT32_MAX;
    }
    const std::uint32_t result = scratch.shapeCollisionCount++;
    ShapeCollisionAt(scratch, result).sphereMergePrimary = false;
    return result;
}

template <typename Scratch, typename Collision>
__device__ inline void AddMain(
        Scratch &scratch,
        const Collision &value) {
    if (scratch.collisionCount >= CollisionCapacity) {
        scratch.overflow = true;
        scratch.overflowReason = OverflowReason::CollisionCapacity;
        return;
    }
    decltype(auto) destination =
            CollisionAt(scratch, scratch.collisionCount++);
    destination.separation = value.separation;
    destination.impulseNormal = value.impulseNormal;
    destination.contactPoint = value.contactPoint;
    destination.materialA = value.materialA;
    destination.materialB = value.materialB;
    destination.sphereMergePrimary = value.sphereMergePrimary;
    destination.extraNegated = value.extraNegated;
    destination.movingShapeIndex = value.movingShapeIndex;
    destination.staticSurfaceIndex = value.staticSurfaceIndex;
    destination.staticActorIndex = value.staticActorIndex;
}

template<typename T>
__device__ inline const T *SceneSection(
        const HipPackedSceneHeader *scene,
        const HipSceneSection &section) {
    const auto *base =
            reinterpret_cast<const std::byte *>(scene);
    return reinterpret_cast<const T *>(
            base + section.offset);
}

__device__ __forceinline__ float Dot(
        GmVec3 left, GmVec3 right) {
    const float xy = left.x * right.x + left.y * right.y;
    return xy + left.z * right.z;
}

__device__ inline GmVec3 Add(
        const GmVec3 &left, const GmVec3 &right) {
    return {
            left.x + right.x,
            left.y + right.y,
            left.z + right.z,
    };
}

__device__ inline GmVec3 Subtract(
        const GmVec3 &left, const GmVec3 &right) {
    return {
            left.x - right.x,
            left.y - right.y,
            left.z - right.z,
    };
}

__device__ inline GmVec3 Scale(
        const GmVec3 &value, float scale) {
    return {
            value.x * scale,
            value.y * scale,
            value.z * scale,
    };
}

__device__ inline GmVec3 Negate(const GmVec3 &value) {
    return {-value.x, -value.y, -value.z};
}

__device__ inline GmVec3 Cross(
        const GmVec3 &left, const GmVec3 &right) {
    return {
            left.y * right.z - left.z * right.y,
            left.z * right.x - left.x * right.z,
            left.x * right.y - left.y * right.x,
    };
}

__device__ inline GmVec3 Normalize(
        const GmVec3 &value, float epsilonSquared) {
    GmVec3 result = value;
    const float lengthSquared = Dot(result, result);
    if (epsilonSquared < lengthSquared) {
        result = Scale(
                result, exact::Divide(
                                1.0f, exact::Sqrt(lengthSquared)));
    }
    return result;
}

__device__ inline GmVec3 TransformDirection(
        const GmMat3 &matrix, const GmVec3 &direction) {
    return {
            (matrix.basisX.x * direction.x +
             matrix.basisY.x * direction.y) +
                    matrix.basisZ.x * direction.z,
            (matrix.basisX.y * direction.x +
             matrix.basisY.y * direction.y) +
                    matrix.basisZ.y * direction.z,
            (matrix.basisX.z * direction.x +
             matrix.basisY.z * direction.y) +
                    matrix.basisZ.z * direction.z,
    };
}

__device__ inline GmVec3 TransformPoint(
        const GmIso4 &transform, const GmVec3 &point) {
    return Add(
            TransformDirection(transform.rotation, point),
            transform.translation);
}

__device__ inline GmMat3 Compose(
        const GmMat3 &first, const GmMat3 &second) {
    return {
            TransformDirection(second, first.basisX),
            TransformDirection(second, first.basisY),
            TransformDirection(second, first.basisZ),
    };
}

__device__ inline GmMat3 Transpose(const GmMat3 &matrix) {
    return {
            {matrix.basisX.x, matrix.basisY.x,
             matrix.basisZ.x},
            {matrix.basisX.y, matrix.basisY.y,
             matrix.basisZ.y},
            {matrix.basisX.z, matrix.basisY.z,
             matrix.basisZ.z},
    };
}

__device__ inline GmIso4 Inverse(const GmIso4 &transform) {
    const GmMat3 inverseRotation =
            Transpose(transform.rotation);
    return {
            inverseRotation,
            TransformDirection(
                    inverseRotation,
                    Negate(transform.translation)),
    };
}

__device__ inline GmIso4 Compose(
        const GmIso4 &first, const GmIso4 &second) {
    return {
            Compose(first.rotation, second.rotation),
            TransformPoint(second, first.translation),
    };
}

__device__ inline GmIso4 MultInverse(
        const GmIso4 &transform, const GmIso4 &right) {
    return Compose(transform, Inverse(right));
}

__device__ inline GmIso4 DiagonalTransform(
        const GmVec3 &scale, const GmVec3 &translation) {
    return {
            {{scale.x, 0.0f, 0.0f},
             {0.0f, scale.y, 0.0f},
             {0.0f, 0.0f, scale.z}},
            translation,
    };
}

__device__ inline void ScaleRows(
        GmIso4 &transform, const GmVec3 &scale) {
    transform.rotation.basisX.x =
            scale.x * transform.rotation.basisX.x;
    transform.rotation.basisY.x =
            transform.rotation.basisY.x * scale.x;
    transform.rotation.basisZ.x =
            scale.x * transform.rotation.basisZ.x;
    transform.translation.x *= scale.x;
    transform.rotation.basisX.y =
            scale.y * transform.rotation.basisX.y;
    transform.rotation.basisY.y =
            transform.rotation.basisY.y * scale.y;
    transform.rotation.basisZ.y =
            scale.y * transform.rotation.basisZ.y;
    transform.translation.y *= scale.y;
    transform.rotation.basisX.z =
            scale.z * transform.rotation.basisX.z;
    transform.rotation.basisY.z =
            transform.rotation.basisY.z * scale.z;
    transform.rotation.basisZ.z =
            scale.z * transform.rotation.basisZ.z;
    transform.translation.z *= scale.z;
}

__device__ inline GmBoxAligned TransformBox(
        const GmBoxAligned &box, const GmIso4 &transform) {
    return {
            TransformPoint(transform, box.center),
            {
                    (fabsf(transform.rotation.basisX.x) *
                                     box.halfExtents.x +
                     fabsf(transform.rotation.basisY.x) *
                                     box.halfExtents.y) +
                            fabsf(transform.rotation.basisZ.x) *
                                    box.halfExtents.z,
                    (fabsf(transform.rotation.basisX.y) *
                                     box.halfExtents.x +
                     fabsf(transform.rotation.basisY.y) *
                                     box.halfExtents.y) +
                            fabsf(transform.rotation.basisZ.y) *
                                    box.halfExtents.z,
                    (fabsf(transform.rotation.basisX.z) *
                                     box.halfExtents.x +
                     fabsf(transform.rotation.basisY.z) *
                                     box.halfExtents.y) +
                            fabsf(transform.rotation.basisZ.z) *
                                    box.halfExtents.z,
            },
    };
}

__device__ inline bool BoundsIntersect(
        const GmBoxAligned &query,
        const GmBoxAligned &candidate) {
    if (candidate.halfExtents.z + query.halfExtents.z <
        fabsf(candidate.center.z - query.center.z)) {
        return false;
    }
    if (candidate.halfExtents.y + query.halfExtents.y <
        fabsf(candidate.center.y - query.center.y)) {
        return false;
    }
    return !(candidate.halfExtents.x + query.halfExtents.x <
             fabsf(candidate.center.x - query.center.x));
}

__device__ inline bool BoundsContain(
        const GmBoxAligned &outer,
        const GmBoxAligned &inner) {
    constexpr float FloatEpsilon =
            1.1920928955078125e-7f;
    const float slack =
            8.0f * FloatEpsilon *
            (1.0f +
             fabsf(outer.center.x) +
             fabsf(outer.center.y) +
             fabsf(outer.center.z) +
             fabsf(inner.center.x) +
             fabsf(inner.center.y) +
             fabsf(inner.center.z) +
             outer.halfExtents.x +
             outer.halfExtents.y +
             outer.halfExtents.z +
             inner.halfExtents.x +
             inner.halfExtents.y +
             inner.halfExtents.z);
    return fabsf(inner.center.x - outer.center.x) +
                           inner.halfExtents.x + slack <=
                    outer.halfExtents.x &&
            fabsf(inner.center.y - outer.center.y) +
                            inner.halfExtents.y + slack <=
                    outer.halfExtents.y &&
            fabsf(inner.center.z - outer.center.z) +
                            inner.halfExtents.z + slack <=
                    outer.halfExtents.z;
}

__device__ inline GmBoxAligned ExpandBoundsAlong(
        const GmBoxAligned &bounds,
        const GmVec3 &travel,
        float margin) {
    return {
            {
                    bounds.center.x + travel.x * 0.5f,
                    bounds.center.y + travel.y * 0.5f,
                    bounds.center.z + travel.z * 0.5f,
            },
            {
                    bounds.halfExtents.x +
                            fabsf(travel.x) * 0.5f + margin,
                    bounds.halfExtents.y +
                            fabsf(travel.y) * 0.5f + margin,
                    bounds.halfExtents.z +
                            fabsf(travel.z) * 0.5f + margin,
            },
    };
}

__device__ inline void ExpandBoundsForRounding(
        GmBoxAligned &bounds) {
    constexpr float FloatEpsilon =
            1.1920928955078125e-7f;
    const float margin =
            16.0f * FloatEpsilon *
            (1.0f +
             fabsf(bounds.center.x) +
             fabsf(bounds.center.y) +
             fabsf(bounds.center.z) +
             bounds.halfExtents.x +
             bounds.halfExtents.y +
             bounds.halfExtents.z);
    bounds.halfExtents.x += margin;
    bounds.halfExtents.y += margin;
    bounds.halfExtents.z += margin;
}

__device__ inline std::uint16_t LocalMaterialIndex(
        GmLocalMaterialIndex value) {
    return value.Index();
}

__device__ inline std::uint32_t SurfaceMaterial(
        const HipPackedSceneHeader *scene,
        const HipSceneSurface &surface,
        GmLocalMaterialIndex local) {
    const std::uint32_t *materials =
            SceneSection<std::uint32_t>(
                    scene, scene->materials);
    const std::uint32_t index = LocalMaterialIndex(local);
    return index < surface.materialCount
            ? materials[surface.firstMaterial + index]
            : static_cast<std::uint32_t>(
                      EPlugSurfaceMaterialId_Concrete);
}

__device__ inline GmVec3 TransformEllipsoidNormal(
        const GmVec3 &normal, const GmMat3 &rotation) {
    return {
            (rotation.basisX.x * normal.x +
             rotation.basisY.x * normal.y) +
                    rotation.basisZ.x * normal.z,
            (rotation.basisX.y * normal.x +
             rotation.basisY.y * normal.y) +
                    rotation.basisZ.y * normal.z,
            (rotation.basisX.z * normal.x +
             rotation.basisY.z * normal.y) +
                    rotation.basisZ.z * normal.z,
    };
}

template <typename Scratch>
struct UnitSphereTriangleQuery {
    Scratch &scratch;
    GmVec3 center{};
    float radius = 1.0f;
    GmVec3 triangleNormal{};

    __device__ std::uint32_t AddCollision(void) {
        const std::uint32_t index = AddShape(scratch);
        if (index == UINT32_MAX) return UINT32_MAX;
        return index;
    }

    __device__ int EmitFeature(
            const GmVec3 &point,
            float minimumDistanceSquared,
            bool requireContainment) {
        const GmVec3 toCenter = Subtract(center, point);
        const float distanceSquared = Dot(toCenter, toCenter);
        if ((requireContainment &&
             radius * radius < distanceSquared) ||
            !(minimumDistanceSquared < distanceSquared)) {
            return 0;
        }
        const float distance = exact::Sqrt(distanceSquared);
        const float inverse = exact::Divide(1.0f, distance);
        const GmVec3 normal = Scale(toCenter, inverse);
        const GmVec3 penetration = Scale(
                toCenter, (distance - radius) * inverse);
        const std::uint32_t collisionIndex = AddCollision();
        if (collisionIndex == UINT32_MAX) return 0;
        decltype(auto) collision =
                ShapeCollisionAt(scratch, collisionIndex);
        collision.impulseNormal = normal;
        collision.separation = Scale(
                triangleNormal,
                Dot(penetration, triangleNormal));
        collision.contactPoint = point;
        collision.extraNegated = triangleNormal;
        return 1;
    }

    __device__ int EmitEndpointB(
            const GmVec3 &point, float minimumDistance) {
        const GmVec3 toCenter = Subtract(center, point);
        const float distanceSquared = Dot(toCenter, toCenter);
        const float distance = exact::Sqrt(distanceSquared);
        if (radius * radius < distance ||
            !(minimumDistance < distance)) {
            return 0;
        }
        const float endpointDistance = exact::Sqrt(distance);
        const float inverse = exact::Divide(1.0f, endpointDistance);
        const GmVec3 normal = Scale(toCenter, inverse);
        const GmVec3 penetration = Scale(
                toCenter,
                (endpointDistance - radius) * inverse);
        const std::uint32_t collisionIndex = AddCollision();
        if (collisionIndex == UINT32_MAX) return 0;
        decltype(auto) collision =
                ShapeCollisionAt(scratch, collisionIndex);
        collision.impulseNormal = normal;
        collision.separation = Scale(
                triangleNormal,
                Dot(penetration, triangleNormal));
        collision.contactPoint = point;
        collision.extraNegated = triangleNormal;
        return 1;
    }

    __device__ int Collide(const GmVec3 vertices[3]) {
        const float planeDistance = Dot(
                Subtract(center, vertices[0]), triangleNormal);
        if (radius < planeDistance || planeDistance < 0.0f) {
            return 0;
        }
        const float edgeReach = exact::Sqrt(
                radius * radius -
                planeDistance * planeDistance);
        const GmVec3 projected = Add(
                center,
                Scale(triangleNormal, -planeDistance));
        for (std::uint32_t edge = 0u; edge < 3u; ++edge) {
            const std::uint32_t next =
                    edge == 2u ? 0u : edge + 1u;
            const GmVec3 start = vertices[edge];
            const GmVec3 end = vertices[next];
            const GmVec3 direction = Normalize(
                    Subtract(end, start),
                    DirectionEpsilonSquared);
            const GmVec3 edgeNormal =
                    Cross(direction, triangleNormal);
            const float edgeDistance = Dot(
                    Subtract(projected, start), edgeNormal);
            if (edgeReach < edgeDistance) return 0;
            if (edgeDistance > 0.0f) {
                const float fromStart = Dot(
                        Subtract(projected, start), direction);
                if (fromStart < 0.0f) {
                    return EmitFeature(
                            start, DirectionEpsilonSquared, true);
                }
                const float fromEnd = Dot(
                        Subtract(projected, end), direction);
                if (!(0.0f < fromEnd)) {
                    return EmitFeature(
                            Add(projected,
                                Scale(edgeNormal, -edgeDistance)),
                            CollisionDistance, false);
                }
                return EmitEndpointB(
                        end, DirectionEpsilonSquared);
            }
        }
        if (planeDistance > 0.0f) {
            const std::uint32_t collisionIndex = AddCollision();
            if (collisionIndex == UINT32_MAX) return 0;
            decltype(auto) collision =
                    ShapeCollisionAt(scratch, collisionIndex);
            collision.impulseNormal = triangleNormal;
            collision.separation = Scale(
                    triangleNormal, planeDistance - radius);
            collision.contactPoint = projected;
            collision.sphereMergePrimary = true;
            collision.extraNegated = triangleNormal;
            return 1;
        }
        return 0;
    }
};

template <typename Scratch>
__device__ inline void TransformNewCollisions(
        Scratch &scratch,
        std::uint32_t firstNew,
        const GmIso4 &contactToWorld,
        const GmIso4 &normalToWorld,
        std::uint32_t materialA,
        std::uint32_t materialB,
        std::uint32_t movingShapeIndex,
        std::uint32_t staticSurfaceIndex,
        std::uint32_t staticActorIndex) {
    for (std::uint32_t index = firstNew;
         index < scratch.shapeCollisionCount; ++index) {
        decltype(auto) collision =
                ShapeCollisionAt(scratch, index);
        collision.materialA = materialA;
        collision.materialB = materialB;
        collision.movingShapeIndex = movingShapeIndex;
        collision.staticSurfaceIndex = staticSurfaceIndex;
        collision.staticActorIndex = staticActorIndex;
        collision.contactPoint = TransformPoint(
                contactToWorld, collision.contactPoint);
        collision.impulseNormal = Normalize(
                TransformEllipsoidNormal(
                        collision.impulseNormal,
                        normalToWorld.rotation),
                DirectionEpsilonSquared);
        collision.separation = TransformDirection(
                contactToWorld.rotation, collision.separation);
    }
}

template <
        bool TrackDiagnostics,
        bool UseMeshCellCache = false,
        typename Scratch>
__device__ inline int SphereMesh(
        const HipPackedSceneHeader *scene,
        const HipPackedStaticConfigurationHeader *configuration,
        const HipSceneSurface &surface,
        std::uint32_t surfaceIndex,
        std::uint32_t actorIndex,
        const HipVehicleCollisionShape &shape,
        std::uint32_t shapeIndex,
        const GmIso4 &shapeWorld,
        Scratch &scratch,
        std::uint32_t cachedCellFirst = 0u,
        std::uint32_t cachedCellCount = 0u) {
    const float radius = shape.localBounds.halfExtents.y;
    const GmIso4 sphereToMesh =
            Compose(shapeWorld, surface.worldToLocal);
    const GmBoxAligned sphereBox = TransformBox(
            {{0.0f, 0.0f, 0.0f}, {radius, radius, radius}},
            sphereToMesh);
    const GmVec3 sphereCenterMesh = sphereToMesh.translation;
    if constexpr (TrackDiagnostics) {
        if (scratch.firstVisitedSurface == UINT32_MAX) {
            scratch.firstVisitedShape = shape.archiveOrder;
            scratch.firstVisitedSurface = surfaceIndex;
            scratch.firstShapeWorld = shapeWorld;
            scratch.firstEllipsoidBox = sphereBox;
            scratch.firstSurfaceWorldBounds = surface.worldBounds;
        }
    }
    const GmVec3 *vertices =
            SceneSection<GmVec3>(scene, scene->vertices);
    const HipSceneTriangle *triangles =
            SceneSection<HipSceneTriangle>(
                    scene, scene->triangles);
    const HipSceneOctreeCell *cells =
            SceneSection<HipSceneOctreeCell>(
                    scene, scene->octreeCells);
    int hit = 0;
    std::uint32_t cell = 0u;
    std::uint32_t cachedCell = 0u;
    while (UseMeshCellCache
                   ? cachedCell < cachedCellCount
                   : cell < surface.octreeCellCount) {
        if constexpr (TrackDiagnostics) {
            ++scratch.meshCellVisits;
        }
        std::uint32_t cellIndex = cell;
        if constexpr (UseMeshCellCache) {
            cellIndex = MeshCellAt(
                    scratch, cachedCellFirst + cachedCell);
            ++cachedCell;
        }
        const HipSceneOctreeCell &entry =
                cells[surface.firstOctreeCell + cellIndex];
        if (!BoundsIntersect(sphereBox, entry.bounds)) {
            if constexpr (!UseMeshCellCache) {
                cell += entry.subtreeEntryCount;
            }
            continue;
        }
        if constexpr (TrackDiagnostics) {
            ++scratch.meshCellIntersections;
        }
        if constexpr (!UseMeshCellCache) {
            ++cell;
            if (!entry.containsTriangle ||
                entry.triangleIndex >= surface.triangleCount) {
                continue;
            }
        }
        if constexpr (TrackDiagnostics) {
            ++scratch.meshTriangleCells;
            ++scratch.triangleTests;
        }
        const HipSceneTriangle &triangle =
                triangles[surface.firstTriangle +
                          entry.triangleIndex];
        const GmVec3 triangleVertices[3] = {
                vertices[surface.firstVertex +
                         triangle.vertexIndices[0]],
                vertices[surface.firstVertex +
                         triangle.vertexIndices[1]],
                vertices[surface.firstVertex +
                         triangle.vertexIndices[2]],
        };
        const std::uint32_t firstNew =
                scratch.shapeCollisionCount;
        UnitSphereTriangleQuery<Scratch> query{
                scratch,
                sphereCenterMesh,
                radius,
                triangle.normal,
        };
        if (query.Collide(triangleVertices)) {
            if constexpr (TrackDiagnostics) {
                ++scratch.triangleHits;
            }
            const std::uint32_t materialA =
                    shape.wheelIndex != UINT32_MAX &&
                                    configuration->tuning.
                                                    contactResponse.
                                            singleMaterial <
                                            EPlugSurfaceMaterialId_Count
                    ? static_cast<std::uint32_t>(
                              configuration->tuning.
                                      contactResponse.
                                      singleMaterial)
                    : shape.surfaceMaterial;
            const std::uint32_t materialB =
                    SurfaceMaterial(
                            scene, surface,
                            triangle.material);
            for (std::uint32_t index = firstNew;
                 index < scratch.shapeCollisionCount; ++index) {
                decltype(auto) collision =
                        ShapeCollisionAt(scratch, index);
                collision.materialA = materialA;
                collision.materialB = materialB;
                collision.movingShapeIndex = shapeIndex;
                collision.staticSurfaceIndex = surfaceIndex;
                collision.staticActorIndex = actorIndex;
                collision.impulseNormal = TransformDirection(
                        surface.localToWorld.rotation,
                        collision.impulseNormal);
                collision.separation = TransformDirection(
                        surface.localToWorld.rotation,
                        collision.separation);
                collision.contactPoint = TransformPoint(
                        surface.localToWorld,
                        collision.contactPoint);
            }
            hit = 1;
        }
        if (scratch.overflow) return hit;
    }
    return hit;
}

template <
        bool TrackDiagnostics,
        bool UseMeshCellCache = false,
        typename Scratch>
__device__ inline int EllipsoidMesh(
        const HipPackedSceneHeader *scene,
        const HipPackedStaticConfigurationHeader *configuration,
        const HipSceneSurface &surface,
        std::uint32_t surfaceIndex,
        std::uint32_t actorIndex,
        const HipVehicleCollisionShape &shape,
        std::uint32_t shapeIndex,
        const GmIso4 &shapeWorld,
        Scratch &scratch,
        std::uint32_t cachedCellFirst = 0u,
        std::uint32_t cachedCellCount = 0u) {
    const GmVec3 radii = shape.localBounds.halfExtents;
    const GmVec3 inverseRadii = {
            exact::Divide(1.0f, radii.x),
            exact::Divide(1.0f, radii.y),
            exact::Divide(1.0f, radii.z),
    };
    const GmIso4 ellipsoidToMesh =
            Compose(shapeWorld, surface.worldToLocal);
    const GmBoxAligned ellipsoidBox = TransformBox(
            {{0.0f, 0.0f, 0.0f}, radii},
            ellipsoidToMesh);
    if constexpr (TrackDiagnostics) {
        if (scratch.firstVisitedSurface == UINT32_MAX) {
            scratch.firstVisitedShape = shape.archiveOrder;
            scratch.firstVisitedSurface = surfaceIndex;
            scratch.firstShapeWorld = shapeWorld;
            scratch.firstEllipsoidBox = ellipsoidBox;
            scratch.firstSurfaceWorldBounds = surface.worldBounds;
        }
    }
    const GmIso4 meshToEllipsoid = Inverse(ellipsoidToMesh);
    GmIso4 meshToUnit = meshToEllipsoid;
    ScaleRows(meshToUnit, inverseRadii);
    GmIso4 contactToWorld = DiagonalTransform(
            radii, {0.0f, 0.0f, 0.0f});
    contactToWorld =
            MultInverse(contactToWorld, meshToEllipsoid);
    contactToWorld =
            Compose(contactToWorld, surface.localToWorld);
    GmIso4 normalToWorld = DiagonalTransform(
            inverseRadii, {0.0f, 0.0f, 0.0f});
    normalToWorld =
            MultInverse(normalToWorld, meshToEllipsoid);
    normalToWorld =
            Compose(normalToWorld, surface.localToWorld);
    const GmVec3 *vertices =
            SceneSection<GmVec3>(scene, scene->vertices);
    const HipSceneTriangle *triangles =
            SceneSection<HipSceneTriangle>(
                    scene, scene->triangles);
    const HipSceneOctreeCell *cells =
            SceneSection<HipSceneOctreeCell>(
                    scene, scene->octreeCells);
    if constexpr (TrackDiagnostics) {
        if (scratch.firstVisitedSurface == surfaceIndex &&
            surface.octreeCellCount != 0u) {
            scratch.firstMeshRootBounds =
                    cells[surface.firstOctreeCell].bounds;
        }
    }
    std::uint32_t cell = 0u;
    std::uint32_t cachedCell = 0u;
    int hit = 0;
    while (UseMeshCellCache
                   ? cachedCell < cachedCellCount
                   : cell < surface.octreeCellCount) {
        if constexpr (TrackDiagnostics) {
            ++scratch.meshCellVisits;
        }
        std::uint32_t cellIndex = cell;
        if constexpr (UseMeshCellCache) {
            cellIndex = MeshCellAt(
                    scratch, cachedCellFirst + cachedCell);
            ++cachedCell;
        }
        const HipSceneOctreeCell &entry =
                cells[surface.firstOctreeCell + cellIndex];
        if (!BoundsIntersect(ellipsoidBox, entry.bounds)) {
            if constexpr (!UseMeshCellCache) {
                cell += entry.subtreeEntryCount;
            }
            continue;
        }
        if constexpr (TrackDiagnostics) {
            ++scratch.meshCellIntersections;
        }
        if constexpr (!UseMeshCellCache) {
            ++cell;
        }
        if constexpr (!UseMeshCellCache) {
            if (!entry.containsTriangle ||
                entry.triangleIndex >= surface.triangleCount) {
                continue;
            }
        }
        if constexpr (TrackDiagnostics) {
            ++scratch.meshTriangleCells;
        }
        const HipSceneTriangle &triangle =
                triangles[surface.firstTriangle +
                          entry.triangleIndex];
        if constexpr (TrackDiagnostics) {
            ++scratch.triangleTests;
        }
        const GmVec3 unitVertices[3] = {
                TransformPoint(
                        meshToUnit,
                        vertices[surface.firstVertex +
                                 triangle.vertexIndices[0]]),
                TransformPoint(
                        meshToUnit,
                        vertices[surface.firstVertex +
                                 triangle.vertexIndices[1]]),
                TransformPoint(
                        meshToUnit,
                        vertices[surface.firstVertex +
                                 triangle.vertexIndices[2]]),
        };
        const GmVec3 edge01 =
                Subtract(unitVertices[1], unitVertices[0]);
        const GmVec3 edge02 =
                Subtract(unitVertices[2], unitVertices[0]);
        const float normalX =
                edge02.z * edge01.y - edge02.y * edge01.z;
        const float normalY =
                edge01.z * edge02.x - edge02.z * edge01.x;
        const float normalZ =
                edge01.x * edge02.y - edge02.x * edge01.y;
        const float normalLengthSquared =
                (normalY * normalY + normalX * normalX) +
                normalZ * normalZ;
        if (!(normalLengthSquared >
              DirectionEpsilonSquared)) {
            continue;
        }
        const float normalLength =
                exact::Sqrt(normalLengthSquared);
        const float inverseNormalLength =
                exact::Divide(1.0f, normalLength);
        const GmVec3 triangleNormal = {
                normalX * inverseNormalLength,
                normalY * inverseNormalLength,
                inverseNormalLength * normalZ,
        };
        const std::uint32_t firstNew =
                scratch.shapeCollisionCount;
        UnitSphereTriangleQuery<Scratch> query{
                scratch,
                {},
                1.0f,
                triangleNormal,
        };
        if (query.Collide(unitVertices)) {
            if constexpr (TrackDiagnostics) {
                ++scratch.triangleHits;
            }
            TransformNewCollisions(
                    scratch, firstNew,
                    contactToWorld, normalToWorld,
                    shape.wheelIndex != UINT32_MAX &&
                                    configuration->tuning.
                                                    contactResponse.
                                            singleMaterial <
                                            EPlugSurfaceMaterialId_Count
                    ? static_cast<std::uint32_t>(
                              configuration->tuning.
                                      contactResponse.
                                      singleMaterial)
                    : shape.surfaceMaterial,
                    SurfaceMaterial(
                            scene, surface,
                            triangle.material),
                    shapeIndex,
                    surfaceIndex,
                    actorIndex);
            hit = 1;
        }
        if (scratch.overflow) return hit;
    }
    return hit;
}

#if 0
struct EllipsoidMeshContext {
    GmBoxAligned bounds;
    GmIso4 meshToUnit;
    GmIso4 contactToWorld;
    GmIso4 normalToWorld;
};

__device__ inline EllipsoidMeshContext PrepareEllipsoidMeshContext(
        const HipSceneSurface &surface,
        const HipVehicleCollisionShape &shape,
        const GmIso4 &shapeWorld) {
    const GmVec3 radii = shape.localBounds.halfExtents;
    const GmVec3 inverseRadii = {
            exact::Divide(1.0f, radii.x),
            exact::Divide(1.0f, radii.y),
            exact::Divide(1.0f, radii.z),
    };
    const GmIso4 ellipsoidToMesh =
            Compose(shapeWorld, surface.worldToLocal);
    const GmBoxAligned bounds = TransformBox(
            {{0.0f, 0.0f, 0.0f}, radii},
            ellipsoidToMesh);
    const GmIso4 meshToEllipsoid = Inverse(ellipsoidToMesh);
    GmIso4 meshToUnit = meshToEllipsoid;
    ScaleRows(meshToUnit, inverseRadii);
    GmIso4 contactToWorld = DiagonalTransform(
            radii, {0.0f, 0.0f, 0.0f});
    contactToWorld =
            MultInverse(contactToWorld, meshToEllipsoid);
    contactToWorld =
            Compose(contactToWorld, surface.localToWorld);
    GmIso4 normalToWorld = DiagonalTransform(
            inverseRadii, {0.0f, 0.0f, 0.0f});
    normalToWorld =
            MultInverse(normalToWorld, meshToEllipsoid);
    normalToWorld =
            Compose(normalToWorld, surface.localToWorld);
    return {
            bounds,
            meshToUnit,
            contactToWorld,
            normalToWorld,
    };
}

template<typename Scratch>
__device__ inline bool TestEllipsoidMeshTriangle(
        const EllipsoidMeshContext &context,
        const GmVec3 (&meshVertices)[3],
        std::uint32_t materialA,
        std::uint32_t materialB,
        std::uint32_t shapeIndex,
        std::uint32_t surfaceIndex,
        std::uint32_t actorIndex,
        Scratch &scratch) {
    const GmVec3 unitVertices[3] = {
            TransformPoint(context.meshToUnit, meshVertices[0]),
            TransformPoint(context.meshToUnit, meshVertices[1]),
            TransformPoint(context.meshToUnit, meshVertices[2]),
    };
    const GmVec3 edge01 =
            Subtract(unitVertices[1], unitVertices[0]);
    const GmVec3 edge02 =
            Subtract(unitVertices[2], unitVertices[0]);
    const float normalX =
            edge02.z * edge01.y - edge02.y * edge01.z;
    const float normalY =
            edge01.z * edge02.x - edge02.z * edge01.x;
    const float normalZ =
            edge01.x * edge02.y - edge02.x * edge01.y;
    const float normalLengthSquared =
            (normalY * normalY + normalX * normalX) +
            normalZ * normalZ;
    if (!(normalLengthSquared > DirectionEpsilonSquared)) {
        return false;
    }
    const float normalLength =
            exact::Sqrt(normalLengthSquared);
    const float inverseNormalLength =
            exact::Divide(1.0f, normalLength);
    const GmVec3 triangleNormal = {
            normalX * inverseNormalLength,
            normalY * inverseNormalLength,
            inverseNormalLength * normalZ,
    };
    const std::uint32_t firstNew =
            scratch.shapeCollisionCount;
    UnitSphereTriangleQuery<Scratch> query{
            scratch,
            {},
            1.0f,
            triangleNormal,
    };
    if (!query.Collide(unitVertices)) {
        return false;
    }
    TransformNewCollisions(
            scratch,
            firstNew,
            context.contactToWorld,
            context.normalToWorld,
            materialA,
            materialB,
            shapeIndex,
            surfaceIndex,
            actorIndex);
    return true;
}

__device__ inline void EllipsoidMeshPairCached(
        const HipPackedSceneHeader *scene,
        const HipPackedStaticConfigurationHeader *configuration,
        const HipSceneSurface &surface,
        std::uint32_t surfaceIndex,
        std::uint32_t actorIndex,
        const HipVehicleCollisionShape &firstShape,
        std::uint32_t firstShapeIndex,
        const GmIso4 &firstShapeWorld,
        const HipVehicleCollisionShape &secondShape,
        std::uint32_t secondShapeIndex,
        const GmIso4 &secondShapeWorld,
        HipCollisionSearchTile *primaryStorage,
        HipCollisionSearchTile *secondaryStorage,
        std::uint32_t *secondCollisionCount,
        HipCollisionSearchScratch &scratch,
        std::uint32_t cachedCellFirst,
        std::uint32_t cachedCellCount) {
    const EllipsoidMeshContext first =
            PrepareEllipsoidMeshContext(
                    surface, firstShape, firstShapeWorld);
    const EllipsoidMeshContext second =
            PrepareEllipsoidMeshContext(
                    surface, secondShape, secondShapeWorld);
    const GmVec3 *vertices =
            SceneSection<GmVec3>(scene, scene->vertices);
    const HipSceneTriangle *triangles =
            SceneSection<HipSceneTriangle>(
                    scene, scene->triangles);
    const HipSceneOctreeCell *cells =
            SceneSection<HipSceneOctreeCell>(
                    scene, scene->octreeCells);
    const std::uint32_t firstMaterial =
            firstShape.wheelIndex != UINT32_MAX &&
                            configuration->tuning.
                                            contactResponse.
                                    singleMaterial <
                                    EPlugSurfaceMaterialId_Count
                    ? static_cast<std::uint32_t>(
                              configuration->tuning.
                                      contactResponse.
                                      singleMaterial)
                    : firstShape.surfaceMaterial;
    const std::uint32_t secondMaterial =
            secondShape.wheelIndex != UINT32_MAX &&
                            configuration->tuning.
                                            contactResponse.
                                    singleMaterial <
                                    EPlugSurfaceMaterialId_Count
                    ? static_cast<std::uint32_t>(
                              configuration->tuning.
                                      contactResponse.
                                      singleMaterial)
                    : secondShape.surfaceMaterial;
    for (std::uint32_t cachedCell = 0u;
         cachedCell < cachedCellCount;
         ++cachedCell) {
        const std::uint32_t cellIndex = MeshCellAt(
                scratch, cachedCellFirst + cachedCell);
        const HipSceneOctreeCell &entry =
                cells[surface.firstOctreeCell + cellIndex];
        const bool firstIntersects =
                BoundsIntersect(first.bounds, entry.bounds);
        const bool secondIntersects =
                BoundsIntersect(second.bounds, entry.bounds);
        if (!firstIntersects && !secondIntersects) {
            continue;
        }
        const HipSceneTriangle &triangle =
                triangles[surface.firstTriangle +
                          entry.triangleIndex];
        const GmVec3 meshVertices[3] = {
                vertices[surface.firstVertex +
                         triangle.vertexIndices[0]],
                vertices[surface.firstVertex +
                         triangle.vertexIndices[1]],
                vertices[surface.firstVertex +
                         triangle.vertexIndices[2]],
        };
        const std::uint32_t materialB =
                SurfaceMaterial(
                        scene, surface, triangle.material);
        if (firstIntersects) {
            TestEllipsoidMeshTriangle(
                    first,
                    meshVertices,
                    firstMaterial,
                    materialB,
                    firstShapeIndex,
                    surfaceIndex,
                    actorIndex,
                    scratch);
        }
        if (secondIntersects) {
            const std::uint32_t firstCollisionCount =
                    scratch.shapeCollisionCount;
            scratch.shapeCollisionStorage = secondaryStorage;
            scratch.shapeCollisionCount =
                    *secondCollisionCount;
            TestEllipsoidMeshTriangle(
                    second,
                    meshVertices,
                    secondMaterial,
                    materialB,
                    secondShapeIndex,
                    surfaceIndex,
                    actorIndex,
                    scratch);
            *secondCollisionCount =
                    scratch.shapeCollisionCount;
            scratch.shapeCollisionStorage = primaryStorage;
            scratch.shapeCollisionCount =
                    firstCollisionCount;
        }
        if (scratch.overflow) {
            return;
        }
    }
}
#endif

// Preserve octree preorder while caching only triangle leaves. Each live
// shape still applies the authoritative bounds and triangle tests, so its
// contacts remain an ordered subset of this conservative union query.
struct MotionMath {
    __device__ static float Sin(float value) { return exact::Sin(value); }
    __device__ static float Cos(float value) { return exact::Cos(value); }
    __device__ static float Divide(float above, float below) {
        return exact::Divide(above, below);
    }
    __device__ static float FromDouble(double value) {
        return exact::FromDouble(value);
    }
    __device__ static float FromUnsignedInteger(std::uint32_t value) {
        return exact::FromUnsignedInteger(value);
    }
    __device__ static std::uint32_t TruncateToUint32Modulo(float value) {
        return exact::TruncateToUint32Modulo(value);
    }
};

__device__ inline bool Moves(
        const HipPackedSceneHeader *scene,
        std::uint32_t surfaceIndex) {
    return scene->movers.count != 0u &&
            SceneSection<HipSceneSurfaceMotion>(
                    scene, scene->surfaceMotions)[surfaceIndex].mover !=
                    HipSceneSurfaceMotion::Still;
}

// Where a moving block is (ReplayStaticCorpus::MoveTo).
template<typename Math = MotionMath>
__device__ __noinline__ GmIso4 MoverLocation(
        const HipPackedSceneHeader *scene,
        const HipSceneMover &mover,
        std::uint32_t clockMs) {
    return tmunlimiter_motion::MovedLocation<Math>(
            {SceneSection<tmunlimiter_motion::Key>(
                     scene, scene->motionKeys) + mover.firstKey,
             mover.keyCount, mover.wave},
            mover.blockLocation, clockMs);
}

// StaticSceneModel::BoostAxis of a surface that moves.
__device__ inline GmVec3 MovedBoostAxis(
        const HipPackedSceneHeader *scene,
        std::uint32_t surfaceIndex,
        std::uint32_t clockMs) {
    const HipSceneMover &mover = SceneSection<HipSceneMover>(
            scene, scene->movers)[SceneSection<HipSceneSurfaceMotion>(
            scene, scene->surfaceMotions)[surfaceIndex].mover];
    return Scale(MoverLocation(scene, mover, clockMs).rotation.basisZ,
                 mover.forwardLength);
}

// The same where scripts have put the block.
__device__ inline GmVec3 PlacedBoostAxis(
        const HipPackedSceneHeader *scene,
        std::uint32_t surfaceIndex,
        const GmIso4 &location) {
    return Scale(location.rotation.basisZ,
                 SceneSection<HipSceneMover>(scene, scene->movers)
                         [SceneSection<HipSceneSurfaceMotion>(
                                  scene, scene->surfaceMotions)[surfaceIndex]
                                  .mover]
                                 .forwardLength);
}

// The contacts of a shape of the car with a surface that moves, when its
// block is at `location`.
template<bool TrackDiagnostics, typename Scratch>
__device__ __forceinline__ Status SurfaceContactsAt(
        const HipPackedSceneHeader *scene,
        const HipPackedStaticConfigurationHeader *configuration,
        std::uint32_t surfaceIndex,
        const HipVehicleCollisionShape &shape,
        std::uint32_t shapeIndex,
        const GmIso4 &shapeWorld,
        GmIso4 location,
        Scratch &scratch) {
    HipSceneSurface surface = SceneSection<HipSceneSurface>(
            scene, scene->surfaces)[surfaceIndex];
    if (surface.type != static_cast<std::uint32_t>(
                GmSurf::EGmSurfType::Mesh)) {
        return Status::UnsupportedGeometry;
    }
    const HipSceneSurfaceMotion motion =
            SceneSection<HipSceneSurfaceMotion>(
                    scene, scene->surfaceMotions)[surfaceIndex];
    const GmIso4 *links = SceneSection<GmIso4>(
            scene, scene->motionLinks) + motion.firstLink;
    for (std::uint32_t link = 0u; link < motion.linkCount; ++link) {
        location = Compose(links[link], location);
    }
    surface.localToWorld = location;
    surface.worldToLocal = Inverse(location);
    if (shape.surfaceType == static_cast<std::uint32_t>(
                GmSurf::EGmSurfType::Sphere)) {
        SphereMesh<TrackDiagnostics>(
                scene, configuration, surface, surfaceIndex,
                surface.actorIndex, shape, shapeIndex, shapeWorld,
                scratch);
    } else {
        EllipsoidMesh<TrackDiagnostics>(
                scene, configuration, surface, surfaceIndex,
                surface.actorIndex, shape, shapeIndex, shapeWorld,
                scratch);
    }
    return scratch.overflow ? Status::Overflow : Status::Success;
}

template<bool TrackDiagnostics, typename Scratch>
__device__ __noinline__ Status MovingSurfaceContacts(
        const HipPackedSceneHeader *scene,
        const HipPackedStaticConfigurationHeader *configuration,
        std::uint32_t surfaceIndex,
        const HipVehicleCollisionShape &shape,
        std::uint32_t shapeIndex,
        const GmIso4 &shapeWorld,
        std::uint32_t clockMs,
        Scratch &scratch) {
    const std::uint32_t mover = SceneSection<HipSceneSurfaceMotion>(
            scene, scene->surfaceMotions)[surfaceIndex].mover;
    return SurfaceContactsAt<TrackDiagnostics>(
            scene, configuration, surfaceIndex, shape, shapeIndex, shapeWorld,
            MoverLocation(scene,
                          SceneSection<HipSceneMover>(
                                  scene, scene->movers)[mover],
                          clockMs),
            scratch);
}

// The same where scripts have put the block.
template<bool TrackDiagnostics, typename Scratch>
__device__ __noinline__ Status PlacedSurfaceContacts(
        const HipPackedSceneHeader *scene,
        const HipPackedStaticConfigurationHeader *configuration,
        std::uint32_t surfaceIndex,
        const HipVehicleCollisionShape &shape,
        std::uint32_t shapeIndex,
        const GmIso4 &shapeWorld,
        const GmIso4 &location,
        Scratch &scratch) {
    return SurfaceContactsAt<TrackDiagnostics>(
            scene, configuration, surfaceIndex, shape, shapeIndex, shapeWorld,
            location, scratch);
}

__device__ inline void BuildMeshCellCache(
        const HipPackedSceneHeader *scene,
        const HipSceneSurface *surfaces,
        HipCollisionSearchScratch &scratch) {
    const HipSceneOctreeCell *cells =
            SceneSection<HipSceneOctreeCell>(
                    scene, scene->octreeCells);
    scratch.meshCellCount = 0u;
    scratch.meshCacheValid = true;
    for (std::uint32_t hitIndex = 0u;
         hitIndex < scratch.surfaceHitCount;
         ++hitIndex) {
        HipCollisionMeshRange &range =
                MeshRangeAt(scratch, hitIndex);
        range = {
                static_cast<std::uint16_t>(
                        scratch.meshCellCount),
                0u};
        const HipCollisionSurfaceHit hit =
                SurfaceHitAt(scratch, hitIndex);
        const HipSceneSurface &surface =
                surfaces[hit.surfaceIndex];
        if (surface.type != static_cast<std::uint32_t>(
                    GmSurf::EGmSurfType::Mesh) ||
            Moves(scene, hit.surfaceIndex)) {
            scratch.meshCacheValid = false;
            return;
        }
        GmBoxAligned localBounds =
                TransformBox(UnifiedMovingBoundsAt(scratch),
                             surface.worldToLocal);
        ExpandBoundsForRounding(localBounds);
        std::uint32_t cell = 0u;
        while (cell < surface.octreeCellCount) {
            const std::uint32_t cellIndex = cell;
            const HipSceneOctreeCell &entry =
                    cells[surface.firstOctreeCell + cellIndex];
            if (!BoundsIntersect(localBounds, entry.bounds)) {
                cell += entry.subtreeEntryCount;
                continue;
            }
            ++cell;
            if (!entry.containsTriangle ||
                entry.triangleIndex >= surface.triangleCount) {
                continue;
            }
            if (scratch.meshCellCount >=
                MeshCellHitCapacity) {
                scratch.meshCellCount = 0u;
                scratch.meshCacheValid = false;
                return;
            }
            MeshCellAt(scratch, scratch.meshCellCount++) =
                    cellIndex;
            ++range.count;
        }
    }
}

__device__ inline bool NearlyEqual(
        float value, float reference) {
    const float tolerance = fabsf(reference) * 1.0e-5f;
    return reference - tolerance <= value &&
           value <= reference + tolerance;
}

__device__ inline bool NearlyEqual(
        const GmVec3 &left, const GmVec3 &right) {
    return NearlyEqual(left.x, right.x) &&
           NearlyEqual(left.y, right.y) &&
           NearlyEqual(left.z, right.z);
}

template <typename Scratch>
__device__ inline void MergeShapeContacts(
        Scratch &scratch) {
    if (scratch.shapeCollisionCount == 0u) return;
    // Detection runs group by group, so the first contact names the group
    // the shape first collided in.
    const std::uint32_t firstActor =
            ShapeCollisionAt(scratch, 0u).staticActorIndex;
    const std::uint32_t firstTarget =
            scratch.collisionCount;
    for (std::uint32_t index = 0u;
         index < scratch.shapeCollisionCount; ++index) {
        if (ShapeCollisionAt(
                    scratch, index).sphereMergePrimary) {
            AddMain(scratch, ShapeCollisionAt(scratch, index));
        }
    }
    const std::uint32_t targetAfterPrimaries =
            scratch.collisionCount;
    for (std::uint32_t index = 0u;
         index < scratch.shapeCollisionCount; ++index) {
        decltype(auto) collision =
                ShapeCollisionAt(scratch, index);
        if (collision.sphereMergePrimary) continue;
        std::uint32_t target = firstTarget;
        for (; target < targetAfterPrimaries; ++target) {
            decltype(auto) primary =
                    CollisionAt(scratch, target);
            if (NearlyEqual(
                        collision.extraNegated,
                        primary.extraNegated) ||
                SphereNormalAlignment <
                        Dot(collision.impulseNormal,
                            primary.impulseNormal)) {
                break;
            }
        }
        if (target == targetAfterPrimaries) {
            AddMain(scratch, collision);
        }
    }
    scratch.shapeCollisionCount = 0u;
    HipContactBlocks &blocks = scratch.contactBlocks;
    if (blocks.count >= ContactBlockCapacity) {
        scratch.overflow = true;
        scratch.overflowReason = OverflowReason::ContactBlockCapacity;
        return;
    }
    blocks.end[blocks.count] =
            static_cast<std::uint16_t>(scratch.collisionCount);
    blocks.firstActor[blocks.count] = firstActor;
    ++blocks.count;
}

// The CPU queues each moving shape's merged contacts when the shape first
// collides and appends them after detection: by target group (1, 3, 4), in a
// group its corpora that are not static before its static tree, then
// traversal. Detection here goes shape by shape, so blocks of shapes that
// first collided in a later pass move behind the others. Contacts
// that compare equal for the response sort (a wheel on two coplanar
// surfaces) keep this order, and the last one names the wheel's material.
template <typename Scratch>
__device__ inline void OrderContactBlocks(
        Scratch &scratch,
        const HipPackedSceneHeader *scene) {
    const HipContactBlocks &blocks = scratch.contactBlocks;
    if (blocks.count < 2u) return;
    const HipSceneActor *actors =
            SceneSection<HipSceneActor>(scene, scene->actors);
    std::uint32_t rank[ContactBlockCapacity];
    std::uint32_t length[ContactBlockCapacity];
    bool ordered = true;
    for (std::uint32_t block = 0u; block < blocks.count; ++block) {
        const auto &item =
                actors[blocks.firstActor[block]].itemProperties;
        const std::uint32_t group =
                static_cast<std::uint32_t>(item.collisionGroup);
        // Bodies that are not static are looked at one after the other,
        // then all static ones at once.
        constexpr std::uint32_t StaticBodies = 1u << 28u;
        rank[block] = ((group == 1u ? 0u : group == 3u ? 1u : 2u) << 29u) +
                (item.collisionStatic
                         ? StaticBodies
                         : blocks.firstActor[block]);
        length[block] = blocks.end[block] -
                (block == 0u ? 0u : blocks.end[block - 1u]);
        if (block != 0u && rank[block - 1u] > rank[block]) {
            ordered = false;
        }
    }
    if (ordered) return;
    const auto reverse = [&scratch](std::uint32_t first,
                                    std::uint32_t last) {
        while (first + 1u < last) {
            --last;
            SwapOrdered(scratch, first, last);
            ++first;
        }
    };
    std::uint32_t start = length[0];
    for (std::uint32_t block = 1u; block < blocks.count; ++block) {
        const std::uint32_t insertedLength = length[block];
        std::uint32_t current = block;
        std::uint32_t currentStart = start;
        while (current != 0u && rank[current - 1u] > rank[current]) {
            const std::uint32_t previousStart =
                    currentStart - length[current - 1u];
            const std::uint32_t currentEnd =
                    currentStart + length[current];
            reverse(previousStart, currentStart);
            reverse(currentStart, currentEnd);
            reverse(previousStart, currentEnd);
            const std::uint32_t swappedRank = rank[current];
            rank[current] = rank[current - 1u];
            rank[current - 1u] = swappedRank;
            const std::uint32_t swappedLength = length[current];
            length[current] = length[current - 1u];
            length[current - 1u] = swappedLength;
            currentStart = previousStart;
            --current;
        }
        start += insertedLength;
    }
}

// A car that stands leaves it to moving triggers to look for it
// (MeetMovingTriggers).
__device__ inline bool MeetsMover(
        const HipPackedSceneHeader *scene,
        const HipSceneSurface &surface,
        const HipCandidatePhysicsState &candidate) {
    return candidate.raceClips.meetsMovingTriggers != 0u ||
            static_cast<std::uint32_t>(
                    SceneSection<HipSceneActor>(
                            scene, scene->actors)[surface.actorIndex].
                            itemProperties.collisionGroup) != 1u;
}

__device__ inline GmIso4 BodyPose(
        const HipDynamicBodyState &body) {
    return {body.current.rotation, body.current.position};
}


__device__ inline GmIso4 ShapeBodyPose(
        const HipVehicleCollisionShape &shape,
        const HipCandidatePhysicsState &candidate) {
    if (shape.wheelIndex == UINT32_MAX) {
        return shape.bodyPose;
    }
    if (shape.wheelIndex < facts::WheelCount(candidate.vehicle)) {
        return candidate.vehicle.wheels.values[
                shape.wheelIndex].currentPose;
    }
    return shape.bodyPose;
}

__device__ inline GmIso4 ShapeWorldPose(
        std::uint32_t shapeIndex,
        const HipVehicleCollisionShape *shapes,
        const HipCandidatePhysicsState &candidate,
        const GmIso4 &bodyPose) {
    const HipVehicleCollisionShape &shape = shapes[shapeIndex];
    if (shape.parentShapeIndex == UINT32_MAX ||
        shape.wheelIndex != UINT32_MAX) {
        return Compose(
                ShapeBodyPose(shape, candidate), bodyPose);
    }

    std::uint32_t depth = 1u;
    for (std::uint32_t parent = shape.parentShapeIndex;
         parent != UINT32_MAX;
         parent = shapes[parent].parentShapeIndex) {
        ++depth;
    }
    GmIso4 world = bodyPose;
    while (depth != 0u) {
        std::uint32_t node = shapeIndex;
        for (std::uint32_t climb = 1u;
             climb < depth; ++climb) {
            node = shapes[node].parentShapeIndex;
        }
        const HipVehicleCollisionShape &entry = shapes[node];
        if (entry.wheelIndex != UINT32_MAX) {
            world = Compose(
                    ShapeBodyPose(entry, candidate), bodyPose);
        } else {
            world = Compose(entry.localPose, world);
        }
        --depth;
    }
    return world;
}

template <typename Left, typename Right>
__device__ inline int CompareForResponse(
        const Left &left,
        const Right &right) {
    const float leftValues[] = {
            left.contactPoint.x,
            left.contactPoint.y,
            left.contactPoint.z,
            left.impulseNormal.x,
            left.impulseNormal.y,
            left.impulseNormal.z,
            left.separation.x,
            left.separation.y,
            left.separation.z,
    };
    const float rightValues[] = {
            right.contactPoint.x,
            right.contactPoint.y,
            right.contactPoint.z,
            right.impulseNormal.x,
            right.impulseNormal.y,
            right.impulseNormal.z,
            right.separation.x,
            right.separation.y,
            right.separation.z,
    };
    for (std::uint32_t index = 0u; index < 9u; ++index) {
        const float leftValue = leftValues[index];
        const float rightValue = rightValues[index];
        if (!(rightValue <= leftValue)) return 1;
        if (rightValue < leftValue) return -1;
    }
    if (!left.sphereMergePrimary &&
        right.sphereMergePrimary) {
        return -1;
    }
    return 1;
}

template <typename Scratch>
__device__ inline void SortForResponse(
        Scratch &scratch,
        const HipPackedSceneHeader *scene = nullptr) {
    constexpr std::uint32_t Cutoff = 8u;
    constexpr std::uint32_t StackSize = 30u;
    InitializeResponseOrder(scratch);
    if (scene != nullptr) {
        OrderContactBlocks(scratch, scene);
    }
    if (scratch.collisionCount < 2u) return;
    std::uint32_t lowStack[StackSize]{};
    std::uint32_t highStack[StackSize]{};
    std::uint32_t stackDepth = 0u;
    std::uint32_t low = 0u;
    std::uint32_t high = scratch.collisionCount - 1u;
    for (;;) {
        const std::uint32_t count = high - low + 1u;
        if (count <= Cutoff) {
            while (high > low) {
                std::uint32_t selected = low;
                for (std::uint32_t cursor = low + 1u;
                     cursor <= high; ++cursor) {
                    if (CompareForResponse(
                                OrderedCollisionAt(scratch, cursor),
                                OrderedCollisionAt(scratch, selected)) > 0) {
                        selected = cursor;
                    }
                }
                if (selected != high) {
                    SwapOrdered(scratch, selected, high);
                }
                --high;
            }
        } else {
            std::uint32_t middle = low + count / 2u;
            if (CompareForResponse(
                        OrderedCollisionAt(scratch, low),
                        OrderedCollisionAt(scratch, middle)) > 0) {
                SwapOrdered(scratch, low, middle);
            }
            if (CompareForResponse(
                        OrderedCollisionAt(scratch, low),
                        OrderedCollisionAt(scratch, high)) > 0) {
                SwapOrdered(scratch, low, high);
            }
            if (CompareForResponse(
                        OrderedCollisionAt(scratch, middle),
                        OrderedCollisionAt(scratch, high)) > 0) {
                SwapOrdered(scratch, middle, high);
            }
            std::uint32_t lowCursor = low;
            std::uint32_t highCursor = high;
            for (;;) {
                if (middle > lowCursor) {
                    do {
                        ++lowCursor;
                    } while (
                            lowCursor < middle &&
                            CompareForResponse(
                                    OrderedCollisionAt(
                                            scratch, lowCursor),
                                    OrderedCollisionAt(
                                            scratch, middle)) <= 0);
                }
                if (middle <= lowCursor) {
                    do {
                        ++lowCursor;
                    } while (
                            lowCursor <= high &&
                            CompareForResponse(
                                    OrderedCollisionAt(
                                            scratch, lowCursor),
                                    OrderedCollisionAt(
                                            scratch, middle)) <= 0);
                }
                do {
                    --highCursor;
                } while (
                        highCursor > middle &&
                        CompareForResponse(
                                OrderedCollisionAt(
                                        scratch, highCursor),
                                OrderedCollisionAt(
                                        scratch, middle)) > 0);
                if (highCursor < lowCursor) break;
                SwapOrdered(scratch, lowCursor, highCursor);
                if (middle == highCursor) {
                    middle = lowCursor;
                } else if (middle == lowCursor) {
                    middle = highCursor;
                }
            }
            ++highCursor;
            if (middle < highCursor) {
                do {
                    --highCursor;
                } while (
                        highCursor > middle &&
                        CompareForResponse(
                                OrderedCollisionAt(
                                        scratch, highCursor),
                                OrderedCollisionAt(
                                        scratch, middle)) == 0);
            }
            if (middle >= highCursor) {
                do {
                    --highCursor;
                } while (
                        highCursor > low &&
                        CompareForResponse(
                                OrderedCollisionAt(
                                        scratch, highCursor),
                                OrderedCollisionAt(
                                        scratch, middle)) == 0);
            }
            const std::uint32_t leftSpan =
                    highCursor - low;
            const std::uint32_t rightSpan =
                    high - lowCursor;
            if (leftSpan >= rightSpan) {
                if (low < highCursor) {
                    if (stackDepth >= StackSize) {
                        scratch.overflow = true;
                        scratch.overflowReason =
                                OverflowReason::OrderingStackCapacity;
                        return;
                    }
                    lowStack[stackDepth] = low;
                    highStack[stackDepth] = highCursor;
                    ++stackDepth;
                }
                if (lowCursor < high) {
                    low = lowCursor;
                    continue;
                }
            } else {
                if (lowCursor < high) {
                    if (stackDepth >= StackSize) {
                        scratch.overflow = true;
                        scratch.overflowReason =
                                OverflowReason::OrderingStackCapacity;
                        return;
                    }
                    lowStack[stackDepth] = lowCursor;
                    highStack[stackDepth] = high;
                    ++stackDepth;
                }
                if (low < highCursor) {
                    high = highCursor;
                    continue;
                }
            }
        }
        if (stackDepth == 0u) return;
        --stackDepth;
        low = lowStack[stackDepth];
        high = highStack[stackDepth];
    }
}

}  // namespace detail

template <
        bool TrackDiagnostics = true,
        bool TrustedInputs = false,
        bool EightOrderedEllipsoids = false,
        bool WarpCoherentAcceleration = false,
        bool TriggerOnly = false,
        typename Scratch = HipCollisionScratch,
        typename Scripts = race_scripts::NoRaceScripts>
__device__ inline Status Detect(
        const HipPackedSceneHeader *scene,
        const HipPackedStaticConfigurationHeader *configuration,
        const HipCandidatePhysicsState &candidate,
        Scratch &scratch,
        const Scripts &scripts = {}) {
    detail::Clear<TrackDiagnostics>(scratch);
    if constexpr (!TrustedInputs) {
        if (scene == nullptr || configuration == nullptr ||
            scene->magic != HipPackedSceneHeader::Magic ||
            configuration->magic !=
                    HipPackedStaticConfigurationHeader::Magic) {
            return Status::InvalidScene;
        }
    }
    const HipSceneSurface *surfaces =
            detail::SceneSection<HipSceneSurface>(
                    scene, scene->surfaces);
    const HipSceneAccelerationCell *acceleration =
            detail::SceneSection<HipSceneAccelerationCell>(
                    scene, scene->accelerationCells);
    const HipVehicleCollisionShape *shapes =
            tuning::Section<HipVehicleCollisionShape>(
                    configuration,
                    configuration->collisionShapes);
    const GmIso4 bodyPose = detail::BodyPose(candidate.body);

    if constexpr (!TrackDiagnostics) {
        // A contained live bound can only visit an ordered subset of the
        // cached broad-phase query, so reusing its hits preserves exact
        // contact discovery and response ordering.
        constexpr std::uint32_t CachedShapeCount = 8u;
        constexpr float SurfaceCacheMargin = 0.0625f;
        constexpr float SurfaceCacheHorizonTicks = 1.0f;
        const std::uint32_t collisionShapeCount =
                EightOrderedEllipsoids
                ? 8u
                : configuration->collisionShapes.count;
        const float surfaceCacheHorizon =
                __int2float_rn(static_cast<std::int32_t>(
                        candidate.world.schemePeriodMs)) *
                (0.001f * SurfaceCacheHorizonTicks);
        const GmVec3 surfaceCacheTravel = detail::Scale(
                candidate.body.current.linearSpeed,
                surfaceCacheHorizon);
        bool useSurfaceCache =
                !TriggerOnly &&
                scratch.surfaceCacheEnabled &&
                (EightOrderedEllipsoids ||
                 collisionShapeCount <= CachedShapeCount) &&
                scratch.shapeCapacity >= collisionShapeCount;
        bool refreshSurfaceCache = !scratch.surfaceCacheValid;
        if (useSurfaceCache) {
            for (std::uint32_t traversal = 0u;
                 traversal < collisionShapeCount;
                 ++traversal) {
                const std::uint32_t shapeIndex = traversal;
                if constexpr (!EightOrderedEllipsoids && !TrustedInputs) {
                    if (shapes[shapeIndex].traversalOrder != traversal ||
                        (shapes[shapeIndex].surfaceType !=
                                 static_cast<std::uint32_t>(
                                         GmSurf::EGmSurfType::
                                                 Ellipsoid) &&
                         shapes[shapeIndex].surfaceType !=
                                 static_cast<std::uint32_t>(
                                         GmSurf::EGmSurfType::
                                                 Sphere))) {
                        useSurfaceCache = false;
                        break;
                    }
                }
                GmIso4 shapeWorld;
                if constexpr (EightOrderedEllipsoids) {
                    const HipVehicleCollisionShape &shape =
                            shapes[shapeIndex];
                    shapeWorld =
                            shape.wheelIndex == UINT32_MAX &&
                                    shape.parentShapeIndex < shapeIndex &&
                                    shapes[shape.parentShapeIndex].
                                                    traversalOrder ==
                                            shape.parentShapeIndex
                            ? detail::Compose(
                                      shape.localPose,
                                      detail::ShapeWorldAt(
                                              scratch,
                                              shape.parentShapeIndex))
                            : detail::ShapeWorldPose(
                                      shapeIndex, shapes,
                                      candidate, bodyPose);
                } else {
                    shapeWorld =
                            detail::ShapeWorldPose(
                                    shapeIndex, shapes,
                                    candidate, bodyPose);
                }
                const GmBoxAligned movingBounds =
                        detail::TransformBox(
                                shapes[shapeIndex].localBounds,
                                shapeWorld);
                if (!refreshSurfaceCache &&
                    !detail::BoundsContain(
                            detail::MovingBoundsAt(
                                    scratch, traversal),
                            movingBounds)) {
                    refreshSurfaceCache = true;
                }
            }
            if (refreshSurfaceCache) {
                bool hasUnifiedMovingBounds = false;
                GmVec3 unifiedLower;
                GmVec3 unifiedUpper;
                for (std::uint32_t traversal = 0u;
                     traversal < collisionShapeCount;
                     ++traversal) {
                    GmIso4 shapeWorld;
                    shapeWorld =
                            detail::ShapeWorldPose(
                                    traversal, shapes,
                                    candidate, bodyPose);
                    const GmBoxAligned movingBounds =
                            detail::TransformBox(
                                    shapes[traversal].localBounds,
                                    shapeWorld);
                    GmBoxAligned cachedBounds =
                            detail::ExpandBoundsAlong(
                                    movingBounds,
                                    surfaceCacheTravel,
                                    SurfaceCacheMargin);
                    detail::ExpandBoundsForRounding(
                            cachedBounds);
                    detail::MovingBoundsAt(
                            scratch, traversal) = cachedBounds;
                    const GmVec3 lower = {
                            cachedBounds.center.x -
                                    cachedBounds.halfExtents.x,
                            cachedBounds.center.y -
                                    cachedBounds.halfExtents.y,
                            cachedBounds.center.z -
                                    cachedBounds.halfExtents.z,
                    };
                    const GmVec3 upper = {
                            cachedBounds.center.x +
                                    cachedBounds.halfExtents.x,
                            cachedBounds.center.y +
                                    cachedBounds.halfExtents.y,
                            cachedBounds.center.z +
                                    cachedBounds.halfExtents.z,
                    };
                    if (hasUnifiedMovingBounds) {
                        unifiedLower = {
                                fminf(unifiedLower.x, lower.x),
                                fminf(unifiedLower.y, lower.y),
                                fminf(unifiedLower.z, lower.z),
                        };
                        unifiedUpper = {
                                fmaxf(unifiedUpper.x, upper.x),
                                fmaxf(unifiedUpper.y, upper.y),
                                fmaxf(unifiedUpper.z, upper.z),
                        };
                    } else {
                        unifiedLower = lower;
                        unifiedUpper = upper;
                        hasUnifiedMovingBounds = true;
                    }
                }
                GmBoxAligned unifiedMovingBounds = {
                        detail::Scale(
                                detail::Add(
                                        unifiedLower,
                                        unifiedUpper),
                                0.5f),
                        detail::Scale(
                                detail::Subtract(
                                        unifiedUpper,
                                        unifiedLower),
                                0.5f),
                };
                detail::ExpandBoundsForRounding(
                        unifiedMovingBounds);
                detail::StoreUnifiedMovingBounds(
                        scratch, unifiedMovingBounds);
            }
        }
        if (useSurfaceCache && refreshSurfaceCache) {
            scratch.meshCacheValid = false;
            scratch.surfaceHitCount = 0u;
            constexpr std::uint32_t TargetGroups[] = {1u, 3u, 4u};
            const std::uint32_t targetGroupCount =
                    TriggerOnly ? 1u : 3u;
            for (std::uint32_t groupIndex = 0u;
                 groupIndex < targetGroupCount; ++groupIndex) {
                const std::uint32_t group = TargetGroups[groupIndex];
                const HipSceneAccelerationRange range =
                        scene->accelerationGroups[group - 1u];
                if (range.cellCount <= 1u) continue;
                std::uint32_t cursor = 0u;
                for (;;) {
                    std::uint32_t index = cursor;
#if defined(__HIP_PLATFORM_NVIDIA__) && defined(__HIP_ARCH__) && (__HIP_ARCH__ >= 800)
                    if constexpr (WarpCoherentAcceleration) {
                        index = __reduce_min_sync(
                                __activemask(), index);
                    }
#endif
                    if (index >= range.cellCount) break;
                    std::uint32_t shapeMask = 0u;
                    if (cursor == index) {
                        const HipSceneAccelerationCell &cell =
                                acceleration[
                                        range.firstCell + index];
                        const bool intersects =
                                detail::BoundsIntersect(
                                        detail::
                                                UnifiedMovingBoundsAt(
                                                        scratch),
                                        cell.bounds);
                        cursor = index +
                                (intersects
                                         ? 1u
                                         : cell.subtreeEntryCount);
                        if (intersects &&
                            cell.surfaceIndex != UINT32_MAX &&
                            cell.surfaceIndex <
                                    scene->surfaces.count) {
                            for (std::uint32_t traversal = 0u;
                                 traversal <
                                         collisionShapeCount;
                                 ++traversal) {
                                if (detail::BoundsIntersect(
                                            detail::
                                                    MovingBoundsAt(
                                                            scratch,
                                                            traversal),
                                            cell.bounds)) {
                                    shapeMask |=
                                            1u << traversal;
                                }
                            }
                        }
                        if (shapeMask != 0u) {
                            if (scratch.surfaceHitCount >=
                                SurfaceHitCapacity) {
                                useSurfaceCache = false;
                            } else {
                                detail::SurfaceHitAt(
                                        scratch,
                                        scratch.
                                                surfaceHitCount++) = {
                                        cell.surfaceIndex,
                                        shapeMask};
                            }
                        }
                    }
                    if (!useSurfaceCache) break;
                }
                if (!useSurfaceCache) break;
            }
            scratch.surfaceCacheValid = useSurfaceCache;
            if (scratch.surfaceCacheValid) {
                detail::BuildMeshCellCache(
                        scene, surfaces, scratch);
            }
        }
        if (useSurfaceCache) {
#if 0
            if constexpr (EightOrderedEllipsoids) {
                const std::uint32_t tileStride =
                        (scratch.stride +
                         HipCollisionSearchTileWidth - 1u) /
                        HipCollisionSearchTileWidth;
                HipCollisionSearchTile *const
                        primaryShapeCollisionStorage =
                                scratch.shapeCollisionStorage;
                HipCollisionSearchTile *const
                        secondaryShapeCollisionStorage =
                                primaryShapeCollisionStorage +
                        static_cast<std::uint64_t>(
                                ShapeCollisionCapacity) *
                        tileStride;
                for (std::uint32_t firstTraversal = 0u;
                     firstTraversal < collisionShapeCount;
                     firstTraversal += 2u) {
                    std::uint32_t secondShapeCollisionCount = 0u;
                    const std::uint32_t secondTraversal =
                            firstTraversal + 1u;
                    const HipVehicleCollisionShape &firstShape =
                            shapes[firstTraversal];
                    const HipVehicleCollisionShape &secondShape =
                            shapes[secondTraversal];
                    const GmIso4 firstShapeWorld =
                            detail::ShapeWorldPose(
                                    firstTraversal,
                                    shapes,
                                    candidate,
                                    bodyPose);
                    const GmIso4 secondShapeWorld =
                            detail::ShapeWorldPose(
                                    secondTraversal,
                                    shapes,
                                    candidate,
                                    bodyPose);
                    for (std::uint32_t hitIndex = 0u;
                         hitIndex < scratch.surfaceHitCount;
                         ++hitIndex) {
                        const HipCollisionSurfaceHit hit =
                                detail::SurfaceHitAt(
                                        scratch, hitIndex);
                        if ((hit.shapeMask &
                             ((1u << firstTraversal) |
                              (1u << secondTraversal))) == 0u) {
                            continue;
                        }
                        const HipSceneSurface &surface =
                                surfaces[hit.surfaceIndex];
                        const HipCollisionMeshRange range =
                                detail::MeshRangeAt(
                                        scratch, hitIndex);
                        const bool firstEnabled =
                                (hit.shapeMask &
                                 (1u << firstTraversal)) != 0u;
                        const bool secondEnabled =
                                (hit.shapeMask &
                                 (1u << secondTraversal)) != 0u;
                        if (scratch.meshCacheValid &&
                            firstEnabled &&
                            secondEnabled) {
                            detail::EllipsoidMeshPairCached(
                                    scene,
                                    configuration,
                                    surface,
                                    hit.surfaceIndex,
                                    surface.actorIndex,
                                    firstShape,
                                    firstTraversal,
                                    firstShapeWorld,
                                    secondShape,
                                    secondTraversal,
                                    secondShapeWorld,
                                    primaryShapeCollisionStorage,
                                    secondaryShapeCollisionStorage,
                                    &secondShapeCollisionCount,
                                    scratch,
                                    range.first,
                                    range.count);
                            if (scratch.overflow) {
                                return Status::Overflow;
                            }
                            continue;
                        }
                        if (firstEnabled) {
                            if (scratch.meshCacheValid) {
                                detail::EllipsoidMesh<false, true>(
                                        scene,
                                        configuration,
                                        surface,
                                        hit.surfaceIndex,
                                        surface.actorIndex,
                                        firstShape,
                                        firstTraversal,
                                        firstShapeWorld,
                                        scratch,
                                        range.first,
                                        range.count);
                            } else {
                                detail::EllipsoidMesh<false>(
                                        scene,
                                        configuration,
                                        surface,
                                        hit.surfaceIndex,
                                        surface.actorIndex,
                                        firstShape,
                                        firstTraversal,
                                        firstShapeWorld,
                                        scratch);
                            }
                        }
                        if (secondEnabled) {
                            const std::uint32_t
                                    firstShapeCollisionCount =
                                            scratch.
                                                    shapeCollisionCount;
                            scratch.shapeCollisionStorage =
                                    secondaryShapeCollisionStorage;
                            scratch.shapeCollisionCount =
                                    secondShapeCollisionCount;
                            if (scratch.meshCacheValid) {
                                detail::EllipsoidMesh<false, true>(
                                        scene,
                                        configuration,
                                        surface,
                                        hit.surfaceIndex,
                                        surface.actorIndex,
                                        secondShape,
                                        secondTraversal,
                                        secondShapeWorld,
                                        scratch,
                                        range.first,
                                        range.count);
                            } else {
                                detail::EllipsoidMesh<false>(
                                        scene,
                                        configuration,
                                        surface,
                                        hit.surfaceIndex,
                                        surface.actorIndex,
                                        secondShape,
                                        secondTraversal,
                                        secondShapeWorld,
                                        scratch);
                            }
                            secondShapeCollisionCount =
                                    scratch.shapeCollisionCount;
                            scratch.shapeCollisionStorage =
                                    primaryShapeCollisionStorage;
                            scratch.shapeCollisionCount =
                                    firstShapeCollisionCount;
                        }
                        if (scratch.overflow) {
                            return Status::Overflow;
                        }
                    }
                    detail::MergeShapeContacts(scratch);
                    scratch.shapeCollisionStorage =
                            secondaryShapeCollisionStorage;
                    scratch.shapeCollisionCount =
                            secondShapeCollisionCount;
                    detail::MergeShapeContacts(scratch);
                    scratch.shapeCollisionStorage =
                            primaryShapeCollisionStorage;
                    if (scratch.overflow) {
                        return Status::Overflow;
                    }
                }
                detail::SortForResponse(scratch, scene);
                return Status::Success;
            }
#endif
            for (std::uint32_t traversal = 0u;
                 traversal < collisionShapeCount;
                 ++traversal) {
                const std::uint32_t shapeIndex = traversal;
                const HipVehicleCollisionShape &shape =
                        shapes[shapeIndex];
                const GmIso4 shapeWorld = detail::ShapeWorldPose(
                        shapeIndex, shapes,
                        candidate, bodyPose);
                for (std::uint32_t hitIndex = 0u;
                     hitIndex < scratch.surfaceHitCount;
                     ++hitIndex) {
                    const HipCollisionSurfaceHit hit =
                            detail::SurfaceHitAt(
                                    scratch, hitIndex);
                    if ((hit.shapeMask &
                         (1u << traversal)) == 0u) {
                        continue;
                    }
                    const HipSceneSurface &surface =
                            surfaces[hit.surfaceIndex];
                    if constexpr (Scripts::Runs) {
                        typename Scripts::BlockPlace place;
                        if (scripts.FindBlock(surface.actorIndex, place)) {
                            if (!place.collides) continue;
                            if (place.moved &&
                                detail::Moves(scene, hit.surfaceIndex)) {
                                const Status status =
                                        detail::PlacedSurfaceContacts<false>(
                                                scene, configuration,
                                                hit.surfaceIndex, shape,
                                                shapeIndex, shapeWorld,
                                                place.location, scratch);
                                if (status != Status::Success) return status;
                                continue;
                            }
                        }
                    }
                    if (detail::Moves(scene, hit.surfaceIndex)) {
                        if (!detail::MeetsMover(
                                    scene, surface, candidate)) {
                            continue;
                        }
                        const Status status =
                                detail::MovingSurfaceContacts<false>(
                                        scene, configuration,
                                        hit.surfaceIndex, shape,
                                        shapeIndex, shapeWorld,
                                        candidate.raceClips.blockClockMs,
                                        scratch);
                        if (status != Status::Success) return status;
                        continue;
                    }
                    if (surface.type !=
                        static_cast<std::uint32_t>(
                                GmSurf::EGmSurfType::Mesh)) {
                        return Status::UnsupportedGeometry;
                    }
                    const bool sphere =
                            !EightOrderedEllipsoids &&
                            shape.surfaceType ==
                                    static_cast<std::uint32_t>(
                                            GmSurf::EGmSurfType::Sphere);
                    if (scratch.meshCacheValid) {
                        const HipCollisionMeshRange range =
                                detail::MeshRangeAt(
                                        scratch, hitIndex);
                        if (sphere) {
                            detail::SphereMesh<false, true>(
                                    scene, configuration, surface,
                                    hit.surfaceIndex,
                                    surface.actorIndex,
                                    shape, shapeIndex,
                                    shapeWorld,
                                    scratch, range.first,
                                    range.count);
                        } else {
                            detail::EllipsoidMesh<false, true>(
                                    scene, configuration, surface,
                                    hit.surfaceIndex,
                                    surface.actorIndex,
                                    shape, shapeIndex,
                                    shapeWorld,
                                    scratch, range.first,
                                    range.count);
                        }
                    } else if (sphere) {
                        detail::SphereMesh<false>(
                                scene, configuration, surface,
                                hit.surfaceIndex,
                                surface.actorIndex,
                                shape, shapeIndex,
                                shapeWorld,
                                scratch);
                    } else {
                        detail::EllipsoidMesh<false>(
                                scene, configuration, surface,
                                hit.surfaceIndex,
                                surface.actorIndex,
                                shape, shapeIndex,
                                shapeWorld,
                                scratch);
                    }
                    if (scratch.overflow) {
                        return Status::Overflow;
                    }
                }
                detail::MergeShapeContacts(scratch);
                if (scratch.overflow) {
                    return Status::Overflow;
                }
            }
            detail::SortForResponse(scratch, scene);
            return scratch.overflow
                    ? Status::Overflow
                    : Status::Success;
        }
    }

    const std::uint32_t collisionShapeCount =
            EightOrderedEllipsoids
            ? 8u
            : configuration->collisionShapes.count;
    for (std::uint32_t traversal = 0u;
         traversal < collisionShapeCount;
         ++traversal) {
        const std::uint32_t shapeIndex = traversal;
        if constexpr (!EightOrderedEllipsoids && !TrustedInputs) {
            if (shapes[shapeIndex].traversalOrder != traversal) {
                return Status::InvalidScene;
            }
        }
        const HipVehicleCollisionShape &shape =
                shapes[shapeIndex];
        if constexpr (!EightOrderedEllipsoids && !TrustedInputs) {
            if (shape.surfaceType != static_cast<std::uint32_t>(
                        GmSurf::EGmSurfType::Ellipsoid) &&
                shape.surfaceType != static_cast<std::uint32_t>(
                        GmSurf::EGmSurfType::Sphere)) {
                return Status::UnsupportedGeometry;
            }
        }
        const GmIso4 shapeWorld =
                detail::ShapeWorldPose(
                        shapeIndex, shapes,
                        candidate, bodyPose);
        const GmBoxAligned movingBounds =
                detail::TransformBox(
                        shape.localBounds, shapeWorld);
        constexpr std::uint32_t TargetGroups[] = {1u, 3u, 4u};
        const std::uint32_t targetGroupCount =
                TriggerOnly ? 1u : 3u;
        for (std::uint32_t groupIndex = 0u;
             groupIndex < targetGroupCount; ++groupIndex) {
            const std::uint32_t group = TargetGroups[groupIndex];
            const HipSceneAccelerationRange range =
                    scene->accelerationGroups[group - 1u];
            if (range.cellCount <= 1u) continue;
            std::uint32_t index = 0u;
            while (index < range.cellCount) {
                if constexpr (TrackDiagnostics) {
                    ++scratch.accelerationCellVisits;
                }
                const HipSceneAccelerationCell &cell =
                        acceleration[range.firstCell + index];
                if (!detail::BoundsIntersect(
                            movingBounds, cell.bounds)) {
                    index += cell.subtreeEntryCount;
                    continue;
                }
                ++index;
                if (cell.surfaceIndex == UINT32_MAX ||
                    cell.surfaceIndex >= scene->surfaces.count) {
                    continue;
                }
                const HipSceneSurface &surface =
                        surfaces[cell.surfaceIndex];
                if constexpr (TrackDiagnostics) {
                    ++scratch.accelerationSurfaceVisits;
                }
                if constexpr (Scripts::Runs) {
                    typename Scripts::BlockPlace place;
                    if (scripts.FindBlock(surface.actorIndex, place)) {
                        if (!place.collides) continue;
                        if (place.moved &&
                            detail::Moves(scene, cell.surfaceIndex)) {
                            const Status status = detail::
                                    PlacedSurfaceContacts<TrackDiagnostics>(
                                            scene, configuration,
                                            cell.surfaceIndex, shape,
                                            shapeIndex, shapeWorld,
                                            place.location, scratch);
                            if (status != Status::Success) return status;
                            continue;
                        }
                    }
                }
                if (detail::Moves(scene, cell.surfaceIndex)) {
                    if (!detail::MeetsMover(
                                scene, surface, candidate)) {
                        continue;
                    }
                    const Status status =
                            detail::MovingSurfaceContacts<TrackDiagnostics>(
                                    scene, configuration,
                                    cell.surfaceIndex, shape, shapeIndex,
                                    shapeWorld,
                                    candidate.raceClips.blockClockMs,
                                    scratch);
                    if (status != Status::Success) return status;
                    continue;
                }
                if (surface.type != static_cast<std::uint32_t>(
                            GmSurf::EGmSurfType::Mesh)) {
                    return Status::UnsupportedGeometry;
                }
                if constexpr (EightOrderedEllipsoids) {
                    detail::EllipsoidMesh<TrackDiagnostics>(
                            scene, configuration, surface,
                            cell.surfaceIndex,
                            surface.actorIndex, shape, shapeIndex,
                            shapeWorld, scratch);
                } else if (shape.surfaceType ==
                           static_cast<std::uint32_t>(
                                   GmSurf::EGmSurfType::Sphere)) {
                    detail::SphereMesh<TrackDiagnostics>(
                            scene, configuration, surface,
                            cell.surfaceIndex,
                            surface.actorIndex, shape, shapeIndex,
                            shapeWorld, scratch);
                } else {
                    detail::EllipsoidMesh<TrackDiagnostics>(
                            scene, configuration, surface,
                            cell.surfaceIndex,
                            surface.actorIndex, shape, shapeIndex,
                            shapeWorld, scratch);
                }
                if (scratch.overflow) return Status::Overflow;
            }
        }
        detail::MergeShapeContacts(scratch);
        if (scratch.overflow) return Status::Overflow;
    }
    detail::SortForResponse(scratch, scene);
    if (scratch.overflow) return Status::Overflow;
    return Status::Success;
}

}  // namespace forevervalidator::simulation::hip::collision

#endif
