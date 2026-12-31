#ifndef FOREVERVALIDATOR_CUDA_COLLISION_CUH
#define FOREVERVALIDATOR_CUDA_COLLISION_CUH

#include <cstdint>

#include "simulation/backends/cuda/cuda_exact_math.cuh"
#include "simulation/backends/cuda/cuda_memory.cuh"
#include "simulation/backends/cuda/cuda_collision_layout.h"
#include "simulation/backends/cuda/cuda_race_scripts_layout.h"
#include "simulation/backends/cuda/cuda_scene_storage.h"
#include "simulation/backends/cuda/cuda_state_layout.h"
#include "simulation/backends/cuda/cuda_static_configuration.h"
#include "simulation/backends/cuda/cuda_tuning.cuh"

// What of the search's way to find contacts can be left out for a trial; the
// results stay the same.
//
// The list of cells around the car; without it everything goes the way of
// whatever has no room in it.
#ifndef FOREVERVALIDATOR_NEAR_LIST
#define FOREVERVALIDATOR_NEAR_LIST 1
#endif
// All threads of a group make their lists when one has to.
#ifndef FOREVERVALIDATOR_NEAR_TOGETHER
#define FOREVERVALIDATOR_NEAR_TOGETHER 1
#endif
// The triangles' planes in the list.
#ifndef FOREVERVALIDATOR_NEAR_PLANES
#define FOREVERVALIDATOR_NEAR_PLANES 1
#endif
// For how many ticks the car may go on as it does within its grid, and how far
// it may stray from that.
#ifndef FOREVERVALIDATOR_NEAR_TICKS
#define FOREVERVALIDATOR_NEAR_TICKS 6.0f
#endif
#ifndef FOREVERVALIDATOR_NEAR_MARGIN
#define FOREVERVALIDATOR_NEAR_MARGIN 0.1f
#endif
// Reads of the scene as of memory that never changes: the first Maxwell cards
// keep only those in the cache next to the processors.
#ifndef FOREVERVALIDATOR_SCENE_CONSTANT_READS
#define FOREVERVALIDATOR_SCENE_CONSTANT_READS 1
#endif

namespace forevervalidator::simulation::cuda::collision {

namespace detail {

// A record of the scene that is a multiple of 16 bytes at a multiple of 16
// bytes, read as that.
template <typename T>
__device__ __forceinline__ T ReadScene(const T *from) {
    static_assert(sizeof(T) % 16u == 0u);
#if defined(FOREVERVALIDATOR_CUDA_CODE_ON_PROCESSOR)
    return *from;
#else
    struct Words {
        uint4 values[sizeof(T) / 16u];
    } words;
    const uint4 *const source = reinterpret_cast<const uint4 *>(from);
#pragma unroll
    for (std::uint32_t index = 0u; index < sizeof(T) / 16u; ++index) {
#if FOREVERVALIDATOR_SCENE_CONSTANT_READS
        words.values[index] = __ldg(source + index);
#else
        words.values[index] = source[index];
#endif
    }
    T result;
    __builtin_memcpy(&result, &words, sizeof(T));
    return result;
#endif
}

constexpr float DirectionEpsilonSquared = 1.0e-10f;
constexpr float CollisionDistance = 1.0e-5f;
constexpr float SphereNormalAlignment = 0.8660254f;
static_assert(
        CudaCollisionReplacementOverflowCapacity <=
        ShapeCollisionCapacity * 2u);

__device__ inline CudaCollision &CollisionAt(
        CudaCollisionScratch &scratch,
        std::uint32_t index) {
    return scratch.collisions[index];
}

__device__ inline const CudaCollision &CollisionAt(
        const CudaCollisionScratch &scratch,
        std::uint32_t index) {
    return scratch.collisions[index];
}

__device__ inline CudaCollisionSearchReference CollisionInTile(
        CudaCollisionSearchTile &tile,
        std::uint32_t lane) {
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

__device__ inline std::uint64_t CollisionTileIndex(
        const CudaCollisionSearchScratch &scratch,
        std::uint32_t index) {
    const std::uint32_t tileStride =
            (scratch.stride + CudaCollisionSearchTileWidth - 1u) /
            CudaCollisionSearchTileWidth;
    return static_cast<std::uint64_t>(index) * tileStride +
            scratch.slot / CudaCollisionSearchTileWidth;
}

__device__ inline CudaCollisionSearchReference CollisionAt(
        CudaCollisionSearchScratch &scratch,
        std::uint32_t index) {
    return CollisionInTile(
            scratch.collisionStorage[CollisionTileIndex(scratch, index)],
            scratch.slot % CudaCollisionSearchTileWidth);
}

// The places of a pass: those of the list, then those of a shape's own.
__device__ inline CudaCollisionSearchReference PlacedCollisionAt(
        CudaCollisionSearchScratch &scratch,
        std::uint32_t index) {
    const bool listed = index < CollisionCapacity;
    CudaCollisionSearchTile *const storage =
            listed ? scratch.collisionStorage
                   : scratch.shapeCollisionStorage;
    return CollisionInTile(
            storage[CollisionTileIndex(
                    scratch, listed ? index : index - CollisionCapacity)],
            scratch.slot % CudaCollisionSearchTileWidth);
}

__device__ inline CudaCollisionSearchConstReference CollisionAt(
        const CudaCollisionSearchScratch &scratch,
        std::uint32_t index) {
    const std::uint32_t tileStride =
            (scratch.stride + CudaCollisionSearchTileWidth - 1u) /
            CudaCollisionSearchTileWidth;
    const CudaCollisionSearchTile &tile =
            scratch.collisionStorage[
                    static_cast<std::uint64_t>(index) * tileStride +
                    scratch.slot / CudaCollisionSearchTileWidth];
    const std::uint32_t lane =
            scratch.slot % CudaCollisionSearchTileWidth;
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

__device__ inline CudaCollision &ShapeCollisionAt(
        CudaCollisionScratch &scratch,
        std::uint32_t index) {
    return scratch.shapeCollisions[index];
}

__device__ inline const CudaCollision &ShapeCollisionAt(
        const CudaCollisionScratch &scratch,
        std::uint32_t index) {
    return scratch.shapeCollisions[index];
}

__device__ inline CudaCollisionSearchReference ShapeCollisionAt(
        CudaCollisionSearchScratch &scratch,
        std::uint32_t index) {
    return CollisionInTile(
            scratch.shapeCollisionStorage[CollisionTileIndex(scratch, index)],
            scratch.slot % CudaCollisionSearchTileWidth);
}

__device__ inline CudaCollisionSearchConstReference ShapeCollisionAt(
    const CudaCollisionSearchScratch &scratch,
        std::uint32_t index) {
    const std::uint32_t tileStride =
            (scratch.stride +
             CudaCollisionSearchTileWidth - 1u) /
            CudaCollisionSearchTileWidth;
    const CudaCollisionSearchTile &tile =
            scratch.shapeCollisionStorage[
                    static_cast<std::uint64_t>(index) * tileStride +
                    scratch.slot / CudaCollisionSearchTileWidth];
    const std::uint32_t lane =
            scratch.slot % CudaCollisionSearchTileWidth;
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
        CudaCollisionScratch &scratch,
        std::uint32_t index) {
    CudaCollision &storage =
            ShapeCollisionAt(scratch, index >> 1u);
    return (index & 1u) == 0u
            ? storage.extraNegated
            : storage.contactPoint;
}

__device__ inline const GmVec3 &ReplacementOverflowAt(
        const CudaCollisionScratch &scratch,
        std::uint32_t index) {
    const CudaCollision &storage =
            ShapeCollisionAt(scratch, index >> 1u);
    return (index & 1u) == 0u
            ? storage.extraNegated
            : storage.contactPoint;
}

__device__ inline CudaCollisionSearchVectorReference
ReplacementOverflowAt(
        CudaCollisionSearchScratch &scratch,
        std::uint32_t index) {
    const CudaCollisionSearchReference storage =
            ShapeCollisionAt(scratch, index >> 1u);
    return (index & 1u) == 0u
            ? storage.extraNegated
            : storage.contactPoint;
}

__device__ inline CudaCollisionSearchConstVectorReference
ReplacementOverflowAt(
        const CudaCollisionSearchScratch &scratch,
        std::uint32_t index) {
    const CudaCollisionSearchConstReference storage =
            ShapeCollisionAt(scratch, index >> 1u);
    return (index & 1u) == 0u
            ? storage.extraNegated
            : storage.contactPoint;
}

template<typename Scratch>
__device__ inline void CaptureReplacementOverflow(
        const Scratch &scratch,
        CudaFixedArray<
                GmVec3,
                CudaCollisionReplacementOverflowCapacity>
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

// The near list (CudaCollisionSearchScratch::nearCellCount): the triangles, the
// boxes, then the planes.
__device__ inline CudaNearTriangle &NearTriangleAt(
        CudaCollisionSearchScratch &scratch,
        std::uint32_t index) {
    return reinterpret_cast<CudaNearTriangle *>(scratch.meshCellStorage)[
            static_cast<std::uint64_t>(index) *
                    scratch.stride +
            scratch.slot];
}

__device__ inline CudaNearCellBox &NearCellBoxAt(
        CudaCollisionSearchScratch &scratch,
        std::uint32_t index) {
    return reinterpret_cast<CudaNearCellBox *>(scratch.meshCellStorage)[
            static_cast<std::uint64_t>(6u * NearCellCapacity + index) *
                    scratch.stride +
            scratch.slot];
}

// 0 for none; otherwise the normal's axes with 7 bits each and the distance from
// the grid's center with 11.
__device__ inline std::uint32_t &NearPlaneAt(
        CudaCollisionSearchScratch &scratch,
        std::uint32_t index) {
    return scratch.meshCellStorage[
            static_cast<std::uint64_t>(14u * NearCellCapacity + index) *
                    scratch.stride +
            scratch.slot];
}

__device__ inline CudaCollision &OrderedCollisionAt(
        CudaCollisionScratch &scratch,
        std::uint32_t index) {
    return CollisionAt(scratch, index);
}

__device__ inline CudaCollisionSearchReference OrderedCollisionAt(
        CudaCollisionSearchScratch &scratch,
        std::uint32_t index) {
    return CollisionAt(
            scratch,
            scratch.responseOrderStorage[
                static_cast<std::uint64_t>(index) *
                            scratch.stride +
                    scratch.slot]);
}

// Contacts that are kept in another form (core/near.cuh, core/order.cuh).
template <typename Contacts>
__device__ inline auto OrderedCollisionAt(
        const Contacts &contacts,
        std::uint32_t index) -> decltype(contacts.Ordered(index)) {
    return contacts.Ordered(index);
}

__device__ inline void InitializeResponseOrder(
        CudaCollisionScratch &) {}

// (MergeShapeContacts has written it)
__device__ inline void InitializeResponseOrder(
        CudaCollisionSearchScratch &) {}

__device__ inline std::uint16_t &ResponseOrderAt(
        CudaCollisionSearchScratch &scratch,
        std::uint32_t position) {
    return scratch.responseOrderStorage[
            static_cast<std::uint64_t>(position) *
                    scratch.stride +
            scratch.slot];
}

__device__ inline void SwapOrdered(
        CudaCollisionScratch &scratch,
        std::uint32_t left,
        std::uint32_t right) {
    const CudaCollision temporary =
            CollisionAt(scratch, left);
    CollisionAt(scratch, left) =
            CollisionAt(scratch, right);
    CollisionAt(scratch, right) = temporary;
}

__device__ inline void SwapOrdered(
        CudaCollisionSearchScratch &scratch,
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

__device__ inline void ClearPlaces(CudaCollisionScratch &) {}

__device__ inline void ClearPlaces(CudaCollisionSearchScratch &scratch) {
    scratch.placedCollisionCount = 0u;
    scratch.shapeCollisionStart = 0u;
}

template <bool TrackDiagnostics, typename Scratch>
__device__ inline void Clear(Scratch &scratch) {
    scratch.collisionCount = 0u;
    scratch.shapeCollisionCount = 0u;
    ClearPlaces(scratch);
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

// Where the contacts of the shape at hand are, until they are merged.
__device__ inline CudaCollision &RawCollisionAt(
        CudaCollisionScratch &scratch,
        std::uint32_t index) {
    return ShapeCollisionAt(scratch, index);
}

__device__ inline CudaCollisionSearchReference RawCollisionAt(
        CudaCollisionSearchScratch &scratch,
        std::uint32_t index) {
    return PlacedCollisionAt(scratch, scratch.placedCollisionCount + index);
}

__device__ inline std::uint32_t FirstCollisionOfShape(
        const CudaCollisionScratch &) {
    return 0u;
}

__device__ inline std::uint32_t FirstCollisionOfShape(
        const CudaCollisionSearchScratch &scratch) {
    return scratch.shapeCollisionStart;
}

// A contact as it is written, once, in the world's space.
template <typename Scratch>
__device__ inline void AddShapeContact(
        Scratch &scratch,
        const CudaCollision &contact) {
    if (scratch.shapeCollisionCount - FirstCollisionOfShape(scratch) >=
        ShapeCollisionCapacity) {
        scratch.overflow = true;
        scratch.overflowReason =
                OverflowReason::ShapeCollisionCapacity;
        return;
    }
    decltype(auto) place =
            RawCollisionAt(scratch, scratch.shapeCollisionCount++);
    place.separation = contact.separation;
    place.impulseNormal = contact.impulseNormal;
    place.contactPoint = contact.contactPoint;
    place.materialA = contact.materialA;
    place.materialB = contact.materialB;
    place.sphereMergePrimary = contact.sphereMergePrimary;
    place.extraNegated = contact.extraNegated;
    place.movingShapeIndex = contact.movingShapeIndex;
    place.staticSurfaceIndex = contact.staticSurfaceIndex;
    place.staticActorIndex = contact.staticActorIndex;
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

__device__ inline std::uint32_t LowestBit(std::uint32_t bits) {
#if defined(FOREVERVALIDATOR_CUDA_CODE_ON_PROCESSOR)
    return static_cast<std::uint32_t>(__builtin_ctz(bits));
#else
    return static_cast<std::uint32_t>(__ffs(static_cast<int>(bits)) - 1);
#endif
}

template<typename T>
__device__ inline const T *SceneSection(
        const CudaPackedSceneHeader *scene,
        const CudaSceneSection &section) {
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
        const CudaPackedSceneHeader *scene,
        const CudaSceneSurface &surface,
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

// The contact of a triangle with a sphere, in the sphere's space.
struct SphereContact {
    GmVec3 normal;
    GmVec3 separation;
    GmVec3 point;
    bool primary;
};

struct UnitSphereTriangleQuery {
    GmVec3 center{};
    float radius = 1.0f;
    GmVec3 triangleNormal{};

    __device__ bool EmitFeature(
            const GmVec3 &point,
            float minimumDistanceSquared,
            bool requireContainment,
            SphereContact &contact) const {
        const GmVec3 toCenter = Subtract(center, point);
        const float distanceSquared = Dot(toCenter, toCenter);
        if ((requireContainment &&
             radius * radius < distanceSquared) ||
            !(minimumDistanceSquared < distanceSquared)) {
            return false;
        }
        const float distance = exact::Sqrt(distanceSquared);
        Emit(point, toCenter, distance, contact);
        return true;
    }

    __device__ bool EmitEndpointB(
            const GmVec3 &point,
            float minimumDistance,
            SphereContact &contact) const {
        const GmVec3 toCenter = Subtract(center, point);
        const float distanceSquared = Dot(toCenter, toCenter);
        const float distance = exact::Sqrt(distanceSquared);
        if (radius * radius < distance ||
            !(minimumDistance < distance)) {
            return false;
        }
        Emit(point, toCenter, exact::Sqrt(distance), contact);
        return true;
    }

    __device__ void Emit(
            const GmVec3 &point,
            const GmVec3 &toCenter,
            float distance,
            SphereContact &contact) const {
        const float inverse = exact::Divide(1.0f, distance);
        const GmVec3 penetration = Scale(
                toCenter, (distance - radius) * inverse);
        contact.normal = Scale(toCenter, inverse);
        contact.separation = Scale(
                triangleNormal,
                Dot(penetration, triangleNormal));
        contact.point = point;
        contact.primary = false;
    }

    __device__ bool Collide(
            const GmVec3 vertices[3],
            SphereContact &contact) const {
        const float planeDistance = Dot(
                Subtract(center, vertices[0]), triangleNormal);
        if (radius < planeDistance || planeDistance < 0.0f) {
            return false;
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
            if (edgeReach < edgeDistance) return false;
            if (edgeDistance > 0.0f) {
                const float fromStart = Dot(
                        Subtract(projected, start), direction);
                if (fromStart < 0.0f) {
                    return EmitFeature(
                            start, DirectionEpsilonSquared, true, contact);
                }
                const float fromEnd = Dot(
                        Subtract(projected, end), direction);
                if (!(0.0f < fromEnd)) {
                    return EmitFeature(
                            Add(projected,
                                Scale(edgeNormal, -edgeDistance)),
                            CollisionDistance, false, contact);
                }
                return EmitEndpointB(
                        end, DirectionEpsilonSquared, contact);
            }
        }
        if (planeDistance > 0.0f) {
            contact.normal = triangleNormal;
            contact.separation = Scale(
                    triangleNormal, planeDistance - radius);
            contact.point = projected;
            contact.primary = true;
            return true;
        }
        return false;
    }
};

// A shape of the car against the triangles of a surface: what all of them take.
struct ShapeOnMesh {
    // The shape's place in the mesh's space, and the box around it.
    GmIso4 toMesh;
    GmBoxAligned box;
    // Into the space where the ellipsoid is the unit sphere (not for a sphere).
    GmIso4 meshToUnit;
};

template <bool Sphere>
__device__ inline ShapeOnMesh PlaceShapeOnMesh(
        const GmIso4 &worldToLocal,
        const GmVec3 &radii,
        const GmVec3 &inverseRadii,
        const GmIso4 &shapeWorld) {
    ShapeOnMesh result;
    result.toMesh = Compose(shapeWorld, worldToLocal);
    result.box = TransformBox(
            {{0.0f, 0.0f, 0.0f}, radii}, result.toMesh);
    if constexpr (!Sphere) {
        result.meshToUnit = Inverse(result.toMesh);
        ScaleRows(result.meshToUnit, inverseRadii);
    }
    return result;
}

__device__ inline GmVec3 ShapeRadii(
        const CudaVehicleCollisionShape &shape, bool sphere) {
    const GmVec3 radii = shape.localBounds.halfExtents;
    return sphere ? GmVec3{radii.y, radii.y, radii.y} : radii;
}

__device__ inline GmVec3 InverseRadii(const GmVec3 &radii) {
    return {
            exact::Divide(1.0f, radii.x),
            exact::Divide(1.0f, radii.y),
            exact::Divide(1.0f, radii.z),
    };
}

// The contact in the mesh's space for a sphere, in the unit sphere's for an
// ellipsoid. The triangle's normal is the mesh's own for a sphere, and is made
// for an ellipsoid.
template <bool Sphere>
__device__ inline bool CollideLeaf(
        const ShapeOnMesh &placed,
        float radius,
        const GmVec3 (&vertices)[3],
        GmVec3 &triangleNormal,
        SphereContact &contact) {
    if constexpr (Sphere) {
        const UnitSphereTriangleQuery query{
                placed.toMesh.translation,
                radius,
                triangleNormal,
        };
        return query.Collide(vertices, contact);
    } else {
        const GmVec3 unitVertices[3] = {
                TransformPoint(placed.meshToUnit, vertices[0]),
                TransformPoint(placed.meshToUnit, vertices[1]),
                TransformPoint(placed.meshToUnit, vertices[2]),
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
            return false;
        }
        // Most triangles end here: the center is behind the plane, or farther
        // before it than 1. That is what the query finds first, with a root
        // and a division. Its distance is this one through the normal's
        // length, and both are off by a few roundings (2^-24 each) of the
        // three products' sizes; the tests give way by 16.
        const float x = unitVertices[0].x * normalX;
        const float y = unitVertices[0].y * normalY;
        const float z = unitVertices[0].z * normalZ;
        const float before = -((x + y) + z);
        const float room =
                1.0e-6f * ((fabsf(x) + fabsf(y)) + fabsf(z)) + 1.0e-20f;
        if (before < -room) return false;
        const float beyond = before - room;
        if (beyond > 0.0f &&
            beyond * beyond > normalLengthSquared * 1.00001f) {
            return false;
        }
        const float normalLength =
                exact::Sqrt(normalLengthSquared);
        const float inverseNormalLength =
                exact::Divide(1.0f, normalLength);
        triangleNormal = {
                normalX * inverseNormalLength,
                normalY * inverseNormalLength,
                inverseNormalLength * normalZ,
        };
        const UnitSphereTriangleQuery query{
                {},
                1.0f,
                triangleNormal,
        };
        return query.Collide(unitVertices, contact);
    }
}

// Into the world's space, and into the shape's contacts.
template <bool Sphere, typename Scratch>
__device__ inline void AddLeafContact(
        const CudaPackedSceneHeader *scene,
        const CudaPackedStaticConfigurationHeader *configuration,
        const CudaSceneSurface &surface,
        const GmIso4 &localToWorld,
        std::uint32_t surfaceIndex,
        std::uint32_t actorIndex,
        const CudaVehicleCollisionShape &shape,
        std::uint32_t shapeIndex,
        const GmVec3 &radii,
        const GmVec3 &inverseRadii,
        const ShapeOnMesh &placed,
        GmLocalMaterialIndex material,
        const GmVec3 &triangleNormal,
        const SphereContact &contact,
        Scratch &scratch) {
    CudaCollision result;
    if constexpr (Sphere) {
        result.impulseNormal = TransformDirection(
                localToWorld.rotation, contact.normal);
        result.separation = TransformDirection(
                localToWorld.rotation, contact.separation);
        result.contactPoint = TransformPoint(
                localToWorld, contact.point);
    } else {
        const GmIso4 meshToEllipsoid = Inverse(placed.toMesh);
        GmIso4 contactToWorld = DiagonalTransform(
                radii, {0.0f, 0.0f, 0.0f});
        contactToWorld =
                MultInverse(contactToWorld, meshToEllipsoid);
        contactToWorld =
                Compose(contactToWorld, localToWorld);
        GmIso4 normalToWorld = DiagonalTransform(
                inverseRadii, {0.0f, 0.0f, 0.0f});
        normalToWorld =
                MultInverse(normalToWorld, meshToEllipsoid);
        normalToWorld =
                Compose(normalToWorld, localToWorld);
        result.contactPoint = TransformPoint(
                contactToWorld, contact.point);
        result.impulseNormal = Normalize(
                TransformEllipsoidNormal(
                        contact.normal, normalToWorld.rotation),
                DirectionEpsilonSquared);
        result.separation = TransformDirection(
                contactToWorld.rotation, contact.separation);
    }
    result.extraNegated = triangleNormal;
    result.sphereMergePrimary = contact.primary;
    result.materialA =
            shape.wheelIndex != UINT32_MAX &&
                            configuration->tuning.contactResponse.
                                            singleMaterial <
                                    EPlugSurfaceMaterialId_Count
                    ? static_cast<std::uint32_t>(
                              configuration->tuning.contactResponse.
                                      singleMaterial)
                    : shape.surfaceMaterial;
    result.materialB = SurfaceMaterial(scene, surface, material);
    result.movingShapeIndex = shapeIndex;
    result.staticSurfaceIndex = surfaceIndex;
    result.staticActorIndex = actorIndex;
    AddShapeContact(scratch, result);
}

// A shape against a whole surface.
template <
        bool TrackDiagnostics,
        bool Sphere,
        typename Scratch>
__device__ inline void ShapeMesh(
        const CudaPackedSceneHeader *scene,
        const CudaPackedStaticConfigurationHeader *configuration,
        const CudaSceneSurface &surface,
        std::uint32_t surfaceIndex,
        std::uint32_t actorIndex,
        const CudaVehicleCollisionShape &shape,
        std::uint32_t shapeIndex,
        const GmIso4 &shapeWorld,
        Scratch &scratch) {
    const GmVec3 radii = ShapeRadii(shape, Sphere);
    const GmVec3 inverseRadii =
            Sphere ? GmVec3{} : InverseRadii(radii);
    const ShapeOnMesh placed = PlaceShapeOnMesh<Sphere>(
            surface.worldToLocal, radii, inverseRadii, shapeWorld);
    const GmVec3 *vertices =
            SceneSection<GmVec3>(scene, scene->vertices);
    const CudaSceneTriangle *triangles =
            SceneSection<CudaSceneTriangle>(
                    scene, scene->triangles);
    const CudaSceneOctreeCell *cells =
            SceneSection<CudaSceneOctreeCell>(
                    scene, scene->octreeCells);
    if constexpr (TrackDiagnostics) {
        if (scratch.firstVisitedSurface == UINT32_MAX) {
            scratch.firstVisitedShape = shape.archiveOrder;
            scratch.firstVisitedSurface = surfaceIndex;
            scratch.firstShapeWorld = shapeWorld;
            scratch.firstEllipsoidBox = placed.box;
            scratch.firstSurfaceWorldBounds = surface.worldBounds;
        }
        if (!Sphere &&
            scratch.firstVisitedSurface == surfaceIndex &&
            surface.octreeCellCount != 0u) {
            scratch.firstMeshRootBounds =
                    cells[surface.firstOctreeCell].bounds;
        }
    }
    std::uint32_t cell = 0u;
    while (cell < surface.octreeCellCount) {
        if constexpr (TrackDiagnostics) {
            ++scratch.meshCellVisits;
        }
        const CudaSceneOctreeCell &entry =
                cells[surface.firstOctreeCell + cell];
        if (!BoundsIntersect(placed.box, entry.bounds)) {
            cell += entry.subtreeEntryCount;
            continue;
        }
        if constexpr (TrackDiagnostics) {
            ++scratch.meshCellIntersections;
        }
        ++cell;
        if (!entry.containsTriangle ||
            entry.triangleIndex >= surface.triangleCount) {
            continue;
        }
        if constexpr (TrackDiagnostics) {
            ++scratch.meshTriangleCells;
            ++scratch.triangleTests;
        }
        const CudaSceneTriangle &triangle =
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
        GmVec3 triangleNormal = triangle.normal;
        SphereContact contact;
        if (CollideLeaf<Sphere>(
                    placed, radii.y, triangleVertices,
                    triangleNormal, contact)) {
            if constexpr (TrackDiagnostics) {
                ++scratch.triangleHits;
            }
            AddLeafContact<Sphere>(
                    scene, configuration, surface, surface.localToWorld,
                    surfaceIndex, actorIndex, shape, shapeIndex, radii,
                    inverseRadii,
                    placed, triangle.material, triangleNormal, contact,
                    scratch);
            if (scratch.overflow) return;
        }
    }
}

template <bool TrackDiagnostics, typename Scratch>
__device__ inline void SphereMesh(
        const CudaPackedSceneHeader *scene,
        const CudaPackedStaticConfigurationHeader *configuration,
        const CudaSceneSurface &surface,
        std::uint32_t surfaceIndex,
        std::uint32_t actorIndex,
        const CudaVehicleCollisionShape &shape,
        std::uint32_t shapeIndex,
        const GmIso4 &shapeWorld,
        Scratch &scratch) {
    ShapeMesh<TrackDiagnostics, true>(
            scene, configuration, surface, surfaceIndex, actorIndex,
            shape, shapeIndex, shapeWorld, scratch);
}

template <bool TrackDiagnostics, typename Scratch>
__device__ inline void EllipsoidMesh(
        const CudaPackedSceneHeader *scene,
        const CudaPackedStaticConfigurationHeader *configuration,
        const CudaSceneSurface &surface,
        std::uint32_t surfaceIndex,
        std::uint32_t actorIndex,
        const CudaVehicleCollisionShape &shape,
        std::uint32_t shapeIndex,
        const GmIso4 &shapeWorld,
        Scratch &scratch) {
    ShapeMesh<TrackDiagnostics, false>(
            scene, configuration, surface, surfaceIndex, actorIndex,
            shape, shapeIndex, shapeWorld, scratch);
}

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
        const CudaPackedSceneHeader *scene,
        std::uint32_t surfaceIndex) {
    return scene->movers.count != 0u &&
            SceneSection<CudaSceneSurfaceMotion>(
                    scene, scene->surfaceMotions)[surfaceIndex].mover !=
                    CudaSceneSurfaceMotion::Still;
}

// Where a moving block is (ReplayStaticCorpus::MoveTo).
template<typename Math = MotionMath>
__device__ __noinline__ GmIso4 MoverLocation(
        const CudaPackedSceneHeader *scene,
        const CudaSceneMover &mover,
        std::uint32_t clockMs) {
    return tmunlimiter_motion::MovedLocation<Math>(
            {SceneSection<tmunlimiter_motion::Key>(
                     scene, scene->motionKeys) + mover.firstKey,
             mover.keyCount, mover.wave},
            mover.blockLocation, clockMs);
}

// StaticSceneModel::BoostAxis of a surface that moves.
__device__ inline GmVec3 MovedBoostAxis(
        const CudaPackedSceneHeader *scene,
        std::uint32_t surfaceIndex,
        std::uint32_t clockMs) {
    const CudaSceneMover &mover = SceneSection<CudaSceneMover>(
            scene, scene->movers)[SceneSection<CudaSceneSurfaceMotion>(
            scene, scene->surfaceMotions)[surfaceIndex].mover];
    return Scale(MoverLocation(scene, mover, clockMs).rotation.basisZ,
                 mover.forwardLength);
}

// The same where scripts have put the block.
__device__ inline GmVec3 PlacedBoostAxis(
        const CudaPackedSceneHeader *scene,
        std::uint32_t surfaceIndex,
        const GmIso4 &location) {
    return Scale(location.rotation.basisZ,
                 SceneSection<CudaSceneMover>(scene, scene->movers)
                         [SceneSection<CudaSceneSurfaceMotion>(
                                  scene, scene->surfaceMotions)[surfaceIndex]
                                  .mover]
                                 .forwardLength);
}

// The contacts of a shape of the car with a surface that moves, when its
// block is at `location`.
template<bool TrackDiagnostics, typename Scratch>
__device__ __forceinline__ Status SurfaceContactsAt(
        const CudaPackedSceneHeader *scene,
        const CudaPackedStaticConfigurationHeader *configuration,
        std::uint32_t surfaceIndex,
        const CudaVehicleCollisionShape &shape,
        std::uint32_t shapeIndex,
        const GmIso4 &shapeWorld,
        GmIso4 location,
        Scratch &scratch) {
    CudaSceneSurface surface = SceneSection<CudaSceneSurface>(
            scene, scene->surfaces)[surfaceIndex];
    if (surface.type != static_cast<std::uint32_t>(
                GmSurf::EGmSurfType::Mesh)) {
        return Status::UnsupportedGeometry;
    }
    const CudaSceneSurfaceMotion motion =
            SceneSection<CudaSceneSurfaceMotion>(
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
        const CudaPackedSceneHeader *scene,
        const CudaPackedStaticConfigurationHeader *configuration,
        std::uint32_t surfaceIndex,
        const CudaVehicleCollisionShape &shape,
        std::uint32_t shapeIndex,
        const GmIso4 &shapeWorld,
        std::uint32_t clockMs,
        Scratch &scratch) {
    const std::uint32_t mover = SceneSection<CudaSceneSurfaceMotion>(
            scene, scene->surfaceMotions)[surfaceIndex].mover;
    return SurfaceContactsAt<TrackDiagnostics>(
            scene, configuration, surfaceIndex, shape, shapeIndex, shapeWorld,
            MoverLocation(scene,
                          SceneSection<CudaSceneMover>(
                                  scene, scene->movers)[mover],
                          clockMs),
            scratch);
}

// The same where scripts have put the block.
template<bool TrackDiagnostics, typename Scratch>
__device__ __noinline__ Status PlacedSurfaceContacts(
        const CudaPackedSceneHeader *scene,
        const CudaPackedStaticConfigurationHeader *configuration,
        std::uint32_t surfaceIndex,
        const CudaVehicleCollisionShape &shape,
        std::uint32_t shapeIndex,
        const GmIso4 &shapeWorld,
        const GmIso4 &location,
        Scratch &scratch) {
    return SurfaceContactsAt<TrackDiagnostics>(
            scene, configuration, surfaceIndex, shape, shapeIndex, shapeWorld,
            location, scratch);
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

__device__ inline void AddContactBlock(
        CudaContactBlocks &blocks,
        std::uint32_t firstActor,
        std::uint32_t end,
        bool &overflow,
        OverflowReason &reason) {
    if (blocks.count >= ContactBlockCapacity) {
        overflow = true;
        reason = OverflowReason::ContactBlockCapacity;
        return;
    }
    blocks.end[blocks.count] = static_cast<std::uint16_t>(end);
    blocks.firstActor[blocks.count] = firstActor;
    ++blocks.count;
}

// Whether a contact that is not a face's own is one of a face among these.
template <typename Collision, typename Primary>
__device__ inline bool BelongsTo(
        const Collision &collision,
        const Primary &primary) {
    return NearlyEqual(collision.extraNegated, primary.extraNegated) ||
            SphereNormalAlignment <
                    Dot(collision.impulseNormal, primary.impulseNormal);
}

__device__ inline void MergeShapeContacts(
        CudaCollisionScratch &scratch) {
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
        const CudaCollision &collision =
                ShapeCollisionAt(scratch, index);
        if (collision.sphereMergePrimary) continue;
        std::uint32_t target = firstTarget;
        while (target < targetAfterPrimaries &&
               !BelongsTo(collision, CollisionAt(scratch, target))) {
            ++target;
        }
        if (target == targetAfterPrimaries) {
            AddMain(scratch, collision);
        }
    }
    scratch.shapeCollisionCount = 0u;
    AddContactBlock(scratch.contactBlocks, firstActor,
                    scratch.collisionCount, scratch.overflow,
                    scratch.overflowReason);
}

__device__ inline void FinishMerging(CudaCollisionScratch &) {}

// Puts the merged contacts into the first places, in order.
__device__ __noinline__ inline void PackMergedContacts(
        CudaCollisionSearchScratch &scratch) {
    const std::uint32_t count = scratch.collisionCount;
    for (std::uint32_t position = 0u; position < count; ++position) {
        const std::uint32_t from = ResponseOrderAt(scratch, position);
        if (from == position) continue;
        const auto target = PlacedCollisionAt(scratch, position);
        const auto source = PlacedCollisionAt(scratch, from);
        const CudaCollision displaced{
                target.separation, target.impulseNormal,
                target.contactPoint, target.materialA, target.materialB,
                target.sphereMergePrimary, target.extraNegated,
                target.movingShapeIndex, target.staticSurfaceIndex,
                target.staticActorIndex};
        const auto copy = [](const auto &to, const auto &value) {
            // (references: what they refer to is written)
            auto place = to;
            place.separation = value.separation;
            place.impulseNormal = value.impulseNormal;
            place.contactPoint = value.contactPoint;
            place.materialA = value.materialA;
            place.materialB = value.materialB;
            place.sphereMergePrimary = value.sphereMergePrimary;
            place.extraNegated = value.extraNegated;
            place.movingShapeIndex = value.movingShapeIndex;
            place.staticSurfaceIndex = value.staticSurfaceIndex;
            place.staticActorIndex = value.staticActorIndex;
        };
        copy(target, source);
        copy(source, displaced);
        ResponseOrderAt(scratch, position) =
                static_cast<std::uint16_t>(position);
        // Whoever was here is there now.
        for (std::uint32_t later = position + 1u; later < count; ++later) {
            if (ResponseOrderAt(scratch, later) == position) {
                ResponseOrderAt(scratch, later) =
                        static_cast<std::uint16_t>(from);
                break;
            }
        }
    }
    scratch.placedCollisionCount = count;
}

// The same in the search's memory: the contacts stay where they were written,
// and only their order is made.
__device__ inline void MergeShapeContacts(
        CudaCollisionSearchScratch &scratch) {
    const std::uint32_t count = scratch.shapeCollisionCount;
    if (count == 0u) return;
    const std::uint32_t firstPlace = scratch.placedCollisionCount;
    const std::uint32_t firstTarget = scratch.collisionCount;
    std::uint32_t end = firstTarget;
    const auto add = [&](std::uint32_t place) {
        if (end >= CollisionCapacity) {
            scratch.overflow = true;
            scratch.overflowReason = OverflowReason::CollisionCapacity;
            return;
        }
        ResponseOrderAt(scratch, end++) =
                static_cast<std::uint16_t>(place);
    };
    if (count == 1u) {
        add(firstPlace);
    } else {
        for (std::uint32_t index = 0u; index < count; ++index) {
            if (PlacedCollisionAt(
                        scratch, firstPlace + index).sphereMergePrimary) {
                add(firstPlace + index);
            }
        }
    }
    const std::uint32_t afterPrimaries = end;
    if (afterPrimaries - firstTarget != count) {
        for (std::uint32_t index = 0u; index < count; ++index) {
            const auto collision =
                    PlacedCollisionAt(scratch, firstPlace + index);
            if (collision.sphereMergePrimary) continue;
            std::uint32_t target = firstTarget;
            while (target < afterPrimaries &&
                   !BelongsTo(
                           collision,
                           PlacedCollisionAt(
                                   scratch,
                                   ResponseOrderAt(scratch, target)))) {
                ++target;
            }
            if (target == afterPrimaries) add(firstPlace + index);
        }
    }
    const std::uint32_t firstActor =
            PlacedCollisionAt(scratch, firstPlace).staticActorIndex;
    scratch.shapeCollisionCount = 0u;
    scratch.shapeCollisionStart = 0u;
    scratch.collisionCount = end;
    scratch.placedCollisionCount = firstPlace + count;
    AddContactBlock(scratch.contactBlocks, firstActor, end,
                    scratch.overflow, scratch.overflowReason);
    // The next shape has to have room for all of its contacts.
    if (scratch.placedCollisionCount > CollisionCapacity) {
        PackMergedContacts(scratch);
    }
}

// The contacts of several shapes: a bit for each that is the first of its shape.
__device__ inline void MergeContactsOfShapes(
        CudaCollisionSearchScratch &scratch, std::uint32_t &firsts) {
    const std::uint32_t count = scratch.shapeCollisionCount;
    std::uint32_t bits = firsts;
    std::uint32_t start = 0u;
    firsts = 0u;
    while (start < count) {
        bits &= bits - 1u;
        const std::uint32_t end = bits == 0u ? count : LowestBit(bits);
        scratch.shapeCollisionCount = end - start;
        MergeShapeContacts(scratch);
        if (scratch.overflow) return;
        start = end;
    }
}

// The answer reads the list's own places only, and uses the others.
__device__ inline void FinishMerging(CudaCollisionSearchScratch &) {}

// The CPU queues each moving shape's merged contacts when the shape first
// collides and appends them after detection: by target group (1, 3, 4), in a
// group its corpora that are not static before its static tree, then
// traversal. Detection here goes shape by shape, so blocks of shapes that
// first collided in a later pass move behind the others. Contacts
// that compare equal for the response sort (a wheel on two coplanar
// surfaces) keep this order, and the last one names the wheel's material.
template <typename Scratch>
__device__ __noinline__ void OrderContactBlocks(
        Scratch &scratch,
        const CudaPackedSceneHeader *scene) {
    const CudaContactBlocks &blocks = scratch.contactBlocks;
    const CudaSceneActor *actors =
            SceneSection<CudaSceneActor>(scene, scene->actors);
    std::uint32_t rank[ContactBlockCapacity];
    std::uint32_t length[ContactBlockCapacity];
    bool ordered = true;
    for (std::uint32_t block = 0u; block < blocks.count; ++block) {
        const auto &item =
                actors[blocks.firstActor[block]].itemProperties;
        rank[block] = CudaContactRank(
                static_cast<std::uint32_t>(item.collisionGroup),
                item.collisionStatic, blocks.firstActor[block]);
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
        const CudaPackedSceneHeader *scene,
        const CudaSceneSurface &surface,
        const CudaCandidatePhysicsState &candidate) {
    return candidate.raceClips.meetsMovingTriggers != 0u ||
            static_cast<std::uint32_t>(
                    SceneSection<CudaSceneActor>(
                            scene, scene->actors)[surface.actorIndex].
                            itemProperties.collisionGroup) != 1u;
}

__device__ inline GmIso4 BodyPose(
        const CudaDynamicBodyState &body) {
    return {body.current.rotation, body.current.position};
}


__device__ inline GmIso4 ShapeBodyPose(
        const CudaVehicleCollisionShape &shape,
        const CudaCandidatePhysicsState &candidate) {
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
        const CudaVehicleCollisionShape *shapes,
        const CudaCandidatePhysicsState &candidate,
        const GmIso4 &bodyPose) {
    const CudaVehicleCollisionShape &shape = shapes[shapeIndex];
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
        const CudaVehicleCollisionShape &entry = shapes[node];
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
    // (one value after the other: the first nearly always tells)
#define FOREVERVALIDATOR_COMPARE_CONTACTS(value)          \
    {                                                     \
        const float leftValue = left.value;               \
        const float rightValue = right.value;             \
        if (!(rightValue <= leftValue)) return 1;         \
        if (rightValue < leftValue) return -1;            \
    }
    FOREVERVALIDATOR_COMPARE_CONTACTS(contactPoint.x)
    FOREVERVALIDATOR_COMPARE_CONTACTS(contactPoint.y)
    FOREVERVALIDATOR_COMPARE_CONTACTS(contactPoint.z)
    FOREVERVALIDATOR_COMPARE_CONTACTS(impulseNormal.x)
    FOREVERVALIDATOR_COMPARE_CONTACTS(impulseNormal.y)
    FOREVERVALIDATOR_COMPARE_CONTACTS(impulseNormal.z)
    FOREVERVALIDATOR_COMPARE_CONTACTS(separation.x)
    FOREVERVALIDATOR_COMPARE_CONTACTS(separation.y)
    FOREVERVALIDATOR_COMPARE_CONTACTS(separation.z)
#undef FOREVERVALIDATOR_COMPARE_CONTACTS
    if (!left.sphereMergePrimary &&
        right.sphereMergePrimary) {
        return -1;
    }
    return 1;
}

// More than eight contacts.
template <typename Scratch>
__device__ __noinline__ void SortManyForResponse(Scratch &scratch) {
    constexpr std::uint32_t Cutoff = 8u;
    constexpr std::uint32_t StackSize = 30u;
    std::uint32_t lowStack[StackSize];
    std::uint32_t highStack[StackSize];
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

// Up to eight: the search for the last one in what is left, again and again.
template <typename Scratch>
__device__ inline void SortFewForResponse(Scratch &scratch) {
    for (std::uint32_t high = scratch.collisionCount - 1u; high != 0u;
         --high) {
        std::uint32_t selected = 0u;
        for (std::uint32_t cursor = 1u; cursor <= high; ++cursor) {
            if (CompareForResponse(
                        OrderedCollisionAt(scratch, cursor),
                        OrderedCollisionAt(scratch, selected)) > 0) {
                selected = cursor;
            }
        }
        if (selected != high) SwapOrdered(scratch, selected, high);
    }
}

// The same in the search's memory, where the first value of each, which nearly
// always tells, and the order are at hand.
__device__ inline void SortFewForResponse(
        CudaCollisionSearchScratch &scratch) {
    const std::uint32_t count = scratch.collisionCount;
    float first[8];
    std::uint32_t place[8];
    for (std::uint32_t index = 0u; index < count; ++index) {
        place[index] = ResponseOrderAt(scratch, index);
        first[index] =
                CollisionAt(scratch, place[index]).contactPoint.x;
    }
    for (std::uint32_t high = count - 1u; high != 0u; --high) {
        std::uint32_t selected = 0u;
        float selectedFirst = first[0];
        for (std::uint32_t cursor = 1u; cursor <= high; ++cursor) {
            const float cursorFirst = first[cursor];
            if (selectedFirst < cursorFirst) continue;
            if (selectedFirst == cursorFirst &&
                CompareForResponse(
                        CollisionAt(scratch, place[cursor]),
                        CollisionAt(scratch, place[selected])) <= 0) {
                continue;
            }
            selected = cursor;
            selectedFirst = cursorFirst;
        }
        if (selected != high) {
            const std::uint32_t swapped = place[selected];
            place[selected] = place[high];
            place[high] = swapped;
            first[selected] = first[high];
            // (what is at the end is not looked at again)
        }
    }
    for (std::uint32_t index = 0u; index < count; ++index) {
        ResponseOrderAt(scratch, index) =
                static_cast<std::uint16_t>(place[index]);
    }
}

template <typename Scratch>
__device__ inline void SortForResponse(
        Scratch &scratch,
        const CudaPackedSceneHeader *scene = nullptr) {
    InitializeResponseOrder(scratch);
    if (scene != nullptr) {
        if (scratch.contactBlocks.count > 1u) {
            OrderContactBlocks(scratch, scene);
        }
    }
    if (scratch.collisionCount < 2u) return;
    if (scratch.collisionCount <= 8u) {
        SortFewForResponse(scratch);
    } else {
        SortManyForResponse(scratch);
    }
}

// True in every thread that asks if it is in any: they then make their near
// lists together, and rarely, instead of each while the others wait.
__device__ inline bool InAnyThread(bool value) {
#if defined(FOREVERVALIDATOR_CUDA_CODE_ON_PROCESSOR) || \
        !FOREVERVALIDATOR_NEAR_TOGETHER
    return value;
#elif defined(__HIP_PLATFORM_AMD__)
    return __any(value ? 1 : 0) != 0;
#else
    return __any_sync(__activemask(), value ? 1 : 0) != 0;
#endif
}

// The near list: cells with a triangle around the car, each with a box in the
// steps of a grid that holds the car and what it moves in the next ticks. While
// all shapes' boxes are in the grid, every cell that one of them meets is in the
// list, in the order of the walk through everything. The collision itself looks
// at the cell's own box again, so the list and the boxes only have to hold
// enough, never the same in two threads or versions.
//
// Boxes are compared in whole steps, four shapes at once: 0 to 127 in a byte,
// whose highest bit tells whether a difference is negative.
constexpr float NearGridSteps = 126.0f;
// By how much a box is larger than it has to be, in steps, for the rounding on
// the way into the grid.
constexpr float NearGridRoom = 0.0625f;
constexpr std::uint32_t NearWholeSurface = UINT32_MAX;

// The shapes' boxes in the grid: the shape's byte in each value.
struct NearShapeBoxes {
    std::uint32_t least[3][2];
    std::uint32_t most[3][2];  // each with its highest bit set
    GmVec3 lower;              // of all, in the world
    GmVec3 upper;
};

constexpr float NearHorizonTicks = FOREVERVALIDATOR_NEAR_TICKS;
constexpr float NearMargin = FOREVERVALIDATOR_NEAR_MARGIN;

// False if one is not in the grid (or no number).
template <bool EightOrderedEllipsoids>
__device__ inline bool PlaceNearShapes(
        const CudaVehicleCollisionShape *shapes,
        std::uint32_t shapeCount,
        const CudaCandidatePhysicsState &candidate,
        const GmIso4 &bodyPose,
        const GmVec3 &gridLower,
        const GmVec3 &gridSteps,
        float reach,
        NearShapeBoxes &boxes) {
    std::uint64_t least[3] = {0u, 0u, 0u};
    std::uint64_t most[3] = {0u, 0u, 0u};
    bool within = true;
    const auto take = [&within](float distance, float steps, float room) {
        const float value = distance * steps + room;
        within = within && value >= 0.0f && value <= NearGridSteps;
        return static_cast<std::uint32_t>(
                fminf(fmaxf(value, 0.0f), NearGridSteps));
    };
    // (the last shape's byte ends up highest)
    const auto push = [](std::uint64_t &bytes, std::uint32_t value) {
        bytes = (bytes >> 8u) |
                (static_cast<std::uint64_t>(value) << 56u);
    };
    for (std::uint32_t shapeIndex = 0u; shapeIndex < shapeCount;
         ++shapeIndex) {
        const GmBoxAligned box = TransformBox(
                shapes[shapeIndex].localBounds,
                ShapeWorldPose(shapeIndex, shapes, candidate, bodyPose));
        within = within &&
                fmaxf(fmaxf(box.halfExtents.x, box.halfExtents.y),
                      box.halfExtents.z) <= reach;
        const GmVec3 lower = Subtract(box.center, box.halfExtents);
        const GmVec3 upper = Add(box.center, box.halfExtents);
        if (shapeIndex == 0u) {
            boxes.lower = lower;
            boxes.upper = upper;
        } else {
            boxes.lower = {fminf(boxes.lower.x, lower.x),
                           fminf(boxes.lower.y, lower.y),
                           fminf(boxes.lower.z, lower.z)};
            boxes.upper = {fmaxf(boxes.upper.x, upper.x),
                           fmaxf(boxes.upper.y, upper.y),
                           fmaxf(boxes.upper.z, upper.z)};
        }
        push(least[0], take(lower.x - gridLower.x, gridSteps.x, -NearGridRoom));
        push(least[1], take(lower.y - gridLower.y, gridSteps.y, -NearGridRoom));
        push(least[2], take(lower.z - gridLower.z, gridSteps.z, -NearGridRoom));
        push(most[0], (take(upper.x - gridLower.x, gridSteps.x, NearGridRoom) +
                       1u) | 0x80u);
        push(most[1], (take(upper.y - gridLower.y, gridSteps.y, NearGridRoom) +
                       1u) | 0x80u);
        push(most[2], (take(upper.z - gridLower.z, gridSteps.z, NearGridRoom) +
                       1u) | 0x80u);
    }
    const std::uint32_t unused = 8u * (8u - shapeCount);
    for (std::uint32_t axis = 0u; axis < 3u; ++axis) {
        if constexpr (!EightOrderedEllipsoids) {
            least[axis] >>= unused;
            most[axis] >>= unused;
        }
        boxes.least[axis][0] = static_cast<std::uint32_t>(least[axis]);
        boxes.least[axis][1] = static_cast<std::uint32_t>(least[axis] >> 32u);
        boxes.most[axis][0] = static_cast<std::uint32_t>(most[axis]);
        boxes.most[axis][1] = static_cast<std::uint32_t>(most[axis] >> 32u);
    }
    return within;
}

// A box of the world in the grid's steps, larger by the room on all sides; false
// if it is beyond the grid.
__device__ inline bool PlaceNearCellBox(
        const GmBoxAligned &box,
        const GmVec3 &room,
        const CudaCollisionSearchScratch &scratch,
        CudaNearCellBox &result) {
    std::uint32_t words[3];
    bool meets = true;
    const auto along = [&](float center, float half, float room, float lower,
                           float steps) {
        const float least =
                ((center - lower) - (half + room)) * steps - NearGridRoom;
        const float most =
                ((center - lower) + (half + room)) * steps + NearGridRoom;
        if (most < 0.0f || least > NearGridSteps) meets = false;
        return static_cast<std::uint32_t>(
                       fminf(fmaxf(least, 0.0f), NearGridSteps)) |
                ((static_cast<std::uint32_t>(
                          fminf(fmaxf(most, 0.0f), NearGridSteps)) +
                  1u) |
                 0x80u)
                        << 8u;
    };
    words[0] = along(box.center.x, box.halfExtents.x, room.x,
                     scratch.nearLower.x, scratch.nearSteps.x);
    words[1] = along(box.center.y, box.halfExtents.y, room.y,
                     scratch.nearLower.y, scratch.nearSteps.y);
    words[2] = along(box.center.z, box.halfExtents.z, room.z,
                     scratch.nearLower.z, scratch.nearSteps.z);
    result.xy = words[0] | words[1] << 16u;
    result.z = words[2];
    return meets;
}

// The planes and triangles of the near list. A shape makes no contact with a triangle whose
// plane its center is behind, or farther before than the shape reaches; all of
// it is sure to a few millimeters here, and the exact collision decides beyond
// that.
constexpr float NearPlaneNormalSteps = 63.0f;
constexpr float NearPlaneDistanceSteps = 1023.0f;
// What a normal's axis may be off, a little more than half a step.
constexpr float NearPlaneNormalError = 0.00797f;
// What the roundings of the exact collision and of the way here may amount to
// for a plane: where it could be more there is none. The room is a little larger,
// for the roundings of the bounds themselves.
constexpr float NearPlaneRoundings = 0.02f;
constexpr float NearPlaneRoom = 0.022f;

// What a triangle's room is where nothing is known of it.
constexpr float NearNoRoom = 1.0e9f;

// The triangle for the shapes to be compared with, and its plane; 0 if there is
// none good enough. False if no shape in the region can touch it.
__device__ inline bool PlaceNearTriangle(
        const CudaSceneMeshLeaf &leaf,
        const GmIso4 &toWorld,
        const GmVec3 *normal,  // the mesh's own, where a sphere asks for it
        const GmBoxAligned &region,
        float reach,
        float flatness,
        float distanceStep,
        CudaNearTriangle &triangle,
        std::uint32_t &plane) {
    constexpr float FloatEpsilon = 1.1920928955078125e-7f;
    plane = 0u;
    const GmVec3 edge01 = TransformDirection(
            toWorld.rotation, Subtract(leaf.vertices[1], leaf.vertices[0]));
    const GmVec3 edge02 = TransformDirection(
            toWorld.rotation, Subtract(leaf.vertices[2], leaf.vertices[0]));
    const GmVec3 cross = Cross(edge01, edge02);
    const auto length = [](const GmVec3 &value) {
        return exact::Sqrt(Dot(value, value));
    };
    const auto size = [](const GmVec3 &value) {
        return (fabsf(value.x) + fabsf(value.y)) + fabsf(value.z);
    };
    const float crossLength = length(cross);
    const GmVec3 start = Subtract(
            TransformPoint(toWorld, leaf.vertices[0]), region.center);
    triangle.corners[0] = start;
    triangle.corners[1] = Add(start, edge01);
    triangle.corners[2] = Add(start, edge02);
    // From the shape's center to the triangle's first corner at most.
    const float far = length(start) + length(region.halfExtents);
    // How far the exact collision's distances may be from those here, where there
    // is a contact: then a point of the triangle is within reach of the center.
    // First the way into the mesh's space and here: a turn and a step are off by
    // 4 halves of an epsilon of the sizes in it on each axis (once for the
    // center, twice for the surface's place). All of a triangle and a shape goes
    // the same way. Then each corner's own way into the unit sphere's space.
    // What that does to the plane and the edges at the center is each corner's
    // share of it: 1 at most in the triangle, and as much more next to it as the
    // way there is of the triangle's height. Last the products of the edges
    // there, where a flat ellipsoid makes them longer: they tilt the plane
    // around the first corner. (2e-5: that the shapes' turns are no exact ones)
    const float common = 4.0f * FloatEpsilon *
            (1.0f + size(region.center) + size(region.halfExtents) +
             3.0f * size(toWorld.translation));
    const float corner = 7.0f * FloatEpsilon *
            (2.0f * fmaxf(fmaxf(size(leaf.vertices[0]),
                                size(leaf.vertices[1])),
                          size(leaf.vertices[2])) +
             far);
    const float length01 = length(edge01);
    const float length02 = length(edge02);
    const float sides = 2.0f * (length01 + length02);
    const float tilt = 4.0f * FloatEpsilon * flatness * length01 * length02;
    if (!(crossLength > 1.0e-12f)) return true;
    const float perLength = exact::Divide(1.0f, crossLength);
    const float own = 5.0e-5f * reach + 2.0e-6f * far +
            corner * (3.0f + 2.0f * reach * sides * perLength) +
            tilt * far * perLength;
    const float off = common + own;
    const GmVec3 direction = Scale(cross, perLength);
    if (normal != nullptr) {
        const GmVec3 given = TransformDirection(toWorld.rotation, *normal);
        if (!(size(Subtract(given, direction)) * far < 0.0005f)) return true;
    }
    // (twice what is not counted for both already: once for the exact collision,
    // once for the comparison here)
    triangle.room = common + 2.0f * own + 0.001f;
    if (!(off < 0.9f * NearPlaneRoundings)) return true;
    const float distance = Dot(direction, start);
    const float across = (fabsf(direction.x) * region.halfExtents.x +
                          fabsf(direction.y) * region.halfExtents.y) +
            fabsf(direction.z) * region.halfExtents.z;
    if (across - distance < -NearPlaneRoom ||
        -across - distance > reach + NearPlaneRoom) {
        return false;
    }
    const auto steps = [](float value, float limit) {
        return static_cast<std::uint32_t>(
                fminf(fmaxf(value * limit + (limit + 1.5f), 1.0f),
                      2.0f * limit + 1.0f));
    };
    const float share = distance * distanceStep;
    if (!(fabsf(share) <= NearPlaneDistanceSteps)) return true;
    plane = steps(direction.x, NearPlaneNormalSteps) |
            steps(direction.y, NearPlaneNormalSteps) << 7u |
            steps(direction.z, NearPlaneNormalSteps) << 14u |
            static_cast<std::uint32_t>(
                    share + (NearPlaneDistanceSteps + 1.5f))
                    << 21u;
    return true;
}

// Whether each of the shapes' turns is one, up to the rounding: the planes take
// that for granted.
__device__ inline bool ShapesTurnOnly(
        const CudaVehicleCollisionShape *shapes,
        std::uint32_t shapeCount,
        const CudaCandidatePhysicsState &candidate,
        const GmIso4 &bodyPose) {
    bool turns = true;
    for (std::uint32_t index = 0u; index < shapeCount; ++index) {
        const GmMat3 turn = ShapeWorldPose(
                index, shapes, candidate, bodyPose).rotation;
        const GmVec3 offX = Subtract(Cross(turn.basisY, turn.basisZ),
                                     turn.basisX);
        const GmVec3 offY = Subtract(Cross(turn.basisZ, turn.basisX),
                                     turn.basisY);
        const GmVec3 offZ = Subtract(Cross(turn.basisX, turn.basisY),
                                     turn.basisZ);
        turns = turns && Dot(offX, offX) < 1.0e-10f &&
                Dot(offY, offY) < 1.0e-10f && Dot(offZ, offZ) < 1.0e-10f &&
                fabsf(Dot(turn.basisX, turn.basisX) - 1.0f) < 1.0e-5f;
    }
    return turns;
}

// A shape as the near list's planes and triangles take it.
struct NearShape {
    GmVec3 center;  // from the grid's
    GmMat3 axes;
    GmVec3 radii;
    GmVec3 perRadius;
    float perLeastRadius;
    float roomBehind;
    float roomBefore;
};

__device__ inline NearShape PlaceNearShape(
        const GmIso4 &shapeWorld,
        const GmVec3 &radii,
        const CudaCollisionSearchScratch &scratch) {
    NearShape result;
    result.center = Subtract(shapeWorld.translation, scratch.nearCenter);
    result.axes = shapeWorld.rotation;
    result.radii = radii;
    result.perRadius = InverseRadii(radii);
    result.perLeastRadius =
            fmaxf(fmaxf(result.perRadius.x, result.perRadius.y),
                  result.perRadius.z);
    result.roomBehind = NearPlaneRoom + scratch.nearPlaneStep +
            NearPlaneNormalError *
                    ((fabsf(result.center.x) + fabsf(result.center.y)) +
                     fabsf(result.center.z));
    result.roomBefore = result.roomBehind +
            1.8f * NearPlaneNormalError *
                    fmaxf(fmaxf(radii.x, radii.y), radii.z);
    return result;
}

__device__ inline bool ReachesPlane(
        const NearShape &shape,
        std::uint32_t plane,
        float distanceStep) {
    if (plane == 0u) return true;
    const auto axis = [](std::uint32_t value) {
        return __int2float_rn(static_cast<std::int32_t>(value & 0x7fu) - 64) *
                (1.0f / NearPlaneNormalSteps);
    };
    const GmVec3 normal = {axis(plane), axis(plane >> 7u), axis(plane >> 14u)};
    const float distance = __int2float_rn(
                                   static_cast<std::int32_t>(plane >> 21u) -
                                   1024) *
            distanceStep;
    const float before = Dot(normal, shape.center) - distance;
    if (before < -shape.roomBehind) return false;
    const float beyond = before - shape.roomBefore;
    if (!(beyond > 0.0f)) return true;
    const float x = Dot(normal, shape.axes.basisX) * shape.radii.x;
    const float y = Dot(normal, shape.axes.basisY) * shape.radii.y;
    const float z = Dot(normal, shape.axes.basisZ) * shape.radii.z;
    return !(beyond * beyond > ((x * x + y * y) + z * z) * 1.0001f);
}

// (A sphere comes with its radius squared if that is more: so far away the exact
// collision still takes the end of an edge, EmitEndpointB.)
//
// False only if the exact collision finds no contact: that takes a point of the
// triangle in the shape, and the center before the plane. Where the shape is the
// unit sphere, it is before the plane by more than 1, behind it, or one of the
// edges has all of the triangle beyond the circle that the plane cuts out of the
// sphere. The triangle's room is at most so much there as the least radius says.
__device__ inline bool ReachesTriangle(
        const NearShape &shape, const CudaNearTriangle &triangle) {
    GmVec3 corners[3];
#pragma unroll
    for (std::uint32_t corner = 0u; corner < 3u; ++corner) {
        const GmVec3 from = Subtract(triangle.corners[corner], shape.center);
        corners[corner] = {
                Dot(from, shape.axes.basisX) * shape.perRadius.x,
                Dot(from, shape.axes.basisY) * shape.perRadius.y,
                Dot(from, shape.axes.basisZ) * shape.perRadius.z,
        };
    }
    const GmVec3 normal = Cross(Subtract(corners[1], corners[0]),
                                Subtract(corners[2], corners[0]));
    const float normalSquared = Dot(normal, normal);
    const float before = -Dot(corners[0], normal);
    const float beforeSquared = before * before;
    const float room = triangle.room * shape.perLeastRadius;
    const float reach = 1.0f + room;
    // (all by the normal's length squared)
    const float along = reach * reach * normalSquared - beforeSquared;
    bool apart = along < 0.0f ||
            (before < 0.0f && beforeSquared > room * room * normalSquared);
#pragma unroll
    for (std::uint32_t corner = 0u; corner < 3u; ++corner) {
        const GmVec3 edge = Subtract(
                corners[corner == 2u ? 0u : corner + 1u], corners[corner]);
        const float beyond = -Dot(corners[corner], Cross(edge, normal));
        apart = apart ||
                (beyond > 0.0f &&
                 beyond * beyond > Dot(edge, edge) * along * 1.0001f);
    }
    return !apart;
}

// What the count is where the list has no room for all.
constexpr std::uint32_t NearCellsTooMany = UINT32_MAX;

// Makes the grid and the list. False if the list has no room for all, or, with
// no grid, if the car is nowhere.
__device__ __noinline__ inline bool CollectNearCells(
        const CudaPackedSceneHeader *scene,
        const CudaVehicleCollisionShape *shapes,
        std::uint32_t shapeCount,
        const CudaCandidatePhysicsState &candidate,
        const GmIso4 &bodyPose,
        const GmVec3 &carLower,
        const GmVec3 &carUpper,
        const GmVec3 &travel,
        float margin,
        CudaCollisionSearchScratch &scratch) {
    constexpr float FloatEpsilon = 1.1920928955078125e-7f;
    scratch.nearCellCount = 0u;
    scratch.surfaceCacheValid = false;
    const GmVec3 lower = {
            carLower.x + fminf(travel.x, 0.0f) - margin,
            carLower.y + fminf(travel.y, 0.0f) - margin,
            carLower.z + fminf(travel.z, 0.0f) - margin,
    };
    const GmVec3 upper = {
            carUpper.x + fmaxf(travel.x, 0.0f) + margin,
            carUpper.y + fmaxf(travel.y, 0.0f) + margin,
            carUpper.z + fmaxf(travel.z, 0.0f) + margin,
    };
    // (no grid farther out than that: its steps would drown in the rounding)
    const float farthest =
            fmaxf(fmaxf(fmaxf(fabsf(lower.x), fabsf(upper.x)),
                        fmaxf(fabsf(lower.y), fabsf(upper.y))),
                  fmaxf(fabsf(lower.z), fabsf(upper.z)));
    if (!(farthest < 60000.0f) || !(lower.x < upper.x) ||
        !(lower.y < upper.y) || !(lower.z < upper.z)) {
        return false;
    }
    scratch.nearLower = lower;
    // (a step less than there are, for the shapes' room)
    scratch.nearSteps = {
            (NearGridSteps - 1.0f) / (upper.x - lower.x),
            (NearGridSteps - 1.0f) / (upper.y - lower.y),
            (NearGridSteps - 1.0f) / (upper.z - lower.z),
    };
    // What any box of a shape reaches from its center, however it is turned.
    float reach = 0.0f;
    for (std::uint32_t index = 0u; index < shapeCount; ++index) {
        const GmVec3 half = shapes[index].localBounds.halfExtents;
        reach = fmaxf(reach, exact::Sqrt(Dot(half, half)));
        if (shapes[index].surfaceType ==
            static_cast<std::uint32_t>(GmSurf::EGmSurfType::Sphere)) {
            reach = fmaxf(reach, half.y * half.y);
        }
    }
    scratch.nearReach = reach * 1.0001f;
    GmBoxAligned region = {
            Scale(Add(lower, upper), 0.5f),
            Scale(Subtract(upper, lower), 0.5f),
    };
    ExpandBoundsForRounding(region);
    const float planeRange =
            region.halfExtents.x + region.halfExtents.y + region.halfExtents.z;
    scratch.nearCenter = region.center;
    scratch.nearPlaneStep = planeRange / NearPlaneDistanceSteps;
    const float planeStepsPerMeter = NearPlaneDistanceSteps / planeRange;
    bool planes = FOREVERVALIDATOR_NEAR_PLANES != 0 &&
            ShapesTurnOnly(shapes, shapeCount, candidate, bodyPose);
    bool spheres = false;
    // How much longer than high an ellipsoid makes a triangle's edges at most.
    float flatness = 1.0f;
    for (std::uint32_t index = 0u; index < shapeCount; ++index) {
        spheres = spheres ||
                shapes[index].surfaceType ==
                        static_cast<std::uint32_t>(GmSurf::EGmSurfType::Sphere);
        const GmVec3 half = shapes[index].localBounds.halfExtents;
        const float least = fminf(fminf(half.x, half.y), half.z);
        flatness = fmaxf(
                flatness,
                exact::Divide((half.x * half.y) * half.z,
                              (least * least) * least));
    }

    const CudaSceneSurface *surfaces =
            SceneSection<CudaSceneSurface>(scene, scene->surfaces);
    const CudaSceneAccelerationCell *acceleration =
            SceneSection<CudaSceneAccelerationCell>(
                    scene, scene->accelerationCells);
    const CudaSceneMeshCell *cells =
            SceneSection<CudaSceneMeshCell>(scene, scene->meshCells);
    const CudaSceneSurfacePlace *places =
            SceneSection<CudaSceneSurfacePlace>(scene, scene->surfacePlaces);
    const CudaSceneMeshLeaf *leaves =
            SceneSection<CudaSceneMeshLeaf>(scene, scene->meshLeaves);
    const auto tooMany = [&scratch] {
        scratch.nearCellCount = NearCellsTooMany;
        scratch.surfaceCacheValid = true;
        return false;
    };
    const auto add = [&](const CudaNearCellBox &box, std::uint32_t cell,
                         std::uint32_t plane, CudaNearTriangle &triangle,
                         std::uint32_t surfaceIndex) {
        if (scratch.nearCellCount >= NearCellCapacity) return false;
        NearCellBoxAt(scratch, scratch.nearCellCount) = box;
        NearPlaneAt(scratch, scratch.nearCellCount) = plane;
        triangle.cell = cell;
        triangle.surfaceIndex = surfaceIndex;
        NearTriangleAt(scratch, scratch.nearCellCount) = triangle;
        ++scratch.nearCellCount;
        return true;
    };
    constexpr std::uint32_t TargetGroups[] = {1u, 3u, 4u};
    for (std::uint32_t groupIndex = 0u; groupIndex < 3u; ++groupIndex) {
        const CudaSceneAccelerationRange range =
                scene->accelerationGroups[TargetGroups[groupIndex] - 1u];
        if (range.cellCount <= 1u) continue;
        std::uint32_t index = 0u;
        for (;;) {
            // To the next surface that meets the region.
            std::uint32_t surfaceIndex = UINT32_MAX;
            GmBoxAligned surfaceBounds;
            while (index < range.cellCount) {
                const CudaSceneAccelerationCell cell =
                        ReadScene(acceleration + range.firstCell + index);
                surfaceBounds = cell.bounds;
                if (!BoundsIntersect(region, surfaceBounds)) {
                    index += cell.subtreeEntryCount;
                    continue;
                }
                ++index;
                if (cell.surfaceIndex < scene->surfaces.count) {
                    surfaceIndex = cell.surfaceIndex;
                    break;
                }
            }
            if (surfaceIndex == UINT32_MAX) break;
            const CudaSceneSurface &surface = surfaces[surfaceIndex];
            const CudaSceneSurfacePlace place =
                    ReadScene(places + surfaceIndex);
            CudaNearCellBox box;
            CudaNearTriangle triangle;
            triangle.room = NearNoRoom;
            // How a box of the world grows on the way into the mesh's space and
            // back: by what the product of both turns' sizes has beyond 1.
            const GmMat3 toWorld = place.localToWorld.rotation;
            const GmMat3 toMesh = place.worldToLocal.rotation;
            const GmMat3 there = Compose(toMesh, toWorld);
            const auto absolute = [](const GmMat3 &matrix) {
                const auto of = [](const GmVec3 &value) {
                    return GmVec3{fabsf(value.x), fabsf(value.y),
                                  fabsf(value.z)};
                };
                return GmMat3{of(matrix.basisX), of(matrix.basisY),
                              of(matrix.basisZ)};
            };
            const GmVec3 grown = TransformDirection(
                    absolute(toWorld),
                    TransformDirection(absolute(toMesh), {1.0f, 1.0f, 1.0f}));
            const float skew = fmaxf(
                    fmaxf(fmaxf(fabsf(there.basisX.x - 1.0f),
                                fabsf(there.basisY.y - 1.0f)),
                          fmaxf(fabsf(there.basisZ.z - 1.0f),
                                fabsf(there.basisX.y) +
                                        fabsf(there.basisX.z))),
                    fmaxf(fabsf(there.basisY.x) + fabsf(there.basisY.z),
                          fabsf(there.basisZ.x) + fabsf(there.basisZ.y)));
            const float rounding = 64.0f * FloatEpsilon *
                    (1.0f + farthest +
                     fabsf(place.localToWorld.translation.x) +
                     fabsf(place.localToWorld.translation.y) +
                     fabsf(place.localToWorld.translation.z));
            // A surface that moves, or whose place is no rigid motion, is
            // looked at as a whole.
            if (surface.type != static_cast<std::uint32_t>(
                                        GmSurf::EGmSurfType::Mesh) ||
                Moves(scene, surfaceIndex) ||
                !(skew < 16.0f * FloatEpsilon)) {
                if (PlaceNearCellBox(
                            surfaceBounds, {rounding, rounding, rounding},
                            scratch, box) &&
                    !add(box, NearWholeSurface, 0u, triangle, surfaceIndex)) {
                    return tooMany();
                }
                continue;
            }
            const GmVec3 room = {
                    fmaxf(grown.x - 1.0f, 0.0f) * reach + rounding,
                    fmaxf(grown.y - 1.0f, 0.0f) * reach + rounding,
                    fmaxf(grown.z - 1.0f, 0.0f) * reach + rounding,
            };
            GmBoxAligned localRegion =
                    TransformBox(region, place.worldToLocal);
            ExpandBoundsForRounding(localRegion);
            std::uint32_t cell = 0u;
            while (cell < surface.octreeCellCount) {
                const std::uint32_t cellIndex =
                        surface.firstOctreeCell + cell;
                const CudaSceneMeshCell entry = ReadScene(cells + cellIndex);
                const GmBoxAligned bounds = entry.bounds;
                if (!BoundsIntersect(localRegion, bounds)) {
                    cell += entry.subtreeEntryCount;
                    continue;
                }
                ++cell;
                if (entry.hasTriangle == 0u) continue;
                if (!PlaceNearCellBox(
                            TransformBox(bounds, place.localToWorld), room,
                            scratch, box)) {
                    continue;
                }
                std::uint32_t plane = 0u;
                triangle.room = NearNoRoom;
                if (planes) {
                    const CudaSceneMeshLeaf leaf =
                            ReadScene(leaves + cellIndex);
                    GmVec3 normal;
                    if (spheres) {
                        normal = ReadScene(
                                         SceneSection<CudaSceneMeshLeafNormal>(
                                                 scene,
                                                 scene->meshLeafNormals) +
                                         cellIndex)
                                         .normal;
                    }
                    if (!PlaceNearTriangle(leaf, place.localToWorld,
                                     spheres ? &normal : nullptr, region,
                                     reach, flatness,
                                     planeStepsPerMeter, triangle, plane)) {
                        continue;
                    }
                }
                if (!add(box, cellIndex, plane, triangle, surfaceIndex)) {
                    return tooMany();
                }
            }
        }
    }
    scratch.surfaceCacheValid = true;
    return true;
}

// One of a word's bytes in all four.
template <std::uint32_t Byte>
__device__ inline std::uint32_t FourTimesByte(std::uint32_t word) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && \
        !defined(__HIP_PLATFORM_AMD__)
    return __byte_perm(word, 0u, 0x1111u * Byte);
#else
    // (two shifts with an addition: a product takes three steps on some cards)
    const std::uint32_t value = word >> (8u * Byte) & 0xffu;
    const std::uint32_t twice = value + (value << 8u);
    return twice + (twice << 16u);
#endif
}

// The contacts of a shape with a surface that the near list has as a whole.
template <typename Scripts>
__device__ __noinline__ Status WholeSurfaceContacts(
        const CudaPackedSceneHeader *scene,
        const CudaPackedStaticConfigurationHeader *configuration,
        const CudaCandidatePhysicsState &candidate,
        std::uint32_t surfaceIndex,
        const CudaVehicleCollisionShape &shape,
        std::uint32_t shapeIndex,
        const GmIso4 &shapeWorld,
        bool sphere,
        CudaCollisionSearchScratch &scratch,
        const Scripts &scripts) {
    const CudaSceneSurface &surface =
            SceneSection<CudaSceneSurface>(
                    scene, scene->surfaces)[surfaceIndex];
    const bool moves = Moves(scene, surfaceIndex);
    if constexpr (Scripts::Runs) {
        typename Scripts::BlockPlace place;
        if (moves && scripts.FindBlock(surface.actorIndex, place) &&
            place.moved) {
            return PlacedSurfaceContacts<false>(
                    scene, configuration, surfaceIndex, shape, shapeIndex,
                    shapeWorld, place.location, scratch);
        }
    }
    if (moves) {
        return MeetsMover(scene, surface, candidate)
                ? MovingSurfaceContacts<false>(
                          scene, configuration, surfaceIndex, shape,
                          shapeIndex, shapeWorld,
                          candidate.raceClips.blockClockMs, scratch)
                : Status::Success;
    }
    if (surface.type != static_cast<std::uint32_t>(
                                GmSurf::EGmSurfType::Mesh)) {
        return Status::UnsupportedGeometry;
    }
    if (sphere) {
        SphereMesh<false>(
                scene, configuration, surface, surfaceIndex,
                surface.actorIndex, shape, shapeIndex, shapeWorld, scratch);
    } else {
        EllipsoidMesh<false>(
                scene, configuration, surface, surfaceIndex,
                surface.actorIndex, shape, shapeIndex, shapeWorld, scratch);
    }
    return scratch.overflow ? Status::Overflow : Status::Success;
}

// A shape against the triangle of a cell.
template <bool Sphere>
__device__ inline void TryLeaf(
        const CudaPackedSceneHeader *scene,
        const CudaPackedStaticConfigurationHeader *configuration,
        const CudaSceneSurface &surface,
        const CudaSceneSurfacePlace &place,
        std::uint32_t surfaceIndex,
        const CudaSceneMeshLeaf *leaves,
        std::uint32_t cell,
        const CudaVehicleCollisionShape &shape,
        std::uint32_t shapeIndex,
        const GmIso4 &shapeWorld,
        CudaCollisionSearchScratch &scratch) {
    const GmVec3 radii = ShapeRadii(shape, Sphere);
    const GmVec3 inverseRadii =
            Sphere ? GmVec3{} : InverseRadii(radii);
    const ShapeOnMesh placed = PlaceShapeOnMesh<Sphere>(
            place.worldToLocal, radii, inverseRadii, shapeWorld);
    const CudaSceneMeshLeaf leaf = ReadScene(leaves + cell);
    if (!BoundsIntersect(placed.box, leaf.bounds)) return;
    GmVec3 triangleNormal;
    if constexpr (Sphere) {
        triangleNormal = ReadScene(SceneSection<CudaSceneMeshLeafNormal>(
                                           scene, scene->meshLeafNormals) +
                                   cell)
                                 .normal;
    }
    SphereContact contact;
    if (!CollideLeaf<Sphere>(placed, radii.y, leaf.vertices, triangleNormal,
                             contact)) {
        return;
    }
    AddLeafContact<Sphere>(
            scene, configuration, surface, place.localToWorld, surfaceIndex,
            place.actorIndex, shape, shapeIndex, radii, inverseRadii, placed,
            GmLocalMaterialIndex::FromIndex(
                    static_cast<std::uint16_t>(leaf.material)),
            triangleNormal, contact, scratch);
}

// How many triangles the shapes try at once at most; a shape and a cell each.
constexpr std::uint32_t NearTryCapacity = 48u;
constexpr std::uint32_t NearTryCellBits = 13u;
static_assert(NearCellCapacity <= 1u << NearTryCellBits);

// All contacts of the car, from the near list. False if there is none for it.
template <bool EightOrderedEllipsoids, typename Scripts>
__device__ inline bool DetectNearCells(
        const CudaPackedSceneHeader *scene,
        const CudaPackedStaticConfigurationHeader *configuration,
        const CudaCandidatePhysicsState &candidate,
        const GmIso4 &bodyPose,
        CudaCollisionSearchScratch &scratch,
        const Scripts &scripts,
        Status &status) {
    const CudaVehicleCollisionShape *shapes =
            tuning::Section<CudaVehicleCollisionShape>(
                    configuration, configuration->collisionShapes);
    const std::uint32_t shapeCount =
            EightOrderedEllipsoids
            ? 8u
            : configuration->collisionShapes.count;
    if (!scratch.surfaceCacheEnabled ||
        (!EightOrderedEllipsoids &&
         (shapeCount == 0u || shapeCount > 8u))) {
        return false;
    }
    NearShapeBoxes boxes;
    bool within = PlaceNearShapes<EightOrderedEllipsoids>(
            shapes, shapeCount, candidate, bodyPose,
            scratch.nearLower, scratch.nearSteps, scratch.nearReach,
                        boxes);
    if (InAnyThread(!within || !scratch.surfaceCacheValid)) {
        const float horizon =
                __int2float_rn(static_cast<std::int32_t>(
                        candidate.world.schemePeriodMs)) *
                (0.001f * NearHorizonTicks);
        const GmVec3 speed = candidate.body.current.linearSpeed;
        bool made = CollectNearCells(
                scene, shapes, shapeCount, candidate, bodyPose, boxes.lower,
                boxes.upper, Scale(speed, horizon), NearMargin, scratch);
        if (!made && scratch.surfaceCacheValid) {
            // Where there is too much around the car, only what is next to it;
            // and if that is too much, no list until it is out of the grid.
            const GmVec3 lower = scratch.nearLower;
            const GmVec3 steps = scratch.nearSteps;
            made = CollectNearCells(
                    scene, shapes, shapeCount, candidate, bodyPose,
                    boxes.lower, boxes.upper, {0.0f, 0.0f, 0.0f},
                    0.2f * NearMargin, scratch);
            if (!made) {
                scratch.nearLower = lower;
                scratch.nearSteps = steps;
            }
        }
        within = made &&
                PlaceNearShapes<EightOrderedEllipsoids>(
                        shapes, shapeCount, candidate, bodyPose,
                        scratch.nearLower, scratch.nearSteps, scratch.nearReach,
                        boxes);
        if (!within) return false;
    }
    if (scratch.nearCellCount == NearCellsTooMany) return false;

    // Which shapes meet which cells: for eight cells at a time a byte for each
    // shape.
    std::uint32_t found[NearCellCapacity / 8u][2];
    std::uint32_t anyFound[2] = {0u, 0u};
    const std::uint32_t cellCount = scratch.nearCellCount;
    for (std::uint32_t first = 0u; first < cellCount; first += 8u) {
        std::uint32_t meets[2] = {0u, 0u};
        for (std::uint32_t bit = 0u; bit < 8u && first + bit < cellCount;
             ++bit) {
            const CudaNearCellBox cell = NearCellBoxAt(scratch, first + bit);
            const std::uint32_t leastX = FourTimesByte<0u>(cell.xy);
            const std::uint32_t mostX = FourTimesByte<1u>(cell.xy);
            const std::uint32_t leastY = FourTimesByte<2u>(cell.xy);
            const std::uint32_t mostY = FourTimesByte<3u>(cell.xy);
            const std::uint32_t leastZ = FourTimesByte<0u>(cell.z);
            const std::uint32_t mostZ = FourTimesByte<1u>(cell.z);
            const auto meet = [&](std::uint32_t half) {
                const std::uint32_t apart =
                        (mostX - boxes.least[0][half]) &
                        (boxes.most[0][half] - leastX) &
                        (mostY - boxes.least[1][half]) &
                        (boxes.most[1][half] - leastY) &
                        (mostZ - boxes.least[2][half]) &
                        (boxes.most[2][half] - leastZ);
                return (apart >> 7u & 0x01010101u) << bit;
            };
            meets[0] |= meet(0u);
            meets[1] |= meet(1u);
        }
        found[first / 8u][0] = meets[0];
        found[first / 8u][1] = meets[1];
        anyFound[0] |= meets[0];
        anyFound[1] |= meets[1];
    }

    const CudaSceneSurface *surfaces =
            SceneSection<CudaSceneSurface>(scene, scene->surfaces);
    const CudaSceneSurfacePlace *places =
            SceneSection<CudaSceneSurfacePlace>(scene, scene->surfacePlaces);
    const CudaSceneMeshLeaf *leaves =
            SceneSection<CudaSceneMeshLeaf>(scene, scene->meshLeaves);
    status = Status::Overflow;
    // Whether each shape first met a surface of no lower rank than the last did:
    // the contacts are then in order as they are.
    bool ordered = true;
    std::uint32_t lastRank = 0u;
    std::uint32_t lastShape = UINT32_MAX;
    std::uint32_t firsts = 0u;
    // What goes on from round to round.
    std::uint32_t shapeIndex = 0u;
    std::uint32_t first = 0u;
    std::uint32_t bits = found[0][0] & 0xffu;
    if (cellCount == 0u) shapeIndex = shapeCount;
    for (;;) {
        // First the triangles that the shapes seem to touch: by shape and cell,
        // in order. That is one thing after the other for all threads, shape by
        // shape, and needs neither the scene nor the shape's place in it. The
        // shapes' few real tries are then not waited for in each shape, but only
        // once in all, by whom has fewer of them.
        std::uint16_t tries[NearTryCapacity];
        std::uint32_t tryCount = 0u;
        while (shapeIndex < shapeCount) {
            const std::uint32_t half = shapeIndex >> 2u;
            const std::uint32_t shift = (shapeIndex & 3u) * 8u;
            if ((anyFound[half] >> shift & 0xffu) != 0u) {
                const CudaVehicleCollisionShape &shape = shapes[shapeIndex];
                const bool sphere =
                        !EightOrderedEllipsoids &&
                        shape.surfaceType ==
                                static_cast<std::uint32_t>(
                                        GmSurf::EGmSurfType::Sphere);
                GmVec3 radii = ShapeRadii(shape, sphere);
                if (sphere) radii = Scale(radii, fmaxf(radii.y, 1.0f));
                const NearShape near = PlaceNearShape(
                        ShapeWorldPose(shapeIndex, shapes, candidate, bodyPose),
                        radii, scratch);
                while (tryCount < NearTryCapacity) {
                    // To the next triangle whose plane the shape reaches.
                    std::uint32_t cell = UINT32_MAX;
                    for (;;) {
                        if (bits == 0u) {
                            first += 8u;
                            if (first >= cellCount) break;
                            bits = found[first / 8u][half] >> shift & 0xffu;
                            continue;
                        }
                        const std::uint32_t next = first + LowestBit(bits);
                        bits &= bits - 1u;
                        if (ReachesPlane(near, NearPlaneAt(scratch, next),
                                         scratch.nearPlaneStep)) {
                            cell = next;
                            break;
                        }
                    }
                    if (cell == UINT32_MAX) break;
                    if (ReachesTriangle(near, NearTriangleAt(scratch, cell))) {
                        tries[tryCount++] = static_cast<std::uint16_t>(
                                shapeIndex << NearTryCellBits | cell);
                    }
                }
                if (tryCount == NearTryCapacity) break;
            }
            ++shapeIndex;
            first = 0u;
            bits = shapeIndex < shapeCount
                    ? found[0][shapeIndex >> 2u] >> ((shapeIndex & 3u) * 8u) &
                              0xffu
                    : 0u;
        }

        for (std::uint32_t tryIndex = 0u; tryIndex < tryCount; ++tryIndex) {
            const std::uint32_t shapeAtHand =
                    static_cast<std::uint32_t>(tries[tryIndex]) >>
                    NearTryCellBits;
            const CudaNearTriangle &triangle = NearTriangleAt(
                    scratch,
                    tries[tryIndex] & ((1u << NearTryCellBits) - 1u));
            const std::uint32_t cell = triangle.cell;
            const std::uint32_t surfaceIndex = triangle.surfaceIndex;
            if (shapeAtHand != lastShape) {
                lastShape = shapeAtHand;
                // (that a bit is enough for each, and none is moved before all
                // of them are merged)
                if (scratch.shapeCollisionCount >= 32u ||
                    scratch.placedCollisionCount +
                                    scratch.shapeCollisionCount >
                            CollisionCapacity - ShapeCollisionCapacity - 32u) {
                    MergeContactsOfShapes(scratch, firsts);
                    if (scratch.overflow) return true;
                }
                scratch.shapeCollisionStart = scratch.shapeCollisionCount;
            }
            const CudaVehicleCollisionShape &shape = shapes[shapeAtHand];
            const GmIso4 shapeWorld = ShapeWorldPose(
                    shapeAtHand, shapes, candidate, bodyPose);
            const CudaSceneSurfacePlace place =
                    ReadScene(places + surfaceIndex);
            // The walk through everything looks at a surface only if the shape's
            // box meets the surface's own, which may be smaller than the mesh.
            if (!BoundsIntersect(
                        TransformBox(shape.localBounds, shapeWorld),
                        place.worldBounds)) {
                continue;
            }
            if constexpr (Scripts::Runs) {
                typename Scripts::BlockPlace block;
                if (scripts.FindBlock(place.actorIndex, block) &&
                    !block.collides) {
                    continue;
                }
            }
            const bool sphere =
                    !EightOrderedEllipsoids &&
                    shape.surfaceType ==
                            static_cast<std::uint32_t>(
                                    GmSurf::EGmSurfType::Sphere);
            const std::uint32_t before = scratch.shapeCollisionCount;
            if (cell == NearWholeSurface) {
                const Status wholeStatus = WholeSurfaceContacts(
                        scene, configuration, candidate, surfaceIndex, shape,
                        shapeAtHand, shapeWorld, sphere, scratch, scripts);
                if (wholeStatus != Status::Success) {
                    status = wholeStatus;
                    return true;
                }
            } else if (sphere) {
                TryLeaf<true>(
                        scene, configuration, surfaces[surfaceIndex], place,
                        surfaceIndex, leaves, cell, shape, shapeAtHand,
                        shapeWorld, scratch);
            } else {
                TryLeaf<false>(
                        scene, configuration, surfaces[surfaceIndex], place,
                        surfaceIndex, leaves, cell, shape, shapeAtHand,
                        shapeWorld, scratch);
            }
            if (scratch.overflow) return true;
            if (before == scratch.shapeCollisionStart &&
                before != scratch.shapeCollisionCount) {
                firsts |= 1u << before;
                ordered = ordered && lastRank <= place.contactRank;
                lastRank = place.contactRank;
            }
        }
        if (shapeIndex >= shapeCount) break;
    }
    MergeContactsOfShapes(scratch, firsts);
    if (scratch.overflow) return true;
    FinishMerging(scratch);
    SortForResponse(scratch, ordered ? nullptr : scene);
    if (!scratch.overflow) status = Status::Success;
    return true;
}

}  // namespace detail

namespace detail {

// Every shape through the whole scene.
template <
        bool TrackDiagnostics,
        bool TrustedInputs,
        bool EightOrderedEllipsoids,
        bool TriggerOnly,
        typename Scratch,
        typename Scripts>
__device__ inline Status DetectByWalk(
        const CudaPackedSceneHeader *scene,
        const CudaPackedStaticConfigurationHeader *configuration,
        const CudaCandidatePhysicsState &candidate,
        Scratch &scratch,
        const Scripts &scripts) {
    detail::Clear<TrackDiagnostics>(scratch);
    if constexpr (!TrustedInputs) {
        if (scene == nullptr || configuration == nullptr ||
            scene->magic != CudaPackedSceneHeader::Magic ||
            configuration->magic !=
                    CudaPackedStaticConfigurationHeader::Magic) {
            return Status::InvalidScene;
        }
    }
    const CudaSceneSurface *surfaces =
            detail::SceneSection<CudaSceneSurface>(
                    scene, scene->surfaces);
    const CudaSceneAccelerationCell *acceleration =
            detail::SceneSection<CudaSceneAccelerationCell>(
                    scene, scene->accelerationCells);
    const CudaVehicleCollisionShape *shapes =
            tuning::Section<CudaVehicleCollisionShape>(
                    configuration,
                    configuration->collisionShapes);
    const GmIso4 bodyPose = detail::BodyPose(candidate.body);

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
        const CudaVehicleCollisionShape &shape =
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
            const CudaSceneAccelerationRange range =
                    scene->accelerationGroups[group - 1u];
            if (range.cellCount <= 1u) continue;
            std::uint32_t index = 0u;
            while (index < range.cellCount) {
                if constexpr (TrackDiagnostics) {
                    ++scratch.accelerationCellVisits;
                }
                const CudaSceneAccelerationCell &cell =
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
                const CudaSceneSurface &surface =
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
    detail::FinishMerging(scratch);
    detail::SortForResponse(scratch, scene);
    if (scratch.overflow) return Status::Overflow;
    return Status::Success;
}

// The same where it is rare: without a near list that holds all.
template <bool EightOrderedEllipsoids, typename Scripts>
__device__ __noinline__ Status DetectByWalkOutOfLine(
        const CudaPackedSceneHeader *scene,
        const CudaPackedStaticConfigurationHeader *configuration,
        const CudaCandidatePhysicsState &candidate,
        CudaCollisionSearchScratch &scratch,
        const Scripts &scripts) {
    return DetectByWalk<false, true, EightOrderedEllipsoids, false>(
            scene, configuration, candidate, scratch, scripts);
}

}  // namespace detail

template <
        bool TrackDiagnostics = true,
        bool TrustedInputs = false,
        bool EightOrderedEllipsoids = false,
        bool WarpCoherentAcceleration = false,
        bool TriggerOnly = false,
        typename Scratch = CudaCollisionScratch,
        typename Scripts = race_scripts::NoRaceScripts>
__device__ inline Status Detect(
        const CudaPackedSceneHeader *scene,
        const CudaPackedStaticConfigurationHeader *configuration,
        const CudaCandidatePhysicsState &candidate,
        Scratch &scratch,
        const Scripts &scripts = {}) {
    if constexpr (!TrackDiagnostics && !TriggerOnly &&
                  (TrustedInputs || EightOrderedEllipsoids) &&
                  FOREVERVALIDATOR_NEAR_LIST != 0) {
        if constexpr (!TrustedInputs) {
            if (scene == nullptr || configuration == nullptr ||
                scene->magic != CudaPackedSceneHeader::Magic ||
                configuration->magic !=
                        CudaPackedStaticConfigurationHeader::Magic) {
                return Status::InvalidScene;
            }
        }
        detail::Clear<false>(scratch);
        Status status = Status::Success;
        if (detail::DetectNearCells<EightOrderedEllipsoids>(
                    scene, configuration, candidate,
                    detail::BodyPose(candidate.body), scratch, scripts,
                    status)) {
            return status;
        }
        return detail::DetectByWalkOutOfLine<EightOrderedEllipsoids>(
                scene, configuration, candidate, scratch, scripts);
    } else {
        return detail::DetectByWalk<
                TrackDiagnostics, TrustedInputs, EightOrderedEllipsoids,
                TriggerOnly>(
                scene, configuration, candidate, scratch, scripts);
    }
}

}  // namespace forevervalidator::simulation::cuda::collision

#endif
