// OptimizedCpu static collision traversal with immutable transform sidecars.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <type_traits>
#include <typeinfo>
#include <utility>

#include "engine/physics/collision/gm_collision_buffer.h"
#include "engine/physics/collision/hms_collision_manager.h"
#include "engine/physics/dynamics/hms_corpus.h"
#include "engine/physics/dynamics/hms_item.h"
#include "engine/physics/geometry/plug_surface.h"
#include "engine/rendering/plug_tree.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_static_surface_transform_cache.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_static_triangle_mesh_query.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_native_binary32_collision.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_ellipsoid_mesh_packet.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_static_bounds_overlap.h"

#if defined(__i386__) || defined(__x86_64__)
#include <immintrin.h>
#endif

using forevervalidator::simulation::OptimizedCpuStaticBoundsOverlap;

namespace {

constexpr std::size_t EllipsoidPacketWidth = 8u;

struct EllipsoidPacketTraversalLane {
    CPlugTree *tree = nullptr;
    CPlugSurface *surface = nullptr;
    GmIso4 location{};
    GmBoxAligned bounds{};
    LocatedGmSurf located{};
    SHmsSphereBufferContact *sphereContact = nullptr;
    CHmsCollisionBuffer *buffer = nullptr;
    u32 temporalSlotOrdinal = 0u;

    EllipsoidPacketTraversalLane(
            CPlugTree *treeValue,
            CPlugSurface *surfaceValue,
            const GmIso4 &locationValue,
            const GmBoxAligned &boundsValue,
            u32 temporalSlotOrdinalValue) noexcept
        : tree(treeValue),
          surface(surfaceValue),
          location(locationValue),
          bounds(boundsValue),
          located{},
          sphereContact(nullptr),
          buffer(nullptr),
          temporalSlotOrdinal(temporalSlotOrdinalValue) {}
};

template <typename T, std::size_t Count>
class UninitializedObjectArray {
    static_assert(std::is_trivially_destructible_v<T>);

    struct alignas(T) Slot {
        std::byte bytes[sizeof(T)];
    };

    static_assert(sizeof(Slot) == sizeof(T));
    static_assert(alignof(Slot) == alignof(T));

public:
    UninitializedObjectArray(void) noexcept {}

    template <typename... Arguments>
    T &ConstructAt(std::size_t index, Arguments &&...arguments) noexcept {
        return *::new (static_cast<void *>(slots_[index].bytes)) T(
                std::forward<Arguments>(arguments)...);
    }

    T &operator[](std::size_t index) noexcept {
        return *std::launder(
                reinterpret_cast<T *>(slots_[index].bytes));
    }

    const T &operator[](std::size_t index) const noexcept {
        return *std::launder(
                reinterpret_cast<const T *>(slots_[index].bytes));
    }

private:
    std::array<Slot, Count> slots_;
};

using EllipsoidPacketTraversalLanes = UninitializedObjectArray<
        EllipsoidPacketTraversalLane,
        EllipsoidPacketWidth>;


bool CollectEllipsoidPacketTraversalLanes(
        const GmIso4 &parentIso,
        const CPlugTree &tree,
        EllipsoidPacketTraversalLanes *lanes,
        std::size_t *laneCount,
        u32 *nextTemporalSlotOrdinal) {
    const u32 temporalSlotOrdinal = (*nextTemporalSlotOrdinal)++;
    if (!tree.HasWorldBox()) {
        return true;
    }

    GmIso4 localIso;
    tree.ComposeCollisionIso(parentIso, localIso);
    const u32 childCount = tree.GetChildCount();
    for (u32 childIndex = 0u; childIndex < childCount; ++childIndex) {
        if (!CollectEllipsoidPacketTraversalLanes(
                    localIso,
                    *tree.GetChild(childIndex),
                    lanes,
                    laneCount,
                    nextTemporalSlotOrdinal)) {
            return false;
        }
    }

    CPlugSurface *surface = tree.Surface();
    if (surface == nullptr) {
        return true;
    }
    const GmSurf *geometry = surface->Geometry();
    if (geometry == nullptr || typeid(*geometry) != typeid(GmSurfEllipsoid) ||
        !surface->UsesSphereContactBuffer() ||
        *laneCount >= EllipsoidPacketWidth) {
        return false;
    }

    GmBoxAligned bounds;
    tree.GetTransformedCollisionBox(parentIso, bounds);
    lanes->ConstructAt(
            (*laneCount)++,
            const_cast<CPlugTree *>(&tree),
            surface,
            localIso,
            bounds,
            temporalSlotOrdinal);
    return true;
}

void CompletePacketCollisionMaterials(
        CHmsCollisionBuffer &buffer,
        u32 firstNew,
        CPlugSurface &movingSurface,
        CPlugSurface &staticSurface) {
    const u32 count = buffer.PhysicalCollisionCount();
    for (u32 collisionIndex = firstNew;
         collisionIndex < count;
         ++collisionIndex) {
        GmCollision &collision = buffer.GetCollision(collisionIndex);
        collision.materialA =
                movingSurface.SurfaceMaterialIdFromLocalIndex(
                        collision.localMaterialA);
        collision.materialB =
                staticSurface.SurfaceMaterialIdFromLocalIndex(
                        collision.localMaterialB);
    }
}

inline void PopulateCertifiedPacketLane(
        OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        std::size_t laneIndex,
        const GmIso4 &ellipsoidWorld,
        const GmVec3 &radii) noexcept {
    prepared.worldXx.values[laneIndex] =
            ellipsoidWorld.rotation.basisX.x;
    prepared.worldXy.values[laneIndex] =
            ellipsoidWorld.rotation.basisY.x;
    prepared.worldXz.values[laneIndex] =
            ellipsoidWorld.rotation.basisZ.x;
    prepared.worldYx.values[laneIndex] =
            ellipsoidWorld.rotation.basisX.y;
    prepared.worldYy.values[laneIndex] =
            ellipsoidWorld.rotation.basisY.y;
    prepared.worldYz.values[laneIndex] =
            ellipsoidWorld.rotation.basisZ.y;
    prepared.worldZx.values[laneIndex] =
            ellipsoidWorld.rotation.basisX.z;
    prepared.worldZy.values[laneIndex] =
            ellipsoidWorld.rotation.basisY.z;
    prepared.worldZz.values[laneIndex] =
            ellipsoidWorld.rotation.basisZ.z;
    prepared.worldTx.values[laneIndex] = ellipsoidWorld.translation.x;
    prepared.worldTy.values[laneIndex] = ellipsoidWorld.translation.y;
    prepared.worldTz.values[laneIndex] = ellipsoidWorld.translation.z;
    prepared.radiiX.values[laneIndex] = radii.x;
    prepared.radiiY.values[laneIndex] = radii.y;
    prepared.radiiZ.values[laneIndex] = radii.z;
    prepared.inverseRadiiX.values[laneIndex] = 1.0f / radii.x;
    prepared.inverseRadiiY.values[laneIndex] = 1.0f / radii.y;
    prepared.inverseRadiiZ.values[laneIndex] = 1.0f / radii.z;
}

#if (defined(__i386__) || defined(__x86_64__)) && (defined(__GNUC__) || defined(__clang__))
#define FV_DIRECT_LANE_PACKET 1
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd.h"

// The direct-lane star's lanes once per instruction set (the processor picks
// one: OptimizedCpuPacketIsaInUse).
namespace direct_lane_avx2 {
#define FV_PACKET_INLINE inline __attribute__((always_inline, target("avx2")))
#if defined(__GNUC__) && !defined(__clang__)
#define FV_DIRECT_LANE_TARGET __attribute__((hot, noinline, optimize("no-inline-functions,no-unroll-loops"), target("avx2")))
#else
#define FV_DIRECT_LANE_TARGET __attribute__((hot, noinline, target("avx2")))
#endif
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_avx.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_direct_lane_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_undef.inc"
#undef FV_PACKET_INLINE
#undef FV_DIRECT_LANE_TARGET
}  // namespace direct_lane_avx2

namespace direct_lane_avx {
#define FV_PACKET_INLINE inline __attribute__((always_inline, target("avx")))
#if defined(__GNUC__) && !defined(__clang__)
#define FV_DIRECT_LANE_TARGET __attribute__((hot, noinline, optimize("no-inline-functions,no-unroll-loops"), target("avx")))
#else
#define FV_DIRECT_LANE_TARGET __attribute__((hot, noinline, target("avx")))
#endif
#define FV_PACKET_AVX_INTEGERS
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_avx.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_direct_lane_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_undef.inc"
#undef FV_PACKET_AVX_INTEGERS
#undef FV_PACKET_INLINE
#undef FV_DIRECT_LANE_TARGET
}  // namespace direct_lane_avx

namespace direct_lane_sse2 {
#define FV_PACKET_INLINE inline __attribute__((always_inline, target("sse2")))
#if defined(__GNUC__) && !defined(__clang__)
#define FV_DIRECT_LANE_TARGET __attribute__((hot, noinline, optimize("no-inline-functions,no-unroll-loops"), target("sse2")))
#else
#define FV_DIRECT_LANE_TARGET __attribute__((hot, noinline, target("sse2")))
#endif
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_sse2.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_direct_lane_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_undef.inc"
#undef FV_PACKET_INLINE
#undef FV_DIRECT_LANE_TARGET
}  // namespace direct_lane_sse2

void PrepareDirectLaneStarPacked(
        const GmIso4 &rootLocation,
        const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan,
        OptimizedCpuPreparedEllipsoidMeshPacket *prepared) noexcept {
    switch (OptimizedCpuPacketIsaInUse()) {
    case OptimizedCpuPacketIsa::Avx512:
    case OptimizedCpuPacketIsa::Avx2:
        return direct_lane_avx2::PrepareDirectLaneStarPacked(rootLocation, movingPlan, prepared);
    case OptimizedCpuPacketIsa::Avx:
        return direct_lane_avx::PrepareDirectLaneStarPacked(rootLocation, movingPlan, prepared);
    case OptimizedCpuPacketIsa::Sse2:
    case OptimizedCpuPacketIsa::Scalar:
        break;
    }
    direct_lane_sse2::PrepareDirectLaneStarPacked(rootLocation, movingPlan, prepared);
}

bool DirectLaneStarBoundsPacked(
        const GmIso4 &rootLocation,
        const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan,
        forevervalidator::simulation::OptimizedCpuStaticBoundsPacket8
                *bounds) noexcept {
    switch (OptimizedCpuPacketIsaInUse()) {
    case OptimizedCpuPacketIsa::Avx512:
    case OptimizedCpuPacketIsa::Avx2:
        return direct_lane_avx2::DirectLaneStarBoundsPacked(rootLocation, movingPlan, bounds);
    case OptimizedCpuPacketIsa::Avx:
        return direct_lane_avx::DirectLaneStarBoundsPacked(rootLocation, movingPlan, bounds);
    case OptimizedCpuPacketIsa::Sse2:
    case OptimizedCpuPacketIsa::Scalar:
        break;
    }
    return direct_lane_sse2::DirectLaneStarBoundsPacked(rootLocation, movingPlan, bounds);
}

std::size_t CollectDirectLaneStarTraversalLanesPacked(
        const GmIso4 &rootLocation,
        const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan,
        EllipsoidPacketTraversalLanes *lanes) {
    switch (OptimizedCpuPacketIsaInUse()) {
    case OptimizedCpuPacketIsa::Avx512:
    case OptimizedCpuPacketIsa::Avx2:
        return direct_lane_avx2::CollectDirectLaneStarTraversalLanesPacked(rootLocation, movingPlan, lanes);
    case OptimizedCpuPacketIsa::Avx:
        return direct_lane_avx::CollectDirectLaneStarTraversalLanesPacked(rootLocation, movingPlan, lanes);
    case OptimizedCpuPacketIsa::Sse2:
    case OptimizedCpuPacketIsa::Scalar:
        break;
    }
    return direct_lane_sse2::CollectDirectLaneStarTraversalLanesPacked(rootLocation, movingPlan, lanes);
}
#else
#define FV_DIRECT_LANE_PACKET 0
#endif

GmIso4 PlanRootLocation(
        const GmIso4 &movingIso,
        const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan) {
    const OptimizedCpuMovingEllipsoidPacketPlan::Node &rootNode =
            movingPlan.NodeData()[0u];
    if (!rootNode.usesLocalTransform) {
        return movingIso;
    }
    GmIso4 rootLocation = rootNode.tree->LocalIso();
    rootLocation.Mult(movingIso);
    return rootLocation;
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((hot, noinline,
               optimize("no-inline-functions,no-unroll-loops")))
#elif defined(__clang__)
__attribute__((hot, noinline))
#endif
std::size_t CollectDirectLaneStarTraversalLanes(
        const GmIso4 &movingIso,
        const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan,
        bool boundsArithmeticIsBounded,
        EllipsoidPacketTraversalLanes *lanes) {
    const auto *planNodes = movingPlan.NodeData();
    const auto *planLanes = movingPlan.LaneData();
    const GmIso4 rootLocation = PlanRootLocation(movingIso, movingPlan);

    const std::size_t laneCount = movingPlan.LaneCount();
#if FV_DIRECT_LANE_PACKET
    if (boundsArithmeticIsBounded &&
        laneCount == EllipsoidPacketWidth) {
        return CollectDirectLaneStarTraversalLanesPacked(
                rootLocation, movingPlan, lanes);
    }
#else
    (void)boundsArithmeticIsBounded;
#endif
    for (std::size_t laneIndex = 0u;
         laneIndex < laneCount;
         ++laneIndex) {
        const OptimizedCpuMovingEllipsoidPacketPlan::Lane &planLane =
                planLanes[laneIndex];
        const OptimizedCpuMovingEllipsoidPacketPlan::Node &node =
                planNodes[laneIndex + 1u];
        GmIso4 location = node.usesLocalTransform
                ? node.tree->LocalIso()
                : rootLocation;
        if (node.usesLocalTransform) {
            location.Mult(rootLocation);
        }
        GmBoxAligned bounds;
        planLane.tree->GetTransformedCollisionBox(rootLocation, bounds);
        lanes->ConstructAt(
                laneIndex,
                planLane.tree,
                planLane.surface,
                location,
                bounds,
                planLane.temporalSlotOrdinal);
    }
    return laneCount;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((hot, noinline))
#endif
std::size_t CollectCompiledPlanTraversalLanes(
        const GmIso4 &movingIso,
        const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan,
        EllipsoidPacketTraversalLanes *lanes) {
    UninitializedObjectArray<
            GmIso4,
            OptimizedCpuMovingEllipsoidPacketPlan::MaxNodeCount>
            nodeLocations;
    const auto *planNodes = movingPlan.NodeData();
    const auto *planLanes = movingPlan.LaneData();
    const auto *operations = movingPlan.OperationData();
    std::size_t laneCount = 0u;
    for (std::size_t operationIndex = 0u;
         operationIndex < movingPlan.OperationCount();
         ++operationIndex) {
        const OptimizedCpuMovingEllipsoidPacketPlan::Operation &operation =
                operations[operationIndex];
        if (operation.kind ==
            OptimizedCpuMovingEllipsoidPacketPlan::OperationKind::
                    ComposeNode) {
            const OptimizedCpuMovingEllipsoidPacketPlan::Node &node =
                    planNodes[operation.index];
            const GmIso4 &parentLocation =
                    node.parentNodeIndex ==
                                    OptimizedCpuMovingEllipsoidPacketPlan::
                                            NoParent
                            ? movingIso
                            : nodeLocations[node.parentNodeIndex];
            if (node.usesLocalTransform) {
                GmIso4 &location = nodeLocations.ConstructAt(
                        operation.index,
                        node.tree->LocalIso());
                location.Mult(parentLocation);
            } else {
                nodeLocations.ConstructAt(
                        operation.index,
                        parentLocation);
            }
            continue;
        }

        const OptimizedCpuMovingEllipsoidPacketPlan::Lane &planLane =
                planLanes[operation.index];
        const OptimizedCpuMovingEllipsoidPacketPlan::Node &node =
                planNodes[planLane.nodeIndex];
        const GmIso4 &parentLocation =
                node.parentNodeIndex ==
                                OptimizedCpuMovingEllipsoidPacketPlan::NoParent
                        ? movingIso
                        : nodeLocations[node.parentNodeIndex];
        GmBoxAligned bounds;
        planLane.tree->GetTransformedCollisionBox(parentLocation, bounds);
        lanes->ConstructAt(
                laneCount++,
                planLane.tree,
                planLane.surface,
                nodeLocations[planLane.nodeIndex],
                bounds,
                planLane.temporalSlotOrdinal);
    }
    return laneCount;
}

#if FV_DIRECT_LANE_PACKET
// The car's eight ellipsoids at one place, prepared once for all groups of
// static surfaces that a pass looks at.
class DirectLaneStarPass {
public:
    static constexpr std::uint32_t LanesInUse = 0xffu;
    static constexpr std::uint32_t SphereLanes = 0u;

    static bool Takes(const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan) {
        return movingPlan.IsDirectLaneStar() &&
               movingPlan.LaneCount() == EllipsoidPacketWidth;
    }

    // False if the search among the near triangles does not allow for them.
    bool Prepare(const GmIso4 &movingIso,
                 const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan) {
        if (state_ == State::Unprepared) {
            rootLocation = PlanRootLocation(movingIso, movingPlan);
            PrepareDirectLaneStarPacked(rootLocation, movingPlan, &prepared);
            state_ = PrepareOptimizedCpuNearLanes(prepared, &lanes)
                    ? State::Prepared
                    : State::Unavailable;
        }
        return state_ == State::Prepared;
    }

    bool Bounds(const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan,
                forevervalidator::simulation::OptimizedCpuStaticBoundsPacket8
                        *bounds) const {
        return DirectLaneStarBoundsPacked(rootLocation, movingPlan, bounds);
    }

    // It has no spheres.
    const GmIso4 &LocationOf(std::size_t) const { return rootLocation; }

    GmIso4 rootLocation;
    OptimizedCpuPreparedEllipsoidMeshPacket prepared;
    OptimizedCpuNearLanes lanes;

private:
    enum class State { Unprepared, Prepared, Unavailable };
    State state_ = State::Unprepared;
};

// The same for one to eight ellipsoids and spheres, however they hang together.
class MovingShapesPass {
public:
    std::uint32_t LanesInUse = 0u;
    std::uint32_t SphereLanes = 0u;

    static bool Takes(const OptimizedCpuMovingEllipsoidPacketPlan &) {
        return true;
    }

    bool Prepare(const GmIso4 &movingIso,
                 const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan) {
        if (state_ == State::Unprepared) {
            state_ = Place(movingIso, movingPlan) &&
                            PrepareOptimizedCpuNearLanes(prepared, &lanes) &&
                            MeasureBoxes(movingPlan)
                    ? State::Prepared
                    : State::Unavailable;
        }
        return state_ == State::Prepared;
    }

    bool Bounds(const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan,
                forevervalidator::simulation::OptimizedCpuStaticBoundsPacket8
                        *bounds) const {
        const auto *planNodes = movingPlan.NodeData();
        const auto *planLanes = movingPlan.LaneData();
        for (std::size_t lane = 0u; lane < EllipsoidPacketWidth; ++lane) {
            const auto &planLane = planLanes[SourceOf(lane, movingPlan)];
            GmBoxAligned box;
            planLane.tree->GetTransformedCollisionBox(
                    ParentLocationOf(planNodes[planLane.nodeIndex]), box);
            bounds->SetLane(lane, box);
        }
        return true;
    }

    const GmIso4 &LocationOf(std::size_t laneIndex) const {
        return nodeLocations_[laneNodes_[laneIndex]];
    }

    OptimizedCpuPreparedEllipsoidMeshPacket prepared;
    OptimizedCpuNearLanes lanes;

private:
    // The lanes left over are the first one again.
    static std::size_t SourceOf(
            std::size_t lane,
            const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan) {
        return lane < movingPlan.LaneCount() ? lane : 0u;
    }

    const GmIso4 &ParentLocationOf(
            const OptimizedCpuMovingEllipsoidPacketPlan::Node &node) const {
        return node.parentNodeIndex ==
                        OptimizedCpuMovingEllipsoidPacketPlan::NoParent
                ? movingIso_
                : nodeLocations_[node.parentNodeIndex];
    }

    // False if a shape is not of the kind and the size that the plan and the
    // search allow for: a map can give the car another size on the track.
    bool Place(const GmIso4 &movingIso,
               const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan) {
        movingIso_ = movingIso;
        const auto *planNodes = movingPlan.NodeData();
        for (std::size_t index = 0u; index < movingPlan.NodeCount(); ++index) {
            const auto &node = planNodes[index];
            const GmIso4 &parentLocation = ParentLocationOf(node);
            if (node.usesLocalTransform) {
                nodeLocations_.ConstructAt(index, node.tree->LocalIso())
                        .Mult(parentLocation);
            } else {
                nodeLocations_.ConstructAt(index, parentLocation);
            }
        }
        const auto *planLanes = movingPlan.LaneData();
        for (std::size_t lane = 0u; lane < EllipsoidPacketWidth; ++lane) {
            const auto &planLane = planLanes[SourceOf(lane, movingPlan)];
            const GmSurf *geometry = planLane.surface->Geometry();
            if (geometry == nullptr ||
                typeid(*geometry) != (planLane.isSphere
                                              ? typeid(GmSurfSphere)
                                              : typeid(GmSurfEllipsoid))) {
                return false;
            }
            GmVec3 radii;
            if (planLane.isSphere) {
                // It touches the end of an edge from as far as the square of
                // its radius.
                const float radius =
                        static_cast<const GmSurfSphere &>(*geometry).radius;
                const float reach = std::max(radius, radius * radius);
                radii = {reach, reach, reach};
            } else {
                radii = static_cast<const GmSurfEllipsoid &>(*geometry).radii;
            }
            constexpr float Largest = 8.0f;
            const auto allowed = [](float value) {
                return 0.0f < value && value <= Largest;
            };
            if (!allowed(radii.x) || !allowed(radii.y) || !allowed(radii.z)) {
                return false;
            }
            laneNodes_[lane] = planLane.nodeIndex;
            PopulateCertifiedPacketLane(
                    prepared, lane, nodeLocations_[planLane.nodeIndex], radii);
        }
        prepared.laneCount = EllipsoidPacketWidth;
        prepared.preparedMask = 0xffu;
        LanesInUse = (1u << movingPlan.LaneCount()) - 1u;
        SphereLanes = movingPlan.SphereLanes();
        return true;
    }

    // The box of a tree also holds those of the trees below it.
    bool MeasureBoxes(const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan) {
        const auto *planNodes = movingPlan.NodeData();
        const auto *planLanes = movingPlan.LaneData();
        const GmIso4 *measured = nullptr;
        double farthestSquared = 0.0;
        for (std::size_t lane = 0u; lane < movingPlan.LaneCount(); ++lane) {
            const auto &node = planNodes[planLanes[lane].nodeIndex];
            const GmIso4 &parentLocation = ParentLocationOf(node);
            // What a box reaches in its parent's space holds in the world's.
            if (&parentLocation != measured) {
                constexpr float Tolerance = 1.0e-3f;
                if (!(OptimizedCpuRotationSkew(parentLocation.rotation) <
                      Tolerance)) {
                    return false;
                }
                measured = &parentLocation;
            }
            const GmBoxAligned &box = node.tree->Box();
            const GmVec3 center = node.usesLocalTransform
                    ? node.tree->LocalIso().translation
                    : GmVec3{0.0f, 0.0f, 0.0f};
            const double x = std::fabs(static_cast<double>(
                                     box.center.x - center.x)) +
                    box.halfExtents.x;
            const double y = std::fabs(static_cast<double>(
                                     box.center.y - center.y)) +
                    box.halfExtents.y;
            const double z = std::fabs(static_cast<double>(
                                     box.center.z - center.z)) +
                    box.halfExtents.z;
            farthestSquared = std::max(
                    farthestSquared, (x * x + y * y) + z * z);
        }
        constexpr double Farthest = 100.0;
        if (!(farthestSquared < Farthest * Farthest)) {
            return false;
        }
        lanes.boxReach =
                static_cast<float>(std::sqrt(farthestSquared) * 1.01);
        return true;
    }

    enum class State { Unprepared, Prepared, Unavailable };
    State state_ = State::Unprepared;
    GmIso4 movingIso_;
    UninitializedObjectArray<
            GmIso4,
            OptimizedCpuMovingEllipsoidPacketPlan::MaxNodeCount>
            nodeLocations_;
    std::array<std::uint8_t, EllipsoidPacketWidth> laneNodes_;
};

// The lanes that meet the boxes of a record and of all those around it.
__attribute__((cold, noinline))
std::uint32_t LanesReaching(
        const forevervalidator::simulation::OptimizedCpuStaticBoundsPacket8
                &laneBounds,
        const OptimizedCpuStaticSurfaceTransformGroup &transforms,
        u32 recordIndex) {
    std::uint32_t lanes = 0xffu;
    for (;;) {
        lanes &= forevervalidator::simulation::
                OptimizedCpuStaticBoundsOverlapPacket8(
                        laneBounds,
                        transforms.RecordData()[recordIndex].Bounds());
        const u32 parent = transforms.ParentToAskOf(recordIndex);
        if (lanes == 0u || parent == recordIndex) {
            return lanes;
        }
        recordIndex = parent;
    }
}

// The car's shapes against the triangles around it that they can touch. False,
// before any contact, where that does not hold for sure or a surface that only
// the ordinary collision handles is among them.
template <typename Pass>
__attribute__((hot, noinline))
bool DetectAgainstNearTriangles(
        CHmsCollisionManagerSZone &zone,
        const GmIso4 &movingIso,
        const CPlugTree &movingTree,
        const OptimizedCpuMovingEllipsoidPacketPlan *movingPlan,
        const OptimizedCpuStaticSurfaceTransformGroup &transforms,
        GmOctree<CHmsCollisionManagerSColOctreeCell> &staticTrees,
        Pass &pass) {
    if (movingPlan == nullptr || !Pass::Takes(*movingPlan) ||
        !OptimizedCpuEllipsoidMeshPacketAvailable()) {
        return false;
    }
    // The packed tests before the exact collision can only add the inexact
    // status with bounded operands, so they need it to be there already. The
    // search leaves the status as it was.
    constexpr unsigned int MxcsrControlMask = 0xffc0u;
    constexpr unsigned int DeterministicMxcsrControl = 0x1f80u;
    const unsigned int savedMxcsr = _mm_getcsr();
    if ((savedMxcsr & MxcsrControlMask) != DeterministicMxcsrControl ||
        (savedMxcsr & _MM_EXCEPT_INEXACT) == 0u ||
        !transforms.BroadPhaseArithmeticIsBoundedFor(movingTree, movingIso)) {
        return false;
    }

    OptimizedCpuStaticSurfaceTransformGroup::NearContacts contacts;
    const bool found = pass.Prepare(movingIso, *movingPlan) &&
            transforms.NearContactsFor(pass.prepared, pass.lanes, &contacts);
    if (_mm_getcsr() != savedMxcsr) {
        _mm_setcsr(savedMxcsr);
    }
    if (!found) {
        return false;
    }
    if (contacts.size == 0u) {
        return true;
    }
    // The entries of a record lie together, so mostly the first tells for all.
    const std::size_t entriesToAsk = contacts.data[0u].recordIndex ==
                    contacts.data[contacts.size - 1u].recordIndex
            ? 1u
            : contacts.size;
    for (std::size_t index = 0u; index < entriesToAsk; ++index) {
        if (contacts.data[index].cellIndex ==
            OptimizedCpuNearTriangle::WholeRecord) {
            return false;
        }
    }
    OptimizedCpuPreparedEllipsoidMeshPacket &prepared = pass.prepared;
    forevervalidator::simulation::OptimizedCpuStaticBoundsPacket8 laneBounds;
    if (!pass.Bounds(*movingPlan, &laneBounds)) {
        return false;
    }

    const auto *planLanes = movingPlan->LaneData();
    OptimizedCpuPacketContactOwners owners;
    owners.movingCorpus = zone.ActiveCorpusA();
    owners.groupPair = zone.ActiveCollisionGroupPair();
    bool lanesAreBound = false;
    std::uint32_t collidedMask = 0u;
    for (std::size_t first = 0u, last = 0u; first < contacts.size;
         first = last) {
        const u32 recordIndex = contacts.data[first].recordIndex;
        std::uint32_t activeMask = 0u;
        for (last = first; last < contacts.size &&
                           contacts.data[last].recordIndex == recordIndex;
             ++last) {
            activeMask |= contacts.data[last].laneMask;
        }
        activeMask &= pass.LanesInUse;
        CHmsCollisionManagerSColOctreeCell *record = &staticTrees[recordIndex];
        const std::uint32_t sureMask = forevervalidator::simulation::
                OptimizedCpuStaticBoundsOverlapPacket8(
                        laneBounds, transforms.SureBoundsAt(recordIndex));
        if ((activeMask & ~sureMask) != 0u) {
            activeMask &= sureMask |
                    LanesReaching(laneBounds, transforms, recordIndex);
        }
        if (activeMask == 0u) {
            continue;
        }
        // All lanes at once: which of them are active is hard to predict.
        for (std::size_t laneIndex = 0u;
             !lanesAreBound && laneIndex < EllipsoidPacketWidth;
             ++laneIndex) {
            if ((pass.LanesInUse >> laneIndex & 1u) == 0u) {
                continue;
            }
            const OptimizedCpuMovingEllipsoidPacketPlan::Lane &lane =
                    planLanes[laneIndex];
            owners.buffers[laneIndex] =
                    zone.EnsureTreeSphereContact(lane.tree, laneIndex);
            owners.trees[laneIndex] = lane.tree;
            owners.surfaces[laneIndex] = lane.surface;
            prepared.buffers[laneIndex] = owners.buffers[laneIndex];
            prepared.materials[laneIndex] =
                    lane.surface->Geometry()->material;
        }
        lanesAreBound = true;
        const CHmsCollisionManager::SColOctreeCell::StaticSurface &surface =
                record->SurfaceData();
        owners.staticCorpus = surface.corpus;
        owners.staticTree = surface.tree;
        owners.staticSurface = surface.surface;
        const OptimizedCpuCertifiedStaticMeshPacket &mesh =
                *transforms.CertifiedMeshPacketAt(recordIndex);
        if ((activeMask & ~pass.SphereLanes) != 0u) {
            std::uint32_t hitMask = 0u;
            GmCollision_PreparedEllipsoidPacket_Triangles_InlineMathOptimizedCpuNativeBinary32WithCertifiedStaticMesh(
                    prepared,
                    activeMask & ~pass.SphereLanes,
                    mesh,
                    contacts.data + first,
                    last - first,
                    owners,
                    &hitMask);
            collidedMask |= hitMask;
        }
        for (std::uint32_t lanes = activeMask & pass.SphereLanes; lanes != 0u;
             lanes &= lanes - 1u) {
            const std::size_t laneIndex =
                    static_cast<std::size_t>(__builtin_ctz(lanes));
            const OptimizedCpuMovingEllipsoidPacketPlan::Lane &lane =
                    planLanes[laneIndex];
            SHmsSphereBufferContact &buffer = *owners.buffers[laneIndex];
            const u32 firstNew = buffer.PhysicalCollisionCount();
            if (GmCollision_Sphere_Triangles_InlineMathOptimizedCpuNativeBinary32WithCertifiedStaticMesh(
                        pass.LocationOf(laneIndex),
                        static_cast<const GmSurfSphere &>(
                                *lane.surface->Geometry()),
                        mesh,
                        contacts.data + first,
                        last - first,
                        1u << laneIndex,
                        buffer)) {
                CompletePacketCollisionMaterials(
                        buffer, firstNew, *lane.surface, *surface.surface);
                zone.TagNewStaticCollisions(
                        &buffer, firstNew, lane.tree, record);
                collidedMask |= 1u << laneIndex;
            }
        }
    }
    for (std::uint32_t lanes = collidedMask; lanes != 0u;
         lanes &= lanes - 1u) {
        zone.AddSphereContactOnce(owners.buffers[
                static_cast<std::size_t>(__builtin_ctz(lanes))]);
    }
    return true;
}

// On its own, to keep the way of Stadium's car short.
__attribute__((noinline))
bool DetectShapesAgainstNearTriangles(
        CHmsCollisionManagerSZone &zone,
        const GmIso4 &movingIso,
        const CPlugTree &movingTree,
        const OptimizedCpuMovingEllipsoidPacketPlan *movingPlan,
        const OptimizedCpuStaticSurfaceTransformGroup &transforms,
        GmOctree<CHmsCollisionManagerSColOctreeCell> &staticTrees) {
    MovingShapesPass pass;
    return DetectAgainstNearTriangles(
            zone, movingIso, movingTree, movingPlan, transforms, staticTrees,
            pass);
}
#endif

bool DetectEllipsoidPacketAgainstStaticGroup(
        CHmsCollisionManagerSZone &zone,
        const GmIso4 &movingIso,
        const CPlugTree &movingTree,
        const OptimizedCpuMovingEllipsoidPacketPlan *movingPlan,
        const OptimizedCpuStaticSurfaceTransformGroup &transforms,
        GmOctree<CHmsCollisionManagerSColOctreeCell> &staticTrees) {
    if (!OptimizedCpuEllipsoidMeshPacketAvailable()) {
        return false;
    }

    // The certified operation stream constructs every node and lane exactly
    // once before it is read. Raw slots avoid clearing the unused tail of the
    // fixed-capacity arrays on every packet pass while keeping normal C++
    // object lifetimes for the active entries.
    EllipsoidPacketTraversalLanes lanes;
    std::size_t laneCount = 0u;
    const bool directLaneStar =
            movingPlan != nullptr && movingPlan->IsDirectLaneStar();
    const bool directLaneFullPlan = directLaneStar &&
            movingPlan->LaneCount() == EllipsoidPacketWidth;
#if defined(__i386__) || defined(__x86_64__)
    const bool directLaneBoundsArithmeticIsBounded =
            directLaneFullPlan &&
            transforms.BroadPhaseArithmeticIsBoundedFor(
                    movingTree, movingIso);
#else
    const bool directLaneBoundsArithmeticIsBounded = false;
#endif
    if (directLaneFullPlan &&
        !directLaneBoundsArithmeticIsBounded) {
        return false;
    }
    if (movingPlan != nullptr) {
        laneCount = directLaneStar
                ? CollectDirectLaneStarTraversalLanes(
                          movingIso,
                          *movingPlan,
                          directLaneBoundsArithmeticIsBounded,
                          &lanes)
                : CollectCompiledPlanTraversalLanes(
                          movingIso, *movingPlan, &lanes);
    } else {
        u32 nextTemporalSlotOrdinal = 0u;
        if (!CollectEllipsoidPacketTraversalLanes(
                    movingIso,
                    movingTree,
                    &lanes,
                    &laneCount,
                    &nextTemporalSlotOrdinal) ||
            laneCount < 2u) {
            return false;
        }
    }
    if (laneCount < 2u) {
        return false;
    }

    const bool certifiedFullPacket =
            directLaneStar && laneCount == EllipsoidPacketWidth;
    const u32 *sharedCandidateCurrent = nullptr;
    std::size_t sharedCandidateRemaining = 0u;
    std::array<const u32 *, EllipsoidPacketWidth> candidateCurrent;
    std::array<std::size_t, EllipsoidPacketWidth> candidateRemaining;
    if (certifiedFullPacket) {
        // A direct lane star never emits a surface for its root, so temporal
        // ordinal zero is reserved. The refreshed root box contains every
        // direct lane and therefore yields one ordered conservative candidate
        // span for the whole packet.
        GmBoxAligned packetBounds;
        movingTree.GetTransformedCollisionBox(movingIso, packetBounds);
        OptimizedCpuStaticSurfaceTransformGroup::TemporalCandidateSpan span;
        if (!transforms.TemporalCandidateSpanFor(
                    movingTree,
                    0u,
                    packetBounds,
                    &span)) {
            return false;
        }
        sharedCandidateCurrent = span.data;
        sharedCandidateRemaining = span.size;
    } else {
        for (std::size_t laneIndex = 0u;
             laneIndex < laneCount;
             ++laneIndex) {
            OptimizedCpuStaticSurfaceTransformGroup::TemporalCandidateSpan span;
            if (!transforms.TemporalCandidateSpanFor(
                        *lanes[laneIndex].tree,
                        lanes[laneIndex].temporalSlotOrdinal,
                        lanes[laneIndex].bounds,
                        &span)) {
                return false;
            }
            candidateCurrent[laneIndex] = span.data;
            candidateRemaining[laneIndex] = span.size;
        }
    }

    std::array<OptimizedCpuEllipsoidMeshPacketLane, EllipsoidPacketWidth>
            packetLanes;
    OptimizedCpuPreparedEllipsoidMeshPacket preparedPacket;
    forevervalidator::simulation::OptimizedCpuStaticBoundsPacket8
            packedLaneBounds;
    for (std::size_t laneIndex = 0u;
         laneIndex < laneCount;
         ++laneIndex) {
        EllipsoidPacketTraversalLane &lane = lanes[laneIndex];
        if (!certifiedFullPacket &&
            !lane.surface->UsesSphereContactBuffer()) {
            return false;
        }
        lane.sphereContact = zone.EnsureTreeSphereContact(lane.tree);
        lane.buffer = lane.sphereContact;
        if (lane.buffer == nullptr) {
            return false;
        }
        lane.located = {
            lane.surface->Geometry(),
            &lane.location,
            1,
        };
        if (certifiedFullPacket) {
            packedLaneBounds.SetLane(laneIndex, lane.bounds);
            const GmSurfEllipsoid &ellipsoid =
                    static_cast<const GmSurfEllipsoid &>(*lane.located.surf);
            PopulateCertifiedPacketLane(
                    preparedPacket, laneIndex, lane.location, ellipsoid.radii);
            preparedPacket.materials[laneIndex] = ellipsoid.material;
            preparedPacket.buffers[laneIndex] = lane.buffer;
        } else {
            packetLanes[laneIndex] = {&lane.located, lane.buffer};
        }
    }
    const std::uint32_t allLaneMask =
            (1u << static_cast<std::uint32_t>(laneCount)) - 1u;
    if (certifiedFullPacket) {
        preparedPacket.laneCount = EllipsoidPacketWidth;
        preparedPacket.preparedMask = allLaneMask;
    } else {
        if (!PrepareOptimizedCpuEllipsoidMeshPacket(
                    packetLanes.data(),
                    laneCount,
                    allLaneMask,
                    &preparedPacket)) {
            return false;
        }
    }
    std::uint32_t collidedMask = 0u;
#if defined(__i386__) || defined(__x86_64__)
    // The packed test evaluates all three axes for every lane instead of
    // scalar z/y short-circuiting. The bounded-arithmetic certificate excludes
    // invalid, overflowing, and underflowing operands, leaving only FE_INEXACT
    // as a possible extra sticky status bit. Use SIMD only after that bit is
    // already set, so observable floating status remains unchanged.
    const bool usePacketBoundsOverlap = certifiedFullPacket &&
            (_mm_getcsr() & _MM_EXCEPT_INEXACT) != 0u &&
            directLaneBoundsArithmeticIsBounded;
#else
    const bool usePacketBoundsOverlap = false;
#endif

    for (;;) {
        u32 staticTreeIndex;
        if (certifiedFullPacket) {
            if (sharedCandidateRemaining == 0u) {
                break;
            }
            staticTreeIndex = *sharedCandidateCurrent++;
            --sharedCandidateRemaining;
        } else {
            staticTreeIndex = std::numeric_limits<u32>::max();
            for (std::size_t laneIndex = 0u;
                 laneIndex < laneCount;
                 ++laneIndex) {
                if (candidateRemaining[laneIndex] != 0u) {
                    staticTreeIndex = std::min(
                            staticTreeIndex, *candidateCurrent[laneIndex]);
                }
            }
            if (staticTreeIndex == std::numeric_limits<u32>::max()) {
                break;
            }
        }

        CHmsCollisionManagerSColOctreeCell *record =
                &staticTrees[staticTreeIndex];
        std::uint32_t activeMask = 0u;
        if (usePacketBoundsOverlap) {
            activeMask = forevervalidator::simulation::
                    OptimizedCpuStaticBoundsOverlapPacket8(
                            packedLaneBounds, record->Bounds());
        } else if (certifiedFullPacket) {
            for (std::size_t laneIndex = 0u;
                 laneIndex < laneCount;
                 ++laneIndex) {
                if (OptimizedCpuStaticBoundsOverlap(
                            lanes[laneIndex].bounds,
                            record->Bounds())) {
                    activeMask |= 1u << laneIndex;
                }
            }
        } else {
            for (std::size_t laneIndex = 0u;
                 laneIndex < laneCount;
                 ++laneIndex) {
                std::size_t &remaining = candidateRemaining[laneIndex];
                const u32 *&candidate = candidateCurrent[laneIndex];
                if (remaining == 0u || *candidate != staticTreeIndex) {
                    continue;
                }
                ++candidate;
                --remaining;
                if (OptimizedCpuStaticBoundsOverlap(
                            lanes[laneIndex].bounds,
                            record->Bounds())) {
                    activeMask |= 1u << laneIndex;
                }
            }
        }
        for (std::size_t laneIndex = 0u; laneIndex < laneCount; ++laneIndex) {
            if ((activeMask & (1u << laneIndex)) != 0u &&
                !transforms.IsReachedBy(
                        lanes[laneIndex].bounds, staticTreeIndex)) {
                activeMask &= ~(1u << laneIndex);
            }
        }
        if (activeMask == 0u) {
            continue;
        }

        const CHmsCollisionManagerSColOctreeCell::StaticSurface &staticSurface =
                record->SurfaceData();
        const OptimizedCpuStaticMeshTriangleSidecar *triangleSidecar =
                transforms.TriangleSidecarAt(staticTreeIndex);
        const OptimizedCpuCertifiedStaticMeshPacket *certifiedMesh =
                transforms.CertifiedMeshPacketAt(staticTreeIndex);
        bool packetHandled = false;
        if (certifiedMesh != nullptr) {
            std::array<u32, EllipsoidPacketWidth> firstNew;
            for (std::size_t laneIndex = 0u;
                 laneIndex < laneCount;
                 ++laneIndex) {
                if ((activeMask & (1u << laneIndex)) == 0u) {
                    continue;
                }
                firstNew[laneIndex] =
                        lanes[laneIndex].buffer->PhysicalCollisionCount();
            }
            std::uint32_t hitMask = 0u;
            packetHandled =
                    GmCollision_PreparedEllipsoidPacket_Mesh_InlineMathOptimizedCpuNativeBinary32WithCertifiedStaticMesh(
                            preparedPacket,
                            activeMask,
                            *certifiedMesh,
                            &hitMask);
            if (packetHandled) {
                collidedMask |= hitMask;
                for (std::size_t laneIndex = 0u;
                     laneIndex < laneCount;
                     ++laneIndex) {
                    if ((hitMask & (1u << laneIndex)) == 0u) {
                        continue;
                    }
                    EllipsoidPacketTraversalLane &lane = lanes[laneIndex];
                    CompletePacketCollisionMaterials(
                            *lane.buffer,
                            firstNew[laneIndex],
                            *lane.surface,
                            *staticSurface.surface);
                    zone.TagNewStaticCollisions(
                            lane.buffer,
                            firstNew[laneIndex],
                            lane.tree,
                            record);
                }
            }
        }

        if (!packetHandled) {
            for (std::size_t laneIndex = 0u;
                 laneIndex < laneCount;
                 ++laneIndex) {
                if ((activeMask & (1u << laneIndex)) == 0u) {
                    continue;
                }
                EllipsoidPacketTraversalLane &lane = lanes[laneIndex];
                const u32 firstNew =
                        lane.buffer->PhysicalCollisionCount();
                const SPlugSurfaceLocatedPair surfacePair = {
                    *lane.surface,
                    lane.location,
                    *staticSurface.surface,
                    staticSurface.location,
                };
                const int collided =
                        ComputePlugSurfaceCollisionInlineMathOptimizedCpuNativeBinary32WithStaticCache(
                                surfacePair,
                                transforms.InverseAt(staticTreeIndex),
                                triangleSidecar,
                                *lane.buffer);
                if (collided == 0) {
                    continue;
                }
                zone.TagNewStaticCollisions(
                        lane.buffer,
                        firstNew,
                        lane.tree,
                        record);
                collidedMask |= 1u << laneIndex;
            }
        }
    }

    while (collidedMask != 0u) {
        const unsigned int laneIndex =
                static_cast<unsigned int>(__builtin_ctz(collidedMask));
        zone.AddSphereContactOnce(lanes[laneIndex].sphereContact);
        collidedMask &= collidedMask - 1u;
    }
    return true;
}

bool TrySkipWholeTreeBoundsEmpty(
        const GmIso4 &movingIso,
        const CPlugTree &movingTree,
        const OptimizedCpuStaticSurfaceTransformGroup &transforms) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const unsigned int savedMxcsr = _mm_getcsr();
    constexpr unsigned int MxcsrControlMask = 0xffc0u;
    constexpr unsigned int DeterministicMxcsrControl = 0x1f80u;
    constexpr unsigned int InexactStatus = 0x20u;
    if ((savedMxcsr & MxcsrControlMask) != DeterministicMxcsrControl ||
        (savedMxcsr & InexactStatus) == 0u ||
        !transforms.BroadPhaseArithmeticIsBoundedFor(
                movingTree, movingIso)) {
        return false;
    }
    GmBoxAligned movingBounds;
    movingTree.GetTransformedCollisionBox(movingIso, movingBounds);
    // The boxes of its parts may stick out by a few roundings.
    constexpr float Roundings = 32.0f;
    const auto grow = [](float center, float &halfExtent) {
        halfExtent += Roundings * std::numeric_limits<float>::epsilon() *
                (std::fabs(center) + halfExtent);
    };
    grow(movingBounds.center.x, movingBounds.halfExtents.x);
    grow(movingBounds.center.y, movingBounds.halfExtents.y);
    grow(movingBounds.center.z, movingBounds.halfExtents.z);
    const bool empty = !transforms.WholeTreeBoundsOverlapAnySurface(
            movingBounds);
    return empty;
#else
    (void)movingIso;
    (void)movingTree;
    (void)transforms;
    return false;
#endif
}

// One axis of the boxes that GetTransformedCollisionBox makes, tested as
// GmBoxAligned::TestInter does.
GM_INLINE bool TransformedBoxesOverlapOnAxis(
        const GmBoxAligned &boxA,
        const GmIso4 &isoA,
        const GmBoxAligned &boxB,
        const GmIso4 &isoB,
        float GmVec3::*axis) {
    const auto center = [axis](const GmBoxAligned &box, const GmIso4 &iso) {
        const GmMat3 &rotation = iso.rotation;
        return ((rotation.basisX.*axis * box.center.x +
                 rotation.basisY.*axis * box.center.y) +
                rotation.basisZ.*axis * box.center.z) +
                iso.translation.*axis;
    };
    const auto extent = [axis](const GmBoxAligned &box, const GmIso4 &iso) {
        const GmMat3 &rotation = iso.rotation;
        return (std::fabs(rotation.basisX.*axis) * box.halfExtents.x +
                std::fabs(rotation.basisY.*axis) * box.halfExtents.y) +
                std::fabs(rotation.basisZ.*axis) * box.halfExtents.z;
    };
    return GmBoxMath::AxisIntervalsOverlap(
            center(boxA, isoA), extent(boxA, isoA),
            center(boxB, isoB), extent(boxB, isoB));
}

// Whether ComputeCollision looks further than the root boxes of two corpora.
GM_INLINE bool RootBoxesOverlap(const CHmsCorpus &a, const CHmsCorpus &b) {
    const CPlugTree &treeA = *a.CollisionTree();
    const CPlugTree &treeB = *b.CollisionTree();
    if (!treeA.AllowsSurfaceCollision() || !treeB.HasWorldBox()) {
        return false;
    }
    const GmBoxAligned &boxA = treeA.Box();
    const GmBoxAligned &boxB = treeB.Box();
    const GmIso4 &isoA = *a.LocationIso();
    const GmIso4 &isoB = *b.LocationIso();
    return TransformedBoxesOverlapOnAxis(boxA, isoA, boxB, isoB, &GmVec3::z) &&
           TransformedBoxesOverlapOnAxis(boxA, isoA, boxB, isoB, &GmVec3::y) &&
           TransformedBoxesOverlapOnAxis(boxA, isoA, boxB, isoB, &GmVec3::x);
}

// The space around the collision boxes of a tree's enabled children, in double
// so that its rounding stays far below ClearlyOutside's margin.
struct ChildrenSpace {
    double low[3];
    double high[3];
};

ChildrenSpace SpaceOfChildren(const CPlugTree &tree, const GmIso4 &iso) {
    constexpr double Infinity = std::numeric_limits<double>::infinity();
    ChildrenSpace space = {
            {Infinity, Infinity, Infinity},
            {-Infinity, -Infinity, -Infinity},
    };
    const u32 childCount = tree.GetChildCount();
    for (u32 childIndex = 0u; childIndex < childCount; ++childIndex) {
        const CPlugTree &child = *tree.GetChild(childIndex);
        if (!child.AllowsSurfaceCollision()) {
            continue;
        }
        GmBoxAligned box;
        child.GetTransformedCollisionBox(iso, box);
        const float centers[3] = {box.center.x, box.center.y, box.center.z};
        const float extents[3] = {
                box.halfExtents.x, box.halfExtents.y, box.halfExtents.z};
        for (std::size_t axis = 0u; axis < 3u; ++axis) {
            const double low = static_cast<double>(centers[axis]) -
                               static_cast<double>(extents[axis]);
            const double high = static_cast<double>(centers[axis]) +
                                static_cast<double>(extents[axis]);
            // A value that is not a number makes the space endless.
            space.low[axis] = low >= space.low[axis] ? space.low[axis]
                    : low < space.low[axis]          ? low
                                                     : -Infinity;
            space.high[axis] = high <= space.high[axis] ? space.high[axis]
                    : high > space.high[axis]           ? high
                                                        : Infinity;
        }
    }
    return space;
}

// True only if TestInter answers no on this axis for every box of the space:
// the margin is many times what its single precision sums can be off by.
GM_INLINE bool ClearlyOutsideOnAxis(const GmBoxAligned &box,
                                    const GmIso4 &iso,
                                    double low,
                                    double high,
                                    float GmVec3::*axis) {
    const GmMat3 &rotation = iso.rotation;
    const float center = ((rotation.basisX.*axis * box.center.x +
                           rotation.basisY.*axis * box.center.y) +
                          rotation.basisZ.*axis * box.center.z) +
                         iso.translation.*axis;
    const float extent =
            (std::fabs(rotation.basisX.*axis) * box.halfExtents.x +
             std::fabs(rotation.basisY.*axis) * box.halfExtents.y) +
            std::fabs(rotation.basisZ.*axis) * box.halfExtents.z;
    const double boxLow =
            static_cast<double>(center) - static_cast<double>(extent);
    const double boxHigh =
            static_cast<double>(center) + static_cast<double>(extent);
    const double margin =
            (((std::fabs(boxLow) + std::fabs(boxHigh)) + std::fabs(low)) +
             std::fabs(high)) * 1.0e-5;
    return boxHigh + margin < low || high + margin < boxLow;
}

constexpr std::size_t MaximumNearChildren = 32u;

// ComputeCollision of two corpora whose root boxes overlap. The corpus of all
// triggers of a map has a child for each one: they are compared with the space
// around the car's shapes first, and not with each shape.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void DetectCollisionBetweenNearCorpuses(CHmsCollisionManagerSZone &zone,
                                        CHmsCorpus *a,
                                        CHmsCorpus *b) {
    CPlugTree &treeA = *a->CollisionTree();
    CPlugTree &treeB = *b->CollisionTree();
    const u32 childCountA = treeA.GetChildCount();
    const u32 childCountB = treeB.GetChildCount();
    if (treeA.Surface() != nullptr || treeB.Surface() != nullptr ||
        childCountA < 2u || childCountB < 2u) {
        zone.DetectCollisionBetween(a, b);
        return;
    }

    GmIso4 isoA;
    GmIso4 isoB;
    treeA.ComposeCollisionIso(*a->LocationIso(), isoA);
    treeB.ComposeCollisionIso(*b->LocationIso(), isoB);
    const ChildrenSpace space = SpaceOfChildren(treeA, isoA);
    std::array<CPlugTree *, MaximumNearChildren> nearChildren;
    std::size_t nearCount = 0u;
    for (u32 childIndex = 0u; childIndex < childCountB; ++childIndex) {
        CPlugTree *const child = treeB.GetChild(childIndex);
        const GmBoxAligned &box = child->Box();
        if (!child->HasWorldBox() ||
            ClearlyOutsideOnAxis(box, isoB, space.low[0], space.high[0],
                                 &GmVec3::x) ||
            ClearlyOutsideOnAxis(box, isoB, space.low[2], space.high[2],
                                 &GmVec3::z) ||
            ClearlyOutsideOnAxis(box, isoB, space.low[1], space.high[1],
                                 &GmVec3::y)) {
            continue;
        }
        if (nearCount == MaximumNearChildren) {
            zone.DetectCollisionBetween(a, b);
            return;
        }
        nearChildren[nearCount++] = child;
    }
    if (nearCount == 0u) {
        return;
    }

    zone.SetActiveCorpusPair(a, b);
    for (u32 childIndex = 0u; childIndex < childCountA; ++childIndex) {
        for (std::size_t nearIndex = 0u; nearIndex < nearCount; ++nearIndex) {
            zone.ComputeCollision({
                    treeA.GetChild(childIndex),
                    &isoA,
                    nearChildren[nearIndex],
                    &isoB,
            });
        }
    }
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((hot, noinline))
#endif
void DetectNativeBinary32CachedTemporalSpan(
        CHmsCollisionManagerSZone &zone,
        const GmBoxAligned &movingBox,
        CPlugTree &movingTree,
        CPlugSurface &movingSurface,
        const GmIso4 &movingLocation,
        const OptimizedCpuStaticSurfaceTransformGroup &transforms,
        const OptimizedCpuStaticSurfaceTransformGroup::TemporalCandidateSpan
                &temporalCandidates) {
    const u32 *candidate = temporalCandidates.data;
    const u32 *const end = candidate + temporalCandidates.size;
    const CHmsCollisionManagerSColOctreeCell *const records =
            transforms.RecordData();
    const GmIso4 *const inverses = transforms.InverseData();
    const OptimizedCpuStaticMeshTriangleSidecar *const *const
            triangleSidecars = transforms.TriangleSidecarData();
    for (; candidate != end; ++candidate) {
        const u32 staticTreeIndex = *candidate;
        const CHmsCollisionManagerSColOctreeCell *record =
                &records[staticTreeIndex];
        if (!OptimizedCpuStaticBoundsOverlap(
                    movingBox, record->Bounds()) ||
            !transforms.IsReachedBy(movingBox, staticTreeIndex)) {
            continue;
        }

        // The span contains only surface records, and the advance certificate
        // proves every static surface tree is collision-enabled.
        const CHmsCollisionManagerSColOctreeCell::StaticSurface
                &staticSurface = record->SurfaceData();
        SHmsSphereBufferContact *sphereContact = nullptr;
        CHmsCollisionBuffer *buffer = zone.ChooseCollisionOutputBuffer(
                &movingTree, &movingSurface, &sphereContact);
        const u32 firstNew = buffer->PhysicalCollisionCount();
        const SPlugSurfaceLocatedPair surfacePair = {
            movingSurface,
            movingLocation,
            *staticSurface.surface,
            staticSurface.location,
        };
        const int collided =
                ComputePlugSurfaceCollisionInlineMathOptimizedCpuNativeBinary32WithStaticCache(
                        surfacePair,
                        inverses[staticTreeIndex],
                        triangleSidecars[staticTreeIndex],
                        *buffer);
        if (collided == 0) {
            continue;
        }
        if (sphereContact != nullptr) {
            zone.AddSphereContactOnce(sphereContact);
        }
        zone.TagNewStaticCollisions(
                buffer, firstNew, &movingTree, record);
    }
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((cold, noinline))
#endif
void DetectNativeBinary32CachedColdFallback(
        CHmsCollisionManagerSZone &zone,
        const GmBoxAligned &movingBox,
        CPlugTree &movingTree,
        CPlugSurface &movingSurface,
        const GmIso4 &movingLocation,
        const OptimizedCpuStaticSurfaceTransformGroup &transforms,
        GmOctree<CHmsCollisionManagerSColOctreeCell> &staticTrees) {
    const auto processSurfaceRecord = [&](u32 staticTreeIndex) {
        CHmsCollisionManagerSColOctreeCell *record =
                &staticTrees[staticTreeIndex];
        if (!OptimizedCpuStaticBoundsOverlap(
                    movingBox, record->Bounds()) ||
            !record->ContainsSurface()) {
            return;
        }

        const CHmsCollisionManagerSColOctreeCell::StaticSurface
                &staticSurface = record->SurfaceData();
        SHmsSphereBufferContact *sphereContact = nullptr;
        CHmsCollisionBuffer *buffer = zone.ChooseCollisionOutputBuffer(
                &movingTree, &movingSurface, &sphereContact);
        const u32 firstNew = buffer->PhysicalCollisionCount();
        const SPlugSurfaceLocatedPair surfacePair = {
            movingSurface,
            movingLocation,
            *staticSurface.surface,
            staticSurface.location,
        };
        const int collided =
                ComputePlugSurfaceCollisionInlineMathOptimizedCpuNativeBinary32WithStaticCache(
                        surfacePair,
                        transforms.InverseAt(staticTreeIndex),
                        transforms.TriangleSidecarAt(staticTreeIndex),
                        *buffer);
        if (collided == 0) {
            return;
        }
        if (sphereContact != nullptr) {
            zone.AddSphereContactOnce(sphereContact);
        }
        zone.TagNewStaticCollisions(
                buffer, firstNew, &movingTree, record);
    };

    const u32 staticTreeCount = staticTrees.GetCount();
    for (u32 staticTreeIndex = 0u;
         staticTreeIndex < staticTreeCount;) {
        CHmsCollisionManagerSColOctreeCell *record =
                &staticTrees[staticTreeIndex];
        if (!OptimizedCpuStaticBoundsOverlap(
                    movingBox, record->Bounds())) {
            staticTreeIndex += record->SubtreeEntryCount();
            continue;
        }
        processSurfaceRecord(staticTreeIndex);
        ++staticTreeIndex;
    }
}

// Where the near triangles do not settle a group: without the car's shapes in a
// packet of their own, or near a surface that only the ordinary collision
// handles. Apart, as it is large and rarely needed on Stadium's maps.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void DetectAgainstStaticGroupWithoutNearSearch(
        CHmsCollisionManagerSZone &zone,
        const CHmsCorpus &corpus,
        const OptimizedCpuStaticSurfaceTransformCache &transforms,
        const OptimizedCpuStaticSurfaceTransformGroup &groupTransforms,
        GmOctree<CHmsCollisionManagerSColOctreeCell> &staticTrees) {
    const GmIso4 &movingIso = *corpus.LocationIso();
    const CPlugTree &movingTree = *corpus.CollisionTree();
    bool empty = false;
    if (groupTransforms.ShouldRefreshWholePassPrediction(movingTree)) {
        empty = TrySkipWholeTreeBoundsEmpty(
                movingIso, movingTree, groupTransforms);
        groupTransforms.ObserveWholePassResult(movingTree, empty);
    }
    if (empty) {
        return;
    }
    if (!DetectEllipsoidPacketAgainstStaticGroup(
                zone,
                movingIso,
                movingTree,
                transforms.MovingEllipsoidPacketPlanFor(movingTree),
                groupTransforms,
                staticTrees)) {
        u32 nextTemporalSlotOrdinal = 0u;
        zone.DetectCollisionBetweenTreeAndStaticCollisionTreeOptimizedCpuNativeBinary32Cached(
                movingIso,
                movingTree,
                nextTemporalSlotOrdinal,
                groupTransforms);
    }
}

}  // namespace

bool OptimizedCpuCollectDirectLaneStarBoundsForDifferential(
        const GmIso4 &movingIso,
        const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan,
        bool boundsArithmeticIsBounded,
        std::array<GmBoxAligned,
                   OptimizedCpuMovingEllipsoidPacketPlan::MaxLaneCount>
                *bounds) noexcept {
    if (bounds == nullptr || !boundsArithmeticIsBounded ||
        !movingPlan.IsDirectLaneStar() ||
        movingPlan.LaneCount() !=
                OptimizedCpuMovingEllipsoidPacketPlan::MaxLaneCount ||
        !OptimizedCpuEllipsoidMeshPacketAvailable()) {
        return false;
    }
    EllipsoidPacketTraversalLanes lanes;
    if (CollectDirectLaneStarTraversalLanes(
                movingIso,
                movingPlan,
                boundsArithmeticIsBounded,
                &lanes) !=
        OptimizedCpuMovingEllipsoidPacketPlan::MaxLaneCount) {
        return false;
    }
    for (std::size_t laneIndex = 0u;
         laneIndex < OptimizedCpuMovingEllipsoidPacketPlan::MaxLaneCount;
         ++laneIndex) {
        (*bounds)[laneIndex] = lanes[laneIndex].bounds;
    }
    return true;
}

void CHmsCollisionManager::SZone::DetectCollisionsCorpusOptimizedCpuCached(
        CHmsCollisionBuffer &collisionBuffer,
        CHmsCorpus *corpus,
        const OptimizedCpuStaticSurfaceTransformCache &transforms) {
#if FV_DIRECT_LANE_PACKET
    MovingShapesPass shapesPass;
#endif
    activeCollisionBuffer = &collisionBuffer;

    const u32 groupIndex = corpus->Item()->CollisionGroup();
    CHmsCollisionManagerSGroup *group = &groups[groupIndex - 1u];

    for (CHmsCollisionManagerSAgainstGroup &againstEntry :
         group->againstGroups) {
        CHmsCollisionManagerSAgainstGroup *against = &againstEntry;
        activeCollisionGroupPair = against->collisionGroupPair;

        for (const SGroup::MovingCorpusState &target :
             against->targetGroup->movingCorpuses) {
            CHmsCorpus *other = target.corpus;
            if (against->collisionSchedule.IsEnabled(*corpus, *other)) {
                DetectCollisionBetween(corpus, other);
            }
        }

        activeStaticTargetGroup = against->targetGroup;
        if (against->targetGroup->StaticTreeCount() > 1u) {
            activeCorpusA = corpus;
            const OptimizedCpuStaticSurfaceTransformGroup *groupTransforms =
                    transforms.GroupFor(*against->targetGroup);
            if (groupTransforms == nullptr) {
                DetectCollisionBetweenTreeAndStaticCollisionTreeOptimizedCpu(
                        *corpus->LocationIso(),
                        *corpus->CollisionTree());
            } else {
#if FV_DIRECT_LANE_PACKET
                if (DetectAgainstNearTriangles(
                            *this,
                            *corpus->LocationIso(),
                            *corpus->CollisionTree(),
                            transforms.MovingShapesPlanFor(
                                    *corpus->CollisionTree()),
                            *groupTransforms,
                            against->targetGroup->staticTrees,
                            shapesPass)) {
                    continue;
                }
#endif
                u32 nextTemporalSlotOrdinal = 0u;
                DetectCollisionBetweenTreeAndStaticCollisionTreeOptimizedCpuCached(
                        *corpus->LocationIso(),
                        *corpus->CollisionTree(),
                        nextTemporalSlotOrdinal,
                        *groupTransforms);
            }
        }
    }

    MergeQueuedSphereContacts(collisionBuffer);
}

void CHmsCollisionManager::SZone::
DetectCollisionBetweenTreeAndStaticCollisionTreeOptimizedCpuCached(
        const GmIso4 &movingIsoRef,
        const CPlugTree &movingTree,
        u32 &nextTemporalSlotOrdinal,
        const OptimizedCpuStaticSurfaceTransformGroup &transforms) {
    CHmsCollisionManagerSZone *zone = this;
    const GmIso4 *movingIso = &movingIsoRef;
    const u32 temporalSlotOrdinal = nextTemporalSlotOrdinal++;
    if (!movingTree.HasWorldBox()) {
        return;
    }

    GmIso4 localIso;
    movingTree.ComposeCollisionIso(*movingIso, localIso);

    const u32 childCount = movingTree.GetChildCount();
    for (u32 childIndex = 0u; childIndex < childCount; ++childIndex) {
        zone->DetectCollisionBetweenTreeAndStaticCollisionTreeOptimizedCpuCached(
                localIso,
                *movingTree.GetChild(childIndex),
                nextTemporalSlotOrdinal,
                transforms);
    }

    CPlugSurface *movingSurface = movingTree.Surface();
    if (movingSurface == nullptr) {
        return;
    }
    CPlugTree *movingTreeNode = const_cast<CPlugTree *>(&movingTree);

    GmBoxAligned movingBox;
    movingTree.GetTransformedCollisionBox(*movingIso, movingBox);

    GmOctree<CHmsCollisionManagerSColOctreeCell> &staticTrees =
            zone->activeStaticTargetGroup->staticTrees;
    const u32 staticTreeCount = staticTrees.GetCount();
    const auto processSurfaceRecord = [&](u32 staticTreeIndex,
                                          bool surfaceIsKnown) {
        CHmsCollisionManagerSColOctreeCell *record =
                &staticTrees[staticTreeIndex];
        if (!OptimizedCpuStaticBoundsOverlap(movingBox, record->Bounds()) ||
            (surfaceIsKnown
                     ? !transforms.IsReachedBy(movingBox, staticTreeIndex)
                     : !record->ContainsSurface())) {
            return;
        }

        const SColOctreeCell::StaticSurface &staticSurface =
                record->SurfaceData();
        SHmsSphereBufferContact *sphereContact = nullptr;
        CHmsCollisionBuffer *buffer = zone->ChooseCollisionOutputBuffer(
                movingTreeNode, movingSurface, &sphereContact);
        const u32 firstNew = buffer->PhysicalCollisionCount();
        const SPlugSurfaceLocatedPair surfacePair = {
            *movingSurface,
            localIso,
            *staticSurface.surface,
            staticSurface.location,
        };

        const int surfaceCollisionResult =
                ComputeCollisionOptimizedCpuWithStaticMeshTriangleSidecar(
                        surfacePair,
                        transforms.InverseAt(staticTreeIndex),
                        transforms.TriangleSidecarAt(staticTreeIndex),
                        *buffer);
        if (surfaceCollisionResult) {
            if (sphereContact != nullptr) {
                zone->AddSphereContactOnce(sphereContact);
            }
            zone->TagNewStaticCollisions(
                    buffer, firstNew, movingTreeNode, record);
        }
    };

    OptimizedCpuStaticSurfaceTransformGroup::TemporalCandidateSpan
            temporalCandidates;
    if (transforms.TemporalCandidateSpanFor(
                movingTree,
                temporalSlotOrdinal,
                movingBox,
                &temporalCandidates)) {
        for (std::size_t candidateIndex = 0u;
             candidateIndex < temporalCandidates.size;
             ++candidateIndex) {
            processSurfaceRecord(
                    temporalCandidates.data[candidateIndex], true);
        }
        return;
    }

    for (u32 staticTreeIndex = 0u;
         staticTreeIndex < staticTreeCount;) {
        CHmsCollisionManagerSColOctreeCell *record =
                &staticTrees[staticTreeIndex];
        if (!OptimizedCpuStaticBoundsOverlap(movingBox, record->Bounds())) {
            staticTreeIndex += record->SubtreeEntryCount();
            continue;
        }

        processSurfaceRecord(staticTreeIndex, false);

        ++staticTreeIndex;
    }
}

void CHmsCollisionManager::SZone::
DetectCollisionsCorpusOptimizedCpuNativeBinary32Cached(
        CHmsCollisionBuffer &collisionBuffer,
        CHmsCorpus *corpus,
        const OptimizedCpuStaticSurfaceTransformCache &transforms) {
#if FV_DIRECT_LANE_PACKET
    DirectLaneStarPass nearPass;
#endif
    activeCollisionBuffer = &collisionBuffer;

    const u32 groupIndex = corpus->Item()->CollisionGroup();
    CHmsCollisionManagerSGroup *group = &groups[groupIndex - 1u];

    for (CHmsCollisionManagerSAgainstGroup &againstEntry :
         group->againstGroups) {
        CHmsCollisionManagerSAgainstGroup *against = &againstEntry;
        activeCollisionGroupPair = against->collisionGroupPair;

        for (const SGroup::MovingCorpusState &target :
             against->targetGroup->movingCorpuses) {
            CHmsCorpus *other = target.corpus;
            if (against->collisionSchedule.IsEnabled(*corpus, *other) &&
                RootBoxesOverlap(*corpus, *other)) {
                DetectCollisionBetweenNearCorpuses(*this, corpus, other);
            }
        }

        activeStaticTargetGroup = against->targetGroup;
        if (against->targetGroup->StaticTreeCount() > 1u) {
            activeCorpusA = corpus;
            const OptimizedCpuStaticSurfaceTransformGroup *groupTransforms =
                    transforms.GroupFor(*against->targetGroup);
            if (groupTransforms == nullptr) {
                DetectCollisionBetweenTreeAndStaticCollisionTreeOptimizedCpuNativeBinary32(
                        *corpus->LocationIso(),
                        *corpus->CollisionTree());
            } else {
#if FV_DIRECT_LANE_PACKET
                const OptimizedCpuMovingEllipsoidPacketPlan *const shapes =
                        transforms.MovingShapesPlanFor(
                                *corpus->CollisionTree());
                const bool isStar = shapes != nullptr &&
                        DirectLaneStarPass::Takes(*shapes);
                if (isStar
                            ? DetectAgainstNearTriangles(
                                      *this,
                                      *corpus->LocationIso(),
                                      *corpus->CollisionTree(),
                                      shapes,
                                      *groupTransforms,
                                      against->targetGroup->staticTrees,
                                      nearPass)
                            : DetectShapesAgainstNearTriangles(
                                      *this,
                                      *corpus->LocationIso(),
                                      *corpus->CollisionTree(),
                                      shapes,
                                      *groupTransforms,
                                      against->targetGroup->staticTrees)) {
                    continue;
                }
#endif
                DetectAgainstStaticGroupWithoutNearSearch(
                        *this,
                        *corpus,
                        transforms,
                        *groupTransforms,
                        against->targetGroup->staticTrees);
            }
        }
    }

    MergeQueuedSphereContacts(collisionBuffer);
}

void CHmsCollisionManager::SZone::
DetectCollisionBetweenTreeAndStaticCollisionTreeOptimizedCpuNativeBinary32Cached(
        const GmIso4 &movingIsoRef,
        const CPlugTree &movingTree,
        u32 &nextTemporalSlotOrdinal,
        const OptimizedCpuStaticSurfaceTransformGroup &transforms) {
    CHmsCollisionManagerSZone *zone = this;
    const GmIso4 *movingIso = &movingIsoRef;
    const u32 temporalSlotOrdinal = nextTemporalSlotOrdinal++;
    if (!movingTree.HasWorldBox()) {
        return;
    }

    GmIso4 localIso;
    movingTree.ComposeCollisionIso(*movingIso, localIso);

    const u32 childCount = movingTree.GetChildCount();
    for (u32 childIndex = 0u; childIndex < childCount; ++childIndex) {
        zone->DetectCollisionBetweenTreeAndStaticCollisionTreeOptimizedCpuNativeBinary32Cached(
                localIso,
                *movingTree.GetChild(childIndex),
                nextTemporalSlotOrdinal,
                transforms);
    }

    CPlugSurface *movingSurface = movingTree.Surface();
    if (movingSurface == nullptr) {
        return;
    }
    CPlugTree *movingTreeNode = const_cast<CPlugTree *>(&movingTree);

    GmBoxAligned movingBox;
    movingTree.GetTransformedCollisionBox(*movingIso, movingBox);

    GmOctree<CHmsCollisionManagerSColOctreeCell> &staticTrees =
            zone->activeStaticTargetGroup->staticTrees;

    OptimizedCpuStaticSurfaceTransformGroup::TemporalCandidateSpan
            temporalCandidates;
    if (transforms.TemporalCandidateSpanFor(
                movingTree,
                temporalSlotOrdinal,
                movingBox,
                &temporalCandidates)) {
        if (temporalCandidates.size != 0u) {
            DetectNativeBinary32CachedTemporalSpan(
                    *zone,
                    movingBox,
                    *movingTreeNode,
                    *movingSurface,
                    localIso,
                    transforms,
                    temporalCandidates);
        }
        return;
    }

    DetectNativeBinary32CachedColdFallback(
            *zone,
            movingBox,
            *movingTreeNode,
            *movingSurface,
            localIso,
            transforms,
            staticTrees);
}
