#include "simulation/backends/optimized_cpu/optimized_cpu_float_rules.h"
// OptimizedCpu static collision traversal with immutable transform sidecars.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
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
#include "simulation/backends/optimized_cpu/optimized_cpu_bounded_broad_phase.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_car_tick.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_flat_car.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_static_surface_transform_cache.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_static_triangle_mesh_query.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_native_binary32_collision.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_ellipsoid_mesh_packet.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_shape_places.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_static_bounds_overlap.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vector3.h"

#if defined(__i386__) || defined(__x86_64__)
#include <immintrin.h>
#endif

// AVX-512 comes with FMA, but nothing here may be fused. The build sees to that
// with -ffp-contract=off; this only covers a call without it, not one with
// -ffp-contract=fast.
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

using FlatCar = forevervalidator::simulation::OptimizedCpuFlatCar;
using forevervalidator::simulation::OptimizedCpuColumns3;
using forevervalidator::simulation::OptimizedCpuStaticBoundsOverlap;
using forevervalidator::simulation::OptimizedCpuVector3;

namespace {

constexpr std::size_t EllipsoidPacketWidth = 8u;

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

#if (defined(__i386__) || defined(__x86_64__)) && (defined(__GNUC__) || defined(__clang__))
#define FV_DIRECT_LANE_PACKET 1
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd.h"

// Whether the box of a sphere, turned as its lane is, meets the one of a cell
// and those of all cells around it: as TransformBox makes it of the sphere's
// place in the mesh, and BoundsIntersect asks.
bool SphereBoxMeets(const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
                    std::size_t lane,
                    float radius,
                    const OptimizedCpuCertifiedStaticMeshPacket &mesh,
                    u32 cellIndex) {
    const GmIso4 &place = mesh.meshInverse;
    const auto ofVector = [](const GmVec3 &value) {
        return _mm_setr_ps(value.x, value.y, value.z, 0.0f);
    };
    const __m128 columns[3u] = {ofVector(place.rotation.basisX),
                                ofVector(place.rotation.basisY),
                                ofVector(place.rotation.basisZ)};
    const auto turned = [&](const OptimizedCpuPacketFloatLanes &x,
                            const OptimizedCpuPacketFloatLanes &y,
                            const OptimizedCpuPacketFloatLanes &z) {
        return _mm_add_ps(
                _mm_add_ps(
                        _mm_mul_ps(columns[0u], _mm_set1_ps(x.values[lane])),
                        _mm_mul_ps(columns[1u], _mm_set1_ps(y.values[lane]))),
                _mm_mul_ps(columns[2u], _mm_set1_ps(z.values[lane])));
    };
    const __m128 center = _mm_add_ps(
            turned(prepared.worldTx, prepared.worldTy, prepared.worldTz),
            ofVector(place.translation));
    const __m128 sign = _mm_set1_ps(-0.0f);
    const __m128 radii = _mm_set1_ps(radius);
    const auto reach = [&](__m128 axis) {
        return _mm_mul_ps(_mm_andnot_ps(sign, axis), radii);
    };
    const __m128 half = _mm_add_ps(
            _mm_add_ps(
                    reach(turned(prepared.worldXx, prepared.worldYx,
                                 prepared.worldZx)),
                    reach(turned(prepared.worldXy, prepared.worldYy,
                                 prepared.worldZy))),
            reach(turned(prepared.worldXz, prepared.worldYz,
                         prepared.worldZz)));
    for (;;) {
        const GmBoxAligned &bounds =
                mesh.hierarchy.packetCells[cellIndex].bounds;
        const __m128 apart = _mm_andnot_ps(
                sign, _mm_sub_ps(ofVector(bounds.center), center));
        const __m128 misses = _mm_cmplt_ps(
                _mm_add_ps(ofVector(bounds.halfExtents), half), apart);
        if ((_mm_movemask_ps(misses) & 0x7) != 0) {
            return false;
        }
        const u32 parent = mesh.hierarchy.parents[cellIndex];
        if (parent == cellIndex) {
            return true;
        }
        cellIndex = parent;
    }
}

enum class SphereLaneHit { None, Edge, Face };

// One sphere against one triangle, for the pairs that the packed way leaves
// open. The contact, if there is one, becomes one of a packet's: all but its
// materialB, which merging adds.
__attribute__((noinline))
SphereLaneHit CollideSphereLane(
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        std::size_t lane,
        const OptimizedCpuCertifiedStaticMeshPacket &mesh,
        u32 cellIndex,
        bool boxesMeet,
        const OptimizedCpuPacketContactOwners &owners,
        std::byte *place) {
    static_assert(sizeof(GmCollision) <= 64u);
    const auto &sphere = static_cast<const GmSurfSphere &>(
            *owners.surfaces[lane]->Geometry());
    GmCollision *const contact = ::new (static_cast<void *>(place)) GmCollision;
    if (!GmCollision_Sphere_Triangle_InlineMathOptimizedCpuNativeBinary32(
                {prepared.worldTx.values[lane], prepared.worldTy.values[lane],
                 prepared.worldTz.values[lane]},
                sphere, mesh, cellIndex, contact) ||
        (!boxesMeet &&
         !SphereBoxMeets(prepared, lane, sphere.radius, mesh, cellIndex))) {
        return SphereLaneHit::None;
    }
    contact->localMaterialA = GmLocalMaterialIndex::FromIndex(
            static_cast<std::uint16_t>(owners.localMaterials[lane]));
    contact->materialA = static_cast<EPlugSurfaceMaterialId>(
            owners.surfaceMaterials[lane]);
    return contact->sphereMergePrimary ? SphereLaneHit::Face
                                       : SphereLaneHit::Edge;
}

// The direct-lane star's lanes once per instruction set (the processor picks
// one: OptimizedCpuPacketIsaInUse).
namespace direct_lane_avx2 {
#define FV_PACKET_INLINE inline __attribute__((always_inline, target("avx2,bmi,bmi2,popcnt")))
#if defined(__GNUC__) && !defined(__clang__)
#define FV_DIRECT_LANE_TARGET FV_TICK_CALL __attribute__((hot, noinline, optimize("no-inline-functions,no-unroll-loops"), target("avx2,bmi,bmi2,popcnt")))
#else
#define FV_DIRECT_LANE_TARGET FV_TICK_CALL __attribute__((hot, noinline, target("avx2,bmi,bmi2,popcnt")))
#endif
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_avx.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_direct_lane_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_body_lane_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_sphere_lane_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_undef.inc"
#undef FV_PACKET_INLINE
#undef FV_DIRECT_LANE_TARGET
}  // namespace direct_lane_avx2

// Of the spheres only: more registers for the same instructions.
namespace direct_lane_avx512 {
#define FV_PACKET_INLINE inline __attribute__((always_inline, target("avx2,avx512vl,avx512dq")))
#if defined(__GNUC__) && !defined(__clang__)
#define FV_DIRECT_LANE_TARGET FV_TICK_CALL __attribute__((hot, noinline, optimize("no-inline-functions,no-unroll-loops"), target("avx2,avx512vl,avx512dq")))
#else
#define FV_DIRECT_LANE_TARGET FV_TICK_CALL __attribute__((hot, noinline, target("avx2,avx512vl,avx512dq")))
#endif
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_avx.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_sphere_lane_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_undef.inc"
#undef FV_PACKET_INLINE
#undef FV_DIRECT_LANE_TARGET
}  // namespace direct_lane_avx512

namespace direct_lane_avx {
#define FV_PACKET_INLINE inline __attribute__((always_inline, target("avx")))
#if defined(__GNUC__) && !defined(__clang__)
#define FV_DIRECT_LANE_TARGET FV_TICK_CALL __attribute__((hot, noinline, optimize("no-inline-functions,no-unroll-loops"), target("avx")))
#else
#define FV_DIRECT_LANE_TARGET FV_TICK_CALL __attribute__((hot, noinline, target("avx")))
#endif
#define FV_PACKET_AVX_INTEGERS
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_avx.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_direct_lane_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_body_lane_kernel.inc"
#define FV_SPHERE_LANES_APART
#include "simulation/backends/optimized_cpu/optimized_cpu_sphere_lane_kernel.inc"
#undef FV_SPHERE_LANES_APART
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_undef.inc"
#undef FV_PACKET_AVX_INTEGERS
#undef FV_PACKET_INLINE
#undef FV_DIRECT_LANE_TARGET
}  // namespace direct_lane_avx

namespace direct_lane_sse2 {
#define FV_PACKET_INLINE inline __attribute__((always_inline, target("sse2")))
#if defined(__GNUC__) && !defined(__clang__)
#define FV_DIRECT_LANE_TARGET FV_TICK_CALL __attribute__((hot, noinline, optimize("no-inline-functions,no-unroll-loops"), target("sse2")))
#else
#define FV_DIRECT_LANE_TARGET FV_TICK_CALL __attribute__((hot, noinline, target("sse2")))
#endif
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_sse2.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_direct_lane_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_body_lane_kernel.inc"
#define FV_SPHERE_LANES_APART
#include "simulation/backends/optimized_cpu/optimized_cpu_sphere_lane_kernel.inc"
#undef FV_SPHERE_LANES_APART
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_undef.inc"
#undef FV_PACKET_INLINE
#undef FV_DIRECT_LANE_TARGET
}  // namespace direct_lane_sse2

bool PlaceBodyLanesPacked(
        const OptimizedCpuCarParents &parents,
        const OptimizedCpuCarLayout &layout,
        OptimizedCpuPreparedEllipsoidMeshPacket *prepared) noexcept {
    switch (OptimizedCpuPacketIsaInUse()) {
    case OptimizedCpuPacketIsa::Avx512:
    case OptimizedCpuPacketIsa::Avx2:
        return direct_lane_avx2::PlaceBodyLanesPacked(parents, layout, prepared);
    case OptimizedCpuPacketIsa::Avx:
        return direct_lane_avx::PlaceBodyLanesPacked(parents, layout, prepared);
    case OptimizedCpuPacketIsa::Sse2:
    case OptimizedCpuPacketIsa::Scalar:
        break;
    }
    return direct_lane_sse2::PlaceBodyLanesPacked(parents, layout, prepared);
}

bool BodyLaneBoundsPacked(
        const OptimizedCpuCarParents &parents,
        const OptimizedCpuCarLayout &layout,
        forevervalidator::simulation::OptimizedCpuStaticBoundsPacket8
                *bounds) noexcept {
    switch (OptimizedCpuPacketIsaInUse()) {
    case OptimizedCpuPacketIsa::Avx512:
    case OptimizedCpuPacketIsa::Avx2:
        return direct_lane_avx2::BodyLaneBoundsPacked(parents, layout, bounds);
    case OptimizedCpuPacketIsa::Avx:
        return direct_lane_avx::BodyLaneBoundsPacked(parents, layout, bounds);
    case OptimizedCpuPacketIsa::Sse2:
    case OptimizedCpuPacketIsa::Scalar:
        break;
    }
    return direct_lane_sse2::BodyLaneBoundsPacked(parents, layout, bounds);
}

FV_TICK_CALL std::uint32_t CollideSphereLanesPacked(
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        const OptimizedCpuPacketFloatLanes &sphereRadii,
        std::uint32_t activeMask,
        const OptimizedCpuCertifiedStaticMeshPacket &mesh,
        const OptimizedCpuPacketTriangle *candidates,
        std::size_t candidateCount,
        const OptimizedCpuPacketContactOwners &owners,
        OptimizedCpuPassContacts *contacts) {
    switch (OptimizedCpuPacketIsaInUse()) {
    case OptimizedCpuPacketIsa::Avx512:
        return direct_lane_avx512::CollideSphereLanesPacked(prepared, sphereRadii, activeMask, mesh, candidates, candidateCount, owners, contacts);
    case OptimizedCpuPacketIsa::Avx2:
        return direct_lane_avx2::CollideSphereLanesPacked(prepared, sphereRadii, activeMask, mesh, candidates, candidateCount, owners, contacts);
    case OptimizedCpuPacketIsa::Avx:
        return direct_lane_avx::CollideSphereLanesPacked(prepared, sphereRadii, activeMask, mesh, candidates, candidateCount, owners, contacts);
    case OptimizedCpuPacketIsa::Sse2:
    case OptimizedCpuPacketIsa::Scalar:
        break;
    }
    return direct_lane_sse2::CollideSphereLanesPacked(prepared, sphereRadii, activeMask, mesh, candidates, candidateCount, owners, contacts);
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

#if FV_DIRECT_LANE_PACKET
// A sphere touches the end of an edge from as far as the square of its radius.
GmVec3 SphereReaches(const GmSurfSphere &sphere) {
    const float reach =
            std::max(sphere.radius, sphere.radius * sphere.radius);
    return {reach, reach, reach};
}

// What the search allows for.
bool IsAllowedReach(float reach) {
    return 0.0f < reach && reach <= 8.0f;
}

// What a pass needs of the car's shapes besides their places. False if one is
// not of the kind that the plan was made for.
bool FillCarShapes(CHmsCollisionManagerSZone &zone,
                   const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan,
                   OptimizedCpuCarShapes *shapes) {
    const auto *planLanes = movingPlan.LaneData();
    OptimizedCpuPreparedEllipsoidMeshPacket &prepared = shapes->prepared;
    OptimizedCpuPacketContactOwners &owners = shapes->owners;
    float largestSquared = 0.0f;
    for (std::size_t lane = 0u; lane < EllipsoidPacketWidth; ++lane) {
        const std::size_t source = lane < movingPlan.LaneCount() ? lane : 0u;
        const auto &planLane = planLanes[source];
        CPlugSurface &surface = *planLane.surface;
        const GmSurf *geometry = surface.Geometry();
        if (geometry == nullptr ||
            typeid(*geometry) != (planLane.isSphere ? typeid(GmSurfSphere)
                                                    : typeid(GmSurfEllipsoid))) {
            return false;
        }
        const GmVec3 radii = planLane.isSphere
                ? SphereReaches(static_cast<const GmSurfSphere &>(*geometry))
                : static_cast<const GmSurfEllipsoid &>(*geometry).radii;
        prepared.SetRadii(lane, radii);
        owners.buffers[lane] =
                zone.EnsureTreeSphereContact(planLane.tree, source);
        owners.trees[lane] = planLane.tree;
        owners.surfaces[lane] = &surface;
        owners.SetMaterial(lane, geometry->material);
        const GmBoxAligned &box = surface.GeometryNode()->Bounds();
        const GmVec3 half = {
            std::fabs(box.center.x) + box.halfExtents.x,
            std::fabs(box.center.y) + box.halfExtents.y,
            std::fabs(box.center.z) + box.halfExtents.z,
        };
        largestSquared = std::max(
                largestSquared,
                (half.x * half.x + half.y * half.y) + half.z * half.z);
    }
    shapes->largestHalfDiagonal = std::sqrt(largestSquared) * 1.0001f;
    return true;
}

// Where the ellipsoids of Stadium's car are kept.
void FillCarStar(const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan,
                 OptimizedCpuNearStar *star) {
    static constexpr GmIso4 Unused{};
    star->areTaken = false;
    star->atRoot = 0u;
    for (std::size_t lane = 0u; lane < EllipsoidPacketWidth; ++lane) {
        const auto &node = movingPlan.NodeData()[lane + 1u];
        star->places[lane] =
                node.usesLocalTransform ? &node.tree->LocalIso() : &Unused;
        star->atRoot |= node.usesLocalTransform ? 0u : 1u << lane;
    }
}

// How the shapes hang together.
void FillCarLayout(const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan,
                   OptimizedCpuCarShapes *shapes) {
    const auto *planNodes = movingPlan.NodeData();
    const auto *planLanes = movingPlan.LaneData();
    OptimizedCpuCarLayout &layout = shapes->layout;
    const std::size_t body = movingPlan.BodyNodeIndex();
    layout.body = &planNodes[body].tree->LocalIso();
    for (std::size_t lane = 0u; lane < EllipsoidPacketWidth; ++lane) {
        const auto &planLane =
                planLanes[lane < movingPlan.LaneCount() ? lane : 0u];
        const auto &node = planNodes[planLane.nodeIndex];
        layout.places[lane] = &node.tree->LocalIso();
        layout.belowBody[lane] = node.parentNodeIndex != 0u ? -1 : 0;
        layout.sphereRadii.values[lane] = planLane.isSphere
                ? static_cast<const GmSurfSphere &>(
                          *planLane.surface->Geometry()).radius
                : 0.0f;
    }
    layout.lanesInUse = (1u << movingPlan.LaneCount()) - 1u;
    layout.sphereLanes = movingPlan.SphereLanes();
    // Nothing is where it is measured.
    for (OptimizedCpuPacketFloatLanes &values : layout.measured) {
        values.values.fill(std::numeric_limits<float>::quiet_NaN());
    }
    layout.isStraight = false;
    layout.straight.belowBody = layout.belowBody;
    layout.straight.places = layout.places;
    layout.straight.body = layout.body;
    layout.straight.heights.fill(0);
    layout.straight.staysKnown = false;
}

// The boxes of the shapes' trees without the shapes' translations. False if
// one is made of more than the shapes. The boxes are up to date.
bool MeasureTurnedBoxes(const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan,
                        OptimizedCpuCarLayout *layout) {
    const auto *planLanes = movingPlan.LaneData();
    for (std::size_t lane = 0u; lane < EllipsoidPacketWidth; ++lane) {
        const CPlugTree &tree =
                *planLanes[lane < movingPlan.LaneCount() ? lane : 0u].tree;
        // As CPlugTree::UpdateBoundingBox.
        GmBoxAligned box = tree.Surface()->GeometryNode()->Bounds();
        for (u32 index = 0u; index < tree.GetChildCount(); ++index) {
            const CPlugTree &child = *tree.GetChild(index);
            if (child.HasWorldBox()) {
                box.AddValidPlugTreeBox(child.Box());
            }
        }
        GmIso4 turn = tree.LocalIso();
        const GmVec3 way = turn.translation;
        turn.translation = {0.0f, 0.0f, 0.0f};
        GmBoxAligned turned;
        turned.SetMult(box, turn);
        const GmBoxAligned &made = tree.Box();
        if (!(turned.center.x + way.x == made.center.x &&
              turned.center.y + way.y == made.center.y &&
              turned.center.z + way.z == made.center.z &&
              turned.halfExtents.x == made.halfExtents.x &&
              turned.halfExtents.y == made.halfExtents.y &&
              turned.halfExtents.z == made.halfExtents.z)) {
            return false;
        }
        layout->turnedCenters[0u].values[lane] = turned.center.x;
        layout->turnedCenters[1u].values[lane] = turned.center.y;
        layout->turnedCenters[2u].values[lane] = turned.center.z;
        layout->halfExtents[0u].values[lane] = turned.halfExtents.x;
        layout->halfExtents[1u].values[lane] = turned.halfExtents.y;
        layout->halfExtents[2u].values[lane] = turned.halfExtents.z;
    }
    return true;
}

// The archives have shapes whose axes are not quite of one length or square to
// each other. The search only takes turned ellipsoids, so it gets one that is
// turned nearly as the shape is and holds it. The exact collision takes the
// points p for touched whose D^-1 * R^T * p is no longer than 1, for the axes R
// and the radii D (or D^-1 * R^-1 * p: this holds for both). With the turn Q
// and R = Q * (1 + E), those have D^-1 * Q^T * p no longer than 1 / (1 - F), if
// F is at least as large as the norms of D^-1 * E * D and of its transposed.
// Returns 1 / (1 - F), or 0 if R is too far from a turn.
double FindTurnHolding(const double (&axes)[3u][3u],
                       const GmVec3 &radii,
                       GmMat3 *turn) {
    const auto dot = [](const double (&a)[3u], const double (&b)[3u]) {
        return a[0u] * b[0u] + a[1u] * b[1u] + a[2u] * b[2u];
    };
    double turned[3u][3u];
    for (std::size_t axis = 0u; axis < 3u; ++axis) {
        for (std::size_t value = 0u; value < 3u; ++value) {
            turned[axis][value] = axes[axis][value];
        }
        for (std::size_t before = 0u; before < axis; ++before) {
            const double along = dot(turned[axis], turned[before]);
            for (std::size_t value = 0u; value < 3u; ++value) {
                turned[axis][value] -= along * turned[before][value];
            }
        }
        const double length = std::sqrt(dot(turned[axis], turned[axis]));
        if (!(length > 0.9 && length < 1.1)) {
            return 0.0;
        }
        for (double &value : turned[axis]) {
            value /= length;
        }
    }
    const double sizes[3u] = {radii.x, radii.y, radii.z};
    double first = 0.0;
    double second = 0.0;
    for (std::size_t row = 0u; row < 3u; ++row) {
        for (std::size_t column = 0u; column < 3u; ++column) {
            const double error = dot(turned[row], axes[column]) -
                    (row == column ? 1.0 : 0.0);
            const double stretched = error * sizes[column] / sizes[row];
            const double transposed = error * sizes[row] / sizes[column];
            first += stretched * stretched;
            second += transposed * transposed;
        }
    }
    const double most = std::sqrt(std::max(first, second));
    if (!(most < 0.05)) {
        return 0.0;
    }
    const auto axisOf = [&](std::size_t axis) {
        return GmVec3{static_cast<float>(turned[axis][0u]),
                      static_cast<float>(turned[axis][1u]),
                      static_cast<float>(turned[axis][2u])};
    };
    turn->basisX = axisOf(0u);
    turn->basisY = axisOf(1u);
    turn->basisZ = axisOf(2u);
    // And some roundings.
    return 1.0 / (1.0 - most) + 1.0e-5;
}

// What the search takes for each shape. False if one is too large for it, or
// no turned one: a map can give the car another size on the track.
bool FillSearchedShapes(const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan,
                        OptimizedCpuCarShapes *shapes) {
    const auto *planLanes = movingPlan.LaneData();
    OptimizedCpuPreparedEllipsoidMeshPacket &prepared = shapes->prepared;
    OptimizedCpuCarLayout &layout = shapes->layout;
    layout.hasLooseLanes = false;
    layout.stretchedLanes = 0u;
    for (std::size_t lane = 0u; lane < EllipsoidPacketWidth; ++lane) {
        const auto &planLane =
                planLanes[lane < movingPlan.LaneCount() ? lane : 0u];
        GmVec3 radii = {prepared.radiiX.values[lane],
                        prepared.radiiY.values[lane],
                        prepared.radiiZ.values[lane]};
        const float largest = std::max({radii.x, radii.y, radii.z});
        float looseness = planLane.isSphere
                ? largest - static_cast<const GmSurfSphere &>(
                                    *planLane.surface->Geometry()).radius
                : 0.0f;
        GmMat3 rotation = layout.places[lane]->rotation;
        if (layout.belowBody[lane] != 0) {
            rotation.Mult(layout.body->rotation);
        }
        // A tenth of what the search would still take.
        constexpr float Turned = 1.0e-6f;
        const bool isTurned = OptimizedCpuRotationSkew(rotation) < Turned;
        prepared.SetIsTurned(lane, isTurned);
        if (!isTurned) {
            const double axes[3u][3u] = {
                {rotation.basisX.x, rotation.basisX.y, rotation.basisX.z},
                {rotation.basisY.x, rotation.basisY.y, rotation.basisY.z},
                {rotation.basisZ.x, rotation.basisZ.y, rotation.basisZ.z},
            };
            const double factor =
                    FindTurnHolding(axes, radii, &layout.turns[lane]);
            if (!(factor > 0.0) ||
                !(OptimizedCpuRotationSkew(layout.turns[lane]) < Turned)) {
                return false;
            }
            const float larger = static_cast<float>(factor);
            radii = {radii.x * larger, radii.y * larger, radii.z * larger};
            // On each axis of the world the larger shape reaches farther than
            // the shape by its growth and the errors of the axes, neither more
            // than factor - 1 times the largest radius, and a little of both.
            looseness += static_cast<float>(3.0 * (factor - 1.0)) * largest;
            layout.stretchedLanes |= 1u << lane;
        }
        if (!IsAllowedReach(radii.x) || !IsAllowedReach(radii.y) ||
            !IsAllowedReach(radii.z)) {
            return false;
        }
        shapes->searched.radiiX.values[lane] = radii.x;
        shapes->searched.radiiY.values[lane] = radii.y;
        shapes->searched.radiiZ.values[lane] = radii.z;
        layout.looseness[lane] = looseness;
        layout.hasLooseLanes |= looseness != 0.0f;
    }
    return true;
}

// How far any box of a shape reaches from the shape's center in its parent's
// space, with some room; the box of a tree also holds those of the trees below
// it. They are up to date. Negative if a shape is no turned one, or far off.
float MeasureBoxReach(const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan) {
    const auto *planNodes = movingPlan.NodeData();
    const auto *planLanes = movingPlan.LaneData();
    constexpr double Farthest = 100.0;
    double farthestSquared = 0.0;
    for (std::size_t lane = 0u; lane < movingPlan.LaneCount(); ++lane) {
        const auto &node = planNodes[planLanes[lane].nodeIndex];
        const GmBoxAligned &box = node.tree->Box();
        const GmVec3 center = node.usesLocalTransform
                ? node.tree->LocalIso().translation
                : GmVec3{0.0f, 0.0f, 0.0f};
        const double squared = OptimizedCpuSquaredBoxReach(box, center);
        // Also turns away what is no number.
        if (!(squared < Farthest * Farthest)) {
            return -1.0f;
        }
        farthestSquared = std::max(farthestSquared, squared);
    }
    return static_cast<float>(std::sqrt(farthestSquared) * 1.01);
}

// A place in the world as vectors.
struct PlaceVectors {
    OptimizedCpuColumns3 rotation;
    OptimizedCpuVector3 position;

    // As GmIso4::Mult of a place in this one's space.
    PlaceVectors Of(const GmIso4 &local) const {
        const auto turn = [this](const GmVec3 &direction) {
            return rotation.Transform(OptimizedCpuVector3::Of(direction));
        };
        return {{turn(local.rotation.basisX),
                 turn(local.rotation.basisY),
                 turn(local.rotation.basisZ)},
                turn(local.translation) + position};
    }
    void Store(GmIso4 &place) const {
        rotation.x.Store(place.rotation.basisX);
        rotation.y.Store(place.rotation.basisY);
        rotation.z.Store(place.rotation.basisZ);
        position.Store(place.translation);
    }
    // The fourth of each means nothing.
    void Store(float (&place)[4u][4u]) const {
        const OptimizedCpuVector3 vectors[4u] = {
            rotation.x, rotation.y, rotation.z, position};
        for (std::size_t index = 0u; index < 4u; ++index) {
#if FOREVERVALIDATOR_INLINE_X86_BINARY32
            _mm_store_ps(place[index], vectors[index].lanes);
#else
            place[index][0u] = vectors[index].X();
            place[index][1u] = vectors[index].Y();
            place[index][2u] = vectors[index].Z();
#endif
        }
    }
};

// PlanRootLocation of a car there.
FV_TICK_CALL PlaceVectors RootPlace(
        const OptimizedCpuColumns3 &rotation,
        const OptimizedCpuVector3 &position,
        const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan) {
    const PlaceVectors car = {rotation, position};
    const auto &node = movingPlan.NodeData()[0u];
    return node.usesLocalTransform ? car.Of(node.tree->LocalIso()) : car;
}

// Whether a place in this one's space has the same numbers in the world, if none
// of the space's is zero: each is a product with one and two with zeros.
bool IsNoMove(const GmIso4 &place) {
    const GmMat3 &turn = place.rotation;
    return turn.basisX.x == 1.0f && turn.basisX.y == 0.0f &&
           turn.basisX.z == 0.0f && turn.basisY.x == 0.0f &&
           turn.basisY.y == 1.0f && turn.basisY.z == 0.0f &&
           turn.basisZ.x == 0.0f && turn.basisZ.y == 0.0f &&
           turn.basisZ.z == 1.0f && place.translation.x == 0.0f &&
           place.translation.y == 0.0f && place.translation.z == 0.0f;
}

// Those that surely meet the sure bounds of a record. A shape's own box lies in
// the one that the ordinary collision takes of it, up to a dozen roundings of
// the places. The sure bounds have room for 32 of them, more than both that and
// the test need.
FV_TICK_CALL std::uint32_t LanesSurelyMeeting(
        const OptimizedCpuPacketFloatLanes (&lowestOf)[3u],
        const OptimizedCpuPacketFloatLanes (&highestOf)[3u],
        const GmBoxAligned &bounds) {
    const float centers[3u] = {
        bounds.center.x, bounds.center.y, bounds.center.z};
    const float halves[3u] = {
        bounds.halfExtents.x, bounds.halfExtents.y, bounds.halfExtents.z};
    __m128 low = _mm_castsi128_ps(_mm_set1_epi32(-1));
    __m128 high = low;
    for (std::size_t axis = 0u; axis < 3u; ++axis) {
        const __m128 minimum = _mm_set1_ps(centers[axis] - halves[axis]);
        const __m128 maximum = _mm_set1_ps(centers[axis] + halves[axis]);
        const float *const lowest = lowestOf[axis].values.data();
        const float *const highest = highestOf[axis].values.data();
        low = _mm_and_ps(low, _mm_and_ps(
                _mm_cmple_ps(_mm_load_ps(lowest), maximum),
                _mm_cmple_ps(minimum, _mm_load_ps(highest))));
        high = _mm_and_ps(high, _mm_and_ps(
                _mm_cmple_ps(_mm_load_ps(lowest + 4u), maximum),
                _mm_cmple_ps(minimum, _mm_load_ps(highest + 4u))));
    }
    return static_cast<std::uint32_t>(_mm_movemask_ps(low)) |
           static_cast<std::uint32_t>(_mm_movemask_ps(high)) << 4u;
}

// Mostly the same object, which spares the comparison of names.
bool IsOfKind(const GmSurf &geometry, const std::type_info &expected) {
    const std::type_info &kind = typeid(geometry);
    return &kind == &expected || kind == expected;
}

// The same for shapes some of which reach farther in the search by this much.
FV_TICK_CALL std::uint32_t LooseLanesSurelyMeeting(
        const OptimizedCpuNearLanes &lanes,
        const std::array<float, EllipsoidPacketWidth> &looseness,
        const GmBoxAligned &bounds) {
    OptimizedCpuPacketFloatLanes minimum[3u];
    OptimizedCpuPacketFloatLanes maximum[3u];
    for (std::size_t first = 0u; first < EllipsoidPacketWidth; first += 4u) {
        const __m128 loose = _mm_loadu_ps(looseness.data() + first);
        for (std::size_t axis = 0u; axis < 3u; ++axis) {
            _mm_store_ps(
                    minimum[axis].values.data() + first,
                    _mm_add_ps(_mm_load_ps(lanes.minimum[axis].values.data() +
                                           first), loose));
            _mm_store_ps(
                    maximum[axis].values.data() + first,
                    _mm_sub_ps(_mm_load_ps(lanes.maximum[axis].values.data() +
                                           first), loose));
        }
    }
    return LanesSurelyMeeting(minimum, maximum, bounds);
}

// The contacts of a pass's packets, which wait for all of the pass to be known
// if nothing else finds any in between.
class WaitingContacts {
public:
    WaitingContacts(CHmsCollisionManagerSZone &zone,
                    const OptimizedCpuPacketContactOwners &owners,
                    OptimizedCpuPassContacts &waiting)
        : packets(waiting), zone_(zone), owners_(owners) {}

    // Before another group of static surfaces, and before anything else that
    // may find contacts: those here go to the buffers of their lanes.
    void Flush(void) {
        if (!packets.IsEmpty()) {
            Queue(packets.MoveToLaneBuffers(owners_));
        }
    }

    // The contacts of a group are all there, some of them already in the
    // lanes' buffers if they were too many.
    void EndGroup(void) {
        if (packets.HaveMoved()) {
            Queue(packets.MoveToLaneBuffers(owners_));
        }
    }

    // At the end of a pass, before MergeQueuedSphereContacts.
    void MergeInto(CHmsCollisionBuffer &target) {
        if (zone_.HasQueuedSphereContacts()) {
            Flush();
        } else if (!packets.IsEmpty()) {
            packets.MergeInto(owners_, target);
        }
    }

    OptimizedCpuPassContacts &packets;

private:
    void Queue(std::uint32_t lanes) {
        for (; lanes != 0u; lanes &= lanes - 1u) {
            zone_.AddSphereContactOnce(owners_.buffers[
                    static_cast<std::size_t>(__builtin_ctz(lanes))]);
        }
    }

    CHmsCollisionManagerSZone &zone_;
    const OptimizedCpuPacketContactOwners &owners_;
};

// The car's eight ellipsoids at one place, prepared once for all groups of
// static surfaces that a pass looks at.
class DirectLaneStarPass {
public:
    static constexpr bool HasOnlyEllipsoids = true;
    static constexpr std::uint32_t LanesInUse = 0xffu;
    static constexpr std::uint32_t SphereLanes = 0u;

    // In a planned tick the shapes are the tick's.
    DirectLaneStarPass(CHmsCollisionManagerSZone &zone,
                       OptimizedCpuCarShapes &shapes,
                       bool &shapesAreFilled)
        : prepared(shapes.prepared),
          lanes(shapes.lanes),
          owners(shapes.owners),
          contacts(zone, shapes.owners, shapes.contacts),
          zone_(zone),
          shapes_(shapes),
          shapesAreFilled_(shapesAreFilled) {}

    static bool Takes(const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan) {
        return movingPlan.IsDirectLaneStar() &&
               movingPlan.LaneCount() == EllipsoidPacketWidth;
    }

    // PlanRootLocation of this place, which Prepare does not ask for then.
    void PlaceRoot(const OptimizedCpuColumns3 &rotation,
                   const OptimizedCpuVector3 &position,
                   const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan) {
        const PlaceVectors root = RootPlace(rotation, position, movingPlan);
        root.Store(shapes_.rootLocation);
        root.Store(shapes_.star.root);
        rootIsPlaced_ = true;
    }

    // False if the search among the near triangles does not allow for them.
    FV_TICK_CALL
    bool Prepare(const GmIso4 &movingIso,
                 const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan) {
        if (state_ == State::Unprepared) {
            if (!shapesAreFilled_) {
                (void)FillCarShapes(zone_, movingPlan, &shapes_);
                FillCarStar(movingPlan, &shapes_.star);
                shapesAreFilled_ = true;
            }
            if (!rootIsPlaced_) {
                const GmIso4 &root = shapes_.rootLocation =
                        PlanRootLocation(movingIso, movingPlan);
                PlaceVectors{OptimizedCpuColumns3::Of(root.rotation),
                             OptimizedCpuVector3::Of(root.translation)}
                        .Store(shapes_.star.root);
            }
            state_ = PlaceOptimizedCpuNearStar(
                             &shapes_.star, &prepared, &lanes)
                    ? State::Prepared
                    : State::Unavailable;
        }
        return state_ == State::Prepared;
    }

    // PlaceRoot and Prepare for shapes that are filled. The root's location
    // itself waits for Bounds. All objects are where they belong if there is no
    // flat car.
    bool PlaceAtOnce(FlatCar *known,
                     const OptimizedCpuColumns3 &rotation,
                     const OptimizedCpuVector3 &position,
                     const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan) {
        if (known == nullptr) {
            PlaceRoot(rotation, position, movingPlan);
            RootPlace(rotation, position, movingPlan).Store(shapes_.star.root);
            return PlaceOptimizedCpuNearStar(&shapes_.star, &prepared, &lanes);
        }
        FlatCar &flat = *known;
        flat_ = &flat;
        OptimizedCpuNearStar &star = shapes_.star;
        static_assert(sizeof(OptimizedCpuColumns3) == 12u * sizeof(float));
        alignas(16) float heights[4u];
        _mm_store_ps(heights, flat.WheelHeights());
        OptimizedCpuNearStarPlace place = {
            reinterpret_cast<const float *>(&flat.Rotation()),
            reinterpret_cast<const float *>(&flat.Position()), heights};
        const auto &rootNode = movingPlan.NodeData()[0u];
        if (FV_LIKELY(flat.ShapesStay() && star.areTaken)) {
            if (star.rootIsCar && flat.Position().HasNoZero()) {
                place.onlyPlain = true;
                if (FV_LIKELY(PlaceOptimizedCpuNearStar(
                            &star, place, &prepared, &lanes))) {
                    return true;
                }
                place.onlyPlain = false;
            }
        } else {
            // The trees have not been moved yet.
            flat.PublishPose();
            place.lastHeights = nullptr;
            constexpr std::size_t FirstWheel = 4u;
            if (flat.HasWheelsAt(star.places.data() + FirstWheel)) {
                flat.SetShapesStay();
            }
            star.rootIsCar = !rootNode.usesLocalTransform ||
                    IsNoMove(rootNode.tree->LocalIso());
        }
        if (rootNode.usesLocalTransform) {
            RootPlace(flat.Rotation(), flat.Position(), movingPlan)
                    .Store(star.root);
            place.axes = star.root[0u];
            place.origin = star.root[3u];
        }
        return PlaceOptimizedCpuNearStar(&star, place, &prepared, &lanes);
    }

    FV_TICK_CALL
    bool Bounds(const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan,
                const OptimizedCpuCarTick &tick,
                forevervalidator::simulation::OptimizedCpuStaticBoundsPacket8
                        *bounds) const {
        if (flat_ != nullptr) {
            flat_->PublishPose();
            RootPlace(flat_->Rotation(), flat_->Position(), movingPlan)
                    .Store(shapes_.rootLocation);
        }
        tick.MakeBoxes();
        return DirectLaneStarBoundsPacked(
                shapes_.rootLocation, movingPlan, bounds);
    }

    const OptimizedCpuPreparedEllipsoidMeshPacket &Searched() const {
        return prepared;
    }

    FV_TICK_CALL
    std::uint32_t LanesSurelyMeeting(const GmBoxAligned &bounds) const {
        return ::LanesSurelyMeeting(lanes.minimum, lanes.maximum, bounds);
    }

    // The buffers, trees and surfaces of the lanes are there.
    void BindLanes(const OptimizedCpuMovingEllipsoidPacketPlan &) {}

    // It has no spheres.
    const OptimizedCpuPacketFloatLanes &SphereRadii() const {
        return prepared.radiiX;
    }

    OptimizedCpuPreparedEllipsoidMeshPacket &prepared;
    OptimizedCpuNearLanes &lanes;
    OptimizedCpuPacketContactOwners &owners;
    WaitingContacts contacts;

private:
    enum class State { Unprepared, Prepared, Unavailable };
    State state_ = State::Unprepared;
    bool rootIsPlaced_ = false;
    // Which has the car's place, if PlaceAtOnce has been called.
    FlatCar *flat_ = nullptr;
    CHmsCollisionManagerSZone &zone_;
    OptimizedCpuCarShapes &shapes_;
    bool &shapesAreFilled_;
};

// The same for a car whose shapes hang at its body and at the root.
class BodyAndLeavesPass {
public:
    BodyAndLeavesPass(CHmsCollisionManagerSZone &zone,
                      OptimizedCpuCarTick &tick)
        : prepared(tick.shapes.prepared),
          lanes(tick.shapes.lanes),
          owners(tick.shapes.owners),
          contacts(zone, tick.shapes.owners, tick.shapes.contacts),
          zone_(zone),
          tick_(tick),
          shapes_(tick.shapes) {}

    static constexpr bool HasOnlyEllipsoids = false;
    std::uint32_t LanesInUse = 0u;
    std::uint32_t SphereLanes = 0u;

    static bool Takes(const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan) {
        return movingPlan.IsBodyAndLeaves();
    }

    void PlaceRoot(const OptimizedCpuColumns3 &rotation,
                   const OptimizedCpuVector3 &position,
                   const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan) {
        root_ = RootPlace(rotation, position, movingPlan);
        root_.Store(shapes_.rootLocation);
    }

    FV_TICK_CALL
    bool Prepare(const GmIso4 &,
                 const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan) {
        if (state_ == State::Unprepared) {
            state_ = Place(movingPlan) ? State::Prepared : State::Unavailable;
        }
        return state_ == State::Prepared;
    }

    // PlaceRoot and Prepare for shapes that are filled. All objects are where
    // they belong if there is no flat car.
    bool PlaceAtOnce(FlatCar *flat,
                     const OptimizedCpuColumns3 &rotation,
                     const OptimizedCpuVector3 &position,
                     const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan) {
        OptimizedCpuCarLayout &layout = shapes_.layout;
        OptimizedCpuNearBody &straight = layout.straight;
        if (flat != nullptr) {
            if (FV_LIKELY(flat->ShapesStay() && straight.staysKnown &&
                          position.HasNoZero())) {
                static_assert(sizeof(OptimizedCpuColumns3) ==
                              12u * sizeof(float));
                alignas(16) float heights[4u];
                _mm_store_ps(heights, flat->WheelHeights());
                if (FV_LIKELY(PlaceOptimizedCpuNearBody(
                            &straight,
                            {reinterpret_cast<const float *>(&rotation),
                             reinterpret_cast<const float *>(&position),
                             heights},
                            &prepared, &lanes))) {
                    LanesInUse = layout.lanesInUse;
                    SphereLanes = layout.sphereLanes;
                    flat_ = flat;
                    return true;
                }
            }
            // The trees have not been moved yet.
            flat->PublishPose();
        }
        PlaceRoot(rotation, position, movingPlan);
        if (!Place(movingPlan)) {
            return false;
        }
        if (flat != nullptr && isStraight_ &&
            !(flat->ShapesStay() && straight.staysKnown) &&
            KnowsWheels(*flat, movingPlan)) {
            flat->SetShapesStay();
        }
        return true;
    }

    FV_TICK_CALL
    bool Bounds(const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan,
                const OptimizedCpuCarTick &tick,
                forevervalidator::simulation::OptimizedCpuStaticBoundsPacket8
                        *bounds) const {
        if (flat_ != nullptr) {
            flat_->PublishPose();
            root_ = RootPlace(flat_->Rotation(), flat_->Position(), movingPlan);
            root_.Store(shapes_.rootLocation);
        }
        if (shapes_.layout.hasBoxes) {
            return BodyLaneBoundsPacked(Parents(), shapes_.layout, bounds);
        }
        tick.MakeBoxes();
        GmIso4 body;
        root_.Of(*shapes_.layout.body).Store(body);
        const auto *planLanes = movingPlan.LaneData();
        for (std::size_t lane = 0u; lane < EllipsoidPacketWidth; ++lane) {
            const std::size_t source =
                    lane < movingPlan.LaneCount() ? lane : 0u;
            GmBoxAligned box;
            planLanes[source].tree->GetTransformedCollisionBox(
                    shapes_.layout.belowBody[source] != 0
                            ? body
                            : shapes_.rootLocation,
                    box);
            bounds->SetLane(lane, box);
        }
        return true;
    }

    // What the search takes for the shapes.
    const OptimizedCpuPreparedEllipsoidMeshPacket &Searched() const {
        return shapes_.layout.stretchedLanes != 0u ? shapes_.searched
                                                   : prepared;
    }

    FV_TICK_CALL
    std::uint32_t LanesSurelyMeeting(const GmBoxAligned &bounds) const {
        return shapes_.layout.hasLooseLanes
                ? LooseLanesSurelyMeeting(lanes, shapes_.layout.looseness, bounds)
                : ::LanesSurelyMeeting(lanes.minimum, lanes.maximum, bounds);
    }

    void BindLanes(const OptimizedCpuMovingEllipsoidPacketPlan &) {}

    const OptimizedCpuPacketFloatLanes &SphereRadii() const {
        return shapes_.layout.sphereRadii;
    }

    OptimizedCpuPreparedEllipsoidMeshPacket &prepared;
    OptimizedCpuNearLanes &lanes;
    OptimizedCpuPacketContactOwners &owners;
    WaitingContacts contacts;

private:
    OptimizedCpuCarParents Parents() const {
        OptimizedCpuCarParents parents;
        root_.Store(parents.root);
        root_.Of(*shapes_.layout.body).Store(parents.body);
        return parents;
    }

    // Whether all shapes at the root are wheels of the flat car, and the root is
    // where the car is. Then only those move until the next tick.
    bool KnowsWheels(const FlatCar &flat,
                     const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan) {
        OptimizedCpuNearBody &straight = shapes_.layout.straight;
        straight.staysKnown = false;
        const auto &rootNode = movingPlan.NodeData()[0u];
        if (rootNode.usesLocalTransform &&
            !IsNoMove(rootNode.tree->LocalIso())) {
            return false;
        }
        for (std::size_t lane = 0u; lane < EllipsoidPacketWidth; ++lane) {
            if (straight.belowBody[lane] == 0) {
                const int height = flat.HeightOf(straight.places[lane]);
                if (height < 0) {
                    return false;
                }
                straight.heights[lane] = height;
            }
        }
        straight.staysKnown = true;
        return true;
    }

    FV_TICK_CALL
    bool Place(const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan) {
        if (!tick_.shapesAreFilled) {
            shapes_.isAvailable = FillCarShapes(zone_, movingPlan, &shapes_);
            if (shapes_.isAvailable) {
                FillCarLayout(movingPlan, &shapes_);
            }
            tick_.shapesAreFilled = true;
        }
        if (!shapes_.isAvailable) {
            return false;
        }
        OptimizedCpuCarLayout &layout = shapes_.layout;
        LanesInUse = layout.lanesInUse;
        SphereLanes = layout.sphereLanes;
        if (layout.isStraight) {
            alignas(16) float root[4u][4u];
            root_.Store(root);
            isStraight_ = PlaceOptimizedCpuNearBody(
                    &layout.straight, {root[0u], root[3u], nullptr}, &prepared,
                    &lanes);
            if (isStraight_) {
                return true;
            }
        }
        const OptimizedCpuCarParents parents = Parents();
        if (!PlaceBodyLanesPacked(parents, layout, &prepared) &&
            !Measure(movingPlan)) {
            return false;
        }
        // This also makes sure that the lanes are turned and nothing else. So
        // is the root then, as one of them hangs right below it, and what a
        // box reaches in its parent's space holds in the world's.
        if (layout.stretchedLanes != 0u) {
            PlaceSearched();
        }
        if (!PrepareOptimizedCpuNearLanes(Searched(), &lanes)) {
            return false;
        }
        lanes.boxReach = layout.boxReach;
        return true;
    }

    void PlaceSearched() {
        const OptimizedCpuCarLayout &layout = shapes_.layout;
        OptimizedCpuPreparedEllipsoidMeshPacket &searched = shapes_.searched;
        searched.worldXx = prepared.worldXx;
        searched.worldXy = prepared.worldXy;
        searched.worldXz = prepared.worldXz;
        searched.worldYx = prepared.worldYx;
        searched.worldYy = prepared.worldYy;
        searched.worldYz = prepared.worldYz;
        searched.worldZx = prepared.worldZx;
        searched.worldZy = prepared.worldZy;
        searched.worldZz = prepared.worldZz;
        searched.worldTx = prepared.worldTx;
        searched.worldTy = prepared.worldTy;
        searched.worldTz = prepared.worldTz;
        for (std::uint32_t stretched = layout.stretchedLanes; stretched != 0u;
             stretched &= stretched - 1u) {
            const std::size_t lane =
                    static_cast<std::size_t>(__builtin_ctz(stretched));
            GmMat3 turn = layout.turns[lane];
            turn.Mult(shapes_.rootLocation.rotation);
            searched.worldXx.values[lane] = turn.basisX.x;
            searched.worldYx.values[lane] = turn.basisX.y;
            searched.worldZx.values[lane] = turn.basisX.z;
            searched.worldXy.values[lane] = turn.basisY.x;
            searched.worldYy.values[lane] = turn.basisY.y;
            searched.worldZy.values[lane] = turn.basisY.z;
            searched.worldXz.values[lane] = turn.basisZ.x;
            searched.worldYz.values[lane] = turn.basisZ.y;
            searched.worldZz.values[lane] = turn.basisZ.z;
        }
    }

    bool Measure(const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan) {
        OptimizedCpuCarLayout &layout = shapes_.layout;
        // Nothing is where it is measured, if this comes to no end.
        for (OptimizedCpuPacketFloatLanes &values : layout.measured) {
            values.values.fill(std::numeric_limits<float>::quiet_NaN());
        }
        layout.isStraight = false;
        layout.straight.staysKnown = false;
        tick_.MakeBoxes();
        // Of the body as a parent, too.
        constexpr float Tolerance = 1.0e-3f;
        if (!(OptimizedCpuRotationSkew(layout.body->rotation) < Tolerance) ||
            !FillSearchedShapes(movingPlan, &shapes_)) {
            return false;
        }
        layout.hasBoxes = MeasureTurnedBoxes(movingPlan, &layout);
        const float reach = MeasureBoxReach(movingPlan);
        if (reach < 0.0f) {
            return false;
        }
        layout.boxReach = reach;
        layout.straight.boxReach = reach;
        tick_.ForgetSurroundings();
        shapes_.largestHalfDiagonal = reach;
        for (std::size_t lane = 0u; lane < EllipsoidPacketWidth; ++lane) {
            const float *const place =
                    reinterpret_cast<const float *>(layout.places[lane]);
            for (std::size_t value = 0u; value < 12u; ++value) {
                layout.measured[value].values[lane] = place[value];
            }
        }
        const auto isStraight = [](const GmIso4 &place) {
            constexpr GmMat3 Straight = {
                {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
            return std::memcmp(&place.rotation, &Straight,
                               sizeof(Straight)) == 0;
        };
        layout.isStraight = isStraight(*layout.body) &&
                layout.stretchedLanes == 0u &&
                std::all_of(layout.places.begin(), layout.places.end(),
                            [&](const GmIso4 *place) {
                                return isStraight(*place);
                            });
        for (std::size_t axis = 0u; axis < 3u; ++axis) {
            layout.straight.ways[axis] = layout.measured[9u + axis];
        }
        return true;
    }

    enum class State { Unprepared, Prepared, Unavailable };
    State state_ = State::Unprepared;
    CHmsCollisionManagerSZone &zone_;
    OptimizedCpuCarTick &tick_;
    OptimizedCpuCarShapes &shapes_;
    mutable PlaceVectors root_;
    // Which has the car's place, if only PlaceAtOnce has been asked for it.
    FlatCar *flat_ = nullptr;
    bool isStraight_ = false;
};

// The same for one to eight ellipsoids and spheres, however they hang together.
class MovingShapesPass {
public:
    explicit MovingShapesPass(CHmsCollisionManagerSZone &zone)
        : contacts(zone, owners, packets_), zone_(zone) {}

    static constexpr bool HasOnlyEllipsoids = false;
    std::uint32_t LanesInUse = 0u;
    std::uint32_t SphereLanes = 0u;

    static bool Takes(const OptimizedCpuMovingEllipsoidPacketPlan &) {
        return true;
    }

    FV_TICK_CALL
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

    FV_TICK_CALL
    bool Bounds(const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan,
                const OptimizedCpuCarTick &tick,
                forevervalidator::simulation::OptimizedCpuStaticBoundsPacket8
                        *bounds) const {
        tick.MakeBoxes();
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

    const OptimizedCpuPacketFloatLanes &SphereRadii() const {
        return sphereRadii_;
    }

    const OptimizedCpuPreparedEllipsoidMeshPacket &Searched() const {
        return prepared;
    }

    FV_TICK_CALL
    std::uint32_t LanesSurelyMeeting(const GmBoxAligned &bounds) const {
        return LooseLanesSurelyMeeting(lanes, looseness_, bounds);
    }

    void BindLanes(const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan) {
        const auto *planLanes = movingPlan.LaneData();
        for (std::size_t lane = 0u; lane < movingPlan.LaneCount(); ++lane) {
            const CPlugSurface &surface = *planLanes[lane].surface;
            owners.buffers[lane] =
                    zone_.EnsureTreeSphereContact(planLanes[lane].tree, lane);
            owners.trees[lane] = planLanes[lane].tree;
            owners.surfaces[lane] = &surface;
            owners.SetMaterial(lane, surface.Geometry()->material);
        }
    }

    OptimizedCpuPreparedEllipsoidMeshPacket prepared;
    OptimizedCpuNearLanes lanes;
    OptimizedCpuPacketContactOwners owners;
    WaitingContacts contacts;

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
                PlaceVectors{OptimizedCpuColumns3::Of(parentLocation.rotation),
                             OptimizedCpuVector3::Of(
                                     parentLocation.translation)}
                        .Of(node.tree->LocalIso())
                        .Store(nodeLocations_.ConstructAt(index));
            } else {
                nodeLocations_.ConstructAt(index, parentLocation);
            }
        }
        const auto *planLanes = movingPlan.LaneData();
        const GmIso4 *places[EllipsoidPacketWidth];
        for (std::size_t lane = 0u; lane < EllipsoidPacketWidth; ++lane) {
            const auto &planLane = planLanes[SourceOf(lane, movingPlan)];
            const GmSurf *geometry = planLane.surface->Geometry();
            if (geometry == nullptr ||
                !IsOfKind(*geometry, planLane.isSphere
                                             ? typeid(GmSurfSphere)
                                             : typeid(GmSurfEllipsoid))) {
                return false;
            }
            GmVec3 radii;
            looseness_[lane] = 0.0f;
            sphereRadii_.values[lane] = 0.0f;
            if (planLane.isSphere) {
                const auto &sphere =
                        static_cast<const GmSurfSphere &>(*geometry);
                radii = SphereReaches(sphere);
                sphereRadii_.values[lane] = sphere.radius;
                looseness_[lane] = radii.x - sphere.radius;
            } else {
                radii = static_cast<const GmSurfEllipsoid &>(*geometry).radii;
            }
            if (!IsAllowedReach(radii.x) || !IsAllowedReach(radii.y) ||
                !IsAllowedReach(radii.z)) {
                return false;
            }
            places[lane] = &nodeLocations_[planLane.nodeIndex];
            prepared.radiiX.values[lane] = radii.x;
            prepared.radiiY.values[lane] = radii.y;
            prepared.radiiZ.values[lane] = radii.z;
        }
        FillOptimizedCpuShapePacket(places, &prepared);
        LanesInUse = (1u << movingPlan.LaneCount()) - 1u;
        SphereLanes = movingPlan.SphereLanes();
        return true;
    }

    bool MeasureBoxes(const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan) {
        const auto *planNodes = movingPlan.NodeData();
        const auto *planLanes = movingPlan.LaneData();
        const GmIso4 *measured = nullptr;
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
        }
        lanes.boxReach = MeasureBoxReach(movingPlan);
        return lanes.boxReach >= 0.0f;
    }

    enum class State { Unprepared, Prepared, Unavailable };
    State state_ = State::Unprepared;
    CHmsCollisionManagerSZone &zone_;
    OptimizedCpuPassContacts packets_;
    GmIso4 movingIso_;
    UninitializedObjectArray<
            GmIso4,
            OptimizedCpuMovingEllipsoidPacketPlan::MaxNodeCount>
            nodeLocations_;
    OptimizedCpuPacketFloatLanes sphereRadii_;
    std::array<float, EllipsoidPacketWidth> looseness_;
};

// Whether the lanes meet the boxes of a record and of all those around it.
bool LanesReach(
        std::uint32_t lanes,
        const forevervalidator::simulation::OptimizedCpuStaticBoundsPacket8
                &laneBounds,
        const OptimizedCpuStaticSurfaceTransformGroup &transforms,
        u32 recordIndex) {
    for (;;) {
        if ((lanes & ~forevervalidator::simulation::
                     OptimizedCpuStaticBoundsOverlapPacket8(
                             laneBounds,
                             transforms.RecordData()[recordIndex].Bounds())) !=
            0u) {
            return false;
        }
        const u32 parent = transforms.ParentToAskOf(recordIndex);
        if (parent == recordIndex) {
            return true;
        }
        recordIndex = parent;
    }
}

// Takes the contacts with these records out of the lanes' buffers again, where
// they are the last ones.
__attribute__((cold, noinline))
void DropContactsWith(
        const OptimizedCpuPacketTriangle *contacts,
        std::size_t count,
        GmOctree<CHmsCollisionManagerSColOctreeCell> &staticTrees,
        std::uint32_t lanes,
        const OptimizedCpuPacketContactOwners &owners) {
    const auto isWithThem = [&](const CPlugTree *tree) {
        for (std::size_t index = 0u; index < count; ++index) {
            if (staticTrees[contacts[index].recordIndex].SurfaceData().tree ==
                tree) {
                return true;
            }
        }
        return false;
    };
    for (; lanes != 0u; lanes &= lanes - 1u) {
        SHmsSphereBufferContact &buffer = *owners.buffers[
                static_cast<std::size_t>(__builtin_ctz(lanes))];
        u32 left = buffer.PhysicalCollisionCount();
        while (left != 0u &&
               isWithThem(buffer.PhysicalCollisionAtOrNull(left - 1u)
                                  ->TreeB())) {
            --left;
        }
        buffer.KeepFirst(left);
    }
}

// The car's shapes against the triangles that the search has found. False,
// without any contact, if a surface that only the ordinary collision handles is
// among them or a box may miss one that the shape's contact is in.
// The contacts of other groups that are still in the packets go to the lanes'
// buffers first, or stay if all of the pass's do.
template <bool Stay, typename Pass>
GM_INLINE bool CollideWithNearTriangles(
        const OptimizedCpuStaticSurfaceTransformGroup::NearContacts &contacts,
        CHmsCorpus *movingCorpus,
        const CHmsItem::SHmsCollisionGroupPair *groupPair,
        const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan,
        const OptimizedCpuStaticSurfaceTransformGroup &transforms,
        GmOctree<CHmsCollisionManagerSColOctreeCell> &staticTrees,
        const OptimizedCpuCarTick &tick,
        Pass &pass) {
    // The entries of a record lie together, so mostly the first tells for all.
    const bool isOneRecord = contacts.data[0u].recordIndex ==
            contacts.data[contacts.size - 1u].recordIndex;
    const std::size_t entriesToAsk = isOneRecord ? 1u : contacts.size;
    for (std::size_t index = 0u; index < entriesToAsk; ++index) {
        if (contacts.data[index].cellIndex ==
            OptimizedCpuNearFace::WholeRecord) {
            return false;
        }
    }
    OptimizedCpuPreparedEllipsoidMeshPacket &prepared = pass.prepared;
    OptimizedCpuPacketContactOwners &owners = pass.owners;
    if constexpr (!Stay) {
        pass.contacts.Flush();
    }
    owners.movingCorpus = movingCorpus;
    owners.groupPair = groupPair;
    // All lanes at once: which of them are active is hard to predict.
    pass.BindLanes(movingPlan);
    forevervalidator::simulation::OptimizedCpuStaticBoundsPacket8 laneBounds;
    bool hasBounds = false;
    std::uint32_t collidedMask = 0u;
    for (std::size_t first = 0u, last = 0u; first < contacts.size;
         first = last) {
        const u32 recordIndex = contacts.data[first].recordIndex;
        std::uint32_t nearMask = 0u;
        // How many there are is hard to predict. The lanes in use may be more
        // than those near: each entry has its own.
        if (Pass::HasOnlyEllipsoids && isOneRecord) {
            last = contacts.size;
            nearMask = pass.LanesInUse;
        } else {
            for (last = first; last < contacts.size &&
                               contacts.data[last].recordIndex == recordIndex;
                 ++last) {
                nearMask |= contacts.data[last].laneMask;
            }
            nearMask &= pass.LanesInUse;
        }
        const CHmsCollisionManager::SColOctreeCell::StaticSurface &surface =
                staticTrees[recordIndex].SurfaceData();
        owners.staticCorpus = surface.corpus;
        owners.staticTree = surface.tree;
        owners.staticSurface = surface.surface;
        const OptimizedCpuCertifiedStaticMeshPacket &mesh =
                transforms.NearMeshPacketAt(recordIndex);
        std::uint32_t hitMask = 0u;
        if ((nearMask & ~pass.SphereLanes) != 0u) {
            hitMask = GmCollision_PreparedEllipsoidPacket_Triangles_InlineMathOptimizedCpuNativeBinary32WithCertifiedStaticMesh(
                    prepared,
                    nearMask & ~pass.SphereLanes,
                    mesh,
                    contacts.data + first,
                    last - first,
                    owners,
                    &pass.contacts.packets);
        }
        if ((nearMask & pass.SphereLanes) != 0u) {
            hitMask |= CollideSphereLanesPacked(
                    prepared, pass.SphereRadii(), nearMask & pass.SphereLanes,
                    mesh, contacts.data + first, last - first, owners,
                    &pass.contacts.packets);
        }
        if (hitMask == 0u) {
            continue;
        }
        collidedMask |= hitMask;
        // The ordinary collision only comes to the mesh for a lane whose box
        // meets those of the record and all around it. Without a contact that
        // makes no difference, and with one the boxes surely meet unless it is
        // right at the record's edge. Then the ordinary boxes have to tell, and
        // where they do not meet after all, the ordinary way starts anew.
        const std::uint32_t unsure = hitMask &
                ~pass.LanesSurelyMeeting(transforms.SureBoundsAt(recordIndex));
        if (unsure != 0u) {
            if ((!hasBounds && !pass.Bounds(movingPlan, tick, &laneBounds)) ||
                !LanesReach(unsure, laneBounds, transforms, recordIndex)) {
                pass.contacts.packets.Forget();
                DropContactsWith(contacts.data, last, staticTrees, collidedMask,
                                 owners);
                return false;
            }
            hasBounds = true;
        }
    }
    pass.contacts.EndGroup();
    return true;
}

// The car's shapes against the triangles around it that they can touch. False,
// without any contact, where that does not hold for sure or a surface that only
// the ordinary collision handles is among them.
// Where the shapes are within the tick's surroundings, the near triangles are
// those for them.
template <bool IsWithin = false, typename Pass>
__attribute__((hot, noinline))
FV_TICK_CALL bool DetectAgainstNearTriangles(
        CHmsCollisionManagerSZone &zone,
        const GmIso4 &movingIso,
        const OptimizedCpuMovingEllipsoidPacketPlan *movingPlan,
        const OptimizedCpuStaticSurfaceTransformGroup &transforms,
        GmOctree<CHmsCollisionManagerSColOctreeCell> &staticTrees,
        const OptimizedCpuCarTick &tick,
        bool arithmeticIsBounded,
        Pass &pass) {
    if (!arithmeticIsBounded || movingPlan == nullptr ||
        !Pass::Takes(*movingPlan) ||
        !OptimizedCpuEllipsoidMeshPacketAvailable()) {
        return false;
    }

    OptimizedCpuStaticSurfaceTransformGroup::NearContacts contacts;
    if constexpr (IsWithin) {
        transforms.NearContactsWithin(pass.Searched(), pass.lanes, &contacts);
    } else if (!pass.Prepare(movingIso, *movingPlan) ||
               !transforms.NearContactsFor(
                       pass.Searched(), pass.lanes, &contacts)) {
        return false;
    }
    return contacts.size == 0u ||
           CollideWithNearTriangles<false>(
                   contacts, zone.ActiveCorpusA(),
                   zone.ActiveCollisionGroupPair(), *movingPlan, transforms,
                   staticTrees, tick, pass);
}

// Made when a car first needs it: it is large, and Stadium's car does not.
struct LateShapesPass {
    bool isMade = false;
    UninitializedObjectArray<MovingShapesPass, 1u> pass;
};

// On its own, to keep the way of Stadium's car short. The groups of a pass
// share the late one, if there is one.
__attribute__((noinline))
bool DetectShapesAgainstNearTriangles(
        CHmsCollisionManagerSZone &zone,
        const GmIso4 &movingIso,
        const OptimizedCpuMovingEllipsoidPacketPlan *movingPlan,
        const OptimizedCpuStaticSurfaceTransformGroup &transforms,
        GmOctree<CHmsCollisionManagerSColOctreeCell> &staticTrees,
        const OptimizedCpuCarTick &tick,
        bool arithmeticIsBounded,
        LateShapesPass *late) {
    // It measures the boxes.
    tick.MakeBoxes();
    LateShapesPass ofGroup;
    if (late == nullptr) {
        late = &ofGroup;
    }
    if (!late->isMade) {
        late->pass.ConstructAt(0u, zone);
        late->isMade = true;
    }
    MovingShapesPass &pass = late->pass[0u];
    const bool isSettled = DetectAgainstNearTriangles(
            zone, movingIso, movingPlan, transforms, staticTrees, tick,
            arithmeticIsBounded, pass);
    pass.contacts.Flush();
    return isSettled;
}
#endif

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
            !transforms.CollidesAt(staticTreeIndex)) {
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

}  // namespace

void CHmsCollisionManager::SZone::DetectCollisionsCorpusOptimizedCpuCached(
        CHmsCollisionBuffer &collisionBuffer,
        CHmsCorpus *corpus,
        const OptimizedCpuStaticSurfaceTransformCache &transforms) {
#if FV_DIRECT_LANE_PACKET
    MovingShapesPass shapesPass(*this);
    transforms.CarTick().MakeBoxes();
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
                const bool isSettled = DetectAgainstNearTriangles(
                        *this,
                        *corpus->LocationIso(),
                        transforms.MovingShapesPlanFor(
                                *corpus->CollisionTree()),
                        *groupTransforms,
                        against->targetGroup->staticTrees,
                        transforms.CarTick(),
                        groupTransforms->BroadPhaseArithmeticIsBoundedFor(
                                *corpus->CollisionTree(),
                                *corpus->LocationIso()),
                        shapesPass);
                shapesPass.contacts.Flush();
                if (isSettled) {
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
                     : !transforms.CollidesAt(staticTreeIndex))) {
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

#if FV_DIRECT_LANE_PACKET
static_assert(FOREVERVALIDATOR_OPTIMIZED_CPU_PASS_CONTACTS);

template <typename Pass>
GM_INLINE const OptimizedCpuPassContacts *
OptimizedCpuCarTick::FindContactsInSurroundings(
        CHmsCollisionManagerSZone &zone,
        CHmsCorpus &car,
        FlatCar *flat,
        const OptimizedCpuCarRest::Columns &rotation,
        const OptimizedCpuCarRest::Vector &position,
        Pass &pass) {
    if (!pass.PlaceAtOnce(flat, rotation, position, *shapesPlan_)) {
        return nullptr;
    }
    if (!IsWithinSurroundings(shapes.lanes)) {
        RootPlace(rotation, position, *shapesPlan_).Store(shapes.rootLocation);
        if (!LookAround()) {
            return nullptr;
        }
    }
    shapes.contacts.Forget();
    bool isAlone = true;
    static_assert(std::tuple_size_v<decltype(surroundings_.plainAgainsts)> ==
                  2u);
    std::uint32_t lanesOfFirst = 0u;
    for (std::size_t plain = 0u; plain < surroundings_.plainCount; ++plain) {
        const Against &against = *surroundings_.plainAgainsts[plain];
        if (plain != 0u && !zone.HasQueuedSphereContacts()) {
            lanesOfFirst = shapes.contacts.Lanes();
        }
        OptimizedCpuStaticSurfaceTransformGroup::NearContacts contacts;
        // The search may take larger shapes than the exact test.
        against.transforms->NearContactsWithin(
                pass.Searched(), shapes.lanes, &contacts);
        if (contacts.size == 0u) {
            continue;
        }
        isAlone = false;
        const bool isDone = CollideWithNearTriangles<true>(
                contacts, &car, against.groupPair, *shapesPlan_,
                *against.transforms, against.target->staticTrees, *this, pass);
        if (!isDone) {
            for (SHmsSphereBufferContact *const contact :
                 zone.sphereBufferContacts) {
                contact->Clear();
                contact->queuedForMerge = false;
            }
            zone.sphereBufferContacts.clear();
            // Those of the group before may be there, if it did not leave room.
            for (std::size_t lane = 0u; plain != 0u && lane < 8u; ++lane) {
                shapes.owners.buffers[lane]->Clear();
            }
            return nullptr;
        }
    }
    isInTheAir_ = isAlone;
    if (Pass::HasOnlyEllipsoids && isAlone && flat != nullptr) {
        const PlaceVectors root = RootPlace(rotation, position, *shapesPlan_);
        MakeEmptySpace(root.rotation, root.position, *flat);
    }
    rest.SetPlace(rotation, position);
    if (FV_UNLIKELY(zone.HasQueuedSphereContacts())) {
        // More than the packets hold. Those of the first group may have waited
        // for the second one's: its lanes go first.
        pass.contacts.Flush();
        std::stable_partition(
                zone.sphereBufferContacts.begin(),
                zone.sphereBufferContacts.end(),
                [&](const SHmsSphereBufferContact *contact) {
                    for (std::uint32_t left = lanesOfFirst; left != 0u;
                         left &= left - 1u) {
                        if (shapes.owners.buffers[static_cast<std::size_t>(
                                    __builtin_ctz(left))] == contact) {
                            return true;
                        }
                    }
                    return false;
                });
        return nullptr;
    }
    return &shapes.contacts;
}

__attribute__((hot))
const OptimizedCpuPassContacts *OptimizedCpuCarTick::FindContactsOfPlainCar(
        CHmsCollisionManagerSZone &zone,
        CHmsCorpus &car,
        const OptimizedCpuCarRest::Columns &rotation,
        const OptimizedCpuCarRest::Vector &position,
        FlatCar *flat) {
    if (space_.isKnown && flat != nullptr && IsFor(car)) {
        const PlaceVectors root = RootPlace(rotation, position, *shapesPlan_);
        if (IsWithinEmptySpace(root.rotation, root.position, *flat)) {
            shapes.contacts.Forget();
            return &shapes.contacts;
        }
    }
    // Where the surroundings are known the shapes are filled.
    if (!surroundings_.isKnown || !surroundings_.isPlain || !IsFor(car) ||
        !OptimizedCpuIsBoundedBroadPhasePlace(rotation, position) ||
        rest.IsAt(rotation, position)) {
        return nullptr;
    }
    if (surroundings_.isStar) {
        DirectLaneStarPass pass(zone, shapes, shapesAreFilled);
        return FindContactsInSurroundings(
                zone, car, flat, rotation, position, pass);
    }
    BodyAndLeavesPass pass(zone, *this);
    return FindContactsInSurroundings(
            zone, car, flat, rotation, position, pass);
}

void CHmsCollisionManager::SZone::DetectCollisionsOfCarOptimizedCpu(
        CHmsCollisionBuffer &collisionBuffer,
        CHmsCorpus &car,
        OptimizedCpuCarTick &tick) {
    activeCollisionBuffer = &collisionBuffer;
    // Those of the last pass may still be there.
    tick.shapes.contacts.Forget();
    const OptimizedCpuMovingEllipsoidPacketPlan *const plan =
            tick.ShapesPlan();
    const bool hasPackets =
            plan != nullptr && OptimizedCpuEllipsoidMeshPacketAvailable();
    const bool isStar = hasPackets && DirectLaneStarPass::Takes(*plan);
    const bool hasBody = !isStar && hasPackets && BodyAndLeavesPass::Takes(*plan);
    const bool isKnown = isStar || hasBody;
    // The integration has just written them, one vector after the other.
    const CHmsDyna::CHmsStateDyna &state = car.Dynamics()->CurrentState();
    const OptimizedCpuColumns3 rotation =
            OptimizedCpuColumns3::Of(state.rotation);
    const OptimizedCpuVector3 position = OptimizedCpuVector3::Of(state.position);
    const bool placeIsBounded =
            OptimizedCpuIsBoundedBroadPhasePlace(rotation, position);
    // At the start of a race the car stands for a second.
    const bool isAgain = isKnown && tick.rest.IsAt(rotation, position);
    if (isAgain && tick.rest.HasContactsOf(*plan) &&
        collisionBuffer.PhysicalCollisionCount() == 0u) {
        for (const SHmsPhysicalCollision &contact : tick.rest.Contacts()) {
            collisionBuffer.AddPhysicalCollision(contact);
        }
        return;
    }
    tick.rest.SetPlace(rotation, position);
    bool isSettled = true;

    // Without a pass for the car's shapes, each group makes one.
    const auto detect = [&](auto *pass) {
        if (pass != nullptr) {
            pass->PlaceRoot(rotation, position, *plan);
        }
        const auto detectOrdinarily =
                [&](const OptimizedCpuCarTick::Against &against) {
            isSettled = false;
            if (pass != nullptr) {
                pass->contacts.Flush();
            }
            tick.MakeBoxes();
            u32 nextTemporalSlotOrdinal = 0u;
            DetectCollisionBetweenTreeAndStaticCollisionTreeOptimizedCpuNativeBinary32Cached(
                    *car.LocationIso(),
                    *car.CollisionTree(),
                    nextTemporalSlotOrdinal,
                    *against.transforms);
        };
        // Only the general ways need it then.
        const GmIso4 &location = pass != nullptr ? tick.shapes.rootLocation
                                                 : *car.LocationIso();
        const bool isWithin = pass != nullptr && placeIsBounded &&
                pass->Prepare(location, *plan) &&
                tick.IsWithinSurroundings(pass->lanes);
        bool isKnownAround = true;
        for (const OptimizedCpuCarTick::Against &against : tick.Againsts()) {
            if (isWithin) {
                if (!tick.HasNearTriangles(against)) {
                    continue;
                }
                activeCollisionGroupPair = against.groupPair;
                activeStaticTargetGroup = against.target;
                activeCorpusA = &car;
                if (DetectAgainstNearTriangles<true>(
                            *this, location, plan, *against.transforms,
                            against.target->staticTrees, tick, true, *pass)) {
                    continue;
                }
                detectOrdinarily(against);
                continue;
            }
            activeCollisionGroupPair = against.groupPair;
            if (against.firstOther != against.endOther &&
                !(pass != nullptr && placeIsBounded &&
                  pass->Prepare(location, *plan) &&
                  tick.OthersAreFar(tick.shapes))) {
                isSettled = false;
                isKnownAround = false;
                if (pass != nullptr) {
                    pass->contacts.Flush();
                }
                tick.MakeBoxes();
                for (std::size_t index = against.firstOther;
                     index < against.endOther; ++index) {
                    const OptimizedCpuCarTick::Other &other =
                            tick.Others()[index];
                    if (tick.LooksFor(other) &&
                        RootBoxesOverlap(car, *other.corpus)) {
                        DetectCollisionBetweenNearCorpuses(
                                *this, &car, other.corpus);
                    }
                }
            }
            activeStaticTargetGroup = against.target;
            if (against.transforms == nullptr) {
                continue;
            }
            activeCorpusA = &car;
            const bool isBounded =
                    against.arithmeticIsBounded && placeIsBounded;
            isKnownAround = isKnownAround && isBounded;
            if (pass != nullptr
                        ? DetectAgainstNearTriangles(
                                  *this, location, plan, *against.transforms,
                                  against.target->staticTrees, tick, isBounded,
                                  *pass)
                        : DetectShapesAgainstNearTriangles(
                                  *this, location, plan, *against.transforms,
                                  against.target->staticTrees, tick,
                                  isBounded, nullptr)) {
                continue;
            }
            detectOrdinarily(against);
        }
        if (!isWithin && isKnownAround && pass != nullptr &&
            pass->Prepare(location, *plan)) {
            tick.LearnSurroundings(pass->lanes);
        }
        if (pass != nullptr) {
            pass->contacts.MergeInto(collisionBuffer);
        }
    };
    if (hasBody) {
        BodyAndLeavesPass pass(*this, tick);
        detect(&pass);
    } else {
        DirectLaneStarPass pass(*this, tick.shapes, tick.shapesAreFilled);
        detect(isStar ? &pass : nullptr);
    }
    MergeQueuedSphereContacts(collisionBuffer);
    if (isAgain && isSettled) {
        tick.rest.Keep(*plan, collisionBuffer);
    }
}
#endif

bool OptimizedCpuCarTick::LookForBodies(
        const CHmsCorpus &car, const std::vector<const CHmsCorpus *> &bodies) {
    if (!IsFor(car)) {
        return false;
    }
    if (areBodiesKnown_ && bodies_ == bodies) {
        return bodiesHear_;
    }
    const auto isWanted = [&bodies](const CHmsCorpus *body) {
        return std::find(bodies.begin(), bodies.end(), body) != bodies.end();
    };
    bodies_ = bodies;
    areBodiesKnown_ = true;
    bodiesHear_ = false;
    bodyAgainsts_.clear();
    for (const Other &other : others_) {
        if (isWanted(other.corpus)) {
            return false;
        }
    }
    const u32 carGroup = car.Item()->CollisionGroupForCollisionResponse();
    for (std::size_t index = 0u; index < againsts_.size(); ++index) {
        const Against &against = againsts_[index];
        if (against.transforms == nullptr) {
            continue;
        }
        const CHmsItem::SHmsCollisionGroupPair &pair = *against.groupPair;
        const bool isHeard =
                !pair.solveImpulse &&
                pair.ContactHandlerEnabledForResponse(
                        CHmsItem::SHmsCollisionGroupPair::
                                OppositeContactSideForCollisionResponse(
                                        pair.ContactSideForCollisionResponse(
                                                carGroup)));
        const GmOctree<CHmsCollisionManagerSColOctreeCell> &trees =
                against.target->staticTrees;
        const u32 count = against.target->StaticTreeCount();
        bool hasSome = false;
        for (u32 tree = 0u; tree < count; ++tree) {
            const CHmsCollisionManagerSColOctreeCell &record = trees[tree];
            if (!record.ContainsSurface() ||
                !isWanted(record.SurfaceData().corpus)) {
                continue;
            }
            if (!isHeard ||
                record.SurfaceData()
                                .corpus
                                ->WantsAbsorbContactForCollisionResponse() ==
                        0) {
                return false;
            }
            hasSome = true;
        }
        if (hasSome) {
            bodyAgainsts_.push_back(index);
        }
    }
    bodiesHear_ = !bodyAgainsts_.empty();
    return bodiesHear_;
}

#if FV_DIRECT_LANE_PACKET
template <typename Pass>
OptimizedCpuCarTick::Meeting OptimizedCpuCarTick::MeetBodies(
        CHmsCollisionManagerSZone &zone,
        CHmsCorpus &car,
        const OptimizedCpuCarRest::Columns &rotation,
        const OptimizedCpuCarRest::Vector &position,
        Pass &pass) {
    pass.PlaceRoot(rotation, position, *shapesPlan_);
    if (!pass.Prepare(shapes.rootLocation, *shapesPlan_)) {
        return Meeting::Unknown;
    }
    // Adds the contacts with a group. False where the packets do not hold them.
    const auto collide = [&](const Against &against) {
        if (against.transforms == nullptr) {
            return true;
        }
        OptimizedCpuStaticSurfaceTransformGroup::NearContacts contacts;
        if (!against.arithmeticIsBounded ||
            !against.transforms->NearContactsFor(
                    pass.Searched(), shapes.lanes, &contacts)) {
            return false;
        }
        if (contacts.size == 0u ||
            (CollideWithNearTriangles<true>(
                     contacts, &car, against.groupPair, *shapesPlan_,
                     *against.transforms, against.target->staticTrees, *this,
                     pass) &&
             !zone.HasQueuedSphereContacts())) {
            return true;
        }
        for (SHmsSphereBufferContact *const buffer : shapes.owners.buffers) {
            buffer->Clear();
            buffer->queuedForMerge = false;
        }
        zone.sphereBufferContacts.clear();
        return false;
    };
    // Of what merging leaves of them. It takes the contacts of faces whatever
    // else there is, but those of edges only where no face is close, of any
    // group.
    const auto look = [&](bool areAll) {
        Meeting result = Meeting::None;
        OptimizedCpuPassContacts::List list;
        if (!shapes.contacts.ListInto(&list)) {
            return Meeting::Unknown;
        }
        for (std::size_t place = 0u; place < list.count; ++place) {
            const OptimizedCpuPassContacts::Entry entry = list.At(place);
            if (std::find(bodies_.begin(), bodies_.end(),
                          entry.packet->staticCorpus) == bodies_.end()) {
                continue;
            }
            if ((entry.packet->faces >> entry.pair & 1u) != 0u) {
                return Meeting::Sure;
            }
            result = areAll ? Meeting::Sure : Meeting::Unknown;
        }
        return result;
    };

    shapes.contacts.Forget();
    for (const std::size_t index : bodyAgainsts_) {
        if (!collide(againsts_[index])) {
            shapes.contacts.Forget();
            return Meeting::Unknown;
        }
    }
    Meeting meeting = look(false);
    shapes.contacts.Forget();
    if (meeting == Meeting::Unknown) {
        bool isWhole = true;
        for (const Against &against : againsts_) {
            isWhole = isWhole &&
                      (against.firstOther == against.endOther ||
                       OthersAreFar(shapes)) &&
                      collide(against);
        }
        if (isWhole) {
            meeting = look(true);
        }
        shapes.contacts.Forget();
    }
    return meeting;
}
#endif

OptimizedCpuCarTick::Meeting OptimizedCpuCarTick::MeetBodies(
        CHmsCollisionManagerSZone &zone,
        CHmsCorpus &car,
        const OptimizedCpuCarRest::Columns &rotation,
        const OptimizedCpuCarRest::Vector &position) {
#if FV_DIRECT_LANE_PACKET
    if (shapesPlan_ == nullptr || !OptimizedCpuEllipsoidMeshPacketAvailable() ||
        !OptimizedCpuIsBoundedBroadPhasePlace(rotation, position)) {
        return Meeting::Unknown;
    }
    if (DirectLaneStarPass::Takes(*shapesPlan_)) {
        DirectLaneStarPass pass(zone, shapes, shapesAreFilled);
        return MeetBodies(zone, car, rotation, position, pass);
    }
    if (BodyAndLeavesPass::Takes(*shapesPlan_)) {
        BodyAndLeavesPass pass(zone, *this);
        return MeetBodies(zone, car, rotation, position, pass);
    }
#else
    (void)zone;
    (void)car;
    (void)rotation;
    (void)position;
#endif
    return Meeting::Unknown;
}

void CHmsCollisionManager::SZone::
DetectCollisionsCorpusOptimizedCpuNativeBinary32Cached(
        CHmsCollisionBuffer &collisionBuffer,
        CHmsCorpus *corpus,
        const OptimizedCpuStaticSurfaceTransformCache &transforms) {
    OptimizedCpuCarTick &tick = transforms.CarTick();
#if FV_DIRECT_LANE_PACKET
    if (tick.IsFor(*corpus)) {
        DetectCollisionsOfCarOptimizedCpu(
                collisionBuffer, *corpus, tick);
        return;
    }
#endif
    DetectCollisionsOutsideOfPlan(collisionBuffer, corpus, transforms, tick);
}

// On its own, as its frame is large.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void CHmsCollisionManager::SZone::DetectCollisionsOutsideOfPlan(
        CHmsCollisionBuffer &collisionBuffer,
        CHmsCorpus *corpus,
        const OptimizedCpuStaticSurfaceTransformCache &transforms,
        OptimizedCpuCarTick &tick) {
#if FV_DIRECT_LANE_PACKET
    OptimizedCpuCarShapes shapesOfPass;
    bool shapesAreFilled = false;
    DirectLaneStarPass nearPass(*this, shapesOfPass, shapesAreFilled);
    LateShapesPass shapesPass;
#endif
    // Another body may meet the car.
    tick.MakeBoxes();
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
#if FV_DIRECT_LANE_PACKET
                nearPass.contacts.Flush();
#endif
                DetectCollisionBetweenNearCorpuses(*this, corpus, other);
            }
        }

        activeStaticTargetGroup = against->targetGroup;
        if (against->targetGroup->StaticTreeCount() > 1u) {
            activeCorpusA = corpus;
            const OptimizedCpuStaticSurfaceTransformGroup *groupTransforms =
                    transforms.GroupFor(*against->targetGroup);
            if (groupTransforms == nullptr) {
#if FV_DIRECT_LANE_PACKET
                nearPass.contacts.Flush();
#endif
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
                const bool isBounded =
                        groupTransforms->BroadPhaseArithmeticIsBoundedFor(
                                *corpus->CollisionTree(),
                                *corpus->LocationIso());
                if (isStar
                            ? DetectAgainstNearTriangles(
                                      *this,
                                      *corpus->LocationIso(),
                                      shapes,
                                      *groupTransforms,
                                      against->targetGroup->staticTrees,
                                      tick,
                                      isBounded,
                                      nearPass)
                            : DetectShapesAgainstNearTriangles(
                                      *this,
                                      *corpus->LocationIso(),
                                      shapes,
                                      *groupTransforms,
                                      against->targetGroup->staticTrees,
                                      tick,
                                      isBounded,
                                      &shapesPass)) {
                    continue;
                }
                nearPass.contacts.Flush();
#endif
                u32 nextTemporalSlotOrdinal = 0u;
                DetectCollisionBetweenTreeAndStaticCollisionTreeOptimizedCpuNativeBinary32Cached(
                        *corpus->LocationIso(),
                        *corpus->CollisionTree(),
                        nextTemporalSlotOrdinal,
                        *groupTransforms);
            }
        }
    }

#if FV_DIRECT_LANE_PACKET
    nearPass.contacts.MergeInto(collisionBuffer);
#endif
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
