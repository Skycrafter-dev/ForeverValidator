#include "simulation/backends/optimized_cpu/optimized_cpu_float_rules.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_near_triangles.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

#include "simulation/backends/optimized_cpu/optimized_cpu_near_scene.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_static_mesh_triangle_sidecar.h"

#if (defined(__i386__) || defined(__x86_64__)) && \
        (defined(__GNUC__) || defined(__clang__))
#define FV_NEAR_HAS_X86_PACKET 1
#include <immintrin.h>
#else
#define FV_NEAR_HAS_X86_PACKET 0
#endif

namespace {

// How far a rotation's columns may be from unit length and right angles.
constexpr float OptimizedCpuNearRotationTolerance = 1.0e-5f;

#if FV_NEAR_HAS_X86_PACKET

#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd.h"

// The only file with FMA: its rough tests fuse, by V8_fmadd_ps and its like. The
// places of the car's shapes are made here too, and those must be exact, so the
// compiler must not fuse by itself. The build sees to that with
// -ffp-contract=off; this only covers a call without it, not one with
// -ffp-contract=fast.
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

namespace near_avx2 {
#define FV_PACKET_FUSED
#define FV_PACKET_WIDENS_BYTES
#define FV_PACKET_INLINE inline __attribute__((always_inline, target("avx2,fma,bmi,bmi2,popcnt")))
#define FV_PACKET_LAMBDA __attribute__((always_inline, target("avx2,fma,bmi,bmi2,popcnt")))
#define FV_PACKET_TARGET FV_TICK_CALL __attribute__((hot, noinline, target("avx2,fma,bmi,bmi2,popcnt")))
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_avx.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_near_triangles_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_near_body_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_near_scene_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_undef.inc"
#undef FV_PACKET_INLINE
#undef FV_PACKET_LAMBDA
#undef FV_PACKET_TARGET
#undef FV_PACKET_FUSED
#undef FV_PACKET_WIDENS_BYTES
}  // namespace near_avx2

namespace near_avx512 {
#define FV_PACKET_FUSED
#define FV_PACKET_MASKS
#define FV_PACKET_WIDENS_BYTES
#define FV_PACKET_INLINE inline __attribute__((always_inline, target("avx2,fma,bmi,bmi2,popcnt,avx512vl,avx512dq")))
#define FV_PACKET_LAMBDA __attribute__((always_inline, target("avx2,fma,bmi,bmi2,popcnt,avx512vl,avx512dq")))
#define FV_PACKET_TARGET FV_TICK_CALL __attribute__((hot, noinline, target("avx2,fma,bmi,bmi2,popcnt,avx512vl,avx512dq")))
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_avx.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_near_triangles_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_near_body_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_near_scene_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_undef.inc"
#undef FV_PACKET_INLINE
#undef FV_PACKET_LAMBDA
#undef FV_PACKET_TARGET
#undef FV_PACKET_FUSED
#undef FV_PACKET_MASKS
#undef FV_PACKET_WIDENS_BYTES
}  // namespace near_avx512

namespace near_avx {
#define FV_PACKET_INLINE inline __attribute__((always_inline, target("avx")))
#define FV_PACKET_LAMBDA __attribute__((always_inline, target("avx")))
#define FV_PACKET_TARGET FV_TICK_CALL __attribute__((hot, noinline, target("avx")))
#define FV_PACKET_AVX_INTEGERS
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_avx.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_near_triangles_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_near_body_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_near_scene_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_undef.inc"
#undef FV_PACKET_AVX_INTEGERS
#undef FV_PACKET_INLINE
#undef FV_PACKET_LAMBDA
#undef FV_PACKET_TARGET
}  // namespace near_avx

namespace near_sse2 {
#define FV_PACKET_INLINE inline __attribute__((always_inline, target("sse2")))
#define FV_PACKET_LAMBDA __attribute__((always_inline, target("sse2")))
#define FV_PACKET_TARGET FV_TICK_CALL __attribute__((hot, noinline, target("sse2")))
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_sse2.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_near_triangles_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_near_body_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_near_scene_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_undef.inc"
#undef FV_PACKET_INLINE
#undef FV_PACKET_LAMBDA
#undef FV_PACKET_TARGET
}  // namespace near_sse2

#endif

#if FV_NEAR_HAS_X86_PACKET

// The search calls one of these for each instruction set.
template <typename Function>
Function *NearForSetInUse(Function *avx512,
                          Function *avx2,
                          Function *avx,
                          Function *sse2) noexcept {
    switch (OptimizedCpuPacketIsaInUse()) {
    case OptimizedCpuPacketIsa::Avx512:
        return avx512;
    case OptimizedCpuPacketIsa::Avx2:
        return avx2;
    case OptimizedCpuPacketIsa::Avx:
        return avx;
    case OptimizedCpuPacketIsa::Sse2:
    case OptimizedCpuPacketIsa::Scalar:
        break;
    }
    return sse2;
}
#define FV_NEAR_FOR_SET_IN_USE(function)                         \
    NearForSetInUse(near_avx512::function, near_avx2::function,  \
                    near_avx::function, near_sse2::function)
#endif

}  // namespace

std::size_t FindOptimizedCpuNearBoxes(
        const OptimizedCpuNearBoxTree &tree,
        const GmBoxAligned &query,
        const GmVec3 &needleHalfExtents,
        const void *targets,
        std::size_t targetSize,
        std::vector<u32> *numbers) {
#if FV_NEAR_HAS_X86_PACKET
    const std::size_t room = tree.MostInLevel() + 8u;
    if (numbers->size() < 2u * room) {
        MakeOptimizedCpuNearListLonger(numbers, 2u * room);
    }
    return FV_NEAR_FOR_SET_IN_USE(FindNearBoxes)(
            tree.Levels(), room, query, needleHalfExtents, targets, targetSize,
            numbers->data());
#else
    (void)tree;
    (void)query;
    (void)needleHalfExtents;
    (void)targets;
    (void)targetSize;
    (void)numbers;
    return 0u;
#endif
}

void WalkOptimizedCpuNearMeshes(
        const OptimizedCpuNearSceneMesh *meshes,
        const u32 *meshNumbers,
        std::size_t count,
        const GmVec3 &minimum,
        const GmVec3 &maximum,
        const GmBoxAligned &region,
        OptimizedCpuNearWalk *walks,
        std::vector<u32> *numbers) {
#if FV_NEAR_HAS_X86_PACKET
    FV_NEAR_FOR_SET_IN_USE(WalkNearMeshes)(
            meshes, meshNumbers, count, minimum, maximum, region, walks,
            numbers);
#else
    (void)meshes;
    (void)meshNumbers;
    (void)count;
    (void)minimum;
    (void)maximum;
    (void)region;
    (void)walks;
    (void)numbers;
#endif
}

void OptimizedCpuNearTriangleSet::Clear(void) noexcept {
    available_ = false;
    found_.size = 0u;
    ++revision_;
}

void OptimizedCpuNearTriangleSet::Reset(
        const GmVec3 &minimum, const GmVec3 &maximum) noexcept {
    ++revision_;
    minimum_ = minimum;
    maximum_ = maximum;
    available_ = true;
    found_.size = 0u;
    const float lowest[3u] = {minimum.x, minimum.y, minimum.z};
    const float highest[3u] = {maximum.x, maximum.y, maximum.z};
    for (std::size_t axis = 0u; axis < 3u; ++axis) {
        const float middle = (lowest[axis] + highest[axis]) * 0.5f;
        const float half =
                std::max(highest[axis] - middle, middle - lowest[axis]);
        found_.middle[axis] = middle;
        found_.steps[axis] =
                OptimizedCpuNearFaces::FarthestStep / std::max(half, 0.01f);
    }
}

bool OptimizedCpuNearTriangleSet::Covers(
        const GmVec3 &minimum, const GmVec3 &maximum) const noexcept {
    return available_ &&
           minimum.x >= minimum_.x && maximum.x <= maximum_.x &&
           minimum.y >= minimum_.y && maximum.y <= maximum_.y &&
           minimum.z >= minimum_.z && maximum.z <= maximum_.z;
}

void OptimizedCpuNearTriangleSet::MakeRoomFor(std::size_t count) {
    // Eight more for what is written at once; the search looks at 64 at once.
    const std::size_t needed = found_.size + count + 8u;
    if (needed <= found_.room) {
        return;
    }
    const std::size_t room =
            (std::max(needed, 2u * found_.room) + 63u) / 64u * 64u;
    std::vector<OptimizedCpuNearFaces::SixtyFourEnds> scan(room / 64u * 6u);
    for (std::size_t row = 0u; row < 6u && found_.size != 0u; ++row) {
        std::copy_n(found_.ScanEnds(row), found_.size,
                    scan.data()->data() + room * row);
    }
    found_.faces.resize(room);
    found_.scan = std::move(scan);
    found_.room = room;
}

void OptimizedCpuNearTriangleSet::Close(void) noexcept {
    // Nothing meets the places after the last, as far as the search looks.
    std::fill(found_.ScanEnds(0u) + found_.size,
              found_.ScanEnds(0u) + (found_.size + 31u) / 32u * 32u,
              static_cast<std::int8_t>(OptimizedCpuNearFaces::EmptyEnds >> 24));
}

void OptimizedCpuNearTriangleSet::AddRecord(
        const GmBoxAligned &bounds, const GmVec3 &room, u32 recordIndex) {
    MakeRoomFor(1u);
    OptimizedCpuNearFace &face = found_.faces[found_.size];
    // It has no plane and no edges: every lane that meets the box may touch it.
    face = {};
    face.recordIndex = recordIndex;
    face.cellIndex = OptimizedCpuNearFace::WholeRecord;
    face.behind = OptimizedCpuNearFaces::BehindEverything;
    const float centers[3u] = {
        bounds.center.x, bounds.center.y, bounds.center.z};
    const float halves[3u] = {bounds.halfExtents.x + room.x,
                              bounds.halfExtents.y + room.y,
                              bounds.halfExtents.z + room.z};
    for (std::size_t axis = 0u; axis < 3u; ++axis) {
        // Outward by more than the roundings of both sides.
        const auto end = [&](float distance) {
            const float steps = distance * found_.steps[axis];
            return static_cast<std::int32_t>(
                    steps > -32000.0f ? std::min(steps, 32700.0f)
                                      : -32000.0f) - 3;
        };
        const float middle = found_.middle[axis];
        const std::int32_t lower = end((centers[axis] - halves[axis]) - middle);
        const std::int32_t upper = end(middle - (centers[axis] + halves[axis]));
        face.ends[axis] = static_cast<std::int32_t>(
                (static_cast<std::uint32_t>(lower) & 0xffffu) |
                (static_cast<std::uint32_t>(upper) << 16u));
        found_.ScanEnds(axis)[found_.size] =
                static_cast<std::int8_t>(lower >> 8);
        found_.ScanEnds(axis + 3u)[found_.size] =
                static_cast<std::int8_t>(upper >> 8);
    }
    ++found_.size;
    Close();
}

bool PrepareOptimizedCpuNearLanes(
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        OptimizedCpuNearLanes *lanes) noexcept {
#if FV_NEAR_HAS_X86_PACKET
    return FV_NEAR_FOR_SET_IN_USE(PrepareNearLanes)(prepared, lanes);
#else
    (void)prepared;
    (void)lanes;
    return false;
#endif
}

bool PlaceOptimizedCpuNearStar(
        OptimizedCpuNearStar *star,
        OptimizedCpuPreparedEllipsoidMeshPacket *prepared,
        OptimizedCpuNearLanes *lanes) noexcept {
    return PlaceOptimizedCpuNearStar(
            star, {star->root[0u], star->root[3u], nullptr}, prepared, lanes);
}

bool PlaceOptimizedCpuNearStar(
        OptimizedCpuNearStar *star,
        const OptimizedCpuNearStarPlace &place,
        OptimizedCpuPreparedEllipsoidMeshPacket *prepared,
        OptimizedCpuNearLanes *lanes) noexcept {
#if FV_NEAR_HAS_X86_PACKET
    return FV_NEAR_FOR_SET_IN_USE(PlaceNearStar)(star, place, prepared, lanes);
#else
    (void)star;
    (void)place;
    (void)prepared;
    (void)lanes;
    return false;
#endif
}

bool PlaceOptimizedCpuNearBody(
        OptimizedCpuNearBody *body,
        const OptimizedCpuNearStarPlace &place,
        OptimizedCpuPreparedEllipsoidMeshPacket *prepared,
        OptimizedCpuNearLanes *lanes) noexcept {
#if FV_NEAR_HAS_X86_PACKET
    return FV_NEAR_FOR_SET_IN_USE(PlaceNearBody)(body, place, prepared, lanes);
#else
    (void)body;
    (void)place;
    (void)prepared;
    (void)lanes;
    return false;
#endif
}

std::size_t FindOptimizedCpuNearContacts(
        const OptimizedCpuNearTriangleSet &set,
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        const OptimizedCpuNearLanes &lanes,
        OptimizedCpuPacketTriangle *contacts) noexcept {
#if FV_NEAR_HAS_X86_PACKET
    return FV_NEAR_FOR_SET_IN_USE(FindNearContacts)(
            set.Faces(), prepared, lanes, contacts);
#else
    (void)set;
    (void)prepared;
    (void)lanes;
    (void)contacts;
    return 0u;
#endif
}

OptimizedCpuNearMargins OptimizedCpuNearMarginsFor(
        const GmIso4 &meshIso,
        const GmVec3 &minimum,
        const GmVec3 &maximum) noexcept {
    const float skew = OptimizedCpuRotationSkew(meshIso.rotation);
    if (!(skew < OptimizedCpuNearRotationTolerance)) {
        return {};
    }
    return OptimizedCpuNearMarginsOf(meshIso, skew, minimum, maximum);
}

OptimizedCpuNearMargins OptimizedCpuNearMarginsOf(
        const GmIso4 &meshIso,
        float skew,
        const GmVec3 &minimum,
        const GmVec3 &maximum) noexcept {
    OptimizedCpuNearMargins margins;
    const auto farther = [](float first, float second) {
        return std::max(std::fabs(first), std::fabs(second));
    };
    const GmVec3 &origin = meshIso.translation;
    const float extent =
            std::max({farther(minimum.x, maximum.x),
                      farther(minimum.y, maximum.y),
                      farther(minimum.z, maximum.z)}) +
            std::max({std::fabs(origin.x), std::fabs(origin.y),
                      std::fabs(origin.z)});
    margins.reach = farther(minimum.x - origin.x, maximum.x - origin.x) +
            farther(minimum.y - origin.y, maximum.y - origin.y) +
            farther(minimum.z - origin.z, maximum.z - origin.z);
    // A few roundings of the coordinates, stretched by the ellipsoid's shape
    // at worst.
    constexpr float Roundings = 16.0f;
    margins.point = Roundings * std::numeric_limits<float>::epsilon();
    margins.mesh = 0.0005f + extent * margins.point +
            8.0f * skew * margins.reach;
    return margins;
}

void OptimizedCpuNearTriangleSet::AddTriangles(
        u32 recordIndex,
        const GmIso4 &meshIso,
        const OptimizedCpuStaticMeshNearTriangle *triangles,
        const u32 *numbers,
        std::size_t count,
        const OptimizedCpuNearMargins &margins) {
#if FV_NEAR_HAS_X86_PACKET
    MakeRoomFor(count);
    FV_NEAR_FOR_SET_IN_USE(AddNearTriangles)(
            meshIso, triangles, numbers, count, recordIndex, margins, &found_);
    Close();
#else
    (void)recordIndex;
    (void)meshIso;
    (void)triangles;
    (void)numbers;
    (void)count;
    (void)margins;
#endif
}

#undef FV_NEAR_FOR_SET_IN_USE
#undef FV_NEAR_HAS_X86_PACKET
