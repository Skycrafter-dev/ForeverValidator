#include "simulation/backends/optimized_cpu/optimized_cpu_near_triangles.h"

#include <algorithm>
#include <cmath>
#include <limits>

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

namespace near_avx2 {
#define FV_PACKET_INLINE inline __attribute__((always_inline, target("avx2")))
#define FV_PACKET_TARGET __attribute__((hot, noinline, target("avx2")))
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_avx.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_near_triangles_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_undef.inc"
#undef FV_PACKET_INLINE
#undef FV_PACKET_TARGET
}  // namespace near_avx2

namespace near_avx {
#define FV_PACKET_INLINE inline __attribute__((always_inline, target("avx")))
#define FV_PACKET_TARGET __attribute__((hot, noinline, target("avx")))
#define FV_PACKET_AVX_INTEGERS
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_avx.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_near_triangles_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_undef.inc"
#undef FV_PACKET_AVX_INTEGERS
#undef FV_PACKET_INLINE
#undef FV_PACKET_TARGET
}  // namespace near_avx

namespace near_sse2 {
#define FV_PACKET_INLINE inline __attribute__((always_inline, target("sse2")))
#define FV_PACKET_TARGET __attribute__((hot, noinline, target("sse2")))
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_sse2.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_near_triangles_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_undef.inc"
#undef FV_PACKET_INLINE
#undef FV_PACKET_TARGET
}  // namespace near_sse2

#endif

}  // namespace

void OptimizedCpuNearTriangleSet::Clear(void) noexcept {
    available_ = false;
    triangles_.clear();
    boxes_.clear();
}

void OptimizedCpuNearTriangleSet::Reset(
        const GmVec3 &minimum, const GmVec3 &maximum) noexcept {
    triangles_.clear();
    boxes_.clear();
    minimum_ = minimum;
    maximum_ = maximum;
    available_ = true;
}

bool OptimizedCpuNearTriangleSet::Meets(
        const OptimizedCpuNearTriangle &triangle) const noexcept {
    return triangle.minimum.x <= maximum_.x && minimum_.x <= triangle.maximum.x &&
           triangle.minimum.y <= maximum_.y && minimum_.y <= triangle.maximum.y &&
           triangle.minimum.z <= maximum_.z && minimum_.z <= triangle.maximum.z;
}

bool OptimizedCpuNearTriangleSet::Covers(
        const GmVec3 &minimum, const GmVec3 &maximum) const noexcept {
    return available_ &&
           minimum.x >= minimum_.x && maximum.x <= maximum_.x &&
           minimum.y >= minimum_.y && maximum.y <= maximum_.y &&
           minimum.z >= minimum_.z && maximum.z <= maximum_.z;
}

void OptimizedCpuNearTriangleSet::Add(
        const OptimizedCpuNearTriangle &triangle) {
    const std::size_t lane = triangles_.size() % 8u;
    if (lane == 0u) {
        // Nothing meets the boxes of the lanes left over.
        constexpr float Infinity = std::numeric_limits<float>::infinity();
        OptimizedCpuNearBoxes8 boxes;
        for (auto *values : {&boxes.minimumX, &boxes.minimumY, &boxes.minimumZ}) {
            values->fill(Infinity);
        }
        for (auto *values : {&boxes.maximumX, &boxes.maximumY, &boxes.maximumZ}) {
            values->fill(-Infinity);
        }
        boxes_.push_back(boxes);
    }
    triangles_.push_back(triangle);
    OptimizedCpuNearBoxes8 &boxes = boxes_.back();
    boxes.minimumX[lane] = triangle.minimum.x;
    boxes.minimumY[lane] = triangle.minimum.y;
    boxes.minimumZ[lane] = triangle.minimum.z;
    boxes.maximumX[lane] = triangle.maximum.x;
    boxes.maximumY[lane] = triangle.maximum.y;
    boxes.maximumZ[lane] = triangle.maximum.z;
}

bool PrepareOptimizedCpuNearLanes(
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        OptimizedCpuNearLanes *lanes) noexcept {
#if FV_NEAR_HAS_X86_PACKET
    switch (OptimizedCpuPacketIsaInUse()) {
    case OptimizedCpuPacketIsa::Avx2:
        return near_avx2::PrepareNearLanes(prepared, lanes);
    case OptimizedCpuPacketIsa::Avx:
        return near_avx::PrepareNearLanes(prepared, lanes);
    case OptimizedCpuPacketIsa::Sse2:
    case OptimizedCpuPacketIsa::Scalar:
        break;
    }
    return near_sse2::PrepareNearLanes(prepared, lanes);
#else
    (void)prepared;
    (void)lanes;
    return false;
#endif
}

std::size_t FindOptimizedCpuNearContacts(
        const OptimizedCpuNearTriangleSet &set,
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        const OptimizedCpuNearLanes &lanes,
        u32 *triangleIndices,
        OptimizedCpuPacketTriangle *contacts) noexcept {
#if FV_NEAR_HAS_X86_PACKET
    switch (OptimizedCpuPacketIsaInUse()) {
    case OptimizedCpuPacketIsa::Avx2:
        return near_avx2::FindNearContacts(set, prepared, lanes, triangleIndices, contacts);
    case OptimizedCpuPacketIsa::Avx:
        return near_avx::FindNearContacts(set, prepared, lanes, triangleIndices, contacts);
    case OptimizedCpuPacketIsa::Sse2:
    case OptimizedCpuPacketIsa::Scalar:
        break;
    }
    return near_sse2::FindNearContacts(set, prepared, lanes, triangleIndices, contacts);
#else
    (void)set;
    (void)prepared;
    (void)lanes;
    (void)triangleIndices;
    (void)contacts;
    return 0u;
#endif
}

OptimizedCpuNearMargins OptimizedCpuNearMarginsFor(
        const GmIso4 &meshIso,
        const GmVec3 &minimum,
        const GmVec3 &maximum) noexcept {
    const float skew = OptimizedCpuRotationSkew(meshIso.rotation);
    OptimizedCpuNearMargins margins;
    if (!(skew < OptimizedCpuNearRotationTolerance)) {
        return margins;
    }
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
    constexpr float Roundings = 32.0f;
    margins.point = Roundings * std::numeric_limits<float>::epsilon();
    margins.mesh = 0.0005f + extent * margins.point +
            8.0f * skew * margins.reach;
    return margins;
}

OptimizedCpuNearTriangle MakeOptimizedCpuNearTriangle(
        const OptimizedCpuStaticMeshTriangleData &triangle,
        const OptimizedCpuStaticMeshTrianglePlane &plane,
        const GmIso4 &meshIso,
        const OptimizedCpuNearMargins &margins) noexcept {
    const GmMat3 &rotation = meshIso.rotation;
    const auto rotated = [&](const GmVec3 &value) {
        return GmVec3{
            value.x * rotation.basisX.x + value.y * rotation.basisY.x +
                    value.z * rotation.basisZ.x,
            value.x * rotation.basisX.y + value.y * rotation.basisY.y +
                    value.z * rotation.basisZ.y,
            value.x * rotation.basisX.z + value.y * rotation.basisY.z +
                    value.z * rotation.basisZ.z,
        };
    };
    const GmVec3 first = rotated(triangle.vertices[0u]);
    const GmVec3 second = rotated(triangle.vertices[1u]);
    const GmVec3 third = rotated(triangle.vertices[2u]);
    const GmVec3 &origin = meshIso.translation;
    const GmVec3 minimum = {
        std::min({first.x, second.x, third.x}),
        std::min({first.y, second.y, third.y}),
        std::min({first.z, second.z, third.z}),
    };
    const GmVec3 maximum = {
        std::max({first.x, second.x, third.x}),
        std::max({first.y, second.y, third.y}),
        std::max({first.z, second.z, third.z}),
    };
    const float size = (maximum.x - minimum.x) + (maximum.y - minimum.y) +
            (maximum.z - minimum.z);
    const float pointMargin = margins.point * (margins.reach + size);
    const float boxMargin = margins.mesh + pointMargin * plane.edgeSlack;
    OptimizedCpuNearTriangle result;
    result.margin = margins.mesh + pointMargin * plane.slack;
    result.minimum = {
        minimum.x + origin.x - boxMargin,
        minimum.y + origin.y - boxMargin,
        minimum.z + origin.z - boxMargin,
    };
    result.maximum = {
        maximum.x + origin.x + boxMargin,
        maximum.y + origin.y + boxMargin,
        maximum.z + origin.z + boxMargin,
    };
    result.normal = rotated(plane.normal);
    result.distance = result.normal.x * (first.x + origin.x) +
            result.normal.y * (first.y + origin.y) +
            result.normal.z * (first.z + origin.z);
    return result;
}

OptimizedCpuNearTriangle MakeOptimizedCpuNearRecord(
        const GmBoxAligned &bounds, u32 recordIndex) noexcept {
    constexpr float Margin = 0.01f;
    OptimizedCpuNearTriangle result;
    result.minimum = {
        bounds.center.x - bounds.halfExtents.x - Margin,
        bounds.center.y - bounds.halfExtents.y - Margin,
        bounds.center.z - bounds.halfExtents.z - Margin,
    };
    result.maximum = {
        bounds.center.x + bounds.halfExtents.x + Margin,
        bounds.center.y + bounds.halfExtents.y + Margin,
        bounds.center.z + bounds.halfExtents.z + Margin,
    };
    // It has no plane: every lane that meets the box may touch it.
    result.margin = 1.0e6f;
    result.recordIndex = recordIndex;
    result.cellIndex = OptimizedCpuNearTriangle::WholeRecord;
    return result;
}

#undef FV_NEAR_HAS_X86_PACKET
