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

namespace near_avx512 {
#define FV_PACKET_INLINE inline __attribute__((always_inline, target("avx2,avx512vl,avx512dq")))
#define FV_PACKET_TARGET __attribute__((hot, noinline, target("avx2,avx512vl,avx512dq")))
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_avx.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_near_triangles_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_undef.inc"
#undef FV_PACKET_INLINE
#undef FV_PACKET_TARGET
}  // namespace near_avx512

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
    case OptimizedCpuPacketIsa::Avx512:
        return near_avx512::PrepareNearLanes(prepared, lanes);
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
    case OptimizedCpuPacketIsa::Avx512:
        return near_avx512::FindNearContacts(set, prepared, lanes, triangleIndices, contacts);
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
    constexpr float Roundings = 16.0f;
    margins.point = Roundings * std::numeric_limits<float>::epsilon();
    margins.mesh = 0.0005f + extent * margins.point +
            8.0f * skew * margins.reach;
    return margins;
}

OptimizedCpuNearTriangle MakeOptimizedCpuNearRecord(
        const GmBoxAligned &bounds,
        const GmVec3 &room,
        u32 recordIndex) noexcept {
    OptimizedCpuNearTriangle result;
    result.minimum = {
        bounds.center.x - bounds.halfExtents.x - room.x,
        bounds.center.y - bounds.halfExtents.y - room.y,
        bounds.center.z - bounds.halfExtents.z - room.z,
    };
    result.maximum = {
        bounds.center.x + bounds.halfExtents.x + room.x,
        bounds.center.y + bounds.halfExtents.y + room.y,
        bounds.center.z + bounds.halfExtents.z + room.z,
    };
    // It has no plane: every lane that meets the box may touch it.
    result.margin = 1.0e6f;
    result.recordIndex = recordIndex;
    result.cellIndex = OptimizedCpuNearTriangle::WholeRecord;
    return result;
}

void OptimizedCpuNearTriangleSet::AddMesh(
        u32 recordIndex,
        const OptimizedCpuCertifiedStaticMeshPacket &mesh,
        const OptimizedCpuNearMargins &margins,
        const GmBoxAligned &query,
        const GmVec3 &needleQueryHalf) {
#if FV_NEAR_HAS_X86_PACKET
    const auto loaded = [](const GmVec3 &value) {
        return _mm_setr_ps(value.x, value.y, value.z, 0.0f);
    };
    const __m128 sign = _mm_set1_ps(-0.0f);
    const __m128 regionMinimum = loaded(minimum_);
    const __m128 regionMaximum = loaded(maximum_);
    const __m128 axisX = loaded(mesh.meshIso.rotation.basisX);
    const __m128 axisY = loaded(mesh.meshIso.rotation.basisY);
    const __m128 axisZ = loaded(mesh.meshIso.rotation.basisZ);
    const __m128 origin = loaded(mesh.meshIso.translation);
    const auto rotated = [&](const GmVec3 &value) {
        return _mm_add_ps(
                _mm_add_ps(_mm_mul_ps(_mm_set1_ps(value.x), axisX),
                           _mm_mul_ps(_mm_set1_ps(value.y), axisY)),
                _mm_mul_ps(_mm_set1_ps(value.z), axisZ));
    };
    const auto sum = [](__m128 value) {
        const __m128 two = _mm_add_ss(
                value, _mm_shuffle_ps(value, value, _MM_SHUFFLE(1, 1, 1, 1)));
        return _mm_cvtss_f32(_mm_add_ss(two, _mm_movehl_ps(value, value)));
    };
    const auto stored = [](__m128 value) {
        alignas(16) float values[4u];
        _mm_store_ps(values, value);
        return GmVec3{values[0u], values[1u], values[2u]};
    };

    const auto addTriangle = [&](u32 cellIndex, u32 triangleIndex) {
        const std::array<GmVec3, 3u> &vertices =
                mesh.triangles->TriangleAt(triangleIndex).vertices;
        const OptimizedCpuStaticMeshTrianglePlane &plane =
                mesh.triangles->PlaneAt(triangleIndex);
        const __m128 first = _mm_add_ps(rotated(vertices[0u]), origin);
        const __m128 second = _mm_add_ps(rotated(vertices[1u]), origin);
        const __m128 third = _mm_add_ps(rotated(vertices[2u]), origin);
        const __m128 lowest = _mm_min_ps(_mm_min_ps(first, second), third);
        const __m128 highest = _mm_max_ps(_mm_max_ps(first, second), third);
        const float pointMargin = margins.point *
                (margins.reach + sum(_mm_sub_ps(highest, lowest)));
        const float tilt = pointMargin * plane.slack;
        const float margin = margins.mesh + tilt;
        // Tilted by that much, it may be touched from anywhere.
        constexpr float LargestTilt = 8.0f;
        const __m128 boxMargin = _mm_set1_ps(
                tilt < LargestTilt ? margin
                                   : std::numeric_limits<float>::infinity());
        const __m128 minimum = _mm_sub_ps(lowest, boxMargin);
        const __m128 maximum = _mm_add_ps(highest, boxMargin);
        if ((_mm_movemask_ps(_mm_and_ps(
                     _mm_cmple_ps(minimum, regionMaximum),
                     _mm_cmple_ps(regionMinimum, maximum))) & 0x7) != 0x7) {
            return;
        }
        const __m128 normal = rotated(plane.normal);
        OptimizedCpuNearTriangle triangle;
        triangle.minimum = stored(minimum);
        triangle.maximum = stored(maximum);
        triangle.normal = stored(normal);
        triangle.distance = sum(_mm_mul_ps(normal, first));
        triangle.margin = margin;
        triangle.recordIndex = recordIndex;
        triangle.cellIndex = cellIndex;
        Add(triangle);
    };
    // The triangles are seldom in the cache yet: a few cells ahead of their
    // turn, all of them are on their way.
    struct WaitingTriangle {
        u32 cellIndex;
        u32 triangleIndex;
    };
    std::array<WaitingTriangle, 32u> waiting;
    std::size_t waitingCount = 0u;
    // Depth first, so the triangles come in the order of their cells. Each
    // step down leaves at most one group behind.
    using Group = OptimizedCpuStaticMeshSiblingGroup;
    struct OpenGroup {
        const Group *group;
        std::uint32_t lanes;
    };
    std::array<OpenGroup,
               OptimizedCpuPreparedEllipsoidMeshPacket::TraversalCapacity + 1u>
            open;
    std::size_t openCount = 0u;
    const Group *const groups = mesh.hierarchy.siblingGroups;
    const __m128 queryCenters[3u] = {
        _mm_set1_ps(query.center.x),
        _mm_set1_ps(query.center.y),
        _mm_set1_ps(query.center.z),
    };
    struct Halves {
        __m128 axes[3u];
    };
    const auto everyAxis = [](const GmVec3 &half) {
        return Halves{{_mm_set1_ps(half.x),
                       _mm_set1_ps(half.y),
                       _mm_set1_ps(half.z)}};
    };
    const Halves queryHalves = everyAxis(query.halfExtents);
    const Halves needleHalves = everyAxis(needleQueryHalf);
    const auto lanesMeeting = [&](const Group &group,
                                  const Halves &halves,
                                  std::size_t first) {
        __m128 meets = _mm_castsi128_ps(_mm_set1_epi32(-1));
        for (std::size_t axis = 0u; axis < 3u; ++axis) {
            const __m128 distance = _mm_andnot_ps(
                    sign,
                    _mm_sub_ps(_mm_load_ps(group.centers[axis].data() + first),
                               queryCenters[axis]));
            const __m128 reach = _mm_add_ps(
                    _mm_load_ps(group.halfExtents[axis].data() + first),
                    halves.axes[axis]);
            meets = _mm_and_ps(meets, _mm_cmpnlt_ps(reach, distance));
        }
        return static_cast<std::uint32_t>(_mm_movemask_ps(meets));
    };
    const auto opened = [&](const Group *group) {
        std::uint32_t lanes = lanesMeeting(*group, queryHalves, 0u) |
                lanesMeeting(*group, queryHalves, 4u) << 4u;
        if (group->needleLanes != 0u) {
            lanes |= (lanesMeeting(*group, needleHalves, 0u) |
                      lanesMeeting(*group, needleHalves, 4u) << 4u) &
                    group->needleLanes;
        }
        return OpenGroup{group, lanes};
    };
    OpenGroup current = opened(groups);
    for (;;) {
        if (current.lanes == 0u) {
            if (openCount == 0u) {
                break;
            }
            current = open[--openCount];
            continue;
        }
        const std::size_t lane =
                static_cast<std::size_t>(__builtin_ctz(current.lanes));
        current.lanes &= current.lanes - 1u;
        const u32 triangleIndex = current.group->triangleIndices[lane];
        const u32 index = current.group->indices[lane];
        if (triangleIndex == Group::Inner) {
            if (current.lanes != 0u) {
                open[openCount++] = current;
            }
            current = opened(groups + index);
            continue;
        }
        _mm_prefetch(
                reinterpret_cast<const char *>(
                        &mesh.triangles->TriangleAt(triangleIndex)),
                _MM_HINT_T0);
        _mm_prefetch(
                reinterpret_cast<const char *>(
                        &mesh.triangles->PlaneAt(triangleIndex)),
                _MM_HINT_T0);
        waiting[waitingCount++] = {index, triangleIndex};
        if (waitingCount == waiting.size()) {
            for (const WaitingTriangle &next : waiting) {
                addTriangle(next.cellIndex, next.triangleIndex);
            }
            waitingCount = 0u;
        }
    }
    for (std::size_t index = 0u; index < waitingCount; ++index) {
        addTriangle(waiting[index].cellIndex, waiting[index].triangleIndex);
    }
#else
    (void)recordIndex;
    (void)mesh;
    (void)margins;
    (void)query;
    (void)needleQueryHalf;
#endif
}

#undef FV_NEAR_HAS_X86_PACKET
