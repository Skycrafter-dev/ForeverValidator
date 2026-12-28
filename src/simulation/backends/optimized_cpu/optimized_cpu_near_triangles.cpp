#include "simulation/backends/optimized_cpu/optimized_cpu_near_triangles.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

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

#if FV_NEAR_HAS_X86_PACKET

void PlaceMeshTriangles(
        const GmIso4 &meshIso,
        const OptimizedCpuStaticMeshNearTriangle *triangles,
        const u32 *numbers,
        std::size_t count,
        u32 recordIndex,
        const OptimizedCpuNearMargins &margins,
        const GmVec3 &regionMinimum,
        const GmVec3 &regionMaximum,
        OptimizedCpuNearTriangleSet::Addition *addition) noexcept {
    const auto place = [&] {
        switch (OptimizedCpuPacketIsaInUse()) {
        case OptimizedCpuPacketIsa::Avx512:
            return near_avx512::PlaceMeshTriangles;
        case OptimizedCpuPacketIsa::Avx2:
            return near_avx2::PlaceMeshTriangles;
        case OptimizedCpuPacketIsa::Avx:
            return near_avx::PlaceMeshTriangles;
        case OptimizedCpuPacketIsa::Sse2:
        case OptimizedCpuPacketIsa::Scalar:
            break;
        }
        return near_sse2::PlaceMeshTriangles;
    }();
    place(meshIso, triangles, numbers, count, recordIndex, margins,
          regionMinimum, regionMaximum, addition);
}
#endif

}  // namespace

std::size_t FindOptimizedCpuNearBoxes(
        const OptimizedCpuNearBoxTree &tree,
        const GmBoxAligned &query,
        const GmVec3 &needleHalfExtents,
        const OptimizedCpuNearBoxTargets &targets,
        std::vector<u32> *numbers) {
#if FV_NEAR_HAS_X86_PACKET
    const std::size_t room = 2u * (tree.MostInLevel() + 8u);
    if (numbers->size() < room) {
        numbers->resize(room);
    }
    u32 *const place = numbers->data();
    switch (OptimizedCpuPacketIsaInUse()) {
    case OptimizedCpuPacketIsa::Avx512:
        return near_avx512::FindNearBoxes(
                tree, query, needleHalfExtents, targets, place);
    case OptimizedCpuPacketIsa::Avx2:
        return near_avx2::FindNearBoxes(
                tree, query, needleHalfExtents, targets, place);
    case OptimizedCpuPacketIsa::Avx:
        return near_avx::FindNearBoxes(
                tree, query, needleHalfExtents, targets, place);
    case OptimizedCpuPacketIsa::Sse2:
    case OptimizedCpuPacketIsa::Scalar:
        break;
    }
    return near_sse2::FindNearBoxes(
            tree, query, needleHalfExtents, targets, place);
#else
    (void)tree;
    (void)query;
    (void)needleHalfExtents;
    (void)targets;
    (void)numbers;
    return 0u;
#endif
}

void OptimizedCpuNearTriangleSet::Clear(void) noexcept {
    available_ = false;
    size_ = 0u;
    meshes_.clear();
}

void OptimizedCpuNearTriangleSet::Reset(
        const GmVec3 &minimum, const GmVec3 &maximum) noexcept {
    size_ = 0u;
    meshes_.clear();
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

OptimizedCpuNearTriangle OptimizedCpuNearTriangleSet::At(
        std::size_t index) const noexcept {
    const auto vector = [&](Row x, Row y, Row z) {
        return GmVec3{Values(x)[index], Values(y)[index], Values(z)[index]};
    };
    OptimizedCpuNearTriangle result;
    result.minimum = vector(MinimumX, MinimumY, MinimumZ);
    result.maximum = vector(MaximumX, MaximumY, MaximumZ);
    result.normal = vector(NormalX, NormalY, NormalZ);
    result.distance = Values(Distance)[index];
    result.margin = Values(Margin)[index];
    result.recordIndex = recordIndices_[index];
    result.cellIndex = cellIndices_[index];
    return result;
}

void OptimizedCpuNearTriangleSet::MakeRoomFor(std::size_t count) {
    // Eight more for what is written at once, and eight that nothing meets.
    const std::size_t needed = size_ + count + 16u;
    if (needed <= room_) {
        return;
    }
    const std::size_t room = (std::max(needed, 2u * room_) + 7u) / 8u * 8u;
    std::vector<EightValues> values(room / 8u * RowCount);
    for (std::size_t row = 0u; row < RowCount; ++row) {
        std::copy_n(ValuesOf(values_, room_, row), size_,
                    reinterpret_cast<float *>(values.data()) + room * row);
    }
    recordIndices_.resize(room);
    cellIndices_.resize(room);
    numbers_.resize(room);
    edgesAreMade_.resize(room);
    edges_.resize(room);
    values_ = std::move(values);
    room_ = room;
}

void OptimizedCpuNearTriangleSet::Close(void) noexcept {
    std::fill_n(PlaceIn(MinimumX), 8u, std::numeric_limits<float>::infinity());
}

void OptimizedCpuNearTriangleSet::MakeEdges(std::size_t index) noexcept {
    const u32 recordIndex = recordIndices_[index];
    const AddedMesh *mesh = &meshes_.back();
    while (mesh->recordIndex != recordIndex) {
        --mesh;
    }
    const GmMat3 &rotation = mesh->iso.rotation;
    const GmVec3 &origin = mesh->iso.translation;
    const auto squaredLength = [](const GmVec3 &value) {
        return value.x * value.x + value.y * value.y + value.z * value.z;
    };
    std::array<GmVec3, 3u> points;
    for (std::size_t point = 0u; point < 3u; ++point) {
        const GmVec3 &source =
                mesh->triangles[numbers_[index]].vertices[point];
        const auto along = [&](float GmVec3::*axis) {
            return rotation.basisX.*axis * source.x +
                   rotation.basisY.*axis * source.y +
                   rotation.basisZ.*axis * source.z;
        };
        points[point] = {
            along(&GmVec3::x), along(&GmVec3::y), along(&GmVec3::z)};
    }
    const GmVec3 normal = {Values(NormalX)[index],
                           Values(NormalY)[index],
                           Values(NormalZ)[index]};
    OptimizedCpuNearEdges &edges = edges_[index];
    for (std::size_t edge = 0u; edge < 3u; ++edge) {
        const GmVec3 &start = points[edge];
        const GmVec3 &end = points[edge == 2u ? 0u : edge + 1u];
        const GmVec3 along = {end.x - start.x, end.y - start.y, end.z - start.z};
        const GmVec3 across = {
            along.y * normal.z - along.z * normal.y,
            along.z * normal.x - along.x * normal.z,
            along.x * normal.y - along.y * normal.x,
        };
        // Of a tiny edge, or one that is not in the plane, it says nothing.
        constexpr float MinimumLength = 1.0e-6f;
        constexpr float MinimumShare = 0.01f;
        const float length = std::sqrt(squaredLength(across));
        const bool isKnown = MinimumLength < length &&
                MinimumShare * std::sqrt(squaredLength(along)) < length;
        const float scale = isKnown ? 1.0f / length : 0.0f;
        const GmVec3 outward = {
            across.x * scale, across.y * scale, across.z * scale};
        edges.normals[edge] = outward;
        // The whole triangle is behind it even if rounding turned a short edge.
        const auto reachOf = [&](const GmVec3 &point) {
            return outward.x * (point.x + origin.x) +
                   outward.y * (point.y + origin.y) +
                   outward.z * (point.z + origin.z);
        };
        edges.distances[edge] = std::max(
                {reachOf(points[0u]), reachOf(points[1u]), reachOf(points[2u])});
    }
    edgesAreMade_[index] = 1u;
}

void OptimizedCpuNearTriangleSet::Add(
        const OptimizedCpuNearTriangle &triangle) {
    MakeRoomFor(1u);
    const auto put = [&](Row x, const GmVec3 &value) {
        *PlaceIn(x) = value.x;
        *PlaceIn(x + 1u) = value.y;
        *PlaceIn(x + 2u) = value.z;
    };
    put(MinimumX, triangle.minimum);
    put(MaximumX, triangle.maximum);
    put(NormalX, triangle.normal);
    *PlaceIn(Distance) = triangle.distance;
    *PlaceIn(Margin) = triangle.margin;
    recordIndices_[size_] = triangle.recordIndex;
    cellIndices_[size_] = triangle.cellIndex;
    edgesAreMade_[size_] = 1u;
    edges_[size_] = {};
    ++size_;
    Close();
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
        OptimizedCpuNearTriangleSet &set,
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
    const OptimizedCpuStaticMeshNearTriangle *const triangles =
            mesh.triangles->NearTriangles();
    const std::size_t count = FindOptimizedCpuNearBoxes(
            mesh.triangles->NearTree(), query, needleQueryHalf,
            {triangles, sizeof(*triangles)}, &meshNumbers_);
    if (count == 0u) {
        return;
    }
    MakeRoomFor(count);
    meshes_.push_back({recordIndex, mesh.meshIso, triangles});
    Addition addition;
    for (std::size_t row = 0u; row < RowCount; ++row) {
        addition.values[row] = PlaceIn(row);
    }
    addition.recordIndices = recordIndices_.data() + size_;
    addition.cellIndices = cellIndices_.data() + size_;
    addition.numbers = numbers_.data() + size_;
    addition.count = 0u;
    PlaceMeshTriangles(mesh.meshIso, triangles, meshNumbers_.data(), count,
                       recordIndex, margins,
                       minimum_, maximum_, &addition);
    std::fill_n(edgesAreMade_.data() + size_, addition.count, std::uint8_t{0u});
    size_ += addition.count;
    Close();
#else
    (void)recordIndex;
    (void)mesh;
    (void)margins;
    (void)query;
    (void)needleQueryHalf;
#endif
}

#undef FV_NEAR_HAS_X86_PACKET
