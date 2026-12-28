#ifndef FOREVERVALIDATOR_OPTIMIZED_CPU_STATIC_MESH_CELL_WALK_H
#define FOREVERVALIDATOR_OPTIMIZED_CPU_STATIC_MESH_CELL_WALK_H

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "engine/core/gm_types.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_static_mesh_triangle_sidecar.h"

#if defined(__SSE2__) || defined(_M_X64)
#define FV_CELL_WALK_HAS_SSE2 1
#include <emmintrin.h>
#else
#define FV_CELL_WALK_HAS_SSE2 0
#endif

// The lanes of the group whose boxes meet the query: those that no axis keeps
// apart, as the collision itself tests a mesh's cells.
inline std::uint32_t OptimizedCpuLanesMeeting(
        const OptimizedCpuStaticMeshSiblingGroup &group,
        const GmBoxAligned &query) noexcept {
    const float centers[3u] = {
        query.center.x, query.center.y, query.center.z};
    const float halfExtents[3u] = {
        query.halfExtents.x, query.halfExtents.y, query.halfExtents.z};
#if FV_CELL_WALK_HAS_SSE2
    const __m128 sign = _mm_set1_ps(-0.0f);
    const auto apart = [&](std::size_t first) noexcept {
        __m128 lanes = _mm_setzero_ps();
        for (std::size_t axis = 0u; axis < 3u; ++axis) {
            const __m128 distance = _mm_andnot_ps(
                    sign,
                    _mm_sub_ps(_mm_load_ps(group.centers[axis].data() + first),
                               _mm_set1_ps(centers[axis])));
            const __m128 reach = _mm_add_ps(
                    _mm_load_ps(group.halfExtents[axis].data() + first),
                    _mm_set1_ps(halfExtents[axis]));
            lanes = _mm_or_ps(lanes, _mm_cmplt_ps(reach, distance));
        }
        return static_cast<std::uint32_t>(_mm_movemask_ps(lanes));
    };
    return group.lanes & ~(apart(0u) | apart(4u) << 4u);
#else
    std::uint32_t lanes = group.lanes;
    for (std::size_t lane = 0u; lane < group.Width; ++lane) {
        for (std::size_t axis = 0u; axis < 3u; ++axis) {
            if (group.halfExtents[axis][lane] + halfExtents[axis] <
                std::fabs(group.centers[axis][lane] - centers[axis])) {
                lanes &= ~(1u << lane);
            }
        }
    }
    return lanes;
#endif
}

// Calls visit(cellIndex, triangleIndex) for the triangles whose own cell and
// all those around it are among the lanes that lanesOf(group) gives, in the
// order of the cells. The mesh's cell 0 is left to the caller.
template <typename LanesOf, typename Visit>
inline void VisitOptimizedCpuTriangles(
        const OptimizedCpuStaticMeshSiblingGroup *groups,
        const LanesOf &lanesOf,
        Visit &&visit) {
    struct OpenGroup {
        const OptimizedCpuStaticMeshSiblingGroup *group;
        std::uint32_t lanes;
    };
    // A step down leaves at most one group behind, and the sidecar only takes
    // meshes whose depth fits in its type.
    constexpr std::size_t Capacity =
            std::numeric_limits<
                    decltype(OptimizedCpuStaticMeshPacketCell::depth)>::max() +
            std::size_t{1u};
    std::array<OpenGroup, Capacity> open;
    std::size_t openCount = 0u;
    OpenGroup current = {groups, lanesOf(*groups)};
    for (;;) {
        if (current.lanes == 0u) {
            if (openCount == 0u) {
                return;
            }
            current = open[--openCount];
            continue;
        }
#if defined(__GNUC__) || defined(__clang__)
        const std::size_t lane =
                static_cast<std::size_t>(__builtin_ctz(current.lanes));
#else
        std::size_t lane = 0u;
        while ((current.lanes >> lane & 1u) == 0u) {
            ++lane;
        }
#endif
        current.lanes &= current.lanes - 1u;
        const u32 triangleIndex = current.group->triangleIndices[lane];
        const u32 index = current.group->indices[lane];
        if (triangleIndex != OptimizedCpuStaticMeshSiblingGroup::Inner) {
            visit(index, triangleIndex);
            continue;
        }
        if (current.lanes != 0u) {
            open[openCount++] = current;
        }
        const OptimizedCpuStaticMeshSiblingGroup *const next = groups + index;
        current = {next, lanesOf(*next)};
    }
}

// The same for the cells whose boxes meet the query.
template <typename Visit>
inline void VisitOptimizedCpuTrianglesMeeting(
        const OptimizedCpuStaticMeshSiblingGroup *groups,
        const GmBoxAligned &query,
        Visit &&visit) {
    VisitOptimizedCpuTriangles(
            groups,
            [&](const OptimizedCpuStaticMeshSiblingGroup &group) {
                return OptimizedCpuLanesMeeting(group, query);
            },
            visit);
}

#undef FV_CELL_WALK_HAS_SSE2

#endif
