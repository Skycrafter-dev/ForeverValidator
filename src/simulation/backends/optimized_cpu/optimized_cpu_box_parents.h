#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "engine/core/gm_types.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_static_bounds_overlap.h"

// Room for the rounding in a test of two boxes, for each unit of their
// coordinates: many times what a few operations are off by.
inline constexpr float OptimizedCpuBoxRounding =
        32.0f * std::numeric_limits<float>::epsilon();

// For searches that must find whatever the box may meet.
inline GmBoxAligned OptimizedCpuBoxWithRoundingRoom(
        GmBoxAligned box) noexcept {
    const auto grow = [](float center, float &halfExtent) {
        halfExtent += OptimizedCpuBoxRounding *
                (std::fabs(center) + halfExtent);
    };
    grow(box.center.x, box.halfExtents.x);
    grow(box.center.y, box.halfExtents.y);
    grow(box.center.z, box.halfExtents.z);
    return box;
}

// The game walks down a tree of boxes and stops at the first one that a query
// misses. A search that goes to the innermost boxes directly has to ask those
// around them, too: a query that only just meets a box can miss one around it,
// by a rounding or because the box sticks out.
template <typename Cell>
class OptimizedCpuBoxParents {
public:
    void Build(const Cell *cells, std::size_t count) {
        entries_.assign(count, {});
        std::vector<double> outside(count);
        std::vector<double> farthest(count);
        for (std::size_t index = 0u; index < count; ++index) {
            entries_[index].parent = static_cast<u32>(index);
            farthest[index] = FarthestOf(cells[index].Bounds());
        }
        for (std::size_t index = 0u; index < count; ++index) {
            const std::size_t end = std::min<std::size_t>(
                    count, index + cells[index].SubtreeEntryCount());
            for (std::size_t child = index + 1u; child < end;
                 child += std::max<std::size_t>(
                         1u, cells[child].SubtreeEntryCount())) {
                outside[child] = outside[index] +
                        LengthOutside(cells[child].Bounds(),
                                      cells[index].Bounds());
                farthest[child] = std::max(farthest[child], farthest[index]);
                entries_[child] = {
                    static_cast<u32>(index),
                    static_cast<float>(
                            outside[child] +
                            farthest[child] * OptimizedCpuBoxRounding),
                };
            }
        }
    }

    void Clear(void) noexcept { entries_.clear(); }

    // Whether a query that meets a cell's box meets all those around it.
    bool AllMeet(const GmBoxAligned &query,
                 const Cell *cells,
                 u32 index) const noexcept {
        const GmBoxAligned &bounds = cells[index].Bounds();
        const float margin = entries_[index].margin;
        const auto deep = [&](float GmVec3::*axis) {
            const float half = query.halfExtents.*axis;
            return std::fabs(bounds.center.*axis - query.center.*axis) +
                           margin + half * OptimizedCpuBoxRounding <=
                   bounds.halfExtents.*axis + half;
        };
        if (deep(&GmVec3::x) && deep(&GmVec3::y) && deep(&GmVec3::z)) {
            return true;
        }
        for (u32 parent = entries_[index].parent; parent != index;
             index = parent, parent = entries_[index].parent) {
            if (!forevervalidator::simulation::OptimizedCpuStaticBoundsOverlap(
                        query, cells[parent].Bounds())) {
                return false;
            }
        }
        return true;
    }

    // A part of a cell's box: a query of no more than this half size that meets
    // the part meets all boxes around the cell, too.
    static constexpr float InnerQueryHalfExtent = 64.0f;
    GmBoxAligned InnerBox(const Cell *cells, u32 index) const noexcept {
        GmBoxAligned box = cells[index].Bounds();
        const float margin = entries_[index].margin +
                InnerQueryHalfExtent * OptimizedCpuBoxRounding;
        box.halfExtents.x -= margin;
        box.halfExtents.y -= margin;
        box.halfExtents.z -= margin;
        return box;
    }

private:
    struct Entry {
        // Its own index for an outermost cell.
        u32 parent = 0u;
        // A query that meets the box by more than this meets all around it.
        float margin = 0.0f;
    };

    static double FarthestOf(const GmBoxAligned &bounds) noexcept {
        const auto along = [&](float GmVec3::*axis) {
            return std::fabs(static_cast<double>(bounds.center.*axis)) +
                   bounds.halfExtents.*axis;
        };
        return std::max(
                {along(&GmVec3::x), along(&GmVec3::y), along(&GmVec3::z)});
    }

    static double LengthOutside(const GmBoxAligned &bounds,
                                const GmBoxAligned &around) noexcept {
        const auto along = [&](float GmVec3::*axis) {
            return std::fabs(static_cast<double>(bounds.center.*axis) -
                             around.center.*axis) +
                   bounds.halfExtents.*axis - around.halfExtents.*axis;
        };
        return std::max({0.0,
                         along(&GmVec3::x),
                         along(&GmVec3::y),
                         along(&GmVec3::z)});
    }

    std::vector<Entry> entries_;
};
