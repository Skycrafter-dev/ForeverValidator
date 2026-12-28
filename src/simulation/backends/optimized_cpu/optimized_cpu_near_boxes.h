#ifndef FOREVERVALIDATOR_OPTIMIZED_CPU_NEAR_BOXES_H
#define FOREVERVALIDATOR_OPTIMIZED_CPU_NEAR_BOXES_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "engine/core/gm_types.h"

// Up to eight boxes that follow one another, to compare with one query at once:
// boxes of the tree itself, or those around as many groups.
struct alignas(32) OptimizedCpuNearBoxGroup {
    static constexpr std::size_t Width = 8u;

    // By axis.
    std::array<std::array<float, Width>, 3u> centers;
    std::array<std::array<float, Width>, 3u> halfExtents;
    // The number of the first lane's box or group.
    u32 first;
    // One bit for each lane in use.
    std::uint32_t lanes;
    // The lanes with a needle in the box.
    std::uint32_t needleLanes;
};

// Boxes in a given order, to find those that meet a query without leaving that
// order. All ways down are equally long, so a search takes one level after the
// other and has few jumps that are hard to foresee.
class OptimizedCpuNearBoxTree {
public:
    struct Entry {
        GmBoxAligned bounds;
        // Queries may look for needles farther out than for the others.
        bool isNeedle = false;
    };

    void Build(const std::vector<Entry> &entries);
    void Clear(void) noexcept;

    const OptimizedCpuNearBoxGroup *Groups(void) const noexcept {
        return groups_.data();
    }
    // The outermost groups are all looked into.
    u32 FirstOutermost(void) const noexcept { return firstOutermost_; }
    u32 OutermostCount(void) const noexcept { return outermostCount_; }
    // 0 without boxes.
    u32 LevelCount(void) const noexcept { return levelCount_; }
    // The most boxes that a search has at a time.
    std::size_t MostInLevel(void) const noexcept { return mostInLevel_; }

private:
    std::vector<OptimizedCpuNearBoxGroup> groups_;
    u32 firstOutermost_ = 0u;
    u32 outermostCount_ = 0u;
    u32 levelCount_ = 0u;
    std::size_t mostInLevel_ = 0u;
};

// What the search goes on to with the boxes it finds, by their numbers, to have
// it on its way to the cache; none if there is no place.
struct OptimizedCpuNearBoxTargets {
    const void *place = nullptr;
    std::size_t size = 0u;
};

// Puts the numbers of the boxes that meet the query first in the list, in order,
// and returns how many they are. The list grows as needed. The needles are
// those that meet a query of another half size around the same center.
//
// Eight-lane packet code: there are none where PrepareOptimizedCpuNearLanes
// (optimized_cpu_near_triangles.h) says that it is not available.
std::size_t FindOptimizedCpuNearBoxes(
        const OptimizedCpuNearBoxTree &tree,
        const GmBoxAligned &query,
        const GmVec3 &needleHalfExtents,
        const OptimizedCpuNearBoxTargets &targets,
        std::vector<u32> *numbers);

#endif
