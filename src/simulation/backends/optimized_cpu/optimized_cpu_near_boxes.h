#ifndef FOREVERVALIDATOR_OPTIMIZED_CPU_NEAR_BOXES_H
#define FOREVERVALIDATOR_OPTIMIZED_CPU_NEAR_BOXES_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "engine/core/gm_types.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_branch_hints.h"

// Makes a list of a search longer, by a call of its own: it may run out of memory.
template <typename List>
FV_TICK_CALL_APART
void MakeOptimizedCpuNearListLonger(List *list,
                                                       std::size_t size) {
    list->resize(size);
}

// Up to eight boxes that follow one another, to compare with one query at once:
// boxes of the tree itself, or those around as many groups.
struct alignas(64) OptimizedCpuNearBoxGroup {
    static constexpr std::size_t Width = 8u;

    // By axis: a box's lower end in the low half, its upper end's negative in
    // the high half, in steps from the tree's middle and rounded outward.
    std::array<std::array<std::int32_t, Width>, 3u> ends;
    // The number of the first lane's box or group.
    u32 first;
    // One bit for each lane in use.
    std::uint32_t lanes;
    // The lanes with a needle in the box.
    std::uint32_t needleLanes;
};
static_assert(sizeof(OptimizedCpuNearBoxGroup) == 128u);

// What a search takes of a tree of boxes.
struct OptimizedCpuNearBoxLevels {
    const OptimizedCpuNearBoxGroup *groups = nullptr;
    // The outermost groups are all looked into.
    u32 firstOutermost = 0u;
    u32 outermostCount = 0u;
    // 0 without boxes.
    u32 levelCount = 0u;
    GmVec3 middle{};
    // In a unit of length.
    GmVec3 steps{};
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
    // Infinite if one of the boxes is no usable one.
    struct Extent {
        std::array<double, 3u> minimum{};
        std::array<double, 3u> maximum{};
    };

    void Build(const std::vector<Entry> &entries);
    void Clear(void) noexcept;

    // Good as long as the tree is there and not built again.
    OptimizedCpuNearBoxLevels Levels(void) const noexcept {
        OptimizedCpuNearBoxLevels levels = levels_;
        levels.groups = groups_.data();
        return levels;
    }
    // The most boxes that a search has at a time.
    std::size_t MostInLevel(void) const noexcept { return mostInLevel_; }
    // Around all boxes.
    const Extent &Around(void) const noexcept { return around_; }

private:
    std::vector<OptimizedCpuNearBoxGroup> groups_;
    OptimizedCpuNearBoxLevels levels_;
    std::size_t mostInLevel_ = 0u;
    Extent around_;
};

#endif
