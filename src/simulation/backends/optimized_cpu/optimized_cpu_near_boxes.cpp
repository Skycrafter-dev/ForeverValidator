#include "simulation/backends/optimized_cpu/optimized_cpu_float_rules.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_near_boxes.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace {

// Boxes in a row, in groups of up to eight neighbours, so that a query meets
// few of the groups.
struct NearBox : OptimizedCpuNearBoxTree::Extent {
    bool holdsNeedle;

    void Include(const NearBox &other) noexcept {
        for (std::size_t axis = 0u; axis < 3u; ++axis) {
            minimum[axis] = std::min(minimum[axis], other.minimum[axis]);
            maximum[axis] = std::max(maximum[axis], other.maximum[axis]);
        }
        holdsNeedle = holdsNeedle || other.holdsNeedle;
    }
};

NearBox NearBoxOf(const OptimizedCpuNearBoxTree::Entry &entry) noexcept {
    constexpr double Infinity = std::numeric_limits<double>::infinity();
    const GmBoxAligned &bounds = entry.bounds;
    NearBox box = {{}, entry.isNeedle};
    const float centers[3u] = {
        bounds.center.x, bounds.center.y, bounds.center.z};
    const float halfExtents[3u] = {
        bounds.halfExtents.x, bounds.halfExtents.y, bounds.halfExtents.z};
    for (std::size_t axis = 0u; axis < 3u; ++axis) {
        const double center = centers[axis];
        const double half = std::fabs(static_cast<double>(halfExtents[axis]));
        const bool usable = std::isfinite(center) && std::isfinite(half);
        box.minimum[axis] = usable ? center - half : -Infinity;
        box.maximum[axis] = usable ? center + half : Infinity;
    }
    return box;
}

// The steps of a tree on one axis.
struct NearSteps {
    // The tree's own boxes reach this many from its middle.
    static constexpr double Farthest = 32000.0;
    static constexpr double Limit = 32760.0;

    float middle = 0.0f;
    float inUnit = 1.0f;

    NearSteps(const std::vector<NearBox> &boxes, std::size_t axis) noexcept {
        constexpr double Infinity = std::numeric_limits<double>::infinity();
        // One that reaches farther has no end that way.
        constexpr double Largest = 1.0e6;
        double lowest = Infinity;
        double highest = -Infinity;
        for (const NearBox &box : boxes) {
            if (-Largest < box.minimum[axis] && box.maximum[axis] < Largest) {
                lowest = std::min(lowest, box.minimum[axis]);
                highest = std::max(highest, box.maximum[axis]);
            }
        }
        if (!(lowest <= highest)) {
            return;
        }
        middle = static_cast<float>((lowest + highest) * 0.5);
        inUnit = static_cast<float>(
                Farthest /
                std::max({highest - middle, middle - lowest, 0.01}));
    }

    // Two steps outward for the roundings of both sides. An end that is far out
    // stays where every query comes to.
    std::int32_t End(double way) const noexcept {
        const double steps = way * inUnit;
        return static_cast<std::int32_t>(std::floor(
                       steps > -Limit ? std::min(steps, Limit) : -Limit)) - 2;
    }
    std::int32_t Ends(double minimum, double maximum) const noexcept {
        return static_cast<std::int32_t>(
                (static_cast<std::uint32_t>(End(minimum - middle)) & 0xffffu) |
                (static_cast<std::uint32_t>(End(middle - maximum)) << 16u));
    }
};

// The number of boxes in each group of the best division: the one with the
// fewest groups to look into, for queries of a car's size, and to test.
std::vector<std::size_t> DivideNearBoxes(const std::vector<NearBox> &boxes) {
    constexpr std::size_t Width = OptimizedCpuNearBoxGroup::Width;
    if (boxes.size() <= Width) {
        return {boxes.size()};
    }
    const auto space = [](const NearBox &box) {
        constexpr double QuerySize = 6.0;
        constexpr double Largest = 1.0e6;
        double product = 1.0;
        for (std::size_t axis = 0u; axis < 3u; ++axis) {
            product *= std::min(
                    Largest, box.maximum[axis] - box.minimum[axis] + QuerySize);
        }
        return product;
    };
    NearBox all = boxes.front();
    for (const NearBox &box : boxes) {
        all.Include(box);
    }
    const double groupCost = space(all) / static_cast<double>(Width);
    struct Division {
        double cost;
        std::size_t lastSize;
    };
    std::vector<Division> best(boxes.size() + 1u);
    best[0u] = {0.0, 0u};
    for (std::size_t end = 1u; end <= boxes.size(); ++end) {
        NearBox group = boxes[end - 1u];
        best[end] = {std::numeric_limits<double>::infinity(), 1u};
        for (std::size_t size = 1u; size <= std::min(Width, end); ++size) {
            group.Include(boxes[end - size]);
            const double cost =
                    best[end - size].cost + space(group) + groupCost;
            if (cost < best[end].cost) {
                best[end] = {cost, size};
            }
        }
    }
    std::vector<std::size_t> sizes;
    for (std::size_t end = boxes.size(); end != 0u;
         end -= best[end].lastSize) {
        sizes.push_back(best[end].lastSize);
    }
    std::reverse(sizes.begin(), sizes.end());
    if (sizes.size() > (boxes.size() + 1u) / 2u) {
        // Far apart: full groups, so that the levels come to an end.
        sizes.assign(boxes.size() / Width, Width);
        if (boxes.size() % Width != 0u) {
            sizes.push_back(boxes.size() % Width);
        }
    }
    return sizes;
}

}  // namespace

void OptimizedCpuNearBoxTree::Build(const std::vector<Entry> &entries) {
    Clear();
    if (entries.empty()) {
        return;
    }
    std::vector<NearBox> boxes;
    boxes.reserve(entries.size());
    for (const Entry &entry : entries) {
        boxes.push_back(NearBoxOf(entry));
    }
    const NearSteps steps[3u] = {{boxes, 0u}, {boxes, 1u}, {boxes, 2u}};
    levels_.middle = {steps[0u].middle, steps[1u].middle, steps[2u].middle};
    levels_.steps = {steps[0u].inUnit, steps[1u].inUnit, steps[2u].inUnit};
    NearBox all = boxes.front();
    for (const NearBox &box : boxes) {
        all.Include(box);
    }
    around_ = all;
    // It is quicker to look into both than to ask a group above them.
    constexpr std::size_t MostOutermost = 2u;
    std::size_t firstBelow = 0u;
    do {
        const std::vector<std::size_t> sizes = DivideNearBoxes(boxes);
        const std::size_t firstGroup = groups_.size();
        std::vector<NearBox> next;
        std::size_t first = 0u;
        for (const std::size_t size : sizes) {
            OptimizedCpuNearBoxGroup group{};
            group.first = static_cast<u32>(firstBelow + first);
            group.lanes = (1u << size) - 1u;
            NearBox around = boxes[first];
            for (std::size_t lane = 0u; lane < size; ++lane) {
                const NearBox &box = boxes[first + lane];
                for (std::size_t axis = 0u; axis < 3u; ++axis) {
                    group.ends[axis][lane] = steps[axis].Ends(
                            box.minimum[axis], box.maximum[axis]);
                }
                group.needleLanes |= (box.holdsNeedle ? 1u : 0u) << lane;
                around.Include(box);
            }
            next.push_back(around);
            groups_.push_back(group);
            first += size;
        }
        ++levels_.levelCount;
        levels_.firstOutermost = static_cast<u32>(firstGroup);
        levels_.outermostCount = static_cast<u32>(sizes.size());
        mostInLevel_ = std::max(mostInLevel_, boxes.size());
        firstBelow = firstGroup;
        boxes = std::move(next);
    } while (levels_.outermostCount > MostOutermost);
}

void OptimizedCpuNearBoxTree::Clear(void) noexcept {
    groups_.clear();
    levels_ = {};
    mostInLevel_ = 0u;
    around_ = {};
}
