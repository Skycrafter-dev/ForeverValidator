#include "simulation/backends/optimized_cpu/optimized_cpu_near_boxes.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace {

// Boxes in a row, in groups of up to eight neighbours, so that a query meets
// few of the groups.
struct NearBox {
    // Of its corners; infinite if the box is no usable one.
    std::array<double, 3u> minimum;
    std::array<double, 3u> maximum;
    GmBoxAligned bounds;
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
    NearBox box = {{}, {}, bounds, entry.isNeedle};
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

// Sets the bounds to hold the corners, with room for the rounding of a test.
void CloseNearBox(NearBox *box) noexcept {
    float centers[3u];
    float halfExtents[3u];
    for (std::size_t axis = 0u; axis < 3u; ++axis) {
        const double minimum = box->minimum[axis];
        const double maximum = box->maximum[axis];
        if (!std::isfinite(minimum) || !std::isfinite(maximum)) {
            centers[axis] = 0.0f;
            halfExtents[axis] = std::numeric_limits<float>::infinity();
            continue;
        }
        constexpr double Roundings =
                32.0 * std::numeric_limits<float>::epsilon();
        centers[axis] = static_cast<float>((minimum + maximum) * 0.5);
        halfExtents[axis] = static_cast<float>(
                (maximum - minimum) * 0.5 +
                std::max(std::fabs(minimum), std::fabs(maximum)) * Roundings);
    }
    box->bounds = {{centers[0u], centers[1u], centers[2u]},
                   {halfExtents[0u], halfExtents[1u], halfExtents[2u]}};
}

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
    // It is quicker to look into both than to ask a group above them.
    constexpr std::size_t MostOutermost = 2u;
    std::size_t firstBelow = 0u;
    do {
        const std::vector<std::size_t> sizes = DivideNearBoxes(boxes);
        const std::size_t firstGroup = groups_.size();
        std::vector<NearBox> next;
        std::size_t first = 0u;
        for (const std::size_t size : sizes) {
            OptimizedCpuNearBoxGroup group;
            for (std::size_t axis = 0u; axis < 3u; ++axis) {
                group.centers[axis].fill(0.0f);
                group.halfExtents[axis].fill(0.0f);
            }
            group.first = static_cast<u32>(firstBelow + first);
            group.lanes = (1u << size) - 1u;
            group.needleLanes = 0u;
            NearBox around = boxes[first];
            for (std::size_t lane = 0u; lane < size; ++lane) {
                const NearBox &box = boxes[first + lane];
                group.centers[0u][lane] = box.bounds.center.x;
                group.centers[1u][lane] = box.bounds.center.y;
                group.centers[2u][lane] = box.bounds.center.z;
                group.halfExtents[0u][lane] = box.bounds.halfExtents.x;
                group.halfExtents[1u][lane] = box.bounds.halfExtents.y;
                group.halfExtents[2u][lane] = box.bounds.halfExtents.z;
                group.needleLanes |= (box.holdsNeedle ? 1u : 0u) << lane;
                around.Include(box);
            }
            CloseNearBox(&around);
            next.push_back(around);
            groups_.push_back(group);
            first += size;
        }
        ++levelCount_;
        firstOutermost_ = static_cast<u32>(firstGroup);
        outermostCount_ = static_cast<u32>(sizes.size());
        mostInLevel_ = std::max(mostInLevel_, boxes.size());
        firstBelow = firstGroup;
        boxes = std::move(next);
    } while (outermostCount_ > MostOutermost);
}

void OptimizedCpuNearBoxTree::Clear(void) noexcept {
    groups_.clear();
    firstOutermost_ = 0u;
    outermostCount_ = 0u;
    levelCount_ = 0u;
    mostInLevel_ = 0u;
}
