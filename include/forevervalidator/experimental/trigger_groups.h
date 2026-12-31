#pragma once

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

namespace forevervalidator::experimental {

// Triggers that lie near each other, so that one look at the box around a group
// passes over all of it: a map may have hundreds of checkpoints or finishes.
// Few triggers are one group, in the order they came in.
struct TriggerGroups {
    static constexpr std::uint32_t Few = 16u;
    static constexpr std::uint32_t MostInGroup = 8u;

    std::vector<std::uint32_t> order;    // the triggers, group after group
    std::vector<std::uint32_t> firsts;   // where in it each group begins, and its end

    // boxes: of each trigger, minimum x, y, z and maximum x, y, z from its
    // `at`th number on.
    template <typename Row>
    static TriggerGroups Of(const Row *boxes, std::uint32_t at, std::uint32_t count) {
        TriggerGroups groups;
        groups.order.resize(count);
        std::iota(groups.order.begin(), groups.order.end(), 0u);
        groups.firsts.push_back(0u);
        groups.Divide(boxes, at, 0u, count, count <= Few ? count : MostInGroup);
        return groups;
    }

private:
    template <typename Row>
    void Divide(const Row *boxes, std::uint32_t at, std::uint32_t begin, std::uint32_t end, std::uint32_t most) {
        if (end - begin <= most) {
            firsts.push_back(end);
            return;
        }
        const auto middle = [&](std::uint32_t trigger, std::uint32_t axis) {
            return boxes[trigger][at + axis] + boxes[trigger][at + 3u + axis];
        };
        std::uint32_t widest = 0u;
        double width = -1.0;
        for (std::uint32_t axis = 0u; axis < 3u; ++axis) {
            const auto ends = std::minmax_element(order.begin() + begin, order.begin() + end,
                                                  [&](std::uint32_t a, std::uint32_t b) { return middle(a, axis) < middle(b, axis); });
            const double across = middle(*ends.second, axis) - middle(*ends.first, axis);
            if (across > width) {
                width = across;
                widest = axis;
            }
        }
        std::sort(order.begin() + begin, order.begin() + end, [&](std::uint32_t a, std::uint32_t b) {
            const double left = middle(a, widest), right = middle(b, widest);
            return left != right ? left < right : a < b;
        });
        const std::uint32_t half = begin + (end - begin + 1u) / 2u;
        Divide(boxes, at, begin, half, most);
        Divide(boxes, at, half, end, most);
    }
};

}  // namespace forevervalidator::experimental
