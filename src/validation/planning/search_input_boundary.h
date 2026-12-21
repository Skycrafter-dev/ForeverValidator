#ifndef FOREVERVALIDATOR_VALIDATION_PLANNING_SEARCH_INPUT_BOUNDARY_H
#define FOREVERVALIDATOR_VALIDATION_PLANNING_SEARCH_INPUT_BOUNDARY_H

#include <forevervalidator/experimental/physics_sandbox.h>

#include <algorithm>
#include <limits>

namespace forevervalidator::experimental::search_limits {

inline std::vector<PhysicsSandboxInputEvent>::const_iterator SearchInputBaselineEnd(
        const std::vector<PhysicsSandboxInputEvent> &inputs,
        std::int64_t simulationHorizonMs,
        const std::vector<PhysicsSandboxCudaMutationSegment> &segments,
        std::uint32_t tickDurationMs) {
    std::int64_t endTimeMs = simulationHorizonMs;
    // Keep existing pedal edges visible through the on-tick digital reset,
    // as well as the two-millisecond analog/digital priority slots.
    const auto restorationMs = std::max<std::int64_t>(2, tickDurationMs);
    for (const auto &segment : segments) {
        const auto restorationEnd = segment.maximumTimeMs >
                        std::numeric_limits<std::int64_t>::max() - restorationMs
                ? std::numeric_limits<std::int64_t>::max()
                : segment.maximumTimeMs + restorationMs;
        endTimeMs = std::max(endTimeMs, restorationEnd);
    }
    return std::upper_bound(
            inputs.begin(), inputs.end(), endTimeMs,
            [](std::int64_t timeMs, const PhysicsSandboxInputEvent &event) {
                return timeMs < event.timeMs;
            });
}

}  // namespace forevervalidator::experimental::search_limits

#endif
