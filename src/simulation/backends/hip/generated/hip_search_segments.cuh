// Generated from src/simulation/backends/cuda/cuda_search_segments.cuh by tools/hipify_backend.py. Do not edit.
#ifndef FOREVERVALIDATOR_HIP_SEARCH_SEGMENTS_CUH
#define FOREVERVALIDATOR_HIP_SEARCH_SEGMENTS_CUH

#include "simulation/backends/hip/generated/hip_search_branch_state.cuh"

#if defined(__HIPCC__) || defined(__HIPCC__)
#define FOREVERVALIDATOR_SEGMENT_HD __host__ __device__
#else
#define FOREVERVALIDATOR_SEGMENT_HD
#endif

namespace forevervalidator::simulation::hip_search_detail {

// Stateless replay keeps segment selection independent of modifier RNG usage.
struct SegmentSelection {
    std::uint64_t seed;
    std::uint32_t count;
    std::uint32_t changed;

    FOREVERVALIDATOR_SEGMENT_HD bool Selected(std::uint32_t index) const {
        std::uint64_t state = seed;
        std::uint32_t needed = changed;
        for (std::uint32_t current = 0u; current <= index; ++current) {
            state += UINT64_C(0x9e3779b97f4a7c15);
            std::uint64_t value = state;
            value = (value ^ (value >> 30u)) * UINT64_C(0xbf58476d1ce4e5b9);
            value = (value ^ (value >> 27u)) * UINT64_C(0x94d049bb133111eb);
            value ^= value >> 31u;
            const bool selected = value % (count - current) < needed;
            if (current == index) return selected;
            if (selected) --needed;
        }
        return false;
    }

    FOREVERVALIDATOR_SEGMENT_HD bool Contains(
            const HipSearchMutationSegment* segments,
            std::int64_t timeMs) const {
        for (std::uint32_t index = 0u; index < count; ++index) {
            if (timeMs < segments[index].minimumTimeMs) return false;
            if (timeMs <= segments[index].maximumTimeMs) {
                return Selected(index);
            }
        }
        return false;
    }
};

FOREVERVALIDATOR_SEGMENT_HD inline bool AnalogSteeringWins(
        const DeviceControlState& state) {
    const auto digitalTime = state.steerLeftTime > state.steerRightTime
                                     ? state.steerLeftTime
                                     : state.steerRightTime;
    return state.steerTime > digitalTime ||
           (state.steerTime == digitalTime && !state.steerLeft &&
            !state.steerRight &&
            (state.steerValue > 655 || state.steerValue < -655));
}

FOREVERVALIDATOR_SEGMENT_HD inline bool AnalogGasWins(
        const DeviceControlState& state) {
    const auto digitalTime = state.accelerateTime > state.brakeTime
                                     ? state.accelerateTime
                                     : state.brakeTime;
    return state.gasTime > digitalTime ||
           (state.gasTime == digitalTime && !state.accelerate && !state.brake);
}

// The last digital pedal edges between the priority-restoration slot and
// the following simulation tick can already restore one or both switches.
struct FollowingPedalEdges {
    int accelerate = -1;
    int brake = -1;

    FOREVERVALIDATOR_SEGMENT_HD void Apply(const HipSearchInputEvent& event) {
        if (event.action == 1u) accelerate = IsActiveSwitch(event);
        else if (event.action == 3u) brake = IsActiveSwitch(event);
    }
};

// The controls held where the mutable inputs begin carry race times, the
// events times from there on. Which of two inputs counts is decided by the
// later time, so the held ones are moved before every event (their own order
// stays): one from 5 s must not count as later than an event at 5.1 s that
// is written as 0.1 s.
FOREVERVALIDATOR_SEGMENT_HD inline DeviceControlState ControlsBeforeEveryEvent(
        DeviceControlState state) {
    constexpr std::int32_t shift = INT32_C(1) << 30;
    state.steerLeftTime -= shift;
    state.steerRightTime -= shift;
    state.steerTime -= shift;
    state.accelerateTime -= shift;
    state.brakeTime -= shift;
    state.gasTime -= shift;
    return state;
}

// Mixed analog/digital priority still needs two distinct sub-tick slots.
// Pure digital pedals instead restore only missing switches on the next tick.
FOREVERVALIDATOR_SEGMENT_HD inline bool RestoreSegmentControls(
        const HipSearchInputEvent* baseline, std::uint32_t baselineCount,
        HipSearchInputEvent* events, std::uint32_t* eventCount,
        std::uint32_t capacity, DeviceControlState initial,
        std::int64_t endTimeMs, std::uint32_t tickDurationMs) {
    DeviceControlState expected = ControlsBeforeEveryEvent(initial);
    DeviceControlState actual = expected;
    const auto priorityEndTime = endTimeMs + 2;
    const auto nextTickTime = endTimeMs + tickDurationMs;
    FollowingPedalEdges expectedEdges, actualEdges;
    // The boundary snapshot can include an analog pedal from before the
    // retained input suffix. Otherwise obey the baseline's input kinds:
    // restoring keyboard pedals must not create an analog Gas event.
    bool baselineHasAnalogGas = initial.gasTime != 0 || initial.gasValue != 0;
    for (std::uint32_t index = 0u; index < baselineCount; ++index) {
        const auto& event = baseline[index];
        baselineHasAnalogGas |= event.action == 2u;  // Gas
        if (event.timeMs <= priorityEndTime) ApplyControlEvent(expected, event);
        else if (event.timeMs <= nextTickTime) expectedEdges.Apply(event);
    }
    for (std::uint32_t index = 0u; index < *eventCount; ++index) {
        const auto& event = events[index];
        if (event.timeMs <= priorityEndTime) ApplyControlEvent(actual, event);
        else if (event.timeMs <= nextTickTime) actualEdges.Apply(event);
    }
    const bool steerChanged =
            expected.steerValue != actual.steerValue ||
            expected.steerLeft != actual.steerLeft ||
            expected.steerRight != actual.steerRight ||
            AnalogSteeringWins(expected) != AnalogSteeringWins(actual);
    const bool restoreMixedPedals = baselineHasAnalogGas &&
            (expected.accelerate != actual.accelerate ||
             expected.brake != actual.brake ||
             expected.gasValue != actual.gasValue ||
             AnalogGasWins(expected) != AnalogGasWins(actual));
    const bool nextAccelerate = expectedEdges.accelerate >= 0
            ? expectedEdges.accelerate != 0 : expected.accelerate;
    const bool nextBrake = expectedEdges.brake >= 0
            ? expectedEdges.brake != 0 : expected.brake;
    const bool restoreAccelerate = !baselineHasAnalogGas &&
            nextAccelerate != (actualEdges.accelerate >= 0
                    ? actualEdges.accelerate != 0 : actual.accelerate);
    const bool restoreBrake = !baselineHasAnalogGas &&
            nextBrake != (actualEdges.brake >= 0
                    ? actualEdges.brake != 0 : actual.brake);
    const std::uint32_t growth = (steerChanged ? 3u : 0u) +
                                 (restoreMixedPedals ? 3u : 0u) +
                                 restoreAccelerate + restoreBrake;
    if (growth > capacity - *eventCount) return false;
    if (steerChanged) {
        const auto analogTime = static_cast<std::int32_t>(
                endTimeMs + (AnalogSteeringWins(expected) ? 2 : 1));
        const auto digitalTime = static_cast<std::int32_t>(
                endTimeMs + (AnalogSteeringWins(expected) ? 1 : 2));
        events[(*eventCount)++] = {analogTime, 4u, 2u, expected.steerValue};
        events[(*eventCount)++] = {digitalTime, 5u, 1u,
                                   expected.steerLeft ? 1 : 0};
        events[(*eventCount)++] = {digitalTime, 6u, 1u,
                                   expected.steerRight ? 1 : 0};
    }
    if (restoreMixedPedals) {
        const bool analogWins = AnalogGasWins(expected);
        const auto analogTime = static_cast<std::int32_t>(
                endTimeMs + (analogWins ? 2 : 1));
        const auto digitalTime = static_cast<std::int32_t>(
                endTimeMs + (analogWins ? 1 : 2));
        events[(*eventCount)++] = {analogTime, 2u, 2u, expected.gasValue};
        events[(*eventCount)++] = {digitalTime, 1u, 1u,
                                   expected.accelerate ? 1 : 0};
        events[(*eventCount)++] = {digitalTime, 3u, 1u, expected.brake ? 1 : 0};
    } else {
        const auto digitalTime = static_cast<std::int32_t>(nextTickTime);
        if (restoreAccelerate)
            events[(*eventCount)++] = {digitalTime, 1u, 1u, nextAccelerate ? 1 : 0};
        if (restoreBrake)
            events[(*eventCount)++] = {digitalTime, 3u, 1u, nextBrake ? 1 : 0};
    }
    return true;
}

}  // namespace forevervalidator::simulation::hip_search_detail

#undef FOREVERVALIDATOR_SEGMENT_HD
#endif
