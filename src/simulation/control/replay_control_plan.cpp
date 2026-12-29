#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include "simulation/control/replay_control_plan.h"
#include "engine/core/finite_values.h"
#include <new>
namespace {

using u32 = std::uint32_t;
using s32 = std::int32_t;

struct ReplayControlTimeline {
    u32 controlTickMs = 0u;
    u32 targetCount = 0u;
    const ReplayInputTimeline *inputTimeline = nullptr;
    s32 validationDurationMs = 0;
    u32 validationPrestartMs = 0u;
    u32 inputTimeBaseMs = 0u;
    ReplayRaceTransitionActions baseActions{};
    std::optional<s32> enableRaceSimulationAfterMs;
    std::optional<s32> establishRaceSpawnAtMs;
    bool appendUnobservedTrailingTick = false;
};

struct ReplayControlTarget {
    s32 timeMs = 0;
    std::optional<GmVec3> comparisonTarget;
};

using ReplayControlState = ReplayControlPlanState;

std::optional<std::size_t> StuntInputIndex(
        ReplayInputActionKind action) {
    switch (action) {
    case ReplayInputActionKind::SteerLeft:
        return static_cast<std::size_t>(
                ReplayStuntInputAction::SteerLeft);
    case ReplayInputActionKind::SteerRight:
        return static_cast<std::size_t>(
                ReplayStuntInputAction::SteerRight);
    case ReplayInputActionKind::Steer:
        return static_cast<std::size_t>(ReplayStuntInputAction::Steer);
    case ReplayInputActionKind::Accelerate:
        return static_cast<std::size_t>(
                ReplayStuntInputAction::Accelerate);
    case ReplayInputActionKind::Brake:
        return static_cast<std::size_t>(ReplayStuntInputAction::Brake);
    case ReplayInputActionKind::Gas:
        return static_cast<std::size_t>(ReplayStuntInputAction::Gas);
    default:
        return std::nullopt;
    }
}

void AddScriptInput(ReplayScriptInputs &inputs,
                    const ReplayInputEvent &event) {
    const auto add = [&](ReplayScriptInputKind kind, std::int32_t value) {
        inputs.Add({kind, value});
    };
    const std::int32_t active = event.value.IsActive() ? 1 : 0;
    switch (event.action) {
    case ReplayInputActionKind::Accelerate:
        return add(ReplayScriptInputKind::Accelerate, active);
    case ReplayInputActionKind::Gas:
        return add(ReplayScriptInputKind::Gas, event.value.AnalogValue());
    case ReplayInputActionKind::Brake:
        return add(ReplayScriptInputKind::Brake, active);
    case ReplayInputActionKind::Steer:
        return add(ReplayScriptInputKind::Steer, event.value.AnalogValue());
    case ReplayInputActionKind::SteerLeft:
        return add(ReplayScriptInputKind::SteerLeft, active);
    case ReplayInputActionKind::SteerRight:
        return add(ReplayScriptInputKind::SteerRight, active);
    case ReplayInputActionKind::Horn:
        return add(ReplayScriptInputKind::Horn, active);
    case ReplayInputActionKind::TMUnlimiterKey1:
        return add(ReplayScriptInputKind::TMUnlimiterKey1, active);
    case ReplayInputActionKind::TMUnlimiterKey2:
        return add(ReplayScriptInputKind::TMUnlimiterKey2, active);
    case ReplayInputActionKind::Respawn:
        return add(ReplayScriptInputKind::Respawn, active);
    default: return;
    }
}

void ApplyEvent(ReplayControlState &state, const ReplayInputEvent &event) {
    const bool active = event.value.IsActive();
    const s32 time = static_cast<s32>(event.timeMs);
    const std::optional<std::size_t> stuntInputIndex =
            StuntInputIndex(event.action);
    if (stuntInputIndex.has_value()) {
        state.stuntInputLastChangeTimeMs[*stuntInputIndex] = event.timeMs;
    }
    switch (event.action) {
    case ReplayInputActionKind::Accelerate:
        state.accelerate = active;
        state.accelerateTime = time;
        break;
    case ReplayInputActionKind::Gas:
        state.gasValue = event.value.AnalogValue();
        state.gasTime = time;
        break;
    case ReplayInputActionKind::Brake:
        state.brake = active;
        state.brakeTime = time;
        break;
    case ReplayInputActionKind::Steer:
        state.steerValue = event.value.AnalogValue();
        state.steerTime = time;
        break;
    case ReplayInputActionKind::SteerLeft:
        state.steerLeft = active;
        state.steerLeftTime = time;
        break;
    case ReplayInputActionKind::SteerRight:
        state.steerRight = active;
        state.steerRightTime = time;
        break;
    case ReplayInputActionKind::RaceRunning:
        state.raceRunning = active;
        break;
    case ReplayInputActionKind::Respawn:
    case ReplayInputActionKind::Horn:
    case ReplayInputActionKind::TMUnlimiterKey1:
    case ReplayInputActionKind::TMUnlimiterKey2:
        break;
    case ReplayInputActionKind::FinishLine:
    case ReplayInputActionKind::Unmapped:
    default:
        break;
    }
}

ReplayStuntInputState StuntInputStateFromControlState(
        const ReplayControlState &state,
        const ReplayControlTimeline &timeline) {
    ReplayStuntInputState result;
    for (std::size_t index = 0u;
         index < result.lastChangeTimeMs.size();
         ++index) {
        const u32 inputTime = state.stuntInputLastChangeTimeMs[index];
        const std::uint64_t translated =
                static_cast<std::uint64_t>(timeline.validationPrestartMs) +
                inputTime;
        if (translated <= timeline.inputTimeBaseMs) {
            result.lastChangeTimeMs[index] = 0u;
            continue;
        }
        const std::uint64_t simulationTime =
                translated - timeline.inputTimeBaseMs;
        result.lastChangeTimeMs[index] = simulationTime <= UINT32_MAX
                ? static_cast<u32>(simulationTime)
                : UINT32_MAX;
    }
    return result;
}

ReplayVehicleControlState ControlsFromState(const ReplayControlState &state) {
    float steering = 0.0f;
    const s32 digitalSteerTime = ((state.steerLeftTime) > (state.steerRightTime) ? (state.steerLeftTime) : (state.steerRightTime));
    const bool analogSteeringWins =
            state.steerTime > digitalSteerTime ||
            (state.steerTime == digitalSteerTime &&
             !state.steerLeft && !state.steerRight &&
             std::abs(state.steerValue) > 655);
    if (analogSteeringWins) {
        steering = static_cast<float>(state.steerValue) /
                static_cast<float>(forevervalidator::kAnalogInputScale);
    } else if (state.steerLeft) {
        steering = -1.0f;
    } else if (state.steerRight) {
        steering = 1.0f;
    }

    float lowSpeedGateA = 0.0f;
    float lowSpeedGateB = 0.0f;
    const s32 digitalGateTime = ((state.accelerateTime) > (state.brakeTime) ? (state.accelerateTime) : (state.brakeTime));
    const bool analogGasWins =
            state.gasTime > digitalGateTime ||
            (state.gasTime == digitalGateTime &&
             !state.accelerate && !state.brake);
    if (analogGasWins) {
        if (state.gasValue <= -19661) {
            lowSpeedGateA = 1.0f;
        } else if (state.gasValue >= 19661) {
            lowSpeedGateB = 1.0f;
        }
    } else {
        lowSpeedGateA = state.accelerate ? 1.0f : 0.0f;
        lowSpeedGateB = state.brake ? 1.0f : 0.0f;
    }

    return {lowSpeedGateA, lowSpeedGateB, steering};
}

bool AtOrAfter(s32 timeMs, const std::optional<s32> &thresholdMs) {
    return thresholdMs.has_value() && timeMs >= *thresholdMs;
}

bool TargetsAreOrdered(const std::vector<ReplayControlTarget> &targets) {
    for (std::size_t i = 1u; i < targets.size(); ++i) {
        if (targets[i].timeMs < targets[i - 1u].timeMs) {
            return false;
        }
    }
    return true;
}

bool TargetIsFinite(const ReplayControlTarget &target) {
    return !target.comparisonTarget.has_value() ||
           FiniteValues::IsFinite(*target.comparisonTarget);
}

std::optional<s32> RaceSpawnMs(const ReplayControlTimeline &timeline) {
    return timeline.establishRaceSpawnAtMs.has_value()
            ? timeline.establishRaceSpawnAtMs
            : timeline.enableRaceSimulationAfterMs;
}

// The race time events are taken up to at a tick.
u32 InputSampleTime(const ReplayControlTimeline &timeline, u32 tickMs) {
    return timeline.inputTimeBaseMs - timeline.validationPrestartMs + tickMs;
}

// Makes `tick` the plan's at timeMs: takes the events up to it off `next` and
// leaves `state` as the next tick finds it. Observation is the caller's, and
// the tick has no script inputs yet.
void TakeTick(const ReplayControlTimeline &timeline,
              u32 timeMs,
              ReplayControlState &state,
              const ReplayInputEvent *&next,
              const ReplayInputEvent *last,
              ReplayControlTick &tick) {
    const u32 inputSampleTime = InputSampleTime(timeline, timeMs);
    u32 respawnEventCount = 0u;
    bool finishRace = false;
    for (; next != last && next->timeMs <= inputSampleTime; ++next) {
        const ReplayInputEvent &event = *next;
        if (event.action == ReplayInputActionKind::Respawn &&
            state.raceRunning && event.value.IsActive()) {
            ++respawnEventCount;
        }
        if (event.action == ReplayInputActionKind::FinishLine &&
            event.value.IsCanonicalPress()) {
            finishRace = true;
        }
        ApplyEvent(state, event);
        AddScriptInput(tick.scriptInputs, event);
    }

    ReplayRaceTransitionActions actions = timeline.baseActions;
    actions.finishRace = finishRace;
    if (!state.raceSpawnEstablished &&
        AtOrAfter(static_cast<s32>(timeMs), RaceSpawnMs(timeline))) {
        actions.establishRaceSpawn = true;
        state.raceSpawnEstablished = true;
    }
    if (AtOrAfter(static_cast<s32>(timeMs), timeline.enableRaceSimulationAfterMs)) {
        actions.enableRaceSimulation = true;
        actions.respawnAtCheckpointCount = respawnEventCount;
        if (!state.raceStartResetDone &&
            !state.previousRaceRunning &&
            state.raceRunning) {
            actions.resetAtRaceStart = true;
            state.raceStartResetDone = true;
        }
    }
    state.previousRaceRunning = state.raceRunning;

    tick.periodMs = timeline.controlTickMs;
    tick.timeMs = timeMs;
    tick.actions = actions;
    tick.controls = ControlsFromState(state);
    tick.stuntsInput = StuntInputStateFromControlState(state, timeline);
}

// (one at a time, compilers copy this size with an instruction that is slow
// to start)
void CopyTick(const ReplayControlTick &from, ReplayControlTick *to) {
    static_assert(std::is_trivially_copyable<ReplayControlTick>::value,
                  "a tick is copied as bytes");
    constexpr std::size_t part = 32u;
    const auto *const source = reinterpret_cast<const unsigned char *>(&from);
    auto *const target = reinterpret_cast<unsigned char *>(to);
    std::size_t copied = 0u;
    for (; copied + part <= sizeof(ReplayControlTick); copied += part) {
        std::memcpy(target + copied, source + copied, part);
    }
    std::memcpy(target + copied, source + copied, sizeof(ReplayControlTick) % part);
}

ReplayControlTimeline TimelineOf(const ReplayControlPlanRequest &request) {
    ReplayControlTimeline timeline;
    timeline.controlTickMs = request.controlTickMs;
    timeline.inputTimeline = &request.inputTimeline;
    timeline.validationDurationMs = request.validationDurationMs;
    timeline.validationPrestartMs = request.validationPrestartMs;
    timeline.inputTimeBaseMs = request.inputTimeBaseMs;
    timeline.baseActions = request.baseActions;
    timeline.enableRaceSimulationAfterMs = request.enableRaceSimulationAfterMs;
    timeline.establishRaceSpawnAtMs = request.establishRaceSpawnAtMs;
    timeline.appendUnobservedTrailingTick =
            request.appendUnobservedTrailingTick;
    return timeline;
}

ReplayControlPlanBuildResult BuildTimelinePlan(
        const ReplayControlTimeline &timeline,
        const std::vector<ReplayControlTarget> &targets,
        ReplayControlPlan *out) {
    if (out == nullptr || targets.empty()) {
        return ReplayControlPlanBuildResult::MissingOutput;
    }
    out->ticks.clear();
    out->comparisonTargetCount = 0u;

    ReplayControlState state;
    const ReplayInputEvent *event = nullptr;
    const ReplayInputEvent *lastEvent = nullptr;
    if (timeline.inputTimeline != nullptr) {
        event = timeline.inputTimeline->Events().data();
        lastEvent = event + timeline.inputTimeline->EventCount();
    }
    std::size_t endpointCursor = 0u;
    s32 finalTarget = targets.back().timeMs;
    std::optional<s32> finalObservationTickMs;
    if (timeline.validationDurationMs >= 0) {
        finalObservationTickMs =
                static_cast<s32>(timeline.validationPrestartMs) +
                timeline.validationDurationMs;
        if (finalTarget < *finalObservationTickMs) {
            finalTarget = *finalObservationTickMs;
        }
    }

    const u32 capacity =
            static_cast<u32>(finalTarget /
                             static_cast<s32>(timeline.controlTickMs)) +
            1u;
    try {
        out->ticks.reserve(capacity);
    } catch (const std::bad_alloc &) {
        return ReplayControlPlanBuildResult::TickReservationFailed;
    }

    for (s32 timeMs = static_cast<s32>(timeline.controlTickMs);
         timeMs <= finalTarget;
         timeMs += static_cast<s32>(timeline.controlTickMs)) {
        while (endpointCursor + 1u < targets.size() &&
               targets[endpointCursor].timeMs < timeMs) {
            ++endpointCursor;
        }
        const ReplayControlTarget *endpoint = nullptr;
        if (endpointCursor < targets.size() &&
            targets[endpointCursor].timeMs == timeMs) {
            endpoint = &targets[endpointCursor];
            ++endpointCursor;
        }
        const bool forceObservation =
                endpoint == nullptr &&
                finalObservationTickMs.has_value() &&
                timeMs == *finalObservationTickMs;

        ReplayControlTick tick;
        TakeTick(timeline, static_cast<u32>(timeMs), state, event, lastEvent, tick);
        tick.observe = endpoint != nullptr || forceObservation;
        if (endpoint != nullptr) {
            tick.comparisonTarget = endpoint->comparisonTarget;
            ++out->comparisonTargetCount;
        }
        try {
            out->ticks.push_back(std::move(tick));
        } catch (const std::bad_alloc &) {
            return ReplayControlPlanBuildResult::TickAllocationFailed;
        }
    }

    if (timeline.appendUnobservedTrailingTick) {
        if (out->ticks.empty()) {
            return ReplayControlPlanBuildResult::MissingComparisonTarget;
        }
        ReplayControlTick trailing = out->ticks.back();
        constexpr u32 maxTickTime =
                static_cast<u32>(std::numeric_limits<s32>::max());
        if (trailing.periodMs > maxTickTime ||
            trailing.timeMs > maxTickTime - trailing.periodMs) {
            return ReplayControlPlanBuildResult::TargetTimeOutOfRange;
        }
        trailing.timeMs += trailing.periodMs;
        trailing.observe = false;
        trailing.comparisonTarget.reset();
        trailing.scriptInputs = {};
        trailing.actions.establishRaceSpawn = false;
        trailing.actions.resetAtRaceStart = false;
        trailing.actions.finishRace = false;
        trailing.actions.respawnAtCheckpointCount = 0u;
        try {
            out->ticks.push_back(std::move(trailing));
        } catch (const std::bad_alloc &) {
            return ReplayControlPlanBuildResult::TickAllocationFailed;
        }
    }

    if (out->comparisonTargetCount != timeline.targetCount) {
        return ReplayControlPlanBuildResult::MissingComparisonTarget;
    }
    return ReplayControlPlanBuildResult::Success;
}

}  // namespace

ReplayControlPlanState ReplayControlPlanStateBefore(
        const ReplayControlPlanRequest &request,
        std::uint32_t firstTickMs,
        const ReplayInputEvent *&next,
        const ReplayInputEvent *last) {
    const ReplayControlTimeline timeline = TimelineOf(request);
    const u32 periodMs = timeline.controlTickMs;
    ReplayControlPlanState state;
    // Only a tick that takes events changes anything but the clock.
    while (next != last) {
        // the first tick whose sample time reaches the event
        u32 tickMs = periodMs;
        const u32 firstSampleTime = InputSampleTime(timeline, periodMs);
        if (next->timeMs > firstSampleTime) {
            const u32 periods =
                    (next->timeMs - firstSampleTime + periodMs - 1u) / periodMs;
            tickMs += periods * periodMs;
        }
        if (tickMs >= firstTickMs) break;
        const bool wasRunning = state.raceRunning;
        const u32 sampleTime = InputSampleTime(timeline, tickMs);
        for (; next != last && next->timeMs <= sampleTime; ++next) {
            ApplyEvent(state, *next);
        }
        if (!wasRunning && state.raceRunning &&
            AtOrAfter(static_cast<s32>(tickMs),
                      timeline.enableRaceSimulationAfterMs)) {
            state.raceStartResetDone = true;
        }
    }
    state.previousRaceRunning = state.raceRunning;
    state.raceSpawnEstablished = firstTickMs > periodMs &&
            AtOrAfter(static_cast<s32>(firstTickMs - periodMs),
                      RaceSpawnMs(timeline));
    return state;
}

void WriteReplayControlTicks(
        const ReplayControlPlanRequest &request,
        ReplayControlPlanState state,
        const ReplayInputEvent *next,
        const ReplayInputEvent *last,
        std::uint32_t firstTickMs,
        std::uint32_t lastTickMs,
        std::vector<ReplayControlTick> *out) {
    static_assert(std::is_trivially_copyable<ReplayControlTick>::value,
                  "many ticks are copied at a time");
    if (firstTickMs > lastTickMs) {
        out->clear();
        return;
    }
    const ReplayControlTimeline timeline = TimelineOf(request);
    const u32 periodMs = timeline.controlTickMs;
    out->resize((lastTickMs - firstTickMs) / periodMs + 1u);
    ReplayControlTick *tick = out->data();
    bool isBlank = false;
    for (u32 timeMs = firstTickMs; timeMs <= lastTickMs;) {
        if (!isBlank) *tick = ReplayControlTick{};
        isBlank = false;
        TakeTick(timeline, timeMs, state, next, last, *tick);
        const bool steady = state.raceSpawnEstablished &&
                AtOrAfter(static_cast<s32>(timeMs),
                          timeline.enableRaceSimulationAfterMs);
        const ReplayControlTick &taken = *tick++;
        timeMs += periodMs;
        if (!steady || timeMs > lastTickMs) continue;
        // Until the next event the ticks differ in their time alone.
        const u32 ticksLeft = (lastTickMs - timeMs) / periodMs + 1u;
        u32 heldCount = ticksLeft;
        if (next != last) {
            const u32 firstSampleTime = InputSampleTime(timeline, timeMs);
            const u32 untilEvent = next->timeMs <= firstSampleTime
                    ? 0u
                    : (next->timeMs - firstSampleTime - 1u) / periodMs + 1u;
            heldCount = std::min(heldCount, untilEvent);
        }
        CopyTick(taken, tick);
        ReplayScriptInputs &inputs = tick->scriptInputs;
        for (; inputs.count != 0u; --inputs.count) {
            inputs.inputs[inputs.count - 1u] = {};
        }
        tick->actions.establishRaceSpawn = false;
        tick->actions.resetAtRaceStart = false;
        tick->actions.finishRace = false;
        tick->actions.respawnAtCheckpointCount = 0u;
        // (and the tick that takes that event starts as one of them)
        isBlank = heldCount < ticksLeft;
        const u32 madeCount = heldCount + (isBlank ? 1u : 0u);
        for (u32 count = 1u; count < madeCount;) {
            const u32 more = std::min(count, madeCount - count);
            // (std::copy looks for a single one, and copies it slowly)
            std::memcpy(static_cast<void *>(tick + count), tick,
                        more * sizeof(ReplayControlTick));
            count += more;
        }
        for (u32 index = 0u; index < heldCount; ++index, timeMs += periodMs) {
            tick[index].timeMs = timeMs;
        }
        tick += heldCount;
    }
    out->back().observe = true;
}

ReplayControlPlanBuildResult BuildReplayControlPlan(
        const ReplayControlPlanRequest &request,
        ReplayControlPlan *out) {
    const bool inputOnlyValidation = request.IsInputOnlyValidation();
    if (out == nullptr ||
        request.controlTickMs == 0u ||
        (!inputOnlyValidation &&
         (!request.trajectory.has_value() ||
          request.trajectory->get().Empty() ||
          request.requestedSamples == 0u ||
          request.requestedSamples >
                  request.trajectory->get().SampleCount()))) {
        return ReplayControlPlanBuildResult::InvalidRequest;
    }
    const u32 targetCount =
            inputOnlyValidation ? 1u : request.requestedSamples;

    ReplayControlTimeline timeline = TimelineOf(request);
    timeline.targetCount = targetCount;

    std::vector<ReplayControlTarget> targets;
    try {
        targets.resize(targetCount);
    } catch (const std::bad_alloc &) {
        return ReplayControlPlanBuildResult::TargetAllocationFailed;
    }

    if (inputOnlyValidation) {
        targets[0].timeMs =
                static_cast<s32>(request.validationPrestartMs) +
                request.validationDurationMs;
    } else {
        for (u32 i = 0u; i < targetCount; ++i) {
            const std::size_t sampleIndex = static_cast<std::size_t>(i);
            const std::size_t sampleTimeMs =
                    request.trajectory->get().SampleTimeMs(sampleIndex);
            const std::uint64_t compareClockTime =
                    static_cast<std::uint64_t>(request.validationPrestartMs) +
                    sampleTimeMs;
            if (sampleTimeMs >
                        static_cast<std::size_t>(
                                std::numeric_limits<s32>::max()) ||
                compareClockTime >
                        static_cast<std::uint64_t>(
                                std::numeric_limits<s32>::max())) {
                return ReplayControlPlanBuildResult::TargetTimeOutOfRange;
            }
            targets[i].timeMs = static_cast<s32>(compareClockTime);
            targets[i].comparisonTarget =
                    request.trajectory->get().PositionAt(sampleIndex);
        }
    }

    if (!TargetsAreOrdered(targets)) {
        return ReplayControlPlanBuildResult::TargetTimeOutOfRange;
    }
    for (const ReplayControlTarget &target : targets) {
        if (!TargetIsFinite(target)) {
            return ReplayControlPlanBuildResult::NonFiniteTarget;
        }
    }
    return BuildTimelinePlan(timeline, targets, out);
}
