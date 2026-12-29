#ifndef TMNF_REPLAY_CONTROL_PLAN_H
#define TMNF_REPLAY_CONTROL_PLAN_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include "format/replay/replay_ghost_trajectory.h"
#include "format/replay/replay_input_timeline.h"
#include "simulation/control/replay_control_timeline.h"
enum class ReplayControlPlanBuildResult {
    Success,
    InvalidRequest,
    TargetAllocationFailed,
    TargetTimeOutOfRange,
    NonFiniteTarget,
    TickReservationFailed,
    TickAllocationFailed,
    MissingComparisonTarget,
    MissingOutput,
};

struct ReplayControlPlanRequest {
    explicit ReplayControlPlanRequest(const ReplayInputTimeline &timeline)
        : inputTimeline(timeline) {}

    std::uint32_t controlTickMs = 0u;
    std::uint32_t requestedSamples = 0u;
    std::int32_t validationDurationMs = 0;
    std::uint32_t validationPrestartMs = 0u;
    std::uint32_t inputTimeBaseMs = 0u;
    ReplayRaceTransitionActions baseActions{};
    std::optional<std::int32_t> enableRaceSimulationAfterMs;
    std::optional<std::int32_t> establishRaceSpawnAtMs;
    bool appendUnobservedTrailingTick = false;
    std::optional<std::reference_wrapper<const ReplayGhostTrajectory>> trajectory;
    const ReplayInputTimeline &inputTimeline;

    bool IsInputOnlyValidation() const {
        return !trajectory.has_value() &&
               requestedSamples == 0u &&
               validationDurationMs >= 0;
    }
};

struct ReplayControlPlan {
    std::vector<ReplayControlTick> ticks;
    std::uint32_t comparisonTargetCount = 0u;
};

// The inputs held between two ticks of a plan, and which of the race's
// transitions are behind.
struct ReplayControlPlanState {
    bool raceRunning = false;
    bool accelerate = false;
    bool brake = false;
    bool steerRight = false;
    bool steerLeft = false;
    std::int32_t steerLeftTime = 0;
    std::int32_t steerRightTime = 0;
    std::int32_t steerTime = 0;
    forevervalidator::AnalogInputState steerValue = 0;
    std::int32_t accelerateTime = 0;
    std::int32_t brakeTime = 0;
    std::int32_t gasTime = 0;
    forevervalidator::AnalogInputState gasValue = 0;
    std::array<std::uint32_t,
               static_cast<std::size_t>(ReplayStuntInputAction::Count)>
            stuntInputLastChangeTimeMs{};
    bool previousRaceRunning = false;
    bool raceStartResetDone = false;
    bool raceSpawnEstablished = false;
};

// The state a plan of the request has before its tick at firstTickMs, from
// the events alone; `next` moves past the events the ticks before it take.
ReplayControlPlanState ReplayControlPlanStateBefore(
        const ReplayControlPlanRequest &request,
        std::uint32_t firstTickMs,
        const ReplayInputEvent *&next,
        const ReplayInputEvent *last);

// Appends the ticks from firstTickMs through lastTickMs of the request's plan
// to `out`, as BuildReplayControlPlan makes them for an input-only
// validation that ends at lastTickMs. `state` is the plan's before
// firstTickMs, and the events are those no earlier tick took.
void AppendReplayControlTicks(
        const ReplayControlPlanRequest &request,
        ReplayControlPlanState state,
        const ReplayInputEvent *next,
        const ReplayInputEvent *last,
        std::uint32_t firstTickMs,
        std::uint32_t lastTickMs,
        std::vector<ReplayControlTick> *out);

ReplayControlPlanBuildResult BuildReplayControlPlan(
        const ReplayControlPlanRequest &request,
        ReplayControlPlan *out);

#endif
