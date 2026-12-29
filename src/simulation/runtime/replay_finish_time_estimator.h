#ifndef TMNF_REPLAY_FINISH_TIME_ESTIMATOR_H
#define TMNF_REPLAY_FINISH_TIME_ESTIMATOR_H

#include <cstdint>
#include <functional>
#include <optional>

#include <forevervalidator/finish_time.h>

struct ReplayFinishSubstep {
    std::uint32_t tickTimeMs = 0u;
    std::uint32_t tickPeriodMs = 0u;
    double substepStartSeconds = 0.0;
    float substepDurationSeconds = 0.0f;
};

using ReplayFinishProbe = std::function<bool(float)>;

// None as soon as it is known to be later than latestNs.
std::optional<forevervalidator::FinishTimeEstimate>
RefineReplayFinishTime(
        const ReplayFinishSubstep &substep,
        const ReplayFinishProbe &probe,
        std::optional<std::uint64_t> latestNs = std::nullopt);

// The race was over before the tick's first substep: a finish that moves had
// come to the car.
std::optional<forevervalidator::FinishTimeEstimate>
ReplayFinishTimeAtTickStart(std::uint32_t tickTimeMs);

#endif
