#include <forevervalidator/json.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <optional>
#include <string>

#include "simulation/runtime/replay_finish_time_estimator.h"

namespace {

constexpr std::uint64_t NanosecondsPerMillisecond = 1000000u;

bool Contains(const forevervalidator::FinishTimeEstimate &estimate,
              std::uint64_t transitionNs) {
    return estimate.IsValid() &&
           estimate.lowerBoundNs < transitionNs &&
           transitionNs <= estimate.upperBoundNs;
}

bool IsInsideRegisteredTick(
        const forevervalidator::FinishTimeEstimate &estimate,
        std::uint32_t tickTimeMs,
        std::uint32_t tickPeriodMs) {
    const std::uint64_t tickStartNs =
            static_cast<std::uint64_t>(tickTimeMs) *
            NanosecondsPerMillisecond;
    const std::uint64_t tickEndNs =
            static_cast<std::uint64_t>(
                    tickTimeMs + tickPeriodMs) *
            NanosecondsPerMillisecond;
    return tickStartNs < estimate.estimatedNs &&
           estimate.estimatedNs <= tickEndNs;
}

bool TestInteriorTransition() {
    const ReplayFinishSubstep substep{1010u, 10u, 0.003, 0.002f};
    constexpr std::uint64_t transitionNs = 1014234567u;
    const double substepStartNs = 1013000000.0;
    const auto estimate = RefineReplayFinishTime(
            substep,
            [&](float dt) {
                const double absoluteNs =
                        substepStartNs +
                        static_cast<double>(dt) * 1000000000.0;
                return absoluteNs >=
                       static_cast<double>(transitionNs);
            });
    return estimate.has_value() && Contains(*estimate, transitionNs) &&
           IsInsideRegisteredTick(
                   *estimate, substep.tickTimeMs,
                   substep.tickPeriodMs);
}

bool TestExactSubstepFinish() {
    const ReplayFinishSubstep substep{20u, 10u, 0.0, 0.01f};
    const double exactEnd =
            20000000.0 +
            static_cast<double>(substep.substepDurationSeconds) *
                    1000000000.0;
    const auto estimate = RefineReplayFinishTime(
            substep,
            [&](float dt) {
                return dt >= substep.substepDurationSeconds;
            });
    return estimate.has_value() && estimate->IsValid() &&
           estimate->lowerBoundNs <
                   static_cast<std::uint64_t>(std::ceil(exactEnd)) &&
           static_cast<std::uint64_t>(std::ceil(exactEnd)) <=
                   estimate->upperBoundNs &&
           IsInsideRegisteredTick(
                   *estimate, substep.tickTimeMs,
                   substep.tickPeriodMs);
}

bool TestRegisteredTickStartsSimulatedInterval() {
    const ReplayFinishSubstep substep{
            29580u, 10u, 0.0, 0.01f};
    const auto estimate = RefineReplayFinishTime(
            substep,
            [](float dt) {
                return dt >= 0.005f;
            });
    return estimate.has_value() &&
           estimate->IsValid() &&
           IsInsideRegisteredTick(
                   *estimate, substep.tickTimeMs,
                   substep.tickPeriodMs);
}

bool TestNonFinish() {
    const ReplayFinishSubstep substep{10u, 10u, 0.0, 0.01f};
    return !RefineReplayFinishTime(
                    substep, [](float) { return false; })
                    .has_value();
}

bool TestBoundaryAndRepeatedRuns() {
    const ReplayFinishSubstep substep{
            100u, 10u, 0.00000000025, 0.000000004f};
    const auto run = [&]() {
        return RefineReplayFinishTime(
                substep,
                [](float dt) { return dt >= 2.0e-9f; });
    };
    const auto first = run();
    if (!first.has_value() || !first->IsValid()) {
        return false;
    }
    for (int runIndex = 0; runIndex < 32; ++runIndex) {
        if (run() != first) {
            return false;
        }
    }
    return true;
}

// With a latest time: the same estimate up to it, none after it. The probe is
// one that does not answer in order around the transition.
bool TestLatestTime() {
    std::uint32_t random = 1u;
    const auto next = [&random]() {
        random = random * 1664525u + 1013904223u;
        return random >> 8u;
    };
    for (int run = 0; run < 20000; ++run) {
        const ReplayFinishSubstep substep{
                1000u, 10u, 0.0001 * (next() % 90u),
                0.0001f * static_cast<float>(1u + next() % 50u)};
        const float transition = substep.substepDurationSeconds *
                static_cast<float>(next() % 1000u) / 1000.0f;
        const std::uint32_t salt = next();
        const auto probe = [&](float dt) {
            const float off = dt - transition;
            if (dt < substep.substepDurationSeconds && std::fabs(off) < 2.0e-7f) {
                const auto step = static_cast<std::uint32_t>(
                        (off + 1.0e-3f) * 1.0e9f);
                return ((step * 2654435761u + salt) >> 13u) % 2u == 0u;
            }
            return off >= 0.0f;
        };
        const auto whole = RefineReplayFinishTime(substep, probe);
        if (!whole.has_value()) {
            return false;
        }
        const std::uint64_t spread = std::uint64_t{1u} << (next() % 23u);
        const std::uint64_t latest =
                whole->upperBoundNs + next() % (2u * spread) - spread;
        const auto limited = RefineReplayFinishTime(substep, probe, latest);
        if (whole->upperBoundNs <= latest ? limited != whole
                                          : limited.has_value() && limited != whole) {
            return false;
        }
    }
    const ReplayFinishSubstep substep{1000u, 10u, 0.0, 0.01f};
    int probes = 0;
    const auto count = [&probes](float dt) {
        ++probes;
        return dt >= 0.005f;
    };
    return !RefineReplayFinishTime(substep, count, 1000000000u).has_value() &&
           probes == 0 &&
           !RefineReplayFinishTime(substep, count, 1001000000u).has_value() &&
           probes <= 4;
}

bool TestSerialization() {
    forevervalidator::ValidationReport report;
    report.replay.name = "finish-time";
    report.simulation.raceCompleted = true;
    report.simulation.raceTimeMs = 123;
    report.simulation.raceTime =
            forevervalidator::FinishTimeEstimate{
                    123456788u, 123456789u, 123456789u};
    const auto serialized =
            forevervalidator::SerializeValidationReport(report);
    if (!serialized.HasValue()) {
        return false;
    }
    const std::string &json = serialized.Value();
    return json.find("\"race_time_ns\":123456789") !=
                   std::string::npos &&
           json.find(
                   "\"race_time_bracket_ns\":{\"lower_exclusive\":"
                   "123456788,\"upper_inclusive\":123456789}") !=
                   std::string::npos;
}

}  // namespace

int main() {
    if (!TestInteriorTransition()) {
        std::cerr << "interior transition bracket failed\n";
        return 1;
    }
    if (!TestExactSubstepFinish()) {
        std::cerr << "exact-substep transition bracket failed\n";
        return 1;
    }
    if (!TestRegisteredTickStartsSimulatedInterval()) {
        std::cerr << "registered tick did not start finish interval\n";
        return 1;
    }
    if (!TestNonFinish()) {
        std::cerr << "non-finish was assigned a finish bracket\n";
        return 1;
    }
    if (!TestBoundaryAndRepeatedRuns()) {
        std::cerr << "boundary or repeated-run determinism failed\n";
        return 1;
    }
    if (!TestLatestTime()) {
        std::cerr << "a latest time changed an estimate up to it\n";
        return 1;
    }
    if (!TestSerialization()) {
        std::cerr << "nanosecond serialization failed\n";
        return 1;
    }
    return 0;
}
