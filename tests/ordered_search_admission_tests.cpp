#include "simulation/backends/cuda/cuda_search_winner_selection.cuh"
#include "simulation/backends/ordered_search_admission.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <limits>

using forevervalidator::simulation::cuda_search_detail::DeviceSample;
using forevervalidator::simulation::ordered_search_admission::Improves;

namespace {

DeviceSample Sample(double score, std::uint32_t events,
                    double first = 0.0, double second = 0.0) {
    DeviceSample s{};
    s.valid = true;
    s.score = score;
    s.eventCount = events;
    s.scriptedObjectiveCount = 2u;
    s.objectiveScores[0] = first;
    s.objectiveScores[1] = second;
    return s;
}

bool Check(bool condition, const char *description) {
    if (!condition) std::cerr << description << '\n';
    return condition;
}

}  // namespace

int main() {
    const auto incumbent = Sample(3.0, 7u, 3.0, 4.0);
    const auto larger = Sample(4.0, 8u, 3.0, 8.0);
    const auto smaller = Sample(2.0, 8u, 2.0, 3.0);
    const auto shortEquivalent = Sample(3.0, 6u, 3.0, 4.0);
    const auto incomparable = Sample(9.0, 1u, 9.0, 1.0);
    auto malformed = Sample(3.0, 1u, 3.0, 4.0);
    malformed.scriptedObjectiveCount = 17u;
    auto nonfinite = shortEquivalent;
    nonfinite.objectiveScores[1] = std::numeric_limits<double>::quiet_NaN();

    bool ok = true;
    ok &= Check(Improves(larger, incumbent, true, false), "max score didn't improve");
    ok &= Check(Improves(smaller, incumbent, false, false), "min score didn't improve");
    ok &= Check(!Improves(larger, incumbent, false, false), "worse score accepted");
    ok &= Check(Improves(shortEquivalent, incumbent, true, false), "scalar input tie lost");
    ok &= Check(Improves(larger, incumbent, false, true), "Pareto improvement lost");
    ok &= Check(Improves(shortEquivalent, incumbent, false, true), "scripted input tie lost");
    ok &= Check(!Improves(incumbent, incumbent, false, true), "unchanged incumbent accepted");
    ok &= Check(!Improves(incomparable, incumbent, false, true), "incomparable accepted as better");
    ok &= Check(!Improves(malformed, incumbent, false, true), "invalid objective count accepted");
    ok &= Check(!Improves(nonfinite, incumbent, false, true), "unavailable objective accepted");
    ok &= Check(!Improves(DeviceSample{}, incumbent, true, false), "unscored attempt accepted");
    ok &= Check(Improves(incumbent, DeviceSample{}, true, false), "first scored attempt lost");

    const std::array<DeviceSample, 3> admittedOrder{incomparable, shortEquivalent, larger};
    std::uint32_t first = 0u;
    while (first < admittedOrder.size() &&
           !Improves(admittedOrder[first], incumbent, false, true)) ++first;
    ok &= Check(first == 1u, "causal pass selected a later better candidate");
    return ok ? 0 : 1;
}
