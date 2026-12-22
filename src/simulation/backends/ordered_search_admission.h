#ifndef FOREVERVALIDATOR_ORDERED_SEARCH_ADMISSION_H
#define FOREVERVALIDATOR_ORDERED_SEARCH_ADMISSION_H

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FV_ORDERED_ADMISSION_HD __host__ __device__
#else
#define FV_ORDERED_ADMISSION_HD
#endif

namespace forevervalidator::simulation::ordered_search_admission {

// Score and event-count order used when candidate admission changes a
// condition's reference. An equal-score shorter input list is an
// improvement, including fully equivalent multi-objective samples.
// Incomparable scripted samples are not improvements.
template <class Sample>
FV_ORDERED_ADMISSION_HD bool Improves(
        const Sample &candidate, const Sample &incumbent,
        bool maximize, bool scripted) {
    if (!candidate.valid) return false;
    if (!incumbent.valid) return true;
    if (!scripted) {
        if (candidate.score != incumbent.score) {
            return maximize ? candidate.score > incumbent.score
                            : candidate.score < incumbent.score;
        }
        return candidate.eventCount < incumbent.eventCount;
    }

    const std::uint32_t count = candidate.scriptedObjectiveCount;
    constexpr std::size_t capacity =
            sizeof(candidate.objectiveScores) / sizeof(candidate.objectiveScores[0]);
    if (count == 0u || count != incumbent.scriptedObjectiveCount ||
        count > capacity) return false;
    bool strictlyBetter = false;
    for (std::uint32_t i = 0u; i < count; ++i) {
        const double a = candidate.objectiveScores[i];
        const double b = incumbent.objectiveScores[i];
        if (!(a >= b)) return false;
        strictlyBetter = strictlyBetter || a > b;
    }
    return strictlyBetter || candidate.eventCount < incumbent.eventCount;
}

}  // namespace forevervalidator::simulation::ordered_search_admission

#undef FV_ORDERED_ADMISSION_HD

#endif
