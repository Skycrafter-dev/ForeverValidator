#ifndef FOREVERVALIDATOR_ORDERED_SEARCH_ADMISSION_H
#define FOREVERVALIDATOR_ORDERED_SEARCH_ADMISSION_H

#include "simulation/backends/scripted_lines.h"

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
// Incomparable scripted samples are not improvements. The rows: what the
// samples have beyond their own lines (scripted_lines.h).
template <class Sample>
FV_ORDERED_ADMISSION_HD bool Improves(
        const Sample &candidate, const Sample &incumbent,
        bool maximize, bool scripted,
        const std::uint64_t *candidateRows = nullptr, const std::uint64_t *incumbentRows = nullptr) {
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
    static_assert(capacity == scripted_lines::Kept);
    if (count == 0u || count != incumbent.scriptedObjectiveCount) return false;
    bool strictlyBetter = false;
    for (std::uint32_t i = 0u; i < scripted_lines::InSample(count); ++i) {
        const double a = candidate.objectiveScores[i];
        const double b = incumbent.objectiveScores[i];
        if (!(a >= b)) return false;
        strictlyBetter = strictlyBetter || a > b;
    }
    const std::uint32_t more = scripted_lines::More(count);
    if (more != 0u && !scripted_lines::NoWorse(candidateRows, incumbentRows, more, &strictlyBetter)) return false;
    return strictlyBetter || candidate.eventCount < incumbent.eventCount;
}

}  // namespace forevervalidator::simulation::ordered_search_admission

#undef FV_ORDERED_ADMISSION_HD

#endif
