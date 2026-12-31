// Generated from src/simulation/backends/cuda/cuda_search_winner_selection.cuh by tools/hipify_backend.py. Do not edit.
#ifndef FOREVERVALIDATOR_HIP_SEARCH_WINNER_SELECTION_CUH
#define FOREVERVALIDATOR_HIP_SEARCH_WINNER_SELECTION_CUH

#include "simulation/backends/scripted_lines.h"

#include <cstdint>

#if defined(__HIPCC__)
#define FOREVERVALIDATOR_WINNER_HD __host__ __device__
#else
#define FOREVERVALIDATOR_WINNER_HD
#endif

namespace forevervalidator::simulation::hip_search_detail {

constexpr std::uint32_t InvalidCandidateSlot = UINT32_MAX;

struct DeviceSample {
    double score = 0.0;
    double timeMs = 0.0;
    double detail0 = 0.0;
    double detail1 = 0.0;
    std::uint64_t candidateId = 0u;
    std::uint64_t logicalOrder = UINT64_MAX;
    std::uint32_t candidateSlot = InvalidCandidateSlot;
    std::uint32_t evaluationTick = 0u;
    std::uint32_t eventCount = UINT32_MAX;
    bool valid = false;
    bool mutation = false;
    bool preciseFinish = false;
    std::uint32_t scriptedObjectiveCount = 0u;
    // (the first scriptedObjectiveCount: not cleared, as every judged tick of
    // every attempt makes a sample; lines beyond them: scripted_lines.h)
    double objectiveScores[16];
    double metricValues[16];
};

// Where the attempts' rows of a Custom target's lines beyond the sample's own
// lie (scripted_lines.h; null: it has none).
struct MoreScriptedRows {
    const std::uint64_t *attempts = nullptr;
    const std::uint64_t *incumbent = nullptr;
    std::uint32_t stride = 0u;
    FOREVERVALIDATOR_WINNER_HD const std::uint64_t *Of(const DeviceSample &sample) const {
        return attempts == nullptr ? nullptr
                : sample.candidateSlot == InvalidCandidateSlot ? incumbent
                : attempts + static_cast<std::size_t>(sample.candidateSlot) * stride;
    }
};

FOREVERVALIDATOR_WINNER_HD inline bool StrictlyDominates(
        const DeviceSample &candidate,
        const DeviceSample &incumbent,
        const std::uint64_t *candidateRows = nullptr,
        const std::uint64_t *incumbentRows = nullptr) {
    if (!candidate.valid) return false;
    if (!incumbent.valid) return true;
    if (candidate.scriptedObjectiveCount == 0u ||
        candidate.scriptedObjectiveCount !=
                incumbent.scriptedObjectiveCount) return false;
    bool better = false;
    const std::uint32_t more = scripted_lines::More(candidate.scriptedObjectiveCount);
    for (std::uint32_t i = 0u;
         i < scripted_lines::InSample(candidate.scriptedObjectiveCount); ++i) {
        if (candidate.objectiveScores[i] < incumbent.objectiveScores[i]) {
            return false;
        }
        better = better ||
                candidate.objectiveScores[i] > incumbent.objectiveScores[i];
    }
    if (more != 0u && !scripted_lines::NoWorse(candidateRows, incumbentRows, more, &better)) return false;
    return better;
}

struct BetterSample {
    bool maximize = false;

    FOREVERVALIDATOR_WINNER_HD DeviceSample operator()(
            const DeviceSample &left,
            const DeviceSample &right) const {
        if (left.valid != right.valid) {
            return left.valid ? left : right;
        }
        if (!left.valid) {
            return left;
        }
        if (left.score != right.score) {
            if (maximize) {
                return left.score > right.score ? left : right;
            }
            return left.score < right.score ? left : right;
        }
        if (left.eventCount != right.eventCount) {
            return left.eventCount < right.eventCount ? left : right;
        }
        return left.logicalOrder <= right.logicalOrder ? left : right;
    }
};

FOREVERVALIDATOR_WINNER_HD inline bool StrictlyBetter(
        const DeviceSample &candidate,
        const DeviceSample &incumbent,
        bool maximize) {
    if (!candidate.valid) {
        return false;
    }
    if (!incumbent.valid) {
        return true;
    }
    if (candidate.score != incumbent.score) {
        return maximize ? candidate.score > incumbent.score
                        : candidate.score < incumbent.score;
    }
    return candidate.eventCount < incumbent.eventCount;
}

}  // namespace forevervalidator::simulation::hip_search_detail

#undef FOREVERVALIDATOR_WINNER_HD

#endif
