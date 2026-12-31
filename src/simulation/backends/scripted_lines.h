#ifndef FOREVERVALIDATOR_SCRIPTED_LINES_H
#define FOREVERVALIDATOR_SCRIPTED_LINES_H

#include <forevervalidator/experimental/temporal_history.h>

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FV_SCRIPTED_LINES_HD __host__ __device__ inline
#else
#define FV_SCRIPTED_LINES_HD inline
#endif

// A Custom target may have as many lines as its programs have room for. The
// first Kept lie in the evaluator's scriptedObjectives, and their bests in the
// attempt's sample. Each later one takes a place at the end of
// scriptedInstructions (they grow towards the programs), and its best is a row
// of its own behind what the attempt's programs remember (TemporalHistory).
namespace forevervalidator::simulation::scripted_lines {

constexpr std::uint32_t Kept = 16u;
// (a row: the line's best score, its value there, and the value at the tick at hand)
constexpr std::uint32_t RowWords = 3u;

FV_SCRIPTED_LINES_HD std::uint32_t More(std::uint32_t lines) { return lines > Kept ? lines - Kept : 0u; }
FV_SCRIPTED_LINES_HD std::uint32_t InSample(std::uint32_t lines) { return lines > Kept ? Kept : lines; }

FV_SCRIPTED_LINES_HD double Number(const std::uint64_t *word) {
    double number;
    memcpy(&number, word, sizeof number);
    return number;
}
FV_SCRIPTED_LINES_HD void Put(std::uint64_t *word, double number) { memcpy(word, &number, sizeof number); }

template <class Evaluator>
FV_SCRIPTED_LINES_HD std::uint32_t PlaceOf(const Evaluator &evaluator, std::uint32_t line) {
    return static_cast<std::uint32_t>(sizeof evaluator.scriptedInstructions / sizeof evaluator.scriptedInstructions[0]) - 1u - (line - Kept);
}

// Line `line` of the target, wherever it lies.
template <class Objective, class Evaluator>
FV_SCRIPTED_LINES_HD Objective Line(const Evaluator &evaluator, std::uint32_t line) {
    if (line < Kept) return evaluator.scriptedObjectives[line];
    const auto &place = evaluator.scriptedInstructions[PlaceOf(evaluator, line)];
    const std::uint32_t both = static_cast<std::uint32_t>(place.z);
    Objective objective;
    objective.kind = both & 3u;
    objective.firstInstruction = static_cast<std::uint32_t>(place.y);
    objective.instructionCount = both >> 2u;
    objective.target = place.x;
    return objective;
}
template <class Objective, class Evaluator>
void SetLine(Evaluator *evaluator, std::uint32_t line, const Objective &objective) {
    if (line < Kept) {
        evaluator->scriptedObjectives[line] = objective;
        return;
    }
    auto &place = evaluator->scriptedInstructions[PlaceOf(*evaluator, line)];
    place = {};   // (a constant: whoever goes through all instructions finds nothing in it)
    place.x = objective.target;
    place.y = static_cast<double>(objective.firstInstruction);
    place.z = static_cast<double>(objective.instructionCount << 2u | objective.kind);
}

// The words that an attempt's programs keep: its TemporalHistory, and behind
// it the rows of the lines beyond Kept. None for most targets.
template <class Evaluator>
FV_SCRIPTED_LINES_HD std::uint32_t HistoryWords(const Evaluator &evaluator) {
    return static_cast<std::uint32_t>(experimental::TemporalHistory::Bytes(evaluator.temporalScalarCount) / sizeof(std::uint64_t));
}
template <class Evaluator>
FV_SCRIPTED_LINES_HD std::uint32_t Words(const Evaluator &evaluator) {
    const std::uint32_t more = More(evaluator.scriptedObjectiveCount);
    return evaluator.temporalPredicateCount == 0u && evaluator.temporalScalarCount == 0u && more == 0u ? 0u
            : HistoryWords(evaluator) + RowWords * more;
}

// Two attempts' rows, as the lines in their samples are compared: false when
// the candidate is worse in one of `more` lines; *better: it is better in one.
FV_SCRIPTED_LINES_HD bool NoWorse(const std::uint64_t *candidate, const std::uint64_t *incumbent, std::uint32_t more, bool *better) {
    if (candidate == nullptr || incumbent == nullptr) return false;
    for (std::uint32_t i = 0u; i < more; ++i) {
        const double a = Number(candidate + RowWords * i), b = Number(incumbent + RowWords * i);
        if (!(a >= b)) return false;
        if (a > b) *better = true;
    }
    return true;
}

}  // namespace forevervalidator::simulation::scripted_lines

#undef FV_SCRIPTED_LINES_HD

#endif
