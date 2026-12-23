#ifndef FOREVERVALIDATOR_SIMULATION_REPLAY_STUNT_SIDECAR_H
#define FOREVERVALIDATOR_SIMULATION_REPLAY_STUNT_SIDECAR_H

#include <type_traits>

#include "simulation/runtime/replay_stunt_judge.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FV_STUNT_SIDECAR_INLINE __device__ inline
#else
#define FV_STUNT_SIDECAR_INLINE inline
#endif

namespace forevervalidator::simulation::stunts {

constexpr std::uint32_t kInputHistoryCapacity = 32u;
constexpr std::uint32_t kPoseHistoryCapacity = 20u;
constexpr std::uint32_t kFigureCount = 39u;
constexpr std::uint32_t kEventCapacity = 2048u;

struct ScoreLatch {
    bool present = false;
    std::uint32_t value = 0u;
};

// Only attached to Stunts candidates, never to the ordinary Twin physics
// state. Score-only candidates don't copy a 2,048-entry event journal when
// parking or branching: the scorer only appends, but overflow still fails
// exactly as it does with a journal.
struct ScoreState {
    bool replayStuntsEnabled = false;
    bool replayStuntStateAvailable = false;
    std::uint32_t replayStuntsTimeLimitMs = 0u;
    std::uint32_t replayStuntsRaceStartTimeMs = UINT32_MAX;
    ReplayStuntSimulationState replayStuntState{};
    CTrackManiaRace::ReplayStuntInputSnapshot stuntInputHistory[kInputHistoryCapacity]{};
    std::uint32_t stuntInputHistorySize = 0u;
    GmIso4 stuntLocationHistory[kPoseHistoryCapacity]{};
    std::uint32_t stuntLocationHistorySize = 0u;
    GmIso4 stuntPreviousLocation{};
    GmIso4 stuntTakeoffLocation{};
    GmVec3 stuntRotation{};
    float stuntLandingDirection = 0.0f;
    std::uint32_t stuntTakeoffTick = UINT32_MAX;
    std::uint32_t stuntLandingTick = UINT32_MAX;
    std::uint32_t stuntPreviousLandingTick = UINT32_MAX;
    std::uint32_t stuntChain = 0u;
    std::uint32_t stuntComboWindowMs = 0u;
    bool stuntInProgress = false;
    bool stuntMasterJump = false;
    bool stuntBadLanding = false;
    ScoreLatch stuntScoreAtTimeLimit{};
    std::uint32_t stuntFigureScores[kFigureCount]{};
    std::uint32_t stuntsScore = 0u;
};

struct CountEvents {
    std::uint32_t count = 0u;
    FV_STUNT_SIDECAR_INLINE void Reset() { count = 0u; }
    FV_STUNT_SIDECAR_INLINE bool Append(const ReplayStuntEvent &) {
        if (count >= kEventCapacity) return false;
        ++count;
        return true;
    }
};

struct CandidateSidecar {
    ScoreState score{};
    CountEvents events{};
    std::uint32_t nextTickMs = 0u;
    std::uint32_t periodMs = 0u;
    bool ready = false;
};

static_assert(std::is_trivially_copyable_v<CandidateSidecar>);
static_assert(sizeof(CandidateSidecar) < 4096u);

// Accept a known prefix, including the last actual scoring sample,
// rather than reinitializing a score at the branch/scoring-window time.
// The source can be the existing exact portable layout or another sidecar.
template <class State>
FV_STUNT_SIDECAR_INLINE bool Resume(CandidateSidecar &out, const State &source,
        std::uint32_t sourceEventCount, std::uint32_t nextTickMs, std::uint32_t periodMs) {
    if (!source.replayStuntsEnabled || periodMs == 0u || nextTickMs > UINT32_MAX - periodMs ||
        sourceEventCount > kEventCapacity ||
        source.stuntInputHistorySize > kInputHistoryCapacity ||
        source.stuntLocationHistorySize > kPoseHistoryCapacity ||
        (source.replayStuntStateAvailable &&
         (source.replayStuntState.tickTimeMs > UINT32_MAX - periodMs ||
          source.replayStuntState.tickTimeMs + periodMs != nextTickMs ||
          source.replayStuntState.inputQueryTimeOffsetMs != periodMs))) {
        return false;
    }

    auto &dst = out.score;
    // Explicit, representation-independent copy; reading only occupied
    // records prevents inheriting irrelevant padding/stale history.
    dst.replayStuntsEnabled = true;
    dst.replayStuntStateAvailable = source.replayStuntStateAvailable;
    dst.replayStuntsTimeLimitMs = source.replayStuntsTimeLimitMs;
    dst.replayStuntsRaceStartTimeMs = source.replayStuntsRaceStartTimeMs;
    dst.replayStuntState = source.replayStuntState;
    dst.stuntInputHistorySize = source.stuntInputHistorySize;
    for (std::uint32_t i = 0u; i < dst.stuntInputHistorySize; ++i)
        dst.stuntInputHistory[i] = source.stuntInputHistory[i];
    dst.stuntLocationHistorySize = source.stuntLocationHistorySize;
    for (std::uint32_t i = 0u; i < dst.stuntLocationHistorySize; ++i)
        dst.stuntLocationHistory[i] = source.stuntLocationHistory[i];
    dst.stuntPreviousLocation = source.stuntPreviousLocation;
    dst.stuntTakeoffLocation = source.stuntTakeoffLocation;
    dst.stuntRotation = source.stuntRotation;
    dst.stuntLandingDirection = source.stuntLandingDirection;
    dst.stuntTakeoffTick = source.stuntTakeoffTick;
    dst.stuntLandingTick = source.stuntLandingTick;
    dst.stuntPreviousLandingTick = source.stuntPreviousLandingTick;
    dst.stuntChain = source.stuntChain;
    dst.stuntComboWindowMs = source.stuntComboWindowMs;
    dst.stuntInProgress = source.stuntInProgress;
    dst.stuntMasterJump = source.stuntMasterJump;
    dst.stuntBadLanding = source.stuntBadLanding;
    dst.stuntScoreAtTimeLimit.present = source.stuntScoreAtTimeLimit.present;
    dst.stuntScoreAtTimeLimit.value = source.stuntScoreAtTimeLimit.value;
    for (std::uint32_t i = 0u; i < kFigureCount; ++i)
        dst.stuntFigureScores[i] = source.stuntFigureScores[i];
    dst.stuntsScore = source.stuntsScore;
    out.events.count = sourceEventCount;
    out.nextTickMs = nextTickMs;
    out.periodMs = periodMs;
    out.ready = true;
    return true;
}

FV_STUNT_SIDECAR_INLINE bool Begin(CandidateSidecar &out,
        std::uint32_t limitMs, std::uint32_t firstTickMs, std::uint32_t periodMs) {
    if (periodMs == 0u || firstTickMs > UINT32_MAX - periodMs) return false;
    out = {};
    Configure(out.score, out.events, true, limitMs);
    out.nextTickMs = firstTickMs;
    out.periodMs = periodMs;
    out.ready = true;
    return true;
}

template <class Math>
FV_STUNT_SIDECAR_INLINE Status Advance(CandidateSidecar &candidate,
        const ReplayStuntSimulationState &sample, std::uint32_t executedRespawns) {
    if (!candidate.ready) return Status::NotReady;
    if (sample.tickTimeMs != candidate.nextTickMs ||
        sample.inputQueryTimeOffsetMs != candidate.periodMs ||
        sample.tickTimeMs > UINT32_MAX - candidate.periodMs) {
        return Status::DiscontinuousTick;
    }

    ApplyRespawnPenalty(candidate.score, executedRespawns);
    const auto status = UpdateState<Math>(candidate.score, candidate.events, sample);
    if (status != Status::Success) {
        // The exact implementation can discover overflow after mutating
        // internal score. Don't let a failed candidate be reused as a seed.
        candidate.ready = false;
        return status;
    }
    candidate.nextTickMs = sample.tickTimeMs + candidate.periodMs;
    return Status::Success;
}

}  // namespace forevervalidator::simulation::stunts

#undef FV_STUNT_SIDECAR_INLINE
#endif
