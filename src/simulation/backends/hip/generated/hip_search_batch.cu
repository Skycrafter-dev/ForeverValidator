// Generated from src/simulation/backends/cuda/cuda_search_batch.cu by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// The kernels that go through a batch's results: its count, its best attempts, what the host reads.
#include "simulation/backends/hip/generated/hip_search_kernels.cuh"

namespace forevervalidator::simulation {
namespace {

__global__ void SeedCandidateBestSamplesKernel(
        DeviceSample *candidateBestSamples,
        const DeviceSample *incumbent) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        DeviceSample seed = *incumbent;
        seed.logicalOrder = 0u;
        seed.candidateSlot = InvalidCandidateSlot;
        candidateBestSamples[0] = seed;
    }
}

// Each candidate's share of the tally, and whether it improves on the
// incumbent the batch began with. The ones that do not cannot improve on a
// later one either: only the others, few or none, are gone through in order.
__global__ void TallySearchBatchKernel(
        const DeviceSample *samples,
        const std::uint32_t *mutationCounts,
        const DeviceCandidateStatus *statuses,
        const bool *activeCandidates,
        std::uint32_t candidateCount,
        bool maximize,
        bool scripted,
        bool ordered,
        MoreScriptedRows rows,
        DeviceBatchTally *tally) {
    const std::uint32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= candidateCount) return;
    if (statuses[slot] != DeviceCandidateStatus::Success) {
        if (statuses[slot] == DeviceCandidateStatus::ScriptMemoryExceeded) {
            atomicMax(&tally->scriptMemoryExceeded, 1u);
        }
        atomicMax(&tally->lastFailedSlot, slot + 1u);
    }
    if (activeCandidates[slot]) {
        atomicAdd(&tally->evaluatedCandidateCount, 1u);
    }
    if (mutationCounts[slot] != 0u) {
        atomicAdd(&tally->totalMutationCount,
                  static_cast<unsigned long long>(mutationCounts[slot]));
    }
    const DeviceSample &candidate = samples[slot + 1u];
    if (!candidate.valid) return;
    const DeviceSample &incumbent = samples[0];
    const bool improves = ordered
            ? ordered_search_admission::Improves(
                      candidate, incumbent, maximize, scripted, rows.Of(candidate), rows.Of(incumbent))
            : scripted
            ? StrictlyDominates(candidate, incumbent, rows.Of(candidate), rows.Of(incumbent))
            : StrictlyBetter(candidate, incumbent, maximize);
    if (improves) {
        atomicAdd(&tally->improvingCount, 1u);
        atomicMax(&tally->firstImprovingFromEnd, candidateCount - slot);
        atomicMax(&tally->lastImprovingSlot, slot + 1u);
    }
}

__global__ void TellSearchSlotsKernel(
        const DeviceSample *samples, const std::uint32_t *mutationCounts, const DeviceCandidateStatus *statuses,
        const bool *activeCandidates, std::uint32_t candidateCount, bool maximize, bool scripted, MoreScriptedRows rows, std::uint32_t *facts) {
    const std::uint32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= candidateCount) return;
    std::uint32_t fact = mutationCounts[slot] << SlotBits;
    if (statuses[slot] != DeviceCandidateStatus::Success) fact |= SlotFailed;
    if (statuses[slot] == DeviceCandidateStatus::ScriptMemoryExceeded) fact |= SlotNeedsScriptMemory;
    if (activeCandidates[slot]) fact |= SlotActive;
    const DeviceSample &candidate = samples[slot + 1u];
    if (candidate.valid && (scripted ? StrictlyDominates(candidate, samples[0], rows.Of(candidate), rows.Of(samples[0])) : StrictlyBetter(candidate, samples[0], maximize))) fact |= SlotImproves;
    facts[slot] = fact;
}

// (as StrictlyBetter, between two valid ones)
__device__ __forceinline__ bool ScoredBetter(
        double score, std::uint32_t eventCount,
        double thanScore, std::uint32_t thanEventCount, bool maximize) {
    if (score != thanScore) {
        return maximize ? score > thanScore : score < thanScore;
    }
    return eventCount < thanEventCount;
}

// A block of ChunkSize threads finds its chunk's best: of equals the first.
__global__ void FindChunkBestsKernel(
        const DeviceSample *samples,
        std::uint32_t candidateCount,
        const DeviceBatchTally *tally,
        bool maximize,
        ChunkBest *chunks) {
    __shared__ double scores[ChunkSize];
    __shared__ std::uint32_t events[ChunkSize];
    __shared__ std::uint32_t slots[ChunkSize];
    if (tally->improvingCount == 0u) return;
    const std::uint32_t lane = threadIdx.x;
    const std::uint32_t slot = blockIdx.x * ChunkSize + lane;
    const bool improves = slot < candidateCount &&
            StrictlyBetter(samples[slot + 1u], samples[0], maximize);
    slots[lane] = improves ? slot : InvalidCandidateSlot;
    if (improves) {
        scores[lane] = samples[slot + 1u].score;
        events[lane] = samples[slot + 1u].eventCount;
    }
    for (std::uint32_t step = 1u; step < ChunkSize; step *= 2u) {
        __syncthreads();
        const std::uint32_t other = lane + step;
        if (lane % (2u * step) == 0u &&
            slots[other] != InvalidCandidateSlot &&
            (slots[lane] == InvalidCandidateSlot ||
             ScoredBetter(scores[other], events[other],
                          scores[lane], events[lane], maximize))) {
            scores[lane] = scores[other];
            events[lane] = events[other];
            slots[lane] = slots[other];
        }
    }
    if (lane == 0u) {
        ChunkBest best{};
        best.slot = slots[0];
        if (best.slot != InvalidCandidateSlot) {
            best.score = scores[0];
            best.eventCount = events[0];
        }
        chunks[blockIdx.x] = best;
    }
}

// One block: the winner, and how often the best changes on the way through
// the batch. Only chunks with something better than the best so far are
// looked into, and those are few.
__global__ void SelectWinnerKernel(
        const DeviceSample *samples,
        std::uint32_t candidateCount,
        const ChunkBest *chunks,
        bool maximize,
        DeviceBatchTally *tally,
        DeviceSample *winner) {
    __shared__ double scores[ChunkSize];
    __shared__ std::uint32_t events[ChunkSize];
    __shared__ bool ahead[ChunkSize];
    __shared__ double bestScore;
    __shared__ std::uint32_t bestEvents;
    __shared__ std::uint32_t bestSlot;
    __shared__ std::uint32_t changes;
    __shared__ bool known;
    const std::uint32_t lane = threadIdx.x;
    if (tally->improvingCount == 0u) {
        if (lane == 0u) *winner = samples[0];
        return;
    }
    if (lane == 0u) {
        known = samples[0].valid;
        bestScore = samples[0].score;
        bestEvents = samples[0].eventCount;
        bestSlot = InvalidCandidateSlot;
        changes = 0u;
    }
    const std::uint32_t end = (tally->lastImprovingSlot - 1u) / ChunkSize + 1u;
    for (std::uint32_t group =
                 (candidateCount - tally->firstImprovingFromEnd) / ChunkSize;
         group < end; group += ChunkSize) {
        const std::uint32_t own = group + lane;
        ChunkBest chunk{};
        chunk.slot = InvalidCandidateSlot;
        if (own < end) chunk = chunks[own];
        std::uint32_t from = 0u;
        for (;;) {
            __syncthreads();
            ahead[lane] = lane >= from &&
                    chunk.slot != InvalidCandidateSlot &&
                    (!known || ScoredBetter(chunk.score, chunk.eventCount,
                                            bestScore, bestEvents, maximize));
            __syncthreads();
            std::uint32_t picked = from;
            while (picked < ChunkSize && !ahead[picked]) ++picked;
            __syncthreads();
            if (picked == ChunkSize) break;
            const std::uint32_t first = (group + picked) * ChunkSize;
            const std::uint32_t slot = first + lane;
            const bool there = slot < candidateCount && samples[slot + 1u].valid;
            ahead[lane] = there;
            if (there) {
                scores[lane] = samples[slot + 1u].score;
                events[lane] = samples[slot + 1u].eventCount;
            }
            __syncthreads();
            if (lane == 0u) {
                for (std::uint32_t index = 0u; index < ChunkSize; ++index) {
                    if (ahead[index] &&
                        (!known || ScoredBetter(scores[index], events[index],
                                                bestScore, bestEvents,
                                                maximize))) {
                        known = true;
                        bestScore = scores[index];
                        bestEvents = events[index];
                        bestSlot = first + index;
                        ++changes;
                    }
                }
            }
            from = picked + 1u;
        }
    }
    if (lane == 0u) {
        *winner = samples[bestSlot == InvalidCandidateSlot
                                  ? 0u : bestSlot + 1u];
        tally->improvements = changes;
    }
}

// One block looks for the next attempt that dominates the best so far, a
// chunk at a time (one thread took 0.44 us an attempt, 115 ms for 262,144).
__global__ void SelectScriptedWinnerKernel(
        const DeviceSample *samples,
        std::uint32_t candidateCount,
        MoreScriptedRows rows,
        DeviceBatchTally *tally,
        DeviceSample *winner) {
    __shared__ bool ahead[DominanceChunk];
    const std::uint32_t lane = threadIdx.x;
    if (tally->improvingCount == 0u) {
        if (lane == 0u) *winner = samples[0];
        return;
    }
    std::uint32_t best = 0u, changes = 0u;   // (the same in all threads)
    const std::uint32_t end = tally->lastImprovingSlot;
    for (std::uint32_t group =
                 candidateCount - tally->firstImprovingFromEnd;
         group < end; group += DominanceChunk) {
        const std::uint32_t own = group + lane;
        std::uint32_t from = 0u;
        for (;;) {
            __syncthreads();
            ahead[lane] = lane >= from && own < end &&
                    StrictlyDominates(samples[own + 1u], samples[best], rows.Of(samples[own + 1u]), rows.Of(samples[best]));
            __syncthreads();
            std::uint32_t picked = from;
            while (picked < DominanceChunk && !ahead[picked]) ++picked;
            if (picked == DominanceChunk) break;
            best = group + picked + 1u;
            ++changes;
            from = picked + 1u;
        }
    }
    __syncthreads();
    if (lane == 0u) {
        *winner = samples[best];
        tally->improvements = changes;
    }
}

// Score all lanes against the frozen reference but publish only the first
// real improvement. The caller must rejudge the suffix with the new reference.
__global__ void SelectOrderedWinnerKernel(
        const DeviceSample *samples, std::uint32_t candidateCount,
        const DeviceBatchTally *tally, DeviceSample *winner) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    *winner = samples[
            tally->improvingCount == 0u
                    ? 0u
                    : candidateCount - tally->firstImprovingFromEnd + 1u];
}

// Every worker's record in the order of the keys, by counting those before
// it: at most so many together, so that a large GPU does not count for long.
constexpr std::uint32_t GroupTogether = 512u * 32u;
__global__ void GroupLanesKernel(
        const std::uint32_t *__restrict__ keys,
        std::uint32_t laneCount,
        std::uint32_t *__restrict__ order) {
    const std::uint32_t lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= laneCount) return;
    const std::uint32_t key = keys[lane];
    if (key == UINT32_MAX) return;
    const std::uint32_t begin = lane / GroupTogether * GroupTogether;
    const std::uint32_t end = begin + GroupTogether < laneCount
            ? begin + GroupTogether : laneCount;
    std::uint32_t before = 0u;
    for (std::uint32_t other = begin; other < lane; ++other) {
        before += keys[other] <= key ? 1u : 0u;
    }
    for (std::uint32_t other = lane + 1u; other < end; ++other) {
        before += keys[other] < key ? 1u : 0u;
    }
    order[begin + before] = lane;
}

__global__ void FinalizeSearchBatchKernel(
        const DeviceSample *reducedBest,
        const HipCandidateState *capturedWinnerState,
        const DeviceSample *candidateBestSamples,
        const HipSearchInputEvent *baselineInputs,
        std::uint32_t baselineInputCount,
        const HipSearchInputEvent *candidateEvents,
        const std::int32_t *candidateInputValues,
        const std::uint32_t *compactInputOffsets,
        std::uint32_t compactInputCount,
        bool compactRandomSteeringPipeline,
        bool compactEditPipeline,
        bool sparseMutationPipeline,
        hip::candidate_events::CoalescedEditStorage candidateEdits,
        sparse_events::Storage sparseCandidateEvents,
        const std::uint32_t *eventCounts,
        const std::uint32_t *mutationCounts,
        const DeviceCandidateStatus *statuses,
        const DeviceBatchTally *tally,
        std::uint32_t candidateCount,
        std::uint32_t slotCount,   // of the arrays: the batch, and what was run ahead of it
        std::uint32_t eventCapacity,
        std::uint32_t evaluationTickCount,
        bool baseline,
        bool orderedAdmission,
        bool captureBestState,
        DeviceSample *globalBestSample,
        HipCandidateState *globalBestState,
        HipSearchInputEvent *globalBestInputs,
        std::uint32_t *globalBestEventCount,
        std::uint32_t *globalBestMutationCount,
        DeviceBatchSummary *summary) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) {
        return;
    }
    DeviceBatchSummary result;
    const DeviceSample winner = *reducedBest;
    const bool orderedWinner = orderedAdmission && !baseline &&
            winner.valid && winner.candidateSlot < slotCount;
    result.admittedCandidateCount = orderedWinner ? winner.candidateSlot + 1u : candidateCount;
    if (tally->scriptMemoryExceeded != 0u) {
        result.status = HipSearchStatus::ScriptMemoryExceeded;
    } else if (tally->lastFailedSlot != 0u) {
        switch (statuses[tally->lastFailedSlot - 1u]) {
        case DeviceCandidateStatus::Cancelled:
            result.status = HipSearchStatus::Cancelled;
            break;
        case DeviceCandidateStatus::CapacityExceeded:
            result.status = HipSearchStatus::CapacityExceeded;
            break;
        default:
            result.status = HipSearchStatus::UnsupportedPhysicsTransition;
            break;
        }
    }
    result.evaluatedCandidateCount = tally->evaluatedCandidateCount;
    result.evaluatorCalls =
            static_cast<std::uint64_t>(tally->evaluatedCandidateCount) *
            evaluationTickCount;
    result.totalMutationCount = tally->totalMutationCount;

    if (orderedAdmission && !baseline) {
        result.mutationImprovementCount = orderedWinner ? 1u : 0u;
    } else if (!baseline) {
        result.mutationImprovementCount = tally->improvements;
    }

    if (winner.valid &&
        winner.candidateSlot < slotCount) {
        const std::uint32_t slot = winner.candidateSlot;
        const DeviceSample candidateBest =
                candidateBestSamples[slot + 1u];
        if (candidateBest.valid) {
            *globalBestSample = candidateBest;
            if (captureBestState) {
                *globalBestState = *capturedWinnerState;
            }
            *globalBestEventCount = eventCounts[slot];
            *globalBestMutationCount = mutationCounts[slot];
            const HipSearchInputEvent *materializedInputs =
                    candidateEvents == nullptr
                    ? nullptr
                    : candidateEvents +
                              static_cast<std::uint64_t>(slot) *
                                      eventCapacity;
            CandidateInputCursor inputCursor(
                    baselineInputs, baselineInputCount,
                    materializedInputs, candidateInputValues,
                    compactInputOffsets,
                    compactRandomSteeringPipeline,
                    compactEditPipeline, sparseMutationPipeline,
                    candidateEdits, sparseCandidateEvents,
                    eventCounts[slot], slot, slotCount);
            for (std::uint32_t index = 0u;
                 index < eventCounts[slot]; ++index) {
                if (!inputCursor.Next(globalBestInputs + index)) {
                    result.status =
                            HipSearchStatus::CapacityExceeded;
                    break;
                }
            }
            result.bestChanged = true;
        }
    }
    result.bestValid = globalBestSample->valid;
    result.bestMutation = globalBestSample->mutation;
    result.bestCandidateId = globalBestSample->candidateId;
    result.bestMutationCount = *globalBestMutationCount;
    result.globalEventCount = *globalBestEventCount;
    *summary = result;
}

}  // namespace

const void *HipSearchKernel(SearchKernel which) {
    switch (which) {
    case SearchKernel::SeedCandidateBestSamples: return KernelOf<SeedCandidateBestSamples>(SeedCandidateBestSamplesKernel);
    case SearchKernel::TallySearchBatch: return KernelOf<TallySearchBatch>(TallySearchBatchKernel);
    case SearchKernel::TellSearchSlots: return KernelOf<TellSearchSlots>(TellSearchSlotsKernel);
    case SearchKernel::FindChunkBests: return KernelOf<FindChunkBests>(FindChunkBestsKernel);
    case SearchKernel::SelectWinner: return KernelOf<SelectWinner>(SelectWinnerKernel);
    case SearchKernel::SelectScriptedWinner: return KernelOf<SelectScriptedWinner>(SelectScriptedWinnerKernel);
    case SearchKernel::SelectOrderedWinner: return KernelOf<SelectOrderedWinner>(SelectOrderedWinnerKernel);
    case SearchKernel::GroupLanes: return KernelOf<GroupLanes>(GroupLanesKernel);
    case SearchKernel::FinalizeSearchBatch: return KernelOf<FinalizeSearchBatch>(FinalizeSearchBatchKernel);
    default: return HipSearchCandidatesKernel(which);
    }
}

}  // namespace forevervalidator::simulation
