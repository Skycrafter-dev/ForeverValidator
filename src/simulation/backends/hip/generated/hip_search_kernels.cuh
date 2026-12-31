// Generated from src/simulation/backends/cuda/cuda_search_kernels.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// The search's kernels beside those that drive attempts: what each is launched with. They are in files of their own (hip_search_batch.cu,
// hip_search_candidates.cu), and the host has them as pointers, so that a change of one of them, or of the host's code, compiles its own file alone.
#ifndef FOREVERVALIDATOR_SIMULATION_BACKENDS_HIP_HIP_SEARCH_KERNELS_CUH
#define FOREVERVALIDATOR_SIMULATION_BACKENDS_HIP_HIP_SEARCH_KERNELS_CUH
#include "simulation/backends/hip/generated/hip_search_device.cuh"

namespace forevervalidator::simulation {

enum class SearchKernel {
    SeedCandidateBestSamples, TallySearchBatch, TellSearchSlots, FindChunkBests, SelectWinner, SelectScriptedWinner, SelectOrderedWinner,
    GroupLanes, FinalizeSearchBatch, GenerateSearchCandidates, EncodeSearchCandidateEdits, CountStarts, SumStarts, PlaceStarts,
    ReadCandidateControls, JoinAlikeCandidates, SettleAlikeCandidates, ReadBeginnings, MeetInBeginnings, LeaveBeginnings, ProveBeginnings,
    SortForksApart, SortForksWithin, PlaceForks, PlaceLanes, ShareCandidateResults
};
const void *HipSearchKernel(SearchKernel which);
const void *HipSearchCandidatesKernel(SearchKernel which);   // (those of hip_search_candidates.cu)
// The kernels that drive attempts, for maps without scripts (the others: hip_script_kernels.h).
const void *HipSearchSimulationKernel(bool stunts, bool gearedDriveWater, bool eightOrderedEllipsoids);
const void *HipSearchFinishKernel(bool eightOrderedEllipsoids);
const void *HipSearchWinnerKernel();

namespace {

// (TellSearchSlots) What the host needs of each attempt that was run ahead (SearchAhead), a
// word each: the bits, and above them its count of mutations.
constexpr std::uint32_t SlotFailed = 1u, SlotNeedsScriptMemory = 2u, SlotActive = 4u, SlotImproves = 8u, SlotBits = 4u;
constexpr std::uint32_t DominanceChunk = 256u;
constexpr std::uint32_t SumBlockSize = 32u;

// The order of a batch's candidates (BaselineSnapshots::order): by the
// snapshots they begin at, and those that begin at the same one by how far
// aside of the baseline their own steering takes them soon after. The 32
// neighbours that run in step then stay near each other for longer and meet
// the same ground; it changes no result. Those without a change come last.
struct StartKeys {
    static constexpr std::uint32_t MostBins = 16384u;
    static constexpr std::uint32_t MostSteps = 256u;
    // So long after the start the steering is followed, in ms: a change made
    // earlier turns the car for longer, and counts by the time left.
    static constexpr float Followed = 1500.0f;

    BaselineSnapshots snapshots;
    std::uint32_t steps = 1u;   // of steering, for each snapshot
    std::uint32_t tickDurationMs = 0u;
    const DeviceControlState *boundaryControls = nullptr;
    const HipSearchInputEvent *baselineInputs = nullptr;
    std::uint32_t baselineInputCount = 0u;

    // (the last bin: no change)
    __host__ __device__ std::uint32_t Bins() const {
        return snapshots.count * steps + 1u;
    }
    static std::uint32_t Steps(std::uint32_t snapshots) {
        std::uint32_t steps = 1u;
        while (FOREVERVALIDATOR_SEARCH_ORDERS_BY_STEERING != 0 &&
               steps < MostSteps && 2u * steps * snapshots < MostBins) {
            steps *= 2u;
        }
        return steps;
    }

    // The steering over that time, each moment's times what is left of it.
    template <typename Next>
    __device__ float Aside(float from, Next &&next) const {
        DeviceControlState controls = *boundaryControls;
        const float end = from + Followed;
        float at = from;
        float sum = 0.0f;
        const auto until = [&](float time) {
            if (!(time > at)) return;
            sum += ControlsFromState(controls).steering * (time - at) *
                    (end - 0.5f * (time + at));
            at = time;
        };
        HipSearchInputEvent event{};
        while (next(&event)) {
            const float time = static_cast<float>(event.timeMs);
            if (time >= end) break;
            until(time);
            ApplyControlEvent(controls, event);
        }
        until(end);
        return sum;
    }

    __device__ std::uint32_t Key(std::uint32_t slot, bool active,
                                 CandidateInputCursor &inputs) const {
        if (!active) return snapshots.count * steps;
        const std::uint32_t snapshot = snapshots.At(slot);
        if (steps == 1u) return snapshot;
        const float from = static_cast<float>(
                snapshot * snapshots.interval * tickDurationMs);
        std::uint32_t index = 0u;
        const float baseline = Aside(from, [&](HipSearchInputEvent *event) {
            if (index >= baselineInputCount) return false;
            *event = baselineInputs[index++];
            return true;
        });
        const float own = Aside(from, [&](HipSearchInputEvent *event) {
            return inputs.Next(event);
        });
        // (finer for small differences: most are)
        const float most = Followed * Followed;
        const float share = fminf(fabsf(own - baseline) / most, 1.0f);
        const float half = 0.5f * static_cast<float>(steps);
        const float step = half +
                (own < baseline ? -sqrtf(share) : sqrtf(share)) *
                        (half - 1.0f);
        const std::uint32_t whole = step > 0.0f
                ? static_cast<std::uint32_t>(step) : 0u;
        return snapshot * steps + (whole < steps ? whole : steps - 1u);
    }
};

#include "simulation/backends/hip/generated/hip_alike_candidates.cuh"

using SeedCandidateBestSamples = void(DeviceSample *, const DeviceSample *);
using TallySearchBatch = void(const DeviceSample *, const std::uint32_t *, const DeviceCandidateStatus *, const bool *, std::uint32_t, bool, bool,
        bool, MoreScriptedRows, DeviceBatchTally *);
using TellSearchSlots = void(const DeviceSample *, const std::uint32_t *, const DeviceCandidateStatus *, const bool *, std::uint32_t, bool, bool,
        MoreScriptedRows, std::uint32_t *);
using FindChunkBests = void(const DeviceSample *, std::uint32_t, const DeviceBatchTally *, bool, ChunkBest *);
using SelectWinner = void(const DeviceSample *, std::uint32_t, const ChunkBest *, bool, DeviceBatchTally *, DeviceSample *);
using SelectScriptedWinner = void(const DeviceSample *, std::uint32_t, MoreScriptedRows, DeviceBatchTally *, DeviceSample *);
using SelectOrderedWinner = void(const DeviceSample *, std::uint32_t, const DeviceBatchTally *, DeviceSample *);
using GroupLanes = void(const std::uint32_t *, std::uint32_t, std::uint32_t *);
using FinalizeSearchBatch = void(const DeviceSample *, const HipCandidateState *, const DeviceSample *, const HipSearchInputEvent *, std::uint32_t,
        const HipSearchInputEvent *, const std::int32_t *, const std::uint32_t *, std::uint32_t, bool, bool, bool,
        hip::candidate_events::CoalescedEditStorage, sparse_events::Storage, const std::uint32_t *, const std::uint32_t *,
        const DeviceCandidateStatus *, const DeviceBatchTally *, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, bool, bool, bool,
        DeviceSample *, HipCandidateState *, HipSearchInputEvent *, std::uint32_t *, std::uint32_t *, DeviceBatchSummary *);
using GenerateSearchCandidates = void(std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, const HipSearchInputEvent *,
        std::uint32_t, std::uint32_t, const HipSearchModifierConfiguration *, std::uint32_t, const HipSearchMutationSegment *, std::uint32_t,
        std::uint32_t, const double *, const DeviceControlState *, std::uint32_t, std::uint64_t, std::uint32_t, bool, bool, bool, bool, bool, bool,
        bool, bool, std::uint32_t, const std::uint32_t *, std::uint32_t, std::int32_t *, DeviceSample *, std::uint32_t *, HipSearchInputEvent *,
        HipSearchInputEvent *, HipSearchInputEvent *, std::uint32_t *, const std::uint32_t *, std::uint32_t,
        hip::candidate_events::CoalescedEditStorage, sparse_events::Storage, std::uint32_t *, std::uint32_t *, DeviceCandidateStatus *, bool *,
        std::uint32_t *, const std::uint32_t *);
using EncodeSearchCandidateEdits = void(const HipSearchInputEvent *, std::uint32_t, const HipSearchInputEvent *, std::uint32_t,
        const std::uint32_t *, std::uint32_t *, hip::candidate_events::CoalescedEditStorage, DeviceCandidateStatus *, bool *, std::uint32_t,
        std::uint32_t);
using CountStarts = void(StartKeys, const bool *, std::uint32_t, const HipSearchInputEvent *, std::uint32_t, const std::int32_t *,
        const std::uint32_t *, bool, bool, bool, hip::candidate_events::CoalescedEditStorage, sparse_events::Storage, const std::uint32_t *,
        std::uint32_t *, std::uint32_t *, std::uint32_t);
using SumStarts = void(std::uint32_t *, std::uint32_t);
using PlaceStarts = void(const std::uint32_t *, std::uint32_t, std::uint32_t *, std::uint32_t *, std::uint32_t);
using ReadCandidateControls = void(AlikeCandidates, std::uint32_t);
using JoinAlikeCandidates = void(AlikeCandidates, std::uint32_t);
using SettleAlikeCandidates = void(AlikeCandidates, std::uint32_t);
using ReadBeginnings = void(SharedBeginnings);
using MeetInBeginnings = void(SharedBeginnings, std::uint32_t);
using LeaveBeginnings = void(SharedBeginnings, std::uint32_t);
using ProveBeginnings = void(SharedBeginnings);
using SortForksApart = void(std::uint64_t *, std::uint32_t, std::uint32_t, std::uint32_t);
using SortForksWithin = void(std::uint64_t *, std::uint32_t, std::uint32_t);
using PlaceForks = void(SharedBeginnings);
using PlaceLanes = void(SharedBeginnings, std::uint32_t *, std::uint32_t, std::uint32_t);
using ShareCandidateResults = void(const std::uint32_t *, const std::uint32_t *, std::uint32_t, std::uint64_t, std::uint32_t, DeviceSample *,
        DeviceCandidateStatus *, hip::finish::Refinement *, std::uint64_t *, std::uint32_t, std::uint32_t);

using FinishRefinement = void(const void *, const void *, const HipCandidateState *, const DeviceControlState *, const HipControlTick *,
        std::uint32_t, std::uint32_t, std::uint32_t, std::int64_t, std::int64_t, std::int64_t, std::uint32_t, DeviceSample *,
        hip::finish::Refinement *, HipCandidatePhysicsState *, std::uint32_t *, unsigned long long *, const HipSearchInputEvent *, std::uint32_t,
        const HipSearchInputEvent *, const std::int32_t *, const std::uint32_t *, std::uint32_t, bool, bool, bool,
        hip::candidate_events::CoalescedEditStorage, sparse_events::Storage, const std::uint32_t *, DeviceCandidateStatus *, const bool *,
        hip::collision::HipCollisionSearchTile *, hip::collision::HipCollisionSearchTile *, GmIso4 *, GmBoxAligned *,
        hip::collision::HipCollisionSurfaceHit *, hip::collision::HipCollisionMeshRange *, std::uint32_t *, std::uint16_t *, std::uint32_t,
        std::uint32_t, const std::uint32_t *, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t *, SliceLimits, bool, std::uint32_t *,
        HipRaceScriptLaunch);
using WinnerCapture = void(const void *, const void *, const HipCandidateState *, const DeviceControlState *, const HipControlTick *,
        const DeviceSample *, const hip::finish::Refinement *, std::uint32_t, std::uint32_t, std::int64_t, std::int64_t, std::int64_t, std::uint32_t,
        const HipSearchInputEvent *, std::uint32_t, const HipSearchInputEvent *, const std::int32_t *, const std::uint32_t *, std::uint32_t, bool,
        bool, bool, hip::candidate_events::CoalescedEditStorage, sparse_events::Storage, std::uint32_t, const std::uint32_t *,
        DeviceCandidateStatus *, hip::collision::HipCollisionSearchTile *, hip::collision::HipCollisionSearchTile *, GmIso4 *, GmBoxAligned *,
        hip::collision::HipCollisionSurfaceHit *, hip::collision::HipCollisionMeshRange *, std::uint32_t *, std::uint16_t *, std::uint32_t,
        std::uint32_t, HipCandidateState *, const HipSearchConditionValue *, std::uint32_t, HipSearchScoringReading *, bool, SliceLimits,
        std::uint32_t *, std::uint32_t *, HipRaceScriptLaunch);

// 'kernel' as what is launched with a signature: a kernel that is defined with another does not compile (its file asks for it by KernelOf).
template <typename Signature> Signature *SearchKernelAs(const void *kernel) { return reinterpret_cast<Signature *>(const_cast<void *>(kernel)); }
template <typename Signature> const void *KernelOf(Signature *kernel) { return reinterpret_cast<const void *>(kernel); }

}  // namespace
}  // namespace forevervalidator::simulation

#endif
