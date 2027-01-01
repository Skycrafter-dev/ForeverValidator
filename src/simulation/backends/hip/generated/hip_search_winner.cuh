// Generated from src/simulation/backends/cuda/cuda_search_winner.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// The kernel that drives a batch's best once more and keeps its state. (Its instances: hip_search_winner.cu, hip_search_scripts.cu.)
#include "simulation/backends/hip/generated/hip_search_device.cuh"

namespace forevervalidator::simulation {
namespace {

template <bool Scripted>
__global__ void CaptureSearchWinnerStateKernel(
        const void *sceneData,
        const void *configurationData,
        const HipCandidateState *branchState,
        const DeviceControlState *mutableBoundaryControls,
        const HipControlTick *baselineTicks,
        const DeviceSample *reducedBest,
        const hip::finish::Refinement *finishRefinements,
        std::uint32_t tickDurationMs,
        std::uint32_t prestartDurationMs,
        std::int64_t branchTimeMs,
        std::int64_t mutableFromTimeMs,
        std::int64_t evaluationStartTimeMs,
        std::uint32_t eventCapacity,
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
        std::uint32_t candidateCount,
        const std::uint32_t *eventCounts,
        DeviceCandidateStatus *statuses,
        hip::collision::HipCollisionSearchTile *collisionScratch,
        hip::collision::HipCollisionSearchTile *shapeCollisionScratch,
        GmIso4 *shapeWorldScratch,
        GmBoxAligned *movingBoundsScratch,
        hip::collision::HipCollisionSurfaceHit *
                surfaceHitScratch,
        hip::collision::HipCollisionMeshRange *
                meshRangeScratch,
        std::uint32_t *meshCellScratch,
        std::uint16_t *responseOrderScratch,
        std::uint32_t scratchStride,
        std::uint32_t shapeCapacity,
        HipCandidateState *capturedWinnerState,
        const HipSearchConditionValue *scoringFields,
        std::uint32_t scoringFieldCount,
        HipSearchScoringReading *scoringReadings,
        bool resumed,
        SliceLimits limits,
        std::uint32_t *running,
        std::uint32_t *resumeWords,
        HipRaceScriptLaunch scriptLaunch) {
    const std::uint64_t started = limits.time != 0u ? SliceTimer() : 0u;
    if (blockIdx.x != 0u || threadIdx.x != 0u) {
        return;
    }
    const DeviceSample winner = *reducedBest;
    if (!winner.valid ||
        winner.candidateSlot == InvalidCandidateSlot) {
        return;
    }
    // the winner's run in slices as SimulateSearchCandidatesKernel's;
    // between two, its state is the captured one
    const bool sliced = resumed || limits.Any();
    if (resumed && resumeWords[0] != 0u) {
        return;
    }
    const std::uint32_t slot = winner.candidateSlot;
    const HipSearchInputEvent *events =
            candidateEvents == nullptr
            ? nullptr
            : candidateEvents +
                      static_cast<std::uint64_t>(slot) * eventCapacity;
    const std::uint32_t eventCount = eventCounts[slot];
    CandidateInputCursor inputCursor(
            baselineInputs, baselineInputCount, events,
            candidateInputValues, compactInputOffsets,
            compactRandomSteeringPipeline, compactEditPipeline,
            sparseMutationPipeline, candidateEdits,
            sparseCandidateEvents, eventCount, slot, candidateCount);
    HipSearchInputEvent nextEvent{};
    bool hasNextEvent = !resumed &&
            eventCount != 0u && inputCursor.Next(&nextEvent);
    const std::uint32_t evaluationStartTick =
            static_cast<std::uint32_t>(
                    (evaluationStartTimeMs -
                     (branchTimeMs + tickDurationMs)) /
                    tickDurationMs);
    const std::uint32_t targetTick =
            evaluationStartTick + winner.evaluationTick;

    hip::collision::HipCollisionSearchScratch candidateScratch{
            0u,
            0u,
            0u,
            false,
            true,
            collisionScratch,
            shapeCollisionScratch,
            shapeWorldScratch,
            movingBoundsScratch,
            surfaceHitScratch,
            meshRangeScratch,
            meshCellScratch,
            0u,
            scratchStride,
            shapeCapacity};
    candidateScratch.responseOrderStorage =
            responseOrderScratch;
    if (!resumed) {
        hip::race::CopyWhole(*branchState, *capturedWinnerState);
    }
    SearchStateStorage<HipCaptureState> stateStorage;
    HipCaptureState &state = stateStorage.value;
    LoadCaptureState(*capturedWinnerState, state);
    state.candidateId =
            static_cast<std::uint32_t>(winner.candidateId);
    DeviceControlState controlState = *mutableBoundaryControls;
    std::uint32_t tickIndex = 0u;
    if (resumed) {
        ResumeRecord<false> record(resumeWords, 1u, 0u);
        TransferCaptureLoop(
                record, tickIndex, candidateScratch, inputCursor,
                nextEvent, hasNextEvent, controlState);
    }
    auto scripts = hip::race_scripts::OpenLaunch<Scripted>(
            state, configurationData, sceneData, scriptLaunch, slot, !resumed);
    // (over, unless this slice ends before the winner's tick)
    if (sliced) {
        resumeWords[0] = 1u;
    }
    std::uint64_t tickBegan = started;
    for (std::uint32_t ran = 0u; tickIndex <= targetTick;
         ++tickIndex, ++ran) {
        const std::uint64_t now = limits.time != 0u ? SliceTimer() : 0u, lastTick = now - tickBegan;
        tickBegan = now;
        if (sliced && ran != 0u &&
            (ran >= limits.ticks ||
             (limits.time != 0u &&
              SliceIsOver(now, started, lastTick, limits.time)))) {
            StoreCaptureState(state, *capturedWinnerState);
            ResumeRecord<true> record(resumeWords, 1u, 0u);
            TransferCaptureLoop(
                    record, tickIndex, candidateScratch, inputCursor,
                    nextEvent, hasNextEvent, controlState);
            resumeWords[0] = 0u;
            *running = 1u;
            return;
        }
        const std::int64_t publicTime =
                branchTimeMs +
                static_cast<std::int64_t>(tickIndex + 1u) *
                        tickDurationMs;
        const std::int64_t suffixTime =
                publicTime - mutableFromTimeMs;
        ReplayScriptInputs scriptInputs;
        while (hasNextEvent && nextEvent.timeMs <= suffixTime) {
            ApplyControlEvent(
                    controlState, nextEvent, mutableFromTimeMs);
            if constexpr (Scripted) {
                hip::race_scripts::AddInput(
                        scriptInputs, nextEvent.action,
                        hip_search_detail::IsActiveSwitch(nextEvent),
                        nextEvent.value);
            }
            hasNextEvent = inputCursor.Next(&nextEvent);
        }
        HipControlTick tick = baselineTicks[tickIndex];
        tick.controls = ControlsFromState(controlState);
        tick.stuntsInput =
                StuntsFromState(controlState, prestartDurationMs);
        ApplyControlPrefix(state, tick);
        if (!Scripted && !state.firstStep) {
            hip::race_clips::PrepareStep(
                    state, tick,
                    static_cast<const
                            HipPackedStaticConfigurationHeader *>(
                            configurationData));
        }
        state.vehicle.mobil.absorbContactEnabled = true;
        state.vehicle.mobil.physicsUpdatesEnabled =
                (tick.actionFlags &
                 HipControlActionSuppressVehicleForceCallbacks) == 0u;
        const auto respawned = [&]() {
            ++state.incrementalRespawnCount;
            hip::stunts::ApplyRespawnPenalty(state.stunts);
        };
        if constexpr (Scripted) {
            for (std::uint32_t count = hip::race_scripts::BeforePhysics(
                         scripts, tick, scriptInputs);
                 count != 0u; --count) {
                respawned();
            }
        }
        for (std::uint32_t respawn = 0u;
             !Scripted && respawn < tick.respawnAtCheckpointCount;
             ++respawn) {
            if (hip::race_clips::Respawn(
                        state,
                        static_cast<const
                                HipPackedStaticConfigurationHeader *>(
                                configurationData),
                        tick)) {
                respawned();
            }
        }
        const hip::physics::Status physicsStatus =
                hip::physics::Step<false, false, true>(
                        static_cast<const HipPackedSceneHeader *>(
                                sceneData),
                        hip::race_scripts::CarConfiguration(
                                configurationData, state, scripts),
                        state, candidateScratch, {}, scripts);
        if (physicsStatus != hip::physics::Status::Success) {
            statuses[slot] =
                    DeviceCandidateStatus::UnsupportedPhysicsTransition;
            return;
        }
        if (state.stuntsEnabled) {
            const hip::stunts::Status stuntStatus =
                    hip::stunts::Update(state, tick);
            if (stuntStatus != hip::stunts::Status::Success) {
                statuses[slot] =
                        DeviceCandidateStatus::CapacityExceeded;
                return;
            }
        }
        if constexpr (Scripted) {
            for (std::uint32_t count = hip::race_scripts::Stepped(scripts);
                 count != 0u; --count) {
                respawned();
            }
            if (scripts.Failed()) {
                statuses[slot] = scripts.unsupported
                        ? DeviceCandidateStatus::CapacityExceeded
                        : DeviceCandidateStatus::ScriptMemoryExceeded;
                return;
            }
        }
        hip::race_scripts::FinishStep(
                configurationData, state, tick.timeMs, scripts);
        state.firstStep = false;
        ++state.controlCursor;
    }
    hip::collision::detail::CaptureReplacementOverflow(
            candidateScratch,
            capturedWinnerState->collisionReplacementOverflow);
    if (finishRefinements != nullptr &&
        finishRefinements[slot].present) {
        const forevervalidator::FinishTimeEstimate &finishTime =
                finishRefinements[slot].estimate;
        state.finishTime.present = true;
        state.finishTime.value = {
                finishTime.lowerBoundNs,
                finishTime.upperBoundNs,
                finishTime.estimatedNs};
    }
    StoreCaptureState(state, *capturedWinnerState);
    for (std::uint32_t i = 0u; i < scoringFieldCount; ++i) {
        const auto source = scoringFields[i];
        // The API admits only current car fields, so no search-clock or
        // prior-tick arguments influence the captured value.
        const DeviceConditionValue value =
                ConditionSource(source, state, 0u, 0.0, 0.0, 0.0, 0.0);
        scoringReadings[i] = {source, value.x, value.y, value.z, value.vector};
    }
}


}  // namespace
}  // namespace forevervalidator::simulation
