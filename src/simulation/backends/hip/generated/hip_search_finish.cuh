// Generated from src/simulation/backends/cuda/cuda_search_finish.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// The kernel that measures the times of finishes. (Its instances: hip_search_finish.cu, hip_search_scripts.cu.)
#include "simulation/backends/hip/generated/hip_search_device.cuh"

namespace forevervalidator::simulation {
namespace {

template <
        typename State,
        bool SimulateStunts,
        bool EightOrderedEllipsoids,
        bool Scripted>
__global__ void RefineSearchFinishTimesKernel(
        const void *sceneData,
        const void *configurationData,
        const HipCandidateState *branchState,
        const DeviceControlState *mutableBoundaryControls,
        const HipControlTick *baselineTicks,
        std::uint32_t timelineTickCount,
        std::uint32_t tickDurationMs,
        std::uint32_t prestartDurationMs,
        std::int64_t branchTimeMs,
        std::int64_t mutableFromTimeMs,
        std::int64_t evaluationStartTimeMs,
        std::uint32_t eventCapacity,
        DeviceSample *candidateBestSamples,
        hip::finish::Refinement *finishRefinements,
        HipCandidatePhysicsState *finishCheckpointStates,
        std::uint32_t *finishCheckpointTicks,
        unsigned long long *finishBests,   // (EarlierFinishes)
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
        DeviceCandidateStatus *statuses,
        const bool *activeCandidates,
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
        const std::uint32_t *cancellation,
        std::uint32_t candidateCount,
        std::uint32_t firstSlot,   // (a launch does so many of a large batch)
        std::uint32_t endSlot,
        std::uint32_t *taken,
        SliceLimits limits,
        bool resumed,   // (goes on with what the launch before has left)
        std::uint32_t *running,
        HipRaceScriptLaunch scriptLaunch) {
    const std::uint32_t worker =
            blockIdx.x * blockDim.x + threadIdx.x;
    // (running: whether something is left; the word behind it: when this launch began)
    const std::uint64_t started = limits.time != 0u ? LaunchStarted(running + 1) : 0u;
    std::uint32_t ran = 0u;   // (ticks and tries)
    std::uint64_t asked = started, lastStep = 0u;
    // Whether the next one is left to a later launch. (Each asks once, so that how long it took is known.)
    const auto over = [&]() {
        if (ran >= limits.ticks) return true;
        if (limits.time == 0u) return false;
        const std::uint64_t now = SliceTimer();
        lastStep = now - asked;
        asked = now;
        return SliceIsOver(now, started, lastStep, limits.time);
    };
    const std::uint64_t prestartNs =
            static_cast<std::uint64_t>(prestartDurationMs) *
            1000000u;
    const DeviceSample incumbent = candidateBestSamples[0];
    const std::uint64_t incumbentUpperNs =
            incumbent.preciseFinish
            ? prestartNs + static_cast<std::uint64_t>(incumbent.score)
            : ~std::uint64_t{0};
    // Whether the candidate finished, and not certainly after the incumbent.
    const auto refines = [&](std::uint32_t slot) {
        if (resumed) return finishRefinements[slot].left != hip::finish::Refinement::Nothing;
        finishRefinements[slot].left = hip::finish::Refinement::Nothing;
        DeviceSample &sample = candidateBestSamples[slot + 1u];
        if (!activeCandidates[slot] || !sample.valid ||
            statuses[slot] != DeviceCandidateStatus::Success || sample.preciseFinish) {   // (precise: the core has measured it)
            return false;
        }
        finishRefinements[slot] = {};
        if (incumbent.preciseFinish) {
            const double coarseLowerMs =
                    sample.timeMs -
                    static_cast<double>(prestartDurationMs) -
                    static_cast<double>(tickDurationMs);
            if (coarseLowerMs >= incumbent.timeMs) {
                sample = {};
                return false;
            }
        }
        const hip::finish::EarlierFinishes earlier{finishBests, hip::finish::EarlierFinishes::GroupOf(slot, candidateCount)};
        if ((sample.timeMs - static_cast<double>(tickDurationMs)) * 1000000.0 >= static_cast<double>(earlier.Bound())) {
            sample = {};
            return false;
        }
        return true;
    };
    const auto refine = [&](const std::uint32_t slot) {
    DeviceSample &sample = candidateBestSamples[slot + 1u];
    hip::finish::Refinement &refinement =
            finishRefinements[slot];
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
    bool hasNextEvent =
            eventCount != 0u && inputCursor.Next(&nextEvent);
    // (on the stack: in the lane's memory it took a third to two thirds of this kernel's speed on an RTX 5060, and the core's stack is
    // the larger one)
    SearchStateStorage<State> stateStorage;
    State &state = stateStorage.value;
    LoadSearchState<State, SimulateStunts>(state, branchState);
    state.candidateId =
            static_cast<std::uint32_t>(sample.candidateId);
    // The car as the substep begins that is searched, in the records' place for its tick (read by then): the next launch finds it there.
    HipCandidatePhysicsState &kept = finishCheckpointStates[slot];
    const bool withinSubstep = refinement.left == hip::finish::Refinement::Substep;
    hip::collision::HipCollisionSearchScratch candidateScratch{
            0u,
            0u,
            0u,
            false,
            false,
            collisionScratch,
            shapeCollisionScratch,
            shapeWorldScratch,
            movingBoundsScratch,
            surfaceHitScratch,
            meshRangeScratch,
            meshCellScratch,
            worker,
            scratchStride,
            shapeCapacity};
    candidateScratch.responseOrderStorage =
            responseOrderScratch;
    DeviceControlState controlState = *mutableBoundaryControls;
    std::uint32_t firstTickIndex = 0u;
    auto scripts = hip::race_scripts::OpenLaunch<Scripted>(
            static_cast<HipCandidatePhysicsState &>(state),
            configurationData, sceneData, scriptLaunch, slot, false);
    bool atCheckpoint = false;
    std::uint32_t lastPause = 0u;   // (from later ticks on the next launch would begin at the branch again)
    if constexpr (!SimulateStunts) {
        const std::uint32_t firstEvaluationTick =
                evaluationStartTimeMs <= branchTimeMs
                ? 0u
                : static_cast<std::uint32_t>(
                          (evaluationStartTimeMs - branchTimeMs) /
                                  tickDurationMs -
                          1u);
        const std::uint32_t targetTickIndex =
                firstEvaluationTick + sample.evaluationTick;
        lastPause = targetTickIndex;
        const std::uint32_t checkpointTick =
                finishCheckpointTicks == nullptr
                ? FinishCheckpointInvalidTick
                : finishCheckpointTicks[slot];
        if (finishCheckpointStates != nullptr &&
            checkpointTick != FinishCheckpointInvalidTick &&
            targetTickIndex >= checkpointTick) {
            hip::race::CopyWhole(finishCheckpointStates[slot], static_cast<HipCandidatePhysicsState &>(state));
            firstTickIndex = checkpointTick;
            atCheckpoint = true;
            const std::int64_t checkpointPublicTime =
                    branchTimeMs +
                    static_cast<std::int64_t>(firstTickIndex) *
                            tickDurationMs;
            const std::int64_t checkpointSuffixTime =
                    checkpointPublicTime - mutableFromTimeMs;
            while (hasNextEvent &&
                   nextEvent.timeMs <= checkpointSuffixTime) {
                ApplyControlEvent(
                        controlState, nextEvent, mutableFromTimeMs);
                hasNextEvent = inputCursor.Next(&nextEvent);
            }
        }
    }
    if constexpr (Scripted) {
        if (atCheckpoint || withinSubstep) {
            scripts.TakeKept();
        } else {
            scripts = hip::race_scripts::OpenLaunch<true>(
                    static_cast<HipCandidatePhysicsState &>(state),
                    configurationData, sceneData, scriptLaunch, slot);
        }
    }
    // Whether that is all of this candidate.
    const auto answered = [&](hip::physics::Status physicsStatus) {
        if constexpr (Scripted) {
            if (scripts.Failed()) {
                statuses[slot] = scripts.unsupported
                        ? DeviceCandidateStatus::CapacityExceeded
                        : DeviceCandidateStatus::ScriptMemoryExceeded;
                return true;
            }
        }
        if (physicsStatus != hip::physics::Status::Success ||
            refinement.failed) {
            statuses[slot] =
                    DeviceCandidateStatus::UnsupportedPhysicsTransition;
            return true;
        }
        if (refinement.rejected) {
            sample = {};
            return true;
        }
        if (refinement.present) {
            if (refinement.estimate.lowerBoundNs < prestartNs ||
                refinement.estimate.upperBoundNs < prestartNs) {
                statuses[slot] =
                        DeviceCandidateStatus::
                                UnsupportedPhysicsTransition;
                return true;
            }
            sample.score = static_cast<double>(
                    refinement.estimate.upperBoundNs - prestartNs);
            sample.timeMs = sample.score / 1000000.0;
            sample.preciseFinish = true;
            return true;
        }
        return false;
    };
    const auto tried = [&]() {
        ++ran;
        return over();
    };
    const hip::finish::EarlierFinishes earlier{finishBests, hip::finish::EarlierFinishes::GroupOf(slot, candidateCount)};
    if (withinSubstep) {
        hip::finish::RefineSubstep<
                false, true, true, true,
                EightOrderedEllipsoids, true>(
                static_cast<const HipPackedSceneHeader *>(sceneData),
                hip::race_scripts::CarConfiguration(configurationData, kept, scripts),   // (no substep changes which it is)
                kept, state, candidateScratch, refinement, 1u, incumbentUpperNs, scripts, earlier, tried);
        if (!answered(hip::physics::Status::Success)) *running = 1u;
        return;
    }
    refinement.left = hip::finish::Refinement::Nothing;
    for (std::uint32_t tickIndex = firstTickIndex;
         tickIndex < timelineTickCount; ++tickIndex) {
        if ((tickIndex & 63u) == 0u &&
            *reinterpret_cast<volatile const std::uint32_t *>(
                    cancellation) != 0u) {
            statuses[slot] = DeviceCandidateStatus::Cancelled;
            return;
        }
        if constexpr (!Scripted && !SimulateStunts) {
            // (the tick with the finish has 24 tries to come: a launch does not begin it late)
            if (tickIndex != firstTickIndex && tickIndex <= lastPause && over()) {
                hip::race::CopyWhole(static_cast<const HipCandidatePhysicsState &>(state), finishCheckpointStates[slot]);
                finishCheckpointTicks[slot] = tickIndex;
                refinement.left = hip::finish::Refinement::Attempt;
                *running = 1u;
                return;
            }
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
        if constexpr (SimulateStunts) {
            tick.stuntsInput =
                    StuntsFromState(controlState, prestartDurationMs);
        }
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
            if constexpr (SimulateStunts) {
                hip::stunts::ApplyRespawnPenalty(state.stunts);
            }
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
                hip::finish::StepAndRefine<
                        false, true, true, true,
                        EightOrderedEllipsoids, true>(
                        static_cast<const HipPackedSceneHeader *>(
                                sceneData),
                        hip::race_scripts::CarConfiguration(
                                configurationData, state, scripts),
                        state, tick, candidateScratch, refinement,
                        kept,
                        1u,
                        incumbentUpperNs, scripts,
                        earlier, tried);
        if (answered(physicsStatus)) return;
        if (refinement.left != hip::finish::Refinement::Nothing) {
            *running = 1u;
            return;
        }
        ++ran;
        if constexpr (SimulateStunts) {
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
            if (state.race.progress.raceCompleted) {
                hip::finish::FinishAtTickStart(
                        tick, incumbentUpperNs, refinement);
            }
            if (answered(hip::physics::Status::Success)) return;
        }
        hip::race_scripts::FinishStep(
                configurationData, state, tick.timeMs, scripts);
        state.firstStep = false;
        ++state.controlCursor;
    }
    statuses[slot] =
            DeviceCandidateStatus::UnsupportedPhysicsTransition;
    };
    // Each thread takes the next that needs it, so that the warps are full.
    for (;;) {
        std::uint32_t slot;
        do {
            slot = firstSlot + atomicAdd(taken, 1u);
            if (slot >= endSlot) return;
        } while (!refines(slot));
        if (ran != 0u && (ran >= limits.ticks || (limits.time != 0u && SliceIsOver(SliceTimer(), started, lastStep, limits.time)))) {
            if (finishRefinements[slot].left == hip::finish::Refinement::Nothing) finishRefinements[slot].left = hip::finish::Refinement::Attempt;
            *running = 1u;
            continue;
        }
        if (limits.time != 0u) asked = SliceTimer();
        refine(slot);
    }
}


}  // namespace
}  // namespace forevervalidator::simulation
