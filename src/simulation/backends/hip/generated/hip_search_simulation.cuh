// Generated from src/simulation/backends/cuda/cuda_search_simulation.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// The present kernel that drives attempts: all of the physics, any target. (Its instances: hip_search_simulation.cu, hip_search_scripts.cu.)
#include "simulation/backends/hip/generated/hip_search_device.cuh"

namespace forevervalidator::simulation {
namespace {

template <
        typename State,
        bool SimulateStunts,
        HipHandlingSpecialization Handling,
        bool EightOrderedEllipsoids,
        bool Scripted>
__global__ FOREVERVALIDATOR_HIP_SEARCH_LAUNCH_BOUNDS(
        SimulationBlockSize,
        SimulationKernelMinimumBlocksPerSm) void SimulateSearchCandidatesKernel(
        const void *__restrict__ sceneData,
        const void *__restrict__ configurationData,
        const HipCandidateState *__restrict__ branchState,
        const DeviceControlState *__restrict__ mutableBoundaryControls,
        const HipControlTick *__restrict__ baselineTicks,
        std::uint32_t timelineTickCount,
        const HipSearchEvaluatorConfiguration *__restrict__ evaluator,
        const HipSearchConditionInstruction *__restrict__ condition,
        std::uint32_t conditionInstructionCount,
        double lastImprovementTimeSeconds,
        double lastRestartTimeSeconds,
        double currentTimeSeconds,
        std::uint32_t tickDurationMs,
        std::uint32_t prestartDurationMs,
        std::int64_t branchTimeMs,
        std::int64_t mutableFromTimeMs,
        std::int64_t evaluationStartTimeMs,
        std::uint32_t evaluationTickCount,
        std::uint64_t firstCandidateId,
        std::uint32_t candidateCount,
        bool baseline,
        std::uint32_t eventCapacity,
        DeviceSample *__restrict__ candidateBestSamples,
        HipCandidatePhysicsState *__restrict__ finishCheckpointStates,
        std::uint32_t *__restrict__ finishCheckpointTicks,
        const HipSearchInputEvent *__restrict__ baselineInputs,
        std::uint32_t baselineInputCount,
        const HipSearchInputEvent *__restrict__ candidateEvents,
        const std::int32_t *__restrict__ candidateInputValues,
        const std::uint32_t *__restrict__ compactInputOffsets,
        std::uint32_t compactInputCount,
        bool compactRandomSteeringPipeline,
        bool compactEditPipeline,
        bool sparseMutationPipeline,
        hip::candidate_events::CoalescedEditStorage candidateEdits,
        sparse_events::Storage sparseCandidateEvents,
        const std::uint32_t *__restrict__ eventCounts,
        DeviceCandidateStatus *__restrict__ statuses,
        const bool *__restrict__ activeCandidates,
        hip::collision::HipCollisionSearchTile *__restrict__
                collisionScratch,
        hip::collision::HipCollisionSearchTile *__restrict__
                shapeCollisionScratch,
        GmIso4 *__restrict__ shapeWorldScratch,
        GmBoxAligned *__restrict__ movingBoundsScratch,
        hip::collision::HipCollisionSurfaceHit *
                __restrict__ surfaceHitScratch,
        hip::collision::HipCollisionMeshRange *
                __restrict__ meshRangeScratch,
        std::uint32_t *__restrict__ meshCellScratch,
        std::uint16_t *__restrict__ responseOrderScratch,
        std::uint32_t scratchStride,
        std::uint32_t shapeCapacity,
        const std::uint32_t *__restrict__ cancellation,
        bool resumedLaunch,
        SliceLimits limits,
        std::uint32_t *__restrict__ running,
        std::uint32_t *__restrict__ resumeWords,
        CandidatePool pool,
        TemporalBuffers temporal,
        BaselineSnapshots snapshots,
        const DistanceBounds *__restrict__ distanceBounds,
        HipRaceScriptLaunch scriptLaunch) {
    // (a launch may have more blocks than the card runs at once, two for each place on an RX 9070 XT: those that come later have the time that is
    // left and not a slice of their own: a tick of each car at the least, or none where the cars can wait in their records)
    const std::uint64_t started = limits.time == 0u ? 0u : pool.taken != nullptr ? LaunchStarted(running + SliceSlots) : SliceTimer();
    const bool sliced = resumedLaunch || limits.Any();
    // Runs one candidate, whole or within the slice's limits; whether it is
    // to go on in a later slice. The worker (this thread) has the scratch
    // memory, and the slot the candidate's inputs and results. `from` has the
    // record of the slice before; without a pool it is the lane's own.
    const std::uint32_t worker =
            blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ std::uint32_t block;
    // (the block goes on with candidates of the slice before)
    __shared__ std::uint32_t held;
    __shared__ std::uint32_t paused;
    // (a candidate of this block's ran in this launch)
    __shared__ std::uint32_t worked;
    std::uint64_t lastTick = 0u;   // how long the last tick that this worker drove took, by the slices' clock
    const auto simulate = [&](const std::uint32_t lane,
                              const std::uint32_t from) -> bool {
    const std::uint32_t slot =
#if FOREVERVALIDATOR_SEARCH_CORE
            pool.cold != nullptr ? pool.who[lane] :
#endif
            snapshots.count == 0u ? lane : snapshots.order[lane];
    if (!activeCandidates[slot]) {
        return false;
    }
    // a slice after the candidate's first resumes it where the one before
    // left it
    bool resumed = resumedLaunch;
    std::uint32_t coldUntil = UINT32_MAX;
    // (its records are the workers', from slice to slice)
    const bool pooled = pool.blocks != 0u && pool.cold == nullptr;
    if (pooled) {
        resumed = held != 0u;
    } else if (resumed) {
        const std::uint32_t progress = resumeWords[lane];
        if (progress == ResumeOver) return false;
#if FOREVERVALIDATOR_SEARCH_CORE
        if (pool.cold != nullptr) coldUntil = progress & ResumeColdUntil;
#endif
    }
    const bool recordsEnd = sliced && !pooled;
    worked = 1u;
    const std::uint64_t candidateId = firstCandidateId + slot;
    const HipSearchInputEvent *events =
            candidateEvents == nullptr
            ? nullptr
            : candidateEvents +
                      static_cast<std::uint64_t>(slot) * eventCapacity;
    const std::uint32_t eventCount = eventCounts[slot];
    const auto ownInputs = [&]() {
        return CandidateInputCursor(
                baselineInputs, baselineInputCount, events,
                candidateInputValues, compactInputOffsets,
                compactRandomSteeringPipeline, compactEditPipeline,
                sparseMutationPipeline, candidateEdits,
                sparseCandidateEvents, eventCount, slot, candidateCount);
    };
    CandidateInputCursor inputCursor = ownInputs();
    HipSearchInputEvent nextEvent{};
    bool hasNextEvent = !resumed &&
            eventCount != 0u && inputCursor.Next(&nextEvent);
    const HipSearchEvaluatorConfiguration &configuredEvaluator =
            *evaluator;
    const DeviceSample incumbent = candidateBestSamples[0];
    const double lastImprovingTimeMs =
            LastImprovingTimeMs(configuredEvaluator, incumbent);
    if (!resumed &&
        (!ValidPackedInputs(sceneData, configurationData) ||
         branchState->schemaVersion != HipCandidateState::SchemaVersion ||
         branchState->vehicle.wheels.count != hip::facts::WheelCount(branchState->vehicle))) {
        statuses[slot] =
                DeviceCandidateStatus::UnsupportedPhysicsTransition;
        if (recordsEnd) {
            resumeWords[lane] = ResumeOver;
        }
        return false;
    }

    // (on the stack: in the lane's memory it took a third to two thirds of this kernel's speed on an RTX 5060, and the core's stack is
    // the larger one)
    SearchStateStorage<State> stateStorage;
    State &state = stateStorage.value;
    // (0: the branch itself)
    const std::uint32_t snapshot =
            resumed || snapshots.count == 0u ? 0u : snapshots.At(slot);
    if (!resumed && snapshot == 0u) {
        LoadSearchState<State, SimulateStunts>(state, branchState);
        state.candidateId = static_cast<std::uint32_t>(candidateId);
    }
    const auto emptyScratch = [&]() {
        hip::collision::HipCollisionSearchScratch scratch{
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
                worker,
                scratchStride,
                shapeCapacity};
        scratch.responseOrderStorage = responseOrderScratch;
        return scratch;
    };
    hip::collision::HipCollisionSearchScratch candidateScratch =
            emptyScratch();
    DeviceControlState controlState = *mutableBoundaryControls;
    bool evaluatorReported = false;
    const bool maximize = MaximizesScore(configuredEvaluator.kind, configuredEvaluator.optionFlags);
    DeviceSample localBest;
    std::uint32_t evaluationIndex = 0u;
    std::uint32_t tickIndex = 0u;
    // The conditions' windowed rules: the `once` ones met so far; and
    // whether the target has its result (the run then goes on only to judge
    // them), and the evaluation's last tick (past it, only them).
    std::uint32_t windowsMet = configuredEvaluator.conditionWindowsMetBefore;
    // (kept in its buffer from one slice to the next)
    experimental::TemporalHistory *history = temporal.At(slot);
    if (history != nullptr && !resumed) {
        if (snapshot != 0u) snapshots.CopyHistory(snapshot, temporal.wordStride / 2u, history);
        else history->Clear();
    }
    bool targetDone = false;
    experimental::VelocityHold velocityHold;
    const bool holdVelocity =
            configuredEvaluator.kind == HipSearchEvaluatorKind::Velocity &&
            (configuredEvaluator.optionFlags & experimental::kVelocityHoldOptionFlag) != 0u;
    const std::int64_t evaluationEndTimeMs =
            evaluationStartTimeMs + static_cast<std::int64_t>(evaluationTickCount - 1u) * tickDurationMs;
    // Where the candidate's record is.
    const bool together = pool.recordWords != 0u;
    std::uint32_t *const recordAt = together ? CoreRecordAt(resumeWords, pool.resumeStride, pool.recordWords, lane) : resumeWords;
    const std::uint32_t recordStride = together ? 1u : pool.resumeStride, recordSlot = together ? 0u : from;
    if (resumed || snapshot != 0u) {
        ResumeRecord<false> record(
                resumed ? recordAt
                        : const_cast<std::uint32_t *>(snapshots.words) +
                                  static_cast<std::size_t>(snapshot) *
                                          snapshots.recordWords,
                resumed ? recordStride : 1u,
                resumed ? recordSlot : 0u);
        TransferSimulationLoop(
                record, tickIndex, state, inputCursor,
                nextEvent, hasNextEvent, controlState, localBest,
                evaluationIndex, evaluatorReported, windowsMet, targetDone, velocityHold);
    }
    if (!resumed && snapshot != 0u) {
        // What the record has of the baseline's own: the candidate and its
        // inputs so far (they move the car as the baseline's, but need not be
        // the same ones: what is held under them shows later).
        controlState = *mutableBoundaryControls;
        state.candidateId = static_cast<std::uint32_t>(candidateId);
        inputCursor = ownInputs();
        hasNextEvent = eventCount != 0u && inputCursor.Next(&nextEvent);
        const std::int64_t doneTime =
                branchTimeMs +
                static_cast<std::int64_t>(tickIndex) * tickDurationMs -
                mutableFromTimeMs;
        while (hasNextEvent && nextEvent.timeMs <= doneTime) {
            ApplyControlEvent(controlState, nextEvent, mutableFromTimeMs);
            hasNextEvent = inputCursor.Next(&nextEvent);
        }
        if (localBest.valid) {
            localBest.candidateId = candidateId;
            localBest.candidateSlot = slot;
            localBest.eventCount = eventCount;
            localBest.logicalOrder = 1u +
                    static_cast<std::uint64_t>(slot) * evaluationTickCount +
                    localBest.evaluationTick;
            localBest.mutation = !baseline;
        }
    }
    if (*reinterpret_cast<volatile const std::uint32_t *>(
                cancellation) != 0u) {
        statuses[slot] = DeviceCandidateStatus::Cancelled;
        candidateBestSamples[slot + 1u] = localBest;
        if (recordsEnd) resumeWords[lane] = ResumeOver;
        return false;
    }
    if (!resumed && finishCheckpointTicks != nullptr) {
        finishCheckpointTicks[slot] = FinishCheckpointInvalidTick;
    }
    if constexpr (Scripted) {
        if (!resumed) scriptLaunch.start = snapshots.ScriptsAt(snapshot, scriptLaunch.start);
    }
    auto scripts = hip::race_scripts::OpenLaunch<Scripted>(
            state, configurationData, sceneData, scriptLaunch, slot, !resumed);
    // (over, unless this slice ends with it still running)
    if (recordsEnd) {
        resumeWords[lane] = ResumeOver;
    }
    bool paused = false;
    std::uint64_t tickBegan = 0u;
    for (std::uint32_t ran = 0u; tickIndex < timelineTickCount;
         ++tickIndex, ++ran) {
        if (limits.time != 0u) {
            const std::uint64_t now = SliceTimer();
            if (ran != 0u) lastTick = now - tickBegan;
            tickBegan = now;
        }
        if (sliced && ran != 0u &&
            (ran >= limits.ticks || tickIndex >= coldUntil ||
             (limits.time != 0u &&
              SliceIsOver(tickBegan, started, lastTick, limits.time)))) {
            paused = true;
            break;
        }
        if ((tickIndex & 63u) == 0u &&
            *reinterpret_cast<volatile const std::uint32_t *>(
                    cancellation) != 0u) {
            statuses[slot] = DeviceCandidateStatus::Cancelled;
            candidateBestSamples[slot + 1u] = localBest;
            return false;
        }
        const std::int64_t publicTime =
                branchTimeMs +
                static_cast<std::int64_t>(tickIndex + 1u) *
                        tickDurationMs;
        if (!targetDone && tickIndex != 0u &&
            static_cast<double>(publicTime - tickDurationMs) >=
                    lastImprovingTimeMs) {
            candidateBestSamples[slot + 1u] = DeviceSample{};
            return false;
        }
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
        if constexpr (!SimulateStunts) {
            // (with scripts, every tick: they are not driven again)
            if (finishCheckpointStates != nullptr &&
                (Scripted || tickIndex % FinishCheckpointInterval == 0u ||
                 (ran == 0u && (!resumed || coldUntil != UINT32_MAX))) &&
                !state.race.progress.raceCompleted) {
                hip::race::CopyWhole(static_cast<const HipCandidatePhysicsState &>(state), finishCheckpointStates[slot]);
                finishCheckpointTicks[slot] = tickIndex;
                if constexpr (Scripted) scripts.Keep();
            }
        }
        const GmVec3 previousPosition = state.body.current.position;
        const GmVec3 previousVelocity = state.body.current.linearSpeed;
        if (configuredEvaluator.kind == HipSearchEvaluatorKind::GateEntry) {
            KeepRotationForGates(state.body.current.rotationQuat, velocityHold);
        }
        // the values the programs read as this tick's previous one
        double previousValues[HipSearchMaximumPreviousValues];
        ReadPreviousValues(configuredEvaluator, state, previousValues);
        const CheckpointProgressBefore checkpointBefore{
                state.race.progress.currentLapCheckpointCount,
                state.race.progress.totalCheckpointEventCount,
                state.race.progress.completedLapCount,
                state.race.progress.finishCount};
        if (const std::uint32_t awaited = AwaitedEvent(configuredEvaluator, state.race.progress.requiredCheckpointCount); awaited != 0u) {
            hip::race::AwaitEvent(state.race, awaited);
        }
        ApplyControlPrefix(state, tick);
        if (!Scripted && !state.firstStep) {
            hip::race_clips::PrepareStep(
                    state, tick,
                    static_cast<const
                            HipPackedStaticConfigurationHeader *>(
                            configurationData),
                    candidateScratch.carKept.bodyConstants);
        }
        state.vehicle.mobil.absorbContactEnabled = true;
        state.vehicle.mobil.physicsUpdatesEnabled =
                (tick.actionFlags &
                 HipControlActionSuppressVehicleForceCallbacks) ==
                0u;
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
        // the Distance target: measured where the physics looks for contacts
        double checkDistance = 1e300;
        std::uint32_t checks = 0u;
        const HipCheckpointSlots slotsBeforeStep = state.race.checkpointSlotsPassed;
        DistanceCheckObserver checkObserver;
        // (nothing below reads it on a tick that is not judged)
        if (configuredEvaluator.kind == HipSearchEvaluatorKind::Distance &&
            !targetDone && publicTime >= evaluationStartTimeMs &&
            publicTime <= evaluationEndTimeMs) {
            checkObserver = {&configuredEvaluator,
                             hip::race_scripts::CarConfiguration(
                                     configurationData, state, scripts),
                             &slotsBeforeStep, &checkDistance, &checks,
                             distanceBounds,
                             distanceBounds == nullptr || Scripted
                                     ? 1e300
                                     : DistanceCutoff(configuredEvaluator,
                                                      state, localBest,
                                                      incumbent)};
        }
        // (as the respawn's repair of body.temporary below)
        const bool programsReadTickStart = Scripted ||
                conditionInstructionCount != 0u ||
                configuredEvaluator.conditionWindowCount != 0u ||
                configuredEvaluator.kind == HipSearchEvaluatorKind::Scripted ||
                history != nullptr;
        const hip::physics::Status physicsStatus =
                hip::physics::Step<
                        false,
                        true,
                        true,
                        true,
                        EightOrderedEllipsoids,
                        true,
                        SimulateStunts && !FOREVERVALIDATOR_GPU_SEARCH_UNSEEN,
                        Handling,
                        SimulateStunts>(
                        static_cast<const HipPackedSceneHeader *>(
                                sceneData),
                        hip::race_scripts::CarConfiguration(
                                configurationData, state, scripts),
                        state, candidateScratch, checkObserver, scripts,
                        programsReadTickStart);
        if (Scripted || tick.respawnAtCheckpointCount != 0u) {
            // (the tick before's for the programs, as the CPU reads it: the
            // respawn moved the car after it)
            state.body.temporary.position = previousPosition;
            state.body.temporary.linearSpeed = previousVelocity;
        }
        // (a tick that takes a checkpoint is measured at its end: which
        // triggers count changed within it)
        const double *atChecks = checks != 0u && SameSlots(slotsBeforeStep, state.race.checkpointSlotsPassed)
                ? &checkDistance : nullptr;
        if (physicsStatus != hip::physics::Status::Success) {
            statuses[slot] =
                    DeviceCandidateStatus::UnsupportedPhysicsTransition;
            candidateBestSamples[slot + 1u] = localBest;
            return false;
        }
        if constexpr (SimulateStunts) {
            const hip::stunts::Status stuntStatus =
                    hip::stunts::Update(state, tick);
            if (stuntStatus != hip::stunts::Status::Success) {
                statuses[slot] =
                        DeviceCandidateStatus::CapacityExceeded;
                candidateBestSamples[slot + 1u] = localBest;
                return false;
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
                candidateBestSamples[slot + 1u] = DeviceSample{};
                return false;
            }
        }
        hip::race_scripts::FinishStep(
                configurationData, state, tick.timeMs, scripts);
        state.firstStep = false;
        ++state.controlCursor;
#if defined(CORE_SAYS_SAMPLES)
        SayCoreTick("old", slot, tickIndex, state);
#endif
        if constexpr (Scripted) {
            // This tick and all later ones count for nothing.
            if (state.race.progress.raceGivenUp) break;
        }
        std::int64_t stuntPoints = -1;
        if constexpr (SimulateStunts) {
            if (state.stunts.replayStuntsEnabled)
                stuntPoints = state.stunts.stuntsScore;
        }
        if (history) {
            AdvanceTemporalHistory(configuredEvaluator, condition, state, publicTime, tickDurationMs,
                    !targetDone && publicTime >= evaluationStartTimeMs && publicTime <= evaluationEndTimeMs,
                    previousValues, stuntPoints, *history);
        }
        if (configuredEvaluator.conditionWindowCount != 0u) {
            if (!ConditionWindowsTick(
                        configuredEvaluator, condition, state,
                        baseline ? 0u : candidateId + 1u,
                        lastImprovementTimeSeconds, lastRestartTimeSeconds,
                        currentTimeSeconds, publicTime, &windowsMet,
                        previousValues, stuntPoints, history)) {
                // (it can't meet them any more: no score)
                candidateBestSamples[slot + 1u] = DeviceSample{};
                return false;
            }
            if (targetDone || publicTime > evaluationEndTimeMs) {
                if (publicTime >= configuredEvaluator.conditionWindowsEndMs) break;
                if (state.race.progress.raceCompleted) break;
                continue;
            }
        }
        if (publicTime < evaluationStartTimeMs) {
            continue;
        }
        if (conditionInstructionCount != 0u &&
            !EvaluateCondition(
                    condition, conditionInstructionCount, state,
                    baseline ? 0u : candidateId + 1u,
                    lastImprovementTimeSeconds,
                    lastRestartTimeSeconds, currentTimeSeconds,
                    static_cast<double>(publicTime), previousValues, &configuredEvaluator,
                    stuntPoints, history)) {
            ++evaluationIndex;
            if (state.race.progress.raceCompleted) break;
            continue;
        }
        if (configuredEvaluator.kind ==
            HipSearchEvaluatorKind::Scripted) {
            const bool hadWinner = localBest.valid;
            const double previousBestTimeMs = localBest.timeMs;
            if (UpdateScriptedSample(
                        configuredEvaluator, state,
                        baseline ? 0u : candidateId + 1u,
                        lastImprovementTimeSeconds,
                        lastRestartTimeSeconds, currentTimeSeconds,
                        static_cast<double>(publicTime), &localBest,
                        previousValues, stuntPoints, history)) {
                localBest.mutation = !baseline;
                localBest.candidateId = candidateId;
                localBest.candidateSlot = slot;
                // A later equal primary score (or secondary improvement)
                // must not move the primary's scoring pose to that tick.
                if (!hadWinner || localBest.timeMs != previousBestTimeMs)
                    localBest.evaluationTick = evaluationIndex;
                localBest.eventCount = eventCount;
                localBest.logicalOrder = 1u +
                        static_cast<std::uint64_t>(slot) *
                                evaluationTickCount + localBest.evaluationTick;
            }
            ++evaluationIndex;
            if (state.race.progress.raceCompleted) break;
            continue;
        }
        if (configuredEvaluator.kind ==
                    HipSearchEvaluatorKind::Distance &&
            DistanceTargetReached(
                    configuredEvaluator, state, checkpointBefore)) {
            DeviceSample sample{};
            sample.score = static_cast<double>(publicTime);
            sample.timeMs = static_cast<double>(publicTime);
            sample.candidateId = candidateId;
            sample.candidateSlot = slot;
            sample.evaluationTick = evaluationIndex;
            sample.eventCount = eventCount;
            sample.logicalOrder =
                    1u +
                    static_cast<std::uint64_t>(slot) *
                            evaluationTickCount +
                    evaluationIndex;
            sample.mutation = !baseline;
            sample.valid = true;
            if (StrictlyBetter(sample, localBest, maximize)) {
                localBest = sample;
            }
            if (configuredEvaluator.conditionWindowCount != 0u &&
                publicTime < configuredEvaluator.conditionWindowsEndMs) {
                targetDone = true;
                if (state.race.progress.raceCompleted) break;
                continue;
            }
            candidateBestSamples[slot + 1u] = localBest;
            return false;
        }
        if (configuredEvaluator.kind ==
            HipSearchEvaluatorKind::CheckpointEvent) {
            if (CheckpointEventAccepted(
                        configuredEvaluator, state, checkpointBefore)) {
                DeviceSample sample{};
                sample.score = static_cast<double>(publicTime);
                sample.timeMs = static_cast<double>(publicTime);
                sample.candidateId = candidateId;
                sample.candidateSlot = slot;
                sample.evaluationTick = evaluationIndex;
                sample.eventCount = eventCount;
                sample.logicalOrder =
                        1u +
                        static_cast<std::uint64_t>(slot) *
                                evaluationTickCount +
                        evaluationIndex;
                sample.mutation = !baseline;
                sample.valid = true;
                if (configuredEvaluator.conditionWindowCount != 0u &&
                    publicTime < configuredEvaluator.conditionWindowsEndMs) {
                    localBest = sample;
                    targetDone = true;
                    if (state.race.progress.raceCompleted) break;
                    continue;
                }
                candidateBestSamples[slot + 1u] = sample;
                return false;
            }
            ++evaluationIndex;
            if (state.race.progress.raceCompleted) break;
            continue;
        }
        std::uint32_t stuntsScore = 0u;
        if constexpr (SimulateStunts) {
            stuntsScore = state.stunts.stuntsScore;
        }
        DeviceSample sample =
                configuredEvaluator.kind == HipSearchEvaluatorKind::GateEntry
                ? EvaluateGates(
                          configuredEvaluator, state, previousPosition, previousVelocity,
                          static_cast<double>(publicTime - tickDurationMs),
                          static_cast<double>(publicTime),
                          state.race.progress.raceCompleted, velocityHold,
                          &evaluatorReported)
                : EvaluateState(
                configuredEvaluator, state, previousPosition, previousVelocity,
                static_cast<double>(publicTime - tickDurationMs),
                static_cast<double>(publicTime),
                stuntsScore,
                &evaluatorReported,
                atChecks);
        if (holdVelocity && sample.valid) {
            sample.valid = velocityHold.Observe(
                    tickIndex, static_cast<std::uint32_t>(configuredEvaluator.values[7]),
                    configuredEvaluator.values[8], sample.score);
        }
        sample.candidateId = candidateId;
        sample.candidateSlot = slot;
        sample.evaluationTick = evaluationIndex;
        sample.eventCount = eventCount;
        sample.logicalOrder =
                1u +
                static_cast<std::uint64_t>(slot) *
                        evaluationTickCount +
                evaluationIndex;
        sample.mutation = !baseline;
        if (StrictlyBetter(sample, localBest, maximize)) {
            localBest = sample;
        }
        ++evaluationIndex;
        if (evaluatorReported &&
            (configuredEvaluator.kind ==
                     HipSearchEvaluatorKind::GateEntry ||
             configuredEvaluator.kind ==
                     HipSearchEvaluatorKind::VolumeEntry ||
             configuredEvaluator.kind ==
                     HipSearchEvaluatorKind::CustomVolumeEntry ||
             configuredEvaluator.kind ==
                     HipSearchEvaluatorKind::ConditionTimeEarliest ||
             configuredEvaluator.kind ==
                     HipSearchEvaluatorKind::ConditionTimeLatest)) {
            if (configuredEvaluator.conditionWindowCount != 0u &&
                publicTime < configuredEvaluator.conditionWindowsEndMs) {
                targetDone = true;
                if (state.race.progress.raceCompleted) break;
                continue;
            }
            candidateBestSamples[slot + 1u] = localBest;
            return false;
        }
        if (configuredEvaluator.kind ==
            HipSearchEvaluatorKind::FinishTime) {
            if (evaluatorReported) {
                if (configuredEvaluator.conditionWindowCount != 0u &&
                    publicTime < configuredEvaluator.conditionWindowsEndMs) {
                    targetDone = true;
                    if (state.race.progress.raceCompleted) break;
                    continue;
                }
                candidateBestSamples[slot + 1u] = localBest;
                return false;
            }
        }
        if (state.race.progress.raceCompleted) break;   // (its finish ends an attempt for every target)
    }
    if (paused) {
        ResumeRecord<true> record(
                pooled ? pool.nextWords : recordAt,
                pooled ? pool.resumeStride : recordStride,
                pooled ? worker : recordSlot);
        TransferSimulationLoop(
                record, tickIndex, state, inputCursor,
                nextEvent, hasNextEvent, controlState, localBest,
                evaluationIndex, evaluatorReported, windowsMet, targetDone, velocityHold);
        if (pooled) {
            pool.nextLanes[worker] = lane;
            pool.nextKeys[worker] = GroupKey(state);
        } else {
            resumeWords[lane] = ResumePaused;
        }
#if FOREVERVALIDATOR_SEARCH_CORE
        if (tickIndex < coldUntil && coldUntil != UINT32_MAX) {
            resumeWords[lane] = ResumeCold | coldUntil;
        }
#endif
        return true;
    }
    if (configuredEvaluator.conditionWindowCount != 0u &&
        !ConditionWindowsMet(configuredEvaluator, windowsMet)) {
        localBest = DeviceSample{};
    }
    candidateBestSamples[slot + 1u] = localBest;
    return false;
    };

    std::uint32_t coldCount = pool.cold != nullptr ? *pool.cold : 0u;
    if (pool.cold != nullptr) {
        if (coldCount == 0u || (pool.coreWarps != nullptr && *pool.coreTurns < *pool.coreWarps) ||
            (coldCount < pool.coldLeast && *pool.coreGoesOn != 0u && *pool.coreRounds % FOREVERVALIDATOR_CORE_COLD_ROUNDS != 0u)) return;
        // (few to a warp: such ticks have little in common. But where all wait, for the same respawn or finish of the replay, full warps, and
        // each block takes group after group while there is time: with one a round 100,000 cars waited 200 rounds.)
        const std::uint32_t few = min(pool.coldCars, blockDim.x);
        const std::uint32_t cars = coldCount > 4u * gridDim.x * few ? blockDim.x : few;
        pool.blocks = max(min(coldCount, gridDim.x), (coldCount - 1u) / cars + 1u);
    }
    for (bool first = true;; first = false) {
        if (threadIdx.x == 0u) {
            if (first) worked = 0u;
            if (first) held = 0u;
            if (pool.blocks == 0u) {
                block = first ? blockIdx.x : UINT32_MAX;
                if (!first && paused != 0u) *running = 1u;
            } else if (!first && paused != 0u && pool.cold == nullptr) {
                *running = 1u;
                block = UINT32_MAX;
            } else if (first && pool.order != nullptr &&
                       pool.order[worker] != UINT32_MAX) {
                block = blockIdx.x;
                held = 1u;
            } else {
                held = 0u;
                if (!first && paused != 0u) *running = 1u;   // (one that the core goes on with)
                // (others may be left that no block has taken. One that has
                // only seen candidates with nothing to run goes on)
                const bool over = (first ? pool.cold != nullptr : worked != 0u) && limits.time != 0u &&
                        SliceIsOver(SliceTimer(), started, lastTick, limits.time);
                block = *reinterpret_cast<volatile std::uint32_t *>(
                        pool.taken);
                if (block < pool.blocks) {
                    if (over) {
                        *running = 1u;
                    } else {
                        block = atomicAdd(pool.taken, 1u);
                    }
                }
                if (over || block >= pool.blocks) block = UINT32_MAX;
            }
            paused = 0u;
        }
        __syncthreads();
        if (block == UINT32_MAX) return;
        std::uint32_t lane = block * blockDim.x + threadIdx.x;
        std::uint32_t from = worker;
        if (pool.cold != nullptr) {
            lane = block + threadIdx.x * pool.blocks;
            lane = lane < coldCount ? pool.cold[1u + lane] : UINT32_MAX;
            from = lane;
        } else if (held != 0u) {
            from = pool.order[worker];
            lane = from != UINT32_MAX ? pool.lanes[from] : UINT32_MAX;
        }
        if (lane == UINT32_MAX ||
            (pool.cold == nullptr && lane >= candidateCount)) {
            // (none for this worker)
        } else if (simulate(lane, from)) {
            paused = 1u;
        }
        __syncthreads();
    }
}


}  // namespace
}  // namespace forevervalidator::simulation
