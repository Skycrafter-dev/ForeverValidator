#include "simulation/backends/hip/hip_state_bridge.h"

#include "simulation/backends/scripted_lines.h"

#include <cstring>
#include <memory>

namespace forevervalidator::simulation::hip_bridge {

CudaTimelineBatchResult ToCudaResult(
        const HipTimelineBatchResult &source) {
    CudaTimelineBatchResult result;
    result.status = static_cast<CudaTimelineStatus>(source.status);
    result.metrics = BitCopy<CudaTimelineExecutionMetrics>(source.metrics);
    result.winnerCandidateIndex = source.winnerCandidateIndex;
    result.winnerCandidateId = source.winnerCandidateId;
    result.diagnostic = source.diagnostic;
    result.candidates.reserve(source.candidates.size());
    for (const HipCandidateTimelineOutput &candidate : source.candidates) {
        CudaCandidateTimelineOutput converted;
        converted.status = static_cast<CudaTimelineStatus>(candidate.status);
        converted.failureTick = candidate.failureTick;
        converted.failureDetail = candidate.failureDetail;
        converted.executedTickCount = candidate.executedTickCount;
        converted.executedRespawnCount = candidate.executedRespawnCount;
        converted.finalState = BitCopy<CudaCandidateState>(candidate.finalState);
        converted.scripts = {candidate.scripts.memory,
                             candidate.scripts.respawnCount,
                             candidate.scripts.stopped};
        converted.observations.reserve(candidate.observations.size());
        for (const HipTimelineObservation &observation :
             candidate.observations) {
            converted.observations.push_back(
                    BitCopy<CudaTimelineObservation>(observation));
        }
        result.candidates.push_back(std::move(converted));
    }
    return result;
}

HipSearchExecutorConfiguration ToHipConfiguration(
        const CudaSearchExecutorConfiguration &source) {
    HipSearchExecutorConfiguration result;
    result.deviceScene = source.deviceScene;
    result.deviceStaticConfiguration = source.deviceStaticConfiguration;
    result.branchState = BitCopy<HipCandidateState>(source.branchState);
    if (source.scripts) {
        result.scripts = BitCopy<HipPackedRaceScripts>(*source.scripts);
        result.branchScripts = {source.branchScripts.memory,
                                source.branchScripts.respawnCount,
                                source.branchScripts.stopped};
    }
    result.baselineTicks.reserve(source.baselineTicks.size());
    for (const CudaControlTick &tick : source.baselineTicks) {
        result.baselineTicks.push_back(BitCopy<HipControlTick>(tick));
    }
    result.baselineInputs.reserve(source.baselineInputs.size());
    for (const CudaSearchInputEvent &input : source.baselineInputs) {
        result.baselineInputs.push_back(BitCopy<HipSearchInputEvent>(input));
    }
    result.modifiers.reserve(source.modifiers.size());
    for (const CudaSearchModifierConfiguration &modifier : source.modifiers) {
        result.modifiers.push_back(
                BitCopy<HipSearchModifierConfiguration>(modifier));
    }
    result.changedSegmentCount = source.changedSegmentCount;
    for (const CudaSearchMutationSegment &segment : source.mutationSegments) {
        result.mutationSegments.push_back(
                {segment.minimumTimeMs, segment.maximumTimeMs});
    }
    result.smoothWeights = source.smoothWeights;
    result.evaluator = BitCopy<HipSearchEvaluatorConfiguration>(
            source.evaluator);
    result.triggerTables.triggers = source.triggerTables.triggers;
    result.triggerTables.triangles = source.triggerTables.triangles;
    for (const CudaSearchRoughTrigger &trigger : source.triggerTables.roughTriggers) {
        result.triggerTables.roughTriggers.push_back(BitCopy<HipSearchRoughTrigger>(trigger));
    }
    result.triggerTables.roughTriangles = source.triggerTables.roughTriangles;
    result.triggerTables.triggerMotions = source.triggerTables.triggerMotions;
    for (const CudaSearchTriggerMotion &motion : source.triggerTables.motions) {
        result.triggerTables.motions.push_back(BitCopy<HipSearchTriggerMotion>(motion));
    }
    result.triggerTables.motionKeys = source.triggerTables.motionKeys;
    result.triggerTables.aroundWallsOffsets = source.triggerTables.aroundWallsOffsets;
    result.aroundWallsTables = source.aroundWallsTables;
    result.aroundWallsFilled = source.aroundWallsFilled;
    if (source.condition) {
        HipSearchConditionConfiguration condition;
        condition.plainInstructionCount =
                source.condition->plainInstructionCount;
        condition.lastImprovementTimeSeconds =
                source.condition->lastImprovementTimeSeconds;
        condition.lastRestartTimeSeconds =
                source.condition->lastRestartTimeSeconds;
        condition.instructions.reserve(source.condition->instructions.size());
        for (const CudaSearchConditionInstruction &instruction :
             source.condition->instructions) {
            condition.instructions.push_back(
                    BitCopy<HipSearchConditionInstruction>(instruction));
        }
        result.condition = std::move(condition);
    }
    result.maximumBatchSize = source.maximumBatchSize;
    result.tickDurationMs = source.tickDurationMs;
    result.prestartDurationMs = source.prestartDurationMs;
    result.branchTimeMs = source.branchTimeMs;
    result.evaluationStartTimeMs = source.evaluationStartTimeMs;
    result.evaluationEndTimeMs = source.evaluationEndTimeMs;
    result.maximumEventCount = source.maximumEventCount;
    result.useLegacyMutationPipelineForTesting =
            source.useLegacyMutationPipelineForTesting;
    result.captureBestState = source.captureBestState;
    result.orderedAdmission = source.orderedAdmission;
    result.candidatesPerBaseline = source.candidatesPerBaseline;
    result.scoringReadFields.reserve(source.scoringReadFields.size());
    for (const auto field : source.scoringReadFields)
        result.scoringReadFields.push_back(static_cast<HipSearchConditionValue>(field));
    if (source.baselineStates) {
        result.baselineStates = [states = source.baselineStates](
                const std::vector<std::uint32_t> &after,
                std::vector<HipCandidateState> *found) {
            std::vector<CudaCandidateState> its;
            if (!states(after, &its)) return false;
            found->clear();
            found->reserve(its.size());
            for (const CudaCandidateState &state : its) {
                found->push_back(BitCopy<HipCandidateState>(state));
            }
            return true;
        };
    }
    result.launchMilliseconds = source.launchMilliseconds;
    result.launchTicksForTesting = source.launchTicksForTesting;
    if (source.incumbent) {
        result.incumbent = BitCopy<HipSearchIncumbent>(*source.incumbent);
        result.incumbentRows = source.incumbentRows;
    }
    return result;
}

CudaSearchBatchExecution ToCudaResult(
        const HipSearchBatchExecution &source) {
    CudaSearchBatchExecution result;
    result.status = static_cast<CudaSearchStatus>(source.status);
    result.firstCandidateId = source.firstCandidateId;
    result.evaluationCurrentTimeSeconds =
            source.evaluationCurrentTimeSeconds;
    result.candidateCount = source.candidateCount;
    result.admittedCandidateCount = source.admittedCandidateCount;
    result.evaluatedCandidateCount = source.evaluatedCandidateCount;
    result.evaluatorCalls = source.evaluatorCalls;
    result.totalMutationCount = source.totalMutationCount;
    result.mutationImprovementCount = source.mutationImprovementCount;
    result.bestChanged = source.bestChanged;
    result.best.valid = source.best.valid;
    result.best.scoringReadings.reserve(source.best.scoringReadings.size());
    for (const auto &reading : source.best.scoringReadings) {
        result.best.scoringReadings.push_back({
                static_cast<CudaSearchConditionValue>(reading.source),
                reading.x, reading.y, reading.z, reading.vector});
    }
    result.best.mutation = source.best.mutation;
    result.best.stateCaptured = source.best.stateCaptured;
    result.best.candidateId = source.best.candidateId;
    result.best.mutationCount = source.best.mutationCount;
    result.best.evaluationTick = source.best.evaluationTick;
    result.best.score = source.best.score;
    result.best.timeMs = source.best.timeMs;
    result.best.detail0 = source.best.detail0;
    result.best.detail1 = source.best.detail1;
    result.best.scriptedObjectiveCount =
            source.best.scriptedObjectiveCount;
    for (std::uint32_t i = 0u;
         i < scripted_lines::InSample(source.best.scriptedObjectiveCount); ++i) {
        result.best.objectiveScores[i] =
                source.best.objectiveScores[i];
        result.best.metricValues[i] =
                source.best.metricValues[i];
    }
    result.best.moreRows = source.best.moreRows;
    if (source.best.state != nullptr) {
        result.best.state = std::make_shared<CudaCandidateState>();
        static_assert(sizeof(*result.best.state) == sizeof(*source.best.state));
        std::memcpy(result.best.state.get(), source.best.state.get(),
                    sizeof(*result.best.state));
    }
    result.best.scripts = {source.best.scripts.memory,
                           source.best.scripts.respawnCount,
                           source.best.scripts.stopped};
    result.best.inputs.reserve(source.best.inputs.size());
    for (const HipSearchInputEvent &input : source.best.inputs) {
        result.best.inputs.push_back(BitCopy<CudaSearchInputEvent>(input));
    }
    result.residentDeviceBytes = source.residentDeviceBytes;
    result.mutationDeviceBytes = source.mutationDeviceBytes;
    result.candidateInputDeviceBytes = source.candidateInputDeviceBytes;
    result.mutationScratchDeviceBytes = source.mutationScratchDeviceBytes;
    result.winnerSelectionDeviceBytes = source.winnerSelectionDeviceBytes;
    result.hostToDeviceBytes = source.hostToDeviceBytes;
    result.deviceToHostBytes = source.deviceToHostBytes;
    result.kernelMilliseconds = source.kernelMilliseconds;
    result.scoreInitializationKernelMilliseconds =
            source.scoreInitializationKernelMilliseconds;
    result.mutationKernelMilliseconds = source.mutationKernelMilliseconds;
    result.simulationKernelMilliseconds = source.simulationKernelMilliseconds;
    result.finishRefinementKernelMilliseconds =
            source.finishRefinementKernelMilliseconds;
    result.winnerKernelMilliseconds = source.winnerKernelMilliseconds;
    result.winnerReductionKernelMilliseconds =
            source.winnerReductionKernelMilliseconds;
    result.winnerStateCaptureKernelMilliseconds =
            source.winnerStateCaptureKernelMilliseconds;
    result.finalizationKernelMilliseconds =
            source.finalizationKernelMilliseconds;
    result.simulationLaunches = source.simulationLaunches;
    result.longestLaunchMilliseconds = source.longestLaunchMilliseconds;
    result.longestLaunch = source.longestLaunch;
    result.aroundWallsReruns = source.aroundWallsReruns;
    result.simulationThreadsPerBlock = source.simulationThreadsPerBlock;
    result.simulationRegistersPerThread = source.simulationRegistersPerThread;
    result.simulationLocalBytesPerThread =
            source.simulationLocalBytesPerThread;
    result.simulationActiveBlocksPerMultiprocessor =
            source.simulationActiveBlocksPerMultiprocessor;
    result.simulationTheoreticalOccupancy =
            source.simulationTheoreticalOccupancy;
    result.bytesPerCandidate = source.bytesPerCandidate;
    result.bytesPerLane = source.bytesPerLane;
    result.releasableBytes = source.releasableBytes;
    result.sessionBytes = source.sessionBytes;
    result.lanes = source.lanes;
    result.mostLanes = source.mostLanes;
    result.diagnostic = source.diagnostic;
    return result;
}

}  // namespace forevervalidator::simulation::hip_bridge
