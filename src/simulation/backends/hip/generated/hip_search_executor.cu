// Generated from src/simulation/backends/cuda/cuda_search_executor.cu by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// The search on a card: the host's code. Its kernels: hip_search_kernels.cuh, hip_script_kernels.h, core/hip_core_kernel.h.
#include "simulation/backends/hip/generated/hip_search_executor.h"
#include "simulation/backends/hip/generated/hip_search_kernels.cuh"
#include "simulation/backends/hip/generated/hip_search_launches.cuh"
#if FOREVERVALIDATOR_SEARCH_CORE
#include "simulation/backends/hip/generated/core/hip_core_launches.h"
#endif

namespace forevervalidator::simulation {

namespace {
// The kernels under their names, as they are launched below.
const auto SeedCandidateBestSamplesKernel = SearchKernelAs<SeedCandidateBestSamples>(HipSearchKernel(SearchKernel::SeedCandidateBestSamples));
const auto TallySearchBatchKernel = SearchKernelAs<TallySearchBatch>(HipSearchKernel(SearchKernel::TallySearchBatch));
const auto TellSearchSlotsKernel = SearchKernelAs<TellSearchSlots>(HipSearchKernel(SearchKernel::TellSearchSlots));
const auto FindChunkBestsKernel = SearchKernelAs<FindChunkBests>(HipSearchKernel(SearchKernel::FindChunkBests));
const auto SelectWinnerKernel = SearchKernelAs<SelectWinner>(HipSearchKernel(SearchKernel::SelectWinner));
const auto SelectScriptedWinnerKernel = SearchKernelAs<SelectScriptedWinner>(HipSearchKernel(SearchKernel::SelectScriptedWinner));
const auto SelectOrderedWinnerKernel = SearchKernelAs<SelectOrderedWinner>(HipSearchKernel(SearchKernel::SelectOrderedWinner));
const auto GroupLanesKernel = SearchKernelAs<GroupLanes>(HipSearchKernel(SearchKernel::GroupLanes));
const auto FinalizeSearchBatchKernel = SearchKernelAs<FinalizeSearchBatch>(HipSearchKernel(SearchKernel::FinalizeSearchBatch));
const auto GenerateSearchCandidatesKernel = SearchKernelAs<GenerateSearchCandidates>(HipSearchKernel(SearchKernel::GenerateSearchCandidates));
const auto EncodeSearchCandidateEditsKernel = SearchKernelAs<EncodeSearchCandidateEdits>(HipSearchKernel(SearchKernel::EncodeSearchCandidateEdits));
const auto CountStartsKernel = SearchKernelAs<CountStarts>(HipSearchKernel(SearchKernel::CountStarts));
const auto SumStartsKernel = SearchKernelAs<SumStarts>(HipSearchKernel(SearchKernel::SumStarts));
const auto PlaceStartsKernel = SearchKernelAs<PlaceStarts>(HipSearchKernel(SearchKernel::PlaceStarts));
const auto ReadCandidateControlsKernel = SearchKernelAs<ReadCandidateControls>(HipSearchKernel(SearchKernel::ReadCandidateControls));
const auto JoinAlikeCandidatesKernel = SearchKernelAs<JoinAlikeCandidates>(HipSearchKernel(SearchKernel::JoinAlikeCandidates));
const auto SettleAlikeCandidatesKernel = SearchKernelAs<SettleAlikeCandidates>(HipSearchKernel(SearchKernel::SettleAlikeCandidates));
const auto ReadBeginningsKernel = SearchKernelAs<ReadBeginnings>(HipSearchKernel(SearchKernel::ReadBeginnings));
const auto MeetInBeginningsKernel = SearchKernelAs<MeetInBeginnings>(HipSearchKernel(SearchKernel::MeetInBeginnings));
const auto LeaveBeginningsKernel = SearchKernelAs<LeaveBeginnings>(HipSearchKernel(SearchKernel::LeaveBeginnings));
const auto ProveBeginningsKernel = SearchKernelAs<ProveBeginnings>(HipSearchKernel(SearchKernel::ProveBeginnings));
const auto SortForksApartKernel = SearchKernelAs<SortForksApart>(HipSearchKernel(SearchKernel::SortForksApart));
const auto SortForksWithinKernel = SearchKernelAs<SortForksWithin>(HipSearchKernel(SearchKernel::SortForksWithin));
const auto PlaceForksKernel = SearchKernelAs<PlaceForks>(HipSearchKernel(SearchKernel::PlaceForks));
const auto PlaceLanesKernel = SearchKernelAs<PlaceLanes>(HipSearchKernel(SearchKernel::PlaceLanes));
const auto ShareCandidateResultsKernel = SearchKernelAs<ShareCandidateResults>(HipSearchKernel(SearchKernel::ShareCandidateResults));

template<typename... Arguments, std::size_t... Indices>
hipError_t LaunchRuntimeKernelImpl(
        const void *function,
        std::uint32_t blocks,
        std::uint32_t blockSize,
        std::tuple<Arguments...> &arguments,
        std::index_sequence<Indices...>,
        std::size_t sharedBytes = 0u) {
    std::array<void *, sizeof...(Arguments)> pointers{
            static_cast<void *>(&std::get<Indices>(arguments))...};
    return hipLaunchKernel(reinterpret_cast<const void*>(
            function),
            dim3(blocks, 1u, 1u),
            dim3(blockSize, 1u, 1u),
            pointers.data(),
            sharedBytes,
            nullptr);
}

template<typename... Arguments>
hipError_t LaunchRuntimeKernel(
        const void *function,
        std::uint32_t blocks,
        Arguments... arguments) {
    std::tuple<Arguments...> storage(arguments...);
    return LaunchRuntimeKernelImpl(
            function,
            blocks,
            SimulationBlockSize,
            storage,
            std::index_sequence_for<Arguments...>{});
}


}  // namespace

// Running ahead. One attempt's ticks follow one another, so a batch takes as
// long as its longest attempt even if the GPU is almost empty; a small batch
// therefore runs the attempts after it as well, as many as are worth it, and
// the next calls only choose their best among them. An attempt's result
// follows from its number and the baseline, and what does not improve on a
// best does not improve on a later one: a batch's answer is the same whether
// it was run ahead or not. (Only the reported times differ.)
#if !defined(FOREVERVALIDATOR_SEARCH_AHEAD)
#define FOREVERVALIDATOR_SEARCH_AHEAD 262144   // attempts in one run at most (0: never ahead)
#endif
struct SearchAhead {
    // Batches of one size, one after the other, before any is run ahead: a
    // caller that tries sizes out measures each for itself.
    static constexpr std::uint32_t SettledAfter = 8u;
#if defined(FOREVERVALIDATOR_SEARCH_AHEAD_MILLISECONDS)   // (the processor's stand-in, for which a second is nothing)
    static constexpr double LongestMilliseconds = FOREVERVALIDATOR_SEARCH_AHEAD_MILLISECONDS;
#else
    static constexpr double LongestMilliseconds = 1200.0;
#endif
    static constexpr double LeastGain = 1.08;

    // The run at hand: attempts first.. in slots 0..slots-1.
    std::uint64_t first = 0u;
    std::uint32_t slots = 0u;
    std::vector<std::uint32_t> facts;

    // The calls so far.
    std::uint64_t next = 0u;        // the attempt after the last batch
    std::uint64_t since = 0u;       // attempts since this session began, or the numbers jumped
    std::uint64_t stretch = 0u;     // how many followed one another before a jump (0: none jumped)
    std::uint32_t size = 0u;
    std::uint32_t alike = 0u;

    // What the runs of so many attempts gave.
    std::uint32_t lastSlots = 0u;
    double lastMilliseconds = 0.0;
    std::uint32_t mostSlots = Most();

    static std::uint32_t Most() {
        static const std::uint32_t most = [] {
            const char *const said = std::getenv("FOREVERVALIDATOR_SEARCH_AHEAD");
            return said != nullptr ? static_cast<std::uint32_t>(std::strtoul(said, nullptr, 10)) : std::uint32_t{FOREVERVALIDATOR_SEARCH_AHEAD};
        }();
        return most;
    }
    // The size that the last search came to stay at: the next session, if it
    // starts from a promoted best, need not wait again.
    bool goesOn = false;   // (such a session)
    static std::atomic<std::uint32_t> &Settled() {
        static std::atomic<std::uint32_t> settled{0u};
        return settled;
    }

    void Drop() { slots = 0u; }
    bool Holds(std::uint64_t from, std::uint32_t count) const {
        return slots != 0u && from >= first && from - first <= slots && count <= slots - (from - first);
    }
    void Called(std::uint64_t from, std::uint32_t count) {
        if (size != 0u && from != next) {
            stretch = since;
            since = 0u;
        }
        if (count != size) {
            if (size != 0u) Settled().store(0u, std::memory_order_relaxed);   // (sizes are tried out)
            size = count;
            alike = 0u;
            lastSlots = 0u;
            mostSlots = Most();
        }
        if (++alike >= SettledAfter) Settled().store(count, std::memory_order_relaxed);
        next = from + count;
        since += count;
    }
    // How many attempts to run for a batch, before Called.
    std::uint32_t Slots(std::uint64_t from, std::uint32_t count, std::uint64_t perBaseline) const {
        const bool follows = size == count && from == next;
        if (!follows || (alike < SettledAfter && !(goesOn && Settled().load(std::memory_order_relaxed) == count)) || mostSlots / 2u < count) return count;
        // What a promotion drops is never much more than what was gone through since the last.
        const std::uint32_t growth = lastMilliseconds < 0.125 * LongestMilliseconds ? 4u : 2u;
        std::uint64_t slots = std::min<std::uint64_t>(mostSlots, since * (growth - 1u));
        if (lastSlots != 0u) {
            const double room = lastMilliseconds > 0.0 ? LongestMilliseconds / lastMilliseconds : growth;
            slots = std::min<std::uint64_t>(slots, static_cast<std::uint64_t>(lastSlots * std::clamp(room, 1.0, double(growth))));
        }
        if (stretch > since) slots = std::min(slots, stretch - since);
        if (perBaseline != 0u) slots = std::min(slots, perBaseline - from % perBaseline);
        slots = std::min(slots, std::numeric_limits<std::uint64_t>::max() - from);
        return slots < 2u * std::uint64_t{count} ? count : static_cast<std::uint32_t>(slots / count * count);
    }
    void Ran(std::uint32_t count, std::uint32_t slotsRun, double milliseconds) {
        if (lastSlots != 0u && slotsRun > lastSlots && lastMilliseconds > 0.0) {
            const double gain = (slotsRun / milliseconds) / (lastSlots / lastMilliseconds);
            if (gain < LeastGain && slotsRun >= lastSlots / 2u * 3u) mostSlots = lastSlots;
        }
        if (milliseconds > LongestMilliseconds && slotsRun > count) {
            mostSlots = std::min(mostSlots, std::max(count, static_cast<std::uint32_t>(slotsRun * (LongestMilliseconds / milliseconds))));
        }
        lastSlots = slotsRun;
        lastMilliseconds = milliseconds;
    }
};

#if FOREVERVALIDATOR_SEARCH_CORE
namespace {
#include "simulation/backends/hip/generated/core/hip_core_map.cuh"
}  // namespace
#endif

namespace {
bool GiveUpIdleMemory() {
#if FOREVERVALIDATOR_SEARCH_CORE && FOREVERVALIDATOR_CORE_MAP
    // (freed, not kept for the session that is being made)
    ReusedDeviceMemory *const reused = std::exchange(ReusedDeviceMemory::Current(), nullptr);
    const bool any = CoreMapUse::GiveUpIdle();
    ReusedDeviceMemory::Current() = reused;
    return any;
#else
    return false;
#endif
}
}  // namespace

struct HipSearchExecutor::Impl {
    struct SimulationKernelMetrics {
        std::uint32_t registersPerThread = 0u;
        std::uint64_t localBytesPerThread = 0u;
        std::uint32_t activeBlocksPerMultiprocessor = 0u;
        double theoreticalOccupancy = 0.0;
    };

    HipSearchExecutorConfiguration configuration;
    std::vector<HipSearchInputEvent> immutableInputPrefix;
    std::vector<HipSearchInputEvent> immutableInputTail;
    std::int64_t mutableFromTimeMs = 0;
    std::uint32_t timelineTickCount = 0u;
    std::uint32_t evaluationTickCount = 0u;
    std::uint32_t collisionShapeCount = 0u;
    std::uint64_t residentBytes = 0u;
    std::uint64_t winnerSelectionBytes = 0u;
    std::uint64_t bytesPerCandidate = 0u;
    std::uint64_t bytesPerSlot = 0u, bytesPerMade = 0u;   // (its parts: what every candidate needs, and those made at once)
    std::uint64_t initialUploadBytes = 0u;
    bool baselineEvaluated = false;
    bool baselineInputsCanonical = false;
    bool compactRandomSteeringPipeline = false;
    bool compactEditPipeline = false;
    bool sparseMutationPipeline = false;
    bool directDeletionPipeline = false;
    bool directExistingEventPipeline = false;
    bool materializesCandidateEvents = true;
    bool packedEditStorage = false;
    bool editStorageAliasesTemporary = false;
    bool needsTemporaryEvents = true;
    bool needsPassBaselineEvents = true;
    bool needsEligibleIndices = true;
    std::uint32_t compactInputCount = 0u;
    std::uint32_t sharedEligibleCount = 0u;
    std::uint32_t editCapacity = 0u;
    std::uint32_t sparseEditCapacity = 0u, madeAtOnce = sparse_events::MadeAtOnce;   // (sparse_events::Storage)
    bool narrowReferences = false;
    std::uint32_t eraseCapacity = 0u;
    std::size_t editStorageBytes = 0u;
    std::uint32_t multiprocessorCount = 0u;
    std::int32_t memoryBusWidth = 0;   // bits; 0: the driver does not say
    HipHandlingSpecialization handlingSpecialization =
            HipHandlingSpecialization::Generic;
    // Eight traversal-ordered ellipsoids (the StadiumCar) take the
    // collision path specialized for that layout; every other layout
    // dispatches each shape by its surface type.
    bool eightOrderedEllipsoids = false;
    SimulationKernelMetrics simulationKernelMetrics;

    DeviceAllocation<HipCandidateState> branchState;
    DeviceAllocation<DeviceControlState> mutableBoundaryControls;
    DeviceAllocation<HipControlTick> baselineTicks;
    DeviceAllocation<HipSearchInputEvent> baselineInputs;
    DeviceAllocation<HipSearchModifierConfiguration> modifiers;
    DeviceAllocation<HipSearchMutationSegment> mutationSegments;
    DeviceAllocation<double> smoothWeights;
    DeviceAllocation<HipSearchEvaluatorConfiguration> evaluator;
    DeviceAllocation<unsigned char> distanceBounds;
    DeviceAllocation<unsigned char> triggerTables;
    DeviceAllocation<unsigned char> aroundWallsTables;
    // The candidates' histories, for programs that read the latest ticks.
    DeviceAllocation<std::uint64_t> temporalHistories;
    std::uint32_t TemporalWords() const {
        return scripted_lines::Words(configuration.evaluator);
    }
    std::uint32_t MoreRowWords() const {
        return scripted_lines::RowWords * scripted_lines::More(configuration.evaluator.scriptedObjectiveCount);
    }
    hip_search_detail::MoreScriptedRows MoreRows() const {
        if (MoreRowWords() == 0u) return {};
        return {temporalHistories.Get() + (TemporalWords() - MoreRowWords()), globalBestRows.Get(), TemporalStride()};
    }
    // (two for each candidate: the core keeps the one of its record too)
    std::uint32_t TemporalStride() const { return 2u * TemporalWords(); }
    TemporalBuffers TemporalView() const { return {temporalHistories.Get(), TemporalStride()}; }
    // The global best as it was before a batch, for running it again.
    DeviceAllocation<std::byte> globalBestBackup;
    DeviceAllocation<HipSearchConditionInstruction> condition;
    bool conditionHealthy = true;
    DeviceAllocation<HipCandidateState> capturedWinnerState;
    DeviceAllocation<HipSearchConditionValue> scoringReadFields;
    DeviceAllocation<HipSearchScoringReading> scoringReadings;
    DeviceAllocation<DeviceSample> candidateBestSamples;
    DeviceAllocation<hip::finish::Refinement> finishRefinements;
    DeviceAllocation<HipCandidatePhysicsState> finishCheckpointStates;
    DeviceAllocation<std::uint32_t> finishCheckpointTicks;
    DeviceAllocation<unsigned long long> finishBests;
    DeviceAllocation<std::uint32_t> finishesLeft;   // (whether a launch has left any, and when it began)
    DeviceAllocation<std::uint32_t> randomStateWords;
    DeviceAllocation<HipSearchInputEvent> candidateEvents;
    DeviceAllocation<std::uint32_t> compactInputIndices;
    DeviceAllocation<std::uint32_t> compactInputOffsets;
    DeviceAllocation<std::int32_t> candidateInputValues;
    DeviceAllocation<HipSearchInputEvent> temporaryEvents;
    DeviceAllocation<HipSearchInputEvent> passBaselineEvents;
    DeviceAllocation<std::uint32_t> eligibleIndices;
    DeviceAllocation<std::uint32_t> sharedEligibleIndices;
    DeviceAllocation<std::uint32_t> sparseReferences;
    DeviceAllocation<std::uint32_t> sparseSnapshotReferences;
    DeviceAllocation<HipSearchInputEvent> sparseEdits;
    DeviceAllocation<HipSearchInputEvent> sparseScratchEdits;
    DeviceAllocation<std::byte> editBacking;
    DeviceAllocation<std::uint32_t> eventCounts;
    DeviceAllocation<std::uint32_t> mutationCounts;
    DeviceAllocation<DeviceCandidateStatus> statuses;
    DeviceAllocation<bool> activeCandidates;
    DeviceAllocation<DeviceBatchTally> batchTally;
    // The ticks the candidates' first changes take effect, and the
    // baseline's snapshots they then begin at (BaselineSnapshots): recorded
    // once the ticks spared are worth it, 0 of them before.
    DeviceAllocation<std::uint32_t> startTicks;
    // AlikeCandidates' keys, drivers and table, and which candidates drive.
    DeviceAllocation<std::uint32_t> alikeWords;
    DeviceAllocation<bool> drivingCandidates;
    bool sharesResults = false;   // (in this batch)
    std::optional<SharedBeginnings> beginnings;   // (in this batch)
    DeviceAllocation<std::uint32_t> laneOrder;
    DeviceAllocation<std::uint32_t> startKeys;
    DeviceAllocation<std::uint32_t> startCounts;
    DeviceAllocation<std::uint32_t> snapshotWords;
    DeviceAllocation<std::uint64_t> snapshotHistories;   // (TemporalWords() for each)
    DeviceAllocation<std::uint32_t> snapshotRunning;
    DeviceAllocation<std::uint32_t> snapshotScripts;   // (BaselineSnapshots::scripts)
    std::uint32_t snapshotCount = 0u;
    // Recorded, or tried: not again for this baseline.
    bool snapshotsTried = false;
    // By the batch that runs (whose around-walls corners may be missing).
    bool snapshotsFromThisBatch = false;
    std::uint32_t snapshotInterval = 0u;
    std::uint32_t processorRecords = 0u;   // the first so many came from the processor (TakeBaselineStates)
    std::uint32_t lastStartTick = 0u;
    // How many candidates have scratch memory at once (ScratchLanes), and
    // CandidatePool's count and lists: the lanes twice, the order, the keys.
    std::uint32_t scratchLanes = 0u;
    // What the caller reserved. The memory may hold more attempts
    // (configuration.maximumBatchSize): those run ahead.
    std::uint32_t askedBatchSize = 0u;
    SearchAhead ahead;
    DeviceAllocation<std::uint32_t> aheadFacts;
    // The global best as the last batch gave it, if it did.
    std::optional<HipSearchBest> knownBest;
    DeviceAllocation<std::uint32_t> poolTaken;
    LaunchMarks inputLaunches;
    DeviceAllocation<std::uint32_t> poolLanes;
    DeviceAllocation<DeviceSample> reducedBest;
    DeviceAllocation<ChunkBest> chunkBests;
    DeviceAllocation<hip::collision::HipCollisionSearchTile>
            collisionScratch;
    DeviceAllocation<hip::collision::HipCollisionSearchTile>
            shapeCollisionScratch;
    DeviceAllocation<GmIso4> shapeWorldScratch;
    DeviceAllocation<GmBoxAligned> movingBoundsScratch;
    DeviceAllocation<hip::collision::HipCollisionSurfaceHit>
            surfaceHitScratch;
    DeviceAllocation<hip::collision::HipCollisionMeshRange>
            meshRangeScratch;
    DeviceAllocation<std::uint32_t> meshCellScratch;
    DeviceAllocation<std::uint16_t> responseOrderScratch;
    // Sliced launches (launchMilliseconds, launchTicksForTesting): each
    // candidate's tick loop between two slices, and the winner capture's.
    DeviceAllocation<std::uint32_t> simulationResume;
#if FOREVERVALIDATOR_SEARCH_CORE
    // The core kernel (core/hip_search_core.cuh), where the session is one
    // for it: the scene as its contact search wants it, the triangles near
    // each block's cars, and the candidates it leaves to the present kernel.
    bool usesCore = false;
    std::uint32_t coreScratchShare = FOREVERVALIDATOR_CORE_SCRATCH_SHARE;   // (ShareScratch)
    std::unique_ptr<HipPackedStaticConfigurationHeader> coreLater;   // of a session that had no memory for the core
    std::chrono::steady_clock::time_point coreTriedAt;
    bool coreWaited = false;         // (Mend: it waited for that memory already)
    bool batchBuffersLost = false;   // (ResizeBatchCapacity, inPlace)
    bool gearedDrive = false;   // every car's (force model 6)
    SimulationKernelMetrics coreKernelMetrics, coreTableMetrics;   // (the second: the kernel that asks the map table)
    std::uint32_t coreStep = 1u;   // warps of its blocks (core/step.cuh)
    bool coreSmallBlocks = false;   // (before Volta a block has 48 KB of shared memory at the most)
    std::size_t CoreSharedBytes(std::uint32_t warps) const { return coreStep > 1u ? nearlist::SharedBytesOf(warps, coreSmallBlocks) : 0u; }
    // So many attempts left or less are driven in blocks of one warp (0: never; only where the core's blocks have more): the meetings of
    // a block cost more than they give when the card's warps are not all busy.
    std::uint32_t CoreAloneBelow() const {
        static const char *const said = std::getenv("FOREVERVALIDATOR_CORE_ALONE_BELOW");
        return said != nullptr ? static_cast<std::uint32_t>(std::strtoul(said, nullptr, 10)) : CoreBlocks(UINT32_MAX) * coreStep * CoreBlockSize / 4u;   // (Tesla T4, measured: from 20,480 attempts on in step is better, at 4,096 it depends on the search)
    }
    // Warps of neighbours, as the lists want them, on the map table's way too (to measure).
    static bool CoreByPlace() { static const bool said = std::getenv("FOREVERVALIDATOR_CORE_BY_PLACE") != nullptr; return said; }
    std::unique_ptr<CoreConstants> coreConstants, tableConstants;   // (the second: of the core that asks the map table)
    float coreSubsteps = 0.0f;   // how many substeps a tick has for each m/s of the car's two speeds
    std::uint64_t coreId = 0u;
    nearlist::Scene coreScene{};
    DeviceAllocation<nearlist::Node> coreNodes;
    DeviceAllocation<std::uint32_t> coreOrder;
    DeviceAllocation<nearlist::Ground> coreGround;
#if FOREVERVALIDATOR_CORE_MAP
    // What the map table is made from, until the first launch has asked for one (CoreMapUse), and the one that it got.
    struct CoreMapSource { std::shared_ptr<const CoreScene> made; CoreMapUse::Key key; };
    std::unique_ptr<CoreMapSource> coreMapSource;
    CoreMapUse coreMap;
    std::uint32_t coreLaunches = 0u;   // of the batch at hand
    // Lists or table, by what the launches have driven in their time (core/core_way.h): a slot of each slice, and what the batch had driven when the last one was over.
    std::shared_ptr<hip::CoreWay> coreWay;
    PinnedWords coreDriven;
    struct CoreSlice { bool byTable = false, first = false, making = false; };
    std::array<CoreSlice, SlicedLaunch::kSlots> coreSlices{};
    std::uint32_t coreDrivenBefore = 0u;
    bool coreTableStuck = false;   // (CoreOtherWay)
    // Which way is expected to win (RX 9070 XT: the table 1.17 times the lists on a plain Stadium map, 1.55 at its finish, 1.13 for a distance; 0.52 on a very large map).
#if defined(__HIP_PLATFORM_AMD__)
    static constexpr bool TableLikely = true;
#else
    static constexpr bool TableLikely = false;
#endif
    // Crowded ground (CoreWay::Crowded): so much of the run, with more than so many triangles within so many metres. (Of 24 maps one has it, at nine places in ten; on all others there is none.)
    static constexpr double CrowdedLeast = 0.25;
    static constexpr std::uint32_t CrowdedTriangles = 512u;
    static constexpr float CrowdedRound = 4.0f;
    // (for tests, which want the table from the first launch on)
    static bool AlwaysByTable() { static const bool always = std::getenv("FOREVERVALIDATOR_CORE_MAP_ALWAYS") != nullptr || std::getenv("FOREVERVALIDATOR_CORE_MAP_LEAST") != nullptr; return always; }
    void CoreSliceOver(std::uint32_t slot, bool whole, double milliseconds) {
        if (coreWay == nullptr) return;
        const std::uint32_t before = coreSlices[slot].first ? 0u : coreDrivenBefore, now = coreDriven.Get()[slot];
        coreDrivenBefore = now;
        coreWay->Over(coreSlices[slot].byTable, whole, now > before ? now - before : 0u, milliseconds, coreSlices[slot].making);
    }
#endif
    // What each slice of the core had driven in its batch when it was over, and how many cars it left to the present kernel: a slice with neither got nowhere.
    // (A kernel that never ends is another matter: nobody can take it back from the card.)
    PinnedWords coreProgress;
    std::uint32_t coreDrivenSeen = 0u, coreBlocksSeen = 0u;
    bool coreStuck = false;
    bool CoreMoved(std::uint32_t slot) {
        const std::uint32_t now = coreProgress.Get()[slot];
        bool moved = std::exchange(coreDrivenSeen, now) != now || coreProgress.Get()[SlicedLaunch::kSlots + slot] != 0u;
#if FOREVERVALIDATOR_CORE_MAP
        if (const CoreMap *const map = coreMap.Get()) { const std::uint32_t made = map->Blocks() + map->Empty(); moved = std::exchange(coreBlocksSeen, made) != made || moved; }   // (or blocks were made that they wait for)
#endif
        return moved;
    }
    // Nearly all launches are such that no car got any further in them, whatever the reason is: the lists instead of the map's table, for the rest of the session. And if that
    // does not help (or there was no table) the present kernel drives the batch from its beginning, and all that come (ExecuteFilled). The results are the same by every way.
    bool CoreOtherWay() {
        const bool says = std::getenv("FOREVERVALIDATOR_CORE_SAYS") != nullptr;
#if FOREVERVALIDATOR_CORE_MAP
        if (coreMap.Get() != nullptr && !coreTableStuck) {
            if (says) std::fprintf(stderr, "search core: STUCK by the map's table, no car got any further in %u launches and more: by the lists from here on\n", SlicedLaunch::MostIdle);
            coreTableStuck = true;
            if (coreWay != nullptr) coreWay->Without();
            return true;
        }
#endif
        if (says) std::fprintf(stderr, "search core: STUCK by the lists, no car got any further in %u launches and more: the present kernel drives from here on\n", SlicedLaunch::MostIdle);
        coreStuck = true;
        return false;
    }
    DeviceAllocation<nearlist::Drive> coreDrives;   // (with race clips only)
    DeviceAllocation<nearlist::Kind> coreKinds;     // (with race clips that change the car's shapes)
    DeviceAllocation<HipSizedCar> coreSizes;       // (with scripts that change its size)
    std::uint32_t coreLaunch = 0u;
    DeviceAllocation<nearlist::MoverBox> coreMovers;   // (with blocks that move)
    DeviceAllocation<nearlist::MovedSurface> coreMovedSurfaces;   // (their surfaces, and where they are at each clock: where the core touches them itself)
    DeviceAllocation<HipSceneSurfacePlace> coreMovedPlaces;
    bool coreMovedTriggers = false;
    bool MoversLeave() const { return moverBoxes != 0u && coreMovedPlaces.Get() == nullptr; }   // (cars near them are the present kernel's)
    float moverReach = 0.0f;
    std::uint32_t moverBoxes = 0u, moverFirstMs = 0u, moverStepMs = 1u, moverRows = 0u;
    // Near them the present kernel drives. How a car goes on from there is what is fastest on the map at hand, which the batches measure:
    // it stays there to its end, it comes back when it has driven some ticks, or all of the batch is the present kernel's from the start.
    struct MoverWay {
        enum Way : std::uint32_t { Stays, Present, ComesBack, Ways };
        double milliseconds[Ways] = {-1.0, -1.0, -1.0};   // (of a batch of slots, as each was when last tried)
        std::uint32_t triedAt[Ways]{}, slots = 0u, batches = 0u;
        bool resized = false;
        Way way = Stays;
        std::chrono::steady_clock::time_point began;
        double Fastest() const {
            double least = -1.0;
            for (const double one : milliseconds) if (one >= 0.0 && (least < 0.0 || one < least)) least = one;
            return least;
        }
        void Begin(std::uint32_t slotCount) {
            // (Batches grow, and larger ones run ahead between smaller ones: what is known goes with them.)
            resized = slots != 0u && slotCount != slots;
            if (resized) for (double &one : milliseconds) if (Known(one)) one *= static_cast<double>(slotCount) / slots;
            slots = slotCount;
            std::uint32_t next = 0u;
            while (next < Ways && milliseconds[next] >= 0.0) ++next;
            if (next == Ways) {   // (now and then one of the others again: the search has gone on)
                next = 0u;
                for (std::uint32_t one = 1u; one < Ways; ++one) if (milliseconds[one] < milliseconds[next]) next = one;
                const double least = milliseconds[next];
                for (std::uint32_t one = 0u; one < Ways; ++one) if (one != next && Known(milliseconds[one]) && slotCount / 8u >= triedAt[one] && milliseconds[one] < 4.0 * least) { next = one; break; }
                if (++batches % 48u == 0u) {
                    const std::uint32_t other = (next + 1u + batches / 48u % 2u) % Ways;
                    if (milliseconds[other] < 2.0 * milliseconds[next]) next = other;
                }
            }
            way = static_cast<Way>(next);
            began = std::chrono::steady_clock::now();
        }
        double Elapsed() const { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count(); }
        // near, driven: the ticks that this batch left to the present kernel and those that it did not.
        void End(std::uint32_t near, std::uint32_t driven) {
            const double took = Elapsed();
            if (resized && Known(milliseconds[way]) && milliseconds[way] > 0.0) {   // (a larger batch takes less than so many times as long: the others' would too)
                const double less = took / milliseconds[way];
                for (std::uint32_t one = 0u; one < Ways; ++one) if (one != way && Known(milliseconds[one])) milliseconds[one] *= less;
            }
            milliseconds[way] = took;
            triedAt[way] = std::max(triedAt[way], slots);
            if (way != Stays) return;
            // Where hardly a car comes near them the other ways have nothing to win.
            const auto pointless = [this](Way other, bool so) { if (so) milliseconds[other] = Never; else if (milliseconds[other] == Never) milliseconds[other] = -1.0; };
            pointless(Present, near < (static_cast<std::uint64_t>(near) + driven) / 20u);
            pointless(ComesBack, near == 0u);
        }
        static constexpr double Never = 1.0e30;
        static bool Known(double one) { return one >= 0.0 && one != Never; }
        // The ticks that a car leaves to the present kernel at once. (Coming back may take many launches: not for much longer than the others took.)
        std::uint32_t Ticks(std::uint32_t timeline) const {
            if (const std::uint32_t said = Said(); said != 0u) return said;
            if (way == Present || timeline < 2u) return timeline;
            const double least = Fastest();
            return way == Stays || (least >= 0.0 && Elapsed() > 1.25 * least + 5.0) ? timeline - 1u : std::min(16u, timeline - 1u);
        }
        static std::uint32_t Said() { static const char *const said = std::getenv("FOREVERVALIDATOR_CORE_MOVER_TICKS"); return said != nullptr ? std::max(1u, static_cast<std::uint32_t>(std::strtoul(said, nullptr, 10))) : 0u; }
    } moverWay;
    std::uint32_t coreBodies = 0u;
    DeviceAllocation<nearlist::Back> coreNear;
    DeviceAllocation<std::uint32_t> coreCold;
    DeviceAllocation<std::uint32_t> coreRecords;   // CoreArguments::resumeWords, and behind them who
    DeviceAllocation<std::uint32_t> carOrder;      // CoreArguments::order, and what its making needs

    std::uint32_t CoreBlocks(std::uint32_t blocks) const {
        return std::min(blocks, std::max(1u,
                coreKernelMetrics.activeBlocksPerMultiprocessor * multiprocessorCount));
    }
    std::uint32_t CoreTableBlocks(std::uint32_t blocks) const { return std::min(blocks, std::max(1u, coreTableMetrics.activeBlocksPerMultiprocessor * multiprocessorCount)); }
    // How many of the warps that the card has room for a launch takes, in hundredths. With stunts a car touches so much more memory in a tick
    // that all of them wait for it: on a RTX 5060 stunt points are fastest with five eighths (+28 %, +12 % and +1 % on three maps). Not on cards with HBM memory
    // (1,024 bits and more, H100, B200): they have two to four times as much of it for each core, and nobody has measured them.
    std::uint32_t CoreWarpShare() const {
        static const char *const said = std::getenv("FOREVERVALIDATOR_CORE_WARPS");   // (to measure)
        if (said != nullptr) return std::min(100u, std::max(1u, static_cast<std::uint32_t>(std::strtoul(said, nullptr, 10))));
#if !defined(__HIP_PLATFORM_AMD__)
        if (SimulatesStunts() && memoryBusWidth < 1024) return 63u;
#endif
        return 100u;
    }
    // The cars that the core kernel has at hand for such a batch: all of it, up to a number that no card is short of (ShareCars).
    std::uint32_t coreCars = FOREVERVALIDATOR_CORE_CARS;
    std::uint32_t CoreLanes(std::size_t candidates) const {
        return static_cast<std::uint32_t>(std::min<std::size_t>(candidates + CoreBlockSize - 1u, coreCars) / CoreBlockSize * CoreBlockSize);
    }
    std::uint32_t CoreLanes() const { return CoreLanes(configuration.maximumBatchSize); }
    // The warps that a launch for so many has (coreNear: some 300 KB each).
    std::size_t CoreWarps(std::size_t candidates) const {
        const std::uint32_t warps = CoreLanes(candidates) / CoreBlockSize;
        return std::max(static_cast<std::size_t>(CoreBlocks(warps)) * coreStep, static_cast<std::size_t>(CoreTableBlocks(warps)));
    }
    bool AllocateCoreCars(std::size_t candidates, DeviceAllocation<std::uint32_t> &cold, DeviceAllocation<std::uint32_t> &records, DeviceAllocation<std::uint32_t> &order, DeviceAllocation<nearlist::Back> &backs) const {
        const std::size_t lanes = CoreLanes(candidates);
        // (as many as before: their memory stays)
        if (CoreWarps(candidates) != coreNear.Count() && !backs.Allocate(CoreWarps(candidates))) return false;
        return cold.Allocate(lanes + 10u + CoreWhys) && records.Allocate(lanes * (CoreRecordWords() + 2u)) && order.Allocate(lanes + hip::carorder::ScratchWords + lanes / CoreBlockSize);
    }
    // Fewer cars at hand where theirs would take more than an eighth of the memory that may be taken, but never fewer than the card
    // drives at once: a car's record is five times what an attempt needs besides, and the attempts that wait for a place cost little.
    void ShareCars() {
        static const char *const said = std::getenv("FOREVERVALIDATOR_CORE_CARS");
        coreCars = FOREVERVALIDATOR_CORE_CARS;
        const std::uint32_t atOnce = std::max(CoreBlocks(UINT32_MAX) * coreStep, CoreTableBlocks(UINT32_MAX)) * CoreBlockSize;
        const std::size_t room = MemoryRoom();
        while (coreCars / 2u >= atOnce && std::uint64_t{coreCars} * (CoreRecordWords() + 4u) * sizeof(std::uint32_t) > room / 8u) coreCars /= 2u;
        if (said != nullptr) coreCars = std::max(static_cast<std::uint32_t>(std::strtoul(said, nullptr, 10)), CoreBlockSize) / CoreBlockSize * CoreBlockSize;   // (to measure)
    }
    // (with stunts, twice: as the record was saved, and as they are)
    std::size_t CoreRecordWords() const {
        return ((SimulatesStunts() ? CoreStuntsNow + CoreStuntWords : SimulationResumeWords<HipCandidatePhysicsState>()) + 7u) / 8u * 8u;
    }

    // Whether the search is one that the core kernel can run, and what that
    // needs. Not having the memory is no failure: the present kernel runs it.
    bool coreHasClips = false;
    bool coreWide = false, coreRich = false, coreClips = false, coreScripted = false, corePlainScripts = false, coreJudged = false, coreFinishes = false;   // the core with conditions and programs, and for cars other than Stadium's (hip_search_core_wide.cu)
    std::uint32_t coreReads = ReadsAll;
    const void *CoreKernel() const { return corePlainScripts ? HipCorePlainScriptSearchKernel() : coreScripted ? HipCoreScriptSearchKernel() : coreClips ? HipCoreClipsSearchKernel() : coreJudged ? (coreWide ? HipCoreJudgedCarsSearchKernel() : HipCoreJudgedSearchKernel()) : coreRich ? HipCoreWideSearchKernel() : coreWide ? HipCoreCarsSearchKernel() : coreFinishes ? HipCoreFinishSearchKernel() : HipCoreSearchKernel(); }
    const void *CoreTableKernel() const { return corePlainScripts ? HipCorePlainScriptTableSearchKernel() : coreClips ? HipCoreClipsTableSearchKernel() : coreJudged ? (coreWide ? HipCoreJudgedCarsTableSearchKernel() : HipCoreJudgedTableSearchKernel()) : coreRich ? HipCoreWideTableSearchKernel() : coreWide ? HipCoreCarsTableSearchKernel() : coreFinishes ? HipCoreFinishTableSearchKernel() : HipCoreTableSearchKernel(); }
    static bool MeasuresFinishes() {
        static const bool measures = std::getenv("FOREVERVALIDATOR_CORE_MEASURES") == nullptr || std::atoi(std::getenv("FOREVERVALIDATOR_CORE_MEASURES")) != 0;
        return measures;
    }
    bool finishesApart = false;   // the core leaves the finishes' exact times to the refinement's kernel (its own kernel for them wants 2 KB more of stack)
    void PrepareCore(const HipPackedStaticConfigurationHeader &packed, const hipDeviceProp_t &properties) {
        const auto &programs = configuration.evaluator;
        const auto refuse = [](const char *why) {
            if (std::getenv("FOREVERVALIDATOR_CORE_SAYS") != nullptr) std::fprintf(stderr, "no search core: %s\n", why);
        };
        if (std::getenv("FOREVERVALIDATOR_NO_SEARCH_CORE") != nullptr) return;
        if (!HipCoreFitsCard()) return refuse("a card without waves of 32");
        if (!Sliced() || FOREVERVALIDATOR_SEARCH_POOL == 0) return refuse("no slices");
        if (Scripted()) {
            if (SimulatesStunts()) return refuse("scripts and stunts");
            if (packed.scripts.handlesContacts != 0u) return refuse("scripts that handle contacts");
            if (packed.scripts.changesBlocks != 0u) return refuse("scripts that change blocks");
        }
        coreScripted = Scripted();
        const bool judged = SimulatesStunts() || ConditionLength() != 0u || programs.conditionWindowCount != 0u ||
                programs.kind == HipSearchEvaluatorKind::Scripted || programs.kind == HipSearchEvaluatorKind::GateEntry || TemporalWords() != 0u;
        coreRich = judged || packed.raceClips.setupCount != 0u || packed.raceClips.gravityVaries != 0u || packed.blockClock != HipBlockClock::Still;
        coreWide = coreRich || !eightOrderedEllipsoids || !gearedDrive;
        const bool clips = packed.raceClips.setupCount != 0u || packed.raceClips.gravityVaries != 0u;   // (they have tables of their own, not in the constants)
        coreHasClips = clips;
        HipPackedSceneHeader head{};
        if (hipMemcpy(&head, configuration.deviceScene, sizeof head, hipMemcpyDeviceToHost) != hipSuccess) return refuse("copying");
        const bool movers = head.movers.count != 0u;   // (only the wide core knows them)
        if (movers && coreScripted) return refuse("moving blocks and scripts");
        if (coreScripted && (packed.scripts.frameReads & scripts::ReadsWholeFrame) != 0u) return refuse("scripts that read all of the car's last frame");
        coreRich = coreRich || movers;
        coreWide = coreWide || movers;
        std::vector<std::uint64_t> car((packed.totalSize + 7u) / 8u);
        if (hipMemcpy(car.data(), configuration.deviceStaticConfiguration, packed.totalSize, hipMemcpyDeviceToHost) != hipSuccess) return refuse("copying");
        std::size_t kept = packed.totalSize;
        CoreConfiguration(car, kept, configuration.deviceStaticConfiguration);
        const std::shared_ptr<const CoreScene> made = CoreScene::Of(head, [&](std::vector<std::uint64_t> &words) { return hipMemcpy(words.data(), configuration.deviceScene, head.totalSize, hipMemcpyDeviceToHost) == hipSuccess; });
        if (made == nullptr) return refuse("copying");
        const std::vector<std::uint64_t> &scene = made->scene;
        const nearlist::Built &built = made->built;
        coreWide = coreWide || made->skewed;
        // (all but the water's grid has to have room in the constants; the wide core reads that one where it is)
        if (!clips && packed.forceFields.offset + packed.forceFields.count * sizeof(HipForceField) > CoreConstants::Room) return refuse("a large configuration");
        coreWide = coreWide || kept > CoreConstants::Room;
        // Conditions and programs on what the plain core drives: it has a kernel for them. (Not if they read what it does not write back of the tick before.)
        coreJudged = coreRich && !coreScripted && !clips && !movers && packed.blockClock == HipBlockClock::Still && eightOrderedEllipsoids && gearedDrive && !made->skewed && kept <= CoreConstants::Room &&
                PreviousValuesStay(programs.previousValues, programs.previousValueCount) && std::getenv("FOREVERVALIDATOR_NO_JUDGED_CORE") == nullptr && HipCoreJudgedSearchKernel() != nullptr;
        // (and for any other car, which goes with whole records: there programs may read anything)
        const bool others = !coreJudged && judged && !coreScripted && !clips && !movers && packed.blockClock == HipBlockClock::Still && std::getenv("FOREVERVALIDATOR_NO_JUDGED_CORE") == nullptr && HipCoreJudgedCarsSearchKernel() != nullptr;
        if (coreJudged) coreRich = coreWide = false;
        if (others) { coreJudged = coreWide = true; coreRich = false; }
        // (the clips' end of a tick reads how the tick found the car)
        coreReads = coreScripted || !PreviousValuesStay(programs.previousValues, programs.previousValueCount) ? ReadsAll :
                ReadsOfPrograms() | (clips || movers || packed.blockClock != HipBlockClock::Still ? ReadsBefore : 0u);
        // Finish times on what the plain core drives: its kernels that measure them.
        coreFinishes = programs.kind == HipSearchEvaluatorKind::FinishTime && !coreScripted && !coreWide && !coreJudged && MeasuresFinishes() && HipCoreFinishSearchKernel() != nullptr && HipCoreFinishTableSearchKernel() != nullptr;
        // (The wheels' own material, which a script may write, plays no part: only a contact that the car does not absorb asks for it, and
        // the core takes such a car's searches not at all, nor scripts that handle contacts.)
        coreConstants = std::make_unique<CoreConstants>();
        std::memcpy(coreConstants->configuration, car.data(), std::min(kept, CoreConstants::Room));
        nearlist::AnyShapes *const any = coreWide ? &coreConstants->any : nullptr;
        if (!nearlist::MakeCar(car.data(), coreConstants->car, any)) return refuse("the car");
        // The cars that race clips put in its place, if they do not look the same to the contacts. (The lists are made for the largest.)
        std::vector<nearlist::Kind> kinds;
        // How far from its place a car reaches, for the blocks that move: its wheels may hang lower than they rest.
        moverReach = 0.0f;
        const auto farthest = [&](const nearlist::Car &its) {
            float squares = 0.0f;
            for (int a = 0; a < 3; ++a) { const float far = std::max(std::fabs(its.low[a]), std::fabs(its.high[a])); squares += far * far; }
            moverReach = std::max(moverReach, std::sqrt(squares) + 2.0f * its.wheelHalf + 2.0f);
        };
        farthest(coreConstants->car);
        for (std::uint32_t setup = 0u; setup < packed.raceClips.setupCount; ++setup) {
            kinds.emplace_back();
            std::memset(static_cast<void *>(&kinds.back()), 0, sizeof(nearlist::Kind));
            nearlist::Car &its = kinds.back().car, &usual = coreConstants->car;
            if (!nearlist::MakeCar(reinterpret_cast<const HipPackedStaticConfigurationHeader *>(car.data()) + setup, its, &kinds.back().any)) return refuse("a car of the clips");
            farthest(its);
            usual.reach = std::max(usual.reach, its.reach); usual.flatness = std::max(usual.flatness, its.flatness);
            usual.plain |= its.plain & 0xff00u;   // (whether any of them has spheres)
        }
        if (std::all_of(kinds.begin(), kinds.end(), [&](const nearlist::Kind &one) { return std::memcmp(&one, &kinds[0], sizeof one) == 0; }) || kinds.size() > 65535u) {
            if (kinds.size() > 65535u) return refuse("clips with too many cars");
            kinds.clear();
        }
        coreSubsteps = 0.01f / configuration.branchState.body.parameters.maxStepDistance;
        coreConstants->answer = nearlist::MakeAnswer(car.data(), configuration.branchState);
        coreConstants->drive = nearlist::MakeDrive(car.data(), configuration.branchState, any);
        std::vector<nearlist::Drive> drives;
        // (Scripts that look at what the core leaves behind get the present kernel's forces; so does, for a tick, a car of which scripts have changed a number.)
        const bool sets = coreScripted ? packed.scripts.looksClosely == 0u && std::getenv("FOREVERVALIDATOR_NO_SCRIPT_DRIVES") == nullptr : clips;
        corePlainScripts = coreScripted && !judged && packed.scripts.looksClosely == 0u && HipCorePlainScriptSearchKernel() != nullptr && std::getenv("FOREVERVALIDATOR_NO_PLAIN_SCRIPT_CORE") == nullptr;
        if (sets) drives = nearlist::MakeClipDrives(car.data(), configuration.branchState, any, coreBodies);
        if (sets) FillClipCars(*coreConstants, car.data(), drives, coreBodies);
        if (coreScripted && coreConstants->clipCars.table == 0u) { coreConstants->drive.covered = 0u; coreConstants->drive.waterNear = -INFINITY; }
        if (coreScripted && std::getenv("FOREVERVALIDATOR_CORE_SAYS") != nullptr) std::fprintf(stderr, "core: scripts that look %s, %zu sets of numbers (%zu driven by the core's forces), %s\n", sets ? "at nothing special" : "closely", drives.size(),
                static_cast<std::size_t>(std::count_if(drives.begin(), drives.end(), [](const nearlist::Drive &one) { return one.covered != 0u; })), coreConstants->clipCars.table != 0u ? "in the constant memory" : "no room for them");
        if (coreConstants->clipCars.table != 0u || coreScripted) drives.clear();
        coreClips = coreConstants->clipCars.table != 0u && !judged && !movers && !coreScripted;
        coreConstants->any.configuration = configuration.deviceStaticConfiguration;
        static std::atomic<std::uint64_t> searches{0u};
        coreId = ++searches;
        std::string ignored;
        if (CoreKernel() == nullptr || !CarOrderMayRun()) return refuse("no safe size of the scratch memory on this card");
        coreSmallBlocks = properties.major < 7;
        if (!built.good || !LoadSimulationKernelMetrics(CoreKernel(), properties, &coreKernelMetrics, &ignored, &coreStep)) return refuse(built.good ? "the kernel" : built.why);
#if !defined(__HIP_PLATFORM_AMD__)
        coreStack = coreKernelMetrics.localBytesPerThread;
        cardThreads = static_cast<std::uint64_t>(properties.multiProcessorCount) * properties.maxThreadsPerMultiProcessor;
        std::size_t unused = 0u, all = 0u;
        if (hipGetDevice(&coreDevice) == hipSuccess && hipMemGetInfo(&unused, &all) == hipSuccess) {
            const auto leavesRoom = [&] { return GpuStacksLeaveRoom(coreStack, StackTaken(coreDevice).load(), simulationKernelMetrics.localBytesPerThread, cardThreads, unused); };
            finishesApart = coreFinishes && !leavesRoom();
            if (finishesApart) {
                coreFinishes = false;
                if (!LoadSimulationKernelMetrics(CoreKernel(), properties, &coreKernelMetrics, &ignored, &coreStep)) return refuse("the kernel");
                coreStack = coreKernelMetrics.localBytesPerThread;
            }
            if (!leavesRoom()) return refuse("its stack leaves too little memory");
        }
#endif
#if FOREVERVALIDATOR_CORE_MAP
        // (clips whose cars all have the same shapes, and no surface turned by what is no rotation: the table's rooms know nothing of these.
        // Nor of cars whose size a script changes. Not on cards before the RTX 30: their warps go in step, eight a block (step.cuh), which the table's kernel does not)
        bool tabled = properties.major >= 8 && (!coreScripted || (corePlainScripts && packed.scripts.shapeCount == 0u)) && kinds.empty() && !made->skewed && std::getenv("FOREVERVALIDATOR_NO_CORE_MAP") == nullptr && CoreTableKernel() != nullptr && MapFillMayRun() &&
                LoadSimulationKernelMetrics(CoreTableKernel(), properties, &coreTableMetrics, &ignored);
#if !defined(__HIP_PLATFORM_AMD__)
        // (its stack may be the larger one: then it is the one that is taken, or the table isn't used)
        stackOfTable = tabled && coreTableMetrics.localBytesPerThread > coreStack;
        if (stackOfTable) {
            std::size_t left = 0u, whole = 0u;
            stackOfTable = tabled = hipMemGetInfo(&left, &whole) == hipSuccess && GpuStacksLeaveRoom(coreTableMetrics.localBytesPerThread, StackTaken(coreDevice).load(), simulationKernelMetrics.localBytesPerThread, cardThreads, left);
            if (stackOfTable) coreStack = coreTableMetrics.localBytesPerThread;
        }
#endif
        if (tabled) { tableConstants = std::make_unique<CoreConstants>(*coreConstants); nearlist::TableCar(tableConstants->car); }
        if (std::getenv("FOREVERVALIDATOR_CORE_SAYS") != nullptr) std::fprintf(stderr, "core: %s%s%s%s%s, %zu sets of shapes, spheres %x, %d of eight shapes, handling %u, %s forces, table %d\n", corePlainScripts ? "plain scripts, " : "", coreWide ? (coreJudged ? "wide judged" : "wide") : coreJudged ? "plain judged" : coreFinishes ? "plain finish" : "plain", coreRich ? " rich" : "", coreClips ? " clips" : "", made->skewed ? " skewed" : "", kinds.size(), coreConstants->car.plain >> 8u, 4 + nearlist::ShapeThere(coreConstants->car, 4u) + nearlist::ShapeThere(coreConstants->car, 5u) + nearlist::ShapeThere(coreConstants->car, 6u) + nearlist::ShapeThere(coreConstants->car, 7u), static_cast<unsigned>(packed.tuning.handlingModel), coreConstants->drive.covered != 0u ? "the core's own" : "the general way's", tabled ? 1 : 0);
#endif
        coreScene = nearlist::SceneOf(nullptr, nullptr, nullptr, built.root, scene.data(), configuration.deviceScene);
        const nearlist::MoverRows rows = nearlist::RowsOfMovers(scene.data(), built, configuration.branchState.raceClips.blockClockMs, configuration.tickDurationMs, movers ? static_cast<std::uint32_t>(configuration.baselineTicks.size()) + 1u : 0u);
        moverBoxes = static_cast<std::uint32_t>(built.movers.size()); moverFirstMs = rows.firstMs; moverStepMs = rows.stepMs; moverRows = rows.count;
        const std::size_t surfaces = built.ground.size() * 4u / sizeof(nearlist::Ground);
        coreMovedSurfaces.Reset(); coreMovedPlaces.Reset();
        if (rows.count != 0u && properties.major >= 8 && std::getenv("FOREVERVALIDATOR_NO_CORE_MOVERS") == nullptr) {
            // (some 100 bytes for each surface at each tick; without them cars near a moving block are the present kernel's. Not on cards whose warps go in step, step.cuh)
            const std::vector<nearlist::MovedSurface> moved = nearlist::MovedSurfaces(scene.data(), built);
            const std::size_t places = moved.size() * rows.count;
            coreMovedTriggers = std::any_of(moved.begin(), moved.end(), [](const nearlist::MovedSurface &one) { return (one.box & nearlist::MovedTrigger) != 0u; });
            const bool there = places != 0u && places * sizeof(HipSceneSurfacePlace) <= std::size_t{64u} << 20u && coreMovedSurfaces.Allocate(moved.size()) && coreMovedPlaces.Allocate(places) &&
                    hipMemcpy(coreMovedSurfaces.Get(), moved.data(), coreMovedSurfaces.Bytes(), hipMemcpyHostToDevice) == hipSuccess &&
                    PlaceMovedSurfaces(configuration.deviceScene, coreMovedSurfaces.Get(), static_cast<std::uint32_t>(moved.size()), rows.firstMs, rows.stepMs, rows.count, coreMovedPlaces.Get()) == hipSuccess &&
                    hipDeviceSynchronize() == hipSuccess;
            if (!there) { static_cast<void>(hipGetLastError()); coreMovedSurfaces.Reset(); coreMovedPlaces.Reset(); }
        }
        ShareCars();
        // (scripts that change the car's size: one for each of HipSizedCar, and for each car that is driven at once, as many as can be named; the card makes them: Lane::Size)
        const bool sized = coreScripted && packed.scripts.shapeCount != 0u;
        const std::size_t kindCount = sized ? std::min<std::size_t>(HipSizedCar::Count + static_cast<std::size_t>(CoreBlocks(UINT32_MAX)) * coreStep * CoreBlockSize, 65536u) : kinds.size();
        if (!coreNodes.Allocate(built.nodes.size()) || !coreOrder.Allocate(built.order.size()) || !coreGround.Allocate(surfaces) || !coreDrives.Allocate(drives.size()) || !coreKinds.Allocate(kindCount) || !coreSizes.Allocate(sized ? HipSizedCar::Count : 0u) || !coreMovers.Allocate(rows.boxes.size()) ||
            (!rows.boxes.empty() && hipMemcpy(coreMovers.Get(), rows.boxes.data(), coreMovers.Bytes(), hipMemcpyHostToDevice) != hipSuccess) ||
            !AllocateCoreCars(configuration.maximumBatchSize, coreCold, coreRecords, carOrder, coreNear) ||
            hipMemcpy(coreNodes.Get(), built.nodes.data(), coreNodes.Bytes(), hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(coreOrder.Get(), built.order.data(), coreOrder.Bytes(), hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(coreGround.Get(), built.ground.data(), coreGround.Bytes(), hipMemcpyHostToDevice) != hipSuccess ||
            (sized && hipMemset(coreSizes.Get(), 0, coreSizes.Bytes()) != hipSuccess) ||
            (kindCount != 0u && (sized ? hipMemset(coreKinds.Get(), 0, coreKinds.Bytes()) : hipMemcpy(coreKinds.Get(), kinds.data(), coreKinds.Bytes(), hipMemcpyHostToDevice)) != hipSuccess) ||
            (!drives.empty() && hipMemcpy(coreDrives.Get(), drives.data(), coreDrives.Bytes(), hipMemcpyHostToDevice) != hipSuccess)) {
            static_cast<void>(hipGetLastError());
            coreNodes.Reset(); coreOrder.Reset(); coreGround.Reset(); coreDrives.Reset(); coreKinds.Reset(); coreSizes.Reset(); coreMovers.Reset(); coreMovedSurfaces.Reset(); coreMovedPlaces.Reset(); coreNear.Reset(); coreCold.Reset(); coreRecords.Reset(); carOrder.Reset();
            // (once more when there is more of it: Mend)
            if (coreLater == nullptr) coreLater = std::make_unique<HipPackedStaticConfigurationHeader>(packed);
            coreTriedAt = std::chrono::steady_clock::now();
            return refuse("memory");
        }
        if (!coreProgress.Allocate(2u * SlicedLaunch::kSlots)) return refuse("memory");
        usesCore = true;
        coreLater.reset();
        ShareScratch();
#if FOREVERVALIDATOR_CORE_MAP
        if (!tabled) return;
        CoreMapUse::Key key;
        if (hipGetDevice(&key.device) != hipSuccess) return;
        std::memcpy(key.scene, made->hash, sizeof key.scene);
        std::uint64_t its[2] = {};
        MixCore(its, &coreConstants->car, sizeof coreConstants->car);
        key.car = its[0] ^ its[1];
        coreMapSource.reset(new CoreMapSource{made, key});
        if (AlwaysByTable() || !coreDriven.Allocate(SlicedLaunch::kSlots)) return;
        coreWay = hip::CoreWay::Of({{static_cast<std::uint64_t>(key.device) << 8u | (coreWide ? 1u : 0u) | (coreClips ? 2u : 0u) | (coreRich ? 4u : 0u) | (coreFinishes ? 8u : 0u) | (coreJudged ? 16u : 0u) | (coreScripted ? 32u : 0u), key.scene[0], key.scene[1], key.car,
                                      static_cast<std::uint64_t>(configuration.branchTimeMs) << 32u | static_cast<std::uint32_t>(timelineTickCount), CoreLanes()}}, TableLikely || coreFinishes || (coreJudged && !coreWide) || ((coreRich || coreJudged) && coreConstants->car.plain >> 8u == 0u));   // (a RTX 5060 at a finish of Stadium: 1.54 by the table)
#endif
    }
#if FOREVERVALIDATOR_CORE_MAP
    // Where the baseline goes: from its snapshots, if there are any.
    std::vector<GmVec3> BaselinePath() const {
        std::vector<GmVec3> path{configuration.branchState.body.current.position};
        for (std::uint32_t record = 1u; record < snapshotCount; ++record) {
            GmVec3 at{};
            if (hipMemcpy(&at, snapshotWords.Get() + record * std::size_t{SimulationRecordWords()} + 2u + offsetof(HipCandidatePhysicsState, body.current.position) / 4u, sizeof at, hipMemcpyDeviceToHost) != hipSuccess) break;
            path.push_back(at);
        }
        return path;
    }
    // The table is made or taken over before a batch, when the session's own memory is all there: before the first slice is measured, whose launch it would lengthen otherwise.
    template <typename Cancelled>
    void MakeCoreMap(const Cancelled &cancelled) {
        if (coreMapSource != nullptr && coreWay != nullptr && coreWay->IsNew()) {
            const double share = nearlist::CrowdedShare(coreMapSource->made->scene.data(), coreMapSource->made->built, BaselinePath(), CrowdedTriangles, CrowdedRound);
            if (share >= CrowdedLeast) coreWay->Crowded();
        }
        if (coreMapSource != nullptr && coreMap.Get() == nullptr && (coreWay == nullptr || coreWay->WantsTable())) {
            const CoreMapSource *const source = coreMapSource.get();
            const auto began = std::chrono::steady_clock::now();
            const std::vector<GmVec3> path = BaselinePath();
            coreMap.Take(source->key, path, [&](CoreMap &map) { return map.Make(source->made->scene.data(), source->made->built, coreConstants->car, path); });
            if (coreMap.Get() != nullptr && !coreMap.Get()->Fill(path, cancelled)) coreMap.Give(true);
            if (std::getenv("FOREVERVALIDATOR_CORE_SAYS") != nullptr) {
                std::fprintf(stderr, "map table: %s after %.1f ms, a run of %zu places, %u blocks\n", coreMap.Get() != nullptr ? "there" : "none", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count(), path.size(), coreMap.Get() != nullptr ? coreMap.Get()->Blocks() : 0u);
            }
            if (coreWay == nullptr) coreMapSource.reset();   // (asked for once)
            else if (coreMap.Get() == nullptr) coreWay->Without();
        }
    }
    // The table for a launch, with the blocks that cars have asked for.
    void PrepareCoreMap(nearlist::MapTable &to) {
        if (coreMap.Get() == nullptr) return;
        if (!coreMap.Get()->Fill()) { coreMap.Give(true); static_cast<void>(hipGetLastError()); return; }
        to = coreMap.Get()->Table();
    }
#endif
#endif
    DeviceAllocation<std::uint32_t> captureResume;
    // The scripts of the candidates and at the branch, for a map with any.
    DeviceAllocation<std::uint32_t> scriptWords;
    DeviceAllocation<std::uint32_t> scriptStart;
    std::uint32_t scriptMemoryWords = 0u;
    // A script may use 256 KB of stack, and hardly one uses 1.
    std::uint32_t scriptStackWords = 1024u;
    HipCandidateScripts globalBestScripts;

    // Of the map table's fillings (of 256 blocks at the most, four kernels one after the other), as far as this session has seen.
    double LongestFilling() const {
#if FOREVERVALIDATOR_SEARCH_CORE && FOREVERVALIDATOR_CORE_MAP
        if (coreMap.Get() != nullptr) return coreMap.Get()->LongestFilling();
#endif
        return 0.0;
    }
    bool Scripted() const { return configuration.scripts.has_value(); }

    HipRaceScriptPlaces ScriptPlaces() const {
        return PlaceHipRaceScripts(
                *configuration.scripts, scriptMemoryWords,
                // (the core goes back to where its turn began, and has small memories twice anyway: ScriptsAtHand)
                (FOREVERVALIDATOR_SEARCH_CORE != 0 && scriptMemoryWords > 1024u) ||
                configuration.evaluator.kind ==
                        HipSearchEvaluatorKind::FinishTime, scriptStackWords);
    }
    HipRaceScriptLaunch ScriptLaunch() const {
        HipRaceScriptLaunch launch;
        if (!Scripted()) return launch;
        launch.places = ScriptPlaces();
        launch.words = scriptWords.Get();
        launch.start = scriptStart.Get();
        return launch;
    }
    // What the session would hold without anything run ahead.
    std::uint64_t AskedBytes() const {
        const std::uint64_t more = BatchBytes(configuration.maximumBatchSize) - BatchBytes(askedBatchSize);
        return more < residentBytes ? residentBytes - more : residentBytes;
    }
    // The words of the scripts for so many candidates.
    std::size_t ScriptWords(std::size_t candidates) const {
        return Scripted() ? candidates * ScriptPlaces().words : 0u;
    }
    // a slice's running word (SlicedLaunch), and the host's copy
    DeviceAllocation<std::uint32_t> sliceRunning;
    PinnedWords sliceRunningHost;
    // SliceTimer's units in a millisecond, and SlicedLaunch's scales of the
    // simulation's and the capture's time limits
    double timerTicksPerMillisecond = 1.0e6;
    double simulationTimeScale = 1.0;
    double baselineTimeScale = 1.0;   // (the baseline alone: its launches say nothing of a full batch's)
    double presentTimeScale = 1.0;   // (MoverWay::Present's)
    double captureTimeScale = 1.0;
    MappedCancellation cancellation;
    DeviceAllocation<DeviceSample> globalBestSample;
    DeviceAllocation<std::uint64_t> globalBestRows;   // (MoreRowWords)
    DeviceAllocation<HipCandidateState> globalBestState;
    DeviceAllocation<HipSearchInputEvent> globalBestInputs;
    DeviceAllocation<std::uint32_t> globalBestEventCount;
    DeviceAllocation<std::uint32_t> globalBestMutationCount;
    DeviceAllocation<DeviceBatchSummary> summary;

    void UpdateResidentBytes() {
        residentBytes = 0u;
#if defined(CORE_SAYS_SAMPLES)
        const bool says = std::getenv("FOREVERVALIDATOR_CORE_MEMORY") != nullptr;
        if (says) std::fprintf(stderr, "MEMORY of %u attempts, %u inputs each, %u lanes with scratch\n", static_cast<unsigned>(configuration.maximumBatchSize), static_cast<unsigned>(configuration.maximumEventCount), scratchLanes);
#define ADD_BYTES(member) (residentBytes += member.HeldBytes(), says && member.HeldBytes() != 0u ? std::fprintf(stderr, "MEMORY %zu " #member "\n", static_cast<std::size_t>(member.HeldBytes())) : 0)
#else
#define ADD_BYTES(member) residentBytes += member.HeldBytes()
#endif
        ADD_BYTES(branchState);
        ADD_BYTES(mutableBoundaryControls);
        ADD_BYTES(baselineTicks);
        ADD_BYTES(baselineInputs);
        ADD_BYTES(modifiers);
        ADD_BYTES(mutationSegments);
        ADD_BYTES(smoothWeights);
        ADD_BYTES(evaluator);
        ADD_BYTES(distanceBounds);
        ADD_BYTES(triggerTables);
        ADD_BYTES(aroundWallsTables);
        ADD_BYTES(temporalHistories);
        ADD_BYTES(condition);
        ADD_BYTES(capturedWinnerState);
        ADD_BYTES(scoringReadFields);
        ADD_BYTES(scoringReadings);
        ADD_BYTES(candidateBestSamples);
        ADD_BYTES(finishRefinements);
        ADD_BYTES(finishCheckpointStates);
        ADD_BYTES(finishCheckpointTicks);
        ADD_BYTES(finishBests);
        ADD_BYTES(finishesLeft);
        ADD_BYTES(randomStateWords);
        ADD_BYTES(candidateEvents);
        ADD_BYTES(compactInputIndices);
        ADD_BYTES(compactInputOffsets);
        ADD_BYTES(candidateInputValues);
        ADD_BYTES(temporaryEvents);
        ADD_BYTES(passBaselineEvents);
        ADD_BYTES(eligibleIndices);
        ADD_BYTES(sharedEligibleIndices);
        ADD_BYTES(sparseReferences);
        ADD_BYTES(sparseSnapshotReferences);
        ADD_BYTES(sparseEdits);
        ADD_BYTES(sparseScratchEdits);
        ADD_BYTES(editBacking);
        ADD_BYTES(eventCounts);
        ADD_BYTES(mutationCounts);
        ADD_BYTES(statuses);
        ADD_BYTES(activeCandidates);
        ADD_BYTES(batchTally);
        ADD_BYTES(startTicks);
        ADD_BYTES(alikeWords);
        ADD_BYTES(drivingCandidates);
        ADD_BYTES(laneOrder);
        ADD_BYTES(startKeys);
        ADD_BYTES(startCounts);
        ADD_BYTES(snapshotWords);
        ADD_BYTES(snapshotHistories);
        ADD_BYTES(snapshotRunning);
        ADD_BYTES(snapshotScripts);
        ADD_BYTES(poolTaken);
        ADD_BYTES(aheadFacts);
        ADD_BYTES(poolLanes);
        ADD_BYTES(reducedBest);
        ADD_BYTES(chunkBests);
        ADD_BYTES(collisionScratch);
        ADD_BYTES(shapeCollisionScratch);
        ADD_BYTES(shapeWorldScratch);
        ADD_BYTES(movingBoundsScratch);
        ADD_BYTES(surfaceHitScratch);
        ADD_BYTES(meshRangeScratch);
        ADD_BYTES(meshCellScratch);
        ADD_BYTES(responseOrderScratch);
        ADD_BYTES(simulationResume);
#if FOREVERVALIDATOR_SEARCH_CORE
        ADD_BYTES(coreNodes);
        ADD_BYTES(coreOrder);
        ADD_BYTES(coreGround);
        ADD_BYTES(coreDrives);
        ADD_BYTES(coreKinds);
        ADD_BYTES(coreSizes);
        ADD_BYTES(coreMovers);
        ADD_BYTES(coreMovedSurfaces);
        ADD_BYTES(coreMovedPlaces);
        ADD_BYTES(coreNear);
        ADD_BYTES(coreCold);
        ADD_BYTES(coreRecords);
        ADD_BYTES(carOrder);
#endif
        ADD_BYTES(captureResume);
        ADD_BYTES(scriptWords);
        ADD_BYTES(scriptStart);
        ADD_BYTES(sliceRunning);
        ADD_BYTES(cancellation);
        ADD_BYTES(globalBestSample);
        ADD_BYTES(globalBestRows);
        ADD_BYTES(globalBestState);
        ADD_BYTES(globalBestInputs);
        ADD_BYTES(globalBestEventCount);
        ADD_BYTES(globalBestMutationCount);
        ADD_BYTES(summary);
#undef ADD_BYTES
        winnerSelectionBytes =
                candidateBestSamples.Bytes() +
                reducedBest.Bytes() +
                chunkBests.Bytes();
        const std::size_t perCandidate =
                candidateBestSamples.Bytes() + finishRefinements.Bytes() +
                finishCheckpointStates.Bytes() +
                finishCheckpointTicks.Bytes() + randomStateWords.Bytes() +
                candidateEvents.Bytes() + candidateInputValues.Bytes() +
                temporaryEvents.Bytes() + passBaselineEvents.Bytes() +
                eligibleIndices.Bytes() + sparseReferences.Bytes() +
                sparseSnapshotReferences.Bytes() + sparseEdits.Bytes() +
                sparseScratchEdits.Bytes() + editBacking.Bytes() +
                eventCounts.Bytes() + mutationCounts.Bytes() +
                statuses.Bytes() + activeCandidates.Bytes() +
                startTicks.Bytes() + alikeWords.Bytes() + drivingCandidates.Bytes() + laneOrder.Bytes() + startKeys.Bytes() +
                scriptWords.Bytes() +
                temporalHistories.Bytes();
        bytesPerCandidate = perCandidate / configuration.maximumBatchSize + 1u;
        const std::size_t making = randomStateWords.Bytes() + sparseSnapshotReferences.Bytes() + sparseScratchEdits.Bytes() + (sparseMutationPipeline ? eligibleIndices.Bytes() : 0u);
        bytesPerMade = making / GenerationWorkers(configuration.maximumBatchSize) + 1u;
        bytesPerSlot = (perCandidate - making) / configuration.maximumBatchSize + 1u;
    }

    // The scratch memory of one lane; a lane alone holds a whole tile's.
    static std::uint64_t LaneBytes(std::uint32_t shapes) {
        using namespace hip::collision;
        const std::uint64_t tiled =
                static_cast<std::uint64_t>(sizeof(HipCollisionSearchTile)) *
                (CollisionCapacity + ShapeCollisionCapacity);
        return (tiled + HipCollisionSearchTileWidth - 1u) /
                        HipCollisionSearchTileWidth +
                static_cast<std::uint64_t>(shapes) *
                        (sizeof(GmIso4) + sizeof(GmBoxAligned)) +
                static_cast<std::uint64_t>(SurfaceHitCapacity) *
                        (sizeof(HipCollisionSurfaceHit) +
                         sizeof(HipCollisionMeshRange)) +
                static_cast<std::uint64_t>(NearCellStorageWords) *
                        sizeof(std::uint32_t) +
                static_cast<std::uint64_t>(CollisionCapacity) *
                        sizeof(std::uint16_t);
    }

    static std::size_t AlignStorage(
            std::size_t offset,
            std::size_t alignment) {
        return (offset + alignment - 1u) &
                ~(alignment - 1u);
    }

    static std::size_t EditStorageSize(
            std::uint32_t candidateStride,
            std::uint32_t outputCapacity,
            std::uint32_t suppressedCapacity,
            bool packed) {
        const std::size_t outputs =
                static_cast<std::size_t>(candidateStride) *
                outputCapacity;
        const std::size_t suppressed =
                static_cast<std::size_t>(candidateStride) *
                suppressedCapacity;
        std::size_t offset = 0u;
        const auto add = [&](std::size_t count,
                             std::size_t size,
                             std::size_t alignment) {
            offset = AlignStorage(offset, alignment);
            offset += count * size;
        };
        add(candidateStride, sizeof(std::uint32_t),
            alignof(std::uint32_t));
        add(candidateStride, sizeof(std::uint32_t),
            alignof(std::uint32_t));
        add(outputs, sizeof(std::uint32_t),
            alignof(std::uint32_t));
        add(outputs, sizeof(std::int32_t),
            alignof(std::int32_t));
        if (packed) {
            add(outputs, sizeof(std::uint8_t),
                alignof(std::uint8_t));
        } else {
            add(outputs, sizeof(std::uint32_t),
                alignof(std::uint32_t));
            add(outputs, sizeof(std::uint32_t),
                alignof(std::uint32_t));
        }
        add(outputs, sizeof(std::int32_t),
            alignof(std::int32_t));
        add(suppressed,
            packed ? sizeof(std::uint16_t)
                   : sizeof(std::uint32_t),
            packed ? alignof(std::uint16_t)
                   : alignof(std::uint32_t));
        return offset;
    }

    hip::candidate_events::CoalescedEditStorage CandidateEdits(
            std::uint32_t candidateStride) const {
        if (!compactEditPipeline) {
            return {};
        }
        std::byte *base = editStorageAliasesTemporary
                ? reinterpret_cast<std::byte *>(
                          temporaryEvents.Get())
                : editBacking.Get();
        std::size_t offset = 0u;
        const auto take = [&](std::size_t count,
                              std::size_t size,
                              std::size_t alignment) {
            offset = AlignStorage(offset, alignment);
            std::byte *result = base + offset;
            offset += count * size;
            return result;
        };
        const std::size_t outputs =
                static_cast<std::size_t>(candidateStride) *
                editCapacity;
        const std::size_t suppressed =
                static_cast<std::size_t>(candidateStride) *
                eraseCapacity;
        hip::candidate_events::CoalescedEditStorage storage;
        storage.counts = reinterpret_cast<std::uint32_t *>(
                take(candidateStride, sizeof(std::uint32_t),
                     alignof(std::uint32_t)));
        storage.erasedCounts =
                reinterpret_cast<std::uint32_t *>(
                        take(candidateStride,
                             sizeof(std::uint32_t),
                             alignof(std::uint32_t)));
        if (packedEditStorage) {
            storage.packedOutputActions =
                    reinterpret_cast<std::uint32_t *>(
                            take(outputs, sizeof(std::uint32_t),
                                 alignof(std::uint32_t)));
        } else {
            storage.outputIndices =
                    reinterpret_cast<std::uint32_t *>(
                            take(outputs, sizeof(std::uint32_t),
                                 alignof(std::uint32_t)));
        }
        storage.times = reinterpret_cast<std::int32_t *>(
                take(outputs, sizeof(std::int32_t),
                     alignof(std::int32_t)));
        if (packedEditStorage) {
            storage.packedValueKinds =
                    reinterpret_cast<std::uint8_t *>(
                            take(outputs, sizeof(std::uint8_t),
                                 alignof(std::uint8_t)));
        } else {
            storage.actions =
                    reinterpret_cast<std::uint32_t *>(
                            take(outputs, sizeof(std::uint32_t),
                                 alignof(std::uint32_t)));
            storage.valueKinds =
                    reinterpret_cast<std::uint32_t *>(
                            take(outputs, sizeof(std::uint32_t),
                                 alignof(std::uint32_t)));
        }
        storage.values = reinterpret_cast<std::int32_t *>(
                take(outputs, sizeof(std::int32_t),
                     alignof(std::int32_t)));
        if (packedEditStorage) {
            storage.packedErasedSourceIndices =
                    reinterpret_cast<std::uint16_t *>(
                            take(suppressed,
                                 sizeof(std::uint16_t),
                                 alignof(std::uint16_t)));
        } else {
            storage.erasedSourceIndices =
                    reinterpret_cast<std::uint32_t *>(
                            take(suppressed,
                                 sizeof(std::uint32_t),
                                 alignof(std::uint32_t)));
        }
        storage.candidateStride = candidateStride;
        storage.editCapacity = editCapacity;
        storage.eraseCapacity = eraseCapacity;
        return storage;
    }

    sparse_events::Storage SparseCandidateEvents(
            std::uint32_t candidateStride) const {
        if (!sparseMutationPipeline) {
            return {};
        }
        return {
                sparseReferences.Get(),
                sparseSnapshotReferences.Get(),
                sparseEdits.Get(),
                sparseScratchEdits.Get(),
                candidateStride,
                static_cast<std::uint32_t>(
                        configuration.maximumEventCount),
                sparseEditCapacity, madeAtOnce, narrowReferences, listsTogether};
    }

    // CoreReads of the programs; all, where something else than programs looks at the car.
    std::uint32_t ReadsOfPrograms() const {
        const auto &evaluator = configuration.evaluator;
        const auto kind = evaluator.kind;
        if ((kind != HipSearchEvaluatorKind::Scripted && kind != HipSearchEvaluatorKind::StuntPoints && kind != HipSearchEvaluatorKind::Velocity && kind != HipSearchEvaluatorKind::Point && kind != HipSearchEvaluatorKind::Pose)) return ReadsAll;
        std::uint32_t reads = SimulatesStunts() ? static_cast<std::uint32_t>(ReadsBefore) : 0u;   // (EndTickWithStunts)
        if (kind != HipSearchEvaluatorKind::StuntPoints || ConditionLength() != 0u || evaluator.conditionWindowCount != 0u || TemporalWords() != 0u) reads |= ReadsPlace;
        for (const auto &instruction : evaluator.scriptedInstructions) reads |= ReadsOf(instruction);
        if (configuration.condition) for (const auto &instruction : configuration.condition->instructions) reads |= ReadsOf(instruction);
        return reads;
    }
    // The instructions of the condition that every judged tick has to meet: none of one that is always met. (Its numbers may change with ordered attempts.)
    std::uint32_t ConditionLength() const {
        if (!configuration.condition) return 0u;
        const auto &program = *configuration.condition;
        const bool always = program.plainInstructionCount == 1u && !configuration.orderedAdmission && program.instructions[0].opcode == HipSearchConditionOpcode::Constant &&
                std::isfinite(program.instructions[0].x) && program.instructions[0].x != 0.0;
        return always ? 0u : program.plainInstructionCount;
    }
    // The candidates' states carry stunts (HipSearchStuntState).
    bool SimulatesStunts() const {
        if (!configuration.branchState.stuntsEnabled) return false;
        // (the map's scripts may read them too)
        return ReadsStuntPoints(configuration.evaluator, configuration.condition) ||
                (Scripted() && configuration.evaluator.kind != HipSearchEvaluatorKind::FinishTime);
    }

    bool Sliced() const {
        return configuration.launchMilliseconds > 0.0 ||
                configuration.launchTicksForTesting != 0u;
    }

    // The simulation's blocks the GPU runs at once.
    std::uint32_t ResidentBlocks() const {
        return std::max<std::uint32_t>(
                1u, simulationKernelMetrics.activeBlocksPerMultiprocessor *
                            multiprocessorCount);
    }

    // The memory that may be taken now (gpu_memory_budget.h's reserve left alone); no limit where the card does not say.
    static std::size_t MemoryRoom() {
        std::size_t available = 0u, total = 0u;
        if (hipMemGetInfo(&available, &total) != hipSuccess) return SIZE_MAX;
        available = CardFreeMemory(available);
        if (const ReusedDeviceMemory *const reused = ReusedDeviceMemory::Current()) available = std::min(available + reused->Bytes(), total);
        const std::size_t kept = static_cast<std::size_t>(GpuMemoryKeptFree(total, available + GpuSearchMemoryHeld()));
        return available > kept ? available - kept : 0u;
    }

    // The present kernel alone: fewer of the GPU's blocks at once where the memory of all would take most of what may be taken. (Else a search that the
    // core can't run has no memory at all where one with it runs: its scratch memory is the most of a session's.)
    std::uint32_t aloneScratchShare = 1u;
    void ShareScratchAlone() {
        aloneScratchShare = 1u;
        const std::size_t room = MemoryRoom() / 4u * 3u;
        while (aloneScratchShare < 256u && std::uint64_t{ResidentBlocks() / aloneScratchShare} * SimulationBlockSize * LaneBytes(collisionShapeCount) > room) aloneScratchShare *= 2u;
    }

    // The candidates of a batch that need scratch memory at once: a launch
    // has no more blocks than the GPU runs at once (CandidatePool).
    std::uint32_t ScratchLanes(std::uint32_t candidates) const {
        if (FOREVERVALIDATOR_SEARCH_POOL == 0) return candidates;
        // (whole blocks: the last one, too, takes blocks full of candidates)
        const std::uint64_t blocks = (static_cast<std::uint64_t>(candidates) +
                                      SimulationBlockSize - 1u) /
                SimulationBlockSize;
        std::uint32_t most = ResidentBlocks();
#if FOREVERVALIDATOR_SEARCH_CORE
        // (the core has no use for it, and leaves few ticks to the present kernel. It is by far the most of a session's memory: 1.6 GB on a RTX 5060)
        if (usesCore) most = std::max(1u, most / coreScratchShare); else
#endif
        most = std::max(1u, most / aloneScratchShare);
        return static_cast<std::uint32_t>(
                std::min<std::uint64_t>(blocks, most) *
                SimulationBlockSize);
    }

#if FOREVERVALIDATOR_SEARCH_CORE
    // Near blocks that move, cars by the thousand wait for the present kernel: warps full of them.
    std::uint32_t ColdCars() const {
        static const char *const said = std::getenv("FOREVERVALIDATOR_CORE_COLD_CARS");
        if (said != nullptr) return std::max(1u, static_cast<std::uint32_t>(std::strtoul(said, nullptr, 10)));
        return MoversLeave() ? SimulationBlockSize : FOREVERVALIDATOR_CORE_COLD_CARS;
    }
#if !defined(__HIP_PLATFORM_AMD__)
    // The largest stack that a launch of this process made the card's driver take (gpu_memory_budget.h), and the threads that the card can hold.
    static std::atomic<std::uint64_t> &StackTaken(int device) {
        static std::array<std::atomic<std::uint64_t>, 64u> taken{};
        return taken[static_cast<std::size_t>(device) % taken.size()];
    }
    void KeepStackTaken(std::uint64_t frame) const {
        std::atomic<std::uint64_t> &taken = StackTaken(coreDevice);
        std::uint64_t before = taken.load();
        while (before < frame && !taken.compare_exchange_weak(before, frame)) {}
    }
    std::uint64_t coreStack = 0u, cardThreads = 0u;
    bool stackOfTable = false;   // (coreStack is the one of CoreTableKernel)
    int coreDevice = 0;
    // The core's stack is taken before the baseline is driven (by the present kernel, whose own is taken then), by a launch without cars, so that
    // the first batch is sized by what is left. Where the card has no room for it the session goes on without the core. (False: nor for that.)
    bool TakeCoreStack() {
        if (!usesCore || coreStack <= StackTaken(coreDevice).load()) return true;
        CoreArguments a{};
        a.evaluator = evaluator.Get();
        a.candidateBestSamples = candidateBestSamples.Get();
        hipError_t error = hipMemset(coreCold.Get(), 0, 8u * sizeof(std::uint32_t));
        a.goesOn = coreCold.Get(); a.cold = a.goesOn + 1u; a.turns = a.goesOn + 2u; a.running = a.goesOn + 4u;
        std::tuple<CoreArguments> arguments(a);
        if (error == hipSuccess) error = LaunchRuntimeKernelImpl(stackOfTable ? CoreTableKernel() : CoreKernel(), 1u, (stackOfTable ? 1u : coreStep) * CoreBlockSize, arguments, std::index_sequence_for<CoreArguments>{}, stackOfTable ? 0u : CoreSharedBytes(coreStep));
        if (error == hipSuccess) error = hipDeviceSynchronize();
        if (error == hipSuccess) {
            KeepStackTaken(coreStack);
            return true;
        }
        static_cast<void>(hipGetLastError());
        if (std::getenv("FOREVERVALIDATOR_CORE_SAYS") != nullptr) std::fprintf(stderr, "no search core: its stack (%s)\n", hipGetErrorString(error));
        return LeaveCore();
    }
#endif
    // The session goes on without the core. (False: the card has no memory for that.)
    bool LeaveCore() {
        usesCore = false;
        coreNodes.Reset(); coreOrder.Reset(); coreGround.Reset(); coreDrives.Reset(); coreKinds.Reset(); coreSizes.Reset(); coreMovers.Reset(); coreMovedSurfaces.Reset(); coreMovedPlaces.Reset(); coreNear.Reset(); coreCold.Reset(); coreRecords.Reset(); carOrder.Reset();
        ShareScratchAlone();
        return ScratchLanes(configuration.maximumBatchSize) == scratchLanes || ResizeBatchCapacity(configuration.maximumBatchSize, nullptr, true);
    }
    // The present kernel's part of the GPU while the core does nearly all: less where it would take more than an eighth of the memory
    // that may be taken (460 MB of a RTX 5060, as much as 100,000 attempts). With blocks that move whole batches may be its own (MoverWay):
    // all of the GPU, or as much as a third of the memory allows.
    void ShareScratch() {
        coreScratchShare = MoversLeave() ? 1u : FOREVERVALIDATOR_CORE_SCRATCH_SHARE;
        const std::size_t most = MemoryRoom() / (MoversLeave() ? 3u : 8u);
        while (coreScratchShare < 256u && std::uint64_t{ResidentBlocks() / coreScratchShare} * SimulationBlockSize * LaneBytes(collisionShapeCount) > most) coreScratchShare *= 2u;
    }
#endif

    // What a session that ran short of memory lacks, once there is more: whether it can run. (Without the core a batch of whole races took
    // 38 s in place of 0.4: worth up to 2 s of waiting for what others may only take for a moment, once.)
    bool Mend(const std::function<bool()> &cancellationRequested) {
        if (batchBuffersLost && !ResizeBatchCapacity(configuration.maximumBatchSize, nullptr)) return false;
#if FOREVERVALIDATOR_SEARCH_CORE
        if (coreLater != nullptr && (!coreWaited || std::chrono::steady_clock::now() - coreTriedAt >= std::chrono::seconds(2))) {
            const HipPackedStaticConfigurationHeader packed = *coreLater;
            int device = 0;
            hipDeviceProp_t properties{};
            for (std::uint32_t tries = coreWaited ? 1u : 9u; tries != 0u && !usesCore; --tries) {
                if (hipGetDevice(&device) == hipSuccess && hipGetDeviceProperties(&properties, device) == hipSuccess) PrepareCore(packed, properties);
                if (usesCore || tries == 1u || (cancellationRequested && cancellationRequested())) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(250));
            }
            coreWaited = !usesCore;
            coreTriedAt = std::chrono::steady_clock::now();
            if (usesCore) {
                ahead.Drop();
                UpdateResidentBytes();
            }
        }
#endif
        return true;
    }

    // How many times the GPU's fill of blocks a launch of so many is.
    std::uint64_t Rounds(std::uint32_t blocks) const {
        return (blocks + ResidentBlocks() - 1u) / ResidentBlocks();
    }

    // A slice's limits for a launch of this many blocks: the launch time
    // shared by the rounds of blocks the GPU runs one after the other.
    SliceLimits Limits(std::uint32_t blocks) const {
        SliceLimits limits;
        if (configuration.launchTicksForTesting != 0u) {
            limits.ticks = configuration.launchTicksForTesting;
            return limits;
        }
        const std::uint64_t rounds = Rounds(blocks);
        limits.time = std::max<std::uint64_t>(
                1u,
                static_cast<std::uint64_t>(
                        configuration.launchMilliseconds *
                        timerTicksPerMillisecond /
                        static_cast<double>(rounds)));
        return limits;
    }

    SliceLimits SimulationLimits(std::uint32_t blocks, [[maybe_unused]] bool pooled) const {
#if FOREVERVALIDATOR_SEARCH_CORE
        // (the core kernel's launch is never more than the GPU's fill)
        if (usesCore && pooled) return Limits(1u);
#endif
        return Limits(blocks);
    }

    // The words of simulationResume for this many lanes: the records that a
    // slice reads, and those it writes.
    std::size_t SimulationResumeSlots(std::size_t lanes) const {
        if (!Sliced()) {
            return 0u;
        }
#if FOREVERVALIDATOR_SEARCH_CORE
        if (usesCore && !MoversLeave()) lanes = 1u;   // (the baseline's; the others' are coreRecords, but those of MoverWay::Present)
#endif
        return 2u * lanes * SimulationRecordWords();
    }

    const void *SelectedSimulationKernel() const {
        // (scripts: the generic one, whatever the car)
        const bool geared = handlingSpecialization == HipHandlingSpecialization::GearedDriveWater;
        return Scripted() && !geared ? HipScriptSearchKernel(SimulatesStunts(), eightOrderedEllipsoids) : HipSearchSimulationKernel(SimulatesStunts(), geared, eightOrderedEllipsoids);
    }

    bool LoadSimulationKernelMetrics(
            const void *kernel,
            const hipDeviceProp_t &properties,
            SimulationKernelMetrics *metrics,
            std::string *diagnostic,
            std::uint32_t *warpsOfBlock = nullptr) {
        hipFuncAttributes attributes{};
        hipError_t error =
                hipFuncGetAttributes(&attributes, reinterpret_cast<const void*>(kernel));
        if (error != hipSuccess) {
            if (diagnostic != nullptr) {
                *diagnostic = HipFailure(
                        "querying HIP simulation kernel attributes",
                        error);
            }
            return false;
        }
        std::uint32_t blockSize = SimulationBlockSize;
        std::size_t sharedBytes = 0u;
        // (the core kernel: which of its versions the card runs is the
        // driver's choice, and its blocks are as large as its bounds say;
        // where they are not told, it is one warp)
        if (warpsOfBlock != nullptr) {
            const auto most = static_cast<std::uint32_t>(attributes.maxThreadsPerBlock);
            *warpsOfBlock = most <= 16u * CoreBlockSize ? std::max(1u, most / CoreBlockSize) : 1u;
#if defined(__HIPCC__)
            *warpsOfBlock = 1u;
#endif
            blockSize = *warpsOfBlock * CoreBlockSize;
            if (*warpsOfBlock > 1u) {
                sharedBytes = nearlist::SharedBytesOf(*warpsOfBlock, properties.major < 7);
                error = hipFuncSetAttribute(reinterpret_cast<const void*>(kernel), hipFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sharedBytes));
            }
        }
        int activeBlocks = 0;
        if (error == hipSuccess) error = hipOccupancyMaxActiveBlocksPerMultiprocessor(
                &activeBlocks, kernel, blockSize, sharedBytes);
        if (error == hipSuccess && activeBlocks == 0 && warpsOfBlock != nullptr) error = hipErrorInvalidValue;   // (a multiprocessor has no room for a block)
        if (error != hipSuccess) {
            if (diagnostic != nullptr) {
                *diagnostic = HipFailure(
                        "querying HIP simulation occupancy", error);
            }
            return false;
        }
        metrics->registersPerThread =
                static_cast<std::uint32_t>(attributes.numRegs);
        metrics->localBytesPerThread =
                static_cast<std::uint64_t>(
                        attributes.localSizeBytes);
        metrics->activeBlocksPerMultiprocessor =
                static_cast<std::uint32_t>(activeBlocks);
        metrics->theoreticalOccupancy =
                properties.maxThreadsPerMultiProcessor == 0
                ? 0.0
                : static_cast<double>(
                          activeBlocks * blockSize) /
                          properties.maxThreadsPerMultiProcessor;
        if (diagnostic != nullptr) {
            diagnostic->clear();
        }
        return true;
    }

#if defined(__HIP_PLATFORM_AMD__)
    // Every kernel this search can launch (hip_scratch_guard.h).
    bool KernelsMayRun(std::string *diagnostic) const {
        const void *finish = Scripted()
                ? HipScriptFinishKernel(eightOrderedEllipsoids)
                : HipSearchFinishKernel(eightOrderedEllipsoids);
        const void *winner = Scripted()
                ? HipScriptWinnerKernel()
                : HipSearchWinnerKernel();
#define K(kernel) reinterpret_cast<const void *>(kernel)
        return hip_scratch::Safe(
                {{"simulation", SelectedSimulationKernel()},
                 {"finish refinement", finish},
                 {"winner capture", winner},
                 {"seed", K(SeedCandidateBestSamplesKernel)},
                 {"mutation", K(GenerateSearchCandidatesKernel)},
                 {"edit encoding", K(EncodeSearchCandidateEditsKernel)},
                 {"batch counts", K(TallySearchBatchKernel)},
                 {"chunk bests", K(FindChunkBestsKernel)},
                 {"winner", K(SelectWinnerKernel)},
                 {"attempts run ahead", K(TellSearchSlotsKernel)},
                 {"controls", K(ReadCandidateControlsKernel)},
                 {"equal attempts", K(JoinAlikeCandidatesKernel)},
                 {"equal attempts' drivers", K(SettleAlikeCandidatesKernel)},
                 {"equal attempts' results", K(ShareCandidateResultsKernel)},
                 {"groups of attempts", K(GroupLanesKernel)},
                 {"places of attempts", K(PlaceLanesKernel)},
                 {"beginnings read", K(ReadBeginningsKernel)},
                 {"beginnings met", K(MeetInBeginningsKernel)},
                 {"beginnings left", K(LeaveBeginningsKernel)},
                 {"beginnings proved", K(ProveBeginningsKernel)},
                 {"forks sorted within", K(SortForksWithinKernel)},
                 {"forks sorted apart", K(SortForksApartKernel)},
                 {"forks placed", K(PlaceForksKernel)},
                 {"starts counted", K(CountStartsKernel)},
                 {"starts summed", K(SumStartsKernel)},
                 {"starts placed", K(PlaceStartsKernel)},
                 {"ordered winner", K(SelectOrderedWinnerKernel)},
                 {"scripted winner", K(SelectScriptedWinnerKernel)},
                 {"summary", K(FinalizeSearchBatchKernel)}},
                diagnostic);
#undef K
    }
#endif

    bool LoadSimulationKernelMetrics(std::string *diagnostic) {
#if defined(__HIP_PLATFORM_AMD__)
        if (!KernelsMayRun(diagnostic)) {
            return false;
        }
#endif
        int device = 0;
        hipDeviceProp_t properties{};
        hipError_t error = hipGetDevice(&device);
        if (error == hipSuccess) {
            error = hipGetDeviceProperties(&properties, device);
        }
        if (error != hipSuccess) {
            if (diagnostic != nullptr) {
                *diagnostic = HipFailure(
                        "querying HIP device properties", error);
            }
            return false;
        }
        memoryBusWidth = properties.memoryBusWidth;
        multiprocessorCount =
                static_cast<std::uint32_t>(
                        properties.multiProcessorCount);
        timerTicksPerMillisecond = hip::SliceTimerTicksPerMillisecond(device);
        if (timerTicksPerMillisecond <= 0.0) {
            if (diagnostic != nullptr) {
                *diagnostic = "querying the HIP wall clock's rate failed";
            }
            return false;
        }
        return LoadSimulationKernelMetrics(
                SelectedSimulationKernel(),
                properties,
                &simulationKernelMetrics,
                diagnostic);
    }

    bool ReserveBatchCapacity(
            std::uint32_t candidateCount,
            std::string *diagnostic) {
        if (candidateCount > configuration.maximumBatchSize) {
            // (what runs ahead gives its memory back first)
            if (configuration.maximumBatchSize > askedBatchSize) static_cast<void>(ResizeBatchCapacity(askedBatchSize, nullptr));
            bool grown = ResizeBatchCapacity(candidateCount, diagnostic);
#if FOREVERVALIDATOR_CORE_MAP
            if (!grown && coreMap.Get() != nullptr) {
                // (the attempts come before the table of the map)
                coreMap.Give(true);
                grown = ResizeBatchCapacity(candidateCount, diagnostic);
            }
#endif
            if (!grown && !batchBuffersLost) grown = ResizeBatchCapacity(candidateCount, diagnostic, true);
            if (!grown) return false;
        } else if (diagnostic != nullptr) {
            diagnostic->clear();
        }
        askedBatchSize = std::max(askedBatchSize, candidateCount);
        return true;
    }

    // Device memory for so many attempts, about.
    std::uint64_t BatchBytes(std::uint32_t candidateCount) const {
        std::uint64_t bytes = std::uint64_t{candidateCount} * bytesPerSlot + std::uint64_t{GenerationWorkers(candidateCount)} * bytesPerMade + std::uint64_t{ScratchLanes(candidateCount)} * LaneBytes(collisionShapeCount);
#if FOREVERVALIDATOR_SEARCH_CORE
        if (usesCore) bytes += CoreLanes(candidateCount) * (CoreRecordWords() + 4u) * sizeof(std::uint32_t) + CoreWarps(candidateCount) * sizeof(nearlist::Back);
#endif
        return bytes;
    }

    // The most attempts, up to as many, that the session has or gets memory
    // for without taking more than half of what the card has free: another
    // session, or another program, finds as much as this one took.
    std::uint32_t ReserveAhead(std::uint32_t candidateCount, std::uint32_t wanted) {
        if (wanted <= configuration.maximumBatchSize) return wanted;
        std::size_t available = 0u, total = 0u;
        if (hipMemGetInfo(&available, &total) != hipSuccess) return candidateCount;
        const std::uint64_t held = BatchBytes(configuration.maximumBatchSize), unused = CardFreeMemory(available), room = (unused + held) / 2u;
        // (and it stays free what an allocation has to leave, and beside it the kernel's own stacks: a caller that looks at the free memory
        // before each batch must not take the batch for too large)
        const std::uint64_t lanes = std::min<std::uint64_t>(candidateCount, std::uint64_t{simulationKernelMetrics.activeBlocksPerMultiprocessor} * SimulationBlockSize * multiprocessorCount);
        const std::uint64_t kept = GpuMemoryKeptFree(total, unused + GpuSearchMemoryHeld()) + lanes * simulationKernelMetrics.localBytesPerThread / 20u * 23u + (std::uint64_t{64} << 20);
        const auto fits = [&](std::uint32_t attempts) {
            const std::uint64_t bytes = BatchBytes(attempts), more = bytes > held ? (bytes - held) / 20u * 23u : 0u;
            return bytes <= room && more + kept <= unused;
        };
        while (wanted > configuration.maximumBatchSize && !fits(wanted)) wanted = wanted / 2u / candidateCount * candidateCount;
        if (wanted < candidateCount) return candidateCount;
        if (wanted <= configuration.maximumBatchSize || ResizeBatchCapacity(wanted, nullptr)) return wanted;
        ahead.mostSlots = configuration.maximumBatchSize;
        return configuration.maximumBatchSize / candidateCount * candidateCount;
    }

    // inPlace: where the new buffers do not fit beside the old ones, those go first (nothing in them outlasts a batch), and come again when the
    // new ones do not fit then either.
    bool ResizeBatchCapacity(
            std::uint32_t candidateCount,
            std::string *diagnostic,
            bool inPlace = false) {
        ahead.Drop();
        const std::uint64_t eventSlots64 =
                static_cast<std::uint64_t>(candidateCount) *
                configuration.maximumEventCount;
        const std::uint64_t compactValueSlots64 =
                static_cast<std::uint64_t>(candidateCount) *
                compactInputCount;
        const std::uint64_t winnerSlots64 =
                1u + static_cast<std::uint64_t>(candidateCount);
        const std::uint32_t lanesWanted = ScratchLanes(candidateCount);
        // (as many as before: their memory stays)
        const bool newLanes = lanesWanted != scratchLanes;
        const std::uint32_t lanes = newLanes ? lanesWanted : 0u;
        const std::uint64_t collisionSlots64 =
                static_cast<std::uint64_t>(lanes) *
                hip::collision::CollisionCapacity;
        const std::uint64_t shapeCollisionSlots64 =
                static_cast<std::uint64_t>(lanes) *
                hip::collision::ShapeCollisionCapacity;
        const std::uint64_t collisionTileStride64 =
                (static_cast<std::uint64_t>(lanes) +
                 hip::collision::HipCollisionSearchTileWidth - 1u) /
                hip::collision::HipCollisionSearchTileWidth;
        const std::uint64_t collisionTileSlots64 =
                collisionTileStride64 *
                hip::collision::CollisionCapacity;
        const std::uint64_t shapeCollisionTileSlots64 =
                collisionTileStride64 *
                hip::collision::ShapeCollisionCapacity;
        const std::uint64_t shapeQuerySlots64 =
                static_cast<std::uint64_t>(lanes) *
                collisionShapeCount;
        const std::uint64_t surfaceHitSlots64 =
                static_cast<std::uint64_t>(lanes) *
                hip::collision::SurfaceHitCapacity;
        const std::uint64_t meshRangeSlots64 =
                surfaceHitSlots64;
        const std::uint64_t meshCellSlots64 =
                static_cast<std::uint64_t>(lanes) *
                hip::collision::NearCellStorageWords;
        if (eventSlots64 >
                    std::numeric_limits<std::size_t>::max() ||
            compactValueSlots64 >
                    std::numeric_limits<std::size_t>::max() ||
            winnerSlots64 >
                    std::numeric_limits<std::size_t>::max() ||
            collisionSlots64 >
                    std::numeric_limits<std::size_t>::max() ||
            shapeCollisionSlots64 >
                    std::numeric_limits<std::size_t>::max() ||
            collisionTileSlots64 >
                    std::numeric_limits<std::size_t>::max() ||
            shapeCollisionTileSlots64 >
                    std::numeric_limits<std::size_t>::max() ||
            shapeQuerySlots64 >
                    std::numeric_limits<std::size_t>::max() ||
            surfaceHitSlots64 >
                    std::numeric_limits<std::size_t>::max() ||
            meshRangeSlots64 >
                    std::numeric_limits<std::size_t>::max() ||
            meshCellSlots64 >
                    std::numeric_limits<std::size_t>::max()) {
            if (diagnostic != nullptr) {
                *diagnostic =
                        "HIP search calibration buffer dimensions overflow";
            }
            return false;
        }

        const std::size_t candidates = candidateCount;
        const std::size_t eventSlots =
                static_cast<std::size_t>(eventSlots64);
        const std::size_t scratchSlots = static_cast<std::size_t>(GenerationWorkers(candidateCount)) * configuration.maximumEventCount;
        const std::size_t compactValueSlots =
                static_cast<std::size_t>(compactValueSlots64);
        const std::size_t winnerSlots =
                static_cast<std::size_t>(winnerSlots64);
        const std::size_t collisionSlots =
                static_cast<std::size_t>(collisionSlots64);
        const std::size_t collisionTileSlots =
                static_cast<std::size_t>(collisionTileSlots64);
        const std::size_t shapeCollisionTileSlots =
                static_cast<std::size_t>(
                        shapeCollisionTileSlots64);
        const std::size_t shapeQuerySlots =
                static_cast<std::size_t>(shapeQuerySlots64);
        const std::size_t surfaceHitSlots =
                static_cast<std::size_t>(surfaceHitSlots64);
        const std::size_t meshRangeSlots =
                static_cast<std::size_t>(meshRangeSlots64);
        const std::size_t meshCellSlots =
                static_cast<std::size_t>(meshCellSlots64);
        DeviceAllocation<DeviceSample> nextCandidateBestSamples;
        DeviceAllocation<hip::finish::Refinement>
                nextFinishRefinements;
        DeviceAllocation<HipCandidatePhysicsState>
                nextFinishCheckpointStates;
        DeviceAllocation<std::uint32_t> nextFinishCheckpointTicks;
        DeviceAllocation<std::uint32_t> nextRandomStateWords;
        DeviceAllocation<HipSearchInputEvent> nextCandidateEvents;
        DeviceAllocation<std::int32_t> nextCandidateInputValues;
        DeviceAllocation<HipSearchInputEvent> nextTemporaryEvents;
        DeviceAllocation<HipSearchInputEvent> nextPassBaselineEvents;
        DeviceAllocation<std::uint32_t> nextEligibleIndices;
        DeviceAllocation<std::uint32_t> nextSparseReferences;
        DeviceAllocation<std::uint32_t> nextSparseSnapshotReferences;
        DeviceAllocation<HipSearchInputEvent> nextSparseEdits;
        DeviceAllocation<HipSearchInputEvent> nextSparseScratchEdits;
        DeviceAllocation<std::byte> nextEditBacking;
        const std::size_t nextEditStorageBytes =
                compactEditPipeline
                ? EditStorageSize(
                          candidateCount, editCapacity,
                          eraseCapacity, packedEditStorage)
                : 0u;
        DeviceAllocation<std::uint32_t> nextEventCounts;
        DeviceAllocation<std::uint32_t> nextMutationCounts;
        DeviceAllocation<DeviceCandidateStatus> nextStatuses;
        DeviceAllocation<bool> nextActiveCandidates;
        DeviceAllocation<std::uint32_t> nextStartTicks, nextAlikeWords;
        DeviceAllocation<bool> nextDrivingCandidates;
        DeviceAllocation<std::uint32_t> nextLaneOrder;
        DeviceAllocation<std::uint32_t> nextStartKeys;
        DeviceAllocation<ChunkBest> nextChunkBests;
        DeviceAllocation<hip::collision::HipCollisionSearchTile>
                nextCollisionScratch;
        DeviceAllocation<hip::collision::HipCollisionSearchTile>
                nextShapeCollisionScratch;
        DeviceAllocation<GmIso4> nextShapeWorldScratch;
        DeviceAllocation<GmBoxAligned> nextMovingBoundsScratch;
        DeviceAllocation<hip::collision::HipCollisionSurfaceHit>
                nextSurfaceHitScratch;
        DeviceAllocation<hip::collision::HipCollisionMeshRange>
                nextMeshRangeScratch;
        DeviceAllocation<std::uint32_t> nextMeshCellScratch;
        DeviceAllocation<std::uint16_t> nextResponseOrderScratch;
        DeviceAllocation<std::uint32_t> nextSimulationResume;
        DeviceAllocation<std::uint32_t> nextPoolLanes, nextAheadFacts;
#if FOREVERVALIDATOR_SEARCH_CORE
        DeviceAllocation<std::uint32_t> nextCoreCold, nextCoreRecords, nextCarOrder;
        DeviceAllocation<nearlist::Back> nextCoreNear;
#endif
        DeviceAllocation<std::uint32_t> nextScriptWords;
        DeviceAllocation<std::uint64_t> nextTemporalHistories;
        const auto refused = [&]() -> bool {
            return !nextCandidateBestSamples.Allocate(winnerSlots) ||
            !nextFinishRefinements.Allocate(
                    configuration.evaluator.kind ==
                                    HipSearchEvaluatorKind::FinishTime
                            ? candidates
                            : 0u) ||
            !nextFinishCheckpointStates.Allocate(
                    configuration.evaluator.kind ==
                                    HipSearchEvaluatorKind::FinishTime
                            ? candidates
                            : 0u) ||
            !nextFinishCheckpointTicks.Allocate(
                    configuration.evaluator.kind ==
                                    HipSearchEvaluatorKind::FinishTime
                            ? candidates
                            : 0u) ||
            !nextRandomStateWords.Allocate(static_cast<std::size_t>(GenerationWorkers(static_cast<std::uint32_t>(candidates))) * 624u) ||
            !nextCandidateEvents.Allocate(
                    materializesCandidateEvents ? eventSlots : 0u) ||
            !nextCandidateInputValues.Allocate(
                    compactRandomSteeringPipeline
                            ? compactValueSlots
                            : 0u) ||
            !nextTemporaryEvents.Allocate(
                    needsTemporaryEvents ? eventSlots : 0u) ||
            !nextPassBaselineEvents.Allocate(
                    needsPassBaselineEvents ? eventSlots : 0u) ||
            !nextEligibleIndices.Allocate(
                    !needsEligibleIndices ? 0u : sparseMutationPipeline ? scratchSlots : eventSlots) ||
            !nextSparseReferences.Allocate(
                    sparseMutationPipeline ? sparse_events::ReferenceWords(eventSlots, narrowReferences) : 0u) ||
            !nextSparseSnapshotReferences.Allocate(
                    sparseMutationPipeline ? sparse_events::ReferenceWords(scratchSlots, narrowReferences) : 0u) ||
            !nextSparseEdits.Allocate(
                    sparseMutationPipeline ? candidates * sparseEditCapacity : 0u) ||
            !nextSparseScratchEdits.Allocate(
                    sparseMutationPipeline ? static_cast<std::size_t>(GenerationWorkers(candidateCount)) * sparseEditCapacity : 0u) ||
            !nextEditBacking.Allocate(
                    editStorageAliasesTemporary
                            ? 0u : nextEditStorageBytes) ||
            !nextEventCounts.Allocate(candidates) ||
            !nextMutationCounts.Allocate(candidates) ||
            !nextStatuses.Allocate(candidates) ||
            !nextActiveCandidates.Allocate(candidates) ||
            !nextStartTicks.Allocate(candidates) ||
            !nextAlikeWords.Allocate(AlikeWords(candidates)) ||
            !nextDrivingCandidates.Allocate(candidates) ||
            !nextLaneOrder.Allocate(candidates) ||
            !nextStartKeys.Allocate(candidates) ||
            !nextCollisionScratch.Allocate(collisionTileSlots) ||
            !nextShapeCollisionScratch.Allocate(
                    shapeCollisionTileSlots) ||
            !nextShapeWorldScratch.Allocate(shapeQuerySlots) ||
            !nextMovingBoundsScratch.Allocate(shapeQuerySlots) ||
            !nextSurfaceHitScratch.Allocate(surfaceHitSlots) ||
            !nextMeshRangeScratch.Allocate(meshRangeSlots) ||
            !nextMeshCellScratch.Allocate(meshCellSlots) ||
            !nextResponseOrderScratch.Allocate(collisionSlots) ||
#if FOREVERVALIDATOR_SEARCH_CORE
            (usesCore && !AllocateCoreCars(candidates, nextCoreCold, nextCoreRecords, nextCarOrder, nextCoreNear)) ||
#endif
            !nextAheadFacts.Allocate(candidateCount > askedBatchSize ? candidates : 0u) ||
            !nextScriptWords.Allocate(ScriptWords(candidates)) ||
            !nextPoolLanes.Allocate(4u * static_cast<std::size_t>(lanes)) ||
            !nextSimulationResume.Allocate(
                    newLanes ? SimulationResumeSlots(lanesWanted) : 0u) ||
            !nextTemporalHistories.Allocate(candidates * TemporalStride()) ||
            !nextChunkBests.Allocate((candidates - 1u) / ChunkSize + 1u);
        };
        bool isShort = refused();
        if (isShort && inPlace) {
            const auto drop = [&] {
                nextCandidateBestSamples.Reset(); nextFinishRefinements.Reset(); nextFinishCheckpointStates.Reset(); nextFinishCheckpointTicks.Reset();
                nextRandomStateWords.Reset(); nextCandidateEvents.Reset(); nextCandidateInputValues.Reset(); nextTemporaryEvents.Reset();
                nextPassBaselineEvents.Reset(); nextEligibleIndices.Reset(); nextSparseReferences.Reset(); nextSparseSnapshotReferences.Reset();
                nextSparseEdits.Reset(); nextSparseScratchEdits.Reset(); nextEditBacking.Reset(); nextEventCounts.Reset(); nextMutationCounts.Reset();
                nextStatuses.Reset(); nextActiveCandidates.Reset(); nextStartTicks.Reset(); nextAlikeWords.Reset(); nextDrivingCandidates.Reset();
                nextLaneOrder.Reset(); nextStartKeys.Reset(); nextChunkBests.Reset(); nextCollisionScratch.Reset(); nextShapeCollisionScratch.Reset();
                nextShapeWorldScratch.Reset(); nextMovingBoundsScratch.Reset(); nextSurfaceHitScratch.Reset(); nextMeshRangeScratch.Reset();
                nextMeshCellScratch.Reset(); nextResponseOrderScratch.Reset(); nextSimulationResume.Reset(); nextPoolLanes.Reset();
                nextAheadFacts.Reset(); nextScriptWords.Reset(); nextTemporalHistories.Reset();
#if FOREVERVALIDATOR_SEARCH_CORE
                nextCoreCold.Reset(); nextCoreRecords.Reset(); nextCarOrder.Reset(); nextCoreNear.Reset();
#endif
            };
            drop();
            static_cast<void>(hipGetLastError());
            [[maybe_unused]] std::size_t before = 0u, total = 0u, gone = residentBytes;
            static_cast<void>(hipMemGetInfo(&before, &total));
            candidateBestSamples.Reset(); finishRefinements.Reset(); finishCheckpointStates.Reset(); finishCheckpointTicks.Reset();
            randomStateWords.Reset(); candidateEvents.Reset(); candidateInputValues.Reset(); temporaryEvents.Reset(); passBaselineEvents.Reset();
            eligibleIndices.Reset(); sparseReferences.Reset(); sparseSnapshotReferences.Reset(); sparseEdits.Reset(); sparseScratchEdits.Reset();
            editBacking.Reset(); eventCounts.Reset(); mutationCounts.Reset(); statuses.Reset(); activeCandidates.Reset(); startTicks.Reset();
            alikeWords.Reset(); drivingCandidates.Reset(); laneOrder.Reset(); startKeys.Reset(); chunkBests.Reset(); collisionScratch.Reset();
            shapeCollisionScratch.Reset(); shapeWorldScratch.Reset(); movingBoundsScratch.Reset(); surfaceHitScratch.Reset();
            meshRangeScratch.Reset(); meshCellScratch.Reset(); responseOrderScratch.Reset(); simulationResume.Reset(); poolLanes.Reset();
            aheadFacts.Reset(); scriptWords.Reset(); temporalHistories.Reset();
#if FOREVERVALIDATOR_SEARCH_CORE
            coreCold.Reset(); coreRecords.Reset(); carOrder.Reset(); coreNear.Reset();
#endif
            scratchLanes = 0u;
            batchBuffersLost = true;
            UpdateResidentBytes();
#if defined(__HIP_PLATFORM_AMD__)
            // (what was freed is in the card's count a moment later)
            gone -= std::min<std::size_t>(gone, residentBytes);
            const auto from = std::chrono::steady_clock::now();
            for (std::size_t now = 0u; hipMemGetInfo(&now, &total) == hipSuccess && CardFreeMemory(now) < before + gone / 10u * 9u && std::chrono::steady_clock::now() - from < std::chrono::milliseconds(250);) std::this_thread::sleep_for(std::chrono::milliseconds(2));
#endif
            if (ResizeBatchCapacity(candidateCount, diagnostic)) return true;
            static_cast<void>(ResizeBatchCapacity(configuration.maximumBatchSize, nullptr));   // (else at the next batch: Mend)
            return false;
        }
        if (isShort) {
            static_cast<void>(hipGetLastError());
            if (diagnostic != nullptr) {
                *diagnostic =
                        "HIP could not reserve a larger batch within memory headroom or allocator limits (" +
                        lastAllocationRefusal + "); reduce parallel samples or use Optimized CPU";
            }
            return false;
        }

        candidateBestSamples = std::move(nextCandidateBestSamples);
        finishRefinements = std::move(nextFinishRefinements);
        finishCheckpointStates =
                std::move(nextFinishCheckpointStates);
        finishCheckpointTicks =
                std::move(nextFinishCheckpointTicks);
        randomStateWords = std::move(nextRandomStateWords);
        candidateEvents = std::move(nextCandidateEvents);
        candidateInputValues =
                std::move(nextCandidateInputValues);
        temporaryEvents = std::move(nextTemporaryEvents);
        passBaselineEvents = std::move(nextPassBaselineEvents);
        eligibleIndices = std::move(nextEligibleIndices);
        sparseReferences = std::move(nextSparseReferences);
        sparseSnapshotReferences =
                std::move(nextSparseSnapshotReferences);
        sparseEdits = std::move(nextSparseEdits);
        sparseScratchEdits = std::move(nextSparseScratchEdits);
        editBacking = std::move(nextEditBacking);
        editStorageBytes = nextEditStorageBytes;
        eventCounts = std::move(nextEventCounts);
        mutationCounts = std::move(nextMutationCounts);
        statuses = std::move(nextStatuses);
        activeCandidates = std::move(nextActiveCandidates);
        startTicks = std::move(nextStartTicks);
        alikeWords = std::move(nextAlikeWords);
        drivingCandidates = std::move(nextDrivingCandidates);
        laneOrder = std::move(nextLaneOrder);
        startKeys = std::move(nextStartKeys);
        chunkBests = std::move(nextChunkBests);
        if (newLanes) {
            collisionScratch = std::move(nextCollisionScratch);
            shapeCollisionScratch =
                    std::move(nextShapeCollisionScratch);
            shapeWorldScratch = std::move(nextShapeWorldScratch);
            movingBoundsScratch =
                    std::move(nextMovingBoundsScratch);
            surfaceHitScratch = std::move(nextSurfaceHitScratch);
            meshRangeScratch = std::move(nextMeshRangeScratch);
            meshCellScratch = std::move(nextMeshCellScratch);
            responseOrderScratch =
                    std::move(nextResponseOrderScratch);
            simulationResume = std::move(nextSimulationResume);
            poolLanes = std::move(nextPoolLanes);
        }
#if FOREVERVALIDATOR_SEARCH_CORE
        coreCold = std::move(nextCoreCold);
        coreRecords = std::move(nextCoreRecords);
        carOrder = std::move(nextCarOrder);
        if (nextCoreNear.Count() != 0u) coreNear = std::move(nextCoreNear);
#endif
        aheadFacts = std::move(nextAheadFacts);
        scriptWords = std::move(nextScriptWords);
        temporalHistories = std::move(nextTemporalHistories);
        configuration.maximumBatchSize = candidateCount;
        scratchLanes = lanesWanted;
        batchBuffersLost = false;
        UpdateResidentBytes();
        if (diagnostic != nullptr) {
            diagnostic->clear();
        }
        return true;
    }

    // Fills the around-walls corners the last batch marked missed, on the
    // host copy and the device's; how many (0: the batch needed none).
    std::uint64_t FillMissedAroundWallsCorners(std::string *diagnostic) {
        namespace around_walls = forevervalidator::experimental::around_walls;
        std::vector<unsigned char> &host = configuration.aroundWallsTables;
        std::uint64_t total = 0u;
        for (std::uint32_t trigger = 0u;
             trigger < configuration.evaluator.distanceTriggerCount; ++trigger) {
            if (configuration.triggerTables.triggerMotions[trigger] != 0u) continue;   // (has no table)
            const std::uint64_t offset = configuration.triggerTables.aroundWallsOffsets[trigger];
            around_walls::Header header;
            std::memcpy(&header, host.data() + offset, sizeof header);
            unsigned char *device = aroundWallsTables.Get() + offset;
            std::uint32_t any = 0u;
            hipError_t error = hipMemcpy(&any, device + header.missed, sizeof any,
                                           hipMemcpyDeviceToHost);
            if (error == hipSuccess && any == 0u) continue;
            const std::uint64_t missedBytes = around_walls::MissedBytes(header.cornerCount);
            std::vector<std::uint32_t> words(missedBytes / 4u);
            if (error == hipSuccess) {
                error = hipMemcpy(words.data(), device + header.missed, missedBytes,
                                   hipMemcpyDeviceToHost);
            }
            if (error == hipSuccess) error = hipMemset(device + header.missed, 0, missedBytes);
            if (error != hipSuccess) {
                *diagnostic = HipFailure("reading HIP around-walls missed corners", error);
                return 0u;
            }
            const auto *corners = reinterpret_cast<const around_walls::Corner *>(
                    host.data() + offset + header.corners);
            std::vector<std::uint64_t> missed;
            for (std::size_t word = 1u; word < words.size(); ++word) {
                for (std::uint32_t bit = 0u; words[word] != 0u && bit < 32u; ++bit) {
                    const std::uint64_t corner = (word - 1u) * 32u + bit;
                    if ((words[word] >> bit & 1u) != 0u &&
                        corners[corner].direct == around_walls::kCornerUnfilled) {
                        missed.push_back(corner);
                    }
                }
            }
            if (missed.empty()) continue;
            missed = around_walls::MissedAndNear(host.data() + offset, std::move(missed));
            std::atomic<std::size_t> next{0u};
            const auto fill = [&] {
                for (std::size_t i; (i = next.fetch_add(1u)) < missed.size();) {
                    around_walls::FillCorner(host.data() + offset, missed[i]);
                }
            };
            const std::size_t helpers = std::min<std::size_t>(
                    std::max(1u, std::thread::hardware_concurrency()) - 1u, missed.size() / 8u);
            RunOnThreads(helpers + 1u, [&](std::size_t) { fill(); });
            error = hipMemcpy(device + header.corners, host.data() + offset + header.corners,
                               header.cornerCount * sizeof(around_walls::Corner),
                               hipMemcpyHostToDevice);
            if (error != hipSuccess) {
                *diagnostic = HipFailure("uploading HIP around-walls corners", error);
                return 0u;
            }
            if (configuration.aroundWallsFilled) {
                configuration.aroundWallsFilled(trigger, host.data() + offset);
            }
            total += missed.size();
        }
        return total;
    }

    // Copies the global best (sample, state, inputs, counts) to or from
    // the backup.
    hipError_t CopyGlobalBest(bool restore) {
        if (restore) knownBest.reset();
        const std::pair<std::byte *, std::size_t> parts[] = {
                {reinterpret_cast<std::byte *>(globalBestSample.Get()), globalBestSample.Bytes()},
                {reinterpret_cast<std::byte *>(globalBestState.Get()), globalBestState.Bytes()},
                {reinterpret_cast<std::byte *>(globalBestInputs.Get()), globalBestInputs.Bytes()},
                {reinterpret_cast<std::byte *>(globalBestEventCount.Get()),
                 globalBestEventCount.Bytes()},
                {reinterpret_cast<std::byte *>(globalBestMutationCount.Get()),
                 globalBestMutationCount.Bytes()},
                {reinterpret_cast<std::byte *>(globalBestRows.Get()), globalBestRows.Bytes()}};
        std::size_t total = 0u;
        for (const auto &part : parts) total += part.second;
        if (globalBestBackup.Bytes() != total && !globalBestBackup.Allocate(total)) {
            return hipErrorOutOfMemory;
        }
        std::size_t offset = 0u;
        for (const auto &part : parts) {
            if (part.second == 0u) continue;
            std::byte *backup = globalBestBackup.Get() + offset;
            const hipError_t error = hipMemcpy(restore ? part.first : backup,
                                                 restore ? backup : part.first, part.second,
                                                 hipMemcpyDeviceToDevice);
            if (error != hipSuccess) return error;
            offset += part.second;
        }
        return hipSuccess;
    }

    // How many candidates are made at a time.
    std::uint32_t GenerationWorkers(std::uint32_t candidates) const {
        return sparse_events::ScratchStride(candidates, madeAtOnce);
    }
    // Fewer at once where what they are made with (4 lists of the events at the most, and the random numbers) would take more than a
    // sixteenth of the memory that may be taken: a whole race's took 250 MB.
    void ShareMaking(std::uint64_t events) {
        madeAtOnce = sparse_events::MadeAtOnce;
        const std::uint64_t each = events * (narrowReferences ? 6u : 8u) + 624u * sizeof(std::uint32_t);
        for (const std::size_t room = MemoryRoom(); madeAtOnce > 2048u && madeAtOnce * each > room / 16u;) madeAtOnce /= 2u;
        static const char *const said = std::getenv("FOREVERVALIDATOR_SEARCH_MAKES");
        if (said != nullptr) madeAtOnce = 1u << std::min<unsigned long>(std::strtoul(said, nullptr, 10), 14u);   // (to measure)
    }

    // How many candidates a launch goes through that makes their inputs, reads
    // them, puts them in order: none is to hold the card for long. What a batch took is
    // measured, and the next one's launches are as large as that allows.
    // (FinishPieces: those that refine finishes, ForFinishes.)
    enum Pieces : std::uint32_t { InputPieces = 1u, FinishPieces = 2u };
    std::uint32_t piecesHalved = 0u;   // so often
    // (each pass, in each segment that changes, costs its own time: ten took 90 ms on an RTX 5060 for 16,384. Fewer candidates at once hardly
    // shorten it below what one takes, so the passes are shared out among launches first.)
    std::uint32_t InputSteps(bool baseline) const {
        if (!sparseMutationPipeline || baseline) return 1u;
        return static_cast<std::uint32_t>(std::max<std::size_t>(
                configuration.modifiers.size() * (configuration.mutationSegments.empty() ? 1u : configuration.changedSegmentCount), 1u));
    }
    std::uint32_t stepsAtOnce = [] {
        const char *const said = std::getenv("FOREVERVALIDATOR_SEARCH_PASSES_AT_ONCE");   // (to measure)
        return said != nullptr ? std::max(static_cast<std::uint32_t>(std::strtoul(said, nullptr, 10)), 1u) : 1u;   // (RTX 5060, ten passes: 274,000 attempts a second with one, 262,000 with two, 247,000 with four)
    }();
    const bool listsTogether = [] {
        const char *const said = std::getenv("FOREVERVALIDATOR_SEARCH_LISTS_TOGETHER");   // (to measure)
        return said == nullptr || *said != '0';
    }();
    std::uint32_t InputsAtOnce() const {
        constexpr std::uint32_t Least = 1024u;
        static_assert(Least % GenerationBlockSize == 0u);
        std::uint32_t count = std::max<std::uint32_t>(madeAtOnce, GenerationBlockSize);   // (whole blocks)
        const std::uint64_t passes = sparseMutationPipeline
                ? std::min(InputSteps(false), stepsAtOnce)
                : std::max<std::size_t>({configuration.modifiers.size(), configuration.changedSegmentCount, 3u});
        const std::uint64_t fits = std::uint64_t{1500u} * multiprocessorCount / passes;
        while (count > 2048u && count > fits) count /= 2u;
        return std::max(std::min(count, Least), count >> std::min(piecesHalved, 31u));
    }
    // After a batch, when the card has done it.
    void MeasurePieces() {
        if (!Sliced()) return;
        const double longest = inputLaunches.Longest(InputPieces, "").milliseconds;
        if (longest > 1.2 * configuration.launchMilliseconds) {
            if (stepsAtOnce > 1u && InputSteps(false) > 1u) --stepsAtOnce;
            else if (InputsAtOnce() > 1024u) ++piecesHalved;
        } else if (longest > 0.0 && longest < 0.4 * configuration.launchMilliseconds) {
            if (piecesHalved != 0u) --piecesHalved;
        }
    }
    // (the longest of a batch's launches: those of its simulation and its end, or of what was made for it)
    void TellLongestLaunch(LongestLaunch longest, std::uint32_t attempts, HipSearchBatchExecution *result, bool fresh = true) const {
        if (fresh) {
            const LongestLaunch inputs = inputLaunches.Longest(InputPieces, "the inputs"), finishes = inputLaunches.Longest(FinishPieces, "the finishes' exact times");
            longest.Or(inputs.milliseconds, inputs.what);
            longest.Or(finishes.milliseconds, finishes.what);
        }
        longest.Or(LongestFilling(), "filling the map's table");
        result->longestLaunchMilliseconds = longest.milliseconds;
        result->longestLaunch = longest.what + ", in a batch of " + std::to_string(attempts);
    }
    template <typename Launch>
    void ForInputs(std::uint32_t candidateCount, const Launch &launch) {
        const std::uint32_t atOnce = InputsAtOnce();
        for (std::uint32_t first = 0u; first < candidateCount; first += std::min(atOnce, candidateCount - first)) {
            launch(first, (std::min(atOnce, candidateCount - first) - 1u) / GenerationBlockSize + 1u);
            inputLaunches.Mark(InputPieces, std::min(atOnce, candidateCount - first));
        }
    }

    // The launches that refine the finishes that the core has not measured. Each ends when its time is over (24 tries for a tick take one car
    // 50 ms on a very large map), and the next one goes on with what it has left. How many a launch can take at a time is known only by trying:
    // the first are few, and each goes by the time of the one before it.
    template <typename Launch>
    void ForFinishes(std::uint32_t candidateCount, const Launch &launch) {
        SliceLimits limits;
        if (Sliced()) {
            limits = Limits(1u);   // (all blocks go by the first one's beginning)
            if (limits.time != 0u) limits.time = std::max<std::uint64_t>(limits.time * 6u / 10u, 1u);
        }
        std::uint32_t atOnce = Sliced() ? 512u : candidateCount;   // (2,048 took up to 100 ms on a RX 9070 XT)
        for (std::uint32_t first = 0u; first < candidateCount;) {
            const std::uint32_t end = first + std::min(atOnce, candidateCount - first);
            double milliseconds = -1.0;
            bool several = false;
            for (std::uint32_t left = 1u, round = 0u; left != 0u; ++round) {
                hipMemsetAsync(finishesLeft.Get(), 0, finishesLeft.Bytes());
                launch(first, end, limits, round != 0u);
                inputLaunches.Mark(FinishPieces, end - first);
                if (!Sliced()) break;
                if (round == 0u) milliseconds = inputLaunches.WaitForLast();
                else several = true;
                left = 0u;
                if (hipMemcpy(&left, finishesLeft.Get(), sizeof(left), hipMemcpyDeviceToHost) != hipSuccess) return;   // (what comes next says so)
            }
            first = end;
            if (first == candidateCount) break;
            if (milliseconds < 0.0) continue;   // (not known: as many again)
            const double share = milliseconds / configuration.launchMilliseconds;
            const double fits = several ? (share < 0.9 ? 4.0 : share < 1.2 ? 1.0 : 0.5) : 0.7 / std::max(share, 1.0e-3);
            atOnce = static_cast<std::uint32_t>(std::clamp(atOnce * std::min(fits, 8.0), 256.0, double{1u << 20u}));
        }
    }

    // The launches that make a batch's candidates.
    void GenerateCandidates(std::uint64_t firstCandidateId,
                            std::uint32_t candidateCount,
                            bool baseline) {
        const std::uint32_t workers = std::min(GenerationWorkers(candidateCount), InputsAtOnce());
        inputLaunches.Begin();
        const std::uint32_t steps = InputSteps(baseline);
        const std::uint32_t together = Sliced() ? stepsAtOnce : steps;
        ForInputs(candidateCount, [&](std::uint32_t first, std::uint32_t) {
        for (std::uint32_t step = 0u; step < steps; step += together) {
        if (step != 0u) inputLaunches.Mark(InputPieces, std::min(InputsAtOnce(), candidateCount - first));
        GenerateSearchCandidatesKernel
                <<<(workers - 1u) / GenerationBlockSize + 1u, GenerationBlockSize>>>(
                GenerationWorkers(candidateCount), first, first + std::min(InputsAtOnce(), candidateCount - first),
                step, step + together,
                baselineInputs.Get(),
                static_cast<std::uint32_t>(
                        configuration.baselineInputs.size()),
                static_cast<std::uint32_t>(
                        immutableInputTail.size()),
                modifiers.Get(),
                static_cast<std::uint32_t>(
                        configuration.modifiers.size()),
                mutationSegments.Get(),
                static_cast<std::uint32_t>(configuration.mutationSegments.size()),
                configuration.changedSegmentCount,
                smoothWeights.Get(),
                mutableBoundaryControls.Get(),
                configuration.tickDurationMs,
                firstCandidateId,
                candidateCount,
                baseline,
                configuration.useLegacyMutationPipelineForTesting,
                baselineInputsCanonical,
                compactRandomSteeringPipeline,
                compactEditPipeline,
                sparseMutationPipeline,
                directDeletionPipeline,
                directExistingEventPipeline,
                static_cast<std::uint32_t>(
                        configuration.maximumEventCount),
                compactInputIndices.Get(),
                compactInputCount,
                candidateInputValues.Get(),
                candidateBestSamples.Get(),
                randomStateWords.Get(),
                candidateEvents.Get(),
                temporaryEvents.Get(),
                passBaselineEvents.Get(),
                eligibleIndices.Get(),
                sharedEligibleIndices.Get(),
                sharedEligibleCount,
                CandidateEdits(candidateCount),
                SparseCandidateEvents(candidateCount),
                eventCounts.Get(),
                mutationCounts.Get(),
                statuses.Get(),
                activeCandidates.Get(),
                startTicks.Get(),
                cancellation.Get());
        }
        });
        if (compactEditPipeline && materializesCandidateEvents) {
            ForInputs(candidateCount, [&](std::uint32_t first, std::uint32_t blocks) {
            EncodeSearchCandidateEditsKernel
                    <<<blocks, GenerationBlockSize>>>(
                    baselineInputs.Get(),
                    static_cast<std::uint32_t>(
                            configuration.baselineInputs.size()),
                    candidateEvents.Get(),
                    static_cast<std::uint32_t>(
                            configuration.maximumEventCount),
                    eventCounts.Get(),
                    eligibleIndices.Get(),
                    CandidateEdits(candidateCount),
                    statuses.Get(),
                    activeCandidates.Get(),
                    candidateCount,
                    first);
            });
        }
    }

    struct SimulationLaunch {
        std::uint64_t firstCandidateId;
        std::uint32_t candidateCount;
        bool baseline;
        double currentTimeSeconds;
        // (of the launch: with a pool, no more than the GPU runs at once)
        std::uint32_t blocks;
        std::uint32_t *resumeWords;
        CandidatePool pool;
        BaselineSnapshots snapshots;
    };

    // Before a batch's slice of that number: its groups of candidates, and
    // where it reads the records of the one before and writes its own.
    void GroupLanes(SimulationLaunch &launch, std::uint32_t slice) {
        const std::size_t lanes = scratchLanes;
        std::uint32_t *order = poolLanes.Get() + 2u * lanes;
        std::uint32_t *keys = poolLanes.Get() + 3u * lanes;
        const std::size_t before = slice & 1u;
        const std::size_t after = 1u - before;
        hipMemsetAsync(order, 0xff, lanes * sizeof(std::uint32_t));
        if (slice != 0u) {
            GroupLanesKernel
                    <<<(scratchLanes - 1u) / GenerationBlockSize + 1u,
                       GenerationBlockSize>>>(keys, scratchLanes, order);
        }
        hipMemsetAsync(keys, 0xff, lanes * sizeof(std::uint32_t));
        const std::size_t recordWords =
                Sliced() ? lanes * SimulationRecordWords() : 0u;
        launch.resumeWords = simulationResume.Get() + before * recordWords;
        launch.pool.nextWords = simulationResume.Get() + after * recordWords;
        launch.pool.order = order;
        launch.pool.lanes = poolLanes.Get() + before * lanes;
        launch.pool.nextLanes = poolLanes.Get() + after * lanes;
        launch.pool.nextKeys = keys;
    }

    hipError_t LaunchSimulation(const SimulationLaunch &launch,
                                 bool resumed,
                                 const SliceLimits &limits,
                                 std::uint32_t *running) {
        const std::uint32_t conditionInstructionCount =
                configuration.condition
                ? ConditionLength()
                : 0u;
        const double lastImprovementTimeSeconds =
                configuration.condition
                ? configuration.condition->lastImprovementTimeSeconds
                : 0.0;
        const double lastRestartTimeSeconds =
                configuration.condition
                ? configuration.condition->lastRestartTimeSeconds
                : 0.0;
        return LaunchRuntimeKernel(
            SelectedSimulationKernel(),
            launch.blocks,
            configuration.deviceScene,
            configuration.deviceStaticConfiguration,
            branchState.Get(),
            mutableBoundaryControls.Get(),
            baselineTicks.Get(),
            timelineTickCount,
            evaluator.Get(),
            condition.Get(),
            conditionInstructionCount,
            lastImprovementTimeSeconds,
            lastRestartTimeSeconds,
            launch.currentTimeSeconds,
            configuration.tickDurationMs,
            configuration.prestartDurationMs,
            configuration.branchTimeMs,
            mutableFromTimeMs,
            configuration.evaluationStartTimeMs,
            evaluationTickCount,
            launch.firstCandidateId,
            launch.candidateCount,
            launch.baseline,
            static_cast<std::uint32_t>(
                    configuration.maximumEventCount),
            candidateBestSamples.Get(),
            finishCheckpointStates.Get(),
            finishCheckpointTicks.Get(),
            baselineInputs.Get(),
            static_cast<std::uint32_t>(
                    configuration.baselineInputs.size()),
            candidateEvents.Get(),
            candidateInputValues.Get(),
            compactInputOffsets.Get(),
            compactInputCount,
            compactRandomSteeringPipeline,
            compactEditPipeline,
            sparseMutationPipeline,
            CandidateEdits(launch.candidateCount),
            SparseCandidateEvents(launch.candidateCount),
            eventCounts.Get(),
            statuses.Get(),
            launch.baseline ? activeCandidates.Get() : DrivingCandidates(),
            collisionScratch.Get(),
            shapeCollisionScratch.Get(),
            shapeWorldScratch.Get(),
            movingBoundsScratch.Get(),
            surfaceHitScratch.Get(),
            meshRangeScratch.Get(),
            meshCellScratch.Get(),
            responseOrderScratch.Get(),
            scratchLanes,
            collisionShapeCount,
            cancellation.Get(),
            resumed,
            limits,
            running,
            launch.resumeWords,
            launch.pool,
            TemporalView(),
            launch.snapshots,
            reinterpret_cast<const DistanceBounds *>(distanceBounds.Get()),
            ScriptLaunch());
    }

#if FOREVERVALIDATOR_SEARCH_CORE
    // One slice of the core search: the core kernel, then the present one for
    // what that left to it. left: the attempts that go on, as an earlier slice said (0: none did yet).
    hipError_t LaunchCore(SimulationLaunch launch, bool resumed, const SliceLimits &limits, std::uint32_t *running, SlicedLaunch &slices) {
        const std::uint32_t left = slices.LastRunning();
        CoreArguments a{};
        a.scene = configuration.deviceScene;
        a.clipDrives = coreDrives.Get();
        a.clipBodies = coreBodies;
        a.kinds = coreKinds.Get();
        a.kindCount = static_cast<std::uint32_t>(coreKinds.Count());
        a.sizes = coreSizes.Get();
        a.launch = ++coreLaunch;
        a.movers = coreMovers.Get();
        a.moverCount = moverBoxes;
        a.moverFirstMs = moverFirstMs; a.moverStepMs = moverStepMs; a.moverRows = moverRows;
        a.moverTicks = moverWay.Ticks(timelineTickCount);
        a.moverReach = moverReach;
        a.movedSurfaces = coreMovedSurfaces.Get();
        a.movedPlaces = coreMovedPlaces.Get();
        a.movedCount = static_cast<std::uint32_t>(coreMovedSurfaces.Count());
        a.movedTriggers = coreMovedTriggers;
        a.scripts = ScriptLaunch();
        a.nearScene = coreScene; a.nearScene.nodes = coreNodes.Get(); a.nearScene.order = coreOrder.Get(); a.nearScene.ground = coreGround.Get();
#if FOREVERVALIDATOR_CORE_MAP
        if (coreWay != nullptr && !resumed) coreWay->Begin();
        // (one launch in sixteen goes by the lists at the least: cars may wait for that, where the table has nothing and never will)
        coreLaunches = resumed ? coreLaunches + 1u : 0u;
        const bool wantsTable = coreMap.Get() != nullptr && !coreTableStuck && (coreWay != nullptr ? coreWay->Next() : coreLaunches % 16u != 15u);
        if (wantsTable) {
            PrepareCoreMap(a.map);
            slices.KernelBegins();
            if (coreWay != nullptr && a.map.bricks == nullptr) coreWay->Without();
        }
#endif
        a.nearBack = coreNear.Get();
        a.branchState = branchState.Get();
        a.mutableBoundaryControls = mutableBoundaryControls.Get();
        a.baselineTicks = baselineTicks.Get();
        a.evaluator = evaluator.Get();
        a.distanceBounds = reinterpret_cast<const DistanceBounds *>(distanceBounds.Get());
        static const bool atOnce = std::getenv("FOREVERVALIDATOR_DISTANCES_AT_ONCE") != nullptr;   // (to compare)
        // (Not with race clips, where a later tick's car is another one, and not around walls.)
        a.distancesLater = !atOnce && configuration.evaluator.kind == HipSearchEvaluatorKind::Distance && a.distanceBounds != nullptr &&
                configuration.aroundWallsTables.empty() && !Scripted() && !coreHasClips;
        a.stunts = SimulatesStunts();
        a.reads = coreReads;
        a.condition = condition.Get();
        if (configuration.condition) {
            a.conditionInstructionCount = ConditionLength();
            a.lastImprovementTimeSeconds = configuration.condition->lastImprovementTimeSeconds;
            a.lastRestartTimeSeconds = configuration.condition->lastRestartTimeSeconds;
        }
        a.currentTimeSeconds = launch.currentTimeSeconds;
        a.temporalWords = temporalHistories.Get();
        a.temporalStride = TemporalStride();
        static const bool everySample = std::getenv("FOREVERVALIDATOR_TEST_NO_STOP") != nullptr;   // (tests that compare every attempt)
        a.betterOnly = !everySample;
        a.timelineTickCount = timelineTickCount;
        a.tickDurationMs = configuration.tickDurationMs;
        a.prestartDurationMs = configuration.prestartDurationMs;
        a.evaluationTickCount = evaluationTickCount;
        a.branchTimeMs = configuration.branchTimeMs;
        a.mutableFromTimeMs = mutableFromTimeMs;
        a.evaluationStartTimeMs = configuration.evaluationStartTimeMs;
        a.firstCandidateId = launch.firstCandidateId;
        // (for measurements: other lengths of a turn)
        static const std::pair<std::uint32_t, std::uint32_t> turn = [] {
            const char *const ticks = std::getenv("FOREVERVALIDATOR_CORE_TURN"), *const rounds = std::getenv("FOREVERVALIDATOR_CORE_ROUNDS");
            return std::pair<std::uint32_t, std::uint32_t>{
                    ticks != nullptr ? std::max(1, std::atoi(ticks)) : FOREVERVALIDATOR_CORE_TURN, rounds != nullptr ? std::max(0, std::atoi(rounds)) : FOREVERVALIDATOR_CORE_ROUNDS};
        }();
        static const std::uint32_t abreast = std::getenv("FOREVERVALIDATOR_CORE_ABREAST") != nullptr
                ? static_cast<std::uint32_t>(std::max(1, std::atoi(std::getenv("FOREVERVALIDATOR_CORE_ABREAST")))) : FOREVERVALIDATOR_CORE_ABREAST;
        a.turnTicks = turn.first;
        a.turnRounds = turn.second;
        static const std::uint32_t beginsAt = std::getenv("FOREVERVALIDATOR_CORE_BEGINS_AT") != nullptr ? static_cast<std::uint32_t>(std::max(1, std::atoi(std::getenv("FOREVERVALIDATOR_CORE_BEGINS_AT")))) : 32u;
        a.beginsAt = beginsAt;
        a.candidateCount = launch.candidateCount;
        a.eventCapacity = static_cast<std::uint32_t>(configuration.maximumEventCount);
        a.candidateBestSamples = candidateBestSamples.Get();
        a.finishCheckpointTicks = finishCheckpointTicks.Get();
        a.finishCheckpointStates = finishCheckpointStates.Get();
        a.finishRefinements = MeasuresFinishes() && !finishesApart ? finishRefinements.Get() : nullptr;
        a.finishBests = finishBests.Get();
        a.baselineInputs = baselineInputs.Get();
        a.candidateEvents = candidateEvents.Get();
        a.candidateInputValues = candidateInputValues.Get();
        a.compactInputOffsets = compactInputOffsets.Get();
        a.baselineInputCount = static_cast<std::uint32_t>(configuration.baselineInputs.size());
        a.compactRandomSteeringPipeline = compactRandomSteeringPipeline;
        a.compactEditPipeline = compactEditPipeline;
        a.sparseMutationPipeline = sparseMutationPipeline;
        a.candidateEdits = CandidateEdits(launch.candidateCount);
        a.sparseCandidateEvents = SparseCandidateEvents(launch.candidateCount);
        a.eventCounts = eventCounts.Get();
        a.statuses = statuses.Get();
        a.activeCandidates = DrivingCandidates();
        a.cancellation = cancellation.Get();
        a.limits = limits;
        a.running = running;
        a.lanes = std::min(CoreLanes(launch.candidateCount), CoreLanes());
        // (of a warp, or of coreStep warps: the kernel spreads them over the blocks)
#if FOREVERVALIDATOR_CORE_MAP
        // (the launch after one that asked for many blocks goes by the lists: so many cars wait for them)
        const bool byTable = a.map.bricks != nullptr && !coreMap.Get()->ByLists() && (left == 0u || left > CoreMap::Least() || (coreWay != nullptr && coreWay->LastByTable()));
#else
        const bool byTable = false;
#endif
        const std::uint32_t blockWarps = byTable ? 1u : coreStep > 1u && (left == 0u ? launch.candidateCount : left) <= CoreAloneBelow() ? 1u : coreStep;
        const std::uint32_t fit = byTable ? CoreTableBlocks(UINT32_MAX) : blockWarps == coreStep ? CoreBlocks(UINT32_MAX) : CoreBlocks(UINT32_MAX) * coreStep;
        const std::uint32_t blocks = std::min(std::max(1u, fit * CoreWarpShare() / 100u), a.lanes / CoreBlockSize);
        a.resumeWords = coreRecords.Get();
        a.recordWords = static_cast<std::uint32_t>(CoreRecordWords());
        a.who = coreRecords.Get() + a.lanes * (CoreRecordWords() + 1u);
        a.taken = coreCold.Get() + CoreLanes() + 3u;
        a.turns = a.taken + 1u;
        a.whys = a.turns + 1u;
        a.busy = carOrder.Get() + CoreLanes() + hip::carorder::ScratchWords;
        a.snapshots = launch.snapshots;
        if (beginnings) {
            a.forks = beginnings->forks;
            a.firstForks = beginnings->firstForks;
            a.parents = beginnings->parents;
            a.freeLanes = beginnings->freeLanes;
            a.alone = beginnings->alone;
            a.drivers = beginnings->alike.drivers;
            a.driving = beginnings->alike.driving;
        }
        a.cold = coreCold.Get();
        std::uint32_t *const coldCounts = coreCold.Get() + CoreLanes() + 1u;
        hipError_t error = hipMemsetAsync(coldCounts, 0, 2u * sizeof(std::uint32_t));
        a.goesOn = a.whys + CoreWhys;
        std::uint32_t *const rounds = a.goesOn + 1u, *const warps = rounds + 1u;
        a.warps = warps;
        a.more = warps + 1u;
        if (!resumed) {
            if (error == hipSuccess) error = hipMemsetAsync(a.taken, 0, (7u + CoreWhys) * sizeof(std::uint32_t));
            if (error == hipSuccess) error = hipMemsetAsync(a.resumeWords, ResumeNotBegunByte, a.lanes * sizeof(std::uint32_t));
            if (error == hipSuccess) error = hipMemsetAsync(a.busy, 0, a.lanes / CoreBlockSize * sizeof(std::uint32_t));
            if (beginnings) {
                PlaceLanesKernel<<<(a.lanes - 1u) / GenerationBlockSize + 1u, GenerationBlockSize>>>(*beginnings, a.resumeWords, a.lanes, ResumeLater);
                if (error == hipSuccess) error = hipGetLastError();
            }
        }
        // Neighbours into one warp: they share their triangles, and their ticks have as many substeps.
        if (!resumed && error == hipSuccess) error = hipMemsetAsync(a.turns, 0x7f, sizeof(std::uint32_t));   // (a new order)
        if (limits.ticks == 0u) {   // (cancelled: every car once more)
            if (error == hipSuccess) error = hipMemsetAsync(a.turns, 0, sizeof(std::uint32_t));
            if (error == hipSuccess) error = hipMemsetAsync(a.goesOn, 0, sizeof(std::uint32_t));
            if (error == hipSuccess) error = hipMemsetAsync(a.cold, 0, sizeof(std::uint32_t));
        } else if (error == hipSuccess) {
            error = hip::carorder::LaunchCarOrder(
                    a.resumeWords, a.lanes, a.recordWords, 2u + offsetof(HipCandidatePhysicsState, body.current.position) / 4u,
                    carOrder.Get(), {a.turns, a.goesOn, a.cold, rounds, warps}, a.taken, a.more, a.candidateCount,
                    std::max(std::min(blocks * blockWarps, a.lanes / CoreBlockSize) * CoreBlockSize / 2u * abreast, a.lanes / 4u), carOrder.Get() + CoreLanes(),
                    byTable && !CoreByPlace() ? coreSubsteps : 0.0f, 2u + offsetof(HipCandidatePhysicsState, body.current.linearSpeed) / 4u, 2u + offsetof(HipCandidatePhysicsState, body.current.angularSpeed) / 4u);
            a.order = carOrder.Get();
        }
        std::tuple<CoreArguments> arguments(a);
        int device = 0;
        if (error == hipSuccess) error = hipGetDevice(&device);
        if (error == hipSuccess) {
            static std::mutex mutex;
            static std::map<std::pair<int, int>, std::uint64_t> owners;   // whose constants a GPU has
            const std::pair<int, int> here(device, byTable ? (corePlainScripts ? 14 : coreClips ? 7 : coreJudged ? (coreWide ? 15 : 11) : coreRich ? 12 : coreWide ? 6 : coreFinishes ? 10 : 5) : corePlainScripts ? 13 : coreScripted ? 2 : coreClips ? 4 : coreJudged ? (coreWide ? 16 : 8) : coreRich ? 1 : coreWide ? 3 : coreFinishes ? 9 : 0);
            const std::lock_guard<std::mutex> lock(mutex);
            if (owners[here] != coreId) {
                owners.erase(here);
                error = byTable ? (corePlainScripts ? SetHipCorePlainScriptTableConstants : coreClips ? SetHipCoreClipsTableConstants : coreJudged ? (coreWide ? SetHipCoreJudgedCarsTableConstants : SetHipCoreJudgedTableConstants) : coreRich ? SetHipCoreWideTableConstants : coreWide ? SetHipCoreCarsTableConstants : coreFinishes ? SetHipCoreFinishTableConstants : SetHipCoreTableConstants)(tableConstants.get(), sizeof(CoreConstants)) :
                        corePlainScripts ? SetHipCorePlainScriptConstants(coreConstants.get(), sizeof(CoreConstants)) :
                        coreScripted ? SetHipCoreScriptConstants(coreConstants.get(), sizeof(CoreConstants)) :
                        coreClips ? SetHipCoreClipsConstants(coreConstants.get(), sizeof(CoreConstants)) :
                        coreJudged ? (coreWide ? SetHipCoreJudgedCarsConstants : SetHipCoreJudgedConstants)(coreConstants.get(), sizeof(CoreConstants)) :
                        coreRich ? SetHipCoreWideConstants(coreConstants.get(), sizeof(CoreConstants)) :
                        coreWide ? SetHipCoreCarsConstants(coreConstants.get(), sizeof(CoreConstants)) :
                        coreFinishes ? SetHipCoreFinishConstants(coreConstants.get(), sizeof(CoreConstants))
                                 : SetHipCoreConstants(coreConstants.get(), sizeof(CoreConstants));
                if (error != hipSuccess) return error;
                owners[here] = coreId;
            }
            slices.Names(byTable ? "the core by the map's table" : "the core by its lists", blocks);
            error = LaunchRuntimeKernelImpl(byTable ? CoreTableKernel() : CoreKernel(), blocks, blockWarps * CoreBlockSize, arguments,
                                            std::index_sequence_for<CoreArguments>{}, byTable ? 0u : CoreSharedBytes(blockWarps));
        }
        const std::uint32_t progressSlot = static_cast<std::uint32_t>(running - sliceRunning.Get());
        if (error == hipSuccess) error = hipMemcpyAsync(coreProgress.Get() + progressSlot, a.whys + CoreDrove, sizeof(std::uint32_t), hipMemcpyDeviceToHost);
        if (error == hipSuccess) error = hipMemcpyAsync(coreProgress.Get() + SlicedLaunch::kSlots + progressSlot, a.cold, sizeof(std::uint32_t), hipMemcpyDeviceToHost);
        if (error != hipSuccess) return error;
#if FOREVERVALIDATOR_CORE_MAP
        if (byTable) coreMap.Get()->Ask();
        if (coreWay != nullptr) {
            const std::uint32_t slot = static_cast<std::uint32_t>(running - sliceRunning.Get());
            coreSlices[slot] = {byTable, !resumed, byTable && coreMap.Get()->Making()};
            error = hipMemcpyAsync(coreDriven.Get() + slot, a.whys + CoreDrove, sizeof(std::uint32_t), hipMemcpyDeviceToHost);
            if (error != hipSuccess) return error;
        }
#endif
        launch.resumeWords = a.resumeWords;
        launch.pool.resumeStride = a.lanes;
        launch.pool.recordWords = a.recordWords;
        launch.pool.cold = coreCold.Get();
        launch.pool.who = a.who;
        launch.pool.taken = coldCounts;
        launch.pool.coreGoesOn = a.goesOn;
        launch.pool.coreTurns = a.turns;
        launch.pool.coreRounds = rounds;
        launch.pool.coreWarps = a.order != nullptr ? warps : nullptr;
        launch.pool.coldLeast = a.lanes / FOREVERVALIDATOR_CORE_COLD_SHARE;
        launch.pool.coldCars = ColdCars();
        slices.NextKernelBegins(launch.blocks);
        error = LaunchSimulation(launch, true, limits, running);
        if (error == hipSuccess && limits.ticks != 0u) error = hip::carorder::LaunchLeft(a.resumeWords, a.lanes, a.taken, a.more, a.candidateCount, running);
        return error;
    }
#endif

    std::uint32_t SimulationRecordWords() const {
        // (whole pieces of 16 bytes: the core reads snapshots so)
        return ((SimulatesStunts()
                         ? SimulationResumeWords<HipSearchStuntState>()
                         : SimulationResumeWords<HipCandidatePhysicsState>()) +
                3u) & ~3u;
    }

    // Whether a condition or a Custom target reads what is not the run's
    // own: the attempt's number or the clock, or values changed between
    // batches (UpdateConditionConstants).
    bool ProgramsReadSearch() const {
        const auto reads = [](const HipSearchConditionInstruction &use) {
            return use.opcode == HipSearchConditionOpcode::Scalar &&
                    (use.value == HipSearchConditionValue::Iterations ||
                     use.value == HipSearchConditionValue::LastImprovementTime ||
                     use.value == HipSearchConditionValue::LastRestartTime ||
                     use.value == HipSearchConditionValue::CurrentTime);
        };
        if (configuration.condition &&
            (configuration.orderedAdmission ||
             std::any_of(configuration.condition->instructions.begin(),
                         configuration.condition->instructions.end(), reads))) {
            return true;
        }
        return configuration.evaluator.kind ==
                        HipSearchEvaluatorKind::Scripted &&
                std::any_of(
                        std::begin(configuration.evaluator.scriptedInstructions),
                        std::end(configuration.evaluator.scriptedInstructions),
                        reads);
    }

    // The last tick a candidate may begin at from the baseline's snapshots
    // (0: only at the branch). Up to the first tick judged, no program has
    // read anything of the attempt.
    std::uint32_t LastStartTick() const {
        if (timelineTickCount < 2u) {
            return 0u;
        }
        if (!ProgramsReadSearch()) return timelineTickCount - 1u;
        if (configuration.evaluator.conditionWindowCount != 0u) return 0u;
        return static_cast<std::uint32_t>(std::min<std::int64_t>(
                timelineTickCount - 1u,
                (configuration.evaluationStartTimeMs -
                 configuration.branchTimeMs) /
                                configuration.tickDurationMs -
                        1));
    }

    BaselineSnapshots Snapshots() const {
        BaselineSnapshots snapshots;
        snapshots.words = snapshotWords.Get();
        snapshots.recordWords = SimulationRecordWords();
        snapshots.interval = std::max(1u, snapshotInterval);
        // (one: all begin at the branch)
        snapshots.count = std::max(1u, snapshotCount);
        snapshots.lastTick = lastStartTick;
        snapshots.startTicks = startTicks.Get();
        snapshots.order = laneOrder.Get();
        snapshots.scripts = snapshotScripts.Get();
        snapshots.scriptWords = SnapshotScriptWords();
        snapshots.histories = snapshotHistories.Get();
        return snapshots;
    }
    // Of a candidate's scripts what lasts (HipRaceScriptPlaces).
    std::uint32_t SnapshotScriptWords() const { return Scripted() ? HipRaceScriptPlaces::Memory + scriptMemoryWords : 0u; }

    // The candidates that drive: of those that are alike only one.
    const bool *DrivingCandidates() const {
        return sharesResults ? drivingCandidates.Get() : activeCandidates.Get();
    }

    // Finds the candidates that drive the same, and the tick from which each
    // does not drive as the baseline.
    void JoinAlike(std::uint32_t candidateCount) {
        AlikeCandidates alike;
        alike.baselineInputs = baselineInputs.Get();
        alike.baselineInputCount = static_cast<std::uint32_t>(configuration.baselineInputs.size());
        alike.candidateEvents = candidateEvents.Get();
        alike.eventCapacity = static_cast<std::uint32_t>(configuration.maximumEventCount);
        alike.candidateInputValues = candidateInputValues.Get();
        alike.compactInputOffsets = compactInputOffsets.Get();
        alike.compactRandomSteeringPipeline = compactRandomSteeringPipeline;
        alike.compactEditPipeline = compactEditPipeline;
        alike.sparseMutationPipeline = sparseMutationPipeline;
        alike.sameInputs = Scripted() || SimulatesStunts();
        alike.candidateEdits = CandidateEdits(candidateCount);
        alike.sparseCandidateEvents = SparseCandidateEvents(candidateCount);
        alike.eventCounts = eventCounts.Get();
        alike.candidateCount = candidateCount;
        alike.boundaryControls = mutableBoundaryControls.Get();
        alike.mutableFromTimeMs = mutableFromTimeMs;
        alike.tickDurationMs = configuration.tickDurationMs;
        alike.tickCount = timelineTickCount;
        alike.activeCandidates = activeCandidates.Get();
        alike.startTicks = startTicks.Get();
        const std::uint32_t places = AlikeCandidates::Places(candidateCount);
        alike.keys = reinterpret_cast<std::uint64_t *>(alikeWords.Get());
        alike.drivers = alikeWords.Get() + 2u * static_cast<std::size_t>(candidateCount);
        alike.table = alike.drivers + candidateCount;
        alike.tableMask = places - 1u;
        alike.driving = drivingCandidates.Get();
        ForInputs(candidateCount, [&](std::uint32_t first, std::uint32_t blocks) { ReadCandidateControlsKernel<<<blocks, GenerationBlockSize>>>(alike, first); });
        // (a program that reads the attempt's number tells them apart)
        sharesResults = !ProgramsReadSearch();
        if (!sharesResults) return;
        hipMemsetAsync(alike.table, 0xff, places * sizeof(std::uint32_t));
        ForInputs(candidateCount, [&](std::uint32_t first, std::uint32_t blocks) { JoinAlikeCandidatesKernel<<<blocks, GenerationBlockSize>>>(alike, first); });
        SettleAlikeCandidatesKernel<<<(candidateCount - 1u) / GenerationBlockSize + 1u, GenerationBlockSize>>>(alike, 0u);
        if (SharesBeginnings(candidateCount) && !alike.sameInputs && TemporalWords() == 0u) ShareBeginnings(alike);
    }
    // Whether candidates begin with the records of others in such a batch:
    // where there are more of them than the GPU drives at once. (One waits
    // for the other; a small batch takes as long as its longest attempt.)
    bool SharesBeginnings(std::size_t candidates) const {
#if FOREVERVALIDATOR_SEARCH_CORE
        static const int wanted = [] {   // (for measurements and tests. 2: always)
            const char *const said = std::getenv("FOREVERVALIDATOR_SEARCH_SHARES_BEGINNINGS");
            return said != nullptr ? std::atoi(said) : FOREVERVALIDATOR_SEARCH_SHARES_BEGINNINGS;
        }();
        return FOREVERVALIDATOR_SEARCH_SHARES_BEGINNINGS != 0 && usesCore && wanted != 0 && candidates <= std::size_t{1u} << SharedBeginnings::SlotBits &&
                timelineTickCount < 1u << SharedBeginnings::TickBits && (wanted == 2 || candidates >= 2u * std::size_t{CoreBlocks(UINT32_MAX)} * CoreBlockSize);
#else
        static_cast<void>(candidates);
        return false;
#endif
    }
    static std::size_t AlikeWords(std::size_t candidates) {
        return AlikeCandidates::Words(candidates) + (FOREVERVALIDATOR_SEARCH_CORE != 0 && FOREVERVALIDATOR_SEARCH_SHARES_BEGINNINGS != 0 ? SharedBeginnings::Words(candidates) : 0u);
    }
    void ShareBeginnings(const AlikeCandidates &alike) {
#if FOREVERVALIDATOR_SEARCH_CORE
        static_assert(ResumeLater == hip::carorder::LaterWord && DrivesAlone == SharedBeginnings::Alone && ForkSlotBits == SharedBeginnings::SlotBits && ForkTickBits == SharedBeginnings::TickBits);
#endif
        SharedBeginnings shared;
        shared.alike = alike;
        shared.Place(alikeWords.Get() + AlikeCandidates::Words(alike.candidateCount));
        const std::uint32_t blocks = (alike.candidateCount - 1u) / GenerationBlockSize + 1u, places = alike.tableMask + 1u;
        ReadBeginningsKernel<<<blocks, GenerationBlockSize>>>(shared);
        for (std::uint32_t level = SharedBeginnings::Levels; level-- != 0u;) {
            hipMemsetAsync(alike.table, 0xff, places * sizeof(std::uint32_t));
            hipMemsetAsync(shared.latest, 0, places * sizeof(std::uint64_t));
            MeetInBeginningsKernel<<<blocks, GenerationBlockSize>>>(shared, level);
            LeaveBeginningsKernel<<<blocks, GenerationBlockSize>>>(shared, level);
        }
        const std::uint32_t count = SharedBeginnings::Sorted(alike.candidateCount), half = SharedBeginnings::SortBlock / 2u;
        hipMemsetAsync(shared.forks, 0xff, count * sizeof(std::uint64_t));
        hipMemsetAsync(shared.alone, 0xff, (alike.candidateCount + SharedBeginnings::FreeLanesWords(alike.candidateCount)) * sizeof(std::uint32_t));
        hipMemsetAsync(shared.freeLanes, 0, 2u * sizeof(std::uint32_t));
        hipMemsetAsync(shared.counts, 0, 2u * sizeof(std::uint32_t));
        ProveBeginningsKernel<<<blocks, GenerationBlockSize>>>(shared);
        SortForksWithinKernel<<<count / SharedBeginnings::SortBlock, half>>>(shared.forks, 1u, SharedBeginnings::SortBlockBits);
        for (std::uint32_t run = SharedBeginnings::SortBlockBits + 1u; count >> run != 0u; ++run) {
            for (std::uint32_t step = run; step-- > SharedBeginnings::SortBlockBits;) SortForksApartKernel<<<count / SharedBeginnings::SortBlock, half>>>(shared.forks, count, run, step);
            SortForksWithinKernel<<<count / SharedBeginnings::SortBlock, half>>>(shared.forks, run, run);
        }
        PlaceForksKernel<<<blocks, GenerationBlockSize>>>(shared);
        beginnings = shared;
    }

    void OrderLanes(const BaselineSnapshots &snapshots,
                    std::uint32_t candidateCount) {
        StartKeys starts;
        starts.snapshots = snapshots;
        starts.steps = StartKeys::Steps(snapshots.count);
        starts.tickDurationMs = configuration.tickDurationMs;
        starts.boundaryControls = mutableBoundaryControls.Get();
        starts.baselineInputs = baselineInputs.Get();
        starts.baselineInputCount = static_cast<std::uint32_t>(
                configuration.baselineInputs.size());
        hipMemsetAsync(startCounts.Get(), 0,
                        starts.Bins() * sizeof(std::uint32_t));
        ForInputs(candidateCount, [&](std::uint32_t first, std::uint32_t blocks) {
        CountStartsKernel<<<blocks, GenerationBlockSize>>>(
                starts, DrivingCandidates(), candidateCount,
                candidateEvents.Get(),
                static_cast<std::uint32_t>(configuration.maximumEventCount),
                candidateInputValues.Get(), compactInputOffsets.Get(),
                compactRandomSteeringPipeline, compactEditPipeline,
                sparseMutationPipeline, CandidateEdits(candidateCount),
                SparseCandidateEvents(candidateCount), eventCounts.Get(),
                startKeys.Get(), startCounts.Get(), first);
        });
        SumStartsKernel<<<1u, SumBlockSize>>>(startCounts.Get(),
                                              starts.Bins());
        ForInputs(candidateCount, [&](std::uint32_t first, std::uint32_t blocks) {
        PlaceStartsKernel<<<blocks, GenerationBlockSize>>>(
                startKeys.Get(), candidateCount, startCounts.Get(),
                laneOrder.Get(), first);
        });
    }

    void ReleaseSnapshots() {
        snapshotCount = 0u;
        snapshotWords.Reset();
        snapshotHistories.Reset();
        snapshotRunning.Reset();
        snapshotScripts.Reset();
    }
    // Memory for the baseline's snapshots; false: none are kept (the
    // candidates then begin at the branch).
    bool ReserveSnapshots() {
        constexpr std::uint32_t LeastInterval = 2u;
        std::uint32_t MostSnapshots = 256u;
        snapshotCount = 0u;
        if (FOREVERVALIDATOR_SEARCH_SNAPSHOTS == 0) return false;
        // (fewer of them for scripts with much memory)
        while (MostSnapshots > 16u && std::size_t{MostSnapshots} * SnapshotScriptWords() * sizeof(std::uint32_t) > std::size_t{64u} << 20u) MostSnapshots /= 2u;
        snapshotInterval = std::max(
                LeastInterval, (lastStartTick + MostSnapshots) / MostSnapshots);
        const std::uint32_t records = lastStartTick / snapshotInterval + 1u;
        if (records < 2u) return false;
        if (snapshotRunning.Bytes() != 0u) return true;
        if (!snapshotWords.Allocate(
                    static_cast<std::size_t>(records) *
                    SimulationRecordWords()) ||
            !snapshotHistories.Allocate(static_cast<std::size_t>(records) * TemporalWords()) ||
            (Scripted() && !snapshotScripts.Allocate(static_cast<std::size_t>(records) * SnapshotScriptWords())) ||
            !snapshotRunning.Allocate(records)) {
            static_cast<void>(hipGetLastError());
            ReleaseSnapshots();
            return false;
        }
        processorRecords = 0u;
        UpdateResidentBytes();
        return true;
    }

    // The first of the snapshots from the processor (baselineStates): those
    // that hold nothing but the car's state, because no tick up to there is
    // judged, or only for the target's event, which comes later. What else a
    // record has is the candidate's own and made when it begins. The last two
    // are left to RecordSnapshots.
    void TakeBaselineStates(
            const std::function<bool(const std::vector<std::uint32_t> &,
                                     std::vector<HipCandidateState> *)> &states) {
        processorRecords = 0u;
        static const bool wanted = [] {
            const char *const said = std::getenv("FOREVERVALIDATOR_SEARCH_PROCESSOR_SNAPSHOTS");
            return said == nullptr || std::atoi(said) != 0;
        }();
        if (!wanted || !states || Scripted() || TemporalWords() != 0u ||
            configuration.evaluator.conditionWindowCount != 0u ||
            !ReserveSnapshots()) {
            return;
        }
        const std::uint32_t records = lastStartTick / snapshotInterval + 1u;
        const bool event =
                configuration.evaluator.kind == HipSearchEvaluatorKind::FinishTime ||
                configuration.evaluator.kind == HipSearchEvaluatorKind::CheckpointEvent;
        std::int64_t until = configuration.evaluationStartTimeMs;
        if (event && configuration.incumbent) {
            until = std::max(until, static_cast<std::int64_t>(configuration.incumbent->timeMs) -
                                            static_cast<std::int64_t>(configuration.tickDurationMs));
        } else if (configuration.evaluator.kind == HipSearchEvaluatorKind::FinishTime) {
            // (a search's first baseline: the states themselves say how long the race goes on, below)
            until = std::numeric_limits<std::int64_t>::max();
        }
        const auto timeAfter = [&](std::uint32_t ticks) {
            return configuration.branchTimeMs +
                    static_cast<std::int64_t>(ticks) * configuration.tickDurationMs;
        };
        std::vector<std::uint32_t> after;
        for (std::uint32_t record = 1u; record + 1u < records &&
             timeAfter(record * snapshotInterval) < until; ++record) {
            after.push_back(record * snapshotInterval);
        }
        std::vector<HipCandidateState> found;
        if (after.size() < 2u || !states(after, &found)) return;
        std::size_t count = 0u;
        while (count < std::min(found.size(), after.size()) &&
               !found[count].race.progress.raceCompleted &&
               !found[count].race.progress.raceGivenUp) {
            ++count;
        }
        if (count == 0u) return;
        const std::size_t recordWords = SimulationRecordWords();
        std::vector<std::uint32_t> words(count * recordWords, 0u);
        for (std::size_t index = 0u; index < count; ++index) {
            std::uint32_t *const record = words.data() + index * recordWords;
            std::uint32_t at = 1u;   // (TransferSimulationLoop's order)
            const auto put = [&](const auto &value) {
                std::memcpy(record + at, &value, sizeof(value));
                at += ResumeWords<std::decay_t<decltype(value)>>();
            };
            put(after[index]);
            put(static_cast<const HipCandidatePhysicsState &>(found[index]));
            at += ResumeWords<CandidateInputCursor>() + ResumeWords<HipSearchInputEvent>() +
                    ResumeWords<DeviceControlState>();
            put(DeviceSample{});
            put(experimental::VelocityHold{});
            const std::int64_t judged =
                    (timeAfter(after[index]) - configuration.evaluationStartTimeMs) /
                            configuration.tickDurationMs + 1;
            put(timeAfter(after[index]) < configuration.evaluationStartTimeMs
                        ? 0u : static_cast<std::uint32_t>(
                                       std::min<std::int64_t>(judged, after[index])));
            put((configuration.evaluator.conditionWindowsMetBefore & 0xffffu) << 8u);
            if (SimulatesStunts()) {
                put(found[index].stunts);
                put(found[index].stuntEvents.count);
            }
        }
        if (hipMemcpy(snapshotWords.Get() + recordWords, words.data(),
                       words.size() * sizeof(words[0]),
                       hipMemcpyHostToDevice) != hipSuccess) {
            static_cast<void>(hipGetLastError());
            return;
        }
        processorRecords = static_cast<std::uint32_t>(count);
    }

    // Runs the baseline in slices of the snapshots' interval that each leave
    // their record in the snapshots' memory, up to the last that is wanted.
    // The run's record is then the first place's, which no candidate reads.
    hipError_t RecordSnapshots(SimulationLaunch launch) {
        const std::size_t recordWords = SimulationRecordWords();
        const std::uint32_t records =
                lastStartTick / snapshotInterval + 1u;
        SliceLimits limits;
        limits.ticks = snapshotInterval;
        hipError_t error = hipMemsetAsync(
                snapshotRunning.Get(), 0, snapshotRunning.Bytes());
        const std::uint32_t first = processorRecords + 1u;
        if (first != 1u && error == hipSuccess) {
            // The run goes on from the last one that the processor made, as
            // a candidate that begins there.
            error = hipMemsetAsync(snapshotRunning.Get() + 1u, 1,
                                    processorRecords * sizeof(std::uint32_t));
            if (error == hipSuccess) error = hipMemsetAsync(startTicks.Get(), 0x7f, sizeof(std::uint32_t));
            if (error == hipSuccess) error = hipMemsetAsync(laneOrder.Get(), 0, sizeof(std::uint32_t));
            launch.snapshots = Snapshots();
            launch.snapshots.count = first;
        }
        for (std::uint32_t record = first;
             record <= records && error == hipSuccess; ++record) {
            launch.resumeWords =
                    snapshotWords.Get() + (record % records) * recordWords;
            if (record != first) {
                error = hipMemcpyAsync(
                        launch.resumeWords,
                        snapshotWords.Get() + (record - 1u) * recordWords,
                        recordWords * sizeof(std::uint32_t),
                        hipMemcpyDeviceToDevice);
            }
            if (error == hipSuccess && record != records) {
                error = LaunchSimulation(launch, record != first, limits,
                                         snapshotRunning.Get() + record);
                if (Scripted() && error == hipSuccess) {
                    // (the baseline is the launch's only candidate)
                    error = hipMemcpyAsync(
                            snapshotScripts.Get() + record * std::size_t{SnapshotScriptWords()},
                            scriptWords.Get(),
                            SnapshotScriptWords() * sizeof(std::uint32_t),
                            hipMemcpyDeviceToDevice);
                }
                if (error == hipSuccess && TemporalWords() != 0u) {   // (the baseline has the first place)
                    error = hipMemcpyAsync(
                            snapshotHistories.Get() + static_cast<std::size_t>(record) * TemporalWords(),
                            temporalHistories.Get(), TemporalWords() * sizeof(std::uint64_t),
                            hipMemcpyDeviceToDevice);
                }
            }
            launch.snapshots = BaselineSnapshots{};
        }
        return error;
    }

    // The snapshots of a baseline that was not run by this session (it began
    // with a known best), recorded in front of a mutation batch. Nothing of
    // the batch or the global best is touched: slot 0 holds no best to beat
    // meanwhile, and is seeded for the batch afterwards.
    template <typename CancelRequested>
    hipError_t RecordBaselineFirst(double currentTimeSeconds,
                                    CancelRequested &&cancelRequested) {
        Event recorded;
        if (!recorded.Valid()) return hipErrorOutOfMemory;
        hipError_t error = hipMemsetAsync(
                candidateBestSamples.Get(), 0, sizeof(DeviceSample));
        if (error != hipSuccess) return error;
        GenerateCandidates(0u, 1u, true);
        SimulationLaunch launch{
                0u, 1u, true, currentTimeSeconds, 1u,
                snapshotWords.Get(), CandidatePool{}, BaselineSnapshots{}};
        launch.pool.resumeStride = 1u;
        error = RecordSnapshots(launch);
        if (error != hipSuccess) return error;
        hipEventRecord(recorded.Get());
        while ((error = hipEventQuery(recorded.Get())) ==
               hipErrorNotReady) {
            cancelRequested();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (error != hipSuccess) return error;
        if (cancelRequested()) {
            snapshotsTried = false;
            return hipSuccess;
        }
        return CountSnapshots();
    }

    // The snapshots a finished baseline run left.
    hipError_t CountSnapshots() {
        std::vector<std::uint32_t> running(
                lastStartTick / snapshotInterval + 1u);
        const hipError_t error = hipMemcpy(
                running.data(), snapshotRunning.Get(),
                snapshotRunning.Bytes(), hipMemcpyDeviceToHost);
        if (error != hipSuccess) return error;
        snapshotCount = 1u;
        while (snapshotCount < running.size() &&
               running[snapshotCount] != 0u) {
            ++snapshotCount;
        }
        return hipSuccess;
    }

    // Whether batches may be run ahead: launches are short, and nothing that
    // an attempt reads changes between two batches.
    bool RunsAhead() const {
        return SearchAhead::Most() != 0u && Sliced() && FOREVERVALIDATOR_SEARCH_POOL != 0 && baselineEvaluated && !configuration.orderedAdmission && !ProgramsReadSearch();
    }

    HipSearchBatchExecution RunBatch(
            std::uint64_t firstCandidateId, std::uint32_t candidateCount,
            const std::function<bool()> &cancellationRequested) {
        if ((batchBuffersLost || coreLater != nullptr) && !Mend(cancellationRequested)) {
            HipSearchBatchExecution result;
            result.status = HipSearchStatus::CapacityExceeded;
            result.firstCandidateId = firstCandidateId;
            result.candidateCount = candidateCount;
            result.diagnostic = "HIP search device allocation failed: the batch's buffers have no room any more";
            return result;
        }
        if (candidateCount == 0u || candidateCount > askedBatchSize || !RunsAhead()) {
            ahead.Drop();
            return ExecuteFilled(firstCandidateId, candidateCount, false, cancellationRequested, candidateCount);
        }
        if (ahead.Holds(firstCandidateId, candidateCount)) {
            const std::uint32_t from = static_cast<std::uint32_t>(firstCandidateId - ahead.first);
            const auto facts = ahead.facts.begin() + from;
            if (std::none_of(facts, facts + candidateCount, [](std::uint32_t fact) { return (fact & SlotFailed) != 0u; })) {
                HipSearchBatchExecution result = Execute(firstCandidateId, candidateCount, false, cancellationRequested, ahead.slots, from, false);
                if (result.status == HipSearchStatus::Success) ahead.Called(firstCandidateId, candidateCount);
                else ahead.Drop();
                if (result.status != HipSearchStatus::AheadFailed) return result;
                // (cancelled: answered as if nothing had been run ahead)
                return ExecuteFilled(firstCandidateId, candidateCount, false, cancellationRequested, candidateCount);
            }
        }
        ahead.Drop();
        const std::uint32_t slots = ReserveAhead(candidateCount, ahead.Slots(firstCandidateId, candidateCount, configuration.candidatesPerBaseline));
        ahead.Called(firstCandidateId, candidateCount);
        HipSearchBatchExecution result = ExecuteFilled(firstCandidateId, candidateCount, false, cancellationRequested, slots);
        if (slots > candidateCount && result.status == HipSearchStatus::AheadFailed) {
            // (an attempt of the batch itself failed: as if none had been run ahead)
            ahead.Drop();
            return ExecuteFilled(firstCandidateId, candidateCount, false, cancellationRequested, candidateCount);
        }
        if (result.status == HipSearchStatus::Success) ahead.Ran(candidateCount, slots, result.kernelMilliseconds);
        else ahead.Drop();
        return result;
    }

    // A batch, run again while it needed around-walls corners not filled
    // yet, from the global best it started with: its answers are those of
    // tables filled in full.
    HipSearchBatchExecution ExecuteFilled(
            std::uint64_t firstCandidateId,
            std::uint32_t candidateCount,
            bool baseline,
            const std::function<bool()> &cancellationRequested,
            std::uint32_t slotCount) {
        const bool tables = !configuration.aroundWallsTables.empty();
        std::uint32_t reruns = 0u;
        for (bool rerun = false;; rerun = true, ++reruns) {
            const hipError_t backup =
                    tables || Scripted() ? CopyGlobalBest(rerun) : hipSuccess;
            if (backup != hipSuccess) {
                HipSearchBatchExecution result;
                result.status = HipSearchStatus::DeviceFailure;
                result.firstCandidateId = firstCandidateId;
                result.candidateCount = candidateCount;
                result.diagnostic = HipFailure("saving the HIP global best", backup);
                return result;
            }
            HipSearchBatchExecution result = Execute(
                    firstCandidateId, candidateCount, baseline, cancellationRequested, slotCount, 0u, true);
            result.aroundWallsReruns = reruns;
#if FOREVERVALIDATOR_SEARCH_CORE
            if (std::exchange(coreStuck, false)) {   // (nothing of it has been looked at yet: the best is the one of before)
                hipDeviceSynchronize();
#if FOREVERVALIDATOR_CORE_MAP
                coreMap.Give(true);
#endif
                ReleaseSnapshots();
                snapshotsTried = false;
                if (LeaveCore()) { UpdateResidentBytes(); continue; }
                result.status = HipSearchStatus::CapacityExceeded;
                result.diagnostic = "HIP search device allocation failed: the search without its core needs more memory";
                return result;
            }
#endif
            if (result.status == HipSearchStatus::ScriptMemoryExceeded) {
                scriptMemoryWords = std::min(
                        scriptMemoryWords * 2u,
                        configuration.scripts->memoryWords);
                scriptStackWords = std::min(
                        scriptStackWords * 4u,
                        configuration.scripts->stackWords);
                // (they have the smaller memory; the next ones are made with the batch)
                ReleaseSnapshots();
                snapshotsTried = false;
                if (!scriptWords.Allocate(
                            ScriptWords(configuration.maximumBatchSize))) {
                    if (slotCount > candidateCount) {
                        // (room for the batch's own, perhaps)
                        ahead.mostSlots = askedBatchSize;
                        if (ResizeBatchCapacity(askedBatchSize, nullptr)) {
                            if (CopyGlobalBest(true) == hipSuccess) result.status = HipSearchStatus::AheadFailed;
                            return result;
                        }
                    }
                    result.status = HipSearchStatus::CapacityExceeded;
                    result.diagnostic =
                            "HIP search device allocation failed: the "
                            "map's scripts need more memory";
                    return result;
                }
                UpdateResidentBytes();
                continue;
            }
            if (result.status != HipSearchStatus::Success || !tables) {
                return result;
            }
            std::string diagnostic;
            std::uint64_t filled = 0u;
            try {
                filled = FillMissedAroundWallsCorners(&diagnostic);
            } catch (...) {
                // (the callers are noexcept. Not worded as the card's
                // memory: a smaller batch would not help, and this one's
                // best is not to be kept)
                diagnostic = "filling the around-walls corners failed on the host";
            }
            if (!diagnostic.empty()) {
                result.status = HipSearchStatus::DeviceFailure;
                result.diagnostic = diagnostic;
                return result;
            }
            if (filled == 0u) return result;
            ahead.Drop();
            if (baseline) baselineEvaluated = false;
            if (snapshotsFromThisBatch) {
                // (recorded with corners missing)
                snapshotCount = 0u;
                snapshotsTried = false;
            }
        }
    }

    HipSearchBatchExecution Execute(
            std::uint64_t firstCandidateId,
            std::uint32_t candidateCount,
            bool baseline,
            const std::function<bool()> &cancellationRequested,
            // The attempts that run, or ran: the batch's own from
            // firstSlot on. Not fresh: they ran with an earlier batch.
            std::uint32_t slotCount,
            std::uint32_t firstSlot,
            bool fresh) noexcept {
        HipSearchBatchExecution result;
        result.firstCandidateId = firstCandidateId;
        result.candidateCount = candidateCount;
        if (!conditionHealthy) {
            result.status = HipSearchStatus::DeviceFailure;
            result.diagnostic = "HIP condition table is unavailable after a failed upload";
            return result;
        }
        result.residentDeviceBytes = AskedBytes();
        const std::size_t aliasedEditBytes =
                editStorageAliasesTemporary
                ? std::min(
                          editStorageBytes,
                          temporaryEvents.Bytes())
                : 0u;
        result.candidateInputDeviceBytes =
                candidateInputValues.Bytes() +
                (sparseMutationPipeline
                         ? sparseReferences.Bytes() +
                                   sparseEdits.Bytes()
                         : compactEditPipeline
                         ? editStorageBytes
                         : candidateEvents.Bytes());
        result.mutationScratchDeviceBytes =
                randomStateWords.Bytes() +
                (compactEditPipeline
                         ? candidateEvents.Bytes() : 0u) +
                temporaryEvents.Bytes() -
                aliasedEditBytes +
                passBaselineEvents.Bytes() +
                eligibleIndices.Bytes() +
                sharedEligibleIndices.Bytes() +
                sparseSnapshotReferences.Bytes() +
                sparseScratchEdits.Bytes();
        result.mutationDeviceBytes =
                baselineInputs.Bytes() +
                modifiers.Bytes() +
                smoothWeights.Bytes() +
                compactInputIndices.Bytes() +
                compactInputOffsets.Bytes() +
                result.candidateInputDeviceBytes +
                result.mutationScratchDeviceBytes +
                eventCounts.Bytes() +
                mutationCounts.Bytes() +
                statuses.Bytes() +
                activeCandidates.Bytes();
        result.winnerSelectionDeviceBytes = winnerSelectionBytes;
        if ((!baseline && !baselineEvaluated) ||
            candidateCount == 0u ||
            candidateCount > askedBatchSize) {
            result.status = HipSearchStatus::InvalidArgument;
            result.diagnostic = !baselineEvaluated && !baseline
                    ? "HIP baseline must be evaluated before mutation batches"
                    : "invalid HIP search batch size";
            return result;
        }
        bool cancelled = false;
        if (cancellationRequested) {
            try {
                cancelled = cancellationRequested();
            } catch (...) {
                cancelled = true;
            }
        }
        *cancellation.Host() = cancelled ? 1u : 0u;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        hipError_t error = hipSuccess;
        const double currentTimeSeconds =
                std::chrono::duration<double>(
                        std::chrono::system_clock::now().time_since_epoch())
                        .count();
        const bool recording = baseline && ReserveSnapshots();
        // (asked while waiting for the GPU; the kernels read the flag)
        const auto cancelRequested = [&]() {
            if (!cancelled && cancellationRequested) {
                try {
                    cancelled = cancellationRequested();
                } catch (...) {
                    cancelled = true;
                }
                if (cancelled) {
                    *cancellation.Host() = 1u;
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                }
            }
            return cancelled;
        };
        snapshotsFromThisBatch = false;
        constexpr std::uint32_t LeastRecordingBatch =
                FOREVERVALIDATOR_SEARCH_LATE_SNAPSHOTS;
        if (baseline) {
            snapshotsTried = true;
        } else if (LeastRecordingBatch != 0u && fresh &&
                   !snapshotsTried && !cancelled &&
                   slotCount >= LeastRecordingBatch) {
            snapshotsTried = true;
            if (ReserveSnapshots()) {
                snapshotsFromThisBatch = true;
                error = RecordBaselineFirst(currentTimeSeconds, cancelRequested);
                if (error != hipSuccess) {
                    snapshotCount = 0u;
                    result.status = HipSearchStatus::DeviceFailure;
                    result.diagnostic = HipFailure(
                            "recording the HIP baseline", error);
                    return result;
                }
            }
        }
        result.residentDeviceBytes = AskedBytes();
        result.bytesPerCandidate = bytesPerCandidate;
        result.bytesPerLane = LaneBytes(collisionShapeCount);
        const std::uint64_t held = BatchBytes(configuration.maximumBatchSize), fixed = residentBytes > held ? residentBytes - held : 0u;
        for (std::size_t k = 0u; k < result.sessionBytes.size(); ++k) result.sessionBytes[k] = fixed + BatchBytes(1u << k);
#if FOREVERVALIDATOR_SEARCH_CORE && FOREVERVALIDATOR_CORE_MAP
        if (coreMap.Get() != nullptr) result.releasableBytes = coreMap.Get()->Bytes();
#endif
        result.lanes = ScratchLanes(askedBatchSize);
        result.mostLanes = ScratchLanes(UINT32_MAX);

        const SimulationKernelMetrics *simulationMetrics =
                &simulationKernelMetrics;
        result.evaluationCurrentTimeSeconds = currentTimeSeconds;
        SlicedLaunch simulationSlices;
        simulationSlices.mostStalls = 4u * timelineTickCount + 1000u;
        // The batch's answer where nothing in it improves on the best, from
        // the slots' facts alone: nothing runs for it.
        const auto unchanged = [&]() {
            if (!knownBest || firstSlot + candidateCount > ahead.facts.size()) return false;
            std::uint32_t evaluated = 0u, seen = 0u;
            std::uint64_t mutations = 0u;
            for (std::uint32_t slot = firstSlot; slot < firstSlot + candidateCount; ++slot) {
                const std::uint32_t fact = ahead.facts[slot];
                seen |= fact;
                evaluated += (fact & SlotActive) != 0u ? 1u : 0u;
                mutations += fact >> SlotBits;
            }
            if ((seen & (SlotImproves | SlotFailed)) != 0u) return false;
            result.status = HipSearchStatus::Success;
            result.admittedCandidateCount = candidateCount;
            result.evaluatedCandidateCount = evaluated;
            result.evaluatorCalls = static_cast<std::uint64_t>(evaluated) * evaluationTickCount;
            result.totalMutationCount = mutations;
            result.best = *knownBest;
            result.simulationThreadsPerBlock = SimulationBlockSize;
            result.simulationRegistersPerThread = simulationMetrics->registersPerThread;
            result.simulationLocalBytesPerThread = simulationMetrics->localBytesPerThread;
            result.simulationActiveBlocksPerMultiprocessor = simulationMetrics->activeBlocksPerMultiprocessor;
            result.simulationTheoreticalOccupancy = simulationMetrics->theoreticalOccupancy;
            return true;
        };
        if (!fresh && cancelled) {
            result.status = HipSearchStatus::AheadFailed;
            return result;
        }
        if (!fresh && unchanged()) return result;
        Event started;
        Event winnerInitialized;
        Event mutationsGenerated;
        Event simulationFinished;
        Event finishRefined;
        Event winnerReduced;
        Event winnerStateCaptured;
        Event finished;
        if (!started.Valid() || !winnerInitialized.Valid() ||
            !mutationsGenerated.Valid() ||
            !simulationFinished.Valid() ||
            !finishRefined.Valid() ||
            !winnerReduced.Valid() ||
            !winnerStateCaptured.Valid() || !finished.Valid()) {
            result.status = HipSearchStatus::DeviceFailure;
            result.diagnostic = "HIP search event creation failed";
            return result;
        }
        hipEventRecord(started.Get());
        SeedCandidateBestSamplesKernel<<<1u, 1u>>>(
                candidateBestSamples.Get() + firstSlot, globalBestSample.Get());
        hipEventRecord(winnerInitialized.Get());
        if (fresh) {
        GenerateCandidates(firstCandidateId, slotCount, baseline);
        BaselineSnapshots snapshots;
        sharesResults = false;
        beginnings.reset();
        if (!baseline && FOREVERVALIDATOR_SEARCH_JOINS_ALIKE != 0) JoinAlike(slotCount);
        if (!baseline &&
            (snapshotCount > 1u ||
             FOREVERVALIDATOR_SEARCH_ORDERS_BY_STEERING != 0)) {
            snapshots = Snapshots();
            OrderLanes(snapshots, slotCount);
        }
        hipEventRecord(mutationsGenerated.Get());
        const std::uint32_t simulationBlocks =
                (slotCount - 1u) / SimulationBlockSize + 1u;
        const bool pooled = !baseline && FOREVERVALIDATOR_SEARCH_POOL != 0;
        SimulationLaunch simulation{
                firstCandidateId, slotCount, baseline, currentTimeSeconds,
                pooled ? std::min(simulationBlocks, scratchLanes / SimulationBlockSize)
                       : simulationBlocks,
                simulationResume.Get(), CandidatePool{}, snapshots};
        simulation.pool.resumeStride = scratchLanes;
#if FOREVERVALIDATOR_SEARCH_CORE
        const bool nearMovers = usesCore && pooled && MoversLeave();
        if (nearMovers) moverWay.Begin(slotCount);
        // (a batch of the present kernel's own, as if there were no core: it has every block of the GPU, and its cars in groups)
        const bool presentAlone = nearMovers && moverWay.way == MoverWay::Present && MoverWay::Said() == 0u;
        const bool byCore = usesCore && !presentAlone;
        if (byCore) simulation.pool.resumeStride = 1u;
#else
        constexpr bool byCore = false, presentAlone = false;
#endif
        error = hipMemsetAsync(poolTaken.Get(), 0, poolTaken.Bytes());
        if (error == hipSuccess && finishBests.Bytes() != 0u) error = hipMemsetAsync(finishBests.Get(), 0xff, finishBests.Bytes());   // (none yet)
        if (pooled) {
            simulation.pool.taken = poolTaken.Get();
            simulation.pool.blocks = simulationBlocks;
        }
        if (recording && error == hipSuccess) {
            simulation.pool.resumeStride = 1u;
            error = RecordSnapshots(simulation);
            simulation.resumeWords = snapshotWords.Get();
        }
        if (error != hipSuccess) {
            result.status = HipSearchStatus::DeviceFailure;
            result.diagnostic =
                    HipFailure("preparing the HIP simulation", error);
            return result;
        }
        std::uint32_t slices = 0u;
        const auto launchSimulation = [&](bool resumed,
                                          const SliceLimits &limits,
                                          std::uint32_t *running) {
            if (pooled) {
#if FOREVERVALIDATOR_SEARCH_CORE
                if (byCore) return LaunchCore(simulation, resumed, limits, running, simulationSlices);
#endif
                GroupLanes(simulation, slices++);
            }
            simulationSlices.Names("the search's kernel", simulation.blocks);
            return LaunchSimulation(simulation, resumed || recording, limits,
                                    running);
        };
        double simulationMostScale = 4.0;
#if FOREVERVALIDATOR_SEARCH_CORE
        // (all of the core's blocks run at once; one that ends early had nothing left to do)
        if (byCore && pooled) {
            simulationMostScale = 1.0;
            coreDrivenSeen = 0u;
            simulationSlices.moved = [this](std::uint32_t slot) { return CoreMoved(slot); };
            simulationSlices.otherWay = [this]() { return CoreOtherWay(); };
        }
#endif
#if FOREVERVALIDATOR_SEARCH_CORE && FOREVERVALIDATOR_CORE_MAP
        if (byCore && pooled) {
            MakeCoreMap(cancelRequested);
            if (coreWay != nullptr) {
                if (coreMap.Get() != nullptr && !coreWay->WantsTable()) { hipDeviceSynchronize(); coreMap.Give(); }   // (another session may have it, or its memory)
                simulationSlices.measured = [this](std::uint32_t slot, bool whole, double milliseconds) { CoreSliceOver(slot, whole, milliseconds); };
            }
        }
#endif
        const hipError_t simulationLaunch = Sliced()
                ? simulationSlices.Run(
                          byCore ? SimulationLimits(simulation.blocks, pooled) : Limits(simulation.blocks),
                          configuration.launchMilliseconds,
                          baseline ? baselineTimeScale : presentAlone ? presentTimeScale : simulationTimeScale, sliceRunning.Get(),
                          sliceRunningHost.Get(), launchSimulation,
                          cancelRequested, simulationMostScale)
                : launchSimulation(false, SliceLimits{}, nullptr);
        if (simulationLaunch != hipSuccess || simulationSlices.Stuck()) {
            result.status = HipSearchStatus::DeviceFailure;
            result.diagnostic = HipFailure(
                    "running HIP simulation kernel",
                    simulationLaunch != hipSuccess ? simulationLaunch : hipErrorUnknown);
            return result;
        }
        hipEventRecord(simulationFinished.Get());
        inputLaunches.Mark(0u);
#if FOREVERVALIDATOR_SEARCH_CORE
        if (nearMovers) {
            std::uint32_t whys[CoreWhys]{};
            const bool counted = presentAlone ? hipDeviceSynchronize() == hipSuccess : hipMemcpy(whys, coreCold.Get() + CoreLanes() + 5u, sizeof whys, hipMemcpyDeviceToHost) == hipSuccess;
            if (counted && Sliced() && !cancelRequested()) moverWay.End(whys[CoreNearMovers], whys[CoreDrove]);
            if (counted && std::getenv("FOREVERVALIDATOR_CORE_SAYS") != nullptr) {
                std::fprintf(stderr, "moving blocks: %u boxes at %u clocks, %u ticks near them left, %u driven, way %u; ms: stays %.1f, present %.1f, comes back %.1f\n", moverBoxes, moverRows,
                             presentAlone ? slotCount * timelineTickCount : whys[CoreNearMovers], whys[CoreDrove], static_cast<unsigned>(moverWay.way), moverWay.milliseconds[0], moverWay.milliseconds[1], moverWay.milliseconds[2]);
            }
        }
        if (byCore && pooled && std::getenv("FOREVERVALIDATOR_CORE_SAYS") != nullptr) {
            std::uint32_t whys[CoreWhys]{};
            if (hipMemcpy(whys, coreCold.Get() + CoreLanes() + 5u, sizeof whys, hipMemcpyDeviceToHost) == hipSuccess) {
                std::fprintf(stderr, "search core: %u attempts, %u ticks driven, left to the other kernel: %u for their inputs, %u no list, %u no room, %u order, %u response, %u forces, %u a trigger\n",
                             slotCount, whys[CoreDrove], whys[0], whys[1], whys[2], whys[3], whys[4], whys[5], whys[6]);
                if (whys[CoreRounds] != 0u) std::fprintf(stderr, "search core: %u rounds of a warp, in each %.2f cars that go and %.2f that are there, %u of them began ticks\n", whys[CoreRounds], whys[CoreRounds + 1u] / double(whys[CoreRounds]), whys[CoreRounds + 2u] / double(whys[CoreRounds]), whys[CoreRounds + 3u]);
                if (SlicedLaunch::Traces()) {
                    std::fprintf(stderr, "launches, ms and the attempts left:");
                    for (const auto &[milliseconds, running] : simulationSlices.Trace()) std::fprintf(stderr, " %.1f/%u", milliseconds, running);
                    std::fprintf(stderr, "\n");
                }
#if FOREVERVALIDATOR_CORE_MAP
                if (coreWay != nullptr) {
                    std::fprintf(stderr, "the way to the contacts: %s, at the last decision the table was %.2f times as fast (round by round", coreWay->Name(), coreWay->Gain());
                    for (const double one : coreWay->Trial()) std::fprintf(stderr, " %.2f", one);
                    std::fprintf(stderr, ")\n");
                }
                if (const CoreMap *const map = coreMap.Get()) {
                    const std::array<double, 4> parts = map->Parts();
                    std::fprintf(stderr, "map table: cars waited %u times for a block and %u times for the lists; %u blocks and %u empty ones, %u asked for by cars, %u entries in the wheels' lists, %u in the body's, %.1f MB (fixed %.1f, cells %.1f, wheels' lists %.1f, body's %.1f), %.1f ms to fill them (%u waits for the card, the longest filling %.1f ms), made anew %u times%s\n",
                                 whys[CoreWaited], whys[CoreRefused], map->Blocks(), map->Empty(), map->Asked(), map->Entries(), map->BodyEntries(), map->Bytes() / 1048576.0, parts[0], parts[1], parts[2], parts[3], map->Milliseconds(), map->Waits(), map->LongestFilling(), map->Renewals(), map->Exhausted() ? ", EXHAUSTED" : map->Full() ? ", FULL" : "");
                }
#endif
            }
        }
#endif
        if (configuration.evaluator.kind ==
            HipSearchEvaluatorKind::FinishTime) {
            const auto refine = SearchKernelAs<FinishRefinement>(Scripted() ? HipScriptFinishKernel(eightOrderedEllipsoids) : HipSearchFinishKernel(eightOrderedEllipsoids));
                ForFinishes(slotCount, [&](std::uint32_t first, std::uint32_t end, const SliceLimits &limits, bool resumed) {
                hipMemsetAsync(poolTaken.Get(), 0, poolTaken.Bytes());
                refine<<<(scratchLanes - 1u) / SimulationBlockSize + 1u,
                         SimulationBlockSize>>>(
                        configuration.deviceScene,
                        configuration.deviceStaticConfiguration,
                        branchState.Get(),
                        mutableBoundaryControls.Get(),
                        baselineTicks.Get(),
                        timelineTickCount,
                        configuration.tickDurationMs,
                        configuration.prestartDurationMs,
                        configuration.branchTimeMs,
                        mutableFromTimeMs,
                        configuration.evaluationStartTimeMs,
                        static_cast<std::uint32_t>(
                                configuration.maximumEventCount),
                        candidateBestSamples.Get(),
                        finishRefinements.Get(),
                        finishCheckpointStates.Get(),
                        finishCheckpointTicks.Get(),
                        finishBests.Get(),
                        baselineInputs.Get(),
                        static_cast<std::uint32_t>(
                                configuration.baselineInputs.size()),
                        candidateEvents.Get(),
                        candidateInputValues.Get(),
                        compactInputOffsets.Get(),
                        compactInputCount,
                        compactRandomSteeringPipeline,
                        compactEditPipeline,
                        sparseMutationPipeline,
                        CandidateEdits(slotCount),
                        SparseCandidateEvents(slotCount),
                        eventCounts.Get(),
                        statuses.Get(),
                        baseline ? activeCandidates.Get() : DrivingCandidates(),
                        collisionScratch.Get(),
                        shapeCollisionScratch.Get(),
                        shapeWorldScratch.Get(),
                        movingBoundsScratch.Get(),
                        surfaceHitScratch.Get(),
                        meshRangeScratch.Get(),
                        meshCellScratch.Get(),
                        responseOrderScratch.Get(),
                        scratchLanes,
                        collisionShapeCount,
                        cancellation.Get(),
                        slotCount,
                        first,
                        end,
                        poolTaken.Get(),
                        limits,
                        resumed,
                        finishesLeft.Get(),
                        ScriptLaunch());
                });
        }
        if (sharesResults) {
            ShareCandidateResultsKernel<<<(slotCount - 1u) / GenerationBlockSize + 1u, GenerationBlockSize>>>(
                    alikeWords.Get() + 2u * static_cast<std::size_t>(slotCount), eventCounts.Get(), slotCount, firstCandidateId, evaluationTickCount,
                    candidateBestSamples.Get(), statuses.Get(),
                    configuration.evaluator.kind == HipSearchEvaluatorKind::FinishTime ? finishRefinements.Get() : nullptr,
                    MoreRowWords() != 0u ? temporalHistories.Get() + (TemporalWords() - MoreRowWords()) : nullptr, MoreRowWords(), TemporalStride());
        }
#if defined(CORE_SAYS_SAMPLES)
        if (std::getenv("FOREVERVALIDATOR_CORE_SAMPLES")) for (std::uint32_t i = 0u; i <= slotCount; ++i) {
            const DeviceSample &x = candidateBestSamples.Get()[i];
            std::fprintf(stderr, "S %u %d %.17g %.17g %u %llu\n", i, int(x.valid), x.score, x.timeMs, x.evaluationTick, (unsigned long long)x.logicalOrder);
        }
#endif
        } else {
            hipEventRecord(mutationsGenerated.Get());
            hipEventRecord(simulationFinished.Get());
        }
        hipEventRecord(finishRefined.Get());
        if (fresh && slotCount > candidateCount) {
            // What was run ahead: its facts first, and the batch's best only
            // if there is one to look for.
            TellSearchSlotsKernel<<<(slotCount - 1u) / GenerationBlockSize + 1u, GenerationBlockSize>>>(
                    candidateBestSamples.Get(), mutationCounts.Get(), statuses.Get(), activeCandidates.Get(), slotCount,
                    MaximizesScore(configuration.evaluator.kind, configuration.evaluator.optionFlags),
                    configuration.evaluator.kind == HipSearchEvaluatorKind::Scripted, MoreRows(), aheadFacts.Get());
            hipEventRecord(finished.Get());
            while ((error = hipEventQuery(finished.Get())) == hipErrorNotReady) {
                cancelRequested();
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            ahead.facts.resize(slotCount);
            if (error == hipSuccess) error = hipMemcpy(ahead.facts.data(), aheadFacts.Get(), slotCount * sizeof(std::uint32_t), hipMemcpyDeviceToHost);
            if (error != hipSuccess) {
                result.status = HipSearchStatus::DeviceFailure;
                result.diagnostic = HipFailure("synchronizing HIP search batch", error);
                return result;
            }
            result.deviceToHostBytes += slotCount * sizeof(std::uint32_t);
            std::uint32_t seen = 0u, own = 0u;
            for (std::uint32_t slot = 0u; slot < slotCount; ++slot) {
                seen |= ahead.facts[slot];
                if (slot < candidateCount) own |= ahead.facts[slot];
            }
            if (!cancelled && (seen & SlotNeedsScriptMemory) != 0u) {
                result.status = HipSearchStatus::ScriptMemoryExceeded;
                return result;
            }
            if (!cancelled && (own & SlotFailed) != 0u) {
                result.status = HipSearchStatus::AheadFailed;
                return result;
            }
            if (!cancelled) {
                ahead.first = firstCandidateId;
                ahead.slots = slotCount;
                if (unchanged()) {
                    float milliseconds = 0.0f;
                    hipEventElapsedTime(&milliseconds, started.Get(), finished.Get());
                    result.kernelMilliseconds = milliseconds;
                    hipEventElapsedTime(&milliseconds, started.Get(), mutationsGenerated.Get());
                    result.mutationKernelMilliseconds = milliseconds;
                    hipEventElapsedTime(&milliseconds, mutationsGenerated.Get(), simulationFinished.Get());
                    result.simulationKernelMilliseconds = milliseconds;
                    hipEventElapsedTime(&milliseconds, simulationFinished.Get(), finishRefined.Get());
                    result.finishRefinementKernelMilliseconds = milliseconds;
                    simulationSlices.Finish();
                    MeasurePieces();
                    result.simulationLaunches = simulationSlices.Launches();
                    TellLongestLaunch(simulationSlices.Longest(), slotCount, &result);
                    return result;
                }
            }
        }
        const bool maximize = MaximizesScore(
                configuration.evaluator.kind,
                configuration.evaluator.optionFlags);
        hipMemsetAsync(batchTally.Get(), 0, sizeof(DeviceBatchTally));
        TallySearchBatchKernel
                <<<(candidateCount - 1u) / GenerationBlockSize + 1u,
                   GenerationBlockSize>>>(
                candidateBestSamples.Get() + firstSlot, mutationCounts.Get() + firstSlot,
                statuses.Get() + firstSlot, activeCandidates.Get() + firstSlot,
                candidateCount, maximize,
                configuration.evaluator.kind ==
                        HipSearchEvaluatorKind::Scripted,
                configuration.orderedAdmission && !baseline,
                MoreRows(),
                batchTally.Get());
        if (configuration.orderedAdmission && !baseline) {
            SelectOrderedWinnerKernel<<<1u, 1u>>>(
                    candidateBestSamples.Get() + firstSlot, candidateCount,
                    batchTally.Get(), reducedBest.Get());
            error = hipGetLastError();
        } else if (configuration.evaluator.kind ==
            HipSearchEvaluatorKind::Scripted) {
            SelectScriptedWinnerKernel<<<1u, DominanceChunk>>>(
                    candidateBestSamples.Get() + firstSlot, candidateCount, MoreRows(),
                    batchTally.Get(), reducedBest.Get());
            error = hipGetLastError();
        } else {
            FindChunkBestsKernel
                    <<<(candidateCount - 1u) / ChunkSize + 1u, ChunkSize>>>(
                    candidateBestSamples.Get() + firstSlot, candidateCount,
                    batchTally.Get(), maximize, chunkBests.Get());
            SelectWinnerKernel<<<1u, ChunkSize>>>(
                    candidateBestSamples.Get() + firstSlot, candidateCount,
                    chunkBests.Get(), maximize, batchTally.Get(),
                    reducedBest.Get());
            error = hipGetLastError();
        }
        if (error != hipSuccess) {
            result.status = HipSearchStatus::DeviceFailure;
            result.diagnostic =
                    HipFailure("launching HIP winner reduction", error);
            return result;
        }
        hipEventRecord(winnerReduced.Get());
        SlicedLaunch captureSlices;
        captureSlices.mostStalls = 4u * timelineTickCount + 1000u;
        if (configuration.captureBestState || !configuration.scoringReadFields.empty()) {
            const auto launchCapture = [&](bool resumed,
                                           const SliceLimits &limits,
                                           std::uint32_t *running) {
                const auto capture = SearchKernelAs<WinnerCapture>(Scripted() ? HipScriptWinnerKernel() : HipSearchWinnerKernel());
                capture<<<1u, 1u>>>(
                        configuration.deviceScene,
                        configuration.deviceStaticConfiguration,
                        branchState.Get(),
                        mutableBoundaryControls.Get(),
                        baselineTicks.Get(),
                        reducedBest.Get(),
                        configuration.evaluator.kind ==
                                        HipSearchEvaluatorKind::FinishTime
                                ? finishRefinements.Get()
                                : nullptr,
                        configuration.tickDurationMs,
                        configuration.prestartDurationMs,
                        configuration.branchTimeMs,
                        mutableFromTimeMs,
                        configuration.evaluationStartTimeMs,
                        static_cast<std::uint32_t>(
                                configuration.maximumEventCount),
                        baselineInputs.Get(),
                        static_cast<std::uint32_t>(
                                configuration.baselineInputs.size()),
                        candidateEvents.Get(),
                        candidateInputValues.Get(),
                        compactInputOffsets.Get(),
                        compactInputCount,
                        compactRandomSteeringPipeline,
                        compactEditPipeline,
                        sparseMutationPipeline,
                        CandidateEdits(slotCount),
                        SparseCandidateEvents(slotCount),
                        slotCount,
                        eventCounts.Get(),
                        statuses.Get(),
                        collisionScratch.Get(),
                        shapeCollisionScratch.Get(),
                        shapeWorldScratch.Get(),
                        movingBoundsScratch.Get(),
                        surfaceHitScratch.Get(),
                        meshRangeScratch.Get(),
                        meshCellScratch.Get(),
                        responseOrderScratch.Get(),
                        scratchLanes,
                        collisionShapeCount,
                        capturedWinnerState.Get(),
                        scoringReadFields.Get(),
                        static_cast<std::uint32_t>(configuration.scoringReadFields.size()),
                        scoringReadings.Get(),
                        resumed,
                        limits,
                        running,
                        captureResume.Get(),
                        ScriptLaunch());
                return hipGetLastError();
            };
            // (the winner's whole run, whether or not the search stops)
            error = Sliced()
                    ? captureSlices.Run(
                              Limits(1u), configuration.launchMilliseconds,
                              captureTimeScale, sliceRunning.Get(),
                              sliceRunningHost.Get(), launchCapture,
                              [] { return false; })
                    : launchCapture(false, SliceLimits{}, nullptr);
            if (error != hipSuccess) {
                result.status = HipSearchStatus::DeviceFailure;
                result.diagnostic = HipFailure(
                        "running HIP winner capture", error);
                return result;
            }
        }
        hipEventRecord(winnerStateCaptured.Get());
        FinalizeSearchBatchKernel<<<1u, 1u>>>(
                reducedBest.Get(),
                capturedWinnerState.Get(),
                candidateBestSamples.Get(),
                baselineInputs.Get(),
                static_cast<std::uint32_t>(
                        configuration.baselineInputs.size()),
                candidateEvents.Get(),
                candidateInputValues.Get(),
                compactInputOffsets.Get(),
                compactInputCount,
                compactRandomSteeringPipeline,
                compactEditPipeline,
                sparseMutationPipeline,
                CandidateEdits(slotCount),
                SparseCandidateEvents(slotCount),
                eventCounts.Get(),
                mutationCounts.Get(),
                statuses.Get() + firstSlot,
                batchTally.Get(),
                candidateCount,
                slotCount,
                static_cast<std::uint32_t>(
                        configuration.maximumEventCount),
                evaluationTickCount,
                baseline,
                configuration.orderedAdmission,
                configuration.captureBestState,
                globalBestSample.Get(),
                globalBestState.Get(),
                globalBestInputs.Get(),
                globalBestEventCount.Get(),
                globalBestMutationCount.Get(),
                summary.Get());
        error = hipGetLastError();
        if (error != hipSuccess) {
            result.status = HipSearchStatus::DeviceFailure;
            result.diagnostic =
                    HipFailure("launching HIP search kernels", error);
            return result;
        }
        hipEventRecord(finished.Get());
        while ((error = hipEventQuery(finished.Get())) ==
               hipErrorNotReady) {
            cancelRequested();
            std::this_thread::sleep_for(
                    std::chrono::milliseconds(1));
        }
        if (error != hipSuccess) {
            result.status = HipSearchStatus::DeviceFailure;
            result.diagnostic =
                    HipFailure("synchronizing HIP search batch", error);
            return result;
        }
        float milliseconds = 0.0f;
        hipEventElapsedTime(&milliseconds, started.Get(), finished.Get());
        result.kernelMilliseconds = milliseconds;
        hipEventElapsedTime(
                &milliseconds, started.Get(), winnerInitialized.Get());
        result.scoreInitializationKernelMilliseconds = milliseconds;
        hipEventElapsedTime(
                &milliseconds,
                winnerInitialized.Get(),
                mutationsGenerated.Get());
        result.mutationKernelMilliseconds = milliseconds;
        hipEventElapsedTime(
                &milliseconds,
                mutationsGenerated.Get(),
                simulationFinished.Get());
        result.simulationKernelMilliseconds = milliseconds;
        hipEventElapsedTime(
                &milliseconds,
                simulationFinished.Get(),
                finishRefined.Get());
        result.finishRefinementKernelMilliseconds = milliseconds;
        hipEventElapsedTime(
                &milliseconds,
                finishRefined.Get(),
                finished.Get());
        result.winnerKernelMilliseconds = milliseconds;
        hipEventElapsedTime(
                &milliseconds,
                finishRefined.Get(),
                winnerReduced.Get());
        result.winnerReductionKernelMilliseconds = milliseconds;
        hipEventElapsedTime(
                &milliseconds,
                winnerReduced.Get(),
                winnerStateCaptured.Get());
        result.winnerStateCaptureKernelMilliseconds = milliseconds;
        hipEventElapsedTime(
                &milliseconds,
                winnerStateCaptured.Get(),
                finished.Get());
        result.finalizationKernelMilliseconds = milliseconds;
        simulationSlices.Finish();
        captureSlices.Finish();
        if (fresh) MeasurePieces();
        result.simulationLaunches =
                Sliced() ? simulationSlices.Launches() : 1u;
        {
            LongestLaunch longest = Sliced() ? simulationSlices.Longest() : LongestLaunch{result.simulationKernelMilliseconds, "the whole simulation"};
            longest.Or(result.winnerReductionKernelMilliseconds, "finding the batch's best");
            const LongestLaunch capture = captureSlices.Longest();
            longest.Or(Sliced() ? capture.milliseconds : result.winnerStateCaptureKernelMilliseconds, Sliced() ? capture.what : "the winner's run");
            longest.Or(result.finalizationKernelMilliseconds, "the batch's end");
            TellLongestLaunch(std::move(longest), slotCount, &result, fresh);
        }
        result.simulationThreadsPerBlock = SimulationBlockSize;
        result.simulationRegistersPerThread =
                simulationMetrics->registersPerThread;
        result.simulationLocalBytesPerThread =
                simulationMetrics->localBytesPerThread;
        result.simulationActiveBlocksPerMultiprocessor =
                simulationMetrics->activeBlocksPerMultiprocessor;
        result.simulationTheoreticalOccupancy =
                simulationMetrics->theoreticalOccupancy;

        DeviceBatchSummary hostSummary;
        error = hipMemcpy(
                &hostSummary, summary.Get(), sizeof(hostSummary),
                hipMemcpyDeviceToHost);
        if (error != hipSuccess) {
            result.status = HipSearchStatus::DeviceFailure;
            result.diagnostic =
                    HipFailure("copying HIP search summary", error);
            return result;
        }
        result.deviceToHostBytes += sizeof(hostSummary);
        // (a GPU the driver reset may answer with anything)
        if (static_cast<std::uint32_t>(hostSummary.status) >
                    static_cast<std::uint32_t>(
                            HipSearchStatus::ScriptMemoryExceeded) ||
            hostSummary.admittedCandidateCount == 0u ||
            hostSummary.admittedCandidateCount > candidateCount ||
            hostSummary.evaluatedCandidateCount > candidateCount ||
            hostSummary.globalEventCount > configuration.maximumEventCount) {
            result.status = HipSearchStatus::DeviceFailure;
            result.diagnostic =
                    "the GPU's batch result is invalid (status " +
                    std::to_string(static_cast<std::uint32_t>(
                            hostSummary.status)) +
                    "): its driver probably reset it";
            return result;
        }
        result.status = hostSummary.status;
        result.admittedCandidateCount = hostSummary.admittedCandidateCount;
        result.evaluatedCandidateCount =
                hostSummary.evaluatedCandidateCount;
        result.evaluatorCalls = hostSummary.evaluatorCalls;
        result.totalMutationCount =
                hostSummary.totalMutationCount;
        result.mutationImprovementCount =
                baseline ? 0u
                         : hostSummary.mutationImprovementCount;
        result.bestChanged = hostSummary.bestChanged;
        if (hostSummary.bestValid) {
            result.best.valid = true;
            result.best.mutation = hostSummary.bestMutation;
            result.best.stateCaptured = configuration.captureBestState;
            result.best.candidateId = hostSummary.bestCandidateId;
            result.best.mutationCount =
                    hostSummary.bestMutationCount;
            DeviceSample bestSample;
            error = hipMemcpy(
                    &bestSample, globalBestSample.Get(),
                    sizeof(bestSample), hipMemcpyDeviceToHost);
            if (error == hipSuccess && MoreRowWords() != 0u) {
                if (hostSummary.bestChanged) {
                    error = hipMemcpy(globalBestRows.Get(), MoreRows().Of(bestSample), globalBestRows.Bytes(), hipMemcpyDeviceToDevice);
                }
                result.best.moreRows.resize(MoreRowWords());
                if (error == hipSuccess) {
                    error = hipMemcpy(result.best.moreRows.data(), globalBestRows.Get(), globalBestRows.Bytes(), hipMemcpyDeviceToHost);
                }
                result.deviceToHostBytes += globalBestRows.Bytes();
            }
            if (configuration.captureBestState) {
                result.best.state = std::make_shared<HipCandidateState>();
            }
            if (error == hipSuccess && configuration.captureBestState) {
                error = hipMemcpy(
                        result.best.state.get(), globalBestState.Get(),
                        sizeof(HipCandidateState),
                        hipMemcpyDeviceToHost);
            }
            if (error != hipSuccess) {
                result.status = HipSearchStatus::DeviceFailure;
                result.diagnostic =
                        HipFailure("copying HIP winning state", error);
                return result;
            }
            if (bestSample.scriptedObjectiveCount >
                configuration.evaluator.scriptedObjectiveCount) {
                result.status = HipSearchStatus::DeviceFailure;
                result.diagnostic =
                        "the GPU's best result is invalid (" +
                        std::to_string(bestSample.scriptedObjectiveCount) +
                        " objectives): its driver probably reset it";
                return result;
            }
            if (hostSummary.bestChanged &&
                result.status == HipSearchStatus::Success &&
                !configuration.scoringReadFields.empty()) {
                result.best.scoringReadings.resize(configuration.scoringReadFields.size());
                error = hipMemcpy(
                        result.best.scoringReadings.data(), scoringReadings.Get(),
                        scoringReadings.Bytes(), hipMemcpyDeviceToHost);
                if (error != hipSuccess) {
                    result.status = HipSearchStatus::DeviceFailure;
                    result.diagnostic = HipFailure("copying HIP scoring fields", error);
                    return result;
                }
                result.deviceToHostBytes += scoringReadings.Bytes();
            }
            if (Scripted() && configuration.captureBestState) {
                if (hostSummary.bestChanged &&
                    result.status == HipSearchStatus::Success) {
                    const HipRaceScriptPlaces places = ScriptPlaces();
                    std::vector<std::uint32_t> words(
                            HipRaceScriptPlaces::Memory + places.memoryWords);
                    error = hipMemcpy(
                            words.data(),
                            scriptWords.Get() +
                                    static_cast<std::size_t>(
                                            bestSample.candidateSlot) *
                                            places.words,
                            words.size() * sizeof(std::uint32_t),
                            hipMemcpyDeviceToHost);
                    if (error != hipSuccess) {
                        result.status = HipSearchStatus::DeviceFailure;
                        result.diagnostic = HipFailure(
                                "copying the HIP winner's scripts", error);
                        return result;
                    }
                    result.deviceToHostBytes +=
                            words.size() * sizeof(std::uint32_t);
                    globalBestScripts = UnpackHipCandidateScripts(words);
                }
                result.best.scripts = globalBestScripts;
            }
            result.best.score = bestSample.score;
            result.best.evaluationTick = bestSample.evaluationTick;
            result.best.timeMs = bestSample.timeMs;
            result.best.detail0 = bestSample.detail0;
            result.best.detail1 = bestSample.detail1;
            result.best.scriptedObjectiveCount =
                    bestSample.scriptedObjectiveCount;
            for (std::uint32_t i = 0u;
                 i < scripted_lines::InSample(bestSample.scriptedObjectiveCount); ++i) {
                result.best.objectiveScores[i] =
                        bestSample.objectiveScores[i];
                result.best.metricValues[i] =
                        bestSample.metricValues[i];
            }
            result.best.inputs = immutableInputPrefix;
            const std::size_t suffixOffset =
                    result.best.inputs.size();
            result.best.inputs.resize(
                    suffixOffset + hostSummary.globalEventCount);
            if (hostSummary.globalEventCount != 0u) {
                error = hipMemcpy(
                        result.best.inputs.data() + suffixOffset,
                        globalBestInputs.Get(),
                        hostSummary.globalEventCount *
                                sizeof(HipSearchInputEvent),
                        hipMemcpyDeviceToHost);
                if (error != hipSuccess) {
                    result.status = HipSearchStatus::DeviceFailure;
                    result.diagnostic =
                            HipFailure(
                                    "copying HIP winning inputs", error);
                    return result;
                }
                for (std::size_t index = suffixOffset;
                     index < result.best.inputs.size(); ++index) {
                    result.best.inputs[index] =
                            hip_search_detail::AbsoluteSuffixEvent(
                                    result.best.inputs[index],
                                    mutableFromTimeMs);
                }
            }
            result.best.inputs.reserve(
                    result.best.inputs.size() +
                    immutableInputTail.size());
            for (HipSearchInputEvent input : immutableInputTail) {
                result.best.inputs.push_back(
                        hip_search_detail::AbsoluteSuffixEvent(
                                input, mutableFromTimeMs));
            }
            result.deviceToHostBytes += sizeof(bestSample) +
                    (configuration.captureBestState
                             ? sizeof(HipCandidateState) : 0u) +
                    hostSummary.globalEventCount *
                            sizeof(HipSearchInputEvent);
        }
        if (baseline && result.status == HipSearchStatus::Success) {
            baselineEvaluated = true;
        }
        if (result.status == HipSearchStatus::Success) {
            knownBest = result.best;
            knownBest->scoringReadings.clear();
        } else {
            knownBest.reset();
        }
        if (recording && result.status == HipSearchStatus::Success) {
            error = CountSnapshots();
            if (error != hipSuccess) {
                result.status = HipSearchStatus::DeviceFailure;
                result.diagnostic =
                        HipFailure("reading the HIP baseline", error);
            }
        }
        if (result.status != HipSearchStatus::Success &&
            result.diagnostic.empty()) {
            result.diagnostic =
                    std::string("HIP search batch status: ") +
                    HipSearchStatusName(result.status);
        }
        return result;
    }
};

HipSearchExecutor::HipSearchExecutor(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
HipSearchExecutor::~HipSearchExecutor() = default;
HipSearchExecutor::HipSearchExecutor(HipSearchExecutor &&) noexcept =
        default;
HipSearchExecutor &HipSearchExecutor::operator=(
        HipSearchExecutor &&) noexcept = default;

std::unique_ptr<HipSearchExecutor> HipSearchExecutor::Create(
        const HipSearchExecutorConfiguration &configuration,
        std::string *diagnostic,
        std::unique_ptr<HipSearchExecutor> previous) noexcept {
    try {
        ReusedDeviceMemory reused;
        double simulationTimeScale = 1.0;
        double captureTimeScale = 1.0;
        if (previous && previous->impl_) {
            // The learnt lengths of the launches go on, whatever they run.
            if (previous->impl_->configuration.launchMilliseconds ==
                configuration.launchMilliseconds) {
                simulationTimeScale = previous->impl_->simulationTimeScale;
                captureTimeScale = previous->impl_->captureTimeScale;
            }
            // (nothing may still write to memory that is given on)
            reused.Collect(FOREVERVALIDATOR_SEARCH_REUSES_MEMORY != 0 &&
                           hipDeviceSynchronize() == hipSuccess);
        }
        previous.reset();
        reused.Collect(false);
        if (configuration.deviceScene == nullptr ||
            configuration.deviceStaticConfiguration == nullptr ||
            configuration.maximumBatchSize == 0u ||
            configuration.tickDurationMs == 0u ||
            configuration.maximumEventCount <
                    configuration.baselineInputs.size() ||
            configuration.maximumEventCount > UINT32_MAX ||
            configuration.baselineTicks.empty() ||
            configuration.scoringReadFields.size() > 64u ||
            configuration.modifiers.empty() ||
            configuration.branchTimeMs < 0 ||
            configuration.branchTimeMs >
                    INT32_MAX - configuration.tickDurationMs ||
            configuration.evaluationStartTimeMs <
                    configuration.branchTimeMs +
                            configuration.tickDurationMs ||
            configuration.evaluationEndTimeMs <
                    configuration.evaluationStartTimeMs ||
            (configuration.incumbent &&
             configuration.incumbent->evaluationTick >=
                     static_cast<std::uint64_t>(
                             configuration.evaluationEndTimeMs -
                             configuration.evaluationStartTimeMs) /
                                     configuration.tickDurationMs +
                             1u)) {
            if (diagnostic != nullptr) {
                *diagnostic = "invalid HIP search executor configuration";
            }
            return {};
        }
        const std::uint64_t evaluationTicks =
                static_cast<std::uint64_t>(
                        configuration.evaluationEndTimeMs -
                        configuration.evaluationStartTimeMs) /
                        configuration.tickDurationMs +
                1u;
        if (evaluationTicks == 0u ||
            evaluationTicks > UINT32_MAX) {
            if (diagnostic != nullptr) {
                *diagnostic = "HIP evaluation timeline is too large";
            }
            return {};
        }
        HipPackedStaticConfigurationHeader packedConfiguration{};
        const hipError_t configurationCopyError = hipMemcpy(
                &packedConfiguration,
                configuration.deviceStaticConfiguration,
                sizeof(packedConfiguration),
                hipMemcpyDeviceToHost);
        if (configurationCopyError != hipSuccess ||
            packedConfiguration.magic !=
                    HipPackedStaticConfigurationHeader::Magic ||
            packedConfiguration.schemaVersion !=
                    HipPackedStaticConfigurationHeader::
                            SchemaVersion) {
            if (diagnostic != nullptr) {
                *diagnostic = configurationCopyError != hipSuccess
                        ? HipFailure(
                                  "reading HIP static configuration",
                                  configurationCopyError)
                        : "invalid HIP static configuration header";
            }
            return {};
        }
        // The search kernels trust the shapes to be traversal ordered
        // spheres and ellipsoids, of every car that can be in the race.
        bool eightOrderedEllipsoids = true;
        bool gearedDrive = true;
        std::uint32_t collisionShapeCount = 0u;
        const std::uint32_t carCount =
                std::max(packedConfiguration.raceClips.carCount, 1u);
        for (std::uint32_t car = 0u; car < carCount; ++car) {
            const std::byte *const deviceCar =
                    static_cast<const std::byte *>(
                            configuration.deviceStaticConfiguration) +
                    car * sizeof(HipPackedStaticConfigurationHeader);
            HipPackedStaticConfigurationHeader carConfiguration =
                    packedConfiguration;
            hipError_t shapesCopyError = car == 0u
                    ? hipSuccess
                    : hipMemcpy(&carConfiguration, deviceCar,
                                 sizeof(carConfiguration),
                                 hipMemcpyDeviceToHost);
            std::vector<HipVehicleCollisionShape> collisionShapes(
                    shapesCopyError == hipSuccess
                            ? carConfiguration.collisionShapes.count
                            : 0u);
            if (!collisionShapes.empty()) {
                shapesCopyError = hipMemcpy(
                        collisionShapes.data(),
                        deviceCar + carConfiguration.collisionShapes.offset,
                        collisionShapes.size() *
                                sizeof(HipVehicleCollisionShape),
                        hipMemcpyDeviceToHost);
            }
            if (shapesCopyError != hipSuccess) {
                if (diagnostic != nullptr) {
                    *diagnostic = HipFailure(
                            "reading HIP vehicle collision shapes",
                            shapesCopyError);
                }
                return {};
            }
            eightOrderedEllipsoids =
                    eightOrderedEllipsoids && collisionShapes.size() == 8u;
            for (std::uint32_t index = 0u;
                 index < collisionShapes.size(); ++index) {
                const std::uint32_t type = collisionShapes[index].surfaceType;
                const bool ellipsoid =
                        type == static_cast<std::uint32_t>(
                                        GmSurf::EGmSurfType::Ellipsoid);
                if (collisionShapes[index].traversalOrder != index ||
                    (!ellipsoid &&
                     type != static_cast<std::uint32_t>(
                                     GmSurf::EGmSurfType::Sphere))) {
                    if (diagnostic != nullptr) {
                        *diagnostic =
                                "HIP search supports cars made of spheres "
                                "and ellipsoids";
                    }
                    return {};
                }
                eightOrderedEllipsoids = eightOrderedEllipsoids && ellipsoid;
            }
            collisionShapeCount =
                    std::max(collisionShapeCount,
                             carConfiguration.collisionShapes.count);
            gearedDrive = gearedDrive &&
                    carConfiguration.tuning.handlingModel ==
                            static_cast<std::uint32_t>(
                                    CSceneVehicleCarHandlingModel_GearedDrive);
        }
        const std::int64_t mutableFromTimeMs =
                configuration.branchTimeMs +
                configuration.tickDurationMs;
        hip_search_detail::SearchInputPartition inputPartition;
        if (!hip_search_detail::PartitionSearchInputs(
                    configuration.baselineInputs,
                    configuration.branchTimeMs,
                    mutableFromTimeMs,
                    &inputPartition)) {
            if (diagnostic != nullptr) {
                *diagnostic =
                        "HIP search inputs cannot be partitioned at the mutable boundary";
            }
            return {};
        }
        HipSearchExecutorConfiguration preparedConfiguration =
                configuration;
        if (!preparedConfiguration.mutationSegments.empty()) {
            if (configuration.tickDurationMs < 3u ||
                configuration.changedSegmentCount == 0u ||
                configuration.changedSegmentCount > configuration.mutationSegments.size()) {
                if (diagnostic) *diagnostic = "HIP mutation segment count or tick duration is invalid";
                return {};
            }
            std::int64_t previousEnd = mutableFromTimeMs - 1;
            for (auto &segment : preparedConfiguration.mutationSegments) {
                if (segment.minimumTimeMs <= previousEnd ||
                    segment.maximumTimeMs < segment.minimumTimeMs ||
                    segment.maximumTimeMs > INT32_MAX - configuration.tickDurationMs ||
                    segment.minimumTimeMs % configuration.tickDurationMs != 0 ||
                    segment.maximumTimeMs % configuration.tickDurationMs != 0) {
                    if (diagnostic) *diagnostic = "HIP mutation segments must be ordered, disjoint, mutable tick ranges";
                    return {};
                }
                previousEnd = segment.maximumTimeMs;
                segment.minimumTimeMs -= mutableFromTimeMs;
                segment.maximumTimeMs -= mutableFromTimeMs;
            }
        }
        preparedConfiguration.baselineInputs =
                inputPartition.mutableSuffix;
        preparedConfiguration.maximumEventCount -=
                inputPartition.immutablePrefix.size();
        for (HipSearchModifierConfiguration &modifier :
             preparedConfiguration.modifiers) {
            if (modifier.window.maximumTimeMs < mutableFromTimeMs) {
                if (diagnostic != nullptr) {
                    *diagnostic =
                            "HIP modifier window does not intersect the mutable suffix";
                }
                return {};
            }
            modifier.window.minimumTimeMs =
                    std::max(
                            modifier.window.minimumTimeMs,
                            mutableFromTimeMs) -
                    mutableFromTimeMs;
            modifier.window.maximumTimeMs -= mutableFromTimeMs;
        }
        std::vector<HipSearchInputEvent> immutableInputTail;
        const bool windowLocalMutation =
                !preparedConfiguration.
                         useLegacyMutationPipelineForTesting;
        if (windowLocalMutation) {
            const std::int64_t evaluationEndRelativeMs =
                    preparedConfiguration.evaluationEndTimeMs -
                    mutableFromTimeMs;
            std::int64_t materializationEndTimeMs =
                    evaluationEndRelativeMs;
            for (const HipSearchModifierConfiguration &modifier :
                 preparedConfiguration.modifiers) {
                materializationEndTimeMs = std::max(
                        materializationEndTimeMs,
                        modifier.window.maximumTimeMs);
            }
            for (const auto &segment : preparedConfiguration.mutationSegments) {
                materializationEndTimeMs = std::max(
                        materializationEndTimeMs,
                        segment.maximumTimeMs + configuration.tickDurationMs);
            }
            hip_search_detail::SearchInputWindow inputWindow;
            if (!hip_search_detail::PartitionSearchInputWindow(
                        preparedConfiguration.baselineInputs,
                        materializationEndTimeMs,
                        &inputWindow) ||
                inputWindow.immutableTail.size() >
                        preparedConfiguration.maximumEventCount) {
                if (diagnostic != nullptr) {
                    *diagnostic =
                            "HIP search inputs cannot be partitioned at the materialization horizon";
                }
                return {};
            }
            preparedConfiguration.maximumEventCount -=
                    inputWindow.immutableTail.size();
            preparedConfiguration.baselineInputs =
                    std::move(inputWindow.materialized);
            immutableInputTail =
                    std::move(inputWindow.immutableTail);
        }
        const std::uint64_t candidateEvents =
                static_cast<std::uint64_t>(
                        preparedConfiguration.maximumBatchSize) *
                preparedConfiguration.maximumEventCount;
        const std::uint64_t winnerSampleCount =
                1u + static_cast<std::uint64_t>(
                             preparedConfiguration.maximumBatchSize);
        const std::uint64_t collisionCount =
                static_cast<std::uint64_t>(
                        preparedConfiguration.maximumBatchSize) *
                hip::collision::CollisionCapacity;
        const std::uint64_t shapeCollisionCount =
                static_cast<std::uint64_t>(
                        preparedConfiguration.maximumBatchSize) *
                hip::collision::ShapeCollisionCapacity;
        const std::uint64_t collisionTileStride =
                (static_cast<std::uint64_t>(
                         preparedConfiguration.maximumBatchSize) +
                 hip::collision::HipCollisionSearchTileWidth - 1u) /
                hip::collision::HipCollisionSearchTileWidth;
        const std::uint64_t collisionTileCount =
                collisionTileStride *
                hip::collision::CollisionCapacity;
        const std::uint64_t shapeCollisionTileCount =
                collisionTileStride *
                hip::collision::ShapeCollisionCapacity;
        const std::uint64_t shapeQueryCount =
                static_cast<std::uint64_t>(
                        preparedConfiguration.maximumBatchSize) *
                collisionShapeCount;
        const std::uint64_t surfaceHitCount =
                static_cast<std::uint64_t>(
                        preparedConfiguration.maximumBatchSize) *
                hip::collision::SurfaceHitCapacity;
        const std::uint64_t meshRangeCount =
                surfaceHitCount;
        const std::uint64_t meshCellCount =
                static_cast<std::uint64_t>(
                        preparedConfiguration.maximumBatchSize) *
                hip::collision::NearCellStorageWords;
        if (candidateEvents >
                    std::numeric_limits<std::size_t>::max() ||
            winnerSampleCount >
                    std::numeric_limits<std::size_t>::max() ||
            collisionCount >
                    std::numeric_limits<std::size_t>::max() ||
            shapeCollisionCount >
                    std::numeric_limits<std::size_t>::max() ||
            collisionTileCount >
                    std::numeric_limits<std::size_t>::max() ||
            shapeCollisionTileCount >
                    std::numeric_limits<std::size_t>::max() ||
            shapeQueryCount >
                    std::numeric_limits<std::size_t>::max() ||
            surfaceHitCount >
                    std::numeric_limits<std::size_t>::max() ||
            meshRangeCount >
                    std::numeric_limits<std::size_t>::max() ||
            meshCellCount >
                    std::numeric_limits<std::size_t>::max()) {
            if (diagnostic != nullptr) {
                *diagnostic = "HIP search buffer dimensions overflow";
            }
            return {};
        }

        auto impl = std::make_unique<Impl>();
        impl->configuration = preparedConfiguration;
        impl->askedBatchSize = preparedConfiguration.maximumBatchSize;
        impl->simulationTimeScale = simulationTimeScale;
        impl->captureTimeScale = captureTimeScale;
        // (Stadium's cars: with water this kernel is a third faster than the
        // generic one on full GPUs; dry, it is within 1% of it.)
        impl->handlingSpecialization =
                gearedDrive && !configuration.scripts.has_value()
                ? HipHandlingSpecialization::GearedDriveWater
                : HipHandlingSpecialization::Generic;
        impl->eightOrderedEllipsoids = eightOrderedEllipsoids;
#if FOREVERVALIDATOR_SEARCH_CORE
        impl->gearedDrive = gearedDrive;
#endif
        impl->immutableInputPrefix =
                std::move(inputPartition.immutablePrefix);
        impl->immutableInputTail =
                std::move(immutableInputTail);
        impl->mutableFromTimeMs = mutableFromTimeMs;
        impl->timelineTickCount = static_cast<std::uint32_t>(
                preparedConfiguration.baselineTicks.size());
        impl->evaluationTickCount =
                static_cast<std::uint32_t>(evaluationTicks);
        impl->collisionShapeCount =
                collisionShapeCount;
        impl->baselineInputsCanonical = CanonicalBaselineInputs(
                preparedConfiguration.baselineInputs,
                0);
        if (!preparedConfiguration.mutationSegments.empty() &&
            !impl->baselineInputsCanonical) {
            if (diagnostic) *diagnostic = "HIP segmented mutation requires canonical baseline inputs";
            return {};
        }
        impl->compactRandomSteeringPipeline =
                preparedConfiguration.mutationSegments.empty() &&
                !preparedConfiguration.useLegacyMutationPipelineForTesting &&
                impl->baselineInputsCanonical &&
                std::all_of(
                        preparedConfiguration.modifiers.begin(),
                        preparedConfiguration.modifiers.end(),
                        [&](const HipSearchModifierConfiguration &modifier) {
                            return modifier.kind ==
                                           HipSearchModifierKind::
                                                   RandomSteering &&
                                    modifier.window.minimumTimeMs >=
                                            0;
                        });
        std::vector<std::uint32_t> compactInputIndices;
        std::vector<std::uint32_t> compactInputOffsets;
        if (impl->compactRandomSteeringPipeline) {
            compactInputIndices.reserve(
                    preparedConfiguration.baselineInputs.size());
            compactInputOffsets.assign(
                    preparedConfiguration.baselineInputs.size(), UINT32_MAX);
            for (std::size_t inputIndex = 0u;
                 inputIndex < preparedConfiguration.baselineInputs.size();
                 ++inputIndex) {
                const HipSearchInputEvent &input =
                        preparedConfiguration.baselineInputs[inputIndex];
                const bool selected =
                        input.action == 4u && input.valueKind == 2u &&
                        std::any_of(
                                preparedConfiguration.modifiers.begin(),
                                preparedConfiguration.modifiers.end(),
                                [&](const HipSearchModifierConfiguration
                                            &modifier) {
                                    return input.timeMs >=
                                                    modifier.window.
                                                            minimumTimeMs &&
                                            input.timeMs <=
                                                    modifier.window.
                                                            maximumTimeMs;
                                });
                if (!selected) {
                    continue;
                }
                compactInputOffsets[inputIndex] =
                        static_cast<std::uint32_t>(
                                compactInputIndices.size());
                compactInputIndices.push_back(
                        static_cast<std::uint32_t>(inputIndex));
            }
        }
        impl->compactInputCount =
                static_cast<std::uint32_t>(
                        compactInputIndices.size());
        impl->sparseMutationPipeline =
                !preparedConfiguration.
                         useLegacyMutationPipelineForTesting &&
                impl->baselineInputsCanonical &&
                !impl->compactRandomSteeringPipeline;
        impl->compactEditPipeline =
                preparedConfiguration.mutationSegments.empty() &&
                !preparedConfiguration.
                         useLegacyMutationPipelineForTesting &&
                !impl->compactRandomSteeringPipeline &&
                !impl->sparseMutationPipeline;
        impl->directDeletionPipeline =
                impl->compactEditPipeline &&
                impl->baselineInputsCanonical &&
                preparedConfiguration.modifiers.size() == 1u &&
                preparedConfiguration.modifiers[0].kind ==
                        HipSearchModifierKind::InputDeletion;
        impl->directExistingEventPipeline =
                impl->compactEditPipeline &&
                impl->baselineInputsCanonical &&
                preparedConfiguration.modifiers.size() == 1u &&
                preparedConfiguration.modifiers[0].kind ==
                        HipSearchModifierKind::ExistingEvent &&
                preparedConfiguration.modifiers[0].
                                timeParameterMs == 0;
        impl->materializesCandidateEvents =
                preparedConfiguration.
                        useLegacyMutationPipelineForTesting ||
                (impl->compactEditPipeline &&
                 !impl->directDeletionPipeline &&
                 !impl->directExistingEventPipeline);
        impl->editCapacity = impl->compactEditPipeline
                ? CompactOutputEditCapacity(
                          preparedConfiguration)
                : 0u;
        // (what the passes can change at the most; each edit is one event's)
        impl->sparseEditCapacity = impl->sparseMutationPipeline
                ? SparseEditCapacity(preparedConfiguration)
                : 0u;
        impl->narrowReferences = impl->sparseMutationPipeline &&
                sparse_events::NarrowFits(preparedConfiguration.maximumEventCount, impl->sparseEditCapacity);
        impl->ShareMaking(preparedConfiguration.maximumEventCount);
        impl->eraseCapacity = impl->compactEditPipeline
                ? static_cast<std::uint32_t>(
                          preparedConfiguration.baselineInputs.size())
                : 0u;
        impl->packedEditStorage =
                impl->compactEditPipeline &&
                preparedConfiguration.maximumEventCount <=
                        UINT16_MAX &&
                std::all_of(
                        preparedConfiguration.baselineInputs.begin(),
                        preparedConfiguration.baselineInputs.end(),
                        [](const HipSearchInputEvent &event) {
                            return event.action <= UINT16_MAX &&
                                    event.valueKind <= UINT8_MAX;
                        });
        impl->needsTemporaryEvents =
                impl->materializesCandidateEvents;
        impl->needsPassBaselineEvents =
                !impl->sparseMutationPipeline &&
                (!preparedConfiguration.mutationSegments.empty() ||
                 preparedConfiguration.useLegacyMutationPipelineForTesting ||
                 !impl->baselineInputsCanonical ||
                 std::any_of(
                        preparedConfiguration.modifiers.begin(),
                        preparedConfiguration.modifiers.end(),
                        [&](const HipSearchModifierConfiguration &modifier) {
                            const bool heldInsertion =
                                    modifier.kind ==
                                            HipSearchModifierKind::
                                                    InputInsertion &&
                                    ((modifier.steering.enabled != 0u &&
                                      modifier.steering.maximumHoldMs > 0) ||
                                     (modifier.accelerate.enabled != 0u &&
                                      modifier.accelerate.maximumHoldMs > 0) ||
                                     (modifier.brake.enabled != 0u &&
                                      modifier.brake.maximumHoldMs > 0));
                            return heldInsertion ||
                                    (modifier.kind == HipSearchModifierKind::InputInsertion &&
                                     (modifier.optionFlags & 2u) != 0u) ||
                                    modifier.window.minimumTimeMs <
                                            0;
                        }));
        impl->needsEligibleIndices =
                impl->compactEditPipeline ||
                preparedConfiguration.useLegacyMutationPipelineForTesting ||
                std::any_of(
                        preparedConfiguration.modifiers.begin(),
                        preparedConfiguration.modifiers.end(),
                        [](const HipSearchModifierConfiguration &modifier) {
                            return modifier.kind ==
                                            HipSearchModifierKind::
                                                    ExistingEvent ||
                                    modifier.kind ==
                                            HipSearchModifierKind::
                                                    InputInsertion ||
                                    modifier.kind ==
                                            HipSearchModifierKind::
                                                    InputDeletion;
                        });
        std::vector<std::uint32_t> sharedEligibleIndices;
        if (impl->sparseMutationPipeline &&
            std::any_of(
                    preparedConfiguration.modifiers.begin(),
                    preparedConfiguration.modifiers.end(),
                    [](const HipSearchModifierConfiguration &modifier) {
                        return modifier.kind ==
                                       HipSearchModifierKind::ExistingEvent ||
                                modifier.kind ==
                                       HipSearchModifierKind::InputDeletion;
                    })) {
            sharedEligibleIndices.reserve(
                    preparedConfiguration.baselineInputs.size());
            for (std::size_t inputIndex = 0u;
                 inputIndex < preparedConfiguration.baselineInputs.size();
                 ++inputIndex) {
                const HipSearchInputEvent &event =
                        preparedConfiguration.baselineInputs[inputIndex];
                const bool eligible = std::any_of(
                        preparedConfiguration.modifiers.begin(),
                        preparedConfiguration.modifiers.end(),
                        [&](const HipSearchModifierConfiguration &modifier) {
                            if (event.timeMs <
                                        modifier.window.minimumTimeMs ||
                                event.timeMs >
                                        modifier.window.maximumTimeMs) {
                                return false;
                            }
                            if (modifier.kind ==
                                HipSearchModifierKind::ExistingEvent) {
                                return (event.action == 4u &&
                                        event.valueKind == 2u) ||
                                        ((modifier.optionFlags & 2u) != 0u &&
                                         (event.action == 1u ||
                                          event.action == 2u)) ||
                                        ((modifier.optionFlags & 4u) != 0u &&
                                         event.action == 3u);
                            }
                            if (modifier.kind ==
                                HipSearchModifierKind::InputDeletion) {
                                return (modifier.steering.enabled != 0u &&
                                        modifier_ops::ActionInGroup(
                                                event.action, 0u)) ||
                                        (modifier.accelerate.enabled != 0u &&
                                         modifier_ops::ActionInGroup(
                                                 event.action, 1u)) ||
                                        (modifier.brake.enabled != 0u &&
                                         modifier_ops::ActionInGroup(
                                                 event.action, 2u));
                            }
                            return false;
                        });
                if (eligible) {
                    sharedEligibleIndices.push_back(
                            static_cast<std::uint32_t>(inputIndex));
                }
            }
        }
        impl->sharedEligibleCount =
                static_cast<std::uint32_t>(
                        sharedEligibleIndices.size());
        const std::size_t candidates =
                preparedConfiguration.maximumBatchSize;
        std::vector<std::uint32_t> scriptStart;
        if (impl->Scripted()) {
            // Most scripts use a fraction of what they may.
            constexpr std::uint32_t LeastMemory = 1024u;   // (the core has so much at hand: ScriptsAtHand)
            scriptStart = PackHipCandidateScripts(
                    preparedConfiguration.branchScripts);
            impl->scriptMemoryWords = std::min(
                    std::max(LeastMemory,
                             2u * static_cast<std::uint32_t>(
                                          preparedConfiguration.branchScripts
                                                  .memory.size())),
                    preparedConfiguration.scripts->memoryWords);
        }
        const std::size_t eventSlots =
                static_cast<std::size_t>(candidateEvents);
        const std::size_t scratchSlots = static_cast<std::size_t>(impl->GenerationWorkers(preparedConfiguration.maximumBatchSize)) * preparedConfiguration.maximumEventCount;
        const std::size_t winnerSampleSlots =
                static_cast<std::size_t>(winnerSampleCount);
        // (the counts above are those of a lane for every candidate)
        if (!impl->LoadSimulationKernelMetrics(diagnostic)) {
            return {};
        }
#if FOREVERVALIDATOR_SEARCH_CORE
        {
            int device = 0;
            hipDeviceProp_t properties{};
            if (hipGetDevice(&device) == hipSuccess &&
                hipGetDeviceProperties(&properties, device) == hipSuccess) {
                impl->PrepareCore(packedConfiguration, properties);
            }
        }
#endif
        impl->ShareScratchAlone();
        impl->scratchLanes =
                impl->ScratchLanes(preparedConfiguration.maximumBatchSize);
        const std::size_t lanes = impl->scratchLanes;
        const std::size_t laneTiles =
                (lanes + hip::collision::HipCollisionSearchTileWidth - 1u) /
                hip::collision::HipCollisionSearchTileWidth;
        const std::size_t collisionSlots =
                lanes * hip::collision::CollisionCapacity;
        const std::size_t collisionTileSlots =
                laneTiles * hip::collision::CollisionCapacity;
        const std::size_t shapeCollisionTileSlots =
                laneTiles * hip::collision::ShapeCollisionCapacity;
        const std::size_t shapeQuerySlots = lanes * collisionShapeCount;
        const std::size_t surfaceHitSlots =
                lanes * hip::collision::SurfaceHitCapacity;
        const std::size_t meshRangeSlots = surfaceHitSlots;
        const std::size_t meshCellSlots =
                lanes * hip::collision::NearCellStorageWords;
        const std::size_t compactValueSlots =
                impl->compactRandomSteeringPipeline
                ? candidates * impl->compactInputCount
                : 0u;
        impl->editStorageBytes =
                impl->compactEditPipeline
                ? Impl::EditStorageSize(
                          preparedConfiguration.maximumBatchSize,
                          impl->editCapacity,
                          impl->eraseCapacity,
                          impl->packedEditStorage)
                : 0u;
        impl->editStorageAliasesTemporary =
                impl->compactEditPipeline &&
                impl->materializesCandidateEvents &&
                eventSlots <=
                        std::numeric_limits<std::size_t>::max() /
                                sizeof(HipSearchInputEvent) &&
                impl->editStorageBytes <=
                        eventSlots *
                                sizeof(HipSearchInputEvent);
        if (!impl->shapeCollisionScratch.Allocate(
                    shapeCollisionTileSlots) ||
            !impl->branchState.Allocate(1u) ||
            !impl->scriptStart.Allocate(scriptStart.size()) ||
            !impl->scriptWords.Allocate(impl->ScriptWords(candidates)) ||
            !impl->mutableBoundaryControls.Allocate(1u) ||
            !impl->baselineTicks.Allocate(
                    preparedConfiguration.baselineTicks.size()) ||
            !impl->baselineInputs.Allocate(
                    preparedConfiguration.baselineInputs.size()) ||
            !impl->modifiers.Allocate(
                    preparedConfiguration.modifiers.size()) ||
            !impl->mutationSegments.Allocate(
                    preparedConfiguration.mutationSegments.size()) ||
            !impl->smoothWeights.Allocate(
                    preparedConfiguration.smoothWeights.size()) ||
            !impl->evaluator.Allocate(1u) ||
            !impl->aroundWallsTables.Allocate(
                    preparedConfiguration.aroundWallsTables.size()) ||
            !impl->triggerTables.Allocate(
                    preparedConfiguration.triggerTables.PackedBytes()) ||
            !impl->condition.Allocate(
                    preparedConfiguration.condition
                            ? preparedConfiguration.condition->instructions.size()
                            : 0u) ||
            !impl->capturedWinnerState.Allocate(1u) ||
            !impl->scoringReadFields.Allocate(preparedConfiguration.scoringReadFields.size()) ||
            !impl->scoringReadings.Allocate(preparedConfiguration.scoringReadFields.size()) ||
            !impl->candidateBestSamples.Allocate(winnerSampleSlots) ||
            !impl->finishBests.Allocate(preparedConfiguration.evaluator.kind == HipSearchEvaluatorKind::FinishTime ? hip::finish::EarlierFinishes::Groups : 0u) ||
            !impl->finishesLeft.Allocate(preparedConfiguration.evaluator.kind == HipSearchEvaluatorKind::FinishTime ? 2u : 0u) ||
            !impl->finishRefinements.Allocate(
                    preparedConfiguration.evaluator.kind ==
                                    HipSearchEvaluatorKind::FinishTime
                            ? candidates
                            : 0u) ||
            !impl->finishCheckpointStates.Allocate(
                    preparedConfiguration.evaluator.kind ==
                                    HipSearchEvaluatorKind::FinishTime
                            ? candidates
                            : 0u) ||
            !impl->finishCheckpointTicks.Allocate(
                    preparedConfiguration.evaluator.kind ==
                                    HipSearchEvaluatorKind::FinishTime
                            ? candidates
                            : 0u) ||
            !impl->randomStateWords.Allocate(static_cast<std::size_t>(impl->GenerationWorkers(static_cast<std::uint32_t>(candidates))) * 624u) ||
            !impl->candidateEvents.Allocate(
                    impl->materializesCandidateEvents
                            ? eventSlots : 0u) ||
            !impl->compactInputIndices.Allocate(
                    compactInputIndices.size()) ||
            !impl->compactInputOffsets.Allocate(
                    impl->compactRandomSteeringPipeline
                            ? compactInputOffsets.size()
                            : 0u) ||
            !impl->candidateInputValues.Allocate(
                    compactValueSlots) ||
            !impl->temporaryEvents.Allocate(
                    impl->needsTemporaryEvents ? eventSlots : 0u) ||
            !impl->passBaselineEvents.Allocate(
                    impl->needsPassBaselineEvents ? eventSlots : 0u) ||
            !impl->eligibleIndices.Allocate(
                    !impl->needsEligibleIndices ? 0u : impl->sparseMutationPipeline ? scratchSlots : eventSlots) ||
            !impl->sharedEligibleIndices.Allocate(
                    sharedEligibleIndices.size()) ||
            !impl->sparseReferences.Allocate(
                    impl->sparseMutationPipeline ? sparse_events::ReferenceWords(eventSlots, impl->narrowReferences) : 0u) ||
            !impl->sparseSnapshotReferences.Allocate(
                    impl->sparseMutationPipeline ? sparse_events::ReferenceWords(scratchSlots, impl->narrowReferences) : 0u) ||
            !impl->sparseEdits.Allocate(
                    impl->sparseMutationPipeline ? candidates * impl->sparseEditCapacity : 0u) ||
            !impl->sparseScratchEdits.Allocate(
                    impl->sparseMutationPipeline ? static_cast<std::size_t>(impl->GenerationWorkers(preparedConfiguration.maximumBatchSize)) * impl->sparseEditCapacity : 0u) ||
            !impl->editBacking.Allocate(
                    impl->editStorageAliasesTemporary
                            ? 0u
                            : impl->editStorageBytes) ||
            !impl->eventCounts.Allocate(candidates) ||
            !impl->mutationCounts.Allocate(candidates) ||
            !impl->statuses.Allocate(candidates) ||
            !impl->activeCandidates.Allocate(candidates) ||
            !impl->startTicks.Allocate(candidates) ||
            !impl->alikeWords.Allocate(impl->AlikeWords(candidates)) ||
            !impl->drivingCandidates.Allocate(candidates) ||
            !impl->laneOrder.Allocate(candidates) ||
            !impl->startKeys.Allocate(candidates) ||
            !impl->startCounts.Allocate(StartKeys::MostBins + 1u) ||
            !impl->batchTally.Allocate(1u) ||
            !impl->poolTaken.Allocate(1u) ||
            !impl->reducedBest.Allocate(1u) ||
            !impl->chunkBests.Allocate((candidates - 1u) / ChunkSize + 1u) ||
            !impl->collisionScratch.Allocate(collisionTileSlots) ||
            !impl->shapeWorldScratch.Allocate(shapeQuerySlots) ||
            !impl->movingBoundsScratch.Allocate(shapeQuerySlots) ||
            !impl->surfaceHitScratch.Allocate(surfaceHitSlots) ||
            !impl->meshRangeScratch.Allocate(meshRangeSlots) ||
            !impl->meshCellScratch.Allocate(meshCellSlots) ||
            !impl->responseOrderScratch.Allocate(collisionSlots) ||
            !impl->poolLanes.Allocate(4u * lanes) ||
            !impl->simulationResume.Allocate(
                    impl->SimulationResumeSlots(lanes)) ||
            !impl->temporalHistories.Allocate(candidates * impl->TemporalStride()) ||
            !impl->captureResume.Allocate(
                    impl->Sliced() ? CaptureResumeWords() : 0u) ||
            !impl->sliceRunning.Allocate(
                    impl->Sliced() ? 2u * SlicedLaunch::kSlots : 0u) ||
            (impl->Sliced() &&
             !impl->sliceRunningHost.Allocate(SlicedLaunch::kSlots)) ||
            !impl->cancellation.Allocate() ||
            !impl->globalBestSample.Allocate(1u) ||
            !impl->globalBestRows.Allocate(impl->MoreRowWords()) ||
            !impl->globalBestState.Allocate(1u) ||
            !impl->globalBestInputs.Allocate(
                    preparedConfiguration.maximumEventCount) ||
            !impl->globalBestEventCount.Allocate(1u) ||
            !impl->globalBestMutationCount.Allocate(1u) ||
            !impl->summary.Allocate(1u)) {
            if (diagnostic != nullptr) {
                *diagnostic = std::string(kGpuMemoryShortfall) +
                        "HIP resident search allocation rejected by memory headroom or allocator limits (" +
                        lastAllocationRefusal + "); reduce input density or use Optimized CPU";
            }
            return {};
        }
        hipError_t error = hipSuccess;

#define UPLOAD(allocation, source, label)                                    \
        do {                                                                  \
            if (!(source).empty()) {                                          \
                error = hipMemcpy(                                           \
                        (allocation).Get(), (source).data(),                   \
                        (source).size() * sizeof((source)[0]),                 \
                        hipMemcpyHostToDevice);                               \
                if (error != hipSuccess) {                                   \
                    if (diagnostic != nullptr) {                              \
                        *diagnostic = HipFailure(label, error);               \
                    }                                                         \
                    return {};                                                \
                }                                                             \
                impl->initialUploadBytes +=                                   \
                        (source).size() * sizeof((source)[0]);                 \
            }                                                                 \
        } while (false)
        error = hipMemcpy(
                impl->branchState.Get(),
                &preparedConfiguration.branchState,
                sizeof(preparedConfiguration.branchState),
                hipMemcpyHostToDevice);
        if (error != hipSuccess) {
            if (diagnostic != nullptr) {
                *diagnostic =
                        HipFailure("uploading HIP branch state", error);
            }
            return {};
        }
        impl->initialUploadBytes += sizeof(preparedConfiguration.branchState);
        error = hipMemcpy(
                impl->mutableBoundaryControls.Get(),
                &inputPartition.mutableBoundaryControls,
                sizeof(inputPartition.mutableBoundaryControls),
                hipMemcpyHostToDevice);
        if (error != hipSuccess) {
            if (diagnostic != nullptr) {
                *diagnostic =
                        HipFailure("uploading HIP branch controls", error);
            }
            return {};
        }
        impl->initialUploadBytes +=
                sizeof(inputPartition.mutableBoundaryControls);
        UPLOAD(impl->scoringReadFields, preparedConfiguration.scoringReadFields,
               "uploading HIP scoring field identifiers");
        UPLOAD(impl->scriptStart, scriptStart, "uploading HIP map scripts");
        UPLOAD(impl->baselineTicks,
               preparedConfiguration.baselineTicks,
               "uploading HIP baseline ticks");
        UPLOAD(impl->baselineInputs,
               preparedConfiguration.baselineInputs,
               "uploading HIP baseline inputs");
        UPLOAD(impl->mutationSegments,
               preparedConfiguration.mutationSegments,
               "copying HIP mutation segments");
        UPLOAD(impl->modifiers,
               preparedConfiguration.modifiers,
               "uploading HIP modifier configuration");
        UPLOAD(impl->smoothWeights,
               preparedConfiguration.smoothWeights,
               "uploading HIP smooth weights");
        if (preparedConfiguration.condition) {
            UPLOAD(impl->condition,
                   preparedConfiguration.condition->instructions,
                   "uploading HIP condition program");
        }
        UPLOAD(impl->compactInputIndices,
               compactInputIndices,
               "uploading HIP compact input indices");
        UPLOAD(impl->compactInputOffsets,
               compactInputOffsets,
               "uploading HIP compact input offsets");
        UPLOAD(impl->sharedEligibleIndices,
               sharedEligibleIndices,
               "uploading HIP shared eligible indices");
        UPLOAD(impl->aroundWallsTables,
               preparedConfiguration.aroundWallsTables,
               "uploading HIP around-walls tables");
#undef UPLOAD
        HipSearchEvaluatorConfiguration uploadedEvaluator =
                preparedConfiguration.evaluator;
        uploadedEvaluator.aroundWalls =
                preparedConfiguration.aroundWallsTables.empty()
                ? nullptr : impl->aroundWallsTables.Get();
        const std::vector<unsigned char> triggerTables =
                preparedConfiguration.triggerTables.PackedFor(
                        impl->triggerTables.Get(), &uploadedEvaluator);
        error = triggerTables.empty()
                ? hipSuccess
                : hipMemcpy(impl->triggerTables.Get(), triggerTables.data(),
                             triggerTables.size(), hipMemcpyHostToDevice);
        if (error == hipSuccess) {
            error = hipMemcpy(
                    impl->evaluator.Get(),
                    &uploadedEvaluator,
                    sizeof(uploadedEvaluator),
                    hipMemcpyHostToDevice);
        }
        if (error != hipSuccess) {
            if (diagnostic != nullptr) {
                *diagnostic = HipFailure(
                        "uploading HIP evaluator configuration",
                        error);
            }
            return {};
        }
        impl->initialUploadBytes += sizeof(preparedConfiguration.evaluator);
        impl->initialUploadBytes += triggerTables.size();
        preparedConfiguration.triggerTables.PointAtThem(&uploadedEvaluator);
        const std::vector<unsigned char> distanceBounds =
                BuildDistanceBounds(uploadedEvaluator);
        if (!distanceBounds.empty() &&
            impl->distanceBounds.Allocate(distanceBounds.size())) {
            error = hipMemcpy(
                    impl->distanceBounds.Get(), distanceBounds.data(),
                    distanceBounds.size(), hipMemcpyHostToDevice);
            if (error != hipSuccess) {
                if (diagnostic != nullptr) {
                    *diagnostic = HipFailure(
                            "uploading HIP distance bounds", error);
                }
                return {};
            }
            impl->initialUploadBytes += distanceBounds.size();
        }
        impl->ahead.goesOn = preparedConfiguration.incumbent.has_value();
        if (preparedConfiguration.incumbent) {
            const HipSearchIncumbent &incumbent =
                    *preparedConfiguration.incumbent;
            DeviceSample sample{};
            sample.score = incumbent.score;
            sample.timeMs = incumbent.timeMs;
            sample.detail0 = incumbent.detail0;
            sample.detail1 = incumbent.detail1;
            sample.candidateId = incumbent.candidateId;
            sample.logicalOrder = 0u;
            sample.candidateSlot = InvalidCandidateSlot;
            sample.evaluationTick = incumbent.evaluationTick;
            sample.valid = true;
            sample.mutation = incumbent.mutation;
            sample.preciseFinish = incumbent.preciseFinish;
            sample.scriptedObjectiveCount =
                    incumbent.scriptedObjectiveCount;
            for (std::uint32_t i = 0u;
                 i < scripted_lines::InSample(sample.scriptedObjectiveCount); ++i) {
                sample.objectiveScores[i] = incumbent.objectiveScores[i];
                sample.metricValues[i] = incumbent.metricValues[i];
            }
            const std::uint32_t eventCount = static_cast<std::uint32_t>(
                    preparedConfiguration.baselineInputs.size());
            sample.eventCount = eventCount;
            error = hipMemcpy(
                    impl->globalBestSample.Get(), &sample, sizeof(sample),
                    hipMemcpyHostToDevice);
            if (error == hipSuccess) {
                error = hipMemcpy(
                        impl->globalBestEventCount.Get(), &eventCount,
                        sizeof(eventCount), hipMemcpyHostToDevice);
            }
            if (error == hipSuccess) {
                error = hipMemcpy(
                        impl->globalBestMutationCount.Get(),
                        &incumbent.mutationCount,
                        sizeof(incumbent.mutationCount),
                        hipMemcpyHostToDevice);
            }
            if (error == hipSuccess && eventCount != 0u) {
                error = hipMemcpy(
                        impl->globalBestInputs.Get(),
                        impl->baselineInputs.Get(),
                        eventCount * sizeof(HipSearchInputEvent),
                        hipMemcpyDeviceToDevice);
            }
            if (error == hipSuccess && impl->MoreRowWords() != 0u) {
                if (preparedConfiguration.incumbentRows.size() != impl->MoreRowWords()) {
                    if (diagnostic != nullptr) *diagnostic = "the incumbent has too few objectives";
                    return {};
                }
                error = hipMemcpy(impl->globalBestRows.Get(), preparedConfiguration.incumbentRows.data(),
                                   impl->globalBestRows.Bytes(), hipMemcpyHostToDevice);
            }
            impl->initialUploadBytes += sizeof(sample) +
                    sizeof(eventCount) + sizeof(incumbent.mutationCount) +
                    eventCount * sizeof(HipSearchInputEvent);
            impl->baselineEvaluated = true;
        } else {
            error = hipMemset(
                    impl->globalBestSample.Get(), 0,
                    impl->globalBestSample.Bytes());
            if (error == hipSuccess) {
                error = hipMemset(
                        impl->globalBestEventCount.Get(), 0,
                        impl->globalBestEventCount.Bytes());
            }
            if (error == hipSuccess) {
                error = hipMemset(
                        impl->globalBestMutationCount.Get(), 0,
                        impl->globalBestMutationCount.Bytes());
            }
        }
        if (error != hipSuccess) {
            if (diagnostic != nullptr) {
                *diagnostic =
                        HipFailure("initializing HIP search state", error);
            }
            return {};
        }

        impl->lastStartTick = impl->LastStartTick();
        impl->TakeBaselineStates(preparedConfiguration.baselineStates);
        impl->configuration.baselineStates = nullptr;
        impl->UpdateResidentBytes();
        if (diagnostic != nullptr) {
            diagnostic->clear();
        }
        return std::unique_ptr<HipSearchExecutor>(
                new HipSearchExecutor(std::move(impl)));
    } catch (const std::bad_alloc &) {
        if (diagnostic != nullptr) {
            *diagnostic = "HIP search host allocation failed";
        }
        return {};
    } catch (...) {
        if (diagnostic != nullptr) {
            *diagnostic = "unexpected HIP search creation failure";
        }
        return {};
    }
}

HipSearchBatchExecution HipSearchExecutor::EvaluateBaseline() noexcept {
    return EvaluateBaseline(std::function<bool()>{});
}

HipSearchBatchExecution HipSearchExecutor::EvaluateBaseline(
        const std::function<bool()> &cancellationRequested) noexcept {
    if (!impl_ || impl_->baselineEvaluated) {
        HipSearchBatchExecution result;
        result.status = HipSearchStatus::InvalidArgument;
        result.diagnostic = !impl_
                ? "HIP search executor is invalid"
                : "HIP baseline was already evaluated";
        return result;
    }
#if FOREVERVALIDATOR_SEARCH_CORE
#if !defined(__HIP_PLATFORM_AMD__)
    if (!impl_->TakeCoreStack()) {
        HipSearchBatchExecution result;
        result.status = HipSearchStatus::DeviceFailure;
        result.diagnostic = std::string(kGpuMemoryShortfall) + "the stacks of the search's kernels leave none";
        return result;
    }
#endif
    // (a session made for the first attempts alone: the larger ones share what is left now)
    if (impl_->usesCore && impl_->configuration.maximumBatchSize <= SimulationBlockSize) impl_->ShareScratch();
#endif
    HipSearchBatchExecution result =
            impl_->ExecuteFilled(0u, 1u, true, cancellationRequested, 1u);
#if FOREVERVALIDATOR_SEARCH_CORE && !defined(__HIP_PLATFORM_AMD__)
    if (result.status == HipSearchStatus::Success) impl_->KeepStackTaken(impl_->simulationKernelMetrics.localBytesPerThread);
#endif
    result.hostToDeviceBytes += impl_->initialUploadBytes;
    return result;
}

HipSearchBatchExecution HipSearchExecutor::RunBatch(
        std::uint64_t firstCandidateId,
        std::uint32_t candidateCount,
        bool cancellationRequested) noexcept {
    const std::function<bool()> probe = cancellationRequested
            ? std::function<bool()>([] { return true; })
            : std::function<bool()>{};
    return RunBatch(firstCandidateId, candidateCount, probe);
}

HipSearchBatchExecution HipSearchExecutor::RunBatch(
        std::uint64_t firstCandidateId,
        std::uint32_t candidateCount,
        const std::function<bool()> &cancellationRequested) noexcept {
    if (!impl_) {
        HipSearchBatchExecution result;
        result.status = HipSearchStatus::InvalidArgument;
        result.diagnostic = "HIP search executor is invalid";
        return result;
    }
    if (candidateCount != 0u &&
        firstCandidateId >
                std::numeric_limits<std::uint64_t>::max() -
                        (candidateCount - 1u)) {
        HipSearchBatchExecution result;
        result.status = HipSearchStatus::InvalidArgument;
        result.firstCandidateId = firstCandidateId;
        result.candidateCount = candidateCount;
        result.diagnostic = "HIP candidate ID range overflow";
        return result;
    }
    return impl_->RunBatch(firstCandidateId, candidateCount, cancellationRequested);
}

bool HipSearchExecutor::ReserveBatchCapacity(
        std::uint32_t candidateCount,
        std::string *diagnostic) noexcept {
    try {
        if (!impl_ || candidateCount == 0u) {
            if (diagnostic != nullptr) {
                *diagnostic = !impl_
                        ? "HIP search executor is invalid"
                        : "HIP batch capacity must be positive";
            }
            return false;
        }
        return impl_->ReserveBatchCapacity(candidateCount, diagnostic);
    } catch (const std::bad_alloc &) {
        if (diagnostic != nullptr) {
            *diagnostic =
                    "HIP calibration host allocation failed";
        }
        return false;
    } catch (...) {
        if (diagnostic != nullptr) {
            *diagnostic =
                    "unexpected HIP calibration allocation failure";
        }
        return false;
    }
}

bool HipSearchExecutor::UpdateChangedSegmentCount(
        std::uint32_t changedSegmentCount) noexcept {
    if (!impl_ || changedSegmentCount == 0u ||
        changedSegmentCount > impl_->configuration.mutationSegments.size()) {
        return false;
    }
    if (impl_->configuration.changedSegmentCount != changedSegmentCount) impl_->ahead.Drop();
    impl_->configuration.changedSegmentCount = changedSegmentCount;
    return true;
}

bool HipSearchExecutor::UpdateConditionConstants(
        const std::vector<SearchConditionConstantUpdate> &updates) noexcept {
    if (!impl_ || !impl_->configuration.orderedAdmission ||
        !impl_->configuration.condition || !impl_->conditionHealthy) return false;
    if (updates.empty()) return true;
    try {
        auto &program = *impl_->configuration.condition;
        std::vector<HipSearchConditionInstruction> staged;
        if (!StageSearchConditionConstants(program.instructions,
                                          program.plainInstructionCount, updates,
                                          HipSearchConditionOpcode::Constant,
                                          HipSearchConditionOpcode::ConstantVector, &staged))
            return false;
        if (hipMemcpy(impl_->condition.Get(), staged.data(),
                       staged.size() * sizeof(staged[0]), hipMemcpyHostToDevice) != hipSuccess) {
            impl_->conditionHealthy = false;
            return false;
        }
        program.instructions.swap(staged);
        return true;
    } catch (...) {
        return false;
    }
}

bool HipSearchExecutor::UpdateConditionTimes(
        double lastImprovementTimeSeconds,
        double lastRestartTimeSeconds) noexcept {
    if (!impl_ || !impl_->configuration.condition ||
        !std::isfinite(lastImprovementTimeSeconds) ||
        !std::isfinite(lastRestartTimeSeconds)) {
        return false;
    }
    impl_->configuration.condition->lastImprovementTimeSeconds =
            lastImprovementTimeSeconds;
    impl_->configuration.condition->lastRestartTimeSeconds =
            lastRestartTimeSeconds;
    return true;
}

std::uint32_t HipSearchExecutor::BatchCapacity() const noexcept {
    return impl_ ? impl_->askedBatchSize : 0u;
}


}  // namespace forevervalidator::simulation
