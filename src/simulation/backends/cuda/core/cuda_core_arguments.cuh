// What the core kernel is launched with. (Included by cuda_search_executor.cu within its unnamed namespace.)

// A candidate's word 0 (ResumeRecord) if the present kernel has to make its next ticks, up to the one in the other bits: its
// record is some ticks behind.
constexpr std::uint32_t ResumeCold = 0x40000000u;
constexpr std::uint32_t ResumeColdUntil = ResumeCold - 1u;
constexpr bool IsCold(std::uint32_t progress) { return (progress & 0xc0000000u) == ResumeCold; }

constexpr std::uint32_t CoreBlockSize = 32u;
constexpr std::uint32_t CoreWhys = 8u;

// What is the same for all cars of a search, in the core kernel's constant memory. One search's at a time: whoever launches
// puts its own there first, if another's are there (LaunchCore).
struct CoreConstants {
    alignas(16) nearlist::Car car;
    alignas(16) nearlist::Answer answer;
    alignas(16) nearlist::Drive drive;
    static constexpr std::size_t Room = 57u * 1024u - 448u;
    alignas(16) unsigned char configuration[Room];   // CudaPackedStaticConfigurationHeader and its tables (for the wide core those that have room)
    alignas(16) nearlist::AnyShapes any;             // (the wide core reads it)
};
static_assert(sizeof(CoreConstants) <= 65536u);

struct CoreArguments {
    const void *scene;
    nearlist::Scene nearScene;
    nearlist::Back *nearBack;
    const CudaCandidateState *branchState;
    const DeviceControlState *mutableBoundaryControls;
    const CudaControlTick *baselineTicks;
    const CudaSearchEvaluatorConfiguration *evaluator;
    const DistanceBounds *distanceBounds;
    // (the wide core's: the conditions, and what they and the programs may read of the search)
    const CudaSearchConditionInstruction *condition;
    std::uint32_t conditionInstructionCount;
    // With race clips: what the forces need of each of the car's sets of numbers with each of its bodies (nearlist::MakeClipDrives).
    const nearlist::Drive *clipDrives;
    std::uint32_t clipBodies;
    CudaRaceScriptLaunch scripts;   // (the core's for maps with scripts)
    double lastImprovementTimeSeconds, lastRestartTimeSeconds, currentTimeSeconds;
    std::uint32_t timelineTickCount;
    std::uint32_t tickDurationMs;
    std::uint32_t prestartDurationMs;
    std::uint32_t evaluationTickCount;
    std::int64_t branchTimeMs;
    std::int64_t mutableFromTimeMs;
    std::int64_t evaluationStartTimeMs;
    std::uint64_t firstCandidateId;
    std::uint32_t candidateCount;
    std::uint32_t eventCapacity;
    DeviceSample *candidateBestSamples;
    std::uint32_t *finishCheckpointTicks;
    const CudaSearchInputEvent *baselineInputs;
    const CudaSearchInputEvent *candidateEvents;
    const std::int32_t *candidateInputValues;
    const std::uint32_t *compactInputOffsets;
    std::uint32_t baselineInputCount;
    bool compactRandomSteeringPipeline;
    bool compactEditPipeline;
    bool sparseMutationPipeline;
    cuda::candidate_events::CoalescedEditStorage candidateEdits;
    sparse_events::Storage sparseCandidateEvents;
    const std::uint32_t *eventCounts;
    DeviceCandidateStatus *statuses;
    const bool *activeCandidates;
    const std::uint32_t *cancellation;
    SliceLimits limits;
    std::uint32_t *running;
    // The cars at hand, 'lanes' of them, and the warps that had their turn: warp k has the cars order[32 k ...], so that they are near
    // each other (no order: the cars 32 k ...). Their records (ResumeRecord's words: CoreRecordAt),
    // whose attempts they are, and how many of the batch's attempts have been taken.
    std::uint32_t lanes;
    std::uint32_t recordWords;
    std::uint32_t *resumeWords;
    std::uint32_t *who;
    std::uint32_t *taken;
    const std::uint32_t *order;
    std::uint32_t *turns;
    std::uint32_t *busy;   // for each warp: it is having its turn
    BaselineSnapshots snapshots;
    // the cars that the present kernel has to go on with: how many, then which
    std::uint32_t *cold;
    std::uint32_t *goesOn;   // set when the core itself has more to do; behind it the rounds of turns so far
    std::uint32_t *whys;   // CoreWhys of them: how many ticks went there for each reason (cuda_core_tick.cuh: why)
};
static_assert(sizeof(CoreArguments) <= 4096u);
