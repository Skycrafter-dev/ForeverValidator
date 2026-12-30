// What the core kernel is launched with. (Included by cuda_search_executor.cu within its unnamed namespace.)

// A candidate's word 0 (ResumeRecord) if the present kernel has to make its next ticks, up to the one in the other bits: its
// record is some ticks behind.
constexpr std::uint32_t ResumeCold = 0x40000000u;
constexpr std::uint32_t ResumeColdUntil = ResumeCold - 1u;
constexpr bool IsCold(std::uint32_t progress) { return (progress & 0xc0000000u) == ResumeCold; }

constexpr std::uint32_t CoreBlockSize = 32u;
constexpr std::uint32_t CoreWhys = 8u;
// Behind a car's record: the region that its list of triangles is good for, and where the list is (nearlist::Mine).
constexpr std::uint32_t CoreMineWords = sizeof(nearlist::Mine) / 4u;

// What is the same for all cars of a search, in the core kernel's constant memory. One search's at a time: whoever launches
// puts its own there first, if another's are there (LaunchCore).
struct CoreConstants {
    alignas(16) nearlist::Car car;
    alignas(16) nearlist::Answer answer;
    static constexpr std::size_t Room = 60u * 1024u;
    alignas(16) unsigned char configuration[Room];   // CudaPackedStaticConfigurationHeader and its tables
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
    // The cars at hand, 'lanes' of them, from launch to launch: thread t of block k has the car order[32 k + t], so that a warp's
    // are near each other (no order: the car 32 k + t). Their records (ResumeRecord's words, then CoreMineWords),
    // whose attempts they are, and how many of the batch's attempts have been taken.
    std::uint32_t lanes;
    std::uint32_t *resumeWords;
    std::uint32_t *who;
    std::uint32_t *taken;
    const std::uint32_t *order;
    BaselineSnapshots snapshots;
    // the cars that the present kernel has to go on with: how many, then which
    std::uint32_t *cold;
    std::uint32_t *goesOn;   // set when the core itself has more to do
    std::uint32_t *whys;   // CoreWhys of them: how many ticks went there for each reason (cuda_core_tick.cuh: why)
};
static_assert(sizeof(CoreArguments) <= 4096u);
