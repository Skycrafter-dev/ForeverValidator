// What the core kernel is launched with. (Included by cuda_search_executor.cu within its unnamed namespace.)

// A candidate's word 0 (ResumeRecord) if the present kernel has to make its next ticks, up to the one in the other bits: its
// record is some ticks behind.
constexpr std::uint32_t ResumeCold = 0x40000000u;
constexpr std::uint32_t ResumeColdUntil = ResumeCold - 1u;
constexpr bool IsCold(std::uint32_t progress) { return (progress & 0xc0000000u) == ResumeCold; }

constexpr std::uint32_t CoreBlockSize = 32u;

struct CoreArguments {
    const void *scene;
    const CudaPackedStaticConfigurationHeader *configuration;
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
    std::uint32_t *resumeWords;
    CandidatePool pool;
    BaselineSnapshots snapshots;
    // the candidates that the present kernel has to go on with: how many, then which
    std::uint32_t *cold;
    nearlist::Car car;
};
static_assert(sizeof(CoreArguments) <= 4096u);
