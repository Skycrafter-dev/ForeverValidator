// Generated from src/simulation/backends/cuda/core/cuda_core_arguments.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// What the core kernel is launched with. (Included by hip_search_device.cuh within its unnamed namespace.)

// A candidate's word 0 (ResumeRecord) if the present kernel has to make its next ticks, up to the one in the other bits: its
// record is some ticks behind.
constexpr std::uint32_t ResumeCold = 0x40000000u;
constexpr std::uint32_t ResumeColdUntil = ResumeCold - 1u;
constexpr bool IsCold(std::uint32_t progress) { return (progress & 0xc0000000u) == ResumeCold; }

// Where a record has the car's stunts, with their events' number behind them: as they were when it was saved, and behind that as they are.
constexpr std::uint32_t CoreStuntsAt = SimulationResumeWords<HipCandidatePhysicsState>(), CoreStuntWords = ResumeWords<HipStuntState>() + 1u;
constexpr std::uint32_t CoreStuntsNow = (CoreStuntsAt + CoreStuntWords + 7u) / 8u * 8u;

// A candidate's word 0 as long as another one drives its beginning.
constexpr std::uint32_t ResumeLater = 3u;
constexpr std::uint32_t DrivesAlone = 0xfffffffeu;
constexpr std::uint32_t ForkSlotBits = 20u, ForkTickBits = 24u;

constexpr std::uint32_t CoreBlockSize = 32u;
constexpr std::uint32_t CoreRounds = 10u;   // (with LANE_SAYS: the warps' rounds, the cars in them that went, those that were there, the rounds that began ticks)
constexpr std::uint32_t CoreWhys = 15u, CoreDrove = 7u, CoreWaited = 8u, CoreRefused = 9u;   // (the last three: the ticks that the core made itself, how often a car stopped where the map table had no block, and how often where it never will: such a car waits for a launch that goes by the lists)
constexpr std::uint32_t CoreNearMovers = 14u;   // (ticks that were left because a moving block was near)

// What is the same for all cars of a search, in the core kernel's constant memory. One search's at a time: whoever launches
// puts its own there first, if another's are there (LaunchCore).
struct CoreConstants {
    alignas(16) nearlist::Car car;
    alignas(16) nearlist::Answer answer;
    alignas(16) nearlist::Drive drive;
    static constexpr std::size_t Room = 48u * 1024u;   // (a Stadium map's takes 5 to 8 KB without the texture)
    static constexpr std::size_t ClipRoom = 50u * 1024u;
    union {
        alignas(16) unsigned char configuration[Room];   // HipPackedStaticConfigurationHeader and its tables (CoreConfiguration; for the wide core those that have room)
        alignas(16) unsigned char clips[ClipRoom];       // with race clips in its place: the car's sets of numbers (FillClipCars)
    };
    alignas(16) nearlist::AnyShapes any;             // (the wide core reads it)
    nearlist::ClipCars clipCars;                     // where they are, from 'drive' on
};
static_assert(sizeof(CoreConstants) <= 65536u);

// The core's own copy of a packed configuration: without the textures (128 x 128 pixels, 48 KB a car, which come last and are
// read only on dirt, grass and the like). Those stay where the present kernel has them, at 'there' in the card's memory: their
// sections have no stride, and the offset is an address. Leaves in 'bytes' what the copy has.
inline void CoreConfiguration(std::vector<std::uint64_t> &words, std::size_t &bytes, const void *there) {
    unsigned char *const at = reinterpret_cast<unsigned char *>(words.data());
    HipPackedStaticConfigurationHeader header;
    std::memcpy(&header, at, sizeof header);
    const std::uint32_t setups = std::max(1u, header.raceClips.setupCount);
    for (std::uint32_t i = 0u; i < setups; ++i) {
        const std::size_t own = i * sizeof header;
        std::memcpy(&header, at + own, sizeof header);
        auto &texture = header.fakeContactTextureRgb;
        if (texture.count == 0u) continue;
        bytes = std::min<std::size_t>(bytes, own + texture.offset);
        texture.offset += reinterpret_cast<std::uintptr_t>(there) + own;
        texture.stride = 0u;
        std::memcpy(at + own, &header, sizeof header);
    }
}

// Puts the sets of numbers that race clips give the car (setups headers, and their Drives with each of 'bodies' bodies) into the constant memory,
// each different one once: a car reads its own there by an index. Without room for them they stay in the card's memory (clipCars.table 0).
inline void FillClipCars(CoreConstants &to, const void *headers, const std::vector<nearlist::Drive> &drives, std::uint32_t bodies) {
    using Header = HipPackedStaticConfigurationHeader;
    to.clipCars = {};
    const std::size_t setups = drives.size() / std::max(bodies, 1u), stride = (sizeof(Header) + 15u) / 16u * 16u;
    const std::size_t table = setups * stride, first = (table + drives.size() * sizeof(std::uint32_t) + 15u) / 16u * 16u;
    if (drives.empty() || first > CoreConstants::ClipRoom) return;
    const std::size_t base = reinterpret_cast<const unsigned char *>(to.clips) - reinterpret_cast<const unsigned char *>(&to.drive);
    std::vector<unsigned char> bytes(CoreConstants::ClipRoom);
    std::size_t end = first;
    for (std::size_t i = 0u; i < drives.size(); ++i) {
        std::uint32_t at = 0u;   // (0: the present way)
        if (drives[i].covered != 0u) {
            std::size_t k = first;
            while (k < end && std::memcmp(&bytes[k], &drives[i], sizeof drives[i]) != 0) k += sizeof(nearlist::Drive);
            if (k == end) {
                end += sizeof(nearlist::Drive);
                if (end > bytes.size()) return;
                std::memcpy(&bytes[k], &drives[i], sizeof drives[i]);
            }
            at = static_cast<std::uint32_t>(base + k);
        }
        std::memcpy(&bytes[table + i * sizeof at], &at, sizeof at);
    }
    for (std::size_t i = 0u; i < setups; ++i) std::memcpy(&bytes[i * stride], static_cast<const Header *>(headers) + i, sizeof(Header));   // (what they say of their tables is not true there)
    std::memcpy(to.clips, bytes.data(), bytes.size());
    to.clipCars = {static_cast<std::uint32_t>(base), static_cast<std::uint32_t>(stride), static_cast<std::uint32_t>(base + table), bodies};
    std::memset(static_cast<void *>(&to.drive), 0, sizeof to.drive); to.drive.waterNear = -INFINITY;   // (covered 0: a car that has none of them)
}

// How many ticks a warp of cars makes in its turn, before other cars have theirs, and how many substeps at the least: ticks of
// one or two substeps are too short for what the change of cars costs.
#if !defined(FOREVERVALIDATOR_CORE_TURN)
#define FOREVERVALIDATOR_CORE_TURN 20
#endif
#if !defined(FOREVERVALIDATOR_CORE_ROUNDS)
#define FOREVERVALIDATOR_CORE_ROUNDS 128
#endif

// Attempts that begin alike drive their beginning once (SharedBeginnings). Off: ForeverTAS's settings save 2 to 8 % of the ticks by it (start trick, passes), but a search for a distance ran at 0.80 times
// the speed with it on an RTX 5060, and nothing measured there ran faster.
#if !defined(FOREVERVALIDATOR_SEARCH_SHARES_BEGINNINGS)
#define FOREVERVALIDATOR_SEARCH_SHARES_BEGINNINGS 0
#endif
// Whether all that a search reads of the tick before (car.prev) stays with a car between two ticks and in its record: the members of CopyJudged that
// hip_core_words.inc has as CORE_HOT. The car has it itself then, up to the begin of its next tick.
__host__ __device__ __forceinline__ bool PreviousValuesStay(const HipSearchConditionValue *values, std::uint32_t count) {
    using Value = HipSearchConditionValue;
    for (std::uint32_t i = 0u; i < count && i < HipSearchMaximumPreviousValues; ++i) {
        switch (values[i]) {
        case Value::Position: case Value::Velocity: case Value::LocalVelocity: case Value::AngularVelocity: case Value::BodyAngularVelocity:
        case Value::Yaw: case Value::Pitch: case Value::Roll: case Value::Speed: case Value::LocalSpeed:
        case Value::FreeWheeling: case Value::LateralContact: case Value::Gear: case Value::Rpm: case Value::TurboType:
        case Value::InputSteer: case Value::InputAccelerate: case Value::InputBrake: break;
        default: return false;
        }
    }
    return true;
}

// What the programs of a search read of the car after a tick, besides its race: CopyJudged copies that alone.
enum CoreReads : std::uint32_t {
    ReadsTurned = 1u,   // its turn as a matrix, and how fast it turns
    ReadsVehicle = 2u,  // the vehicle's parts
    ReadsBefore = 4u,   // how it was before the tick
    ReadsPlace = 8u,    // its place, its speed and its turn as a quaternion (any program may; only stunt points do without)
    ReadsAll = 15u
};
inline std::uint32_t ReadsOf(const HipSearchConditionInstruction &instruction) {
    using Op = HipSearchConditionOpcode;
    using Value = HipSearchConditionValue;
    switch (instruction.opcode) {
    case Op::Constant: case Op::ConstantVector: case Op::StuntPoints: case Op::Add: case Op::Subtract: case Op::Multiply: case Op::Divide: case Op::KilometersPerHour: case Op::Degrees:
    case Op::Distance: case Op::Greater: case Op::Less: case Op::GreaterOrEqual: case Op::LessOrEqual: case Op::Equal: case Op::NotEqual: case Op::LogicalAnd: case Op::LogicalOr:
    case Op::Absolute: case Op::SquareRoot: case Op::Round: case Op::Minimum: case Op::Maximum: case Op::TriggerDistance:
    case Op::Previous:   // (from the car, before the tick)
    case Op::TicksAtLeast: case Op::TickAgo: case Op::SumTicks: case Op::MaxTicks: case Op::FirstTick:   // (what they read of a tick are instructions of their own)
        return 0u;
    case Op::TriggerEntryTime: case Op::TriggerEntrySpeed: return ReadsBefore;
    case Op::CarTriggerDistance: return ReadsVehicle;
    case Op::WheelShapeDistance: return ReadsVehicle | ReadsTurned;
    case Op::Scalar: case Op::Vector: break;
    default: return ReadsAll;
    }
    switch (instruction.value) {
    case Value::Position: case Value::Velocity: case Value::Speed: case Value::Yaw: case Value::Pitch: case Value::Roll:
    case Value::Iterations: case Value::LastImprovementTime: case Value::LastRestartTime: case Value::CurrentTime: case Value::RaceTime:
    case Value::CheckpointCount: case Value::CompletedLaps: case Value::MapCheckpoints: case Value::MapLaps: return 0u;
    case Value::LocalVelocity: case Value::LocalSpeed: case Value::AngularVelocity: case Value::BodyAngularVelocity: return ReadsTurned;
    case Value::PreviousPosition: case Value::PreviousVelocity: case Value::PreviousLocalVelocity: case Value::PreviousAngularVelocity: case Value::PreviousYaw: case Value::PreviousPitch:
    case Value::PreviousRoll: case Value::PreviousSpeed: case Value::PreviousLocalSpeed: case Value::PreviousBodyAngularVelocity: return ReadsBefore;
    case Value::FreeWheeling: case Value::LateralContact: case Value::Sliding: case Value::Gear: case Value::Rpm: case Value::TurningRate: case Value::TurboType: case Value::TurboBoostFactor:
    case Value::WheelGroundContact0: case Value::WheelGroundContact1: case Value::WheelGroundContact2: case Value::WheelGroundContact3:
    case Value::WheelSliding0: case Value::WheelSliding1: case Value::WheelSliding2: case Value::WheelSliding3:
    case Value::WheelSurface0: case Value::WheelSurface1: case Value::WheelSurface2: case Value::WheelSurface3:
    case Value::InputSteer: case Value::InputAccelerate: case Value::InputBrake: case Value::Burnout: case Value::BurnoutPhase: return ReadsVehicle;
    default: return ReadsAll;
    }
}

struct CoreArguments {
    const void *scene;
    nearlist::Scene nearScene;
    nearlist::Back *nearBack;
    nearlist::MapTable map;   // (bricks null: this launch goes by the lists. Apart from the scene: the kernel that has the lists alone is not to carry it)
    const HipCandidateState *branchState;
    const DeviceControlState *mutableBoundaryControls;
    const HipControlTick *baselineTicks;
    const HipSearchEvaluatorConfiguration *evaluator;
    const DistanceBounds *distanceBounds;
    // (the wide core's: the conditions, and what they and the programs may read of the search)
    const HipSearchConditionInstruction *condition;
    std::uint32_t conditionInstructionCount;
    bool stunts;
    std::uint32_t reads;   // CoreReads
    // With race clips: what the forces need of each of the car's sets of numbers with each of its bodies (nearlist::MakeClipDrives).
    const nearlist::Drive *clipDrives;
    std::uint32_t clipBodies;
    const nearlist::Kind *kinds;   // (null: its shapes are the same with all of them)
    HipRaceScriptLaunch scripts;   // (the core's for maps with scripts)
    HipSizedCar *sizes;   // (null unless they change the car's size)
    std::uint32_t kindCount, launch;   // (of 'kinds'; the number of this launch, for 'sizes')
    double lastImprovementTimeSeconds, lastRestartTimeSeconds, currentTimeSeconds;
    // Programs that read the latest ticks: each candidate's experimental::TemporalHistory, and behind it the same as it was when the car's
    // record was written, for a tick that has to be made again ('temporalStride' words for the two; none: null).
    std::uint64_t *temporalWords;
    bool betterOnly;   // an attempt's best has to be right only where it beats the one that the batch began with (candidateBestSamples[0])
    std::uint32_t temporalStride;
    std::uint32_t timelineTickCount;
    std::uint32_t tickDurationMs;
    std::uint32_t prestartDurationMs;
    std::uint32_t evaluationTickCount;
    std::int64_t branchTimeMs;
    std::int64_t mutableFromTimeMs;
    std::int64_t evaluationStartTimeMs;
    std::uint64_t firstCandidateId;
    std::uint32_t beginsAt;   // so many cars of a warp that wait for their next tick begin it, while others are within theirs still (32: they all wait for the last one; FOREVERVALIDATOR_CORE_BEGINS_AT)
    std::uint32_t turnTicks, turnRounds;   // a warp stays together for so many ticks and rounds at least (FOREVERVALIDATOR_CORE_TURN, _ROUNDS)
    std::uint32_t candidateCount;
    std::uint32_t eventCapacity;
    DeviceSample *candidateBestSamples;
    std::uint32_t *finishCheckpointTicks;
    HipCandidatePhysicsState *finishCheckpointStates;
    const HipSearchInputEvent *baselineInputs;
    const HipSearchInputEvent *candidateEvents;
    const std::int32_t *candidateInputValues;
    const std::uint32_t *compactInputOffsets;
    std::uint32_t baselineInputCount;
    bool compactRandomSteeringPipeline;
    bool compactEditPipeline;
    bool sparseMutationPipeline;
    hip::candidate_events::CoalescedEditStorage candidateEdits;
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
    std::uint32_t *taken, *more;
    const std::uint32_t *order;
    std::uint32_t *turns;
    const std::uint32_t *warps;   // how many of them this round has: the first ones of the order
    std::uint32_t *busy;   // for each warp: lowest bit: it is having its turn; above: the round of its last one
    BaselineSnapshots snapshots;
    // the cars that the present kernel has to go on with: how many, then which
    std::uint32_t *cold;
    std::uint32_t *goesOn;   // set when the core itself has more to do; behind it the rounds of turns so far
    // Attempts that begin with another's record, in the tick from which they do something else (SharedBeginnings; none: null). forks: the leaving car's
    // number, the tick and the other's number (ForkSlotBits, ForkTickBits), sorted. The records go into lanes of their own (freeLanes: SharedBeginnings), which have
    // ResumeLater in their word 0 as long as no car has them; an attempt for which there is none left drives alone: it is behind the batch's in 'alone', more[0] of them, of which more[1] have begun.
    const std::uint64_t *forks;
    std::uint32_t *firstForks;   // for each attempt: its next one
    std::uint32_t *parents;   // (none: UINT32_MAX; DrivesAlone)
    std::uint32_t *freeLanes, *alone;
    std::uint32_t *drivers;
    bool *driving;
    std::uint32_t *whys;   // CoreWhys of them: how many ticks went there for each reason (hip_core_tick.cuh: why)
    // With blocks that move (the wide core's; none: 0): a car whose place is so near one of their boxes leaves so many ticks to the present
    // kernel, which knows them, and all of its ticks if that is as many as the attempt has.
    const nearlist::MoverBox *movers;   // (nearlist::MoverRows)
    std::uint32_t moverCount, moverTicks;
    std::uint32_t moverFirstMs, moverStepMs, moverRows;
    float moverReach;
    const nearlist::MovedSurface *movedSurfaces;   // (null: the core cannot touch them)
    const HipSceneSurfacePlace *movedPlaces;
    std::uint32_t movedCount;
    bool movedTriggers;   // (some of them are triggers)
    bool distancesLater;   // (DistancesLater)
    hip::finish::Refinement *finishRefinements;   // (null: the refinement's kernel measures every finish)
    unsigned long long *finishBests;               // (EarlierFinishes)
};
__device__ __forceinline__ bool HasForks(const CoreArguments &a) { return FOREVERVALIDATOR_SEARCH_SHARES_BEGINNINGS != 0 && a.forks != nullptr; }
static_assert(sizeof(CoreArguments) <= 4096u);
