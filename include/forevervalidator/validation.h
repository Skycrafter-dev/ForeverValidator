#ifndef FOREVERVALIDATOR_VALIDATION_H
#define FOREVERVALIDATOR_VALIDATION_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <forevervalidator/finish_time.h>
#include <forevervalidator/result.h>

#define FOREVERVALIDATOR_HAS_SPECULATIVE_TICKING 1

#ifndef FOREVERVALIDATOR_HAS_CUDA
#define FOREVERVALIDATOR_HAS_CUDA 0
#endif
#ifndef FOREVERVALIDATOR_HAS_VULKAN
#define FOREVERVALIDATOR_HAS_VULKAN 0
#endif
#ifndef FOREVERVALIDATOR_HAS_TWIN
#define FOREVERVALIDATOR_HAS_TWIN 0
#endif

namespace forevervalidator {

namespace detail {
struct PhysicsSandboxAssetSourceAccess;
}

struct ByteView {
    const std::byte *data = nullptr;
    std::size_t size = 0u;
    bool IsValid() const noexcept { return data != nullptr || size == 0u; }
};

using AssetBytes = std::vector<std::byte>;

struct ReplayIdentity { std::string name; };

enum class SimulationBackend : std::uint8_t {
    Reference,
    OptimizedCpu,
    Batched,
    SpeculativeTicking,
    Cuda,
    Vulkan,
    Hip,
    // Experimental twin engine (docs/twin/): same observable physics, not
    // bit-exact with FV. Stadium/StadiumCar only. Built with
    // -DFOREVERVALIDATOR_BUILD_TWIN=ON; otherwise it reports TwinNotCompiled.
    Twin,
};

enum class VulkanBackendStatus : std::uint8_t {
    NotCompiled,
    LoaderUnavailable,
    NoDevice,
    UnsupportedDevice,
    InitializationFailed,
    Ready,
};

struct VulkanBackendDiagnostics {
    VulkanBackendStatus status = VulkanBackendStatus::NotCompiled;
    bool exactSearchPhysics = false;
    std::uint32_t apiVersion = 0u;
    std::uint32_t driverVersion = 0u;
    std::uint32_t vendorId = 0u;
    std::uint32_t deviceId = 0u;
    std::uint64_t deviceLocalMemoryBytes = 0u;
    std::uint32_t subgroupSize = 0u;
    std::string deviceName;
    std::string driverName;
    std::string diagnostic;
    std::uint64_t availableDeviceLocalMemoryBytes = 0u;
    bool memoryBudgetAvailable = false;

    bool IsReady() const noexcept {
        return status == VulkanBackendStatus::Ready;
    }

    bool IsSearchReady() const noexcept {
        return IsReady() && exactSearchPhysics;
    }
};

VulkanBackendDiagnostics QueryVulkanBackendDiagnostics() noexcept;

enum class CudaBackendStatus : std::uint8_t {
    NotCompiled,
    RuntimeUnavailable,
    NoDevice,
    UnsupportedDevice,
    InitializationFailed,
    Ready,
};

struct CudaBackendDiagnostics {
    CudaBackendStatus status = CudaBackendStatus::NotCompiled;
    std::int32_t runtimeVersion = 0;
    std::int32_t driverVersion = 0;
    std::int32_t deviceCount = 0;
    std::int32_t selectedDevice = -1;
    std::int32_t computeCapabilityMajor = 0;
    std::int32_t computeCapabilityMinor = 0;
    std::uint64_t totalGlobalMemoryBytes = 0u;
    std::string deviceName;
    std::string diagnostic;

    static bool SupportsComputeCapability(
            std::int32_t major,
            std::int32_t minor) noexcept {
        static_cast<void>(minor);
        return major >= 5;
    }

    bool IsReady() const noexcept {
        return status == CudaBackendStatus::Ready;
    }
};

CudaBackendDiagnostics QueryCudaBackendDiagnostics() noexcept;

enum class HipBackendStatus : std::uint8_t {
    NotCompiled,
    RuntimeUnavailable,
    NoDevice,
    UnsupportedDevice,
    InitializationFailed,
    Ready,
};

struct HipBackendDiagnostics {
    HipBackendStatus status = HipBackendStatus::NotCompiled;
    std::int32_t runtimeVersion = 0;
    std::int32_t driverVersion = 0;
    std::int32_t deviceCount = 0;
    std::int32_t selectedDevice = -1;
    std::int32_t computeCapabilityMajor = 0;
    std::int32_t computeCapabilityMinor = 0;
    std::uint64_t totalGlobalMemoryBytes = 0u;
    std::string deviceName;
    std::string diagnostic;

    static bool SupportsComputeCapability(
            std::int32_t major, std::int32_t minor) noexcept {
        static_cast<void>(minor);
        return major >= 5;
    }

    bool IsReady() const noexcept {
        return status == HipBackendStatus::Ready;
    }
};

HipBackendDiagnostics QueryHipBackendDiagnostics() noexcept;

// Runs the calling thread's HIP work on the strongest graphics card (most
// compute units): HIP's own first card can be the integrated graphics. Call it
// on each thread before its HIP work; nothing without HIP.
void UseStrongestHipDevice() noexcept;

enum class TwinBackendStatus : std::uint8_t {
    NotCompiled,         // built without -DFOREVERVALIDATOR_BUILD_TWIN=ON
    StepNotImplemented,  // compiled, but the twin tick kernel is still a stub
    Ready,
};

struct TwinBackendDiagnostics {
    TwinBackendStatus status = TwinBackendStatus::NotCompiled;
    std::string modelId;      // twin model id (changes with its golden hashes)
    std::string diagnostic;   // what is missing, or how to enable it

    bool IsReady() const noexcept {
        return status == TwinBackendStatus::Ready;
    }
};

TwinBackendDiagnostics QueryTwinBackendDiagnostics() noexcept;

// Substep policy of the twin; part of its model id (docs/twin/design.md §7).
// Only FvSubsteps passes the user's acceptance test (docs/twin/scoreboard.md,
// "Verdict"); the others are opt-in and FAIL it.
enum class TwinPolicy : std::uint8_t {
    FvSubsteps,       // the default: FV's speed-based substep count (passes)
    CappedSubsteps3,  // opt-in, fails the acceptance test: at most 3 substeps
                      // per tick
    ContactSubsteps,  // opt-in, fails the acceptance test: 1 substep unless the
                      // contacts change, then min(n, 3) (FV's n at >= 900 km/h);
                      // it changes trick behaviour (63/82 trick measures kept)
    ContactSubstepsFull,  // opt-in, fails the acceptance test (1257/1260
                          // ticks): 1 substep unless the contacts change over
                          // a speculative substep, then FV's n (design.md §5.1)
};

// Collision stage of the twin (docs/twin/scoreboard.md). Both pass the
// acceptance test with FvSubsteps. FOREVERVALIDATOR_TWIN_COLLIDE, when set,
// overrides this for the whole process (src/twin/isa/tw_collision_choice.h).
enum class TwinCollision : std::uint8_t {
    Noise,  // the default: architect C's stage with the noise-level narrow
            // phase (contacts within float noise of FV's); the fastest
    Exact,  // the reference: B's ExactCollision, FV's contacts bit for bit
};

struct TwinValidationOptions {
    TwinPolicy policy = TwinPolicy::FvSubsteps;
    TwinCollision collision = TwinCollision::Noise;
    // DEBUG ONLY. Runs the twin backend's FV-to-twin hand-off with FV
    // optimized_cpu standing in for the twin after the prestart, so the
    // routing can be tested end to end before the twin tick kernel exists.
    // Reports are then optimized_cpu reports, not twin reports.
    bool debugDelegateToOptimizedCpu = false;
};

struct ValidationOptions {
    std::uint32_t requestedSamples = 0xffffffffu;
    std::uint32_t controlTickMs = 10u;
    // The countdown before the race. A replay whose recorded start shows that
    // its own was some ticks longer or shorter is simulated with that one.
    std::uint32_t validationPrestartMs = 2600u;
    SimulationBackend backend = SimulationBackend::Reference;
    TwinValidationOptions twin{};  // used only by SimulationBackend::Twin
};

enum class ValidationStage : std::uint16_t {
    ContextCreation = 1,
    AssetLoading = 2,
    ReplayDecoding = 3,
    ChallengePreload = 4,
    MapConstruction = 5,
    SimulationStartup = 6,
    SimulationStep = 7,
    Observation = 8,
    ValidationEvaluation = 9,
    Serialization = 10,
};

enum class ValidationErrorCategory : std::uint16_t {
    InvalidInput = 1,
    Allocation = 2,
    Asset = 3,
    Replay = 4,
    Simulation = 5,
    Observation = 6,
    Serialization = 7,
    Internal = 8,
};

enum class ValidationErrorCode : std::uint16_t {
    None = 0,
    InvalidArgument = 1,
    AllocationFailed = 2,
    AssetSourceUnavailable = 3,
    AssetLoadingFailed = 4,
    ReplayDecodingFailed = 5,
    ChallengePreloadFailed = 6,
    SimulationDefinitionFailed = 7,
    SimulationFailed = 8,
    ObservationFailed = 9,
    EvaluationFailed = 10,
    DeterministicExecutionUnavailable = 11,
    SerializationFailed = 12,
    UnexpectedFailure = 13,
    CudaUnavailable = 14,
    CudaInitializationFailed = 15,
    CudaExecutionFailed = 16,
    HipUnavailable = 17,
    HipInitializationFailed = 18,
    HipExecutionFailed = 19,
    TwinUnavailable = 20,
    TwinExecutionFailed = 21,
};

enum class ValidationFailureReason : std::uint16_t {
    None = 0,
    InvalidAssetProvider = 100,
    InvalidAssetIdentifier = 101,
    InvalidAssetSource = 102,
    InvalidValidationContext = 103,
    InvalidValidationRequest = 104,
    EmptyInstalledPackDirectory = 105,
    EmptyReplayPath = 106,
    AllocationFailed = 200,
    AssetProviderFailed = 300,
    RequiredAssetMissing = 301,
    StadiumPackMissing = 302,
    PacklistMissing = 303,
    StadiumPackInvalid = 304,
    DefaultVehicleUnavailable = 305,
    AssetRepositoryUnavailable = 306,
    AssetPathEscapesRoot = 307,
    InstalledPackMissing = 308,
    InstalledPackInvalid = 309,
    UnsupportedMapEnvironmentIdentifier = 310,
    UnsupportedVehicleIdentifier = 311,
    UnsupportedPlayMode = 312,
    ReplayFileOpenFailed = 400,
    ReplayFileLengthInvalid = 401,
    ReplayFileReadFailed = 402,
    ReplayInvalidRequest = 410,
    ReplayInvalidContainer = 411,
    ReplayRootBodyDecompressionFailed = 412,
    ReplayMissingGhostBuffer = 413,
    ReplayMissingInputStream = 414,
    ReplayTooManyInputActions = 415,
    ReplayInvalidGhostMetadata = 416,
    ReplayInvalidInputHeader = 417,
    ReplayInvalidInputActions = 418,
    ReplayInvalidInputEventHeader = 419,
    ReplayInvalidInputEvents = 420,
    ReplayInvalidInputTimeline = 421,
    ReplayMissingGhostState = 422,
    ReplayGhostStateDecompressionFailed = 423,
    ReplayInvalidGhostState = 424,
    ReplayGhostTrajectoryAllocationFailed = 425,
    ReplayMissingEmbeddedChallenge = 426,
    ReplayInvalidEmbeddedChallenge = 427,
    ReplayInvalidMap = 428,
    ChallengeInvalidRequest = 500,
    ChallengeWaterDefinitionFailed = 501,
    ChallengeSceneDefinitionFailed = 502,
    ChallengeConstructionFailed = 503,
    ChallengeStaticSceneFailed = 504,
    ChallengeBlocksMissing = 505,
    SimulationMissingVehicleDefinition = 600,
    SimulationInvalidVehiclePhysics = 601,
    SimulationInvalidInitialParameters = 602,
    SimulationInvalidEnvironment = 603,
    SimulationInvalidMaterials = 604,
    SimulationMissingInput = 700,
    SimulationInvalidPlan = 701,
    SimulationControlPlanInvalidRequest = 702,
    SimulationControlTargetAllocationFailed = 703,
    SimulationControlTargetTimeOutOfRange = 704,
    SimulationControlTargetNonFinite = 705,
    SimulationControlTickReservationFailed = 706,
    SimulationControlTickAllocationFailed = 707,
    SimulationControlTargetMissing = 708,
    SimulationControlOutputMissing = 709,
    SimulationInvalidControlPlan = 710,
    SimulationPhysicsInputInvalid = 711,
    SimulationMapStartUnavailable = 712,
    ObservationAllocationFailed = 713,
    DeterministicExecutionUnavailable = 714,
    DeterministicStateRestoreFailed = 715,
    CudaNotCompiled = 716,
    CudaRuntimeUnavailable = 717,
    CudaDeviceUnavailable = 718,
    CudaDeviceUnsupported = 719,
    CudaInitializationFailed = 720,
    CudaExecutionFailed = 721,
    CudaUnsupportedSimulationScope = 722,
    HipNotCompiled = 723,
    HipRuntimeUnavailable = 724,
    HipDeviceUnavailable = 725,
    HipDeviceUnsupported = 726,
    HipInitializationFailed = 727,
    HipExecutionFailed = 728,
    HipUnsupportedSimulationScope = 729,
    TwinNotCompiled = 730,
    TwinNotImplemented = 731,
    TwinUnsupportedSimulationScope = 732,
    TwinExecutionFailed = 733,
    SerializationFailed = 900,
    UnexpectedFailure = 1000,
};

struct ValidationError {
    ValidationErrorCategory category = ValidationErrorCategory::Internal;
    ValidationErrorCode code = ValidationErrorCode::UnexpectedFailure;
    ValidationStage stage = ValidationStage::ContextCreation;
    ValidationFailureReason reason = ValidationFailureReason::UnexpectedFailure;
    ReplayIdentity replay;
    std::string relatedAsset;
    std::string diagnostic;
};

template<typename T>
using Result = DiscriminatedResult<T, ValidationError>;

struct AssetRequest {
    std::string logicalIdentifier;
};

using AssetProvider =
        std::function<Result<AssetBytes>(const AssetRequest &request)>;

// Gives each block file (Model.Block.Gbx) that the player has for the mod
// TMUnlimiter to `add`, in the order in which the mod finds them. Only asked
// for a map with blocks that no pack of the game has.
using CustomBlockProvider =
        std::function<void(const std::function<void(ByteView file)> &add)>;

// Gives each of the player's map files that holds the map with this identifier
// to `add`, with its path (UTF-8). Only asked for a replay whose recording is not reproduced: versions
// 0.6 and 0.7 of TMUnlimiter store things in the map's own file that the copy
// in a replay has lost.
using MapFileProvider = std::function<void(
        const std::string &mapIdentifier,
        const std::function<void(ByteView file, const std::string &path)>
                &add)>;

// Whether the player has this texture for the blocks of CustomBlockProvider.
// Nothing is simulated differently without it: the blocks look plain.
using BlockTextureCheck = std::function<bool(const std::string &name)>;

bool IsNormalizedAssetIdentifier(std::string_view identifier) noexcept;

enum class ValidationStatus {
    Valid, ValidPrefix, WrongSimulation, IncompleteStandaloneRun,
    RaceCompletionUnavailable, ExpectingCompletedRace, RaceTimeMismatch,
    StuntsScoreMismatch, RespawnCountMismatch,
    RespawnExpectationUnavailable, ObservationError,
    IncompatibleReplayVersion = 11,
    InputUnavailable = 12,
    ScriptedReplay = 13,
};

enum class ValidationOutcome { Invalid, Valid, WrongSimulation, Unavailable, Error };
enum class ObservationError { NonFiniteDistance, ReplayMetadataUnavailable };

enum class ReplayProvenance : std::uint8_t {
    Unmarked,
    Scripted,
};

enum class InputGhostMatch : std::uint8_t {
    Unavailable,
    Match,
    Mismatch,
};

enum class MapEnvironment : std::uint8_t {
    Unknown,
    Alpine,
    Speed,
    Rally,
    Island,
    Coast,
    Bay,
    Stadium,
};

enum class VehicleModel : std::uint8_t {
    Unknown,
    SnowCar,
    DesertCar,
    RallyCar,
    IslandCar,
    CoastCar,
    BayCar,
    StadiumCar,
};

// Which program the world was built as from the map. TMUnlimiter, a mod of the
// running game, builds another world than the game alone from some maps, and a
// recording made with it only repeats there.
enum class MapWorld : std::uint8_t {
    Game,
    TMUnlimiter,
    // As its version 1.3.0.2, whose turned blocks differ in the last digits.
    TMUnlimiter1302,
    // As its version 1.3, which creates the blocks in the opposite order.
    TMUnlimiter13,
    // As its version 2.0 runs a map of an older one.
    TMUnlimiter20,
    // The game's own rules, but in the size that the map says: the game gives
    // every map the size of its decoration, only TMUnlimiter keeps another.
    GameInMapSize,
};

// What TMUnlimiter can put into a map beyond the game's own content.
enum class TMUnlimiterFeature : std::uint8_t {
    ChangedBlocks,      // moved, turned, scaled, without collision, ...
    ChangedDecoration,  // the stadium around the map moved, scaled or hidden
    MovingBlocks,
    CustomBlocks,  // block models that are not the game's
    Triggers,      // clips and triggers that change the car or the world
    Scripts,
    RandomStart,  // the race starts at one of several start lines
    // Their pull depends on when the game drew each frame, which no replay
    // tells. Simulated as if one was drawn right at every tick.
    Magnets,
    // Players on the same server can push each other. A replay holds one car.
    CarCollisions,
    // Scripts that use what no replay stores: keys they switch off, the mouse,
    // or how many frames the player's PC drew. Simulated.
    UnstoredInput,
    Unknown,      // mod data of a version this library does not know
};

enum class PlayMode : std::uint8_t {
    Race,
    Platform,
    Puzzle,
    Crazy,
    Shortcut,
    Stunts,
};

struct Vector3 { float x = 0.0f; float y = 0.0f; float z = 0.0f; };
struct ValidationDeviation {
    std::uint32_t comparisonOrdinal = 0u;
    std::int32_t ghostTimeMs = 0;
    std::int32_t simulationTimeMs = 0;
    float distance = 0.0f;
    Vector3 simulatedPosition;
    Vector3 writePosition;
    Vector3 targetPosition;
};
struct ValidationMetadata {
    MapEnvironment mapEnvironment = MapEnvironment::Unknown;
    VehicleModel vehicleModel = VehicleModel::Unknown;
    std::optional<PlayMode> playMode;
    std::optional<std::uint32_t> expectedStuntsScore;
    std::size_t sampleCount = 0u;
    std::uint32_t samplePeriodMs = 0u;
    std::size_t encodedGhostSampleByteCount = 0u;
    std::size_t encodedGhostStateByteCount = 0u;
    std::int32_t inputDurationMs = 0;
    std::optional<std::int32_t> expectedRaceTimeMs;
    std::optional<std::int32_t> expectedRespawns;
    std::uint32_t requestedSamples = 0u;
    std::size_t expectedSamples = 0u;
    std::size_t actionCount = 0u;
    std::size_t eventCount = 0u;
    ReplayProvenance replayProvenance = ReplayProvenance::Unmarked;
};
struct SimulationOutcome {
    std::optional<bool> raceCompleted;
    std::optional<std::int32_t> raceTimeMs;
    std::optional<FinishTimeEstimate> raceTime;
    std::optional<std::int32_t> stuntsScore;
    std::uint32_t respawnCount = 0u;
};
// What a recording needs, so that it repeats, that the game's own validation
// does not have. Every kind comes at most once.
enum class ValidationCaveatKind : std::uint8_t {
    CountdownLength,  // recordedMs, stockMs
    MapWorld,         // world, version: the map as TMUnlimiter builds it
    MapFile,          // more of the map from the player's own file of it
    RaceClock,        // recordedMs, stockMs: since the map was opened
    RecordingClock,   // recordedMs, stockMs: of a server, as the race starts
    FrameTimes,       // when the recording PC drew frames
    RandomNumbers,    // that the map's scripts drew
    ScriptState,      // that an earlier try left to the map's scripts
    // The blocks that the player placed are taken as the replay has them. The
    // game says neither valid nor invalid of replays on Puzzle maps.
    PuzzleMap,
};

struct ValidationCaveat {
    ValidationCaveatKind kind = ValidationCaveatKind::CountdownLength;
    // Unknown for a clock that only shows to have run for long.
    std::optional<std::uint32_t> recordedMs;
    std::uint32_t stockMs = 0u;
    MapWorld world = MapWorld::Game;
    // Of TMUnlimiter, like "1.3". Empty when it is not known.
    std::string version;
};

// What the file itself shows about why the recorded inputs of a wrong
// simulation do not give the recorded positions.
enum class ValidationCauseKind : std::uint8_t {
    // At atMs the recorded car jumps, without a respawn, back to a state it had
    // before: another program loaded a saved one.
    StateReloaded,
    // At atMs it jumps, without a respawn, to another place, which the game
    // itself does not do.
    PositionWritten,
    // Recorded with `version` of the game, from before its release. The likely
    // cause, not a shown one: nobody can repeat the race with that version.
    OtherGameVersion,
};

struct ValidationCause {
    ValidationCauseKind kind = ValidationCauseKind::StateReloaded;
    std::uint32_t atMs = 0u;
    std::string version;
};

struct ValidationReport {
    ReplayIdentity replay;
    bool valid = false;
    ValidationStatus status = ValidationStatus::Valid;
    ValidationOutcome outcome = ValidationOutcome::Valid;
    // Of a valid replay: what is assumed here and not by the game, which finds
    // the replay invalid when there is any.
    std::vector<ValidationCaveat> caveats;
    std::optional<ValidationCause> cause;
    std::uint32_t measuredSamples = 0u;
    std::uint32_t expectedSamples = 0u;
    std::uint32_t comparedExactGhostStateCount = 0u;
    bool wrongSimulation = false;
    std::optional<ValidationDeviation> firstDivergence;
    std::optional<ValidationDeviation> firstExactDeviation;
    float maxDeviation = 0.0f;
    std::optional<std::int32_t> maxDeviationTimeMs;
    float maxDeviationDistance = 0.0f;
    std::optional<ObservationError> observationError;
    ValidationMetadata metadata;
    SimulationOutcome simulation;
    InputGhostMatch inputGhostMatch = InputGhostMatch::Unavailable;
    // The world that reproduces the recording.
    MapWorld mapWorld = MapWorld::Game;
    // What the map holds that is not simulated: the race runs without it.
    std::vector<TMUnlimiterFeature> notSimulated;
    // The names of its blocks that neither the game's packs nor the player's
    // own block files have: the race runs without them.
    std::vector<std::string> missingBlocks;
    // The map was completed from the player's own file of it (MapFileProvider).
    bool usesPlayerMapFile = false;
};

struct ReplayValidationRequest {
    ByteView replayBytes;
    ReplayIdentity identity;
};

using ReplayValidationAttempt =
        DiscriminatedResult<ValidationReport, ValidationError>;

struct ReplayBatchReport {
    std::vector<ReplayValidationAttempt> attempts;
};

class ValidationContext;

class AssetSource {
public:
    AssetSource(AssetSource &&) noexcept;
    AssetSource &operator=(AssetSource &&) noexcept;
    ~AssetSource();
    AssetSource(const AssetSource &) = delete;
    AssetSource &operator=(const AssetSource &) = delete;
private:
    struct Impl;
    explicit AssetSource(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
    friend Result<AssetSource> CreateAssetSource(
            AssetProvider provider, CustomBlockProvider customBlocks,
            MapFileProvider mapFiles,
            BlockTextureCheck blockTextures) noexcept;
    friend Result<ValidationContext> CreateValidationContext(
            AssetSource source) noexcept;
    friend struct detail::PhysicsSandboxAssetSourceAccess;
};

Result<AssetSource> CreateAssetSource(
        AssetProvider provider,
        CustomBlockProvider customBlocks = {},
        MapFileProvider mapFiles = {},
        BlockTextureCheck blockTextures = {}) noexcept;

class ValidationContext {
public:
    ValidationContext(ValidationContext &&) noexcept;
    ValidationContext &operator=(ValidationContext &&) noexcept;
    ~ValidationContext();
    ValidationContext(const ValidationContext &) = delete;
    ValidationContext &operator=(const ValidationContext &) = delete;
private:
    struct Impl;
    explicit ValidationContext(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
    friend Result<ValidationContext> CreateValidationContext(
            AssetSource source) noexcept;
    friend Result<ValidationReport> ValidateReplay(
            ValidationContext &context, ByteView replayBytes,
            const ReplayIdentity &identity,
            const ValidationOptions &options) noexcept;
    friend Result<ReplayBatchReport> ValidateReplayBatch(
            ValidationContext &context,
            const std::vector<ReplayValidationRequest> &requests,
            const ValidationOptions &options) noexcept;
};

Result<ValidationContext> CreateValidationContext(AssetSource source) noexcept;
Result<ValidationReport> ValidateReplay(
        ValidationContext &context, ByteView replayBytes,
        const ReplayIdentity &identity,
        const ValidationOptions &options = {}) noexcept;
Result<ReplayBatchReport> ValidateReplayBatch(
        ValidationContext &context,
        const std::vector<ReplayValidationRequest> &requests,
        const ValidationOptions &options = {}) noexcept;

const char *ValidationErrorCategoryName(ValidationErrorCategory category) noexcept;
const char *ValidationErrorCodeName(ValidationErrorCode code) noexcept;
const char *ValidationStageName(ValidationStage stage) noexcept;
const char *ValidationFailureReasonName(ValidationFailureReason reason) noexcept;
const char *MapEnvironmentName(MapEnvironment environment) noexcept;
const char *TMUnlimiterFeatureName(TMUnlimiterFeature feature) noexcept;
const char *ValidationCaveatKindName(ValidationCaveatKind kind) noexcept;
const char *ValidationCauseKindName(ValidationCauseKind kind) noexcept;
// What the map of a Replay.Gbx or Challenge.Gbx holds that is not simulated;
// also for a map that cannot be loaded because of it. Empty for another file.
std::vector<TMUnlimiterFeature> TMUnlimiterFeaturesNotSimulated(ByteView file);
const char *VehicleModelName(VehicleModel vehicle) noexcept;
const char *PlayModeName(PlayMode mode) noexcept;
int ValidationErrorExitCode(const ValidationError &error) noexcept;
int ValidationLegacyParserCode(ValidationFailureReason reason) noexcept;
int ValidationLegacySimulationCode(ValidationFailureReason reason) noexcept;
int ValidationLegacyCauseCode(ValidationFailureReason reason) noexcept;

}  // namespace forevervalidator

#endif
