#ifndef FOREVERVALIDATOR_EXPERIMENTAL_PHYSICS_SANDBOX_H
#define FOREVERVALIDATOR_EXPERIMENTAL_PHYSICS_SANDBOX_H

// This API is experimental. It may change without compatibility guarantees.

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include <forevervalidator/experimental/gate_entry.h>
#include <forevervalidator/experimental/pose_secondary.h>
#include <forevervalidator/input_state.h>
#include <forevervalidator/validation.h>

namespace forevervalidator::experimental {

namespace static_scene_test {
struct PhysicsSandboxStaticSceneTestAccess;
}
namespace cuda_test {
struct PhysicsSandboxCudaTestAccess;
}
namespace twin_test {
struct PhysicsSandboxTwinTestAccess;
}

class PhysicsSandboxCudaSearchSession;

enum class PhysicsSandboxErrorCode : std::uint8_t {
    InvalidSandbox,
    InvalidRequest,
    ReplayLoadingFailed,
    MapLoadingFailed,
    SimulationFailed,
    IncompatibleState,
    AllocationFailed,
    UnexpectedFailure,
};

struct PhysicsSandboxError {
    PhysicsSandboxErrorCode code = PhysicsSandboxErrorCode::UnexpectedFailure;
    ValidationError validationError{};
    std::string diagnostic;
};

template<typename T>
using PhysicsSandboxResult =
        DiscriminatedResult<T, PhysicsSandboxError>;

enum class PhysicsSandboxTimelineMode : std::uint8_t {
    RecordedReplay,
    Canonical,
};

struct PhysicsSandboxOptions {
    SimulationBackend backend = SimulationBackend::Reference;
    std::uint32_t tickDurationMs = 10u;
    // The countdown before the race. A replay whose recorded start shows that
    // its own was some ticks longer or shorter is simulated with that one.
    std::uint32_t prestartDurationMs = 2600u;
    PhysicsSandboxTimelineMode timelineMode =
            PhysicsSandboxTimelineMode::RecordedReplay;
    // Required in canonical mode and unset in recorded-replay mode.
    std::optional<std::uint32_t> simulationHorizonMs;
    // Canonical mode: the race's validation seed (a replay records one; a
    // standalone challenge has 0). Unset keeps the scenario's own.
    std::optional<std::uint32_t> validationSeed;
    // Each tick's state lists the car's pose at the tick's contact checks
    // (PhysicsSandboxStateView::contactChecks; CPU backends).
    bool recordContactChecks = false;
    // The world to build the map as. Unset takes the one that reproduces the
    // replay's recording. A map without one is recognised as TMUnlimiter does.
    std::optional<MapWorld> mapWorld;
};

enum class PhysicsSandboxInputAction : std::uint8_t {
    Unmapped,
    Accelerate,
    Gas,
    Brake,
    Steer,
    SteerLeft,
    SteerRight,
    RaceRunning,
    FinishLine,
    Respawn,
    // Only for the scripts of a TMUnlimiter map: a replay of any other map has
    // these keys as Unmapped.
    Horn,
    TMUnlimiterKey1,
    TMUnlimiterKey2,
};

enum class PhysicsSandboxInputValueKind : std::uint8_t {
    None,
    Switch,
    Analog,
};

enum class PhysicsSandboxSwitchState : std::uint8_t {
    Released,
    Pressed,
    NonCanonicalActive,
};

struct PhysicsSandboxInputValue {
    PhysicsSandboxInputValueKind kind = PhysicsSandboxInputValueKind::None;
    PhysicsSandboxSwitchState switchState =
            PhysicsSandboxSwitchState::Released;
    AnalogInputState analog = 0;
};

struct PhysicsSandboxInputEvent {
    std::int32_t timeMs = 0;
    PhysicsSandboxInputAction action = PhysicsSandboxInputAction::Unmapped;
    PhysicsSandboxInputValue value{};
};

struct PhysicsSandboxCarState {
    float rotationX = 0.0f;
    float rotationY = 0.0f;
    float rotationZ = 0.0f;
    float rotationW = 1.0f;
    Vector3 position{};
    Vector3 linearSpeed{};
    Vector3 angularSpeed{};
    Vector3 force{};
    Vector3 torque{};

    // Vehicle signals consumed by the public race-camera controllers. These
    // are exposed with the simulated car state so callers can reproduce the
    // game's airborne, turbo, and gear-transition camera behavior without
    // depending on engine-private vehicle structures.
    float signedSpeed = 0.0f;
    float turbo = 0.0f;
    float cameraFlightTransition = 0.0f;
    bool burning = false;
    bool gearChanged = false;
    std::array<bool, 4> wheelContact{{true, true, true, true}};
    std::array<bool, 4> wheelHasSurface{{true, true, true, true}};
    Vector3 cameraSupportUp{0.0f, 1.0f, 0.0f};

    // Script-visible vehicle state. These values mirror the condition
    // vocabulary exposed by TMInterface rather than camera presentation.
    Vector3 localSpeed{};
    bool freeWheeling = false;
    bool lateralContact = false;
    bool sliding = false;
    std::int32_t gear = 0;
    float rpm = 0.0f;
    float turningRate = 0.0f;
    std::uint32_t turboType = 0u;
    float turboBoostFactor = 0.0f;
    // 0 none, 1 spinning, 2 donut, 3 fading out.
    std::uint32_t burnoutPhase = 0u;
    std::array<bool, 4> wheelSliding{{false, false, false, false}};
    std::array<std::uint16_t, 4> wheelSurface{{0u, 0u, 0u, 0u}};
};

struct PhysicsSandboxCollisionTriangle {
    Vector3 a{};
    Vector3 b{};
    Vector3 c{};
    // The surface material (EPlugSurfaceMaterialId, 28 = NotCollidable);
    // kPhysicsSandboxUnknownMaterial where the surface names none.
    std::uint8_t material = 0xffu;
    // Part of a block's helper: what the map editor shows of a block (a
    // checkpoint's arrow and frame), never shown in a race.
    bool helper = false;
    // The scene's block motion that moves it (-1: it stays); its corners are
    // where the map places it.
    std::int32_t blockMotion = -1;
};

inline constexpr std::uint8_t kPhysicsSandboxUnknownMaterial = 0xffu;

struct PhysicsSandboxEllipsoid {
    float rotationX = 0.0f;
    float rotationY = 0.0f;
    float rotationZ = 0.0f;
    float rotationW = 1.0f;
    Vector3 position{};
    Vector3 radii{};
    // Stays round when the car changes its size
    // (PhysicsSandboxContactCheck::carScale).
    bool sphere = false;
};

struct PhysicsSandboxVector2 {
    float x = 0.0f;
    float y = 0.0f;
};

struct PhysicsSandboxVector4 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 0.0f;
};

struct PhysicsSandboxTransform {
    Vector3 basisX{1.0f, 0.0f, 0.0f};
    Vector3 basisY{0.0f, 1.0f, 0.0f};
    Vector3 basisZ{0.0f, 0.0f, 1.0f};
    Vector3 translation{};
};

// A wheel's collision shape: its pose on the car's body (its suspension's),
// an ellipsoid centred on the translation with its radii along the basis
// vectors (a sphere's radius on all three); radii 0 for a wheel the car
// doesn't have. experimental/ellipsoid_distance.h measures to it.
struct PhysicsSandboxWheelShape {
    PhysicsSandboxTransform onBody{};
    Vector3 radii{};
};

enum class PhysicsSandboxScenePurpose : std::uint8_t {
    Environment,
    PlacedBlock,
    SubMobil,
    Clip,
    Helper,
    CheckpointTrigger,
    DedicatedInitialCollision,
    Pylon,
    Decoration,
    Terrain,
    Generated,
};

enum class PhysicsSandboxRenderLayer : std::uint8_t {
    World,
    Background,
};

struct PhysicsSandboxRenderProvenance {
    std::string blockName;
    std::string collection;
    std::string descriptorPath;
    std::string sceneObjectId;
    std::optional<std::uint64_t> placementIdentity;
    std::optional<std::uint32_t> blockInstanceId;
    std::optional<std::uint32_t> variant;
    std::uint32_t componentIndex = 0u;
    bool authored = false;
};

struct PhysicsSandboxRenderVertex {
    Vector3 position{};
    Vector3 normal{0.0f, 1.0f, 0.0f};
    PhysicsSandboxVector4 tangent{1.0f, 0.0f, 0.0f, 1.0f};
    PhysicsSandboxVector4 color{1.0f, 1.0f, 1.0f, 1.0f};
    PhysicsSandboxVector2 uv0{};
    PhysicsSandboxVector2 uv1{};
};

struct PhysicsSandboxRenderSubset {
    std::uint32_t indexOffset = 0u;
    std::uint32_t indexCount = 0u;
    std::uint32_t materialSlot = 0u;
};

struct PhysicsSandboxRenderMesh {
    std::uint64_t id = 0u;
    std::vector<PhysicsSandboxRenderVertex> vertices;
    std::vector<std::uint32_t> indices;
    std::vector<PhysicsSandboxRenderSubset> subsets;
    Vector3 boundsMin{};
    Vector3 boundsMax{};
    bool hasNormals = false;
    bool hasTangents = false;
    bool hasVertexColors = false;
    bool hasUv0 = false;
    bool hasUv1 = false;
};

struct PhysicsSandboxMaterialBitmap {
    std::string samplerName;
    std::string sourcePath;
    std::uint32_t bitmapClassId = 0u;
    std::uint32_t renderClassId = 0u;
};

struct PhysicsSandboxRenderMaterial {
    std::uint64_t id = 0u;
    std::string sourcePath;
    std::string modelPath;
    std::string shaderPath;
    std::vector<PhysicsSandboxMaterialBitmap> bitmaps;
    std::uint32_t shaderFlags = 0u;
    std::uint8_t surfaceMaterialId = 0u;
    bool water = false;
    bool cubeMap = false;
    bool renderTarget = false;
};

struct PhysicsSandboxRenderInstance {
    std::uint64_t id = 0u;
    std::uint32_t meshIndex = 0u;
    std::uint32_t materialIndex = 0u;
    PhysicsSandboxTransform worldTransform{};
    PhysicsSandboxRenderProvenance provenance{};
    PhysicsSandboxScenePurpose purpose =
            PhysicsSandboxScenePurpose::Environment;
    PhysicsSandboxRenderLayer renderLayer =
            PhysicsSandboxRenderLayer::World;
    std::uint32_t lodLevel = 0u;
    float lodFarDistance = 0.0f;
    bool visible = true;
    bool castsShadows = true;
};

enum class PhysicsSandboxRenderDiagnosticCode : std::uint8_t {
    MissingUv,
    MissingNormal,
    MissingTangent,
    MissingMaterial,
    UnsupportedVisual,
    InvalidTopology,
    CollisionOnlyObjectSkipped,
};

struct PhysicsSandboxRenderDiagnostic {
    PhysicsSandboxRenderDiagnosticCode code =
            PhysicsSandboxRenderDiagnosticCode::UnsupportedVisual;
    std::string message;
    PhysicsSandboxRenderProvenance provenance{};
};

struct PhysicsSandboxRenderScene {
    std::vector<PhysicsSandboxRenderMesh> meshes;
    std::vector<PhysicsSandboxRenderMaterial> materials;
    std::vector<PhysicsSandboxRenderInstance> instances;
    std::vector<PhysicsSandboxRenderDiagnostic> diagnostics;
};

using PhysicsSandboxRenderSceneHandle =
        std::shared_ptr<const PhysicsSandboxRenderScene>;

enum class PhysicsSandboxCheckpointTriggerRole : std::uint8_t {
    Checkpoint,
    Finish,
    StartFinish,
};

// A checkpoint or finish trigger: the collision surface the car touches to
// pass it, in world space. checkpointSlot is a checkpoint's map slot, as in
// PhysicsSandboxAcceptedCheckpointEvent (unused for finishes).
struct PhysicsSandboxCheckpointTrigger {
    PhysicsSandboxCheckpointTriggerRole role =
            PhysicsSandboxCheckpointTriggerRole::Checkpoint;
    std::uint32_t checkpointSlot = 0u;
    std::vector<PhysicsSandboxCollisionTriangle> triangles;
    std::int32_t blockMotion = -1;  // as its triangles'
};

// A part of a block that moves through keys (TMUnlimiter 2.0).
struct PhysicsSandboxBlockMotion {
    struct Key {
        std::uint32_t timeMs = 0u;
        Vector3 position{};
        Vector3 angles{};  // radians
    };
    std::vector<Key> keys;
    std::uint32_t wave = 0u;
    // The block's place, which the keys move it from, and the part's.
    PhysicsSandboxTransform blockTransform{};
    PhysicsSandboxTransform restTransform{};
};

// What the race reads from the map besides its world: the environments,
// the car, the play mode and how the race ends.
struct PhysicsSandboxRaceRules {
    MapEnvironment mapEnvironment = MapEnvironment::Unknown;
    MapEnvironment decorationEnvironment = MapEnvironment::Unknown;
    VehicleModel vehicleModel = VehicleModel::Unknown;
    PlayMode playMode = PlayMode::Race;
    bool lapRace = false;
    // The laps to finish (1 unless lapRace).
    std::uint32_t requiredLaps = 1u;
    // A stunts race's time limit; 0 in the other modes.
    std::uint32_t stuntsTimeLimitMs = 0u;
    // The world the map is built as, on every backend.
    MapWorld mapWorld = MapWorld::Game;
    // The clips and triggers of the map that change the car, as a number that
    // differs when they do; 0 without any.
    std::uint64_t carChanges = 0u;
    // What the map holds that is not simulated: the race runs without it.
    std::vector<TMUnlimiterFeature> notSimulated;
    // The names of its blocks that neither the game's packs nor the player's
    // own block files have: the race runs without them.
    std::vector<std::string> missingBlocks;
    // The textures of its blocks that the player does not have: only what is
    // drawn is plain there (BlockTextureCheck).
    std::vector<std::string> missingTextures;
    // The map was completed from the player's own file of it (MapFileProvider).
    bool usesPlayerMapFile = false;
    // Its path (UTF-8) then. A viewer of the map has to read this file.
    std::string playerMapFile;
    // The map as it was built: a number that differs when a block is missing
    // or another one stands there, and is the same on every system.
    std::uint64_t mapFingerprint = 0u;
};

bool operator==(const PhysicsSandboxRaceRules &a,
                const PhysicsSandboxRaceRules &b) noexcept;
inline bool operator!=(const PhysicsSandboxRaceRules &a,
                       const PhysicsSandboxRaceRules &b) noexcept {
    return !(a == b);
}

// TMUnlimiter runs a map's clips and moves its blocks once per frame, on a
// clock that a replay does not store: what the replay's ghost shows of it.
// A few members tell how the race started, on any map.
struct PhysicsSandboxRecordedFrames {
    // What the race's clock showed when the race started; none where nothing
    // of the race depends on it, and without a recording.
    std::optional<std::uint32_t> clockAtStartMs;
    // For each clip the car started, how many ticks later it began.
    std::vector<std::uint8_t> clipStartDelays;
    // Race times of the ticks, in order, that were not their frame's last.
    std::vector<std::int32_t> ticksWithoutFrame;
    // Race times of the ticks, in order, after which more than one frame was
    // drawn: an entry for each further one.
    std::vector<std::int32_t> ticksWithMoreFrames;
    // Driven with version 2.0.0 or 2.0.1 of TMUnlimiter, which took the car's
    // body for one on the ground whenever it was worked out again.
    bool bodyAsOnGround = false;
    // The random numbers that the map's scripts got, as far as the recording
    // tells them.
    std::vector<std::uint16_t> scriptDraws;
    // The memory that the try before left to the map's scripts; empty when
    // they have the values from the map's loading.
    std::vector<std::uint32_t> scriptStart;
    // The start line that the car starts from.
    std::uint32_t startLine = 0u;
    // The keys for the map's scripts that the player used before the race
    // started (times below 0): the countdown is always driven with them.
    std::vector<PhysicsSandboxInputEvent> countdownInputs;
    // How long the race's countdown took; 0: as long as usual
    // (PhysicsSandboxOptions::prestartDurationMs).
    std::uint32_t countdownMs = 0u;
};

// A car that a TMUnlimiter map can put in place of the race's own, as
// PhysicsSandboxSceneView has that one.
struct PhysicsSandboxOtherCar {
    VehicleModel model = VehicleModel::Unknown;
    std::vector<PhysicsSandboxEllipsoid> carEllipsoids;
    std::array<std::int32_t, 4> carWheelShapes{{-1, -1, -1, -1}};
    float engineRevsMaximum = 0.0f;
};

struct PhysicsSandboxSceneView {
    // The parts of the map that move, on a clock that starts with the race
    // (blockClockWaitsForStart) or runs on from recordedFrames' (see
    // BlockMotionTransform).
    std::vector<PhysicsSandboxBlockMotion> blockMotions;
    bool blockClockWaitsForStart = false;
    std::vector<PhysicsSandboxCollisionTriangle> collisionTriangles;
    // Car-local: the car's collision shapes at rest.
    std::vector<PhysicsSandboxEllipsoid> carEllipsoids;
    // Which of them is each wheel's (front left, front right, rear left,
    // rear right; -1 none).
    std::array<std::int32_t, 4> carWheelShapes{{-1, -1, -1, -1}};
    std::vector<PhysicsSandboxCheckpointTrigger> checkpointTriggers;
    PhysicsSandboxRaceRules raceRules;
    PhysicsSandboxRecordedFrames recordedFrames;
    // The car's engine at full revs: the most PhysicsSandboxCarState::rpm
    // reaches (its tuning's engine input maximum).
    float engineRevsMaximum = 0.0f;
    std::vector<PhysicsSandboxOtherCar> otherCars;
};

// The clock of the scene's moving blocks after the tick at a race time
// (negative in the countdown). A state of the race has its own: PhysicsSandboxStateView's
// blockClockMs also knows the ticks after which no frame was drawn.
std::uint32_t BlockMotionClock(const PhysicsSandboxSceneView &scene,
                               std::int32_t raceTimeMs) noexcept;
// What takes the motion's triangles from where the map places them to where
// they are when the clock shows this time.
PhysicsSandboxTransform BlockMotionTransform(
        const PhysicsSandboxBlockMotion &motion,
        std::uint32_t clockMs) noexcept;

struct PhysicsSandboxAcceptedCheckpointEvent {
    std::uint32_t checkpointSlot = 0u;
    std::uint32_t checkpointIndex = 0u;
    std::uint64_t lap = 1u;
    std::uint64_t eventIndex = 0u;
    std::uint64_t tick = 0u;
    std::uint64_t timeMs = 0u;
    bool finish = false;
};

// Where one contact check looked for the car: its body (as
// PhysicsSandboxCarState's pose) and each of its collision shapes
// (PhysicsSandboxSceneView::carEllipsoids, in that order) in world space,
// the wheels where their suspension and steering had them. A shape's
// ellipsoid is centred on its transform's translation.
struct PhysicsSandboxContactCheck {
    Vector3 position{};
    float rotationX = 0.0f;
    float rotationY = 0.0f;
    float rotationZ = 0.0f;
    float rotationW = 1.0f;
    // How many times as large the car is as carEllipsoids has it, along its x,
    // y and z: a TMUnlimiter map can change its size during the race. A shape's
    // position is multiplied by it, and its radii too (radii.x by x, however
    // the shape is turned); all radii of a sphere by the largest of the three.
    Vector3 carScale{1.0f, 1.0f, 1.0f};
    // PhysicsSandboxStateView::blockClockMs then: a check meets the blocks
    // where the tick before left them.
    std::uint32_t blockClockMs = 0u;
    // PhysicsSandboxStateView::carNumber at the check.
    std::uint32_t carNumber = 0u;
    std::vector<PhysicsSandboxTransform> shapes;
};

struct PhysicsSandboxStateView {
    std::uint64_t tick = 0u;
    std::uint64_t timeMs = 0u;
    std::uint64_t durationMs = 0u;
    MapEnvironment mapEnvironment = MapEnvironment::Unknown;
    VehicleModel vehicleModel = VehicleModel::Unknown;
    std::optional<PlayMode> playMode;
    PhysicsSandboxCarState car{};
    float accelerate = 0.0f;
    float brake = 0.0f;
    float steering = 0.0f;
    std::uint32_t checkpointsCollected = 0u;
    std::uint32_t checkpointsTotal = 0u;
    // Checkpoints taken in the current lap: their count, and their map slots
    // as bits (slot n is bit n % 32 of word n / 32). CPU backends.
    std::uint32_t currentLapCheckpoints = 0u;
    std::array<std::uint32_t, 32> passedCheckpointSlots{};
    std::uint32_t completedLaps = 0u;
    std::uint32_t totalLaps = 1u;
    bool raceCompleted = false;
    // A script of the map gave up: the attempt is over without a finish, and
    // this state and all later ones count for nothing. The game starts the
    // race again there.
    bool raceGivenUp = false;
    std::optional<std::uint32_t> finishTimeMs;
    std::optional<FinishTimeEstimate> finishTime;
    std::uint32_t respawnCount = 0u;
    std::optional<std::uint32_t> stuntsScore;
    // Accepted CPU checkpoint/finish events from the latest tick only. GPU
    // backends do not expose this journal; AdvanceTicks(n) exposes the last tick.
    std::vector<PhysicsSandboxAcceptedCheckpointEvent> acceptedCheckpointEvents;
    // With PhysicsSandboxOptions::recordContactChecks, the latest tick's
    // contact checks: at each (sub)step the physics moves the car ahead,
    // then looks for its contacts (triggers included) there, then responds.
    // The state's pose is the tick's end, where none was looked for.
    std::vector<PhysicsSandboxContactCheck> contactChecks;
    // At the tick's end: the car's body (its rotation as the physics holds
    // it, its position) and the wheels' collision shapes on it (front left,
    // front right, rear left, rear right). CPU backends.
    PhysicsSandboxTransform body{};
    std::array<PhysicsSandboxWheelShape, 4> wheelShapes{};
    // The car's size as PhysicsSandboxContactCheck::carScale, 1 unless a
    // TMUnlimiter map changed it. The wheel shapes have it. CPU backends.
    Vector3 carScale{1.0f, 1.0f, 1.0f};
    // The clock of the scene's moving blocks (BlockMotionTransform).
    std::uint32_t blockClockMs = 0u;
    // The car in the race: 0 its own, else one more than its number in
    // PhysicsSandboxSceneView::otherCars. CPU backends.
    std::uint32_t carNumber = 0u;
};

struct PhysicsSandboxCudaModifierWindow {
    std::int64_t minimumTimeMs = 0;
    std::int64_t maximumTimeMs = 0;
    std::uint32_t seed = 0u;
};

struct PhysicsSandboxCudaRandomSteeringModifier {
    PhysicsSandboxCudaModifierWindow window{};
};

struct PhysicsSandboxCudaExistingEventModifier {
    PhysicsSandboxCudaModifierWindow window{};
    std::uint32_t minimumCount = 0u;
    std::uint32_t maximumCount = 0u;
    std::int64_t maximumTimeShiftMs = 0;
    bool absoluteSteering = false;
    AnalogInputState steeringDeltaMinimum = 0;
    AnalogInputState steeringDeltaMaximum = 0;
    AnalogInputState steeringAbsoluteMinimum = kAnalogInputMinimum;
    AnalogInputState steeringAbsoluteMaximum = kAnalogInputMaximum;
    bool toggleAccelerate = false;
    bool toggleBrake = false;
};

struct PhysicsSandboxCudaSmoothSteeringModifier {
    PhysicsSandboxCudaModifierWindow window{};
    std::uint32_t deformationCount = 0u;
    std::int64_t radiusMs = 0;
    AnalogInputState amplitudeMinimum = 0;
    AnalogInputState amplitudeMaximum = 0;
};

struct PhysicsSandboxCudaInsertionChannel {
    bool enabled = false;
    std::uint32_t minimumCount = 0u;
    std::uint32_t maximumCount = 0u;
    std::int64_t maximumHoldMs = 0;
};

struct PhysicsSandboxCudaInputInsertionModifier {
    PhysicsSandboxCudaModifierWindow window{};
    PhysicsSandboxCudaInsertionChannel steering{};
    PhysicsSandboxCudaInsertionChannel accelerate{};
    PhysicsSandboxCudaInsertionChannel brake{};
    bool steeringOffset = false;
    AnalogInputState steeringAbsoluteMinimum = kAnalogInputMinimum;
    AnalogInputState steeringAbsoluteMaximum = kAnalogInputMaximum;
    AnalogInputState steeringOffsetMinimum = 0;
    AnalogInputState steeringOffsetMaximum = 0;
    // Whole-tick lower bound; zero preserves the legacy hold draws.
    std::int64_t steeringMinimumHoldMs = 0;
};

struct PhysicsSandboxCudaDeletionChannel {
    bool enabled = false;
    std::uint32_t maximumCount = 0u;
};

struct PhysicsSandboxCudaInputDeletionModifier {
    PhysicsSandboxCudaModifierWindow window{};
    PhysicsSandboxCudaDeletionChannel steering{};
    PhysicsSandboxCudaDeletionChannel accelerate{};
    PhysicsSandboxCudaDeletionChannel brake{};
};

using PhysicsSandboxCudaModifier = std::variant<
        PhysicsSandboxCudaRandomSteeringModifier,
        PhysicsSandboxCudaExistingEventModifier,
        PhysicsSandboxCudaSmoothSteeringModifier,
        PhysicsSandboxCudaInputInsertionModifier,
        PhysicsSandboxCudaInputDeletionModifier>;

struct PhysicsSandboxCudaVector3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

struct PhysicsSandboxCudaVelocityEvaluator {
    bool projected = false;
    bool alignmentEnabled = false;
    PhysicsSandboxCudaVector3 direction{};
    double minimumAlignment = -1.0;
    // The direction from the car towards point, every tick, instead.
    bool towardsPoint = false;
    PhysicsSandboxCudaVector3 point{};
    std::uint32_t holdTicks = 1u;
    double holdAllowedDrop = 0.0;  // fraction of the first tick's magnitude
};

struct PhysicsSandboxCudaPointEvaluator {
    PhysicsSandboxCudaVector3 target{};
};

struct PhysicsSandboxCudaPoseEvaluator {
    PhysicsSandboxCudaVector3 targetPosition{};
    double targetRotationX = 0.0;
    double targetRotationY = 0.0;
    double targetRotationZ = 0.0;
    double targetRotationW = 1.0;
    double rotationWeight = 0.5;
    // World x, y, z; then yaw, pitch, roll (a rotation vector in the
    // target's axes). 1 counts an axis fully.
    std::array<double, 6> axisWeights{{1.0, 1.0, 1.0, 1.0, 1.0, 1.0}};
    // By default every tick is ranked only by weighted pose error.
    pose_secondary::Mode secondaryMode = pose_secondary::Mode::Off;
    double secondaryTolerance = 0.0;
};

struct PhysicsSandboxCudaVolumeEntryEvaluator {
    PhysicsSandboxCudaVector3 minimum{};
    PhysicsSandboxCudaVector3 maximum{};
    // Scores the speed at entry (higher is better) instead of its time.
    bool entrySpeed = false;
};

// A simple polygon extruded along the selected plane's positive normal.
// Polygon points use x/y as plane coordinates; z is unused.
struct PhysicsSandboxCudaCustomVolumeEntryEvaluator {
    enum class Plane : std::uint32_t { XY, XZ, YZ };
    Plane plane = Plane::XZ;
    PhysicsSandboxCudaVector3 origin{};
    double depth = 1.0;
    std::vector<PhysicsSandboxCudaVector3> polygon;
    bool entrySpeed = false;
    // Turned about its origin: the plane and its normal are those of its own
    // x, y and z axes, given here in the world (orthogonal unit vectors).
    bool turned = false;
    std::array<PhysicsSandboxCudaVector3, 3> axes{{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
};

// Distance from the car's collision shapes to a checkpoint or the finish,
// picked with the selectors of PhysicsSandboxCudaCheckpointEvaluator. A
// candidate that reaches it scores the tick time it does; one that does not
// scores 1e12 + 1e6 per checkpoint still to come before it + its closest
// distance in metres (to the slot's trigger, or with any slot to the
// nearest checkpoint not taken yet this lap). Lower is better. CUDA, HIP.
// An around-walls table and the lock its users take to read or fill it.
struct PhysicsSandboxAroundWallsTable {
    std::mutex mutex;
    std::vector<std::uint8_t> bytes;
};

struct PhysicsSandboxCudaDistanceEvaluator {
    bool finish = false;
    std::uint32_t checkpointIndex = 0u;
    std::uint32_t lap = 1u;
    std::optional<std::uint32_t> checkpointSlot;
    std::uint64_t eventIndex = 0u;
    // Around walls: one table per target trigger (around_walls_table.h),
    // in the order the map lists the triggers; empty measures straight.
    // There is none (null) to a trigger that moves: that way is straight.
    // Shared with the caller: the corners a search fills on demand stay
    // filled in it for the next searches.
    std::vector<std::shared_ptr<PhysicsSandboxAroundWallsTable>> aroundWalls;
};

struct PhysicsSandboxCudaStuntPointsEvaluator {};

struct PhysicsSandboxCudaFinishTimeEvaluator {};

// Scores the first evaluated tick on which the search conditions hold (its
// public simulation time) and stops that candidate there. Earlier is better
// unless maximize is set.
struct PhysicsSandboxCudaConditionTimeEvaluator {
    bool maximize = false;
};

// Minimizes the tick at which the selected checkpoint or finish is accepted,
// using the same selectors as acceptedCheckpointEvents. checkpointIndex is
// the zero-based ordinal within the lap (ignored for the finish), lap is
// one-based, and eventIndex 0 means any. CUDA and HIP. When several ordinary
// checkpoints are accepted in one tick, only the last one's map slot is
// known, so a slot-restricted selector does not match the earlier ones.
struct PhysicsSandboxCudaCheckpointEvaluator {
    bool finish = false;
    std::uint32_t checkpointIndex = 0u;
    std::uint32_t lap = 1u;
    std::optional<std::uint32_t> checkpointSlot;
    std::uint64_t eventIndex = 0u;
};

struct PhysicsSandboxCudaConditionInstruction;

enum class PhysicsSandboxCudaScriptedObjectiveKind : std::uint32_t {
    Min,
    Max,
    Target,
};

struct PhysicsSandboxCudaScriptedObjective {
    PhysicsSandboxCudaScriptedObjectiveKind kind =
            PhysicsSandboxCudaScriptedObjectiveKind::Max;
    double target = 0.0;
    std::vector<PhysicsSandboxCudaConditionInstruction> instructions;
};

struct PhysicsSandboxCudaScriptedEvaluator {
    std::vector<PhysicsSandboxCudaScriptedObjective> objectives;
};

// The Gates target (gate_entry.h). Lower is better: a crossing of the last
// gate within its limits scores its time, a miss (soft) above
// gate_entry::kMissScoreBase. Approximate physics on the processor for now.
struct PhysicsSandboxCudaGateEntryEvaluator {
    std::vector<gate_entry::Gate> gates;   // 1 to 32
    bool soft = true;
    double yawWeight = 0.5;
    double speedWeight = 0.5;
};

using PhysicsSandboxCudaEvaluator = std::variant<
        PhysicsSandboxCudaVelocityEvaluator,
        PhysicsSandboxCudaPointEvaluator,
        PhysicsSandboxCudaPoseEvaluator,
        PhysicsSandboxCudaVolumeEntryEvaluator,
        PhysicsSandboxCudaStuntPointsEvaluator,
        PhysicsSandboxCudaFinishTimeEvaluator,
        PhysicsSandboxCudaScriptedEvaluator,
        PhysicsSandboxCudaConditionTimeEvaluator,
        PhysicsSandboxCudaCheckpointEvaluator,
        PhysicsSandboxCudaCustomVolumeEntryEvaluator,
        PhysicsSandboxCudaDistanceEvaluator,
        PhysicsSandboxCudaGateEntryEvaluator>;

struct PhysicsSandboxCudaSearchIncumbent {
    bool mutation = false;
    std::optional<std::uint64_t> candidateId;
    std::size_t mutationCount = 0u;
    std::uint32_t evaluationTick = 0u;
    double score = 0.0;
    double timeMs = 0.0;
    double detail0 = 0.0;
    double detail1 = 0.0;
    bool preciseFinish = false;
    std::vector<double> objectiveScores;
    std::vector<double> metricValues;
};

enum class PhysicsSandboxCudaConditionOpcode : std::uint32_t {
    Constant,
    ConstantVector,
    Scalar,
    Vector,
    Add,
    Subtract,
    Multiply,
    Divide,
    KilometersPerHour,
    Degrees,
    Distance,
    Greater,
    Less,
    GreaterOrEqual,
    LessOrEqual,
    Equal,
    LogicalAnd,
    NotEqual,
    LogicalOr,
    // abs(x), sqrt(x), round(x) (halves away from zero), min(a, b), max(a, b)
    Absolute,
    SquareRoot,
    Round,
    Minimum,
    Maximum,
    // The point on top of the stack (a vector) replaced by its distance to
    // the collision shape of the wheel the instruction's value names
    // (WheelShape0..3), where the car is (experimental/ellipsoid_distance.h:
    // below 0 inside it). No value without that wheel. The search puts the
    // car's radii for it in x, y, z.
    WheelShapeDistance,
    // The value the instruction names (one number: a car, wheel or input
    // value; the body's have their Previous* values) as the previous tick
    // left it. On a GPU a search reads at most
    // PhysicsSandboxCudaMaximumPreviousValues different ones.
    Previous,
    // Push the current car's collision-shape clearance (overlap is zero). x is -2
    // (finish), -1 (nearest checkpoint), or the zero-based checkpoint slot.
    CarTriggerDistance,
    // Live points after the current Stunts tick. Invalid (not zero) on
    // other map modes and where the judge has no native Stunts sample.
    StuntPoints,
    // Reads of the latest 10 ms ticks, this one included. Each is followed by
    // the z instructions of its own one-number expression, which does not read
    // the search's clock; that expression is evaluated on every tick, and its
    // latest 32 results are kept per attempt. The expression may have such
    // reads in it: theirs are the answers of the tick it is evaluated on. At
    // most 8 of them in all the programs of a search, inner ones counted;
    // value is Position (the search puts its place there). No value until
    // every tick it looks at had one.
    // Whether at least x of the last y ticks (1 <= x <= y <= 32) were not 0.
    TicksAtLeast,
    // The value x ticks ago (0..31; y = x + 1).
    TickAgo,
    // The sum and the largest of the last x ticks' values (1..32; y = x).
    SumTicks,
    MaxTicks,
    // Scripted targets only, and like the reads above (one of the 8, its own
    // expression in the z instructions after it; x = y = 1): 1 on the first
    // tick since the target's window started where that expression has a value
    // that is not 0, and 0 on every other tick, the later ones where it is
    // true again included.
    FirstTick,
    // Scripted targets only: a box or a shape of the map, whose numbers are in
    // the program too (experimental/trigger_zone.h says where).
    // On the tick whose step takes the car's position into it from outside,
    // the race time (s) and the car's speed (m/s) at the point of that step
    // where it gets in; 0 on every other tick.
    TriggerEntryTime,
    TriggerEntrySpeed,
    // The point on top of the stack (a vector) replaced by its distance to the
    // zone, 0 inside it.
    TriggerDistance,
};

inline constexpr std::uint32_t PhysicsSandboxCudaMaximumPreviousValues = 32u;

enum class PhysicsSandboxCudaConditionValue : std::uint32_t {
    Position,
    PreviousPosition,
    Velocity,
    PreviousVelocity,
    LocalVelocity,
    PreviousLocalVelocity,
    AngularVelocity,
    PreviousAngularVelocity,
    Yaw,
    Pitch,
    Roll,
    PreviousYaw,
    PreviousPitch,
    PreviousRoll,
    Speed,
    PreviousSpeed,
    LocalSpeed,
    PreviousLocalSpeed,
    FreeWheeling,
    LateralContact,
    Sliding,
    Gear,
    Rpm,
    TurningRate,
    TurboType,
    TurboBoostFactor,
    WheelGroundContact0,
    WheelGroundContact1,
    WheelGroundContact2,
    WheelGroundContact3,
    WheelSliding0,
    WheelSliding1,
    WheelSliding2,
    WheelSliding3,
    WheelSurface0,
    WheelSurface1,
    WheelSurface2,
    WheelSurface3,
    Iterations,
    LastImprovementTime,
    LastRestartTime,
    CurrentTime,
    CheckpointCount,
    CompletedLaps,
    // The tick's inputs as the car takes them (steering in script units,
    // -65536..65536; accelerate and brake 0..1), the race time (s), and the
    // map's checkpoints per lap and laps to finish.
    InputSteer,
    InputAccelerate,
    InputBrake,
    RaceTime,
    MapCheckpoints,
    MapLaps,
    // 1 during a burnout, any phase; the phase (0 none, 1 spinning, 2 donut,
    // 3 fading out).
    Burnout,
    BurnoutPhase,
    // The wheels' collision shapes (front left, front right, rear left,
    // rear right), for WheelShapeDistance only.
    WheelShape0,
    WheelShape1,
    WheelShape2,
    WheelShape3,
    // Append only: shared native/room wire IDs for world angular speed in body axes.
    BodyAngularVelocity,
    PreviousBodyAngularVelocity,
};

// Exact native condition values at a newly accepted scoring tick. The
// underlying engine reads its own values, including derived angular fields.
struct PhysicsSandboxCudaScoringReading {
    PhysicsSandboxCudaConditionValue source = PhysicsSandboxCudaConditionValue::Speed;
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    bool vector = false;
};

struct PhysicsSandboxCudaConditionConstantUpdate {
    std::uint32_t instruction = 0u;
    double x = 0.0, y = 0.0, z = 0.0;
};

struct PhysicsSandboxCudaConditionInstruction {
    PhysicsSandboxCudaConditionOpcode opcode =
            PhysicsSandboxCudaConditionOpcode::Constant;
    PhysicsSandboxCudaConditionValue value =
            PhysicsSandboxCudaConditionValue::Speed;
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

// A rule over a stretch of the race (ForeverTAS's `always 2-4.5:` and
// `once 2-4.5:`), checked on every tick whose race time is in fromMs..toMs
// (both included): `always` must hold on each of them, `once` on at least
// one. A run that fails one has no score.
struct PhysicsSandboxCudaConditionWindow {
    bool once = false;
    std::int64_t fromMs = 0;
    std::int64_t toMs = 0;
    std::vector<PhysicsSandboxCudaConditionInstruction> instructions;
};

inline constexpr std::size_t PhysicsSandboxCudaMaximumConditionWindows = 16u;

struct PhysicsSandboxCudaConditionProgram {
    std::vector<PhysicsSandboxCudaConditionInstruction> instructions;
    double lastImprovementTimeSeconds = 0.0;
    double lastRestartTimeSeconds = 0.0;
    std::vector<PhysicsSandboxCudaConditionWindow> windows;
    // The base run's ticks before the first one a search simulates: the
    // `once` rules they met (bits by index). (An `always` rule they fail
    // leaves nothing to search.)
    std::uint32_t windowsMetBefore = 0u;
};

struct PhysicsSandboxCudaMutationSegment {
    std::int64_t minimumTimeMs = 0;
    std::int64_t maximumTimeMs = 0;
};

// Runs the search on CPU threads with the twin engine instead of a GPU
// (docs/twin/m13-search.md). Needs a loaded optimized-CPU sandbox and a
// build with FOREVERVALIDATOR_HAS_TWIN. Same configuration, same candidates
// for the same seeds, same batch results as the GPU backends.
struct PhysicsSandboxTwinSearchOptions {
    // Worker threads; 0 = hardware concurrency. The FV delegate below runs
    // on one thread (FV's game random sequence is process-global).
    std::uint32_t threads = 0u;
    TwinPolicy policy = TwinPolicy::FvSubsteps;          // others fail the acceptance test
    TwinCollision collision = TwinCollision::Noise;      // Exact: the reference stage
    // DEBUG ONLY, until the twin tick exists: candidates are simulated on
    // FV optimized_cpu instead of the twin, through the same loop.
    bool debugDelegateToOptimizedCpu = false;
    // No longer read: the search runs the twin path whatever
    // twin::QueryTwinEngine().stepImplemented says (it describes another step).
    bool debugAllowUnfinishedEngine = false;
    // Re-simulate every new best on FV reference (metrics.winnerVerified*).
    bool verifyWinners = true;
    // The candidates' physics on the GPU (the twin's GPU engine; needs a build
    // with FOREVERVALIDATOR_BUILD_TWIN_GPU) instead of CPU threads. The same
    // results bit for bit. FOREVERVALIDATOR_TWIN_SEARCH_ENGINE=gpu sets it too.
    bool gpu = false;
    // Twin path: a candidate starts from the baseline's state before its first
    // changed control, the shared prefix judged from the baseline's per-tick
    // states (same results bit for bit; false: every candidate from the branch).
    bool branchAtFirstChange = true;
};

struct PhysicsSandboxCudaSearchConfiguration {
    std::uint32_t maximumBatchSize = 1u;
    std::int64_t earliestMutationTimeMs = 0;
    std::int64_t evaluationStartTimeMs = 0;
    std::int64_t evaluationEndTimeMs = 0;
    std::vector<PhysicsSandboxCudaModifier> modifiers;
    PhysicsSandboxCudaEvaluator evaluator =
            PhysicsSandboxCudaFinishTimeEvaluator{};
    std::optional<PhysicsSandboxCudaConditionProgram> condition;
    // Retains the original materialization path for exact differential tests.
    bool useLegacyMutationPipelineForTesting = false;
    // ForeverTAS resolves improved runs on its optimized CPU worker. Other
    // callers retain the compatible CUDA winner-state capture by default.
    bool captureBestState = true;
    // Seeds a recreated session with an already verified baseline incumbent.
    std::optional<PhysicsSandboxCudaSearchIncumbent> incumbent;
    // Inclusive, ordered, non-overlapping tick ranges. Empty keeps flat search.
    std::vector<PhysicsSandboxCudaMutationSegment> mutationSegments;
    std::uint32_t changedSegmentCount = 1u;
    // Set to search on the CPU with the twin engine (the sandbox must be
    // optimized-CPU); unset keeps the sandbox's GPU backend.
    std::optional<PhysicsSandboxTwinSearchOptions> twin;
    // CUDA/HIP: about how long one GPU launch may run (ms; 0: one launch
    // runs every candidate's whole timeline). Each launch then runs the
    // candidates on until that long has passed and the next resumes them,
    // with the same results: a display sharing the GPU waits for a launch to
    // end, and a driver resets a GPU that one holds too long (Windows: 2 s).
    double launchMilliseconds = 0.0;
    // For tests: every launch runs the candidates this many ticks instead.
    std::uint32_t launchTicksForTesting = 0u;
    // Accept the first improving candidate in ID order. Any remaining IDs
    // are speculative and must be submitted again after updating the judge.
    bool orderedAdmission = false;
    // 0, or the caller may promote a baseline only before a candidate whose
    // ID is a multiple of this. Approximate physics then computes no batch
    // past such an ID before it is asked for, and none from an old baseline.
    std::uint64_t candidatesPerBaseline = 0u;
    // Current car fields only (no clocks, previous-tick values or geometry).
    // Empty disables capture. The result uses the same order as this request.
    std::vector<PhysicsSandboxCudaConditionValue> scoringReadFields;
};

// An opaque in-process runtime clone. States are not serializable and are not
// compatible across ForeverValidator builds.
class PhysicsSandboxState {
public:
    PhysicsSandboxState(const PhysicsSandboxState &);
    PhysicsSandboxState &operator=(const PhysicsSandboxState &);
    PhysicsSandboxState(PhysicsSandboxState &&) noexcept;
    PhysicsSandboxState &operator=(PhysicsSandboxState &&) noexcept;
    ~PhysicsSandboxState();

    const PhysicsSandboxStateView &View() const noexcept;

private:
    struct Impl;
    explicit PhysicsSandboxState(std::shared_ptr<const Impl> impl);
    std::shared_ptr<const Impl> impl_;
    friend class PhysicsSandbox;
    friend class PhysicsSandboxCudaSearchSession;
    friend struct twin_test::PhysicsSandboxTwinTestAccess;
};

struct PhysicsSandboxCudaSearchMetrics {
    std::uint64_t residentDeviceBytes = 0u;
    std::uint64_t mutationDeviceBytes = 0u;
    std::uint64_t candidateInputDeviceBytes = 0u;
    std::uint64_t mutationScratchDeviceBytes = 0u;
    // Winner-selection storage only; independent of the evaluation window.
    std::uint64_t winnerSelectionDeviceBytes = 0u;
    std::uint64_t hostToDeviceBytes = 0u;
    std::uint64_t deviceToHostBytes = 0u;
    double kernelMilliseconds = 0.0;
    double scoreInitializationKernelMilliseconds = 0.0;
    double mutationKernelMilliseconds = 0.0;
    double simulationKernelMilliseconds = 0.0;
    double finishRefinementKernelMilliseconds = 0.0;
    double winnerKernelMilliseconds = 0.0;
    double winnerReductionKernelMilliseconds = 0.0;
    double winnerStateCaptureKernelMilliseconds = 0.0;
    double finalizationKernelMilliseconds = 0.0;
    // The simulation's launches (slices, launchMilliseconds) and the batch's
    // longest launch (ms; the whole batch's kernels when the backend does not
    // measure them one by one).
    std::uint32_t simulationLaunches = 0u;
    double longestLaunchMilliseconds = 0.0;
    // Around walls: times the batch ran again after filling the corners it
    // needed (its time includes those runs and fills).
    std::uint32_t aroundWallsReruns = 0u;
    std::uint32_t simulationThreadsPerBlock = 0u;
    std::uint32_t simulationRegistersPerThread = 0u;
    std::uint64_t simulationLocalBytesPerThread = 0u;
    std::uint32_t simulationActiveBlocksPerMultiprocessor = 0u;
    double simulationTheoreticalOccupancy = 0.0;
    // Conservative reservation bound, excluding fixed shared scene buffers.
    // Zero means the backend requires measured capacity-growth estimates.
    std::uint64_t reservationBytesPerCandidate = 0u;
    // How residentDeviceBytes grows with the session's batch capacity (exact
    // physics on CUDA and HIP; else 0, not told): so much for each candidate,
    // and scratch memory for each lane. A session has as many lanes as
    // candidates (in whole blocks), but no more than mostLanes.
    std::uint64_t bytesPerCandidate = 0u;
    std::uint64_t bytesPerLane = 0u;
    // Device memory beside the session's own (a table of the map) that it gives
    // up when its batch grows and finds too little.
    std::uint64_t releasableBytes = 0u;
    // What the session holds on the card with a capacity of 1, 2, 4 ...
    // candidates (0: not told). It grows in place: only the difference is
    // needed, where both do not fit.
    std::array<std::uint64_t, 24> sessionBytes{};
    std::uint32_t lanes = 0u;
    std::uint32_t mostLanes = 0u;
    // Twin CPU search only (zero on GPU backends): thread-summed host time
    // per stage, simulated ticks, and the FV re-check of a new best.
    double hostGenerationMilliseconds = 0.0;
    double hostPhysicsMilliseconds = 0.0;
    double hostEvaluationMilliseconds = 0.0;
    double hostSelectionMilliseconds = 0.0;
    double hostVerificationMilliseconds = 0.0;
    std::uint32_t hostThreads = 0u;
    std::uint64_t hostSimulatedTicks = 0u;
    std::uint64_t hostSharedPrefixTicks = 0u;  // judged from the baseline's states, not simulated
    bool winnerVerified = false;
    bool winnerVerificationMatched = false;
    double winnerVerifiedScore = 0.0;
};

struct PhysicsSandboxCudaSearchBatch {
    std::uint64_t firstCandidateId = 0u;
    double evaluationCurrentTimeSeconds = 0.0;
    std::uint32_t candidateCount = 0u;
    // The logical prefix consumed by the judge. Evaluated candidates and
    // evaluator calls also account for physical work done on a stale suffix.
    std::uint32_t admittedCandidateCount = 0u;
    std::uint32_t evaluatedCandidateCount = 0u;
    std::uint64_t evaluatorCalls = 0u;
    std::uint64_t totalMutationCount = 0u;
    // Candidate-level incumbent improvements in logical candidate order.
    std::uint64_t mutationImprovementCount = 0u;
    bool cancelled = false;
    bool bestChanged = false;
    bool bestValid = false;
    bool bestIsMutation = false;
    std::optional<std::uint64_t> bestCandidateId;
    std::size_t bestMutationCount = 0u;
    std::uint32_t bestEvaluationTick = 0u;
    double bestScore = 0.0;
    double bestTimeMs = 0.0;
    double bestDetail0 = 0.0;
    double bestDetail1 = 0.0;
    std::vector<double> bestObjectiveScores;
    std::vector<double> bestMetricValues;
    PhysicsSandboxStateView bestState{};
    std::vector<PhysicsSandboxInputEvent> bestInputs;
    std::optional<PhysicsSandboxState> bestSnapshot;
    PhysicsSandboxCudaSearchMetrics metrics{};
    // Present on a new winner only, including the initial baseline.
    std::vector<PhysicsSandboxCudaScoringReading> bestScoringReadings;
};

// Ticks that ran back to back, for a caller that looks at each of them but
// only at what is at hand while the car drives on: that is much faster than
// a state after every tick.
class PhysicsSandboxTicks {
public:
    PhysicsSandboxTicks() noexcept;
    PhysicsSandboxTicks(PhysicsSandboxTicks &&) noexcept;
    PhysicsSandboxTicks &operator=(PhysicsSandboxTicks &&) noexcept;
    ~PhysicsSandboxTicks();

    std::size_t Size() const noexcept;
    // Whether the ticks to come keep the car's condition, too (a little
    // slower). Read then also puts these into a state: the car's freeWheeling,
    // lateralContact, sliding, gear, rpm, turningRate, turboType,
    // turboBoostFactor, burnoutPhase, wheelContact, wheelSliding and
    // wheelSurface, and stuntsScore.
    void KeepCarCondition(bool keeps);
    // The same for wheelShapes and blockClockMs.
    void KeepWheelShapes(bool keeps);
    // Puts into a state what the tick has of it: tick, timeMs, the car's
    // position, rotation, linearSpeed, angularSpeed, force, torque and
    // localSpeed, body, accelerate, brake, steering, checkpointsCollected,
    // checkpointsTotal, currentLapCheckpoints, completedLaps, totalLaps,
    // raceCompleted, raceGivenUp, finishTimeMs, finishTime, respawnCount,
    // carNumber, carScale and acceptedCheckpointEvents. The rest of the state stays as it is.
    void Read(std::size_t index, PhysicsSandboxStateView &state) const;
    // How many of the ticks from first until last pass without any
    // acceptedCheckpointEvents and before the race is over, one after the
    // other.
    std::size_t QuietTicks(std::size_t first, std::size_t last) const noexcept;
    // Only the car's position and linearSpeed. False where the race was
    // over by then, completed or given up, or there is no such tick.
    bool ReadCar(std::size_t index, Vector3 &position,
                 Vector3 &linearSpeed) const noexcept;

private:
    friend class PhysicsSandbox;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class PhysicsSandbox {
public:
    PhysicsSandbox(PhysicsSandbox &&) noexcept;
    PhysicsSandbox &operator=(PhysicsSandbox &&) noexcept;
    ~PhysicsSandbox();
    PhysicsSandbox(const PhysicsSandbox &) = delete;
    PhysicsSandbox &operator=(const PhysicsSandbox &) = delete;

    SimulationBackend Backend() const noexcept;
    PhysicsSandboxResult<PhysicsSandboxStateView> LoadReplay(
            ByteView replayBytes,
            const ReplayIdentity &identity) noexcept;
    // Loads either a replay or a standalone Challenge.Gbx as a scenario.
    // Standalone challenges are valid only with the canonical timeline mode.
    PhysicsSandboxResult<PhysicsSandboxStateView> LoadScenario(
            ByteView scenarioBytes,
            const ReplayIdentity &identity) noexcept;
    PhysicsSandboxResult<std::string> ReadMapName()
            const noexcept;
    PhysicsSandboxResult<std::vector<PhysicsSandboxInputEvent>> ReadInputs()
            const noexcept;
    PhysicsSandboxResult<std::size_t> ReplaceInputs(
            std::vector<PhysicsSandboxInputEvent> events) noexcept;
    PhysicsSandboxResult<std::size_t> ReplaceInputWindow(
            std::int64_t minimumTimeMs,
            std::int64_t maximumTimeMs,
            std::vector<PhysicsSandboxInputEvent> events) noexcept;
    PhysicsSandboxResult<PhysicsSandboxStateView> SetSimulationHorizonMs(
            std::uint32_t simulationHorizonMs) noexcept;
    // PhysicsSandboxOptions::recordContactChecks, from the next tick on
    // (copies made with Clone inherit it).
    void SetRecordContactChecks(bool record) noexcept;
    // Working out PhysicsSandboxStateView::finishTime takes many times as long
    // as a tick. A finish known to be later than this (as finishTime's upper
    // bound) goes without from the next tick on: finishTime is missing, and
    // finishTimeMs is the tick's. None works out every one, as at first (also
    // in copies made with Clone).
    void SetLatestFinishTimeNs(std::optional<std::uint64_t> latestNs) noexcept;
    // The same into a view that may hold an earlier state, whose memory is
    // used again. Gives its race time; after a failure the view is anything.
    PhysicsSandboxResult<std::uint64_t> AdvanceTicks(
            std::uint32_t count, PhysicsSandboxStateView &state) noexcept;
    // The same with each of the ticks, on a CPU backend. The sandbox is at
    // the last one, as if they had run without being looked at.
    PhysicsSandboxResult<std::uint64_t> AdvanceTicks(
            std::uint32_t count, PhysicsSandboxTicks &ticks) noexcept;
    PhysicsSandboxResult<PhysicsSandboxStateView> AdvanceTicks(
            std::uint32_t count) noexcept;
    PhysicsSandboxResult<PhysicsSandboxState> CaptureState() const noexcept;
    PhysicsSandboxResult<PhysicsSandboxStateView> RestoreState(
            const PhysicsSandboxState &state) noexcept;
    PhysicsSandboxResult<PhysicsSandboxStateView> ReadState() const noexcept;
    PhysicsSandboxResult<PhysicsSandboxRenderSceneHandle> ReadRenderScene()
            const noexcept;
    PhysicsSandboxResult<PhysicsSandboxSceneView> ReadScene() const noexcept;
    // The game's static collision segment query (the race cameras' cast):
    // the fraction along start..end of the first face the segment enters
    // (one-sided meshes and spheres). None without a loaded race.
    std::optional<float> IntersectStaticSegment(
            const Vector3 &start, const Vector3 &end) const noexcept;

private:
    struct Impl;
    PhysicsSandboxResult<PhysicsSandboxStateView> LoadScenarioFile(
            ByteView scenarioBytes,
            const ReplayIdentity &identity,
            bool acceptStandaloneChallenge) noexcept;
    explicit PhysicsSandbox(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
    friend PhysicsSandboxResult<PhysicsSandbox> CreatePhysicsSandbox(
            AssetSource source,
            const PhysicsSandboxOptions &options) noexcept;
    friend PhysicsSandboxResult<PhysicsSandbox> ClonePhysicsSandbox(
            const PhysicsSandbox &source) noexcept;
    friend PhysicsSandboxResult<PhysicsSandbox> ClonePhysicsSandbox(
            const PhysicsSandbox &source, SimulationBackend backend) noexcept;
    friend std::vector<PhysicsSandboxResult<PhysicsSandboxStateView>>
            AdvancePhysicsSandboxes(
                    const std::vector<PhysicsSandbox *> &sandboxes,
                    std::uint32_t count) noexcept;
    friend struct static_scene_test::PhysicsSandboxStaticSceneTestAccess;
    friend struct cuda_test::PhysicsSandboxCudaTestAccess;
    friend struct twin_test::PhysicsSandboxTwinTestAccess;
    friend class PhysicsSandboxCudaSearchSession;
    friend PhysicsSandboxResult<PhysicsSandboxCudaSearchSession>
            CreatePhysicsSandboxCudaSearchSession(
                    PhysicsSandbox &sandbox,
                    const PhysicsSandboxCudaSearchConfiguration
                            &configuration) noexcept;
    friend PhysicsSandboxResult<PhysicsSandboxCudaSearchSession>
            PromotePhysicsSandboxCudaSearchSession(
                    PhysicsSandbox &sandbox,
                    PhysicsSandboxCudaSearchSession &&previous,
                    const PhysicsSandboxCudaSearchConfiguration
                            &configuration) noexcept;
};

class PhysicsSandboxCudaSearchSession {
public:
    PhysicsSandboxCudaSearchSession(
            PhysicsSandboxCudaSearchSession &&) noexcept;
    PhysicsSandboxCudaSearchSession &operator=(
            PhysicsSandboxCudaSearchSession &&) noexcept;
    ~PhysicsSandboxCudaSearchSession();
    PhysicsSandboxCudaSearchSession(
            const PhysicsSandboxCudaSearchSession &) = delete;
    PhysicsSandboxCudaSearchSession &operator=(
            const PhysicsSandboxCudaSearchSession &) = delete;

    PhysicsSandboxResult<PhysicsSandboxCudaSearchBatch> EvaluateBaseline()
            noexcept;
    PhysicsSandboxResult<PhysicsSandboxCudaSearchBatch> EvaluateBaseline(
            const std::function<bool()> &cancellationRequested) noexcept;
    PhysicsSandboxResult<PhysicsSandboxCudaSearchBatch> RunBatch(
            std::uint64_t firstCandidateId,
            std::uint32_t candidateCount,
            bool cancellationRequested = false) noexcept;
    PhysicsSandboxResult<PhysicsSandboxCudaSearchBatch> RunBatch(
            std::uint64_t firstCandidateId,
            std::uint32_t candidateCount,
            const std::function<bool()> &cancellationRequested) noexcept;
    PhysicsSandboxResult<std::uint32_t> ReserveBatchCapacity(
            std::uint32_t candidateCount) noexcept;
    // Between completed batches, replace selected ordinary rule constants
    // without changing opcode shape. Indices must be unique and ascending.
    // Only an ordered-admission session permits this update.
    PhysicsSandboxResult<bool> UpdateConditionConstants(
            const std::vector<PhysicsSandboxCudaConditionConstantUpdate> &updates) noexcept;
    PhysicsSandboxResult<bool> UpdateConditionTimes(
            double lastImprovementTimeSeconds,
            double lastRestartTimeSeconds) noexcept;
    PhysicsSandboxResult<bool> UpdateChangedSegmentCount(
            std::uint32_t changedSegmentCount) noexcept;
    // How long creating the session took, by stage ("world 812 ms, gpu
    // engine 40 ms, ..."); empty when not measured (twin sessions only).
    std::string SetupTimes() const;

private:
    struct Impl;
    explicit PhysicsSandboxCudaSearchSession(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
    friend PhysicsSandboxResult<PhysicsSandboxCudaSearchSession>
            CreatePhysicsSandboxCudaSearchSession(
                    PhysicsSandbox &sandbox,
                    const PhysicsSandboxCudaSearchConfiguration
                            &configuration) noexcept;
    friend PhysicsSandboxResult<PhysicsSandboxCudaSearchSession>
            PromotePhysicsSandboxCudaSearchSession(
                    PhysicsSandbox &sandbox,
                    PhysicsSandboxCudaSearchSession &&previous,
                    const PhysicsSandboxCudaSearchConfiguration
                            &configuration) noexcept;
};

PhysicsSandboxResult<PhysicsSandbox> CreatePhysicsSandbox(
        AssetSource source,
        const PhysicsSandboxOptions &options = {}) noexcept;

PhysicsSandboxResult<PhysicsSandbox> ClonePhysicsSandbox(
        const PhysicsSandbox &source) noexcept;

// The loaded map of source on another backend, without loading it again: a
// map with scripts can take ten seconds to load. The copy has source's inputs
// and stands at the race's start, wherever source is: only copies between
// optimized CPU sandboxes, as made by the function above, keep the state.
// source may be on any backend but Vulkan.
PhysicsSandboxResult<PhysicsSandbox> ClonePhysicsSandbox(
        const PhysicsSandbox &source, SimulationBackend backend) noexcept;

PhysicsSandboxResult<PhysicsSandboxCudaSearchSession>
CreatePhysicsSandboxCudaSearchSession(
        PhysicsSandbox &sandbox,
        const PhysicsSandboxCudaSearchConfiguration &configuration) noexcept;

// A search whose best became its baseline: the session
// CreatePhysicsSandboxCudaSearchSession makes for the sandbox (its inputs now
// the promoted best's), made from `previous`. An approximate (twin) session
// keeps its compiled world, threads and device buffers; an exact one on CUDA
// or HIP leaves its device memory to the new one; any other is closed,
// then made anew.
PhysicsSandboxResult<PhysicsSandboxCudaSearchSession>
PromotePhysicsSandboxCudaSearchSession(
        PhysicsSandbox &sandbox,
        PhysicsSandboxCudaSearchSession &&previous,
        const PhysicsSandboxCudaSearchConfiguration &configuration) noexcept;

std::vector<PhysicsSandboxResult<PhysicsSandboxStateView>>
AdvancePhysicsSandboxes(
        const std::vector<PhysicsSandbox *> &sandboxes,
        std::uint32_t count) noexcept;

}  // namespace forevervalidator::experimental

#endif
