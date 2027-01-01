// Generated from src/simulation/backends/cuda/cuda_search_executor.h by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
#ifndef FOREVERVALIDATOR_HIP_SEARCH_EXECUTOR_H
#define FOREVERVALIDATOR_HIP_SEARCH_EXECUTOR_H

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#include <forevervalidator/experimental/temporal_ticks.h>

#include "simulation/backends/hip/generated/hip_state_layout.h"
#include "simulation/backends/hip/generated/hip_timeline_executor.h"
#include "simulation/backends/search_condition_constants.h"

namespace forevervalidator::simulation {

enum class HipSearchModifierKind : std::uint32_t {
    RandomSteering,
    ExistingEvent,
    SmoothSteering,
    InputInsertion,
    InputDeletion,
};

struct HipSearchWindow {
    std::int64_t minimumTimeMs = 0;
    std::int64_t maximumTimeMs = 0;
    std::uint32_t seed = 0u;
};

struct HipSearchChannel {
    std::uint32_t enabled = 0u;
    std::uint32_t minimumCount = 0u;
    std::uint32_t maximumCount = 0u;
    std::int64_t maximumHoldMs = 0;
};

struct HipSearchModifierConfiguration {
    HipSearchModifierKind kind =
            HipSearchModifierKind::RandomSteering;
    HipSearchWindow window{};
    std::uint32_t minimumCount = 0u;
    std::uint32_t maximumCount = 0u;
    std::int64_t timeParameterMs = 0;
    std::int32_t analogMinimum = 0;
    std::int32_t analogMaximum = 0;
    std::int32_t secondaryAnalogMinimum = 0;
    std::int32_t secondaryAnalogMaximum = 0;
    std::uint32_t optionFlags = 0u;
    std::uint32_t weightOffset = 0u;
    HipSearchChannel steering{};
    HipSearchChannel accelerate{};
    HipSearchChannel brake{};
};

enum class HipSearchEvaluatorKind : std::uint32_t {
    Velocity,
    Point,
    Pose,
    VolumeEntry,
    StuntPoints,
    FinishTime,
    Scripted,
    ConditionTimeEarliest,
    ConditionTimeLatest,
    CheckpointEvent,
    CustomVolumeEntry,
    Distance,
    // experimental/gate_entry.h; its gates in customVolumeVertices (7 rows
    // each), their number customVolumeVertexCount, optionFlags 1: soft, the
    // weights of a degree and a km/h values 0-1. Not on Vulkan.
    GateEntry,
};

enum class HipSearchConditionOpcode : std::uint32_t {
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
    // (PhysicsSandboxHipConditionOpcode::WheelShapeDistance)
    WheelShapeDistance,
    // (PhysicsSandboxHipConditionOpcode::Previous) the search puts the
    // value's place among HipSearchEvaluatorConfiguration::previousValues
    // in x
    Previous,
    // Push the current car's signed collision-shape distance. x is -2
    // (finish), -1 (nearest checkpoint), or the zero-based checkpoint slot.
    CarTriggerDistance,
    // Live points after the current Stunts tick. Invalid (not zero) on
    // other map modes and where the judge has no native Stunts sample.
    StuntPoints,
    // Reads of the latest ticks (PhysicsSandboxHipConditionOpcode).
    TicksAtLeast,
    TickAgo,
    SumTicks,
    MaxTicks,
    FirstTick,
    // A box or a shape of the map (experimental/trigger_zone.h).
    TriggerEntryTime,
    TriggerEntrySpeed,
    TriggerDistance,
};

enum class HipSearchConditionValue : std::uint32_t {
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
    WheelShape0,
    WheelShape1,
    WheelShape2,
    WheelShape3,
    // Append only: shared native/room wire IDs for world angular speed in body axes.
    BodyAngularVelocity,
    PreviousBodyAngularVelocity,
};

// A condition rule over a stretch of the race (PhysicsSandboxHipConditionWindow):
// its program is the condition's instructions from `first`, `count` of them.
struct HipSearchConditionWindow {
    std::uint32_t once = 0u;
    std::uint32_t first = 0u;
    std::uint32_t count = 0u;
    std::int64_t fromMs = 0;
    std::int64_t toMs = 0;
};

inline constexpr std::uint32_t HipSearchMaximumConditionWindows = 16u;
inline constexpr std::uint32_t HipSearchVulkanMaximumPreviousValues = 8u;
// (PhysicsSandboxHipMaximumPreviousValues)
inline constexpr std::uint32_t HipSearchMaximumPreviousValues = 32u;

struct HipSearchConditionInstruction {
    HipSearchConditionOpcode opcode = HipSearchConditionOpcode::Constant;
    HipSearchConditionValue value = HipSearchConditionValue::Speed;
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

// (of a Custom target's lines those that have a place of their own: more of
// them lie elsewhere, scripted_lines.h, and only its instructions are limited)
inline constexpr std::uint32_t HipSearchMaximumScriptedObjectives = 16u;
// (a drawn shape takes one a corner and a few)
inline constexpr std::uint32_t HipSearchMaximumScriptedInstructions = 2048u;
inline constexpr std::uint32_t HipSearchVulkanMaximumScriptedInstructions = 256u;
inline constexpr std::uint32_t HipSearchMaximumCustomVolumeVertices = 256u;
inline constexpr std::uint32_t HipSearchMaximumDistanceShapes = 16u;
// optionFlags bits beyond each kind's own.
inline constexpr std::uint32_t HipSearchVelocityTowardsPoint = 4u;
inline constexpr std::uint32_t HipSearchEntrySpeed = 0x100u;
// CustomVolumeEntry: turned about its origin, its x, y and z axes at
// values[HipSearchTurnedVolumeAxes].
inline constexpr std::uint32_t HipSearchTurnedVolume = 0x200u;
inline constexpr std::uint32_t HipSearchTurnedVolumeAxes = 4u;

struct HipSearchScriptedObjective {
    std::uint32_t kind = 0u;
    std::uint32_t firstInstruction = 0u;
    std::uint32_t instructionCount = 0u;
    double target = 0.0;
};

// A trigger that stays where it is, in small numbers from a place in the
// middle of it. Not of one that is large or far out: they round too much there.
struct HipSearchRoughTrigger {
    float place[3]{};
    std::uint32_t isRough = 0u;   // else the rest means nothing (but slot). RoughAndClosed: a shape of a car that is outside its box has a distance to it, as one of its triangles looks there (LooksOutwards)
    float lower[3]{};
    float upper[3]{};
    std::int32_t slot = 0;        // distanceTriggers' first
    static constexpr std::uint32_t RoughAndClosed = 2u;
};

// A collision shape of the race's own car, of the size it has without a script, in small numbers: of a wheel only the radii count.
struct HipSearchRoughShape {
    float center[3]{}, axes[3][3]{}, radii[3]{}, longest = 0.0f;
};

// What moves a trigger of the Distance targets and conditions
// (ReplayBlockMotion), its keys in distanceMotionKeys.
struct HipSearchTriggerMotion {
    ::GmIso4 block{};
    ::GmIso4 rest{};
    std::uint32_t firstKey = 0u;
    std::uint32_t keyCount = 0u;
    std::uint32_t wave = 0u;
};

// HipSearchEvaluatorConfiguration's distanceShape*, body* and values[6] of a
// car that the map can put in place of the race's own, and its wheels' radii.
struct HipSearchOtherCar {
    std::uint32_t shapeCount = 0u;
    std::uint32_t shapeSources[HipSearchMaximumDistanceShapes]{};
    std::int32_t shapeWheels[HipSearchMaximumDistanceShapes]{};
    std::uint32_t shapeRound[HipSearchMaximumDistanceShapes]{};
    double shapes[HipSearchMaximumDistanceShapes][10]{};
    double radius = 0.0;
    double bodyCenter[3]{};
    double bodyRadius = 0.0;
    float wheelRadii[4][3]{};
    std::uint32_t wheelRound[4]{};
};

struct HipSearchEvaluatorConfiguration {
    HipSearchEvaluatorKind kind = HipSearchEvaluatorKind::FinishTime;
    std::uint32_t optionFlags = 0u;
    // Velocity: direction 0-2, minimum alignment 3, point 4-6, hold ticks 7, allowed drop fraction 8.
    // Pose: position 0-2, rotation 3-6, rotation weight 7, axis weights
    // 8-13, optional weighted pose tolerance 14. Distance: the
    // CheckpointEvent selectors 0-5, car radius 6.
    double values[16]{};
    std::uint32_t scriptedObjectiveCount = 0u;
    HipSearchScriptedObjective
            scriptedObjectives[HipSearchMaximumScriptedObjectives]{};
    // (Vulkan's shaders read the program here, the others scriptedInstructions)
    HipSearchConditionInstruction
            vulkanScriptedInstructions[HipSearchVulkanMaximumScriptedInstructions]{};
    std::uint32_t customVolumeVertexCount = 0u;
    double customVolumeVertices[HipSearchMaximumCustomVolumeVertices][2]{};
    // Distance: triggers (map slot or -1 for a finish line, first
    // triangle, triangle count, box min xyz, box max xyz), their triangles
    // (a, b, c) in world space, and the car's collision shapes, car-local
    // (centre, rotation x y z w, radii). A map has as many triggers as it
    // likes: they lie in HipSearchTriggerTables, and all pointers here are
    // set by whoever reads or uploads them.
    std::uint32_t distanceTriggerCount = 0u;  // prefix for the ordinary Distance target
    std::uint32_t distanceTriangleCount = 0u;
    std::uint32_t distanceShapeCount = 0u;
    const double (*distanceTriggers)[9] = nullptr;
    const double (*distanceTriangles)[9] = nullptr;
    // The same in small numbers, the triangles from their trigger's place.
    const HipSearchRoughTrigger *distanceRoughTriggers = nullptr;
    const float (*distanceRoughTriangles)[9] = nullptr;
    double distanceShapes[HipSearchMaximumDistanceShapes][10]{};
    // Each trigger's motion from 1, 0 for one that stays; a moving one's
    // triangles and box are where the map places it.
    const std::uint32_t *distanceTriggerMotions = nullptr;
    const HipSearchTriggerMotion *distanceMotions = nullptr;
    const tmunlimiter_motion::Key *distanceMotionKeys = nullptr;
    // where each of those shapes is in the configuration's collision shapes:
    // a contact check places it there
    std::uint32_t distanceShapeSources[HipSearchMaximumDistanceShapes]{};
    // Distance around walls: the tables (device memory, set when uploaded;
    // null measures straight), each trigger's byte offset into them, and
    // the car's body sphere (car-local centre, radius) the tables were
    // built for.
    const unsigned char *aroundWalls = nullptr;
    const std::uint64_t *aroundWallsOffsets = nullptr;
    double bodyCenter[3]{};
    double bodyRadius = 0.0;
    std::uint32_t wheelRound[4]{};  // PhysicsSandboxEllipsoid::sphere
    // The conditions' windowed rules (always/once, ConditionWindowsTick), the
    // `once` ones the base met before the first simulated tick, and the last
    // window's end (the run is followed that far).
    HipSearchConditionWindow conditionWindows[HipSearchMaximumConditionWindows]{};
    std::uint32_t conditionWindowCount = 0u;
    std::uint32_t conditionWindowsMetBefore = 0u;
    std::int64_t conditionWindowsEndMs = 0;
    std::uint32_t vulkanPreviousValueCount = 0u;   // (none on Vulkan)
    HipSearchConditionValue vulkanPreviousValues[HipSearchVulkanMaximumPreviousValues]{};
    // Append these host/device-only extensions after the Vulkan layout.
    std::uint32_t carTriggerExpressionCount = 0u;  // full bound range including the distance prefix
    std::int32_t distanceShapeWheels[HipSearchMaximumDistanceShapes]{}; // -1 for chassis
    std::uint32_t distanceShapeRound[HipSearchMaximumDistanceShapes]{}; // PhysicsSandboxEllipsoid::sphere
    // The programs' reads of the latest ticks (experimental::TemporalHistory,
    // one per candidate): ticks_at_least answers and value channels over the
    // condition and Custom programs together. An instruction's `value` is its
    // slot. temporalReads: where they are, in the order a tick is recorded (a
    // read inside another one before it): the condition instructions' reads,
    // then the Custom target's.
    std::uint32_t temporalPredicateCount = 0u;
    std::uint32_t temporalScalarCount = 0u;
    std::uint32_t temporalConditionReads = 0u;
    std::uint32_t temporalScriptedReads = 0u;
    std::uint32_t temporalReads[experimental::kMaximumTemporalPredicates]{};
    // By HipRaceClipState::car, from 1.
    HipSearchOtherCar otherCars[MaximumRaceCars - 1u]{};
    // distanceShapes in small numbers (their conversions take a card longer than the rest of it), and how far those on the body reach from its place.
    HipSearchRoughShape distanceRoughShapes[HipSearchMaximumDistanceShapes]{};
    float distanceBodyReach = 0.0f;
    // The values the programs read as the previous tick left them (the
    // Previous instructions'): read before each tick's step
    // (ReadPreviousValues).
    std::uint32_t previousValueCount = 0u;
    HipSearchConditionValue previousValues[HipSearchMaximumPreviousValues]{};
    // the Custom target's lines, one after the other (scriptedObjectives)
    HipSearchConditionInstruction
            scriptedInstructions[HipSearchMaximumScriptedInstructions]{};
};

// What the evaluator's distance pointers point to, for the host or to be
// uploaded.
struct HipSearchTriggerTables {
    std::vector<std::array<double, 9>> triggers;
    std::vector<std::array<double, 9>> triangles;
    std::vector<HipSearchRoughTrigger> roughTriggers;
    std::vector<std::array<float, 9>> roughTriangles;
    std::vector<std::uint32_t> triggerMotions;
    std::vector<HipSearchTriggerMotion> motions;
    std::vector<tmunlimiter_motion::Key> motionKeys;
    std::vector<std::uint64_t> aroundWallsOffsets;

    // Calls each(pointer, data, bytes) with each of the evaluator's pointers
    // and what belongs there.
    template <typename Evaluator, typename Each>
    void Visit(Evaluator &evaluator, const Each &each) const {
        each(evaluator.distanceTriggers, triggers.data(), triggers.size() * sizeof(triggers[0]));
        each(evaluator.distanceTriangles, triangles.data(), triangles.size() * sizeof(triangles[0]));
        each(evaluator.distanceRoughTriggers, roughTriggers.data(), roughTriggers.size() * sizeof(roughTriggers[0]));
        each(evaluator.distanceRoughTriangles, roughTriangles.data(), roughTriangles.size() * sizeof(roughTriangles[0]));
        each(evaluator.distanceTriggerMotions, triggerMotions.data(), triggerMotions.size() * sizeof(triggerMotions[0]));
        each(evaluator.distanceMotions, motions.data(), motions.size() * sizeof(motions[0]));
        each(evaluator.distanceMotionKeys, motionKeys.data(), motionKeys.size() * sizeof(motionKeys[0]));
        each(evaluator.aroundWallsOffsets, aroundWallsOffsets.data(),
             aroundWallsOffsets.size() * sizeof(aroundWallsOffsets[0]));
    }
    // For the host: good for as long as these tables stay as they are.
    void PointAtThem(HipSearchEvaluatorConfiguration *evaluator) const {
        Visit(*evaluator, [](auto &pointer, const void *data, std::size_t bytes) {
            pointer = bytes == 0u ? nullptr : static_cast<std::remove_reference_t<decltype(pointer)>>(data);
        });
    }
    static constexpr std::size_t Padded(std::size_t bytes) { return (bytes + 15u) & ~std::size_t{15u}; }
    // For a device: all of them one after the other, and the pointers as they
    // are once the bytes lie at the device's address.
    std::size_t PackedBytes(void) const {
        std::size_t total = 0u;
        HipSearchEvaluatorConfiguration unused;
        Visit(unused, [&](auto &, const void *, std::size_t bytes) { total += Padded(bytes); });
        return total;
    }
    std::vector<unsigned char> PackedFor(const unsigned char *address,
                                         HipSearchEvaluatorConfiguration *evaluator) const {
        std::vector<unsigned char> packed(PackedBytes());
        std::size_t at = 0u;
        Visit(*evaluator, [&](auto &pointer, const void *data, std::size_t bytes) {
            pointer = bytes == 0u ? nullptr
                    : reinterpret_cast<std::remove_reference_t<decltype(pointer)>>(address + at);
            if (bytes != 0u) std::memcpy(packed.data() + at, data, bytes);
            at += Padded(bytes);
        });
        return packed;
    }
};

struct HipSearchConditionConfiguration {
    // the plain rules, then each windowed rule's program
    std::vector<HipSearchConditionInstruction> instructions;
    std::uint32_t plainInstructionCount = 0u;
    double lastImprovementTimeSeconds = 0.0;
    double lastRestartTimeSeconds = 0.0;
};

// Whether the search asks for an attempt's stunt points. (Nothing else of an
// attempt depends on them: without it the ticks go by without counting any.)
inline bool ReadsStuntPoints(
        const HipSearchEvaluatorConfiguration &evaluator,
        const std::optional<HipSearchConditionConfiguration> &condition) {
    const auto reads = [](const HipSearchConditionInstruction &instruction) {
        return instruction.opcode == HipSearchConditionOpcode::StuntPoints;
    };
    return evaluator.kind == HipSearchEvaluatorKind::StuntPoints ||
            (condition && std::any_of(condition->instructions.begin(),
                                      condition->instructions.end(), reads)) ||
            (evaluator.kind == HipSearchEvaluatorKind::Scripted &&
             std::any_of(std::begin(evaluator.scriptedInstructions),
                         std::end(evaluator.scriptedInstructions), reads));
}

struct alignas(16) HipSearchInputEvent {
    std::int32_t timeMs = 0;
    std::uint32_t action = 0u;
    std::uint32_t valueKind = 0u;
    std::int32_t value = 0;
};

struct HipSearchIncumbent {
    bool mutation = false;
    std::uint64_t candidateId = 0u;
    std::uint32_t mutationCount = 0u;
    std::uint32_t evaluationTick = 0u;
    double score = 0.0;
    double timeMs = 0.0;
    double detail0 = 0.0;
    double detail1 = 0.0;
    bool preciseFinish = false;
    std::uint32_t scriptedObjectiveCount = 0u;
    double objectiveScores[HipSearchMaximumScriptedObjectives]{};
    double metricValues[HipSearchMaximumScriptedObjectives]{};
};

struct HipSearchMutationSegment {
    std::int64_t minimumTimeMs = 0;
    std::int64_t maximumTimeMs = 0;
};

struct HipSearchExecutorConfiguration {
    const void *deviceScene = nullptr;
    const void *deviceStaticConfiguration = nullptr;
    HipCandidateState branchState{};
    std::vector<HipControlTick> baselineTicks;
    // Only for a map with scripts: of the configuration, and at the branch.
    std::optional<HipPackedRaceScripts> scripts;
    HipCandidateScripts branchScripts;
    std::vector<HipSearchInputEvent> baselineInputs;
    std::vector<HipSearchModifierConfiguration> modifiers;
    std::vector<HipSearchMutationSegment> mutationSegments;
    std::uint32_t changedSegmentCount = 1u;
    std::vector<double> smoothWeights;
    HipSearchEvaluatorConfiguration evaluator{};
    // Its triggers; its pointers to them are null.
    HipSearchTriggerTables triggerTables;
    // The evaluator's around-walls tables, uploaded with it. Corners the
    // batches need are filled on demand (around_walls_table.h); after each
    // fill, aroundWallsFilled (if set) gets the table's index and bytes.
    std::vector<unsigned char> aroundWallsTables;
    std::function<void(std::uint32_t, const unsigned char *)> aroundWallsFilled;
    std::optional<HipSearchConditionConfiguration> condition;
    std::uint32_t maximumBatchSize = 1u;
    std::uint32_t tickDurationMs = 10u;
    std::uint32_t prestartDurationMs = 0u;
    std::int64_t branchTimeMs = 0;
    std::int64_t evaluationStartTimeMs = 0;
    std::int64_t evaluationEndTimeMs = 0;
    std::size_t maximumEventCount = 0u;
    bool useLegacyMutationPipelineForTesting = false;
    bool captureBestState = true;
    std::optional<HipSearchIncumbent> incumbent;
    std::vector<std::uint64_t> incumbentRows;   // its lines beyond those in it (scripted_lines.h)
    // About how long one GPU launch may run (ms; 0: one launch runs every
    // candidate's whole timeline). Each launch runs the candidates on from
    // where they stopped until that long has passed, and the next resumes
    // them: a display sharing the GPU waits for a launch to end, and a driver
    // resets a GPU that one holds too long (Windows: 2 s).
    double launchMilliseconds = 0.0;
    // For tests: every launch runs the candidates this many ticks instead.
    std::uint32_t launchTicksForTesting = 0u;
    // The baseline's states after so many ticks from the branch (rising),
    // driven by the processor: a card takes a hundred times as long for one
    // car. Fewer than asked for: the rest is not known. False, or not set:
    // none. Only called while the executor is made.
    std::function<bool(const std::vector<std::uint32_t> &,
                       std::vector<HipCandidateState> *)> baselineStates;
    bool orderedAdmission = false;
    // 0, or a new baseline comes only before a candidate whose ID is a
    // multiple of this.
    std::uint64_t candidatesPerBaseline = 0u;
    std::vector<HipSearchConditionValue> scoringReadFields;
};

enum class HipSearchStatus : std::uint32_t {
    Success,
    InvalidArgument,
    UnsupportedConfiguration,
    CapacityExceeded,
    Cancelled,
    DeviceFailure,
    UnsupportedPhysicsTransition,
    // Within a batch only: it runs again with more.
    ScriptMemoryExceeded,
    // Within a batch only: it runs again without the attempts after it.
    AheadFailed,
};

struct HipSearchScoringReading {
    HipSearchConditionValue source = HipSearchConditionValue::Speed;
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    bool vector = false;
};

struct HipSearchBest {
    bool valid = false;
    bool mutation = false;
    bool stateCaptured = false;
    std::uint64_t candidateId = 0u;
    std::uint32_t mutationCount = 0u;
    std::uint32_t evaluationTick = 0u;
    double score = 0.0;
    double timeMs = 0.0;
    double detail0 = 0.0;
    double detail1 = 0.0;
    // Only when it is captured. Tens of kilobytes: not on the stack, where the
    // results of every call on the way would add up.
    std::shared_ptr<HipCandidateState> state;
    HipCandidateScripts scripts;
    std::vector<HipSearchInputEvent> inputs;
    std::vector<HipSearchScoringReading> scoringReadings;
    std::uint32_t scriptedObjectiveCount = 0u;
    double objectiveScores[HipSearchMaximumScriptedObjectives]{};
    double metricValues[HipSearchMaximumScriptedObjectives]{};
    std::vector<std::uint64_t> moreRows;   // the lines beyond those (scripted_lines.h)
};

struct HipSearchBatchExecution {
    HipSearchStatus status = HipSearchStatus::InvalidArgument;
    std::uint64_t firstCandidateId = 0u;
    double evaluationCurrentTimeSeconds = 0.0;
    std::uint32_t candidateCount = 0u;
    std::uint32_t admittedCandidateCount = 0u;
    std::uint32_t evaluatedCandidateCount = 0u;
    std::uint64_t evaluatorCalls = 0u;
    std::uint64_t totalMutationCount = 0u;
    // Candidate-best samples that strictly improved the incumbent in
    // logical candidate order.
    std::uint64_t mutationImprovementCount = 0u;
    bool bestChanged = false;
    HipSearchBest best{};
    std::uint64_t residentDeviceBytes = 0u;
    std::uint64_t mutationDeviceBytes = 0u;
    std::uint64_t candidateInputDeviceBytes = 0u;
    std::uint64_t mutationScratchDeviceBytes = 0u;
    // Candidate-best samples, the incumbent/reduction output, and CUB
    // temporary storage. This is independent of evaluationTickCount.
    std::uint64_t winnerSelectionDeviceBytes = 0u;
    std::uint64_t hostToDeviceBytes = 0u;
    std::uint64_t deviceToHostBytes = 0u;
    double kernelMilliseconds = 0.0;
    // Retained name for compatibility; now measures the O(1) incumbent seed.
    double scoreInitializationKernelMilliseconds = 0.0;
    double mutationKernelMilliseconds = 0.0;
    double simulationKernelMilliseconds = 0.0;
    double finishRefinementKernelMilliseconds = 0.0;
    double winnerKernelMilliseconds = 0.0;
    double winnerReductionKernelMilliseconds = 0.0;
    double winnerStateCaptureKernelMilliseconds = 0.0;
    double finalizationKernelMilliseconds = 0.0;
    // The simulation's launches (more than one: sliced, launchMilliseconds)
    // and the batch's longest launch (ms).
    std::uint32_t simulationLaunches = 0u;
    double longestLaunchMilliseconds = 0.0;
    std::string longestLaunch;   // which it was, in words
    // Around walls: times the batch ran again after filling the corners it
    // needed (its time includes those runs and fills).
    std::uint32_t aroundWallsReruns = 0u;
    std::uint32_t simulationThreadsPerBlock = 0u;
    std::uint32_t simulationRegistersPerThread = 0u;
    std::uint64_t simulationLocalBytesPerThread = 0u;
    std::uint32_t simulationActiveBlocksPerMultiprocessor = 0u;
    double simulationTheoreticalOccupancy = 0.0;
    std::string diagnostic;
    std::uint64_t reservationBytesPerCandidate = 0u;
    // How residentDeviceBytes grows with the session's batch size (0: not
    // told): so much for each candidate of its capacity, and scratch memory
    // for each lane, which it has as many of as candidates (in whole blocks),
    // but no more than mostLanes (those the GPU runs at once).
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
};

class HipSearchExecutor {
public:
    static std::unique_ptr<HipSearchExecutor> Create(
            const HipSearchExecutorConfiguration &configuration,
            std::string *diagnostic,
            // Closed first; its device memory and the learnt length of its
            // launches go to the new one.
            std::unique_ptr<HipSearchExecutor> previous = {}) noexcept;

    ~HipSearchExecutor();
    HipSearchExecutor(HipSearchExecutor &&) noexcept;
    HipSearchExecutor &operator=(HipSearchExecutor &&) noexcept;
    HipSearchExecutor(const HipSearchExecutor &) = delete;
    HipSearchExecutor &operator=(const HipSearchExecutor &) = delete;

    HipSearchBatchExecution EvaluateBaseline() noexcept;
    HipSearchBatchExecution EvaluateBaseline(
            const std::function<bool()> &cancellationRequested) noexcept;
    HipSearchBatchExecution RunBatch(
            std::uint64_t firstCandidateId,
            std::uint32_t candidateCount,
            bool cancellationRequested) noexcept;
    HipSearchBatchExecution RunBatch(
            std::uint64_t firstCandidateId,
            std::uint32_t candidateCount,
            const std::function<bool()> &cancellationRequested) noexcept;
    bool ReserveBatchCapacity(
            std::uint32_t candidateCount,
            std::string *diagnostic) noexcept;
    bool UpdateConditionConstants(
            const std::vector<SearchConditionConstantUpdate> &updates) noexcept;
    bool UpdateConditionTimes(
            double lastImprovementTimeSeconds,
            double lastRestartTimeSeconds) noexcept;
    bool UpdateChangedSegmentCount(
            std::uint32_t changedSegmentCount) noexcept;
    std::uint32_t BatchCapacity() const noexcept;

private:
    struct Impl;
    explicit HipSearchExecutor(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

const char *HipSearchStatusName(HipSearchStatus status) noexcept;

}  // namespace forevervalidator::simulation

#endif
