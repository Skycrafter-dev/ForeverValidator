#ifndef FOREVERVALIDATOR_CUDA_STATIC_CONFIGURATION_H
#define FOREVERVALIDATOR_CUDA_STATIC_CONFIGURATION_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "simulation/backends/cuda/cuda_race_scripts_layout.h"
#include "simulation/runtime/replay_simulation_definition.h"

namespace forevervalidator::simulation {

enum class CudaStaticConfigurationBuildResult : std::uint8_t {
    Success,
    InvalidSource,
    CurveOverflow,
    TransmissionOverflow,
    MaterialOverflow,
    CollisionShapeOverflow,
    ForceFieldOverflow,
    WaterCellOverflow,
    WaterPlaneOverflow,
    AllocationFailed,
};

enum class CudaHandlingSpecialization : std::uint8_t {
    Generic,
    Legacy,
    GearedDriveDry,
    GearedDriveWater,
};

struct CudaStaticConfigurationBuildLimits {
    std::uint32_t maximumCurveKeys = 4096u;
    std::uint32_t maximumTransmissionValues = 64u;
    std::uint32_t maximumMaterials = 512u;
    std::uint32_t maximumMaterialRemapEntries = 65536u;
    std::uint32_t maximumCollisionShapes = 64u;
    std::uint32_t maximumForceFields = 1024u;
    std::uint32_t maximumWaterCells = 16777216u;
    std::uint32_t maximumWaterPlanes = 256u;
};

enum class CudaTuningCurveId : std::uint32_t {
    LateralContactSlowDownFromSpeed,
    MaxSideFrictionFromSpeed,
    RolloverLateralFromSpeed,
    RolloverLateralCoefficientFromAngle,
    WheelVisualSteerAngleFromSpeed,
    SteeringDriveTorqueFromSpeed,
    SteerSlowDownFromSpeed,
    SuspensionDamperAbsorbModulation,
    AirControlZScale,
    RadiusSteeringRadiusFromSpeed,
    RadiusSteeringMaxFrictionFromSpeed,
    SlipResponseAccelFromSpeed,
    SlipResponseSlippingAccelFromSpeed,
    ReverseGearAccelFromSpeed,
    BurnoutRolloverLateralFromSpeedRatio,
    BurnoutRadiusFromSpeed,
    BurnoutLateralSpeedFromRadius,
    DonutRolloverFromSpeed,
    BurnoutRolloverFromSpeed,
    SplashVerticalImpulse,
    SplashHorizontalImpulse,
    WaterFrictionFromSpeed,
    SurfaceFeedback,
    VehicleFeedbackRamp1,
    VehicleFeedbackRamp0,
    VehicleDefault30To100,
    Count,
};

inline constexpr std::size_t CudaTuningCurveCount =
        static_cast<std::size_t>(CudaTuningCurveId::Count);
inline constexpr std::uint32_t
        CudaTuningCurvePositionsNondecreasing = 1u;

struct CudaTuningCurve {
    std::uint32_t firstKey = 0u;
    std::uint32_t keyCount = 0u;
    std::uint32_t interpolation = 0u;
    std::uint32_t reserved = 0u;
};

struct CudaTuningCurveKey {
    float position = 0.0f;
    float value = 0.0f;
};

struct CudaTransmissionArray {
    std::uint32_t firstValue = 0u;
    std::uint32_t valueCount = 0u;
};

enum class CudaTransmissionArrayId : std::uint32_t {
    GearSpeedRatio,
    UpshiftThreshold,
    DownshiftThreshold,
    RpmWanted,
    TargetInputBias,
    RpmDelta,
    Count,
};

inline constexpr std::size_t CudaTransmissionArrayCount =
        static_cast<std::size_t>(CudaTransmissionArrayId::Count);

struct CudaVehicleGearedDriveTuning {
    float forwardAccelBase = 0.0f;
    float forwardAccelSpeedCoef = 0.0f;
    float forwardAccelCapWhenSlipping = 0.0f;
    float forwardAccelCap = 0.0f;
    float speedLimitForce = 0.0f;
    float forceZScale = 0.0f;
    float sideForceToDriveTorqueScale = 0.0f;
    float slippingSteerTorqueScale = 0.0f;
    float lateralForceScale = 0.0f;
    float slippingSideFrictionScale = 0.0f;
    float sideFrictionSlipBlend = 0.0f;
    float driveSideFrictionSlipBlend = 0.0f;
    float slipRatioScale = 0.0f;
    float currentForceTorqueMin = 0.0f;
    float currentTorqueXScale = 0.0f;
    float currentTorqueZScale = 0.0f;
    float perSlippingWheelAccelScale = 0.0f;
    float lowSpeedBSlippingGripScale = 0.0f;
    float forwardAccelCapWhenSlippingReverse = 0.0f;
    float forwardAccelCapReverse = 0.0f;
    float dirtSlideSideForceScale = 0.0f;
    float dirtSlideGateScale = 0.0f;
    float dirtSlideForwardForceScale = 0.0f;
    float dirtSlideForwardGateScale = 0.0f;
    float reverseSpeedNorm = 0.0f;
    ReplayVehicleBurnoutTuning burnout{};
    ReplayVehicleEngineInputTuning input{};
    std::array<CudaTransmissionArray, CudaTransmissionArrayCount>
            transmissionArrays{};
};

struct CudaVehicleTuning {
    float engineSpeedNorm = 0.0f;
    float lowSpeedFrictionMagnitude = 0.0f;
    float lowSpeedLinearDamping = 0.0f;
    std::uint32_t wheelForceMode = 0u;
    std::uint32_t handlingModel = 0u;
    ReplayVehicleTuningVisualSettings visual{};
    ReplayVehicleTuningSteering steering{};
    ReplayVehicleTuningSuspension suspension{};
    ReplayVehicleTuningContactResponse contactResponse{};
    ReplayVehicleTuningBodyAirResponse bodyAirResponse{};
    ReplayVehicleRadiusSteeringTuning radiusSteering{};
    ReplayVehicleSlipResponseTuning slipResponse{};
    CudaVehicleGearedDriveTuning gearedDrive{};
    ReplayVehicleTuningWater water{};
    ReplayVehicleTuningTurbo turbo{};
    ReplayVehicleTuningFeedback feedback{};
    std::array<CudaTuningCurve, CudaTuningCurveCount> curves{};
};

struct CudaVehicleCollisionShape {
    std::uint32_t surfaceType = 0u;
    GmIso4 localPose{};
    GmIso4 bodyPose{};
    GmBoxAligned localBounds{};
    GmLocalMaterialIndex localMaterial{};
    std::uint32_t surfaceMaterial = 0u;
    std::uint32_t wheelIndex = UINT32_MAX;
    std::uint32_t parentShapeIndex = UINT32_MAX;
    std::uint32_t archiveOrder = 0u;
    std::uint32_t traversalOrder = 0u;
};

enum class CudaForceFieldType : std::uint32_t {
    Uniform,
    Ball,
};

struct CudaForceField {
    CudaForceFieldType type = CudaForceFieldType::Uniform;
    GmVec3 vector{};
    float radius = 0.0f;
    float strength = 0.0f;
};

struct CudaWaterGrid {
    bool present = false;
    GmVec2 cellSize{};
    GmVec2 origin{};
    GmNat2 dimensions{};
    std::uint32_t outsideOccupancy = 0u;
    std::uint32_t outsidePlaneIndex = 0u;
    float surfaceHeight = 0.0f;
    float secondaryCullHeight = 0.0f;
};

// The car after some of a map's race clips (RaceClipPlan::setups).
struct CudaCarSetup {
    std::uint32_t car = 0u;  // RaceCarSetup::car
    float wheelLongitudinalSpan = 0.0f;
    ReplayDynaParameters dynaParameters{};
    CudaVehicleTuning tuning{};
    float linearSpeedCap = 0.0f;
    GmVec3 gravity{};
    bool magnets = false;
    bool strongMagnets = false;
    VehicleWheelSetDefinition wheels{};  // where they stand on a car this size
    float scale = 1.0f;
};

// What the map's moving blocks go by.
enum class CudaBlockClock : std::uint32_t {
    Still,      // none of them moves
    RaceClock,  // ReplaySimulationDefinition::raceClockMs and the time
    RaceTime,
};

struct CudaHostStaticConfiguration {
    static constexpr std::uint32_t SchemaVersion = 2u;

    std::uint32_t schemaVersion = SchemaVersion;
    std::uint64_t deterministicHash = 0u;
    VehicleInitialParameters initialParameters{};
    ReplayDynaParameters dynaParameters{};
    CudaVehicleTuning tuning{};
    VehicleWheelSetDefinition wheels{};
    float zoneLinearDampingCoefficient = 1.0f;
    float zoneAngularDampingCoefficient = 1.0f;
    CudaWaterGrid water{};
    std::array<CudaTransmissionArray, CudaTransmissionArrayCount>
            transmissionArrays{};
    std::vector<CudaTuningCurveKey> curveKeys;
    std::vector<float> transmissionValues;
    std::vector<CudaVehicleCollisionShape> collisionShapes;
    std::vector<VehicleMaterialDefinition> materials;
    std::vector<std::uint32_t> materialIndexByNaturalId;
    std::vector<std::uint8_t> fakeContactTextureRgb;
    std::vector<CudaForceField> forceFields;
    std::vector<std::uint8_t> waterOccupancy;
    std::vector<std::uint8_t> waterPlaneIndices;
    std::vector<GmVec4> waterPlanes;
    // The race clips of the map, without their setups, and every setup, the
    // original car first. Empty when nothing changes the car. `forceFields`
    // then holds the fields of each setup, one after the other.
    RaceClipPlan raceClips;
    std::vector<CudaCarSetup> carSetups;
    // The cars that triggers can put in place of this one, each as if it were
    // alone in a race without an environment. The setups' curves are with
    // their car's.
    std::vector<CudaHostStaticConfiguration> otherCars;
    std::uint32_t raceClockMs = 0u;
    CudaBlockClock blockClock = CudaBlockClock::Still;
    // ReplaySimulationDefinition::ticksWithoutFrame
    std::vector<std::uint32_t> ticksWithoutFrame;
    // The same for ticksWithMoreFrames. Only RaceClipPlan::scripts need it.
    std::vector<std::uint32_t> ticksWithMoreFrames;
    // For each number of the car's tuning that scripts write.
    std::vector<CudaScriptTuning> scriptTunings;

    void Clear() noexcept;
    bool Valid(const CudaStaticConfigurationBuildLimits &limits = {})
            const noexcept;
};

// What a launch has to know of the map's scripts; the sections are empty.
CudaPackedRaceScripts DescribeCudaRaceScripts(
        const CudaHostStaticConfiguration &source);

CudaStaticConfigurationBuildResult BuildCudaHostStaticConfiguration(
        const ReplaySimulationDefinition &source,
        CudaHostStaticConfiguration *destination,
        const CudaStaticConfigurationBuildLimits &limits = {}) noexcept;

struct CudaPackedRaceClips {
    std::uint32_t setupCount = 0u;  // 0: nothing changes the car
    std::uint32_t waitsForStart = 0u;
    // By magnets or scripts: the gravity is CudaRaceClipState's.
    std::uint32_t gravityVaries = 0u;
    std::uint32_t strongMagnetsOf13 = 0u;
    std::uint32_t resetsBeforeRespawn = 0u;
    std::uint32_t bodyAsOnGround = 0u;
    std::uint32_t countsDistance = 0u;
    CudaStaticConfigurationSection sideEffects{};
    CudaStaticConfigurationSection nextSetup{};
    CudaStaticConfigurationSection bodySetup{};
    CudaStaticConfigurationSection clips{};
    CudaStaticConfigurationSection clipAtCell{};
    CudaStaticConfigurationSection boxes{};
    CudaStaticConfigurationSection boxGroups{};
    CudaStaticConfigurationSection groups{};
    CudaStaticConfigurationSection startDelays{};
    // Empty unless a car can change into another one.
    CudaStaticConfigurationSection carChangesOfAction{};
    CudaStaticConfigurationSection carChanges{};
    CudaStaticConfigurationSection carPointHeightOfSetup{};
    // Empty unless a clip has a script.
    CudaStaticConfigurationSection clipScripts{};
    CudaStaticConfigurationSection scriptBytes{};
    GmVec3 cellSize{};
    GmInt3 firstCell{};
    GmInt3 cellCount{};
    float carPointHeight = 0.0f;
    std::uint32_t carCount = 0u;  // the first setups: each car as it is made
};

// With race clips, one header for each setup of the car follow each other, and
// a car uses the one of its setup.
struct CudaPackedStaticConfigurationHeader {
    static constexpr std::uint32_t SchemaVersion = 2u;
    static constexpr std::uint64_t Magic = 0x4656435544414346ull;

    std::uint64_t magic = Magic;
    std::uint32_t schemaVersion = SchemaVersion;
    std::uint32_t headerSize = sizeof(CudaPackedStaticConfigurationHeader);
    std::uint64_t totalSize = 0u;
    std::uint64_t deterministicHash = 0u;
    VehicleInitialParameters initialParameters{};
    ReplayDynaParameters dynaParameters{};
    CudaVehicleTuning tuning{};
    VehicleWheelSetDefinition wheels{};
    float zoneLinearDampingCoefficient = 1.0f;
    float zoneAngularDampingCoefficient = 1.0f;
    CudaWaterGrid water{};
    CudaStaticConfigurationSection curveKeys{};
    CudaStaticConfigurationSection transmissionValues{};
    CudaStaticConfigurationSection collisionShapes{};
    CudaStaticConfigurationSection materials{};
    CudaStaticConfigurationSection materialIndexByNaturalId{};
    CudaStaticConfigurationSection fakeContactTextureRgb{};
    CudaStaticConfigurationSection forceFields{};
    CudaStaticConfigurationSection waterOccupancy{};
    CudaStaticConfigurationSection waterPlaneIndices{};
    CudaStaticConfigurationSection waterPlanes{};
    // The Vulkan programs know the fields up to here.
    CudaPackedRaceClips raceClips{};
    float linearSpeedCap = 0.0f;  // only with race clips
    std::uint32_t raceClockMs = 0u;
    GmVec3 carScale{1.0f, 1.0f, 1.0f};
    CudaBlockClock blockClock = CudaBlockClock::Still;
    CudaStaticConfigurationSection ticksWithoutFrame{};
    GmVec3 gravity{};  // the setup's, only with race clips
    std::uint32_t magnets = 0u;
    std::uint32_t strongMagnets = 0u;
    std::uint32_t car = 0u;  // RaceCarSetup::car
    // CSceneVehicleCar::SGearedDriveState, once the body follows the tuning.
    float wheelLongitudinalSpan = 0.0f;
    CudaPackedRaceScripts scripts{};
};

// The car's collision shapes, `scale` times as large and as far from its origin
// (ReplayVehicleCollisionModel::SetScale; the wheels' shapes follow the wheels).
std::vector<CudaVehicleCollisionShape> ScaledCollisionShapes(
        std::vector<CudaVehicleCollisionShape> shapes, float scale);

bool PackCudaStaticConfiguration(
        const CudaHostStaticConfiguration &source,
        std::vector<std::byte> *destination,
        CudaPackedStaticConfigurationHeader *header = nullptr) noexcept;

#if defined(__CUDACC__) || defined(FOREVERVALIDATOR_CUDA_CODE_ON_PROCESSOR)
namespace cuda::facts {

__device__ inline const GmBoxAligned &ShapeLocalBounds(
        std::uint32_t,
        const CudaVehicleCollisionShape &shape) {
    return shape.localBounds;
}

__device__ inline const GmIso4 &ShapeBodyPose(
        std::uint32_t,
        const CudaVehicleCollisionShape &shape) {
    return shape.bodyPose;
}

__device__ inline std::uint32_t ShapeWheelIndex(
        std::uint32_t,
        const CudaVehicleCollisionShape &shape) {
    return shape.wheelIndex;
}

__device__ inline std::uint32_t ShapeSurfaceMaterial(
        std::uint32_t,
        const CudaVehicleCollisionShape &shape) {
    return shape.surfaceMaterial;
}

__device__ inline const CudaVehicleTuning &Tuning(
        const CudaPackedStaticConfigurationHeader *configuration) {
    return configuration->tuning;
}

__device__ inline const VehicleWheelDefinition &Wheel(
        const CudaPackedStaticConfigurationHeader *configuration,
        std::uint32_t index) {
    return reinterpret_cast<const VehicleWheelDefinition *>(
            &configuration->wheels.wheels)[index];
}

__device__ inline VehicleWheelAxle WheelAxle(
        const CudaPackedStaticConfigurationHeader *configuration,
        std::uint32_t index) {
    return Wheel(configuration, index).axle;
}

__device__ inline bool WheelKillsLateralSpeed(
        const CudaPackedStaticConfigurationHeader *configuration,
        std::uint32_t index) {
    return Wheel(
            configuration,
            index).killsLateralSpeedOnContact;
}

__device__ inline float WheelRollingRadius(
        const CudaPackedStaticConfigurationHeader *configuration,
        std::uint32_t index) {
    return Wheel(configuration, index).rollingRadius;
}

__device__ inline std::uint32_t WheelForceMode(
        const CudaPackedStaticConfigurationHeader *configuration) {
    return configuration->tuning.wheelForceMode;
}

}  // namespace cuda::facts
#endif

// A car that scripts have given another size, as the search core keeps it for
// every candidate whose car has that size (RaceScriptRun::sizes): the numbers
// of its setup with its own wheels and shapes.
struct CudaSizedCar {
    static constexpr std::uint32_t Count = 2048u, Tries = 4u;
    std::uint32_t tag = 0u;     // of setup and scale, 0: a free place
    std::uint32_t madeIn = 0u;  // the launch that wrote it; later ones read it
    std::uint32_t setup = 0u;
    std::uint32_t scale[3] = {};
    CudaPackedStaticConfigurationHeader numbers{};
    CudaVehicleCollisionShape shapes[8]{};
};

}  // namespace forevervalidator::simulation

#endif
