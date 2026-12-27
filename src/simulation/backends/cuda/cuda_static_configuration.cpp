#include "simulation/backends/cuda/cuda_static_configuration.h"
#include "simulation/backends/cuda/cuda_clear_padding.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <type_traits>
#include <utility>
#include <variant>

#include "engine/game/replay_vehicle_dyna_definition.h"

namespace forevervalidator::simulation {
namespace {

constexpr std::size_t ConfigurationAlignment = 16u;
constexpr std::uint64_t FnvOffset = 1469598103934665603ull;
constexpr std::uint64_t FnvPrime = 1099511628211ull;

std::size_t Align(std::size_t value) {
    return (value + ConfigurationAlignment - 1u) &
           ~(ConfigurationAlignment - 1u);
}

template<typename T>
bool AppendSection(const std::vector<T> &source,
                   std::vector<std::byte> &destination,
                   CudaStaticConfigurationSection &section) {
    static_assert(std::is_trivially_copyable_v<T>);
    static_assert(!std::is_pointer_v<T>);
    if (source.size() > std::numeric_limits<std::uint32_t>::max() ||
        source.size() >
                std::numeric_limits<std::size_t>::max() / sizeof(T)) {
        return false;
    }
    const std::size_t offset = Align(destination.size());
    const std::size_t bytes = source.size() * sizeof(T);
    if (offset > std::numeric_limits<std::size_t>::max() - bytes) {
        return false;
    }
    destination.resize(offset + bytes);
    for (std::size_t index = 0u; index < source.size(); ++index) {
        T value = source[index];
        ClearPadding(value);
        std::memcpy(destination.data() + offset + index * sizeof(T),
                    &value, sizeof(value));
    }
    section.offset = offset;
    section.count = static_cast<std::uint32_t>(source.size());
    section.stride = sizeof(T);
    return true;
}

std::uint64_t HashBytes(const std::vector<std::byte> &bytes) {
    std::uint64_t value = FnvOffset;
    for (std::byte byte : bytes) {
        value ^= static_cast<std::uint8_t>(byte);
        value *= FnvPrime;
    }
    return value;
}

template<typename T>
bool Fits(const std::vector<T> &values, std::uint32_t limit) {
    return values.size() <= limit;
}

bool SliceValid(std::uint32_t first,
                std::uint32_t count,
                std::size_t total) {
    return first <= total && count <= total - first;
}

void CopyGearedDrive(const ReplayVehicleGearedDriveTuning &source,
                     CudaVehicleGearedDriveTuning &target) {
    target.forwardAccelBase = source.forwardAccelBase;
    target.forwardAccelSpeedCoef = source.forwardAccelSpeedCoef;
    target.forwardAccelCapWhenSlipping =
            source.forwardAccelCapWhenSlipping;
    target.forwardAccelCap = source.forwardAccelCap;
    target.speedLimitForce = source.speedLimitForce;
    target.forceZScale = source.forceZScale;
    target.sideForceToDriveTorqueScale =
            source.sideForceToDriveTorqueScale;
    target.slippingSteerTorqueScale = source.slippingSteerTorqueScale;
    target.lateralForceScale = source.lateralForceScale;
    target.slippingSideFrictionScale =
            source.slippingSideFrictionScale;
    target.sideFrictionSlipBlend = source.sideFrictionSlipBlend;
    target.driveSideFrictionSlipBlend =
            source.driveSideFrictionSlipBlend;
    target.slipRatioScale = source.slipRatioScale;
    target.currentForceTorqueMin = source.currentForceTorqueMin;
    target.currentTorqueXScale = source.currentTorqueXScale;
    target.currentTorqueZScale = source.currentTorqueZScale;
    target.perSlippingWheelAccelScale =
            source.perSlippingWheelAccelScale;
    target.lowSpeedBSlippingGripScale =
            source.lowSpeedBSlippingGripScale;
    target.forwardAccelCapWhenSlippingReverse =
            source.forwardAccelCapWhenSlippingReverse;
    target.forwardAccelCapReverse = source.forwardAccelCapReverse;
    target.dirtSlideSideForceScale = source.dirtSlideSideForceScale;
    target.dirtSlideGateScale = source.dirtSlideGateScale;
    target.dirtSlideForwardForceScale =
            source.dirtSlideForwardForceScale;
    target.dirtSlideForwardGateScale =
            source.dirtSlideForwardGateScale;
    target.reverseSpeedNorm = source.transmission.reverseSpeedNorm;
    target.burnout = source.burnout;
    target.input = source.input;
}

void CopyTuningScalars(const ReplayVehicleTuningDefinition &source,
                       CudaVehicleTuning &target) {
    target.engineSpeedNorm = source.engineSpeedNorm;
    target.lowSpeedFrictionMagnitude =
            source.lowSpeedFrictionMagnitude;
    target.lowSpeedLinearDamping = source.lowSpeedLinearDamping;
    target.wheelForceMode =
            static_cast<std::uint32_t>(source.wheelForceMode);
    target.handlingModel =
            static_cast<std::uint32_t>(source.handlingModel);
    target.visual = source.visual;
    target.steering = source.steering;
    target.suspension = source.suspension;
    target.contactResponse = source.contactResponse;
    target.bodyAirResponse = source.bodyAirResponse;
    target.radiusSteering = source.radiusSteering;
    target.slipResponse = source.slipResponse;
    CopyGearedDrive(source.gearedDrive, target.gearedDrive);
    target.water = source.water;
    target.turbo = source.turbo;
    target.feedback = source.feedback;
}

CudaStaticConfigurationBuildResult AddCurve(
        const std::optional<ReplayTuningCurveDefinition> &source,
        CudaTuningCurveId id,
        CudaVehicleTuning &tuning,
        std::vector<CudaTuningCurveKey> &keys,
        std::size_t maximumKeys) {
    CudaTuningCurve &curve =
            tuning.curves[static_cast<std::size_t>(id)];
    curve = {};
    curve.firstKey = static_cast<std::uint32_t>(keys.size());
    curve.interpolation = source.has_value()
            ? static_cast<std::uint32_t>(source->interpolation)
            : 0u;
    curve.reserved = 0u;
    if (!source.has_value()) {
        return CudaStaticConfigurationBuildResult::Success;
    }
    if (source->keys.size() > maximumKeys - keys.size()) {
        return CudaStaticConfigurationBuildResult::CurveOverflow;
    }
    curve.keyCount = static_cast<std::uint32_t>(source->keys.size());
    bool positionsNondecreasing = true;
    float previousPosition = 0.0f;
    bool hasPreviousPosition = false;
    for (const ReplayTuningCurveKey &key : source->keys) {
        if (!std::isfinite(key.position) ||
            (hasPreviousPosition &&
             previousPosition > key.position)) {
            positionsNondecreasing = false;
        }
        previousPosition = key.position;
        hasPreviousPosition = true;
        keys.push_back({key.position, key.value});
    }
    if (positionsNondecreasing) {
        curve.reserved |=
                CudaTuningCurvePositionsNondecreasing;
    }
    return CudaStaticConfigurationBuildResult::Success;
}

CudaStaticConfigurationBuildResult AddCurves(
        const ReplayVehicleTuningCurves &source,
        CudaVehicleTuning &tuning,
        std::vector<CudaTuningCurveKey> &keys,
        std::size_t maximumKeys) {
#define ADD_CURVE(field, id)                                                   \
    do {                                                                       \
        const CudaStaticConfigurationBuildResult result =                      \
                AddCurve(source.field, CudaTuningCurveId::id,                  \
                         tuning, keys, maximumKeys);                           \
        if (result != CudaStaticConfigurationBuildResult::Success) {           \
            return result;                                                     \
        }                                                                      \
    } while (false)
    ADD_CURVE(lateralContactSlowDownFromSpeed,
              LateralContactSlowDownFromSpeed);
    ADD_CURVE(maxSideFrictionFromSpeed, MaxSideFrictionFromSpeed);
    ADD_CURVE(rolloverLateralFromSpeed, RolloverLateralFromSpeed);
    ADD_CURVE(rolloverLateralCoefficientFromAngle,
              RolloverLateralCoefficientFromAngle);
    ADD_CURVE(wheelVisualSteerAngleFromSpeed,
              WheelVisualSteerAngleFromSpeed);
    ADD_CURVE(steeringDriveTorqueFromSpeed,
              SteeringDriveTorqueFromSpeed);
    ADD_CURVE(steerSlowDownFromSpeed, SteerSlowDownFromSpeed);
    ADD_CURVE(suspensionDamperAbsorbModulation,
              SuspensionDamperAbsorbModulation);
    ADD_CURVE(airControlZScale, AirControlZScale);
    ADD_CURVE(radiusSteeringRadiusFromSpeed,
              RadiusSteeringRadiusFromSpeed);
    ADD_CURVE(radiusSteeringMaxFrictionFromSpeed,
              RadiusSteeringMaxFrictionFromSpeed);
    ADD_CURVE(slipResponseAccelFromSpeed, SlipResponseAccelFromSpeed);
    ADD_CURVE(slipResponseSlippingAccelFromSpeed,
              SlipResponseSlippingAccelFromSpeed);
    ADD_CURVE(reverseGearAccelFromSpeed, ReverseGearAccelFromSpeed);
    ADD_CURVE(burnoutRolloverLateralFromSpeedRatio,
              BurnoutRolloverLateralFromSpeedRatio);
    ADD_CURVE(burnoutRadiusFromSpeed, BurnoutRadiusFromSpeed);
    ADD_CURVE(burnoutLateralSpeedFromRadius,
              BurnoutLateralSpeedFromRadius);
    ADD_CURVE(donutRolloverFromSpeed, DonutRolloverFromSpeed);
    ADD_CURVE(burnoutRolloverFromSpeed, BurnoutRolloverFromSpeed);
    ADD_CURVE(splashVerticalImpulse, SplashVerticalImpulse);
    ADD_CURVE(splashHorizontalImpulse, SplashHorizontalImpulse);
    ADD_CURVE(waterFrictionFromSpeed, WaterFrictionFromSpeed);
    ADD_CURVE(surfaceFeedback, SurfaceFeedback);
    ADD_CURVE(vehicleFeedbackRamp1, VehicleFeedbackRamp1);
    ADD_CURVE(vehicleFeedbackRamp0, VehicleFeedbackRamp0);
    ADD_CURVE(vehicleDefault30To100, VehicleDefault30To100);
#undef ADD_CURVE
    return CudaStaticConfigurationBuildResult::Success;
}

CudaStaticConfigurationBuildResult AddTransmissionArray(
        const std::vector<float> &source,
        CudaTransmissionArrayId id,
        CudaVehicleTuning &tuning,
        std::vector<float> &values,
        std::size_t maximumValues) {
    if (source.size() > maximumValues - values.size()) {
        return CudaStaticConfigurationBuildResult::TransmissionOverflow;
    }
    CudaTransmissionArray descriptor;
    descriptor.firstValue =
            static_cast<std::uint32_t>(values.size());
    descriptor.valueCount = static_cast<std::uint32_t>(source.size());
    values.insert(values.end(), source.begin(), source.end());
    tuning.gearedDrive.transmissionArrays[
            static_cast<std::size_t>(id)] = descriptor;
    return CudaStaticConfigurationBuildResult::Success;
}

CudaStaticConfigurationBuildResult AddTransmission(
        const ReplayVehicleTransmissionTuning &source,
        CudaVehicleTuning &tuning,
        std::vector<float> &values,
        std::size_t maximumValues) {
#define ADD_TRANSMISSION(field, id)                                            \
    do {                                                                       \
        const CudaStaticConfigurationBuildResult result =                      \
                AddTransmissionArray(source.field,                             \
                                     CudaTransmissionArrayId::id,              \
                                     tuning, values, maximumValues);           \
        if (result != CudaStaticConfigurationBuildResult::Success) {           \
            return result;                                                     \
        }                                                                      \
    } while (false)
    ADD_TRANSMISSION(gearSpeedRatio, GearSpeedRatio);
    ADD_TRANSMISSION(upshiftThreshold, UpshiftThreshold);
    ADD_TRANSMISSION(downshiftThreshold, DownshiftThreshold);
    ADD_TRANSMISSION(rpmWanted, RpmWanted);
    ADD_TRANSMISSION(targetInputBias, TargetInputBias);
    ADD_TRANSMISSION(rpmDelta, RpmDelta);
#undef ADD_TRANSMISSION
    return CudaStaticConfigurationBuildResult::Success;
}

bool SameTransmission(const ReplayVehicleTransmissionTuning &a,
                      const ReplayVehicleTransmissionTuning &b) {
    return a.gearSpeedRatio == b.gearSpeedRatio &&
           a.upshiftThreshold == b.upshiftThreshold &&
           a.downshiftThreshold == b.downshiftThreshold &&
           a.rpmWanted == b.rpmWanted &&
           a.targetInputBias == b.targetInputBias &&
           a.rpmDelta == b.rpmDelta;
}

// ReplayVehicleSimulation::SetWheelScale
VehicleWheelSetDefinition ScaledWheels(VehicleWheelSetDefinition wheels,
                                       float scale, bool rollingRadius) {
    if (scale == 1.0f) return wheels;
    for (VehicleWheelDefinition &wheel : wheels.wheels) {
        GmVec3 &point = wheel.restSurfacePose.translation;
        point = {point.x * scale, point.y * scale, point.z * scale};
        if (rollingRadius) wheel.rollingRadius *= scale;
    }
    return wheels;
}

// CSceneVehicleCar::UpdateParamsFromTuning
float WheelLongitudinalSpan(const VehicleWheelSetDefinition &wheels) {
    float back = wheels.wheels[0].restSurfacePose.translation.z;
    float front = back;
    for (const VehicleWheelDefinition &wheel : wheels.wheels) {
        const float z = wheel.restSurfacePose.translation.z;
        if (z < back) back = z;
        if (front < z) front = z;
    }
    const float half = (front - back) * 0.5f;
    return half + half;
}

// Every setup the clips can bring the car into. `result` has the original one.
CudaStaticConfigurationBuildResult AddRaceClips(
        const ReplaySimulationDefinition &source,
        CudaHostStaticConfiguration &result,
        const CudaStaticConfigurationBuildLimits &limits) {
    if (!source.raceClips.Active()) {
        return CudaStaticConfigurationBuildResult::Success;
    }
    result.raceClips = source.raceClips;
    result.raceClips.setups.clear();
    const std::vector<CudaForceField> fields = result.forceFields;
    result.forceFields.clear();
    const std::size_t maximumKeys =
            static_cast<std::size_t>(limits.maximumCurveKeys) *
            source.raceClips.setups.size();
    const std::size_t maximumGearValues =
            static_cast<std::size_t>(limits.maximumTransmissionValues) *
            source.raceClips.setups.size();
    for (const RaceCarChoice &choice : source.otherCars) {
        ReplaySimulationDefinition alone;
        alone.vehicle = choice.vehicle;
        CudaHostStaticConfiguration other;
        const CudaStaticConfigurationBuildResult build =
                BuildCudaHostStaticConfiguration(alone, &other, limits);
        if (build != CudaStaticConfigurationBuildResult::Success) {
            return build;
        }
        result.otherCars.push_back(std::move(other));
    }
    for (const RaceCarSetup &car : source.raceClips.setups) {
        if (car.car > result.otherCars.size()) {
            return CudaStaticConfigurationBuildResult::InvalidSource;
        }
        CudaHostStaticConfiguration &model =
                car.car == 0u ? result : result.otherCars[car.car - 1u];
        CudaCarSetup setup;
        setup.car = car.car;
        setup.tuning = model.tuning;
        setup.linearSpeedCap = car.linearSpeedCap;
        setup.gravity = car.gravity;
        setup.magnets = car.magnets;
        setup.strongMagnets = car.strongMagnets;
        setup.scale = car.scale;
        // Only version 2.0, which has the triggers, makes the wheels roll with
        // another radius, and works the body out with a car of the usual size.
        const bool triggers = source.raceClips.WaitsForStart();
        setup.wheels = ScaledWheels(model.wheels, car.scale, triggers);
        setup.wheelLongitudinalSpan = WheelLongitudinalSpan(
                triggers ? model.wheels : setup.wheels);
        setup.dynaParameters = VehicleBodyFromTuning(
                car.tuning.bodyAirResponse,
                triggers ? model.wheels : setup.wheels);
        CopyTuningScalars(car.tuning, setup.tuning);
        // The first setups are the cars as they are made.
        if (result.carSetups.size() > result.otherCars.size()) {
            const CudaStaticConfigurationBuildResult build = AddCurves(
                    car.tuning.curves, setup.tuning, model.curveKeys,
                    maximumKeys);
            if (build != CudaStaticConfigurationBuildResult::Success) {
                return build;
            }
            // Another tuning of the car can have a gearbox of its own.
            const ReplayVehicleTransmissionTuning &gears =
                    car.tuning.gearedDrive.transmission;
            const VehicleSimulationDefinition &made =
                    car.car == 0u ? source.vehicle
                                  : source.otherCars[car.car - 1u].vehicle;
            if (!SameTransmission(
                        gears, made.tuning.gearedDrive.transmission)) {
                const CudaStaticConfigurationBuildResult added =
                        AddTransmission(gears, setup.tuning,
                                        model.transmissionValues,
                                        maximumGearValues);
                if (added != CudaStaticConfigurationBuildResult::Success) {
                    return added;
                }
            }
        }
        result.carSetups.push_back(setup);
        for (CudaForceField field : fields) {
            if (field.type == CudaForceFieldType::Uniform) {
                field.vector = car.gravity;
            }
            result.forceFields.push_back(field);
        }
    }
    return CudaStaticConfigurationBuildResult::Success;
}

// What a car brings along, `car` alone or with the setups of a race.
bool ValidCar(const CudaHostStaticConfiguration &car) {
    for (const CudaTuningCurve &curve : car.tuning.curves) {
        if (!SliceValid(curve.firstKey, curve.keyCount,
                        car.curveKeys.size()) ||
            curve.interpolation >
                    static_cast<std::uint32_t>(
                            ReplayTuningCurveInterpolation::Linear) ||
            (curve.reserved &
             ~CudaTuningCurvePositionsNondecreasing) != 0u) {
            return false;
        }
    }
    for (std::size_t index = 0u;
         index < car.transmissionArrays.size(); ++index) {
        const CudaTransmissionArray &array = car.transmissionArrays[index];
        const CudaTransmissionArray &nested =
                car.tuning.gearedDrive.transmissionArrays[index];
        if (!SliceValid(array.firstValue, array.valueCount,
                        car.transmissionValues.size()) ||
            array.firstValue != nested.firstValue ||
            array.valueCount != nested.valueCount) {
            return false;
        }
    }
    for (std::size_t index = 0u; index < car.collisionShapes.size(); ++index) {
        const CudaVehicleCollisionShape &shape = car.collisionShapes[index];
        if ((shape.parentShapeIndex != UINT32_MAX &&
             shape.parentShapeIndex >= index) ||
            shape.archiveOrder != index ||
            (shape.wheelIndex != UINT32_MAX &&
             shape.wheelIndex >=
                     VehicleWheelSetDefinition::OfficialWheelCount)) {
            return false;
        }
    }
    return true;
}

}  // namespace

std::vector<CudaVehicleCollisionShape> ScaledCollisionShapes(
        std::vector<CudaVehicleCollisionShape> shapes, float scale) {
    if (scale == 1.0f) return shapes;
    std::vector<const CudaVehicleCollisionShape *> inArchiveOrder(
            shapes.size());
    for (const CudaVehicleCollisionShape &shape : shapes) {
        inArchiveOrder[shape.archiveOrder] = &shape;
    }
    // A shape comes behind the one it hangs on in the archive's order.
    for (const CudaVehicleCollisionShape *const entry : inArchiveOrder) {
        CudaVehicleCollisionShape &shape = shapes[static_cast<std::size_t>(
                entry - shapes.data())];
        GmVec3 &radii = shape.localBounds.halfExtents;
        radii = {radii.x * scale, radii.y * scale, radii.z * scale};
        if (shape.wheelIndex == UINT32_MAX) {
            GmVec3 &position = shape.localPose.translation;
            position = {position.x * scale, position.y * scale,
                        position.z * scale};
        }
        if (shape.parentShapeIndex == UINT32_MAX) {
            shape.bodyPose = shape.localPose;
        } else {
            shape.bodyPose.SetMult(shape.localPose,
                                   shapes[shape.parentShapeIndex].bodyPose);
        }
    }
    return shapes;
}

void CudaHostStaticConfiguration::Clear() noexcept {
    *this = {};
}

bool CudaHostStaticConfiguration::Valid(
        const CudaStaticConfigurationBuildLimits &limits) const noexcept {
    const std::size_t setupCount = std::max<std::size_t>(carSetups.size(), 1u);
    if (schemaVersion != SchemaVersion ||
        raceClips.Active() == carSetups.empty() ||
        curveKeys.size() > limits.maximumCurveKeys * setupCount ||
        transmissionValues.size() >
                limits.maximumTransmissionValues * setupCount ||
        !Fits(materials, limits.maximumMaterials) ||
        !Fits(materialIndexByNaturalId,
              limits.maximumMaterialRemapEntries) ||
        !Fits(collisionShapes, limits.maximumCollisionShapes) ||
        forceFields.size() > limits.maximumForceFields * setupCount ||
        forceFields.size() % setupCount != 0u ||
        !Fits(waterOccupancy, limits.maximumWaterCells) ||
        !Fits(waterPlaneIndices, limits.maximumWaterCells) ||
        !Fits(waterPlanes, limits.maximumWaterPlanes)) {
        return false;
    }
    if (!ValidCar(*this) ||
        !std::all_of(otherCars.begin(), otherCars.end(), ValidCar) ||
        std::any_of(carSetups.begin(), carSetups.end(),
                    [&](const CudaCarSetup &setup) {
                        return setup.car > otherCars.size();
                    })) {
        return false;
    }
    if (water.present) {
        const std::uint64_t cellCount =
                static_cast<std::uint64_t>(water.dimensions.x) *
                static_cast<std::uint64_t>(water.dimensions.y);
        if (cellCount != waterOccupancy.size() ||
            (!waterPlaneIndices.empty() &&
             waterPlaneIndices.size() != cellCount)) {
            return false;
        }
    } else if (!waterOccupancy.empty() ||
               !waterPlaneIndices.empty() || !waterPlanes.empty()) {
        return false;
    }
    if (!fakeContactTextureRgb.empty() &&
        fakeContactTextureRgb.size() !=
                VehicleFakeContactTexturePixelBytes) {
        return false;
    }
    return true;
}

CudaStaticConfigurationBuildResult BuildCudaHostStaticConfiguration(
        const ReplaySimulationDefinition &source,
        CudaHostStaticConfiguration *destination,
        const CudaStaticConfigurationBuildLimits &limits) noexcept {
    if (destination == nullptr ||
        !source.vehicle.wheels.IsComplete() ||
        !source.vehicle.collisionModel.IsComplete() ||
        !source.vehicle.materials.IsValid()) {
        return CudaStaticConfigurationBuildResult::InvalidSource;
    }
    try {
        CudaHostStaticConfiguration result;
        result.initialParameters = source.vehicle.initialParameters;
        result.dynaParameters = source.vehicle.dynaParameters;
        result.wheels = source.vehicle.wheels;
        result.zoneLinearDampingCoefficient =
                source.environment.zoneLinearDampingCoefficient;
        result.zoneAngularDampingCoefficient =
                source.environment.zoneAngularDampingCoefficient;
        CopyTuningScalars(source.vehicle.tuning, result.tuning);

        CudaStaticConfigurationBuildResult build = AddCurves(
                source.vehicle.tuning.curves, result.tuning,
                result.curveKeys, limits.maximumCurveKeys);
        if (build != CudaStaticConfigurationBuildResult::Success) {
            return build;
        }
        build = AddTransmission(
                source.vehicle.tuning.gearedDrive.transmission,
                result.tuning, result.transmissionValues,
                limits.maximumTransmissionValues);
        if (build != CudaStaticConfigurationBuildResult::Success) {
            return build;
        }
        result.transmissionArrays =
                result.tuning.gearedDrive.transmissionArrays;

        const auto &sourceShapes =
                source.vehicle.collisionModel.ShapesInArchiveOrder();
        if (!Fits(sourceShapes, limits.maximumCollisionShapes)) {
            return CudaStaticConfigurationBuildResult::
                    CollisionShapeOverflow;
        }
        result.collisionShapes.reserve(sourceShapes.size());
        for (std::size_t index = 0u; index < sourceShapes.size(); ++index) {
            const VehicleCollisionShapeEntry &sourceShape =
                    sourceShapes[index];
            CudaVehicleCollisionShape shape;
            shape.surfaceType = sourceShape.shape.surfaceType;
            shape.localPose = sourceShape.shape.localPose;
            shape.localBounds = sourceShape.shape.localBounds;
            shape.localMaterial = sourceShape.shape.localMaterial;
            shape.surfaceMaterial =
                    static_cast<std::uint32_t>(
                            sourceShape.shape.surfaceMaterial);
            shape.wheelIndex = UINT32_MAX;
            if (sourceShape.wheelRole.has_value()) {
                for (std::uint32_t wheel = 0u;
                     wheel <
                             VehicleWheelSetDefinition::
                                     OfficialWheelCount;
                     ++wheel) {
                    if (result.wheels.wheels[wheel].collisionRole ==
                        *sourceShape.wheelRole) {
                        shape.wheelIndex = wheel;
                        break;
                    }
                }
                if (shape.wheelIndex == UINT32_MAX) {
                    return CudaStaticConfigurationBuildResult::
                            InvalidSource;
                }
            }
            shape.parentShapeIndex =
                    sourceShape.parentShapeIndex.has_value()
                    ? static_cast<std::uint32_t>(
                              *sourceShape.parentShapeIndex)
                    : UINT32_MAX;
            shape.archiveOrder = static_cast<std::uint32_t>(index);
            if (shape.parentShapeIndex == UINT32_MAX) {
                shape.bodyPose = shape.localPose;
            } else {
                if (shape.parentShapeIndex >=
                    result.collisionShapes.size()) {
                    return CudaStaticConfigurationBuildResult::
                            InvalidSource;
                }
                shape.bodyPose.SetMult(
                        shape.localPose,
                        result.collisionShapes[
                                shape.parentShapeIndex].bodyPose);
            }
            result.collisionShapes.push_back(shape);
        }
        std::vector<std::vector<std::uint32_t>> shapeChildren(
                result.collisionShapes.size());
        for (std::uint32_t index = 0u;
             index < result.collisionShapes.size(); ++index) {
            const std::uint32_t parent =
                    result.collisionShapes[index].parentShapeIndex;
            if (parent != UINT32_MAX) {
                shapeChildren[parent].push_back(index);
            }
        }
        std::uint32_t traversalOrder = 0u;
        const auto assignTraversal =
                [&](auto &&self, std::uint32_t index) -> void {
            for (std::uint32_t child : shapeChildren[index]) {
                self(self, child);
            }
            result.collisionShapes[index].traversalOrder =
                    traversalOrder++;
        };
        for (std::uint32_t index = 0u;
             index < result.collisionShapes.size(); ++index) {
            if (result.collisionShapes[index].parentShapeIndex ==
                UINT32_MAX) {
                assignTraversal(assignTraversal, index);
            }
        }

        if (!Fits(source.vehicle.materials.materials,
                  limits.maximumMaterials)) {
            return CudaStaticConfigurationBuildResult::MaterialOverflow;
        }
        if (!Fits(source.vehicle.materials.materialIndexByNaturalId,
                  limits.maximumMaterialRemapEntries)) {
            return CudaStaticConfigurationBuildResult::MaterialOverflow;
        }
        result.materials = source.vehicle.materials.materials;
        result.materialIndexByNaturalId =
                source.vehicle.materials.materialIndexByNaturalId;
        if (source.vehicle.materials.fakeContactTexture.has_value()) {
            result.fakeContactTextureRgb =
                    source.vehicle.materials.fakeContactTexture->
                            rgbPixels;
        }

        if (!Fits(source.environment.forceFields,
                  limits.maximumForceFields)) {
            return CudaStaticConfigurationBuildResult::ForceFieldOverflow;
        }
        result.forceFields.reserve(source.environment.forceFields.size());
        for (const ReplayForceFieldDefinition &field :
             source.environment.forceFields) {
            CudaForceField flattened;
            if (const auto *uniform =
                        std::get_if<ReplayUniformForceFieldDefinition>(
                                &field)) {
                flattened.type = CudaForceFieldType::Uniform;
                flattened.vector = uniform->acceleration;
            } else if (const auto *ball =
                               std::get_if<
                                       ReplayBallForceFieldDefinition>(
                                       &field)) {
                flattened.type = CudaForceFieldType::Ball;
                flattened.vector = ball->center;
                flattened.radius = ball->radius;
                flattened.strength = ball->strength;
            } else {
                return CudaStaticConfigurationBuildResult::InvalidSource;
            }
            result.forceFields.push_back(flattened);
        }

        if (source.environment.water.has_value()) {
            const ReplayWaterDefinition &sourceWater =
                    *source.environment.water;
            const WaterOccupancyGrid &grid =
                    sourceWater.OccupancyGrid();
            const std::uint64_t cellCount =
                    static_cast<std::uint64_t>(grid.dimensions.x) *
                    static_cast<std::uint64_t>(grid.dimensions.y);
            if (cellCount > limits.maximumWaterCells ||
                grid.cells.size() != cellCount ||
                (!grid.planeIndices.empty() &&
                 grid.planeIndices.size() != cellCount)) {
                return CudaStaticConfigurationBuildResult::
                        WaterCellOverflow;
            }
            if (!Fits(grid.planes, limits.maximumWaterPlanes)) {
                return CudaStaticConfigurationBuildResult::
                        WaterPlaneOverflow;
            }
            result.water.present = true;
            result.water.cellSize = grid.cellSize;
            result.water.origin = grid.origin;
            result.water.dimensions = grid.dimensions;
            result.water.outsideOccupancy =
                    static_cast<std::uint32_t>(grid.outside);
            result.water.outsidePlaneIndex = grid.outsidePlaneIndex;
            result.water.surfaceHeight = sourceWater.SurfaceHeight();
            result.water.secondaryCullHeight =
                    sourceWater.SecondaryCullHeight();
            result.waterOccupancy.reserve(grid.cells.size());
            for (WaterOccupancy occupancy : grid.cells) {
                result.waterOccupancy.push_back(
                        static_cast<std::uint8_t>(occupancy));
            }
            result.waterPlaneIndices = grid.planeIndices;
            result.waterPlanes = grid.planes;
        }

        result.raceClockMs = source.raceClockMs;
        if (!source.blockPeriodsMs.empty()) {
            result.blockClock = source.blocksMoveFromRaceStart
                    ? CudaBlockClock::RaceTime
                    : CudaBlockClock::RaceClock;
            result.ticksWithoutFrame = source.ticksWithoutFrame;
        }
        build = AddRaceClips(source, result, limits);
        if (build != CudaStaticConfigurationBuildResult::Success) {
            return build;
        }

        std::vector<std::byte> canonical;
        if (!PackCudaStaticConfiguration(result, &canonical)) {
            return CudaStaticConfigurationBuildResult::InvalidSource;
        }
        result.deterministicHash = HashBytes(canonical);
        if (!result.Valid(limits)) {
            return CudaStaticConfigurationBuildResult::InvalidSource;
        }
        *destination = std::move(result);
        return CudaStaticConfigurationBuildResult::Success;
    } catch (const std::bad_alloc &) {
        return CudaStaticConfigurationBuildResult::AllocationFailed;
    } catch (...) {
        return CudaStaticConfigurationBuildResult::InvalidSource;
    }
}

namespace {

bool AppendRaceClips(const RaceClipPlan &plan,
                     std::vector<std::byte> &bytes,
                     CudaPackedRaceClips &packed) {
    return AppendSection(plan.sideEffects, bytes, packed.sideEffects) &&
           AppendSection(plan.nextSetup, bytes, packed.nextSetup) &&
           AppendSection(plan.bodySetup, bytes, packed.bodySetup) &&
           AppendSection(plan.clips, bytes, packed.clips) &&
           AppendSection(plan.clipAtCell, bytes, packed.clipAtCell) &&
           AppendSection(plan.boxes, bytes, packed.boxes) &&
           AppendSection(plan.boxGroups, bytes, packed.boxGroups) &&
           AppendSection(plan.groups, bytes, packed.groups) &&
           AppendSection(plan.startDelays, bytes, packed.startDelays) &&
           AppendSection(plan.carChangesOfAction, bytes,
                         packed.carChangesOfAction) &&
           AppendSection(plan.carChanges, bytes, packed.carChanges) &&
           AppendSection(plan.carPointHeightOfSetup, bytes,
                         packed.carPointHeightOfSetup) &&
           AppendSection(plan.clipScripts, bytes, packed.clipScripts) &&
           AppendSection(plan.scriptBytes, bytes, packed.scriptBytes);
}

// The header at place `index`: sections are counted from their own header.
// `car` has the sections of the setup's car.
CudaPackedStaticConfigurationHeader HeaderOfSetup(
        const CudaPackedStaticConfigurationHeader &car,
        const CudaCarSetup &setup,
        std::size_t index,
        std::size_t setupCount) {
    CudaPackedStaticConfigurationHeader header = car;
    header.car = setup.car;
    header.wheelLongitudinalSpan = setup.wheelLongitudinalSpan;
    header.dynaParameters = setup.dynaParameters;
    header.tuning = setup.tuning;
    header.linearSpeedCap = setup.linearSpeedCap;
    header.wheels = setup.wheels;
    header.gravity = setup.gravity;
    header.magnets = setup.magnets ? 1u : 0u;
    header.strongMagnets = setup.strongMagnets ? 1u : 0u;
    header.carScale = setup.scale;
    const std::uint64_t before = index * sizeof(header);
    header.totalSize -= before;
    for (CudaStaticConfigurationSection *section :
         {&header.curveKeys, &header.transmissionValues,
          &header.collisionShapes, &header.materials,
          &header.materialIndexByNaturalId, &header.fakeContactTextureRgb,
          &header.forceFields, &header.waterOccupancy,
          &header.waterPlaneIndices, &header.waterPlanes,
          &header.raceClips.sideEffects, &header.raceClips.nextSetup,
          &header.raceClips.bodySetup,
          &header.raceClips.clips, &header.raceClips.clipAtCell,
          &header.raceClips.boxes, &header.raceClips.boxGroups,
          &header.raceClips.groups, &header.raceClips.startDelays,
          &header.raceClips.carChangesOfAction, &header.raceClips.carChanges,
          &header.raceClips.carPointHeightOfSetup,
          &header.raceClips.clipScripts, &header.raceClips.scriptBytes,
          &header.ticksWithoutFrame}) {
        section->offset -= before;
    }
    header.forceFields.count /= static_cast<std::uint32_t>(setupCount);
    header.forceFields.offset += static_cast<std::uint64_t>(index) *
                                 header.forceFields.count *
                                 header.forceFields.stride;
    return header;
}

// The car's shapes in the order the tree is walked. Collision detection is
// traversal ordered; this makes its hot lookup direct while the shapes keep
// their place in the archive for diagnostics.
std::vector<CudaVehicleCollisionShape> ShapesInTraversalOrder(
        std::vector<CudaVehicleCollisionShape> shapes) {
    std::sort(shapes.begin(), shapes.end(),
              [](const CudaVehicleCollisionShape &left,
                 const CudaVehicleCollisionShape &right) {
                  return left.traversalOrder < right.traversalOrder;
              });
    std::vector<std::uint32_t> packedIndexByArchiveOrder(shapes.size());
    for (std::uint32_t index = 0u; index < shapes.size(); ++index) {
        packedIndexByArchiveOrder[shapes[index].archiveOrder] = index;
    }
    for (CudaVehicleCollisionShape &shape : shapes) {
        if (shape.parentShapeIndex != UINT32_MAX) {
            shape.parentShapeIndex =
                    packedIndexByArchiveOrder[shape.parentShapeIndex];
        }
    }
    return shapes;
}

// What a car brings along.
bool AppendCar(const CudaHostStaticConfiguration &car,
               std::vector<std::byte> &bytes,
               CudaPackedStaticConfigurationHeader &packed) {
    return AppendSection(car.curveKeys, bytes, packed.curveKeys) &&
           AppendSection(car.transmissionValues, bytes,
                         packed.transmissionValues) &&
           AppendSection(ShapesInTraversalOrder(car.collisionShapes), bytes,
                         packed.collisionShapes) &&
           AppendSection(car.materials, bytes, packed.materials) &&
           AppendSection(car.materialIndexByNaturalId, bytes,
                         packed.materialIndexByNaturalId) &&
           AppendSection(car.fakeContactTextureRgb, bytes,
                         packed.fakeContactTextureRgb);
}

}  // namespace

bool PackCudaStaticConfiguration(
        const CudaHostStaticConfiguration &source,
        std::vector<std::byte> *destination,
        CudaPackedStaticConfigurationHeader *header) noexcept {
    if (destination == nullptr || !source.Valid()) {
        return false;
    }
    try {
        CudaPackedStaticConfigurationHeader packed;
        packed.deterministicHash = source.deterministicHash;
        packed.initialParameters = source.initialParameters;
        packed.dynaParameters = source.dynaParameters;
        packed.tuning = source.tuning;
        packed.wheels = source.wheels;
        packed.zoneLinearDampingCoefficient =
                source.zoneLinearDampingCoefficient;
        packed.zoneAngularDampingCoefficient =
                source.zoneAngularDampingCoefficient;
        packed.water = source.water;
        packed.raceClockMs = source.raceClockMs;
        packed.blockClock = source.blockClock;
        const std::size_t setupCount =
                std::max<std::size_t>(source.carSetups.size(), 1u);
        packed.raceClips.setupCount =
                static_cast<std::uint32_t>(source.carSetups.size());
        packed.raceClips.waitsForStart =
                source.raceClips.WaitsForStart() ? 1u : 0u;
        packed.raceClips.hasMagnets = source.raceClips.hasMagnets ? 1u : 0u;
        packed.raceClips.strongMagnetsOf13 =
                source.raceClips.strongMagnetsOf13 ? 1u : 0u;
        packed.raceClips.bodyAsOnGround =
                source.raceClips.bodyAsOnGround ? 1u : 0u;
        packed.raceClips.countsDistance =
                source.raceClips.countsDistance ? 1u : 0u;
        packed.raceClips.resetsBeforeRespawn =
                source.raceClips.resetsBeforeRespawn ? 1u : 0u;
        packed.raceClips.cellSize = source.raceClips.cellSize;
        packed.raceClips.firstCell = source.raceClips.firstCell;
        packed.raceClips.cellCount = source.raceClips.cellCount;
        packed.raceClips.carPointHeight = source.raceClips.carPointHeight;
        packed.raceClips.carCount = source.carSetups.empty()
                ? 0u
                : static_cast<std::uint32_t>(source.otherCars.size() + 1u);
        std::vector<std::byte> bytes(sizeof(packed) * setupCount,
                                     std::byte{0});
        if (!AppendCar(source, bytes, packed) ||
            !AppendSection(source.forceFields, bytes,
                           packed.forceFields) ||
            !AppendSection(source.waterOccupancy, bytes,
                           packed.waterOccupancy) ||
            !AppendSection(source.waterPlaneIndices, bytes,
                           packed.waterPlaneIndices) ||
            !AppendSection(source.waterPlanes, bytes,
                           packed.waterPlanes) ||
            !AppendSection(source.ticksWithoutFrame, bytes,
                           packed.ticksWithoutFrame)) {
            return false;
        }
        if (!source.carSetups.empty() &&
            !AppendRaceClips(source.raceClips, bytes, packed.raceClips)) {
            return false;
        }
        // A header for each car, with its sections.
        std::vector<CudaPackedStaticConfigurationHeader> cars{packed};
        for (const CudaHostStaticConfiguration &other : source.otherCars) {
            CudaPackedStaticConfigurationHeader car = packed;
            car.initialParameters = other.initialParameters;
            if (!AppendCar(other, bytes, car)) {
                return false;
            }
            cars.push_back(car);
        }
        // Cars of several sizes have shapes for each setup.
        std::vector<CudaStaticConfigurationSection> shapesOfSetup;
        if (source.raceClips.changesScale) {
            for (const CudaCarSetup &setup : source.carSetups) {
                const CudaHostStaticConfiguration &car =
                        setup.car == 0u ? source
                                        : source.otherCars[setup.car - 1u];
                shapesOfSetup.emplace_back();
                if (!AppendSection(
                            ScaledCollisionShapes(
                                    ShapesInTraversalOrder(
                                            car.collisionShapes),
                                    setup.scale),
                            bytes, shapesOfSetup.back())) {
                    return false;
                }
            }
        }
        for (CudaPackedStaticConfigurationHeader &car : cars) {
            car.totalSize = bytes.size();
        }
        packed = cars.front();
        for (std::size_t index = 0u; index < source.carSetups.size();
             ++index) {
            const CudaCarSetup &setup = source.carSetups[index];
            CudaPackedStaticConfigurationHeader &car = cars[setup.car];
            if (!shapesOfSetup.empty()) {
                car.collisionShapes = shapesOfSetup[index];
            }
            CudaPackedStaticConfigurationHeader own =
                    HeaderOfSetup(car, setup, index, setupCount);
            ClearPadding(own);
            std::memcpy(bytes.data() + index * sizeof(own), &own,
                        sizeof(own));
            if (index == 0u) {
                packed = own;
            }
        }
        ClearPadding(packed);
        std::memcpy(bytes.data(), &packed, sizeof(packed));
        *destination = std::move(bytes);
        if (header != nullptr) {
            *header = packed;
        }
        return true;
    } catch (...) {
        return false;
    }
}

static_assert(std::is_trivially_copyable_v<CudaVehicleTuning>);
static_assert(std::is_standard_layout_v<CudaVehicleTuning>);
static_assert(std::is_trivially_copyable_v<
              CudaPackedStaticConfigurationHeader>);
static_assert(std::is_standard_layout_v<
              CudaPackedStaticConfigurationHeader>);

}  // namespace forevervalidator::simulation
