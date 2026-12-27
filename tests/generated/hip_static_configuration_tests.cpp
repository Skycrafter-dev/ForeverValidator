// Generated from tests/cuda_static_configuration_tests.cpp by tools/hipify_backend.py. Do not edit.
#include "engine/game/replay_vehicle_dyna_definition.h"
#include "simulation/backends/hip/generated/hip_clear_padding.h"
#include "simulation/backends/hip/generated/hip_static_configuration.h"
#include "simulation/backends/hip/generated/hip_static_configuration_storage.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <optional>
#include <tuple>
#include <type_traits>
#include <vector>

namespace {

GmIso4 IdentityAt(float x, float y, float z) {
    GmIso4 result{};
    result.rotation.basisX = {1.0f, 0.0f, 0.0f};
    result.rotation.basisY = {0.0f, 1.0f, 0.0f};
    result.rotation.basisZ = {0.0f, 0.0f, 1.0f};
    result.translation = {x, y, z};
    return result;
}

ReplaySimulationDefinition BuildDefinition() {
    ReplaySimulationDefinition result;
    result.environment.zoneLinearDampingCoefficient = 0.75f;
    result.environment.zoneAngularDampingCoefficient = 0.5f;
    result.environment.forceFields.push_back(
            ReplayUniformForceFieldDefinition{{0.0f, -10.0f, 0.0f}});
    result.environment.forceFields.push_back(
            ReplayBallForceFieldDefinition{
                    {10.0f, 20.0f, 30.0f}, 5.0f, -2.0f});
    std::optional<ReplayWaterDefinition> water =
            ReplayWaterDefinition::Create(
                    {4.0f, 4.0f}, {-8.0f, -8.0f}, {2u, 2u},
                    WaterOccupancy::Dry, 3.0f, -100.0f);
    water->MarkWaterCell({1u, 0u});
    result.environment.water = std::move(*water);

    result.vehicle.tuning = MakeDefaultVehicleTuningDefinition();
    result.vehicle.tuning.handlingModel =
            ReplayVehicleHandlingModel::GearedDrive;
    result.vehicle.tuning.curves.maxSideFrictionFromSpeed =
            ReplayTuningCurveDefinition{
                    ReplayTuningCurveInterpolation::Linear,
                    {{0.0f, 1.0f}, {100.0f, 0.5f}}};
    ReplayVehicleTransmissionTuning &transmission =
            result.vehicle.tuning.gearedDrive.transmission;
    transmission.gearSpeedRatio = {1.0f, 2.0f, 3.0f};
    transmission.upshiftThreshold = {0.0f, 0.5f, 0.8f};
    transmission.downshiftThreshold = {0.0f, 0.2f, 0.4f};
    transmission.rpmWanted = {0.0f, 0.6f, 0.9f};
    transmission.targetInputBias = {0.0f, 0.0f, 0.1f};
    transmission.rpmDelta = {0.0f, 0.1f, 0.0f};

    for (std::size_t index = 0u;
         index < result.vehicle.wheels.wheels.size(); ++index) {
        VehicleWheelDefinition &wheel =
                result.vehicle.wheels.wheels[index];
        wheel.surfaceId = VehicleWheelSurfaceIdForIndex(index);
        wheel.collisionRole = VehicleWheelCollisionRole(index);
        wheel.rollingRadius = 0.4f;
        wheel.restSurfacePose =
                IdentityAt(static_cast<float>(index), -0.5f, 1.0f);
    }

    VehicleCollisionShapeDefinition bodyShape;
    bodyShape.localPose = IdentityAt(0.0f, 0.25f, 0.0f);
    bodyShape.localBounds.halfExtents = {1.0f, 0.5f, 2.0f};
    result.vehicle.collisionModel.AddBodyShape(bodyShape);
    for (std::size_t index = 0u; index < 4u; ++index) {
        VehicleCollisionShapeDefinition wheelShape;
        wheelShape.localPose =
                IdentityAt(static_cast<float>(index), -0.5f, 1.0f);
        result.vehicle.collisionModel.SetWheelShape(
                VehicleWheelCollisionRole(index), wheelShape, 0u);
    }

    VehicleMaterialDefinition material;
    material.naturalId = 7u;
    material.usesFakeContactTexture = true;
    result.vehicle.materials.materials.push_back(material);
    result.vehicle.materials.materialIndexByNaturalId.push_back(0u);
    VehicleFakeContactTextureDefinition texture;
    texture.rgbPixels.assign(
            VehicleFakeContactTexturePixelBytes, 0x5au);
    result.vehicle.materials.fakeContactTexture = std::move(texture);
    return result;
}

constexpr std::optional<ReplayTuningCurveDefinition>
        ReplayVehicleTuningCurves::*Curves[] = {
        &ReplayVehicleTuningCurves::lateralContactSlowDownFromSpeed,
        &ReplayVehicleTuningCurves::maxSideFrictionFromSpeed,
        &ReplayVehicleTuningCurves::rolloverLateralFromSpeed,
        &ReplayVehicleTuningCurves::rolloverLateralCoefficientFromAngle,
        &ReplayVehicleTuningCurves::wheelVisualSteerAngleFromSpeed,
        &ReplayVehicleTuningCurves::steeringDriveTorqueFromSpeed,
        &ReplayVehicleTuningCurves::steerSlowDownFromSpeed,
        &ReplayVehicleTuningCurves::suspensionDamperAbsorbModulation,
        &ReplayVehicleTuningCurves::airControlZScale,
        &ReplayVehicleTuningCurves::radiusSteeringRadiusFromSpeed,
        &ReplayVehicleTuningCurves::radiusSteeringMaxFrictionFromSpeed,
        &ReplayVehicleTuningCurves::slipResponseAccelFromSpeed,
        &ReplayVehicleTuningCurves::slipResponseSlippingAccelFromSpeed,
        &ReplayVehicleTuningCurves::reverseGearAccelFromSpeed,
        &ReplayVehicleTuningCurves::burnoutRolloverLateralFromSpeedRatio,
        &ReplayVehicleTuningCurves::burnoutRadiusFromSpeed,
        &ReplayVehicleTuningCurves::burnoutLateralSpeedFromRadius,
        &ReplayVehicleTuningCurves::donutRolloverFromSpeed,
        &ReplayVehicleTuningCurves::burnoutRolloverFromSpeed,
        &ReplayVehicleTuningCurves::splashVerticalImpulse,
        &ReplayVehicleTuningCurves::splashHorizontalImpulse,
        &ReplayVehicleTuningCurves::waterFrictionFromSpeed,
        &ReplayVehicleTuningCurves::surfaceFeedback,
        &ReplayVehicleTuningCurves::vehicleFeedbackRamp1,
        &ReplayVehicleTuningCurves::vehicleFeedbackRamp0,
        &ReplayVehicleTuningCurves::vehicleDefault30To100,
};

// Every setup has its curve keys behind the others': with a few hundred keys
// before them, each curve must still name its own, and the wheels must be whole.
bool CheckCurvesOfSetups() {
    using namespace forevervalidator::simulation;
    static_assert(sizeof(Curves) / sizeof(Curves[0]) == HipTuningCurveCount);
    ReplaySimulationDefinition source = BuildDefinition();
    const auto fill = [](ReplayVehicleTuningCurves &curves, float setup) {
        for (std::size_t id = 0u; id < HipTuningCurveCount; ++id) {
            ReplayTuningCurveDefinition curve;
            curve.interpolation = ReplayTuningCurveInterpolation::Linear;
            for (std::size_t key = 0u; key < 2u + id % 5u; ++key) {
                curve.keys.push_back(
                        {static_cast<float>(key),
                         setup * 1000.0f + static_cast<float>(10u * id + key)});
            }
            curves.*Curves[id] = curve;
        }
    };
    fill(source.vehicle.tuning.curves, 0.0f);
    auto &wheels = source.vehicle.wheels.wheels;
    for (std::size_t index = 0u; index < wheels.size(); ++index) {
        const float first = 100.0f * static_cast<float>(index + 1u);
        VehicleWheelDefinition &wheel = wheels[index];
        wheel.forceApplicationPoint = {first, first + 1.0f, first + 2.0f};
        wheel.initialSurfacePoint = {first + 3.0f, first + 4.0f, first + 5.0f};
        wheel.restSurfacePose.rotation.basisX = {first + 6.0f, first + 7.0f,
                                                 first + 8.0f};
        wheel.restSurfacePose.rotation.basisY = {first + 9.0f, first + 10.0f,
                                                 first + 11.0f};
        wheel.restSurfacePose.rotation.basisZ = {first + 12.0f, first + 13.0f,
                                                 first + 14.0f};
    }
    TMUnlimiterClips clips;
    for (std::uint32_t cell = 1u; cell <= 6u; ++cell) {
        clips.clips.push_back(
                {static_cast<std::uint32_t>(clips.triggers.size()),
                 {{ETMUnlimiterEffect::SetGravity,
                   static_cast<float>(cell),
                   {}}}});
        clips.triggers.push_back(
                {{{cell, 1u, 1u}}, EMediaClipCondition::None, 0.0f});
    }
    source.raceClips = BuildRaceClipPlan(
            clips, ETMUnlimiterVersion::V12, EMapWorld::TMUnlimiter,
            {32.0f, 8.0f, 32.0f}, source.vehicle);
    std::vector<RaceCarSetup> &setups = source.raceClips.setups;
    for (std::size_t index = 1u; index < setups.size(); ++index) {
        fill(setups[index].tuning.curves, static_cast<float>(index));
    }
    HipHostStaticConfiguration configuration;
    std::vector<std::byte> packed;
    if (BuildHipHostStaticConfiguration(source, &configuration) !=
                HipStaticConfigurationBuildResult::Success ||
        !PackHipStaticConfiguration(configuration, &packed)) {
        std::cerr << "the curves of the setups were not packed\n";
        return false;
    }
    if (setups.size() < 5u) {
        std::cerr << "too few setups to test their curves\n";
        return false;
    }
    bool okay = true;
    for (std::size_t index = 0u; index < setups.size(); ++index) {
        const std::byte *at =
                packed.data() +
                index * sizeof(HipPackedStaticConfigurationHeader);
        HipPackedStaticConfigurationHeader header;
        std::memcpy(&header, at, sizeof(header));
        const auto same3 = [](const GmVec3 &a, const GmVec3 &b) {
            return a.x == b.x && a.y == b.y && a.z == b.z;
        };
        for (std::size_t id = 0u; id < wheels.size(); ++id) {
            const VehicleWheelDefinition &wheel = header.wheels.wheels[id];
            const GmMat3 &turn = wheel.restSurfacePose.rotation;
            const GmMat3 &made = wheels[id].restSurfacePose.rotation;
            if (!same3(wheel.forceApplicationPoint,
                       wheels[id].forceApplicationPoint) ||
                !same3(wheel.initialSurfacePoint,
                       wheels[id].initialSurfacePoint) ||
                !same3(turn.basisX, made.basisX) ||
                !same3(turn.basisY, made.basisY) ||
                !same3(turn.basisZ, made.basisZ)) {
                std::cerr << "wheel " << id << " of setup " << index
                          << " is another one\n";
                okay = false;
            }
        }
        for (std::size_t id = 0u; id < HipTuningCurveCount; ++id) {
            const HipTuningCurve &curve = header.tuning.curves[id];
            const std::vector<ReplayTuningCurveKey> &keys =
                    (setups[index].tuning.curves.*Curves[id])->keys;
            bool same = curve.keyCount == keys.size() &&
                        curve.interpolation ==
                                static_cast<std::uint32_t>(
                                        ReplayTuningCurveInterpolation::
                                                Linear);
            for (std::size_t key = 0u; same && key < keys.size(); ++key) {
                HipTuningCurveKey value;
                std::memcpy(&value,
                            at + header.curveKeys.offset +
                                    (curve.firstKey + key) * sizeof(value),
                            sizeof(value));
                same = value.position == keys[key].position &&
                       value.value == keys[key].value;
            }
            if (!same) {
                std::cerr << "curve " << id << " of setup " << index
                          << " is another one (first key "
                          << curve.firstKey << ")\n";
                okay = false;
            }
        }
    }
    return okay;
}

// A map whose clips change the car: one header for each setup, each with its
// own car and gravity, all finding the same shared tables.
bool CheckRaceClips() {
    using namespace forevervalidator::simulation;
    ReplaySimulationDefinition source = BuildDefinition();
    TMUnlimiterClips clips;
    for (const auto &[cell, effect, value] :
         {std::tuple{1u, ETMUnlimiterEffect::SetGravity, 5.0f},
          std::tuple{2u, ETMUnlimiterEffect::SetYellowBoostDuration, 500.0f},
          std::tuple{3u, ETMUnlimiterEffect::SetMaximumSpeedForward,
                     200.0f}}) {
        clips.clips.push_back(
                {static_cast<std::uint32_t>(clips.triggers.size()),
                 {{effect, value, {}}}});
        clips.triggers.push_back(
                {{{cell, 1u, 1u}}, EMediaClipCondition::None, 0.0f});
    }
    source.raceClips = BuildRaceClipPlan(
            clips, ETMUnlimiterVersion::V12, EMapWorld::TMUnlimiter,
            {32.0f, 8.0f, 32.0f}, source.vehicle);
    // One has another gearbox, as another tuning of the car can have.
    std::vector<float> &gears = source.raceClips.setups.back()
                                        .tuning.gearedDrive.transmission
                                        .gearSpeedRatio;
    gears = {7.0f, 6.0f, 5.0f};
    HipHostStaticConfiguration configuration;
    std::vector<std::byte> packed;
    HipPackedStaticConfigurationHeader first;
    if (BuildHipHostStaticConfiguration(source, &configuration) !=
                HipStaticConfigurationBuildResult::Success ||
        !configuration.Valid() ||
        !PackHipStaticConfiguration(configuration, &packed, &first) ||
        source.raceClips.setups.size() < 2u ||
        first.raceClips.setupCount != source.raceClips.setups.size()) {
        std::cerr << "race clips were not packed\n";
        return false;
    }
    for (std::size_t index = 0u; index < source.raceClips.setups.size();
         ++index) {
        const RaceCarSetup &car = source.raceClips.setups[index];
        const std::byte *at =
                packed.data() +
                index * sizeof(HipPackedStaticConfigurationHeader);
        HipPackedStaticConfigurationHeader header;
        std::memcpy(&header, at, sizeof(header));
        HipForceField field;
        HipVehicleCollisionShape shape;
        HipTuningCurveKey key;
        std::memcpy(&field, at + header.forceFields.offset, sizeof(field));
        std::memcpy(&shape, at + header.collisionShapes.offset, sizeof(shape));
        const HipTuningCurve &curve = header.tuning.curves[
                static_cast<std::size_t>(
                        HipTuningCurveId::MaxSideFrictionFromSpeed)];
        std::memcpy(&key,
                    at + header.curveKeys.offset +
                            (curve.firstKey + 1u) * sizeof(key),
                    sizeof(key));
        const ReplayDynaParameters body = VehicleBodyFromTuning(
                car.tuning.bodyAirResponse, source.vehicle.wheels);
        const HipTransmissionArray &ratios =
                header.tuning.gearedDrive.transmissionArrays[
                        static_cast<std::size_t>(
                                HipTransmissionArrayId::GearSpeedRatio)];
        std::vector<float> packedGears(ratios.valueCount);
        std::memcpy(packedGears.data(),
                    at + header.transmissionValues.offset +
                            ratios.firstValue * sizeof(float),
                    packedGears.size() * sizeof(float));
        if (packedGears !=
                    car.tuning.gearedDrive.transmission.gearSpeedRatio ||
            header.forceFields.count != 2u ||
            field.vector.y != car.gravity.y || shape.parentShapeIndex != 4u ||
            curve.keyCount != 2u || key.value != 0.5f ||
            header.linearSpeedCap != car.linearSpeedCap ||
            header.dynaParameters.mass != body.mass) {
            std::cerr << "car " << index << " of the race clips is wrong\n";
            return false;
        }
    }
    return true;
}

// A map whose clips change the car's size: the wheels stand closer, the body's
// shape is smaller, and the shapes of the wheels only have another radius.
bool CheckCarSize() {
    using namespace forevervalidator::simulation;
    ReplaySimulationDefinition source = BuildDefinition();
    TMUnlimiterClips clips;
    clips.clips.push_back({0u, {{ETMUnlimiterEffect::SetCarScale, 0.5f, {}}}});
    clips.triggers.push_back(
            {{{1u, 1u, 1u}}, EMediaClipCondition::None, 0.0f});
    source.raceClips = BuildRaceClipPlan(
            clips, ETMUnlimiterVersion::V13, EMapWorld::TMUnlimiter13,
            {32.0f, 8.0f, 32.0f}, source.vehicle);
    HipHostStaticConfiguration configuration;
    std::vector<std::byte> packed;
    HipPackedStaticConfigurationHeader first;
    if (!source.raceClips.changesScale ||
        BuildHipHostStaticConfiguration(source, &configuration) !=
                HipStaticConfigurationBuildResult::Success ||
        !PackHipStaticConfiguration(configuration, &packed, &first)) {
        std::cerr << "a car of another size was not packed\n";
        return false;
    }
    for (std::size_t index = 0u; index < source.raceClips.setups.size();
         ++index) {
        const float scale = source.raceClips.setups[index].scale;
        const std::byte *at =
                packed.data() +
                index * sizeof(HipPackedStaticConfigurationHeader);
        HipPackedStaticConfigurationHeader header;
        std::memcpy(&header, at, sizeof(header));
        HipVehicleCollisionShape wheelShape;
        HipVehicleCollisionShape body;
        const std::byte *const shapes = at + header.collisionShapes.offset;
        std::memcpy(&wheelShape, shapes + sizeof(body), sizeof(wheelShape));
        std::memcpy(&body, shapes + 4u * sizeof(body), sizeof(body));
        const VehicleWheelDefinition &wheel = header.wheels.wheels[1];
        if (header.collisionShapes.count != 5u || header.carScale.x != scale ||
            header.carScale.y != scale || header.carScale.z != scale ||
            wheel.restSurfacePose.translation.y != -0.5f * scale ||
            wheel.rollingRadius != 0.4f ||
            body.localBounds.halfExtents.z != 2.0f * scale ||
            body.bodyPose.translation.y != 0.25f * scale ||
            wheelShape.localPose.translation.y != -0.5f ||
            wheelShape.bodyPose.translation.y != -0.5f + 0.25f * scale) {
            std::cerr << "car " << index << " has a wrong size\n";
            return false;
        }
    }
    return source.raceClips.setups.size() == 2u;
}

// Only the bytes between fields are cleared, `count` of them.
template<typename T>
bool ClearsGaps(const char *name, std::size_t count) {
    using namespace forevervalidator::simulation;
    static_assert(std::is_trivially_copyable_v<T>);
    const auto cleared = std::make_unique<T>();
    std::memset(static_cast<void *>(cleared.get()), 0xff, sizeof(T));
    ClearPadding(*cleared);
    std::vector<unsigned char> bytes(sizeof(T));
    std::memcpy(bytes.data(), cleared.get(), sizeof(T));
    std::size_t zeros = 0u;
    for (const unsigned char byte : bytes) zeros += byte == 0u ? 1u : 0u;
    if (zeros != count) {
        std::cerr << name << ": " << zeros << " bytes cleared, not " << count
                  << "\n";
        return false;
    }
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 15
    // (its older versions clear bytes of fields)
    const auto expected = std::make_unique<T>();
    std::memset(static_cast<void *>(expected.get()), 0xff, sizeof(T));
    __builtin_clear_padding(expected.get());
    if (std::memcmp(bytes.data(), expected.get(), sizeof(T)) != 0) {
        std::cerr << name << ": other bytes than those between its fields\n";
        return false;
    }
#endif
    return true;
}

template<typename T>
bool ElementsClearGaps(const std::vector<T> &, const char *name,
                       std::size_t count) {
    return ClearsGaps<T>(name, count);
}

// Every type that is uploaded.
bool CheckPadding() {
    using namespace forevervalidator::simulation;
    const HipHostStaticConfiguration car;
    const RaceClipPlan clips;
    const RaceScriptPlan scripts;
    const HipHostScene scene;
    bool passed = ClearsGaps<HipPackedStaticConfigurationHeader>("header",
                                                                 41u);
    const auto check = [&](const auto &elements, const char *name,
                           std::size_t count) {
        passed = ElementsClearGaps(elements, name, count) && passed;
    };
#define CHECK(elements, count) check(elements, #elements, count)
    CHECK(car.forceFields, 0u);
    CHECK(car.materials, 3u);
    CHECK(car.scriptTunings, 0u);
    CHECK(car.ticksWithMoreFrames, 0u);
    CHECK(car.ticksWithoutFrame, 0u);
    CHECK(car.waterOccupancy, 0u);
    CHECK(car.waterPlaneIndices, 0u);
    CHECK(car.waterPlanes, 0u);
    CHECK(car.curveKeys, 0u);
    CHECK(car.transmissionValues, 0u);
    CHECK(car.materialIndexByNaturalId, 0u);
    CHECK(car.fakeContactTextureRgb, 0u);
    CHECK(car.collisionShapes, 2u);
    CHECK(clips.bodySetup, 0u);
    CHECK(clips.boxes, 0u);
    CHECK(clips.boxGroups, 0u);
    CHECK(clips.carChanges, 0u);
    CHECK(clips.carChangesOfAction, 3u);
    CHECK(clips.carPointHeightOfSetup, 0u);
    CHECK(clips.clipAtCell, 0u);
    CHECK(clips.clips, 9u);
    CHECK(clips.clipScripts, 0u);
    CHECK(clips.groups, 6u);
    CHECK(clips.nextSetup, 0u);
    CHECK(clips.scriptBytes, 0u);
    CHECK(clips.sideEffects, 2u);
    CHECK(clips.startDelays, 0u);
    CHECK(clips.scriptDraws, 0u);
    CHECK(scripts.numberOfPlacement, 0u);
    CHECK(scripts.placementOfNumber, 0u);
    CHECK(scripts.groups, 0u);
    CHECK(scripts.image.classes, 0u);
    CHECK(scripts.image.code, 0u);
    CHECK(scripts.image.constants, 0u);
    CHECK(scripts.image.functions, 0u);
    CHECK(scripts.image.guards, 0u);
    CHECK(scripts.image.initialisers, 0u);
    CHECK(scripts.image.interfaces, 0u);
    CHECK(scripts.image.lives, 3u);
    CHECK(scripts.image.members, 3u);
    CHECK(scripts.image.modules, 0u);
    CHECK(scripts.image.types, 0u);
    CHECK(scripts.image.variables, 0u);
    CHECK(scripts.image.virtualFunctions, 0u);
    CHECK(scene.accelerationCells, 0u);
    CHECK(scene.actorBlocks, 0u);
    CHECK(scene.actors, 8u);
    CHECK(scene.materials, 0u);
    CHECK(scene.motionKeys, 0u);
    CHECK(scene.motionLinks, 0u);
    CHECK(scene.movers, 0u);
    CHECK(scene.names, 0u);
    CHECK(scene.octreeCells, 0u);
    CHECK(scene.surfaceMotions, 0u);
    CHECK(scene.surfaceNames, 0u);
    CHECK(scene.surfaces, 3u);
    CHECK(scene.triangles, 2u);
    CHECK(scene.vertices, 0u);
#undef CHECK
    return passed;
}

}  // namespace

int main() {
    using namespace forevervalidator::simulation;
    if (!CheckPadding()) return 1;
    const ReplaySimulationDefinition source = BuildDefinition();
    HipHostStaticConfiguration first;
    HipHostStaticConfiguration second;
    if (BuildHipHostStaticConfiguration(source, &first) !=
                HipStaticConfigurationBuildResult::Success ||
        BuildHipHostStaticConfiguration(source, &second) !=
                HipStaticConfigurationBuildResult::Success ||
        !first.Valid() || first.deterministicHash == 0u ||
        first.deterministicHash != second.deterministicHash) {
        std::cerr << "static configuration build was not deterministic\n";
        return 1;
    }
    if (first.forceFields.size() != 2u ||
        first.waterOccupancy.size() != 4u ||
        first.collisionShapes.size() != 5u ||
        first.fakeContactTextureRgb.size() !=
                VehicleFakeContactTexturePixelBytes) {
        std::cerr << "static configuration omitted immutable inputs\n";
        return 1;
    }
    const HipTuningCurve &curve = first.tuning.curves[
            static_cast<std::size_t>(
                    HipTuningCurveId::MaxSideFrictionFromSpeed)];
    if (curve.keyCount != 2u ||
        (curve.reserved &
         HipTuningCurvePositionsNondecreasing) == 0u ||
        first.curveKeys[curve.firstKey + 1u].value != 0.5f) {
        std::cerr << "tuning curve ordering changed\n";
        return 1;
    }

    std::vector<std::byte> packed;
    HipPackedStaticConfigurationHeader header;
    if (!PackHipStaticConfiguration(first, &packed, &header) ||
        header.magic != HipPackedStaticConfigurationHeader::Magic ||
        header.totalSize != packed.size() ||
        header.curveKeys.offset % 16u != 0u ||
        header.collisionShapes.count != 5u) {
        std::cerr << "static configuration packing failed\n";
        return 1;
    }
    const auto *packedShapes =
            reinterpret_cast<const HipVehicleCollisionShape *>(
                    packed.data() + header.collisionShapes.offset);
    for (std::uint32_t traversal = 0u;
         traversal < header.collisionShapes.count;
         ++traversal) {
        if (packedShapes[traversal].traversalOrder != traversal) {
            std::cerr << "collision shapes were not packed in traversal order\n";
            return 1;
        }
    }
    for (std::uint32_t wheel = 0u; wheel < 4u; ++wheel) {
        if (packedShapes[wheel].wheelIndex != wheel ||
            packedShapes[wheel].parentShapeIndex != 4u) {
            std::cerr << "packed wheel collision mapping changed\n";
            return 1;
        }
    }
    if (packedShapes[4].wheelIndex != UINT32_MAX ||
        packedShapes[4].archiveOrder != 0u) {
        std::cerr << "packed body collision mapping changed\n";
        return 1;
    }

    if (!CheckRaceClips() || !CheckCarSize() || !CheckCurvesOfSetups()) {
        return 1;
    }

    HipStaticConfigurationBuildLimits limits;
    limits.maximumCurveKeys = 1u;
    HipHostStaticConfiguration overflow;
    if (BuildHipHostStaticConfiguration(source, &overflow, limits) !=
            HipStaticConfigurationBuildResult::CurveOverflow) {
        std::cerr << "static configuration overflow was not explicit\n";
        return 1;
    }

    HipDeviceStaticConfiguration device;
    const HipStaticConfigurationTransferMetrics transfer =
            device.Upload(first);
#if FOREVERVALIDATOR_HAS_HIP
    if (!transfer.success || !device.Ready() ||
        device.ConfigurationHash() != first.deterministicHash ||
        transfer.deviceBytes != packed.size()) {
        std::cerr << "static configuration device upload failed: "
                  << transfer.diagnostic << '\n';
        return 1;
    }
#else
    if (transfer.success || device.Ready()) {
        std::cerr << "CPU-only build reported a HIP upload\n";
        return 1;
    }
#endif
    return 0;
}
