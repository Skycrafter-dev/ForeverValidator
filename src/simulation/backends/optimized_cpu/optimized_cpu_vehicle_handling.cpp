#include "simulation/backends/optimized_cpu/optimized_cpu_float_rules.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vehicle_handling.h"

#include <cmath>
#include <cstdint>

#include "engine/scene/scene_vehicle_car_internal.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vehicle_math.h"

using forevervalidator::simulation::OptimizedCpuCompiledTuningCurve;
using forevervalidator::simulation::OptimizedCpuVehicleMath;
using forevervalidator::simulation::VehicleDot;
using forevervalidator::simulation::VehicleLengthSquared;
using forevervalidator::simulation::VehicleNormalizeOr;
using forevervalidator::simulation::VehicleScale;
using forevervalidator::simulation::VehicleSqrt;
using namespace SceneVehicleCarDynamics;

// The shared engine's order of operations stays: it decides the last bit. What
// it works out anew for each wheel, but is the same for all, is done once here.

bool OptimizedCpuVehicleHandlingAccess::ComputeForces(
        Car &car,
        CHmsDyna &dyna,
        const Request &request,
        const CSceneVehicleCarTuning &tuning,
        const Compiled &compiled) {
    // The model makes constant steps of these two curves before it reads them.
    const auto isStepped = [](const OptimizedCpuCompiledTuningCurve &curve,
                              const CSceneVehicleTuningCurve &source) {
        return source.IsBound() &&
               source.Value().Interpolation() == CFuncKeysReal::Constant &&
               curve.IsFor(source.Value());
    };
    if (tuning.handlingModel != CSceneVehicleCarHandlingModel_Lateral ||
        compiled.maxSideFriction.IsEmpty() ||
        compiled.rolloverLateral.IsEmpty() ||
        compiled.rolloverLateralCoef.IsEmpty() ||
        compiled.steerDriveTorque.IsEmpty() ||
        !isStepped(compiled.acceleration,
                   tuning.slipResponse.accelFromSpeedCurve) ||
        !isStepped(compiled.steerSlowdown,
                   tuning.steering.slowDownFromSpeedCurve)) {
        return false;
    }

    ForceSum sum(dyna, car.forceAccumulators.force);
    const float speedKilometersPerHour =
            OptimizedCpuCompiledTuningCurve::ConvertSpeedToKmh(
                    request.linearSpeed.z);
    const float maxSideFriction =
            compiled.maxSideFriction.Evaluate(speedKilometersPerHour);
    ApplyWheelForces(car, request, tuning, compiled, speedKilometersPerHour,
                     maxSideFriction, sum);
    if (request.hasGroundMaterial) {
        ApplySteeringTorques(car, request, tuning, compiled,
                             speedKilometersPerHour, maxSideFriction, sum);
        ApplyDriveForces(car, request, tuning, compiled,
                         speedKilometersPerHour, maxSideFriction, sum);
    }
    sum.Store();
    return true;
}

// The suspension and the side friction of each wheel on the ground.
void OptimizedCpuVehicleHandlingAccess::ApplyWheelForces(
        Car &car,
        const Request &request,
        const CSceneVehicleCarTuning &tuning,
        const Compiled &compiled,
        float speedKilometersPerHour,
        float maxSideFriction,
        ForceSum &sum) {
    const CSceneVehicleCarGearedDriveTuning &drive = tuning.gearedDrive;
    const bool hasSideForce = drive.lateralForceScale > 0.0f;
    const float halfLateralScale = -drive.lateralForceScale * 0.5f;
    float steerCosine = 1.0f;
    float steerNegativeSine = 0.0f;
    float rolloverFromSpeed = 0.0f;
    if (hasSideForce && request.hasGroundMaterial) {
        const OptimizedCpuVehicleMath::SineCosine steer =
                OptimizedCpuVehicleMath::SineAndCosine(
                        request.visualSteerYaw);
        steerCosine = steer.cosine;
        steerNegativeSine = -steer.sine;
        rolloverFromSpeed =
                -compiled.rolloverLateral.Evaluate(speedKilometersPerHour) *
                request.slopeAdherenceA;
    }
    for (Wheel &wheel : car.wheels) {
        if (!wheel.realTimeState.contactPresent) {
            continue;
        }
        AddSuspensionForce(wheel, tuning, sum);
        if (!hasSideForce) {
            continue;
        }

        const CSceneVehicleMaterial &material = *car.GetWheelMaterial(wheel);
        const float maxSide = material.blendableVals.w *
                request.slopeAdherenceA * maxSideFriction *
                (wheel.realTimeState.slipping
                         ? drive.slippingSideFrictionScale
                         : 1.0f);
        const GmVec3 &normal = wheel.realTimeState.accumulatedContactNormal;
        GmVec3 lateral = VehicleNormalizeOr(
                {normal.y, -normal.x, 0.0f},
                {1.0f, 0.0f, 0.0f},
                VectorEpsilonSquared);
        if (IsFrontVehicleWheel(wheel.axle)) {
            lateral = {
                    steerCosine * lateral.x,
                    steerCosine * lateral.y,
                    steerNegativeSine + steerCosine * lateral.z,
            };
        }

        float sideForce =
                halfLateralScale * VehicleDot(request.linearSpeed, lateral);
        if (!(maxSide < std::fabs(sideForce))) {
            wheel.realTimeState.slipping = false;
        } else {
            const float capped = SignOfSideForce(sideForce) * maxSide;
            sideForce = (1.0f - drive.sideFrictionSlipBlend) * capped +
                        drive.sideFrictionSlipBlend * sideForce;
            wheel.realTimeState.slipping = true;
            request.outSlipFlag = 1;
        }

        const GmVec3 lateralForce = VehicleScale(lateral, sideForce);
        sum.AddForce(lateralForce);
        const float rollover =
                rolloverFromSpeed *
                compiled.rolloverLateralCoef.Evaluate(std::fabs(lateral.y));
        sum.AddTiltTorque(lateralForce.z * rollover,
                          -rollover * lateralForce.x);
    }
}

// How the wheels turn the car. The two of an axle only differ in whether they
// slip.
void OptimizedCpuVehicleHandlingAccess::ApplySteeringTorques(
        Car &car,
        const Request &request,
        const CSceneVehicleCarTuning &tuning,
        const Compiled &compiled,
        float speedKilometersPerHour,
        float maxSideFriction,
        ForceSum &sum) {
    const CSceneVehicleCarGearedDriveTuning &drive = tuning.gearedDrive;
    const float speed = VehicleSqrt(VehicleLengthSquared(request.linearSpeed));
    if (!car.controls.forcedLowSpeedFriction) {
        if (speed < car.reverseGearSpeedThreshold) {
            car.engine.useLowSpeedGateB =
                    LowSpeedGateThreshold < car.controls.lowSpeedGateB;
        } else if (car.controls.lowSpeedGateA > LowSpeedGateThreshold) {
            car.engine.useLowSpeedGateB = false;
        }
    }

    float steerRamp = 1.0f;
    if (!(tuning.steering.assistFullSpeed < speed)) {
        steerRamp = OptimizedCpuVehicleMath::Sine(
                (speed / tuning.steering.assistFullSpeed) *
                SceneVehicleMath::HalfPi);
    }
    const float maxSide = maxSideFriction * request.materialVals.w;
    const float reverseSign = !car.engine.useLowSpeedGateB ? 1.0f : -1.0f;
    const float steerAssist =
            reverseSign * steerRamp * car.controls.currentSteering *
            compiled.steerDriveTorque.Evaluate(speedKilometersPerHour);
    struct Axle {
        float halfTrack;
        float torque;
    };
    const auto axleTorque = [&](float halfTrack) noexcept {
        float sideForce =
                -drive.lateralForceScale * 0.5f *
                (request.linearSpeed.x + request.angularSpeed.y * halfTrack);
        const float requested = std::fabs(sideForce);
        if (maxSide < requested) {
            sideForce = SignOfDriveSideForce(sideForce) *
                    ((1.0f - drive.driveSideFrictionSlipBlend) * maxSide +
                     drive.driveSideFrictionSlipBlend * requested);
        }
        return Axle{halfTrack,
                    drive.sideForceToDriveTorqueScale * sideForce};
    };
    const Axle front =
            axleTorque(car.gearedDrive.wheelLongitudinalSpan * 0.5f);
    const Axle rear =
            axleTorque(-car.gearedDrive.wheelLongitudinalSpan * 0.5f);

    for (const Wheel &wheel : car.wheels) {
        const bool isFront = IsFrontVehicleWheel(wheel.axle);
        const Axle &axle = isFront ? front : rear;
        float torque = axle.torque;
        if (isFront) {
            torque = torque - (wheel.realTimeState.slipping
                                       ? steerAssist *
                                               drive.slippingSteerTorqueScale
                                       : steerAssist);
        }
        sum.AddYawTorque(torque * axle.halfTrack);
    }
}

void OptimizedCpuVehicleHandlingAccess::ApplyDriveForces(
        Car &car,
        const Request &request,
        const CSceneVehicleCarTuning &tuning,
        const Compiled &compiled,
        float speedKilometersPerHour,
        float maxSideFriction,
        ForceSum &sum) {
    const CSceneVehicleCarGearedDriveTuning &drive = tuning.gearedDrive;
    const CSceneVehicleMaterial::SBlendableVals &material =
            request.materialVals;
    const GmVec3 linearSpeed = request.linearSpeed;
    const bool rollsFreely = car.controls.forcedLowSpeedFriction;
    const bool hasTurbo =
            car.turbo.type != CSceneVehicleCar::ETurboType_Inactive;
    const float turbo = hasTurbo ? car.turbo.impulseScale : 0.0f;
    const float acceleration =
            compiled.acceleration.Evaluate(speedKilometersPerHour);

    float driveForce;
    if (rollsFreely) {
        driveForce = hasTurbo ? acceleration * turbo : 0.0f;
    } else {
        const float sideLimit = maxSideFriction * material.w;
        float sideSlowdown =
                std::fabs(drive.lateralForceScale * 0.5f * linearSpeed.x);
        if (sideLimit < sideSlowdown) {
            sideSlowdown = sideLimit;
        }
        const float driveScale =
                material.y * car.controls.lowSpeedGateA +
                (car.engine.useLowSpeedGateB ? -1.0f : 0.0f) * material.y *
                        car.controls.lowSpeedGateB +
                turbo;
        driveForce =
                (acceleration -
                 tuning.steering.slowDownScale * sideSlowdown *
                         std::fabs(car.controls.currentSteering) *
                         compiled.steerSlowdown.Evaluate(
                                 speedKilometersPerHour)) *
                driveScale;
    }

    // The brakes, or the engine of a car that rolls backwards by itself.
    float opposingForce = 0.0f;
    const bool rollsBackwards = linearSpeed.z < 0.0f && rollsFreely;
    if (linearSpeed.z > 0.0f || rollsBackwards) {
        opposingForce =
                (drive.forwardAccelBase +
                 drive.forwardAccelSpeedCoef * std::fabs(linearSpeed.z)) *
                (rollsBackwards ? car.controls.lowSpeedGateA
                                : car.controls.lowSpeedGateB);
        const float cap = material.z *
                (request.outSlipFlag == 0 ? drive.forwardAccelCap
                                          : drive.forwardAccelCapWhenSlipping);
        if (cap < opposingForce) {
            opposingForce = cap;
            car.MarkAllWheelsSlipping();
        }
        if (rollsBackwards) {
            opposingForce = -opposingForce;
        }
    }
    if (rollsFreely && std::fabs(linearSpeed.z) < 1.0f) {
        opposingForce *= std::fabs(linearSpeed.z);
    }
    request.outSurfaceFeedback = opposingForce;

    float netForce = driveForce - opposingForce;
    if (tuning.engineSpeedNorm * material.x < linearSpeed.z) {
        netForce = -drive.speedLimitForce;
    }
    if (linearSpeed.z < -(drive.transmission.reverseSpeedNorm * material.x)) {
        netForce = drive.speedLimitForce;
    }
    const float force = netForce * request.slopeAdherenceB;
    sum.AddForwardForce(force);
    sum.AddPitchTorque(-force * tuning.slipResponse.longitudinalTorqueScale);
    sum.AddForwardForce((-drive.forceZScale * request.currentForce.z) /
                        tuning.bodyAirResponse.groundedSolidFeedback1);
}
