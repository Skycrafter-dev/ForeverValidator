#pragma once

#include "simulation/backends/optimized_cpu/optimized_cpu_vehicle_force_types.h"

// The lateral handling model, which half of the cars that are not from Stadium
// have, for the native step: the forces of the shared engine's, bit for bit.
struct OptimizedCpuVehicleHandlingAccess {
    using Car = CSceneVehicleCar;
    using Wheel = CSceneVehicleCar::SSimulationWheel;
    using Request = CSceneVehicleCar::LegacyForceRequest;
    using Compiled =
            forevervalidator::simulation::OptimizedCpuCompiledVehicleTuning;
    using ForceSum = forevervalidator::simulation::VehicleForceSum;

    // False, with nothing changed, for a car with another model or without one
    // of its curves.
    static bool ComputeForces(Car &car,
                              CHmsDyna &dyna,
                              const Request &request,
                              const CSceneVehicleCarTuning &tuning,
                              const Compiled &compiled);

    // The force of a wheel's suspension on the car.
    static FV_E019_ALWAYS_INLINE void AddSuspensionForce(
            const Wheel &wheel,
            const CSceneVehicleCarTuning &tuning,
            ForceSum &sum) noexcept {
        const CSceneVehicleCarTuningSuspension &suspension =
                tuning.suspension;
        const float displacement =
                suspension.wheelRestDamperAbsorb -
                wheel.realTimeState.damperAbsorb;
        float force;
        switch (tuning.wheelForceMode) {
        case CSceneVehicleCarWheelForceMode_DirectSpring:
            force = displacement * (suspension.wheelSpringCoef *
                                    suspension.wheelStaticSpringScale);
            break;
        case CSceneVehicleCarWheelForceMode_FollowAbsorb:
        case CSceneVehicleCarWheelForceMode_FollowAbsorbWithImpulse:
            force = displacement * suspension.wheelSpringCoef -
                    suspension.wheelDamperCoef *
                            wheel.realTimeState.damperVelocity;
            break;
        default:
            return;
        }
        sum.AddUpwardForceAt(force, wheel.forceApplicationPoint);
    }

private:
    static void ApplyWheelForces(Car &car,
                                 const Request &request,
                                 const CSceneVehicleCarTuning &tuning,
                                 const Compiled &compiled,
                                 float speedKilometersPerHour,
                                 float maxSideFriction,
                                 ForceSum &sum);
    static void ApplySteeringTorques(Car &car,
                                     const Request &request,
                                     const CSceneVehicleCarTuning &tuning,
                                     const Compiled &compiled,
                                     float speedKilometersPerHour,
                                     float maxSideFriction,
                                     ForceSum &sum);
    static void ApplyDriveForces(Car &car,
                                 const Request &request,
                                 const CSceneVehicleCarTuning &tuning,
                                 const Compiled &compiled,
                                 float speedKilometersPerHour,
                                 float maxSideFriction,
                                 ForceSum &sum);
};
