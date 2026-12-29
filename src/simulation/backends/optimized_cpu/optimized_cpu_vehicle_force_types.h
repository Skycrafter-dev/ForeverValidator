#pragma once

// What the native vehicle-force kernels share: small vectors, the sum of a
// step's forces and the compiled curves of a tuning.

#include <array>
#include <cmath>

#include "engine/physics/dynamics/hms_corpus.h"
#include "engine/scene/scene_vehicle_car_internal.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_compiled_tuning_curve.h"

#if defined(__GNUC__) || defined(__clang__)
#define FV_E019_ALWAYS_INLINE inline __attribute__((always_inline))
#define FV_E019_HOT_NOINLINE __attribute__((hot, noinline))
#define FV_E019_NOINLINE __attribute__((noinline))
#else
#define FV_E019_ALWAYS_INLINE inline
#define FV_E019_HOT_NOINLINE
#define FV_E019_NOINLINE
#endif

namespace forevervalidator::simulation {

FV_E019_ALWAYS_INLINE float VehicleFromDouble(double value) noexcept {
    return forevervalidator::simulation::
            OptimizedCpuBinary32FromDoubleX86Sse2(value);
}

FV_E019_ALWAYS_INLINE float VehicleSqrt(float value) noexcept {
    return forevervalidator::simulation::OptimizedCpuBinary32SqrtX86Sse2(
            value);
}

// Keeps clang from reading a float together with its neighbour, which waits if
// the two were just written in other pieces.
FV_E019_ALWAYS_INLINE float VehicleReadAlone(const float &value) noexcept {
    float alone = value;
#if defined(__clang__) && FOREVERVALIDATOR_INLINE_X86_BINARY32
    __asm__("" : "+x"(alone));
#endif
    return alone;
}

FV_E019_ALWAYS_INLINE float VehicleLengthSquared(const GmVec3 &value) noexcept {
    const float xy = value.x * value.x + value.y * value.y;
    return xy + value.z * value.z;
}

FV_E019_ALWAYS_INLINE GmVec3 VehicleScale(const GmVec3 &value,
                                          float scale) noexcept {
    return {value.x * scale, value.y * scale, value.z * scale};
}

FV_E019_ALWAYS_INLINE float VehicleDot(const GmVec3 &left,
                                       const GmVec3 &right) noexcept {
    return left.x * right.x + left.y * right.y + left.z * right.z;
}

FV_E019_ALWAYS_INLINE GmVec3 VehicleCross(const GmVec3 &left,
                                          const GmVec3 &right) noexcept {
    return {
            left.y * right.z - left.z * right.y,
            left.z * right.x - left.x * right.z,
            left.x * right.y - left.y * right.x,
    };
}

FV_E019_ALWAYS_INLINE GmVec3 VehicleNormalizeOr(
        const GmVec3 &value,
        const GmVec3 &shortVectorResult,
        float minimumLengthSquared) noexcept {
    const float lengthSquared = VehicleLengthSquared(value);
    if (!(lengthSquared > minimumLengthSquared)) {
        return shortVectorResult;
    }
    return VehicleScale(value, 1.0f / VehicleSqrt(lengthSquared));
}

// Three floats that are calculated together, each as it would be alone.
struct VehicleVector {
#if FOREVERVALIDATOR_INLINE_X86_BINARY32
    __m128 lanes;

    static FV_E019_ALWAYS_INLINE VehicleVector Of(
            float x, float y, float z) noexcept {
        return {_mm_setr_ps(x, y, z, 0.0f)};
    }
    // In the two pieces that Store writes, so that a read right after it does
    // not wait. Clang would join them.
    static FV_E019_ALWAYS_INLINE VehicleVector Of(
            const GmVec3 &value) noexcept {
        __m128 xy = _mm_loadl_pi(_mm_setzero_ps(),
                                 reinterpret_cast<const __m64 *>(&value.x));
        __m128 z = _mm_load_ss(&value.z);
#if defined(__clang__)
        __asm__("" : "+x"(xy));
        __asm__("" : "+x"(z));
#endif
        return {_mm_movelh_ps(xy, z)};
    }
    static FV_E019_ALWAYS_INLINE VehicleVector All(float value) noexcept {
        return {_mm_set1_ps(value)};
    }
    FV_E019_ALWAYS_INLINE VehicleVector X(void) const noexcept {
        return {_mm_shuffle_ps(lanes, lanes, _MM_SHUFFLE(3, 0, 0, 0))};
    }
    FV_E019_ALWAYS_INLINE VehicleVector Y(void) const noexcept {
        return {_mm_shuffle_ps(lanes, lanes, _MM_SHUFFLE(3, 1, 1, 1))};
    }
    FV_E019_ALWAYS_INLINE VehicleVector Z(void) const noexcept {
        return {_mm_shuffle_ps(lanes, lanes, _MM_SHUFFLE(3, 2, 2, 2))};
    }
    FV_E019_ALWAYS_INLINE VehicleVector YZX(void) const noexcept {
        return {_mm_shuffle_ps(lanes, lanes, _MM_SHUFFLE(3, 0, 2, 1))};
    }
    FV_E019_ALWAYS_INLINE VehicleVector ZXY(void) const noexcept {
        return {_mm_shuffle_ps(lanes, lanes, _MM_SHUFFLE(3, 1, 0, 2))};
    }
    FV_E019_ALWAYS_INLINE void Store(GmVec3 &value) const noexcept {
        _mm_storel_pi(reinterpret_cast<__m64 *>(&value.x), lanes);
        _mm_store_ss(&value.z, _mm_movehl_ps(lanes, lanes));
    }
    friend FV_E019_ALWAYS_INLINE VehicleVector operator+(
            VehicleVector left, VehicleVector right) noexcept {
        return {_mm_add_ps(left.lanes, right.lanes)};
    }
    friend FV_E019_ALWAYS_INLINE VehicleVector operator-(
            VehicleVector left, VehicleVector right) noexcept {
        return {_mm_sub_ps(left.lanes, right.lanes)};
    }
    friend FV_E019_ALWAYS_INLINE VehicleVector operator*(
            VehicleVector left, VehicleVector right) noexcept {
        return {_mm_mul_ps(left.lanes, right.lanes)};
    }
#else
    float x;
    float y;
    float z;

    static FV_E019_ALWAYS_INLINE VehicleVector Of(
            float x, float y, float z) noexcept {
        return {x, y, z};
    }
    static FV_E019_ALWAYS_INLINE VehicleVector All(float value) noexcept {
        return {value, value, value};
    }
    FV_E019_ALWAYS_INLINE VehicleVector X(void) const noexcept {
        return {x, x, x};
    }
    FV_E019_ALWAYS_INLINE VehicleVector Y(void) const noexcept {
        return {y, y, y};
    }
    FV_E019_ALWAYS_INLINE VehicleVector Z(void) const noexcept {
        return {z, z, z};
    }
    FV_E019_ALWAYS_INLINE VehicleVector YZX(void) const noexcept {
        return {y, z, x};
    }
    FV_E019_ALWAYS_INLINE VehicleVector ZXY(void) const noexcept {
        return {z, x, y};
    }
    FV_E019_ALWAYS_INLINE void Store(GmVec3 &value) const noexcept {
        value = {x, y, z};
    }
    friend FV_E019_ALWAYS_INLINE VehicleVector operator+(
            VehicleVector left, VehicleVector right) noexcept {
        return {left.x + right.x, left.y + right.y, left.z + right.z};
    }
    friend FV_E019_ALWAYS_INLINE VehicleVector operator-(
            VehicleVector left, VehicleVector right) noexcept {
        return {left.x - right.x, left.y - right.y, left.z - right.z};
    }
    friend FV_E019_ALWAYS_INLINE VehicleVector operator*(
            VehicleVector left, VehicleVector right) noexcept {
        return {left.x * right.x, left.y * right.y, left.z * right.z};
    }
    static FV_E019_ALWAYS_INLINE VehicleVector Of(
            const GmVec3 &value) noexcept {
        return Of(value.x, value.y, value.z);
    }
#endif
};

// Turns directions of the world into the car's own axes.
class VehicleLocalAxes {
public:
    explicit FV_E019_ALWAYS_INLINE VehicleLocalAxes(
            const GmMat3 &rotation) noexcept
        : worldX_(VehicleVector::Of(rotation.basisX.x, rotation.basisY.x,
                                    rotation.basisZ.x)),
          worldY_(VehicleVector::Of(rotation.basisX.y, rotation.basisY.y,
                                    rotation.basisZ.y)),
          worldZ_(VehicleVector::Of(rotation.basisX.z, rotation.basisY.z,
                                    rotation.basisZ.z)) {}

    FV_E019_ALWAYS_INLINE GmVec3 ToLocal(const GmVec3 &world) const noexcept {
        const VehicleVector direction = VehicleVector::Of(world);
        GmVec3 local;
        (worldX_ * direction.X() + worldY_ * direction.Y() +
         worldZ_ * direction.Z()).Store(local);
        return local;
    }

private:
    VehicleVector worldX_;
    VehicleVector worldY_;
    VehicleVector worldZ_;
};

// The forces of one step in the car's own axes, added to the body's state and
// to the car's feedback. The sums stay out of memory until Store; whatever else
// adds a force in between needs a Store before and a Load after it.
class VehicleForceSum {
public:
    FV_E019_ALWAYS_INLINE VehicleForceSum(CHmsDyna &dyna,
                                          GmVec3 &feedbackForce) noexcept
        : state_(dyna.CurrentState()),
          feedbackForce_(feedbackForce),
          basisX_(VehicleVector::Of(state_.rotation.basisX)),
          basisY_(VehicleVector::Of(state_.rotation.basisY)),
          basisZ_(VehicleVector::Of(state_.rotation.basisZ)),
          position_(VehicleVector::Of(state_.position)),
          center_(PointToWorld(VehicleVector::Of(
                  dyna.Parameters().localCenterOfMass))),
          noX_(basisX_ * VehicleVector::All(0.0f)),
          noY_(basisY_ * VehicleVector::All(0.0f)),
          noZ_(basisZ_ * VehicleVector::All(0.0f)) {
        Load();
    }

    FV_E019_ALWAYS_INLINE void Load(void) noexcept {
        force_ = VehicleVector::Of(state_.force);
        torque_ = VehicleVector::Of(state_.torque);
        feedback_ = VehicleVector::Of(feedbackForce_);
    }
    FV_E019_ALWAYS_INLINE void Store(void) const noexcept {
        force_.Store(state_.force);
        torque_.Store(state_.torque);
        feedback_.Store(feedbackForce_);
    }

    FV_E019_ALWAYS_INLINE void AddForce(const GmVec3 &localForce) noexcept {
        const VehicleVector local = VehicleVector::Of(localForce);
        force_ = force_ + DirectionToWorld(local);
        feedback_ = feedback_ + local;
    }
    FV_E019_ALWAYS_INLINE void AddForwardForce(float localZ) noexcept {
        force_ = force_ + (noX_ + noY_ + basisZ_ * VehicleVector::All(localZ));
        feedback_ = feedback_ + VehicleVector::Of(0.0f, 0.0f, localZ);
    }
    FV_E019_ALWAYS_INLINE void AddUpwardForceAt(
            float localY, const GmVec3 &localPoint) noexcept {
        const VehicleVector force =
                noX_ + basisY_ * VehicleVector::All(localY) + noZ_;
        const VehicleVector lever =
                PointToWorld(VehicleVector::Of(localPoint)) - center_;
        force_ = force_ + force;
        torque_ = torque_ +
                  (lever.YZX() * force.ZXY() - lever.ZXY() * force.YZX());
        feedback_ = feedback_ + VehicleVector::Of(0.0f, localY, 0.0f);
    }
    // Torques around one axis of the car, or around all but its Y axis.
    FV_E019_ALWAYS_INLINE void AddPitchTorque(float localX) noexcept {
        torque_ = torque_ +
                  (basisX_ * VehicleVector::All(localX) + noY_ + noZ_);
    }
    FV_E019_ALWAYS_INLINE void AddYawTorque(float localY) noexcept {
        torque_ = torque_ +
                  (noX_ + basisY_ * VehicleVector::All(localY) + noZ_);
    }
    FV_E019_ALWAYS_INLINE void AddRollTorque(float localZ) noexcept {
        torque_ = torque_ +
                  (noX_ + noY_ + basisZ_ * VehicleVector::All(localZ));
    }
    FV_E019_ALWAYS_INLINE void AddTiltTorque(float localX,
                                             float localZ) noexcept {
        torque_ = torque_ +
                  (basisX_ * VehicleVector::All(localX) + noY_ +
                   basisZ_ * VehicleVector::All(localZ));
    }

private:
    FV_E019_ALWAYS_INLINE VehicleVector DirectionToWorld(
            VehicleVector local) const noexcept {
        return basisX_ * local.X() + basisY_ * local.Y() +
               basisZ_ * local.Z();
    }
    FV_E019_ALWAYS_INLINE VehicleVector PointToWorld(
            VehicleVector local) const noexcept {
        return DirectionToWorld(local) + position_;
    }

    CHmsDyna::CHmsStateDyna &state_;
    GmVec3 &feedbackForce_;
    VehicleVector basisX_;
    VehicleVector basisY_;
    VehicleVector basisZ_;
    VehicleVector position_;
    VehicleVector center_;
    // What an axis adds that a force does not follow. The sign of a zero counts.
    VehicleVector noX_;
    VehicleVector noY_;
    VehicleVector noZ_;
    VehicleVector force_;
    VehicleVector torque_;
    VehicleVector feedback_;
};


// The curves of a tuning that the native kernels read. A curve the tuning does
// not have stays empty.
struct OptimizedCpuCompiledVehicleTuning {
    const CSceneVehicleCarTuning *source = nullptr;
    OptimizedCpuCompiledTuningCurve maxSideFriction;
    // The same curve for each wheel, which mostly stays in an interval of its
    // own.
    std::array<OptimizedCpuCompiledTuningCurve, 4u> damperModulation;
    OptimizedCpuCompiledTuningCurve steerDriveTorque;
    OptimizedCpuCompiledTuningCurve steerSlowdown;
    OptimizedCpuCompiledTuningCurve acceleration;
    OptimizedCpuCompiledTuningCurve slippingAcceleration;
    OptimizedCpuCompiledTuningCurve rearGearAcceleration;
    OptimizedCpuCompiledTuningCurve rolloverLateralFromSpeedRatio;
    OptimizedCpuCompiledTuningCurve burnoutRollover;
    OptimizedCpuCompiledTuningCurve wheelSteerAngle;
    OptimizedCpuCompiledTuningCurve feedbackSurface;
    OptimizedCpuCompiledTuningCurve feedbackRamp0;
    OptimizedCpuCompiledTuningCurve feedbackRamp1;
    OptimizedCpuCompiledTuningCurve airControlZScale;
    // Only cars that are not from Stadium read these.
    OptimizedCpuCompiledTuningCurve rolloverLateral;
    OptimizedCpuCompiledTuningCurve rolloverLateralCoef;
    // Empty for the lateral model, which changes the curve while it runs, and
    // for a curve that cannot be compiled: then the tuning's own is asked.
    OptimizedCpuCompiledTuningCurve contactSlowdown;

    static bool MayCompileContactSlowdown(
            const CSceneVehicleCarTuning &tuning) noexcept {
        return tuning.handlingModel != CSceneVehicleCarHandlingModel_Lateral &&
               tuning.lateralContactSlowDownFromSpeedCurve.IsBound() &&
               tuning.lateralContactSlowDownFromSpeedCurve.Value()
                               .KeyCount() != 0u;
    }

    template<class Compiled, class Visitor>
    static bool ForEachCurve(Compiled &compiled,
                             const CSceneVehicleCarTuning &tuning,
                             Visitor visit) noexcept {
        const CSceneVehicleCarBurnoutTuning &burnout =
                tuning.gearedDrive.burnout;
        return visit(compiled.maxSideFriction,
                     tuning.maxSideFrictionFromSpeedCurve) &&
               visit(compiled.damperModulation.front(),
                     tuning.suspension.damperAbsorbModulationCurve) &&
               visit(compiled.steerDriveTorque,
                     tuning.steering.driveTorqueFromSpeedCurve) &&
               visit(compiled.steerSlowdown,
                     tuning.steering.slowDownFromSpeedCurve) &&
               visit(compiled.acceleration,
                     tuning.slipResponse.accelFromSpeedCurve) &&
               visit(compiled.slippingAcceleration,
                     tuning.slipResponse.slippingAccelFromSpeedCurve) &&
               visit(compiled.rearGearAcceleration,
                     tuning.gearedDrive.transmission.
                             rearGearAccelFromSpeedCurve) &&
               visit(compiled.rolloverLateralFromSpeedRatio,
                     burnout.rolloverLateralFromSpeedRatioCurve) &&
               visit(compiled.burnoutRollover,
                     burnout.rolloverFromSpeedCurve) &&
               visit(compiled.wheelSteerAngle,
                     tuning.visual.wheelSteerAngleFromSpeedCurve) &&
               visit(compiled.feedbackSurface,
                     tuning.feedback.surfaceCurve) &&
               visit(compiled.airControlZScale,
                     tuning.bodyAirResponse.airControlZScaleCurve) &&
               visit(compiled.rolloverLateral,
                     tuning.rolloverLateralFromSpeedCurve) &&
               visit(compiled.rolloverLateralCoef,
                     tuning.rolloverLateralCoefFromAngleCurve);
    }

    bool TryBuild(const CSceneVehicleCarTuning &tuning,
                  const CFuncKeysReal &ramp0,
                  const CFuncKeysReal &ramp1) noexcept {
        source = nullptr;
        if (!ForEachCurve(
                    *this, tuning,
                    [](OptimizedCpuCompiledTuningCurve &compiled,
                       const CSceneVehicleTuningCurve &curve) noexcept {
                        if (!curve.IsBound()) {
                            compiled.Clear();
                            return true;
                        }
                        return compiled.TryBuild(curve.Value());
                    }) ||
            !feedbackRamp0.TryBuild(ramp0) ||
            !feedbackRamp1.TryBuild(ramp1)) {
            return false;
        }
        const CSceneVehicleTuningCurve &damper =
                tuning.suspension.damperAbsorbModulationCurve;
        if (damper.IsBound()) {
            for (OptimizedCpuCompiledTuningCurve &curve : damperModulation) {
                if (!curve.TryBuild(damper.Value())) {
                    return false;
                }
            }
        }
        if (!MayCompileContactSlowdown(tuning) ||
            !contactSlowdown.TryBuild(
                    tuning.lateralContactSlowDownFromSpeedCurve.Value())) {
            contactSlowdown.Clear();
        }
        source = &tuning;
        return true;
    }

    bool IsFor(const CSceneVehicleCarTuning &tuning,
               const CFuncKeysReal &ramp0,
               const CFuncKeysReal &ramp1) const noexcept {
        return source == &tuning &&
               ForEachCurve(
                       *this, tuning,
                       [](const OptimizedCpuCompiledTuningCurve &compiled,
                          const CSceneVehicleTuningCurve &curve) noexcept {
                           return curve.IsBound()
                                   ? compiled.IsFor(curve.Value())
                                   : compiled.IsEmpty();
                       }) &&
               feedbackRamp0.IsFor(ramp0) && feedbackRamp1.IsFor(ramp1) &&
               (contactSlowdown.IsEmpty() ||
                (MayCompileContactSlowdown(tuning) &&
                 contactSlowdown.IsFor(
                         tuning.lateralContactSlowDownFromSpeedCurve.Value())));
    }
};

}  // namespace forevervalidator::simulation
