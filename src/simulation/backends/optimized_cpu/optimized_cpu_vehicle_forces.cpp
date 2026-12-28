#include "simulation/backends/optimized_cpu/optimized_cpu_vehicle_forces.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <new>
#include <typeinfo>
#include <utility>

#include "engine/core/binary32_math.h"
#include "engine/core/func_keys_real.h"
#include "engine/core/mw_cmd_buffer_core.h"
#include "engine/physics/dynamics/hms_corpus.h"
#include "engine/physics/dynamics/hms_force_field.h"
#include "engine/physics/geometry/physics_tolerances.h"
#include "engine/physics/world/hms_zone.h"
#include "engine/scene/scene_vehicle_car_internal.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_compiled_tuning_curve.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vehicle_math.h"

#if defined(__GNUC__) || defined(__clang__)
#define FV_E019_ALWAYS_INLINE inline __attribute__((always_inline))
#define FV_E019_HOT_NOINLINE __attribute__((hot, noinline))
#define FV_E019_NOINLINE __attribute__((noinline))
#else
#define FV_E019_ALWAYS_INLINE inline
#define FV_E019_HOT_NOINLINE
#define FV_E019_NOINLINE
#endif

using forevervalidator::simulation::OptimizedCpuBinary32MathPath;
using forevervalidator::simulation::OptimizedCpuCompiledTuningCurve;
using forevervalidator::simulation::OptimizedCpuVehicleMath;
using namespace SceneVehicleCarDynamics;

namespace {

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

}  // namespace

namespace forevervalidator::simulation {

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
                     tuning.feedback.surfaceCurve);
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
               feedbackRamp0.IsFor(ramp0) && feedbackRamp1.IsFor(ramp1);
    }
};

}  // namespace forevervalidator::simulation

using forevervalidator::simulation::OptimizedCpuCompiledVehicleTuning;
using forevervalidator::simulation::OptimizedCpuVehicleLateWheels;
using forevervalidator::simulation::OptimizedCpuVehicleTickBody;

struct OptimizedCpuVehicleForceAccess {
    using Car = CSceneVehicleCar;
    using Wheel = CSceneVehicleCar::SSimulationWheel;
    using Request = CSceneVehicleCar::LegacyForceRequest;

    static CSceneVehicleCarTuning *ActiveTuning(Car &car) noexcept {
        return car.ActiveTuningOrNull();
    }

    static CSceneVehicleCarWheelSurfaceObserver *WheelSurfaceObserver(
            Car &car) noexcept {
        return car.wheelSurfaceObserver;
    }

    static bool HasRequiredConfiguration(
            const Car &car,
            const CSceneVehicleCarTuning &tuning) noexcept {
        if (!car.vehicleStruct.has_value() ||
            !tuning.feedback.surfaceCurve.IsBound()) {
            return false;
        }
        if (tuning.handlingModel != CSceneVehicleCarHandlingModel_GearedDrive) {
            return true;
        }
        return car.wheels.size() == 4u &&
               tuning.maxSideFrictionFromSpeedCurve.IsBound() &&
               tuning.suspension.damperAbsorbModulationCurve.IsBound() &&
               tuning.steering.driveTorqueFromSpeedCurve.IsBound() &&
               tuning.gearedDrive.burnout.
                       rolloverLateralFromSpeedRatioCurve.IsBound() &&
               tuning.slipResponse.slippingAccelFromSpeedCurve.IsBound() &&
               tuning.slipResponse.accelFromSpeedCurve.IsBound() &&
               tuning.gearedDrive.transmission.
                       rearGearAccelFromSpeedCurve.IsBound() &&
               tuning.steering.slowDownFromSpeedCurve.IsBound() &&
               tuning.gearedDrive.burnout.rolloverFromSpeedCurve.IsBound();
    }

    static bool HasStableEligibility(
            Car &car,
            CHmsItem *item,
            CSceneVehicleCarTuning *tuning,
            OptimizedCpuBinary32MathPath mathPath) noexcept {
        return mathPath == OptimizedCpuBinary32MathPath::X86Sse2 &&
               item != nullptr && tuning != nullptr &&
               typeid(car) == typeid(CSceneVehicleCar) &&
               typeid(*tuning) == typeid(CSceneVehicleCarTuning) &&
               car.HmsItem() == item &&
               HasRequiredConfiguration(car, *tuning);
    }

    static bool TryCompile(Car &car,
                           const CSceneVehicleCarTuning &tuning,
                           OptimizedCpuCompiledVehicleTuning &compiled)
            noexcept {
        return compiled.TryBuild(
                tuning, car.FeedbackRamp0Curve(), car.FeedbackRamp1Curve());
    }

    static bool IsCompiled(Car &car,
                           const CSceneVehicleCarTuning &tuning,
                           const OptimizedCpuCompiledVehicleTuning &compiled)
            noexcept {
        return compiled.IsFor(
                tuning, car.FeedbackRamp0Curve(), car.FeedbackRamp1Curve());
    }

    static FV_E019_ALWAYS_INLINE CSceneVehicleMaterial *Material(
            Car &car, const Wheel &wheel) {
        return car.MaterialContainer()->MaterialAt(
                car.MaterialRemapAt(wheel.realTimeState.contactMaterial));
    }

    // What the wheels touch, which stays the same during one step's forces.
    struct WheelGround {
        // One bit for each material; the last bit stands for all later ones.
        static constexpr u32 LastBit = 63u;
        static constexpr std::uint64_t Bit(u32 material) noexcept {
            return std::uint64_t{1} << (material < LastBit ? material
                                                           : LastBit);
        }

        std::uint64_t materials = 0u;
        u32 wheelCount = 0u;
        bool killsSideSpeed = false;
    };

    static FV_E019_ALWAYS_INLINE WheelGround ScanWheelGround(
            const Car &car) noexcept {
        WheelGround ground;
        for (const Wheel &wheel : car.wheels) {
            if (wheel.realTimeState.contactPresent) {
                ++ground.wheelCount;
                ground.materials |=
                        WheelGround::Bit(wheel.realTimeState.contactMaterial);
                ground.killsSideSpeed |= wheel.killsLateralSpeedOnContact;
            }
        }
        return ground;
    }

    // The first wheel on the ground decides whether any contact is made up.
    static FV_E019_ALWAYS_INLINE void CreateFakeContacts(Car &car) {
        for (const Wheel &wheel : car.wheels) {
            if (wheel.realTimeState.contactPresent) {
                if (Material(car, wheel)->fakeContactBitmap != nullptr) {
                    car.CreateFakeContacts();
                }
                return;
            }
        }
    }

    static FV_E019_ALWAYS_INLINE void IntegrateWheelState(
            Wheel::SRealTimeState &wheel, float dt) {
        const float spin =
                wheel.wheelAngularSpeed * dt + wheel.wheelSpinAngle;
        wheel.wheelSpinAngle =
                0.0f < spin && spin < SceneVehicleMath::WheelSpinAnglePeriod
                ? spin
                : GmFunc::Mod(
                          spin, 0.0f, SceneVehicleMath::WheelSpinAnglePeriod);

        GmVec3 normal = wheel.accumulatedContactNormal;
        const float lengthSquared =
                (normal.y * normal.y + normal.x * normal.x) +
                normal.z * normal.z;
        if (lengthSquared > VectorEpsilonSquared) {
            normal = VehicleScale(normal, 1.0f / VehicleSqrt(lengthSquared));
            wheel.accumulatedContactNormal = normal;
            const GmVec3 sideSeed = VehicleCross(
                    normal, GmVec3{0.0f, -normal.z, normal.y});
            const GmVec3 side = VehicleNormalizeOr(
                    sideSeed,
                    sideSeed,
                    PhysicsTolerance::SurfaceDirectionLengthSquared);
            const GmVec3 up = VehicleNormalizeOr(
                    normal,
                    normal,
                    PhysicsTolerance::SurfaceDirectionLengthSquared);
            wheel.contactFrame.basisX = side;
            wheel.contactFrame.basisY = up;
            wheel.contactFrame.basisZ = VehicleCross(side, up);
        }

        const float current = wheel.currentVisualSteerAngle;
        const float target = wheel.targetVisualSteerAngle;
        if (target > current) {
            const float next = current + dt;
            wheel.currentVisualSteerAngle = next > target ? target : next;
        } else {
            const float next = current - dt;
            wheel.currentVisualSteerAngle = target > next ? target : next;
        }
    }

#if FOREVERVALIDATOR_INLINE_X86_BINARY32
    // The wheels of a car with four of them, one lane for each.
    static FV_E019_ALWAYS_INLINE __m128 SelectLanes(
            __m128 mask, __m128 taken, __m128 other) noexcept {
        return _mm_or_ps(_mm_and_ps(mask, taken), _mm_andnot_ps(mask, other));
    }

    static FV_E019_ALWAYS_INLINE void StoreVector(
            GmVec3 &out, __m128 lanes) noexcept {
        _mm_storel_pi(reinterpret_cast<__m64 *>(&out.x), lanes);
        _mm_store_ss(&out.z, _mm_movehl_ps(lanes, lanes));
    }

    static FV_E019_ALWAYS_INLINE void IntegrateFourWheelStates(
            Car &car,
            const CSceneVehicleCarTuning &tuning,
            float forwardSpeed,
            float dt,
            OptimizedCpuVehicleLateWheels &late) {
        Wheel *const wheels = car.wheels.data();
        const auto gather = [wheels](auto field) noexcept {
            return _mm_setr_ps(field(wheels[0].realTimeState),
                               field(wheels[1].realTimeState),
                               field(wheels[2].realTimeState),
                               field(wheels[3].realTimeState));
        };
        using State = Wheel::SRealTimeState;
        const __m128 zero = _mm_setzero_ps();
        const __m128 step = _mm_set1_ps(dt);

        const bool allOnGround = wheels[0].realTimeState.contactPresent &&
                wheels[1].realTimeState.contactPresent &&
                wheels[2].realTimeState.contactPresent &&
                wheels[3].realTimeState.contactPresent;
        __m128 speeds;
        if (allOnGround && !car.gearedDrive.wheelSpeedOverrideActive) {
            speeds = _mm_div_ps(
                    _mm_set1_ps(forwardSpeed),
                    _mm_setr_ps(wheels[0].rollingRadius,
                                wheels[1].rollingRadius,
                                wheels[2].rollingRadius,
                                wheels[3].rollingRadius));
            alignas(16) float values[4];
            _mm_store_ps(values, speeds);
            for (std::size_t index = 0u; index < 4u; ++index) {
                wheels[index].realTimeState.wheelAngularSpeed = values[index];
            }
        } else {
            for (std::size_t index = 0u; index < 4u; ++index) {
                UpdateWheelSpeed(car, wheels[index], tuning, forwardSpeed, dt);
            }
            speeds = gather([](const State &state) noexcept {
                return state.wheelAngularSpeed;
            });
        }

        const __m128 period = _mm_set1_ps(SceneVehicleMath::WheelSpinAnglePeriod);
        __m128 spins = _mm_add_ps(
                _mm_mul_ps(speeds, step),
                gather([](const State &state) noexcept {
                    return state.wheelSpinAngle;
                }));
        if (_mm_movemask_ps(_mm_and_ps(_mm_cmplt_ps(zero, spins),
                                       _mm_cmplt_ps(spins, period))) != 15) {
            spins = WrapSpins(spins);
        }

        const __m128 current = gather([](const State &state) noexcept {
            return state.currentVisualSteerAngle;
        });
        const __m128 target = gather([](const State &state) noexcept {
            return state.targetVisualSteerAngle;
        });
        const __m128 raised = _mm_add_ps(current, step);
        const __m128 lowered = _mm_sub_ps(current, step);
        const __m128 steer = SelectLanes(
                _mm_cmplt_ps(current, target),
                SelectLanes(_mm_cmplt_ps(target, raised), target, raised),
                SelectLanes(_mm_cmplt_ps(lowered, target), target, lowered));
        // Spin and steering angle of two wheels each.
        const __m128 angles01 = _mm_unpacklo_ps(spins, steer);
        const __m128 angles23 = _mm_unpackhi_ps(spins, steer);
        alignas(16) float angles[8];
        _mm_store_ps(angles, angles01);
        _mm_store_ps(angles + 4, angles23);
        for (std::size_t index = 0u; index < 4u; ++index) {
            State &state = wheels[index].realTimeState;
            state.wheelSpinAngle = angles[2u * index];
            state.currentVisualSteerAngle = angles[2u * index + 1u];
        }

        const __m128 x = gather([](const State &state) noexcept {
            return state.accumulatedContactNormal.x;
        });
        const __m128 y = gather([](const State &state) noexcept {
            return state.accumulatedContactNormal.y;
        });
        const __m128 z = gather([](const State &state) noexcept {
            return state.accumulatedContactNormal.z;
        });
        const __m128 lengthSquared = _mm_add_ps(
                _mm_add_ps(_mm_mul_ps(y, y), _mm_mul_ps(x, x)),
                _mm_mul_ps(z, z));
        const __m128 touches = _mm_cmplt_ps(
                _mm_set1_ps(VectorEpsilonSquared), lengthSquared);
        const int touching = _mm_movemask_ps(touches);
        if (touching == 0) {
            return;
        }
        const __m128 scale = InverseLengths(touches, lengthSquared);
        const __m128 normalX = _mm_mul_ps(x, scale);
        const __m128 normalY = _mm_mul_ps(y, scale);
        const __m128 normalZ = _mm_mul_ps(z, scale);
        __m128 normals[4] = {normalX, normalY, normalZ, zero};
        _MM_TRANSPOSE4_PS(normals[0], normals[1], normals[2], normals[3]);
        for (std::size_t index = 0u; index < 4u; ++index) {
            if ((touching & (1 << index)) != 0) {
                StoreVector(wheels[index].realTimeState.accumulatedContactNormal,
                            normals[index]);
            }
        }
        const auto keep = [touches](float *kept, __m128 lanes) noexcept {
            _mm_storeu_ps(kept,
                          SelectLanes(touches, lanes, _mm_loadu_ps(kept)));
        };
        keep(late.normalX, normalX);
        keep(late.normalY, normalY);
        keep(late.normalZ, normalZ);
        late.touching |= touching;
    }

    // A lane that is not in the mask calculates with ones, which raise nothing.
    static FV_E019_ALWAYS_INLINE __m128 InverseLengths(
            __m128 mask, __m128 squared) noexcept {
        const __m128 one = _mm_set1_ps(1.0f);
        return _mm_div_ps(one, _mm_sqrt_ps(SelectLanes(mask, squared, one)));
    }

    static FV_E019_ALWAYS_INLINE void NormalizeLanes(
            __m128 &a, __m128 &b, __m128 &c) noexcept {
        const __m128 squared = _mm_add_ps(
                _mm_add_ps(_mm_mul_ps(a, a), _mm_mul_ps(b, b)),
                _mm_mul_ps(c, c));
        const __m128 longEnough = _mm_cmplt_ps(
                _mm_set1_ps(PhysicsTolerance::SurfaceDirectionLengthSquared),
                squared);
        const __m128 scale = InverseLengths(longEnough, squared);
        a = SelectLanes(longEnough, _mm_mul_ps(a, scale), a);
        b = SelectLanes(longEnough, _mm_mul_ps(b, scale), b);
        c = SelectLanes(longEnough, _mm_mul_ps(c, scale), c);
    }

    // The contact frame of each wheel that has touched the ground.
    static FV_E019_ALWAYS_INLINE void SetFourContactFrames(
            Wheel *wheels, const OptimizedCpuVehicleLateWheels &late) {
        const __m128 zero = _mm_setzero_ps();
        const __m128 touches = _mm_castsi128_ps(_mm_cmpgt_epi32(
                _mm_and_si128(_mm_set1_epi32(late.touching),
                              _mm_setr_epi32(1, 2, 4, 8)),
                _mm_setzero_si128()));
        const __m128 normalX = _mm_and_ps(touches, _mm_loadu_ps(late.normalX));
        const __m128 normalY = _mm_and_ps(touches, _mm_loadu_ps(late.normalY));
        const __m128 normalZ = _mm_and_ps(touches, _mm_loadu_ps(late.normalZ));
        const __m128 seedZ = _mm_xor_ps(normalZ, _mm_set1_ps(-0.0f));
        __m128 sideX = _mm_sub_ps(_mm_mul_ps(normalY, normalY),
                                  _mm_mul_ps(normalZ, seedZ));
        __m128 sideY = _mm_sub_ps(_mm_mul_ps(normalZ, zero),
                                  _mm_mul_ps(normalX, normalY));
        __m128 sideZ = _mm_sub_ps(_mm_mul_ps(normalX, seedZ),
                                  _mm_mul_ps(normalY, zero));
        NormalizeLanes(sideX, sideY, sideZ);
        __m128 upX = normalX;
        __m128 upY = normalY;
        __m128 upZ = normalZ;
        NormalizeLanes(upX, upY, upZ);
        const __m128 ahead2 = _mm_sub_ps(_mm_mul_ps(sideX, upY),
                                         _mm_mul_ps(sideY, upX));
        __m128 first[4] = {sideX, sideY, sideZ, upX};
        _MM_TRANSPOSE4_PS(first[0], first[1], first[2], first[3]);
        __m128 second[4] = {
                upY,
                upZ,
                _mm_sub_ps(_mm_mul_ps(sideY, upZ), _mm_mul_ps(sideZ, upY)),
                _mm_sub_ps(_mm_mul_ps(sideZ, upX), _mm_mul_ps(sideX, upZ)),
        };
        _MM_TRANSPOSE4_PS(second[0], second[1], second[2], second[3]);
        alignas(16) float last[4];
        _mm_store_ps(last, ahead2);
        for (std::size_t index = 0u; index < 4u; ++index) {
            if ((late.touching & (1 << index)) == 0) {
                continue;
            }
            static_assert(sizeof(GmMat3) == 9u * sizeof(float));
            float *const frame =
                    &wheels[index].realTimeState.contactFrame.basisX.x;
            _mm_storeu_ps(frame, first[index]);
            _mm_storeu_ps(frame + 4, second[index]);
            frame[8] = last[index];
        }
    }

    static FV_E019_NOINLINE __m128 WrapSpins(__m128 lanes) {
        alignas(16) float spins[4];
        _mm_store_ps(spins, lanes);
        for (float &spin : spins) {
            if (!(0.0f < spin &&
                  spin < SceneVehicleMath::WheelSpinAnglePeriod)) {
                spin = GmFunc::Mod(
                        spin, 0.0f, SceneVehicleMath::WheelSpinAnglePeriod);
            }
        }
        return _mm_load_ps(spins);
    }

    // Every wheel's suspension follows its rest position.
    static FV_E019_ALWAYS_INLINE void FollowFourWheelRests(
            Car &car,
            const CSceneVehicleCarTuning &tuning,
            float dt,
            OptimizedCpuVehicleLateWheels &late) {
        Wheel *const wheels = car.wheels.data();
        const __m128 absorb = _mm_setr_ps(
                wheels[0].realTimeState.damperAbsorb,
                wheels[1].realTimeState.damperAbsorb,
                wheels[2].realTimeState.damperAbsorb,
                wheels[3].realTimeState.damperAbsorb);
        const __m128 base = _mm_sub_ps(
                absorb,
                _mm_setr_ps(wheels[0].realTimeState.maxReplacementY,
                            wheels[1].realTimeState.maxReplacementY,
                            wheels[2].realTimeState.maxReplacementY,
                            wheels[3].realTimeState.maxReplacementY));
        const __m128 step = _mm_set1_ps(dt);
        const __m128 displacement = _mm_sub_ps(
                _mm_set1_ps(tuning.suspension.wheelRestDamperAbsorb), base);
        const __m128 target = _mm_add_ps(
                _mm_mul_ps(
                        _mm_mul_ps(displacement, step),
                        _mm_set1_ps(tuning.suspension.wheelAbsorbFollowCoef)),
                base);
        const __m128 velocity =
                _mm_div_ps(_mm_sub_ps(target, absorb), step);
        alignas(16) float states[8];
        _mm_store_ps(states, _mm_unpacklo_ps(target, velocity));
        _mm_store_ps(states + 4, _mm_unpackhi_ps(target, velocity));
        for (std::size_t index = 0u; index < 4u; ++index) {
            Wheel &wheel = wheels[index];
            Wheel::SRealTimeState &state = wheel.realTimeState;
            state.damperAbsorb = states[2u * index];
            state.damperVelocity = states[2u * index + 1u];
            state.maxReplacementY = 0.0f;

            // The rest pose, only lower. Adding -0 changes no float.
            static_assert(sizeof(GmIso4) == 12u * sizeof(float));
            const float *const rest =
                    &wheel.surfaceHandler.RestPose().rotation.basisX.x;
            const __m128 lowering = _mm_setr_ps(
                    -0.0f, -0.0f, -states[2u * index], -0.0f);
            GmIso4 pose;
            float *const lowered = &pose.rotation.basisX.x;
            _mm_storeu_ps(lowered, _mm_loadu_ps(rest));
            _mm_storeu_ps(lowered + 4, _mm_loadu_ps(rest + 4));
            _mm_storeu_ps(lowered + 8,
                          _mm_add_ps(_mm_loadu_ps(rest + 8), lowering));
            wheel.surfaceHandler.SetCurrentPose(pose);
            if (CPlugTree *tree = wheel.surfaceHandler.Tree()) {
                tree->SetLocation(pose);
            }
            if (!late.surfacesMayWait && car.wheelSurfaceObserver != nullptr) {
                car.wheelSurfaceObserver->OnWheelSurfaceUpdated(car, wheel);
            }
        }
        late.surfacesMoved = late.surfacesMayWait;
    }
#endif

    // Every front wheel that is seen turns by the same angle.
    static FV_E019_ALWAYS_INLINE void TurnWheels(
            Car &car, float steering, float denominator) {
        const OptimizedCpuVehicleMath::SineCosine yaw =
                OptimizedCpuVehicleMath::SineAndCosine(
                        denominator < 1.0e-5f ? 0.0f
                                              : -steering / denominator);
        for (Wheel &wheel : car.wheels) {
            const GmMat3 rest = wheel.surfaceHandler.RestRotation();
            GmMat3 &rotation = wheel.realTimeState.visualRotation;
            if (IsFrontVehicleWheel(wheel.axle)) {
                const auto turn = [&yaw](const GmVec3 &basis) noexcept {
                    return GmVec3{
                            basis.x * yaw.cosine + basis.z * yaw.sine,
                            basis.y,
                            basis.x * -yaw.sine + basis.z * yaw.cosine,
                    };
                };
                rotation.basisX = turn(rest.basisX);
                rotation.basisY = turn(rest.basisY);
                rotation.basisZ = turn(rest.basisZ);
            } else {
                rotation = rest;
            }
        }
    }

    // Does what the steps of a tick have left for its last one.
    static FV_E019_NOINLINE void FinishLateWheels(
            Car &car, OptimizedCpuVehicleLateWheels &late) {
        if (late.turned) {
            TurnWheels(car, late.steering, late.yawDenominator);
        }
#if FOREVERVALIDATOR_INLINE_X86_BINARY32
        if (late.touching != 0) {
            SetFourContactFrames(car.wheels.data(), late);
        }
#endif
        if (late.surfacesMoved && car.wheelSurfaceObserver != nullptr) {
            for (Wheel &wheel : car.wheels) {
                car.wheelSurfaceObserver->OnWheelSurfaceUpdated(car, wheel);
            }
        }
        late.Clear();
    }

    static FV_E019_ALWAYS_INLINE void UpdateWheelSpeed(
            Car &car,
            Wheel &wheel,
            const CSceneVehicleCarTuning &tuning,
            float forwardSpeed,
            float dt) {
        if (!wheel.realTimeState.contactPresent) {
            car.WheelUpdateSpeedFromVehicleSpeed(wheel, forwardSpeed, dt);
            return;
        }
        wheel.realTimeState.wheelAngularSpeed =
                car.gearedDrive.wheelSpeedOverrideActive &&
                                !car.gearedDrive.wheelDriveSpeedInhibited
                ? tuning.gearedDrive.burnout.wheelAngularSpeedOverride
                : forwardSpeed / wheel.rollingRadius;
    }

    static FV_E019_ALWAYS_INLINE void UpdateWheelVisuals(
            Car &car,
            const CSceneVehicleCarTuning &tuning,
            const OptimizedCpuCompiledVehicleTuning &compiled,
            float forwardSpeed,
            float dt,
            OptimizedCpuVehicleLateWheels &late) {
        const float steering = car.controls.currentSteering;
        const float denominator =
                std::fabs(forwardSpeed) * tuning.visual.wheelSpeedScale +
                tuning.visual.wheelSpeedBase;
        float maxSteerDegrees = WheelVisualDefaultMaxSteerDegrees;
        if (tuning.visual.wheelSteerAngleFromSpeedCurve.IsBound()) {
            maxSteerDegrees = compiled.wheelSteerAngle.Evaluate(
                    std::fabs(forwardSpeed) *
                    SceneVehicleMath::SpeedKilometersPerHourScale);
        }
        const float maxSteerRadians =
                (maxSteerDegrees * SceneVehicleMath::Pi) /
                DegreesToRadiansDivisor;
        const float steerAngle = -steering * maxSteerRadians;

        for (Wheel &wheel : car.wheels) {
            wheel.realTimeState.targetVisualSteerAngle =
                    IsFrontVehicleWheel(wheel.axle) ? steerAngle : 0.0f;
        }
#if FOREVERVALIDATOR_INLINE_X86_BINARY32
        if (car.wheels.size() == 4u) {
            late.turned = true;
            late.steering = steering;
            late.yawDenominator = denominator;
            IntegrateFourWheelStates(car, tuning, forwardSpeed, dt, late);
            return;
        }
#else
        (void)late;
#endif
        TurnWheels(car, steering, denominator);
        for (Wheel &wheel : car.wheels) {
            UpdateWheelSpeed(car, wheel, tuning, forwardSpeed, dt);
            IntegrateWheelState(wheel.realTimeState, dt);
        }
    }

    static FV_E019_ALWAYS_INLINE void IntegrateWheels(
            Car &car,
            const CSceneVehicleCarTuning &tuning,
            float dt,
            OptimizedCpuVehicleLateWheels &late) {
        if (tuning.wheelForceMode !=
                    CSceneVehicleCarWheelForceMode_FollowAbsorb &&
            tuning.wheelForceMode !=
                    CSceneVehicleCarWheelForceMode_FollowAbsorbWithImpulse) {
            for (Wheel &wheel : car.wheels) {
                car.WheelIntegrate(wheel, dt);
            }
            return;
        }
#if FOREVERVALIDATOR_INLINE_X86_BINARY32
        if (car.wheels.size() == 4u) {
            FollowFourWheelRests(car, tuning, dt, late);
            return;
        }
#else
        (void)late;
#endif
        for (Wheel &wheel : car.wheels) {
            Wheel::SRealTimeState &state = wheel.realTimeState;
            const float baseAbsorb =
                    state.damperAbsorb - state.maxReplacementY;
            const float displacement =
                    tuning.suspension.wheelRestDamperAbsorb - baseAbsorb;
            const float targetAbsorb =
                    displacement * dt *
                            tuning.suspension.wheelAbsorbFollowCoef +
                    baseAbsorb;
            state.damperVelocity = (targetAbsorb - state.damperAbsorb) / dt;
            state.damperAbsorb = targetAbsorb;
            state.maxReplacementY = 0.0f;

            CSceneVehicle::SSurfaceHandler &surface = wheel.surfaceHandler;
            surface.ResetCurrentPose();
            surface.OffsetCurrentY(-targetAbsorb);
            if (CPlugTree *tree = surface.Tree()) {
                tree->SetLocation(surface.RestPose());
                tree->SetTranslation(surface.CurrentPoint());
            }
            if (car.wheelSurfaceObserver != nullptr) {
                car.wheelSurfaceObserver->OnWheelSurfaceUpdated(car, wheel);
            }
        }
    }

    static FV_E019_ALWAYS_INLINE void IntegrateVehicle(
            Car &car,
            const CSceneVehicleCarTuning &tuning,
            const OptimizedCpuCompiledVehicleTuning &compiled,
            float dt,
            float forwardSpeed,
            OptimizedCpuVehicleLateWheels &late,
            const forevervalidator::simulation::
                    OptimizedCpuVehicleCollisionBoundsPlan
                            *collisionBoundsPlan) {
        if (car.integration.updateWheelVisuals) {
            UpdateWheelVisuals(car, tuning, compiled, forwardSpeed, dt, late);
        }
        if (car.integration.integrateWheels) {
            IntegrateWheels(car, tuning, dt, late);
        }
        if (car.integration.integrateEngine) {
            if (!car.controls.forcedLowSpeedFriction) {
                car.EngineIntegrate(
                        !car.engine.useLowSpeedGateB
                                ? car.controls.lowSpeedGateA
                                : car.controls.lowSpeedGateB,
                        dt);
            } else {
                car.engine.engineInputMemory = 0.0f;
            }
        }
        car.UpdateCurrentSteering(
                const_cast<CSceneVehicleCarTuning *>(&tuning), dt);
        if (collisionBoundsPlan == nullptr) {
            car.RefreshCollisionTree();
        } else {
            collisionBoundsPlan->RefreshRuntimeCertified();
        }
    }

    // Most steps have neither a car that coasts nor one that has just touched a
    // wall.
    static FV_E019_ALWAYS_INLINE void ApplyFrictionForces(
            Car &car,
            const CSceneVehicleCarTuning &tuning,
            u32 tick,
            const GmVec3 &speed) {
        const float gate = !car.engine.useLowSpeedGateB
                ? car.controls.lowSpeedGateA
                : car.controls.lowSpeedGateB;
        const u32 lastContact = car.contacts.lateralSlowDownLastTick;
        const bool slowsDown = car.contacts.lateralSlowDownContactActive ||
                (tuning.handlingModel >=
                         CSceneVehicleCarHandlingModel_SlipResponse &&
                 lastContact <= tick &&
                 tick - lastContact <
                         tuning.slipResponse.lateralSlowDownTickWindow);
        if (gate < 1.0e-5f || car.controls.forcedLowSpeedFriction ||
            slowsDown) {
            car.ApplyFrictionForces(speed);
        }
    }

    // The values of the first wheel's ground, once for each wheel on any.
    static FV_E019_ALWAYS_INLINE void ComputeGroundMaterial(
            Car &car,
            u32 contactCount,
            CSceneVehicleMaterial::SBlendableVals &out) {
        out = {};
        if (contactCount == 0u) {
            return;
        }
        const CSceneVehicleMaterial::SBlendableVals ground =
                Material(car, car.wheels.front())->blendableVals;
        for (u32 index = 0u; index < contactCount; ++index) {
            out.x += ground.x;
            out.y += ground.y;
            out.z += ground.z;
            out.w += ground.w;
        }
        const float share = 1.0f / static_cast<float>(contactCount);
        out.x *= share;
        out.y *= share;
        out.z *= share;
        out.w *= share;
    }

    static FV_E019_ALWAYS_INLINE float SlopeAdherenceBlend(
            float slope, float minimum, float maximum) noexcept {
        if (!(minimum <= slope)) {
            return 0.0f;
        }
        if (!(maximum >= slope)) {
            return 1.0f;
        }
        const float angle =
                ((slope - minimum) / (maximum - minimum)) *
                SlopeAdherenceCosineRampPi * SlopeAdherenceCosineRampHalf;
        return 1.0f - OptimizedCpuVehicleMath::Cosine(angle);
    }

    static FV_E019_ALWAYS_INLINE void GetSlopeAdherence(
            const CSceneVehicleCarTuning &tuning,
            const GmVec3 &normal,
            float &outFirst,
            float &outSecond) noexcept {
        const float upward = VehicleReadAlone(normal.y);
        const float upwardSquared = upward * upward;
        const float lengthSquared =
                (upwardSquared + normal.x * normal.x) + normal.z * normal.z;
        if (!(1.0e-10f < lengthSquared)) {
            return;
        }
        // Mostly the car stands flat enough for both limits. Their squares
        // tell that without a root; close to a limit the exact way decides.
        const auto &limits = tuning.bodyAirResponse;
        const float maximum =
                limits.slopeAdherence1Max > limits.slopeAdherence2Max
                ? limits.slopeAdherence1Max
                : limits.slopeAdherence2Max;
        if (lengthSquared < 1.0e30f && maximum < 2.0f &&
            0.9999f * upwardSquared >
                    (maximum * maximum + 1.0e-12f) * lengthSquared &&
            limits.slopeAdherence1Min <= maximum &&
            limits.slopeAdherence2Min <= maximum) {
            outFirst = 1.0f;
            outSecond = 1.0f;
            return;
        }
        const float slope = std::fabs(VehicleFromDouble(
                static_cast<double>(upward) /
                static_cast<double>(VehicleSqrt(lengthSquared))));
        outFirst = SlopeAdherenceBlend(
                slope,
                tuning.bodyAirResponse.slopeAdherence1Min,
                tuning.bodyAirResponse.slopeAdherence1Max);
        outSecond = SlopeAdherenceBlend(
                slope,
                tuning.bodyAirResponse.slopeAdherence2Min,
                tuning.bodyAirResponse.slopeAdherence2Max);
    }

    static FV_E019_ALWAYS_INLINE float ComputeVisualSteerYaw(
            const Car &car,
            const CSceneVehicleCarTuning &tuning,
            const GmVec3 &linearSpeed) {
        constexpr float SafeTrigInteriorLimit = 1.0f - 1.0e-6f;
        const float steering = car.controls.currentSteering;
        const float denominator =
                std::fabs(linearSpeed.z) * tuning.visual.wheelSpeedScale +
                tuning.visual.wheelSpeedBase;
        float angle = 0.0f;
        // Without steering any angle gives the same zero.
        if (!(denominator < ScalarEpsilon) &&
            (steering != 0.0f || !std::isfinite(denominator))) {
            const float input = 1.0f / denominator;
            angle = SafeTrigInteriorLimit < input
                    ? GmFunc::AsinSafe(input)
                    : OptimizedCpuVehicleMath::Arcsine(input);
        }
        return -steering * angle;
    }

    static FV_E019_ALWAYS_INLINE int ApplyWaterForces(
            Car &car,
            const CSceneVehicleWaterZone *water,
            const GmIso4 &location,
            const GmVec3 &currentForce,
            VehicleForceSum &sum) {
        if (water == nullptr) {
            return 0;
        }
        // Most cars are nowhere near the water, however deep it is.
        const GmBoxAligned &box = car.WaterState().boxLocal;
        const GmVec3 up{location.rotation.basisX.y, location.rotation.basisY.y,
                        location.rotation.basisZ.y};
        const float centerY =
                GmMath::Dot(up, box.center) + location.translation.y;
        const float halfY = GmMath::Dot(
                {std::fabs(up.x), std::fabs(up.y), std::fabs(up.z)},
                box.halfExtents);
        if (!(water->SurfaceHeight() - (centerY - std::fabs(halfY)) > 0.5f)) {
            return 0;
        }
        sum.Store();
        const int active = car.ApplyWaterForces(currentForce);
        sum.Load();
        return active;
    }

    // The force of a wheel's suspension on the car.
    static FV_E019_ALWAYS_INLINE void AddSuspensionForce(
            const Wheel &wheel,
            const CSceneVehicleCarTuning &tuning,
            VehicleForceSum &sum) noexcept {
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

    static FV_E019_ALWAYS_INLINE void ApplyModel6ContactForces(
            Car &car,
            const Request &request,
            const CSceneVehicleCarTuning &tuning,
            const OptimizedCpuCompiledVehicleTuning &compiled,
            float speedKilometersPerHour,
            float maxSideFriction,
            const GmVec3 &bodyCenter,
            CSceneVehicleCar::Model6ForceState &state,
            VehicleForceSum &sum) {
        const CSceneVehicleCarGearedDriveTuning &drive = tuning.gearedDrive;
        const CSceneVehicleCarTuningSuspension &suspension =
                tuning.suspension;
        const bool spins = car.gearedDrive.burnoutPhase ==
                CSceneVehicleCarBurnoutPhase_TimedSpin;
        const float burnoutRollover = spins
                ? compiled.burnoutRollover.Evaluate(speedKilometersPerHour)
                : 0.0f;
        const float burnoutSideScale = spins
                ? car.BurnoutSideForceFade(&tuning, state.tick)
                : 1.0f;
        const OptimizedCpuVehicleMath::SineCosine steer =
                OptimizedCpuVehicleMath::SineAndCosine(
                        request.visualSteerYaw);

        GmVec3 feedbackForce = VehicleScale(
                car.gearedDrive.scaledCurrentForce,
                -tuning.feedback.forceDivisor);
        if (VehicleSqrt(VehicleLengthSquared(feedbackForce)) <
            drive.currentForceTorqueMin) {
            feedbackForce = {};
        }

        // The wheels mostly share a material.
        const Wheel *materialWheel = nullptr;
        float materialGrip = 0.0f;
        for (std::size_t index = 0u; index < car.wheels.size(); ++index) {
            Wheel &wheel = car.wheels[index];
            if (!wheel.realTimeState.contactPresent) {
                continue;
            }
            AddSuspensionForce(wheel, tuning, sum);
            if (!(drive.lateralForceScale >= 0.0f)) {
                continue;
            }

            GmVec3 sideAxis = VehicleNormalizeOr(
                    {wheel.realTimeState.accumulatedContactNormal.y,
                     -wheel.realTimeState.accumulatedContactNormal.x,
                     0.0f},
                    GmVec3{1.0f, 0.0f, 0.0f},
                    VectorEpsilonSquared);
            if (IsFrontVehicleWheel(wheel.axle)) {
                sideAxis = {
                        steer.cosine * sideAxis.x,
                        steer.cosine * sideAxis.y,
                        -steer.sine + steer.cosine * sideAxis.z,
                };
            }

            const GmVec3 &contactPoint =
                    wheel.realTimeState.latestContactPoint;
            const GmVec3 feedbackTorque = VehicleCross(
                    {contactPoint.x - bodyCenter.x,
                     contactPoint.y - bodyCenter.y,
                     contactPoint.z - bodyCenter.z},
                    feedbackForce);
            sum.AddTiltTorque(
                    feedbackTorque.x * -1.0f * drive.currentTorqueXScale,
                    feedbackTorque.z * -1.0f * drive.currentTorqueZScale);
            if (spins) {
                sum.AddPitchTorque(burnoutRollover);
            }

            float damper = 0.0f;
            if (suspension.damperModulationMinAbsorb !=
                suspension.damperModulationMaxAbsorb) {
                damper = (wheel.realTimeState.damperAbsorb -
                          suspension.damperModulationMinAbsorb) /
                         (suspension.damperModulationMaxAbsorb -
                          suspension.damperModulationMinAbsorb);
            }
            const bool slipping = wheel.realTimeState.slipping;
            const float slippingGrip =
                    slipping ? drive.slippingSideFrictionScale : 1.0f;
            const float brakingGrip =
                    slipping && car.controls.lowSpeedGateB >
                                        LowSpeedGateThreshold
                    ? drive.lowSpeedBSlippingGripScale
                    : 1.0f;
            if (materialWheel == nullptr ||
                materialWheel->realTimeState.contactMaterial !=
                        wheel.realTimeState.contactMaterial) {
                materialWheel = &wheel;
                materialGrip = Material(car, wheel)->blendableVals.w;
            }
            const float maxForce =
                    materialGrip *
                    request.slopeAdherenceA * maxSideFriction *
                    slippingGrip * brakingGrip *
                    compiled.damperModulation[index].Evaluate(damper);
            float sideForce = -drive.lateralForceScale * 0.5f *
                    VehicleDot(request.linearSpeed, sideAxis) *
                    burnoutSideScale;
            wheel.realTimeState.slipping = maxForce < std::fabs(sideForce);
            if (wheel.realTimeState.slipping) {
                const float cap = SignOfSideForce(sideForce) * maxForce;
                sideForce = (1.0f - drive.sideFrictionSlipBlend) * cap +
                            drive.sideFrictionSlipBlend * sideForce;
                request.outSlipFlag = 1;
            }

            if (state.dirtSlideSurface) {
                sum.Store();
                car.ApplyModel6DirtSlide(request, tuning, state);
                sum.Load();
            }
            sum.AddForce(VehicleScale(sideAxis, sideForce));
        }
    }

    static FV_E019_ALWAYS_INLINE float Model6SteerAssistRamp(
            const CSceneVehicleCarTuning &tuning,
            const GmVec3 &linearSpeed) noexcept {
        const float speed = VehicleSqrt(VehicleLengthSquared(linearSpeed));
        if (speed < 0.7f) {
            return 0.0f;
        }
        if (speed > tuning.steering.assistFullSpeed) {
            return 1.0f;
        }
        return OptimizedCpuVehicleMath::Sine(
                (speed / tuning.steering.assistFullSpeed) *
                SceneVehicleMath::HalfPi);
    }

    static FV_E019_ALWAYS_INLINE float Model6DriveForce(
            Car &car,
            const Request &request,
            const CSceneVehicleCarTuning &tuning,
            const OptimizedCpuCompiledVehicleTuning &compiled,
            float speedKilometersPerHour,
            u32 tick,
            int waterActive,
            float slipAccelMix) {
        const bool reverse = car.engine.useLowSpeedGateB;
        const float gearAcceleration = reverse
                ? compiled.rearGearAcceleration.Evaluate(
                          speedKilometersPerHour)
                : compiled.acceleration.Evaluate(speedKilometersPerHour);
        const float turboForce =
                car.turbo.type != CSceneVehicleCar::ETurboType_Inactive
                ? gearAcceleration * car.turbo.impulseScale
                : 0.0f;
        if (car.controls.forcedLowSpeedFriction) {
            return turboForce;
        }

        float acceleration = 0.0f;
        if (car.gearedDrive.engineState !=
            CSceneVehicleCarEngineControlState_GearShift) {
            const float slippingAcceleration =
                    tuning.slipResponse.slippingAccelScale *
                    compiled.slippingAcceleration.Evaluate(
                            speedKilometersPerHour);
            acceleration = (1.0f - slipAccelMix) * slippingAcceleration +
                           gearAcceleration * slipAccelMix;
        }
        const float steeringSlowdown =
                tuning.steering.slowDownScale *
                std::fabs(car.controls.currentSteering) *
                compiled.steerSlowdown.Evaluate(speedKilometersPerHour) *
                (reverse ? -1.0f : 1.0f);
        const bool burns = car.gearedDrive.burnoutPhase !=
                CSceneVehicleCarBurnoutPhase_Inactive;
        const float exitAcceleration =
                burns ? car.BurnoutExitAcceleration(&tuning, tick) : 0.0f;
        const float driveFade =
                burns ? car.BurnoutDriveFade(&tuning, tick) : 1.0f;
        const float driveForce =
                exitAcceleration +
                driveFade *
                        (turboForce +
                         (car.controls.lowSpeedGateA *
                                  request.materialVals.y +
                          (reverse ? -1.0f : 0.0f) *
                                  request.materialVals.y *
                                  car.controls.lowSpeedGateB) *
                                 acceleration) -
                steeringSlowdown;
        return waterActive != 0 ? driveForce * 0.5f : driveForce;
    }

    static FV_E019_ALWAYS_INLINE void ApplyModel6GroundForces(
            Car &car,
            const Request &request,
            const CSceneVehicleCarTuning &tuning,
            const OptimizedCpuCompiledVehicleTuning &compiled,
            float speedKilometersPerHour,
            float maxSideFriction,
            CSceneVehicleCar::Model6ForceState &state,
            VehicleForceSum &sum) {
        const CSceneVehicleCarGearedDriveTuning &drive = tuning.gearedDrive;
        const GmVec3 linearSpeed = request.linearSpeed;
        if (!car.controls.forcedLowSpeedFriction &&
            car.controls.lowSpeedGateB > LowSpeedGateThreshold) {
            if (car.controls.lowSpeedGateA < LowSpeedGateThreshold &&
                car.gearedDrive.burnoutPhase ==
                        CSceneVehicleCarBurnoutPhase_TimedSpin) {
                car.gearedDrive.burnoutExitStartTick = state.tick;
                car.gearedDrive.burnoutPhase =
                        CSceneVehicleCarBurnoutPhase_ExitFade;
            }
            car.TryEnterForwardBurnout(
                    &tuning,
                    linearSpeed,
                    request.visualSteerYaw,
                    state.frameY,
                    state.tick,
                    request.hasGroundMaterial);
        }
        car.UpdateGearDirection(linearSpeed);

        const float rolloverInput =
                (linearSpeed.x * linearSpeed.x) /
                (std::fabs(linearSpeed.z) + 1.0f);
        sum.AddRollTorque(
                -SignNonNegative(linearSpeed.x) *
                compiled.rolloverLateralFromSpeedRatio.EvaluateSpeed(
                        rolloverInput));

        // The two wheels of an axle only differ in whether they slip.
        const float maxForce = maxSideFriction * request.materialVals.w;
        const float steerAssist =
                Model6SteerAssistRamp(tuning, linearSpeed) *
                car.controls.currentSteering *
                compiled.steerDriveTorque.Evaluate(speedKilometersPerHour);
        const float turningSteerAssist =
                car.engine.useLowSpeedGateB ? -steerAssist : steerAssist;
        struct Axle {
            float halfTrack;
            float torque;
            float limit;
            float requested;
            bool slipped;
        };
        const auto axleForce = [&](float halfTrack) noexcept {
            Axle axle{halfTrack, 0.0f, 0.0f, 0.0f, false};
            float force = -drive.lateralForceScale * 0.5f *
                    (linearSpeed.x + request.angularSpeed.y * halfTrack);
            if (std::fabs(force) > maxForce) {
                axle.limit = maxForce;
                axle.requested = std::fabs(force);
                axle.slipped = true;
                force = SignOfDriveSideForce(force) *
                        ((1.0f - drive.driveSideFrictionSlipBlend) *
                                 maxForce +
                         drive.driveSideFrictionSlipBlend *
                                 std::fabs(force));
            }
            axle.torque = drive.sideForceToDriveTorqueScale * force;
            return axle;
        };
        const Axle front =
                axleForce(car.gearedDrive.wheelLongitudinalSpan * 0.5f);
        const Axle rear =
                axleForce(-car.gearedDrive.wheelLongitudinalSpan * 0.5f);
        for (const Wheel &wheel : car.wheels) {
            const bool isFront = IsFrontVehicleWheel(wheel.axle);
            const Axle &axle = isFront ? front : rear;
            float torque = axle.torque;
            if (isFront) {
                torque -= wheel.realTimeState.slipping
                        ? turningSteerAssist * drive.slippingSteerTorqueScale
                        : turningSteerAssist;
            }
            sum.AddYawTorque(torque * axle.halfTrack);
            state.sideForceLimitTotal += axle.limit;
            state.requestedSideForceTotal += axle.requested;
            state.slipSeen |= axle.slipped;
        }

        car.UpdateSlipMemory(state.tick, state.slipSeen);
        const float slipAccelMix = car.ComputeSlipAccelerationBlend(
                &tuning,
                state.tick,
                state.sideForceLimitTotal,
                state.requestedSideForceTotal);
        const float driveForce = Model6DriveForce(
                car,
                request,
                tuning,
                compiled,
                speedKilometersPerHour,
                state.tick,
                state.waterActive,
                slipAccelMix);
        const CSceneVehicleCar::OpposingLongitudinalResult opposing =
                car.ComputeOpposingLongitudinalForce(
                        &tuning,
                        request.materialVals,
                        linearSpeed,
                        driveForce,
                        state.frameY,
                        state.tick,
                        request.outSlipFlag);
        state.slipSeen |= opposing.slipped;
        request.outSurfaceFeedback = opposing.force;

        float netForce =
                driveForce - SignNonNegative(linearSpeed.z) * opposing.force;
        if (linearSpeed.z > tuning.engineSpeedNorm * request.materialVals.x) {
            netForce = !(netForce < 0.0f)
                    ? -drive.speedLimitForce
                    : netForce - drive.speedLimitForce;
        }
        if (linearSpeed.z < -drive.transmission.reverseSpeedNorm *
                                    request.materialVals.x) {
            netForce = !(netForce > 0.0f)
                    ? drive.speedLimitForce
                    : netForce + drive.speedLimitForce;
        }
        sum.AddForwardForce(netForce * request.slopeAdherenceB);
        sum.AddForwardForce(
                (-drive.forceZScale * request.currentForce.z) /
                tuning.bodyAirResponse.groundedSolidFeedback1);
        car.slipMemory.active = state.slipSeen != 0;
        car.gearedDrive.localSpeed = linearSpeed;
    }

    static FV_E019_ALWAYS_INLINE void ComputeModel6(
            Car &car,
            CHmsDyna &dyna,
            const Request &request,
            const CSceneVehicleCarTuning &tuning,
            const OptimizedCpuCompiledVehicleTuning &compiled,
            const WheelGround &ground,
            const CSceneVehicleWaterZone *water,
            u32 tick) {
        VehicleForceSum sum(dyna, car.forceAccumulators.force);
        car.gearedDrive.frameIso.Set(
                dyna.WriteState().rotation, dyna.WriteState().position);

        CSceneVehicleCar::Model6ForceState state;
        state.frameY = car.gearedDrive.frameIso.rotation.basisY.y;
        state.waterActive = ApplyWaterForces(
                car, water, car.gearedDrive.frameIso, request.currentForce, sum);
        car.controls.noGroundFrictionGuard = state.waterActive != 0;
        static_assert(DirtSlideMaterial < WheelGround::LastBit);
        state.dirtSlideSurface = ground.wheelCount == car.wheels.size() &&
                ground.materials == WheelGround::Bit(DirtSlideMaterial);
        if (car.gearedDrive.burnoutPhase ==
            CSceneVehicleCarBurnoutPhase_CircularDrift) {
            sum.Store();
            car.HandleModel6CircularBurnout(request, tuning, state);
            return;
        }

        state.tick = tick;
        if (car.gearedDrive.burnoutPhase !=
            CSceneVehicleCarBurnoutPhase_Inactive) {
            state.slipSeen = car.AdvanceBurnoutPhases(&tuning, state.tick);
        }
        const float speedKilometersPerHour =
                OptimizedCpuCompiledTuningCurve::ConvertSpeedToKmh(
                        request.linearSpeed.z);
        const float maxSideFriction =
                compiled.maxSideFriction.Evaluate(speedKilometersPerHour);
        ApplyModel6ContactForces(
                car,
                request,
                tuning,
                compiled,
                speedKilometersPerHour,
                maxSideFriction,
                dyna.Parameters().localCenterOfMass,
                state,
                sum);
        if (request.hasGroundMaterial) {
            ApplyModel6GroundForces(
                    car,
                    request,
                    tuning,
                    compiled,
                    speedKilometersPerHour,
                    maxSideFriction,
                    state,
                    sum);
        } else {
            if (car.gearedDrive.burnoutPhase ==
                CSceneVehicleCarBurnoutPhase_TimedSpin) {
                car.gearedDrive.burnoutExitStartTick = state.tick;
                car.gearedDrive.burnoutPhase =
                        CSceneVehicleCarBurnoutPhase_ExitFade;
            }
            car.slipMemory.active = state.slipSeen != 0;
            car.gearedDrive.localSpeed = request.linearSpeed;
        }
        sum.Store();
    }

    static FV_E019_ALWAYS_INLINE void ProcessTurboContacts(
            Car &car,
            CSceneVehicleCarTuning &tuning,
            const WheelGround &ground,
            u32 tick) {
        constexpr std::uint64_t TurboMaterials =
                WheelGround::Bit(TurboDurationAContactId) |
                WheelGround::Bit(TurboDurationBContactId) |
                WheelGround::Bit(TurboRouletteContactId) |
                WheelGround::Bit(ForcedLowSpeedFrictionContactId);
        if ((ground.materials & TurboMaterials) != 0u) {
            car.ProcessTurboContacts(&tuning, tick);
        }
    }

    // On the ground the car mostly only remembers how it turns.
    static FV_E019_ALWAYS_INLINE void ComputeAirControl(
            Car &car,
            const CSceneVehicleCarTuning &tuning,
            const GmVec3 &angularSpeed,
            u32 tick,
            bool isGroundContact,
            bool resetMemory) {
        if (isGroundContact && !resetMemory &&
            tuning.handlingModel ==
                    CSceneVehicleCarHandlingModel_GearedDrive) {
            if (car.controls.noGroundFrictionGuard) {
                return;
            }
            if (car.airControl.refreshMemory) {
                car.airControl.memoryAngular = angularSpeed;
                return;
            }
        }
        car.ComputeAirControl(
                angularSpeed, tick, isGroundContact, resetMemory);
    }

    static FV_E019_ALWAYS_INLINE void UpdateFeedbackTail(
            Car &car,
            const CSceneVehicleCarTuning &tuning,
            const OptimizedCpuCompiledVehicleTuning &compiled,
            float dt,
            const GmVec3 &linearSpeed,
            const GmVec3 &savedForce,
            const GmVec3 &savedImpulse,
            float surfaceFeedback,
            const GmVec3 &force,
            const WheelGround &ground) {
        car.gearedDrive.scaledCurrentForce =
                VehicleScale(force, 1.0f / tuning.feedback.forceDivisor);

        const float feedbackRate =
                compiled.feedbackSurface.Evaluate(surfaceFeedback) +
                tuning.feedback.surfaceBaseRate;
        car.feedback.surfaceAccumulator = ClampZeroOne(
                feedbackRate * dt + car.feedback.surfaceAccumulator);
        car.UpdateFeedbackSpringAxis(
                car.feedback.sideSpring,
                dt,
                savedForce.x,
                savedImpulse.x,
                0);
        car.UpdateFeedbackSpringAxis(
                car.feedback.forwardSpring,
                dt,
                savedForce.z,
                savedImpulse.z,
                1);

        const float direction =
                ground.materials == WheelGround::Bit(FeedbackRampContactId)
                ? 1.0f
                : -1.0f;
        const float curveInput = std::fabs(
                linearSpeed.z *
                SceneVehicleMath::SpeedKilometersPerHourScale);
        car.feedback.ramp0 = ClampZeroOne(
                car.feedback.ramp0 +
                compiled.feedbackRamp0.Evaluate(curveInput) * dt * direction);
        car.feedback.ramp1 = ClampZeroOne(
                car.feedback.ramp1 +
                compiled.feedbackRamp1.Evaluate(curveInput) * dt * direction);
    }

    // The first step of a tick copies all parameters of the car's solid to its
    // body. Only the two that depend on the ground change after that.
    static FV_E019_ALWAYS_INLINE void UpdateBodyParameters(
            Car &car,
            CHmsDyna &dyna,
            CSceneVehicleCarTuning &tuning,
            int isGroundContact,
            OptimizedCpuVehicleTickBody &tickBody) {
        if (!tickBody.parametersAreCurrent) {
            car.UpdateDynaParamsForGroundContact(&tuning, isGroundContact);
            tickBody.parametersAreCurrent = true;
            return;
        }
        const float forceScale = isGroundContact != 0
                ? tuning.bodyAirResponse.groundedSolidFeedback1
                : tuning.bodyAirResponse.airborneSolidFeedback1;
        const float dampingScale = isGroundContact != 0
                ? 0.0f
                : tuning.bodyAirResponse.airborneSolidFeedback0;
        tickBody.solid->vehicleContactFeedbackScale = forceScale;
        tickBody.solid->linearFluidFriction = dampingScale;
        dyna.Parameters().forceScale = forceScale;
        dyna.Parameters().linearDampingScale = dampingScale;
    }

    static FV_E019_HOT_NOINLINE void ComputeForces(
            Car &car,
            CHmsDyna &dyna,
            float dt,
            CSceneVehicleCarTuning &tuning,
            const OptimizedCpuCompiledVehicleTuning &compiled,
            bool reuseIntegratedLinearSpeed,
            OptimizedCpuVehicleTickBody &tickBody,
            OptimizedCpuVehicleLateWheels &late,
            const forevervalidator::simulation::
                    OptimizedCpuVehicleCollisionBoundsPlan
                            *collisionBoundsPlan) {
        GmVec3 savedForce;
        GmVec3 savedImpulse;
        car.SaveAndClearAccumulatedFeedback(savedForce, savedImpulse);

        if (car.integration.speedBlocked ||
            car.integration.speedBlockedSecondary ||
            car.WaterState().boxLocal.halfExtents.x < 0.0f) {
            car.SetZeroDynamics();
            return;
        }

        CreateFakeContacts(car);
        const WheelGround ground = ScanWheelGround(car);
        const CHmsDyna::CHmsStateDyna &body = dyna.CurrentState();
        const VehicleLocalAxes axes(body.rotation);
        GmVec3 linearSpeed = axes.ToLocal(body.linearSpeed);
        IntegrateVehicle(
                car,
                tuning,
                compiled,
                dt,
                linearSpeed.z,
                late,
                collisionBoundsPlan);

        const u32 tick = CMwCmdBufferCore::Current()->Timer().GetTickTime();
        const int isGroundContact = ground.wheelCount != 0u ? 1 : 0;
        UpdateBodyParameters(car, dyna, tuning, isGroundContact,
                             tickBody);

        if (!car.integration.integrateWheels) {
            return;
        }
        // Wheel integration itself does not change item speed. Reuse its
        // authoritative pre-integration read only when the bound observer also
        // certifies that its wheel-update callback preserves dynamics.
        if (!reuseIntegratedLinearSpeed) {
            linearSpeed = axes.ToLocal(body.linearSpeed);
        }

        float surfaceFeedback = 0.0f;
        if (car.integration.zeroHorizontalSpeed) {
            linearSpeed.x = 0.0f;
            linearSpeed.z = 0.0f;
            car.HmsItem()->SetLinearSpeed(linearSpeed);
        } else {
            const GmVec3 angularSpeed = axes.ToLocal(body.angularSpeed);
            const GmVec3 currentForce = axes.ToLocal(body.force);

            car.engine.lowSpeedFeedbackForce = 0.0f;
            ApplyFrictionForces(car, tuning, tick, linearSpeed);
            car.ClampLinearSpeed(linearSpeed);

            CSceneVehicleMaterial::SBlendableVals materialVals;
            const int hasGroundMaterial = isGroundContact;
            ComputeGroundMaterial(car, ground.wheelCount, materialVals);
            float slopeAdherenceA = 1.0f;
            float slopeAdherenceB = 1.0f;
            GetSlopeAdherence(
                    tuning, currentForce, slopeAdherenceA, slopeAdherenceB);
            const float visualSteerYaw =
                    ComputeVisualSteerYaw(car, tuning, linearSpeed);
            car.gearedDrive.localSpeed = linearSpeed;

            int slipFlag = 0;
            if (tuning.handlingModel ==
                CSceneVehicleCarHandlingModel_GearedDrive) {
                const Request request{
                        dt,
                        currentForce,
                        slopeAdherenceA,
                        slopeAdherenceB,
                        linearSpeed,
                        angularSpeed,
                        visualSteerYaw,
                        hasGroundMaterial != 0,
                        materialVals,
                        slipFlag,
                        surfaceFeedback,
                };
                ComputeModel6(car, dyna, request, tuning, compiled, ground,
                              tickBody.water, tick);
            } else {
                car.ComputeSelectedHandlingForces(
                        &tuning,
                        dt,
                        currentForce,
                        slopeAdherenceA,
                        slopeAdherenceB,
                        linearSpeed,
                        angularSpeed,
                        visualSteerYaw,
                        hasGroundMaterial,
                        materialVals,
                        slipFlag,
                        surfaceFeedback);
            }

            const int hasSideSpeedKillContact = ground.killsSideSpeed ? 1 : 0;
            car.UpdateLowSpeedFeedback(&tuning, isGroundContact);
            car.KillSideSpeedForTaggedContact(
                    &tuning, hasSideSpeedKillContact, linearSpeed);

            ComputeAirControl(
                    car,
                    tuning,
                    angularSpeed,
                    tick,
                    isGroundContact != 0,
                    ground.killsSideSpeed);
            if (car.controls.specialContactResponseGate > ScalarEpsilon) {
                car.ApplySpecialContactResponse(
                        &tuning, currentForce, tick, isGroundContact);
            }
            car.UpdateImpactStates(&tuning);
            car.lastComputeForcesTick = tick;
            ProcessTurboContacts(car, tuning, ground, tick);
            car.UpdateTurbo(tick);
        }

        UpdateFeedbackTail(
                car,
                tuning,
                compiled,
                dt,
                linearSpeed,
                savedForce,
                savedImpulse,
                surfaceFeedback,
                axes.ToLocal(body.force),
                ground);
        car.ClearWheelContactScratch();
        car.ResetPerTickContactFeedback();
    }
};

namespace forevervalidator::simulation {

OptimizedCpuVehicleForceContext::OptimizedCpuVehicleForceContext(void) =
        default;

OptimizedCpuVehicleForceContext::~OptimizedCpuVehicleForceContext(void) =
        default;

void OptimizedCpuVehicleForceContext::BeginTick(
        CSceneVehicleCar &car,
        OptimizedCpuBinary32MathPath mathPath,
        CHmsItem::CCallback *enabledComputeForcesCallback) noexcept {
    tickEligible_ = false;
    tickCorpus_ = nullptr;
    stepsFollow_ = false;
    lateWheels_.Clear();
    if (mathPath != OptimizedCpuBinary32MathPath::X86Sse2 ||
        enabledComputeForcesCallback == nullptr ||
        car.ArePhysicsUpdatesEnabled() == 0) {
        return;
    }

    CHmsItem *item = car.HmsItem();
    if (item == nullptr ||
        item->CallbackGet(CHmsItem::ECallback_ComputeForces) !=
                enabledComputeForcesCallback) {
        return;
    }

    CSceneVehicleCarTuning *tuning =
            OptimizedCpuVehicleForceAccess::ActiveTuning(car);
    CPlugTree *collisionTree = item->Solid() != nullptr
            ? item->Solid()->CollisionTree()
            : nullptr;
    CSceneVehicleCarWheelSurfaceObserver *wheelSurfaceObserver =
            OptimizedCpuVehicleForceAccess::WheelSurfaceObserver(car);
    const bool identityChanged =
            car_ != &car || item_ != item || tuning_ != tuning ||
            collisionTree_ != collisionTree;
    if (identityChanged) {
        car_ = &car;
        item_ = item;
        tuning_ = tuning;
        collisionTree_ = collisionTree;
        wheelSurfaceObserver_ = wheelSurfaceObserver;
        wheelSurfaceObserverPreservesDynamics_ =
                car.WheelSurfaceObserverPreservesDynamics();
        canonicalCallback_ = enabledComputeForcesCallback;
        compiledTuning_.reset();
        collisionBoundsPlan_.Clear();
        collisionBoundsPlanAttempted_ = false;
        stableEligible_ = false;
    } else if (canonicalCallback_ != enabledComputeForcesCallback) {
        return;
    } else if (wheelSurfaceObserver_ != wheelSurfaceObserver) {
        wheelSurfaceObserver_ = wheelSurfaceObserver;
        wheelSurfaceObserverPreservesDynamics_ =
                car.WheelSurfaceObserverPreservesDynamics();
    }

    if (!stableEligible_) {
        stableEligible_ =
                OptimizedCpuVehicleForceAccess::HasStableEligibility(
                        car, item, tuning, mathPath);
    }
    if (stableEligible_ && !collisionBoundsPlanAttempted_) {
        collisionBoundsPlanAttempted_ = true;
        if (collisionTree_ != nullptr) {
            (void)collisionBoundsPlan_.TryBuild(*collisionTree_);
        }
    }
    lateWheels_.surfacesMayWait = wheelSurfaceObserverPreservesDynamics_;
    tickEligible_ = stableEligible_ && item->SceneMobilOwner() == &car &&
            CompileTuning(car, *tuning);
    // Nothing that this depends on changes during a tick.
    if (WouldUseSpecializationFor(item) && item->CorpusCount() == 1u &&
        item->CorpusAt(0u)->Dynamics() != nullptr &&
        item->CorpusAt(0u)->OwningZone() != nullptr &&
        item->Solid() != nullptr) {
        tickCorpus_ = item->CorpusAt(0u);
        tickBody_.water = tickCorpus_->OwningZone()->WaterZone();
        tickBody_.solid = &item->Solid()->Physical().Parameters();
        tickBody_.parametersAreCurrent = false;
    }
}

bool OptimizedCpuVehicleForceContext::CompileTuning(
        CSceneVehicleCar &car,
        const CSceneVehicleCarTuning &tuning) noexcept {
    const std::uint64_t curveRevision = CFuncKeys::LatestStorageRevision();
    if (compiledTuning_ != nullptr &&
        comparedCurveRevision_ == curveRevision) {
        return true;
    }
    if (!OptimizedCpuVehicleForceAccess::HasRequiredConfiguration(
                car, tuning)) {
        return false;
    }
    comparedCurveRevision_ = curveRevision;
    if (compiledTuning_ != nullptr &&
        OptimizedCpuVehicleForceAccess::IsCompiled(
                car, tuning, *compiledTuning_)) {
        return true;
    }
    try {
        compiledTuning_ =
                std::make_unique<OptimizedCpuCompiledVehicleTuning>();
    } catch (const std::bad_alloc &) {
        compiledTuning_.reset();
        return false;
    }
    if (!OptimizedCpuVehicleForceAccess::TryCompile(
                car, tuning, *compiledTuning_)) {
        compiledTuning_.reset();
        return false;
    }
    return true;
}

void OptimizedCpuVehicleForceContext::Reset(void) noexcept {
    car_ = nullptr;
    item_ = nullptr;
    tuning_ = nullptr;
    collisionTree_ = nullptr;
    wheelSurfaceObserver_ = nullptr;
    canonicalCallback_ = nullptr;
    compiledTuning_.reset();
    collisionBoundsPlan_.Clear();
    collisionBoundsPlanAttempted_ = false;
    wheelSurfaceObserverPreservesDynamics_ = true;
    stableEligible_ = false;
    tickEligible_ = false;
    tickCorpus_ = nullptr;
    stepsFollow_ = false;
    lateWheels_.Clear();
}

bool OptimizedCpuVehicleForceContext::WouldUseSpecializationFor(
        const CHmsItem *item) const noexcept {
    return tickEligible_ && car_ != nullptr && item_ != nullptr &&
           tuning_ != nullptr && item == item_ && car_->HmsItem() == item_ &&
           item_->SceneMobilOwner() == car_ &&
           OptimizedCpuVehicleForceAccess::WheelSurfaceObserver(*car_) ==
                   wheelSurfaceObserver_ &&
           car_->ArePhysicsUpdatesEnabled() != 0 &&
           OptimizedCpuVehicleForceAccess::ActiveTuning(*car_) ==
                   tuning_ &&
           compiledTuning_ != nullptr &&
           item_->CallbackGet(CHmsItem::ECallback_ComputeForces) ==
                   canonicalCallback_;
}

bool OptimizedCpuVehicleForceContext::TryComputeOwnerForces(
        CHmsCorpus *corpus,
        float dt) {
    if (corpus == nullptr || corpus != tickCorpus_) {
        return false;
    }
    // The kernels' shortcuts hold for every speed a race reaches.
    const GmVec3 &speed = corpus->Dynamics()->CurrentState().linearSpeed;
    if (!std::isfinite(speed.x) || !std::isfinite(speed.y) ||
        !std::isfinite(speed.z)) {
        return false;
    }
    OptimizedCpuVehicleForceAccess::ComputeForces(
            *car_,
            *corpus->Dynamics(),
            dt,
            *tuning_,
            *compiledTuning_,
            wheelSurfaceObserverPreservesDynamics_,
            tickBody_,
            lateWheels_,
            collisionBoundsPlan_.IsFor(collisionTree_)
                    ? &collisionBoundsPlan_
                    : nullptr);
    if (!stepsFollow_) {
        FinishWheels();
    }
    return true;
}

void OptimizedCpuVehicleForceContext::FinishWheels(void) {
    if (!lateWheels_.IsClear()) {
        OptimizedCpuVehicleForceAccess::FinishLateWheels(*car_, lateWheels_);
    }
}

}  // namespace forevervalidator::simulation

void CHmsZoneDynamic::ComputeCorpusForcesOptimizedCpuVehicle(
        CHmsCorpus *corpus,
        float dt,
        forevervalidator::simulation::
                OptimizedCpuVehicleForceContext &context) {
    CHmsDyna *dyna = corpus->Dynamics();
    if (dyna == 0) {
        return;
    }

    CHmsDynaParams *dynaParams = &dyna->Parameters();

    dyna->ValidateDynamicState();

    if (corpus->Item()->GetProperties().kinematicOnly) {
        context.FinishWheels();
        GmVec3 zero = GmVec3::ZeroForComputeCorpusForces();
        dyna->SetForce(zero);
        dyna->SetTorque(zero);
        return;
    }

    GmVec3 accumulatedForce = GmVec3::ZeroForComputeCorpusForces();

    for (CHmsForceField *field : ForceFields()) {
        GmVec3 fieldValue;
        if (field->GetValue(dyna->CurrentState().position, fieldValue)) {
            accumulatedForce.AddScaledForComputeCorpusForces(
                    fieldValue,
                    dynaParams->forceScale * dynaParams->mass);
        }
    }

    GmVec3 linearSpeed;
    dyna->GetLinearSpeed(linearSpeed);
    accumulatedForce.AddScaledForComputeCorpusForces(
            linearSpeed,
            -linearDampingCoef_ * dynaParams->linearDampingScale);
    dyna->SetForce(accumulatedForce);

    if (dyna->DynamicType() ==
        CHmsDyna::EDynamicType_FullAngularDynamics) {
        GmVec3 angularSpeed;
        dyna->GetAngularSpeed(angularSpeed);
        GmVec3 dampingTorque = angularSpeed;
        dampingTorque.ScaleInPlaceForComputeCorpusForces(
                -angularDampingCoef_ * dynaParams->angularDampingScale);
        dyna->SetTorque(dampingTorque);
    }

    if (!context.TryComputeOwnerForces(corpus, dt)) {
        context.FinishWheels();
        corpus->ComputeOwnerForces(dt);
    }
}

#undef FV_E019_ALWAYS_INLINE
#undef FV_E019_HOT_NOINLINE
#undef FV_E019_NOINLINE
