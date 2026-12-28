// Twin FV adapter: the numbers of a car that its tuning, curves and materials say, in CarForceConsts. Its scripts can write them
// during a race (twin_script_car.cuh), so this is code for the processor and the graphics cards.
#ifndef TW_FV_CAR_TUNING_H
#define TW_FV_CAR_TUNING_H

#include <cstdint>
#include <cstring>

#include "car_force_consts.h"
#include "engine/physics/geometry/gm_surface.h"
#if defined(__HIPCC__)
#include "simulation/backends/hip/generated/hip_static_configuration.h"
#else
#include "simulation/backends/cuda/cuda_static_configuration.h"
#endif
#include "tw_collide.h"

namespace tw::fv {

// (the generated ones for HIP: twin_script_car.cuh)
#if defined(__HIPCC__)
using CudaTuningCurve = forevervalidator::simulation::HipTuningCurve;
using CudaTuningCurveId = forevervalidator::simulation::HipTuningCurveId;
using CudaTuningCurveKey = forevervalidator::simulation::HipTuningCurveKey;
using CudaVehicleCollisionShape = forevervalidator::simulation::HipVehicleCollisionShape;
using CudaVehicleTuning = forevervalidator::simulation::HipVehicleTuning;
#else
using forevervalidator::simulation::CudaTuningCurve;
using forevervalidator::simulation::CudaTuningCurveId;
using forevervalidator::simulation::CudaTuningCurveKey;
using forevervalidator::simulation::CudaVehicleCollisionShape;
using forevervalidator::simulation::CudaVehicleTuning;
#endif
using tw::model::CarForceConsts;
using tw::model::CompiledCurve;

// FV func_keys_real.cpp:14-22: key -/+ 1e-5 evaluated in double, rounded to float.
TW_HD inline float KeyLowerBound(float key) { return static_cast<float>(static_cast<double>(key) - static_cast<double>(1.0e-5f)); }
TW_HD inline float KeyUpperBound(float key) { return static_cast<float>(static_cast<double>(key) + static_cast<double>(1.0e-5f)); }
// The next float down of a finite one.
TW_HD inline float FloatBelow(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof bits);
    if ((bits & 0x7fffffffu) == 0u) bits = 0x80000001u;
    else bits = (bits >> 31) == 0u ? bits - 1u : bits + 1u;
    std::memcpy(&value, &bits, sizeof bits);
    return value;
}

// False: more keys than there is room for, or not in order.
TW_HD inline bool TakeCurve(const CudaTuningCurve &d, const CudaTuningCurveKey *allKeys, std::uint32_t allKeyCount,
                            CompiledCurve *out) {
    *out = CompiledCurve{};
    const std::uint32_t n = d.keyCount;
    if (n == 0u) return true;                 // empty curve evaluates to 0
    if (n > static_cast<std::uint32_t>(CompiledCurve::kMaxKeys) || d.firstKey + n > allKeyCount) return false;
    const CudaTuningCurveKey *keys = allKeys + d.firstKey;
    for (std::uint32_t i = 1; i < n; ++i)
        if (!(keys[i - 1].position <= keys[i].position)) return false;
    const bool linear = d.interpolation == 1u;   // ReplayTuningCurveInterpolation: 0 Constant, 1 Linear
    out->thresholds = n;
    out->linear = linear ? 1u : 0u;
    out->thr[0] = FloatBelow(KeyLowerBound(keys[0].position));   // x >= L(k0)  <=>  x > prev(L(k0))
    for (std::uint32_t j = 1; j < n; ++j) out->thr[j] = KeyUpperBound(keys[j].position);
    out->x0[0] = keys[0].position;
    out->y0[0] = keys[0].value;
    out->slope[0] = 0.0f;
    for (std::uint32_t r = 1; r < n; ++r) {
        const auto &a = keys[r - 1];
        const auto &b = keys[r];
        const float span = b.position - a.position;
        out->x0[r] = a.position;
        out->y0[r] = a.value;
        out->slope[r] = (linear && (span >= 1.0e-5f || span <= -1.0e-5f)) ? (b.value - a.value) / span : 0.0f;
    }
    out->x0[n] = keys[n - 1].position;
    out->y0[n] = keys[n - 1].value;
    out->slope[n] = 0.0f;
    return true;
}

// How fast a body turns at most: a tuning's `limit` as the game takes it. 0: no limit.
TW_HD inline float AngularSpeedLimit(float limit) { return limit > 1.0e-5f ? limit : 0.0f; }

// All of CarForceConsts that the tuning's own numbers say.
TW_HD inline void TakeTuning(const CudaVehicleTuning &t, CarForceConsts &k) {
    const auto &gd = t.gearedDrive;
    switch (t.handlingModel) {
    case 5u: k.older = tw::model::kGeared; break;
    case 1u: k.older = tw::model::kOlderLateral; break;
    case 3u: k.older = tw::model::kOlderRadius; break;
    case 4u: k.older = tw::model::kOlderSlip; break;
    default: k.older = tw::model::kOlderSpringsOnly; break;
    }
    k.slowsDownLater = static_cast<std::int32_t>(t.handlingModel) >= 4 ? 1u : 0u;
    k.longitudinalTorque = t.slipResponse.longitudinalTorqueScale;
    k.slipTorqueCap = t.slipResponse.rolloverTorqueCap;
    k.steerMemoryTicks = t.slipResponse.steeringMemoryTicks;
    k.slipSlowDownEnabled = t.slipResponse.slipSlowdownEnabled ? 1u : 0u;
    k.slipSlowDownTicks = t.slipResponse.slipSlowdownTicks;
    const auto &rs = t.radiusSteering;
    k.radius = {rs.steerTorqueSpeedScale, rs.angularDampingLinear, rs.angularDampingQuadratic,
                rs.lateralFrictionLinear, rs.lateralFrictionQuadratic, rs.captureExitSideSpeedMax,
                rs.inputSteerRadiusScale, rs.slippingFrictionScale, rs.capturedAngleRate,
                rs.capturedAngleRadiusScale, rs.steerAngleLimit, rs.steerAngleFromInputScale};
    k.maxAngularSpeed = AngularSpeedLimit(t.contactResponse.pointImpulseAngularSpeedMax);
    const auto &air = t.bodyAirResponse;
    k.fsGrounded = air.groundedSolidFeedback1;
    k.fsAirborne = air.airborneSolidFeedback1;
    k.ldsAirborne = air.airborneSolidFeedback0;
    const auto &su = t.suspension;
    k.restAbsorb = su.wheelRestDamperAbsorb;
    k.springK = su.wheelSpringCoef;
    k.damperC = su.wheelDamperCoef;
    k.followCoef = su.wheelAbsorbFollowCoef;
    k.minAbs = su.damperModulationMinAbsorb;
    k.maxAbs = su.damperModulationMaxAbsorb;
    k.damperModRange = (su.damperModulationMinAbsorb == su.damperModulationMaxAbsorb)
                               ? 0.0f
                               : su.damperModulationMaxAbsorb - su.damperModulationMinAbsorb;

    const auto &cr = t.contactResponse;
    k.wheelImpulseMetal = cr.wheelContactImpulseMetal;
    k.wheelImpulseOther = cr.wheelContactImpulseOther;
    k.bodyImpulseMetal = cr.bodyContactImpulseMetal;
    k.bodyImpulseOther = cr.bodyContactImpulseOther;
    k.tangentLimitMetal = cr.bodyContactTangentLimitMetal;
    k.tangentLimitOther = cr.bodyContactTangentLimitOther;
    k.angularImpulseScale = cr.pointImpulseAngularScale;
    k.angularImpulseYScale = cr.pointImpulseAngularYScale;
    k.growthLimitSq = cr.pointImpulseLinearSpeedGrowthLimitSq;

    k.slewRate = t.steering.slewRate;
    k.assistFullSpeed = t.steering.assistFullSpeed;
    k.slowDownScale = t.steering.slowDownScale;
    k.wheelSpeedBase = t.visual.wheelSpeedBase;
    k.wheelSpeedScale = t.visual.wheelSpeedScale;

    k.slope1Min = air.slopeAdherence1Min;
    k.slope1Max = air.slopeAdherence1Max;
    k.slope2Min = air.slopeAdherence2Min;
    k.slope2Max = air.slopeAdherence2Max;
    k.airTorqueLin = air.airTorqueLinearCoef;
    k.airTorqueQuad = air.airTorqueQuadraticCoef;
    k.airYSwitch = air.airControlYSwitchThreshold;
    k.airMemWindow = air.airControlMemoryTickWindow;

    k.slippingAccelScale = t.slipResponse.slippingAccelScale;
    k.lowSpeedFrictionMagnitude = t.lowSpeedFrictionMagnitude;
    k.lowSpeedLinearDamping = t.lowSpeedLinearDamping;
    k.lateralSlowDownWindow = t.slipResponse.lateralSlowDownTickWindow;

    k.engineSpeedNorm = t.engineSpeedNorm;
    k.reverseSpeedNorm = gd.reverseSpeedNorm;
    k.accelBase = gd.forwardAccelBase;
    k.accelSpeedCoef = gd.forwardAccelSpeedCoef;
    k.capSlipping = gd.forwardAccelCapWhenSlipping;
    k.cap = gd.forwardAccelCap;
    k.capSlippingReverse = gd.forwardAccelCapWhenSlippingReverse;
    k.capReverse = gd.forwardAccelCapReverse;
    k.speedLimitForce = gd.speedLimitForce;
    k.forceZScale = gd.forceZScale;
    k.sideToDriveTorque = gd.sideForceToDriveTorqueScale;
    k.slippingSteerTorqueScale = gd.slippingSteerTorqueScale;
    k.lateralForceScale = gd.lateralForceScale;
    k.slippingSideFrictionScale = gd.slippingSideFrictionScale;
    k.sideFrictionSlipBlend = gd.sideFrictionSlipBlend;
    k.driveSideFrictionSlipBlend = gd.driveSideFrictionSlipBlend;
    k.slipRatioScale = gd.slipRatioScale;
    k.currentForceTorqueMin = gd.currentForceTorqueMin;
    k.currentTorqueXScale = gd.currentTorqueXScale;
    k.currentTorqueZScale = gd.currentTorqueZScale;
    k.perSlippingWheelAccelScale = gd.perSlippingWheelAccelScale;
    k.lowSpeedBSlippingGripScale = gd.lowSpeedBSlippingGripScale;
    k.dirtSideScale = gd.dirtSlideSideForceScale;
    k.dirtGateScale = gd.dirtSlideGateScale;
    k.dirtFwdScale = gd.dirtSlideForwardForceScale;
    k.dirtFwdGateScale = gd.dirtSlideForwardGateScale;
    k.forceDivisor = t.feedback.forceDivisor;
    k.invForceDivisor = 1.0f / t.feedback.forceDivisor;

    const auto &b = gd.burnout;
    auto &kb = k.burnout;
    kb.reverseForceThreshold = b.reverseForceThreshold;
    kb.donutSpeedHigh = b.donutSpeedHigh;
    kb.donutSpeedLow = b.donutSpeedLow;
    kb.lateralCorrectionScale = b.lateralCorrectionScale;
    kb.angleTorqueScale = b.angleTorqueScale;
    kb.angularDampingLinear = b.angularDampingLinear;
    kb.angleReturnQuadratic = b.angleReturnQuadratic;
    kb.tangentAngularDamping = b.tangentAngularDamping;
    kb.radiusCorrectionScale = b.radiusCorrectionScale;
    kb.radiusCorrectionSpeedScale = b.radiusCorrectionSpeedScale;
    kb.radiusMin = b.radiusMin;
    kb.tangentSpeedMax = b.tangentSpeedMax;
    kb.angleLimit = b.angleLimit;
    kb.angleLimitPositive = b.angleLimitPositive;
    kb.angleLimitNegative = b.angleLimitNegative;
    kb.durationTicks = b.durationTicks;
    kb.exitDurationTicks = b.exitDurationTicks;
    kb.driveFadeScale = b.driveFadeScale;
    kb.sideForceFadeScale = b.sideForceFadeScale;
    kb.exitAccelFadeScale = b.exitAccelFadeScale;
    kb.exitBonusAccelScale = b.exitBonusAccelScale;
    kb.durationF = static_cast<float>(b.durationTicks);
    kb.duration2F = static_cast<float>(b.durationTicks * 2u);
    kb.exitDurationF = static_cast<float>(b.exitDurationTicks);
    const auto &in = gd.input;
    auto &ke = k.engine;
    ke.rpmMax = in.engineInputMaximum;
    ke.burnoutHoldRise = in.burnoutHoldInputRise;
    ke.airRise = in.airborneInputRise;
    ke.airFall = in.airborneInputFall;
    ke.groundBrake = in.groundInputBrake;
    ke.groundRise = in.groundInputRise;
    ke.transitionRise = in.transitionInputRise;
    ke.groundFall = in.groundInputFall;
    ke.fwdHigh = in.forwardTransitionSpeedHigh;
    ke.fwdLow = in.forwardTransitionSpeedLow;
    ke.revHigh = in.reverseTransitionSpeedHigh;
    ke.revLow = in.reverseTransitionSpeedLow;
    k.turboScaleA = t.turbo.impulseScaleA;
    k.turboScaleB = t.turbo.impulseScaleB;
    k.turboDurationA = t.turbo.durationA;
    k.turboDurationB = t.turbo.durationB;

    k.buoyancy = t.water.buoyancyForce;
    k.splashHSpeed = t.water.splashHorizontalSpeedThreshold;
    k.splashTotalSpeed = t.water.splashTotalSpeedThreshold;
    k.waterAngLinDamp = t.water.angularLinearDamping;
    k.waterAngSpeedDamp = t.water.angularSpeedDamping;

}

// The curves, after TakeTuning. Returns the number of one that Twin cannot follow (CudaTuningCurveId), or -1.
TW_HD inline int TakeCurves(const CudaVehicleTuning &t, const CudaTuningCurveKey *keys, std::uint32_t keyCount, CarForceConsts &k) {
    struct CurveMap {
        tw::model::CurveId twin;
        CudaTuningCurveId fv;
    };
    constexpr CurveMap curves[] = {
            {tw::model::kCurveMaxSideFriction, CudaTuningCurveId::MaxSideFrictionFromSpeed},
            {tw::model::kCurveSteerDriveTorque, CudaTuningCurveId::SteeringDriveTorqueFromSpeed},
            {tw::model::kCurveSteerSlowDown, CudaTuningCurveId::SteerSlowDownFromSpeed},
            {tw::model::kCurveDamperModulation, CudaTuningCurveId::SuspensionDamperAbsorbModulation},
            {tw::model::kCurveAirZScale, CudaTuningCurveId::AirControlZScale},
            {tw::model::kCurveAccel, CudaTuningCurveId::SlipResponseAccelFromSpeed},
            {tw::model::kCurveSlippingAccel, CudaTuningCurveId::SlipResponseSlippingAccelFromSpeed},
            {tw::model::kCurveRearGearAccel, CudaTuningCurveId::ReverseGearAccelFromSpeed},
            {tw::model::kCurveRollLatRatio, CudaTuningCurveId::BurnoutRolloverLateralFromSpeedRatio},
            {tw::model::kCurveBurnoutRadius, CudaTuningCurveId::BurnoutRadiusFromSpeed},
            {tw::model::kCurveBurnoutLatSpeed, CudaTuningCurveId::BurnoutLateralSpeedFromRadius},
            {tw::model::kCurveDonutRollover, CudaTuningCurveId::DonutRolloverFromSpeed},
            {tw::model::kCurveBurnoutRollover, CudaTuningCurveId::BurnoutRolloverFromSpeed},
            {tw::model::kCurveSplashVertical, CudaTuningCurveId::SplashVerticalImpulse},
            {tw::model::kCurveSplashHorizontal, CudaTuningCurveId::SplashHorizontalImpulse},
            {tw::model::kCurveWaterFriction, CudaTuningCurveId::WaterFrictionFromSpeed},
            {tw::model::kCurveLatSlowDown, CudaTuningCurveId::LateralContactSlowDownFromSpeed},
    };
    const CudaTuningCurve *const source = reinterpret_cast<const CudaTuningCurve *>(&t.curves);
    const auto take = [&](tw::model::CurveId twin, CudaTuningCurveId id) {
        return TakeCurve(source[static_cast<std::uint32_t>(id)], keys, keyCount, &k.curve[twin]);
    };
    for (const CurveMap &c : curves)
        if (!take(c.twin, c.fv)) return static_cast<int>(c.fv);
    if (k.older == tw::model::kGeared) return -1;
    // these getters of the older cars never go from one key to the next gradually (CudaTuning's forceConstant)
    const auto keepSteps = [&k](tw::model::CurveId curve) {
        for (float &slope : k.curve[curve].slope) slope = 0.0f;
        k.curve[curve].linear = 0u;
    };
    if (k.older != tw::model::kOlderSlip) {
        keepSteps(tw::model::kCurveAccel);
        keepSteps(tw::model::kCurveSteerSlowDown);
    }
    if (k.slowsDownLater == 0u) keepSteps(tw::model::kCurveLatSlowDown);
    constexpr CurveMap ofRadius[] = {
            {tw::model::kCurveSteerRadius, CudaTuningCurveId::RadiusSteeringRadiusFromSpeed},
            {tw::model::kCurveSideLimit, CudaTuningCurveId::RadiusSteeringMaxFrictionFromSpeed},
    };
    constexpr CurveMap ofOlder[] = {
            {tw::model::kCurveRolloverLateral, CudaTuningCurveId::RolloverLateralFromSpeed},
            {tw::model::kCurveRolloverLateralAngle, CudaTuningCurveId::RolloverLateralCoefficientFromAngle},
    };
    if (k.older == tw::model::kOlderRadius) {
        for (const CurveMap &c : ofRadius)
            if (!take(c.twin, c.fv)) return static_cast<int>(c.fv);
    }
    for (const CurveMap &c : ofOlder)
        if (!take(c.twin, c.fv)) return static_cast<int>(c.fv);
    return -1;
}

TW_HD inline void TakeMaterial(const VehicleMaterialDefinition &m, bool texture, tw::model::CarMaterial &o) {
    o.blend[0] = m.blendableValues.x;
    o.blend[1] = m.blendableValues.y;
    o.blend[2] = m.blendableValues.z;
    o.blend[3] = m.blendableValues.w;
    o.fakePeriodX = m.fakeContactPeriodX;
    o.fakePeriodZ = m.fakeContactPeriodZ;
    o.fakeSpeedScale = m.fakeContactSpeedScale;
    o.fakeDepthMax = m.fakeContactDepthMax;
    o.usesFakeTexture = m.usesFakeContactTexture && texture ? 1u : 0u;
}

TW_HD inline void TakeIso(const GmIso4 &a, tw::collide::Iso *o) {
    const GmVec3 *const cols[3] = {&a.rotation.basisX, &a.rotation.basisY, &a.rotation.basisZ};
    for (int c = 0; c < 3; ++c) {
        o->r[3 * c] = cols[c]->x;
        o->r[3 * c + 1] = cols[c]->y;
        o->r[3 * c + 2] = cols[c]->z;
    }
    o->t[0] = a.translation.x;
    o->t[1] = a.translation.y;
    o->t[2] = a.translation.z;
}

// The car's collision shapes; `wheels`: 4 wheels, whose restSurfacePose counts. Returns what is wrong with them, or null.
template <class Wheel>
TW_HD inline const char *TakeShapes(const CudaVehicleCollisionShape *shapes, std::uint32_t count, const Wheel *wheels, tw::collide::CarShapes &k) {
    k.magic = tw::collide::CarShapes::kMagic;
    k.count = 8u;
    for (float &radius : k.sphere) radius = 0.0f;
    k.hanging = 0u;
    if (count == 0u || count > 8u) return "car collision model is not 1 to 8 shapes";
    std::uint32_t seen = 0u;
    for (std::uint32_t i = 0u; i < count; ++i) {
        const CudaVehicleCollisionShape &sh = shapes[i];
        if (sh.traversalOrder >= count || (seen >> sh.traversalOrder & 1u) != 0u) return "collision shapes: bad traversal order";
        const bool sphere = sh.surfaceType == static_cast<std::uint32_t>(GmSurf::EGmSurfType::Sphere);
        if (!sphere && sh.surfaceType != static_cast<std::uint32_t>(GmSurf::EGmSurfType::Ellipsoid))
            return "collision shape is neither an ellipsoid nor a sphere";
        seen |= 1u << sh.traversalOrder;
        tw::collide::CarShape &o = k.shape[sh.traversalOrder];
        TakeIso(sh.bodyPose, &o.bodyPose);
        // The game's cars hang shapes on one that stands on the car itself, not turned. (Any other way would only round once.)
        if (sh.parentShapeIndex < count && shapes[sh.parentShapeIndex].parentShapeIndex == UINT32_MAX) {
            tw::collide::Iso on, own;
            TakeIso(shapes[sh.parentShapeIndex].bodyPose, &on);
            TakeIso(sh.localPose, &own);
            bool turned = shapes[sh.parentShapeIndex].wheelIndex != UINT32_MAX;
            for (int j = 0; j < 9; ++j) turned |= on.r[j] != (j % 4 == 0 ? 1.0f : 0.0f);
            for (int a = 0; a < 3 && !turned; ++a) {
                k.hanging |= 1u << sh.traversalOrder;
                k.parent[sh.traversalOrder][a] = on.t[a];
                k.onParent[sh.traversalOrder][a] = own.t[a];
            }
        }
        o.radii[0] = sh.localBounds.halfExtents.x;
        o.radii[1] = sh.localBounds.halfExtents.y;
        o.radii[2] = sh.localBounds.halfExtents.z;
        if (sphere) k.sphere[sh.traversalOrder] = o.radii[0] = o.radii[2] = o.radii[1];
        if (sh.wheelIndex == UINT32_MAX) {
            o.wheel = -1;
        } else {
            if (sh.wheelIndex > 3u || sh.parentShapeIndex != UINT32_MAX) return "wheel shape with a parent or bad wheel index";
            o.wheel = static_cast<std::int32_t>(sh.wheelIndex);
        }
    }
    // The stages take 8. The others are a body shape of a millimetre in the middle of a real one, which nothing reaches.
    std::uint32_t body = 0u;
    while (body < count && k.shape[body].wheel >= 0) ++body;
    if (count < 8u && body == count) return "car collision model has no body";
    for (std::uint32_t i = count; i < 8u; ++i) {
        k.shape[i] = k.shape[body];
        k.hanging |= (k.hanging >> body & 1u) << i;
        for (int a = 0; a < 3; ++a) {
            k.parent[i][a] = k.parent[body][a];
            k.onParent[i][a] = k.onParent[body][a];
        }
        k.shape[i].radii[0] = k.shape[i].radii[1] = k.shape[i].radii[2] = 1.0e-3f;
    }
    for (int w = 0; w < 4; ++w) TakeIso(wheels[w].restSurfacePose, &k.wheelRest[w]);
    return nullptr;
}

}  // namespace tw::fv

#endif
