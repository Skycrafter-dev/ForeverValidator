// Generated from src/simulation/backends/cuda/core/move.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// The forces on a car and the step that its body then makes (physics::ForcePass<true, GearedDriveWater, false> and dynamics::PreCollision),
// written for the search core: the same operations in the same order, but what a car reads is loaded once, stays in registers and is stored
// once, the curves are looked up with one search for all that go by the speed, and what hardly ever happens (a burnout, water, special
// contacts, a car that is held) takes the general functions out of line.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>
#include "simulation/backends/hip/generated/hip_physics_step.cuh"
#include "simulation/backends/hip/generated/core/respond.cuh"
#include "simulation/backends/hip/generated/core/quick.cuh"
#include "simulation/backends/hip/generated/core/unkept.h"
#ifndef MOVE_UNROLL
#define MOVE_UNROLL 4
#endif
namespace nearlist {
constexpr int MoveUnroll = MOVE_UNROLL;
namespace cveh = forevervalidator::simulation::hip::vehicle;
namespace cfor = forevervalidator::simulation::hip::vehicle::force_detail;
namespace cdyn = forevervalidator::simulation::hip::dynamics;

// What of the car's configuration is worth another form: made by the host, the same for all cars of a search, in constant memory.
struct Stretch { float position, span, inverse, value, next; };   // span and inverse 0: the value all along
struct SpeedRow { Stretch grip, steer, slipping, gear[2], slowDown; };
struct SmallCurve { float bounds[6], unused[2]; Stretch at[7]; };
struct LongCurve { float bounds[15], unused; Stretch at[16]; };   // (other cars' than Stadium's: the wide core)
// Four numbers that are used together: one load from the constant memory (this card's arithmetic takes none from there itself).
struct alignas(16) Four { float x, y, z, w; };
__device__ __forceinline__ Four All(const Four &f) {
#if defined(__HIP_ARCH__)
    const float4 v = *reinterpret_cast<const float4 *>(&f); return {v.x, v.y, v.z, v.w};
#else
    return f;
#endif
}
struct Drive {
    // (of the configuration, where the hot way reads them:)
    Four springs;                       // rest, how fast it follows, spring, damper
    Four middle;                        // the center of mass, halfSide
    Four damping;                       // damperModulationMinAbsorb, damperSign, damperRange, inverseDamper
    Four sideways;                      // currentTorqueXScale, currentTorqueZScale, sideRest, sideFrictionSlipBlend
    Four atWheel[4];                    // forceApplicationPoint, the height of its rest
    Four turning;                       // halfSpan, driveSideRest, driveSideFrictionSlipBlend, sideForceToDriveTorqueScale
    Four steers;                        // slewRate, assistFullSpeed, slowDownScale, slippingSteerTorqueScale
    Four slipping;                      // slipRatioScale, inverseSlip, slippingAccelScale, reverseBelow
    Four pulls;                         // forwardAccelBase, forwardAccelSpeedCoef, engineSpeedNorm, speedLimitForce
    Four caps;                          // the brakes' most: ahead, ahead and slipping, in reverse, in reverse and slipping
    Four ends;                          // reverseSpeedNorm, forceZScale, groundedSolidFeedback1, inverseGrounded
    Four body;                          // the inertia's diagonal, inverseMass
    Four feedback;                      // forceDivisor, currentForceTorqueMin, inverseFeedback, mostTurn squared
    Four airs;                          // airborneSolidFeedback1, airborneSolidFeedback0, turnDamping, cap squared (infinite: a cap that counts for nothing)
    float zoneLinear, zoneAngular;      // less the zone's two dampings
    float steep;                        // the slope's tangent squared that is flat for certain is above this (a NaN: never)
    float unusedToo;
    alignas(16) ReplayVehicleEngineInputTuning rates;
    float speedBounds[31]; float unused;
    SpeedRow speeds[32];
    SmallCurve damper, rollover, sideSlow, burnout;
    float ratio[8], up[8], down[8];
    float blend[32][4];                 // by the number of the ground's material
    std::uint32_t fake, missing;        // (one bit a material)
    GmVec3 gravity, center; GmMat3 inertia;
    float halfSide, sideRest, driveSideRest;   // (-lateralForceScale / 2, and 1 less the two blends)
    float inverseMass, mass, inverseFeedback, airZScale, cap, mostTurn, halfSpan, reverseBelow, damperRange, damperSign, inverseDamper, inverseSlip, inverseGrounded;
    GmBoxAligned waterBox; float waterHeight, waterNear;
    float waterFrom[2], waterPerCell[2], waterAbove; std::uint32_t waterCells[2], waterAt, waterOutside, waterPlain;   // (plain 0: InWater asks the general way)
    struct Fake { float period[2], speed, most; } fakes[8]; float fakeMass[4]; Answer answer;   // (a row for each material with a bit in 'fake')
    std::uint64_t fakeAt;               // the texture's address (CoreConfiguration)
    float turnDamping; std::uint32_t settled;   // (settled: RefreshBodyParameters changes nothing but the two scales)
    std::uint32_t covered;              // 0: such a car is not driven here
    LongCurve longSide, longAir;        // (sideSlow and airZScale where those are too short: AnyShapes::curves 8 and 16)
    Four older;                         // for covered 2 (LateralCar): what the engine's speed is divided by, its inverse, longitudinalTorqueScale
};
constexpr std::uint32_t LateralCar = 2u;   // ('covered' of a car with the older, lateral handling: MoveOlderCar. Of its curves 'slipping' is how it leans by its speed, 'damper' by the wheel's angle)

// (older: as the lateral handling asks them: a curve without keys is a zero, and some are looked up in steps)
inline bool MakeStretch(const HipPackedStaticConfigurationHeader &h, HipTuningCurveId id, std::vector<float> &bounds, std::vector<Stretch> &at, bool older = false, bool inSteps = false) {
    const auto &c = h.tuning.curves[static_cast<std::size_t>(id)];
    const auto *k = reinterpret_cast<const HipTuningCurveKey *>(reinterpret_cast<const char *>(&h) + h.curveKeys.offset) + c.firstKey;
    const std::uint32_t n = c.keyCount;
    bounds.clear(); at.clear();
    if (older && n == 0u) { at.push_back({0.0f, 0.0f, 0.0f, 0.0f, 0.0f}); return true; }
    if (n == 0u || n > 16u) return false;
    for (std::uint32_t i = 0u; i < n; ++i) if (!(std::fabs(k[i].position) < 1.0e15f) || (k[i].position != 0.0f && std::fabs(k[i].position) < 1.0e-6f) || !(std::fabs(k[i].value) < 1.0e15f) || (k[i].value == 0.0f && std::signbit(k[i].value))) return false;
    at.push_back({0.0f, 0.0f, 0.0f, k[0].value, 0.0f});
    if (n == 1u) return true;
    if ((c.reserved & HipTuningCurvePositionsNondecreasing) == 0u) return false;
    const bool steps = inSteps || c.interpolation == static_cast<std::uint32_t>(ReplayTuningCurveInterpolation::Constant);
    bounds.push_back(std::nextafterf(k[0].position - 1.0e-5f, -INFINITY));   // (>= the limit)
    for (std::uint32_t i = 1u; i < n; ++i) {
        const float span = k[i].position - k[i - 1u].position;
        if (!(span >= 1.0e-5f)) return false;
        at.push_back({steps ? 0.0f : k[i - 1u].position, steps ? 0.0f : span, steps ? 0.0f : 1.0f / span, k[i - 1u].value, steps ? 0.0f : k[i].value});
        bounds.push_back(k[i].position + 1.0e-5f);
    }
    at.push_back({0.0f, 0.0f, 0.0f, k[n - 1u].value, 0.0f});
    for (std::size_t i = 1u; i < bounds.size(); ++i) if (!(bounds[i - 1u] <= bounds[i])) return false;
    return true;
}
inline bool MakeSmall(const HipPackedStaticConfigurationHeader &h, HipTuningCurveId id, SmallCurve &to, std::size_t most = 6u, bool older = false, bool inSteps = false) {
    std::vector<float> bounds; std::vector<Stretch> at;
    if (!MakeStretch(h, id, bounds, at, older, inSteps) || bounds.size() > most) return false;
    for (std::size_t i = 0u; i < 6u; ++i) to.bounds[i] = i < bounds.size() ? bounds[i] : INFINITY;
    for (std::size_t i = 0u; i < 7u; ++i) to.at[i] = i < at.size() ? at[i] : at.back();
    return true;
}
inline bool MakeLong(const HipPackedStaticConfigurationHeader &h, HipTuningCurveId id, LongCurve &to, bool older = false, bool inSteps = false) {
    std::vector<float> bounds; std::vector<Stretch> at;
    if (!MakeStretch(h, id, bounds, at, older, inSteps) || bounds.size() > 15u) return false;
    for (std::size_t i = 0u; i < 15u; ++i) to.bounds[i] = i < bounds.size() ? bounds[i] : INFINITY;
    for (std::size_t i = 0u; i < 16u; ++i) to.at[i] = i < at.size() ? at[i] : at.back();
    return true;
}
inline bool MakeDriveInto(const HipPackedStaticConfigurationHeader &h, const HipCandidatePhysicsState &start, Drive &d, AnyShapes *any) {
    const auto *base = reinterpret_cast<const char *>(&h);
    const auto &t = h.tuning; const auto &g = t.gearedDrive; const auto &p = start.body.parameters; const auto &v = start.vehicle;
    const bool older = t.handlingModel == static_cast<std::uint32_t>(CSceneVehicleCarHandlingModel_Lateral);
    if (t.wheelForceMode != static_cast<std::uint32_t>(CSceneVehicleCarWheelForceMode_FollowAbsorbWithImpulse) || (!older && t.handlingModel != static_cast<std::uint32_t>(CSceneVehicleCarHandlingModel_GearedDrive))) return false;
    if (older && (any == nullptr || !(g.lateralForceScale > 0.0f) || !(std::fabs(t.slipResponse.longitudinalTorqueScale) < 1.0e9f))) return false;
    if (h.forceFields.count != 1u || v.wheels.count != 4u) return false;
    const auto &field = *reinterpret_cast<const HipForceField *>(base + h.forceFields.offset);
    if (field.type != HipForceFieldType::Uniform || start.body.dynamicType != static_cast<std::uint32_t>(CHmsDyna::EDynamicType_FullAngularDynamics) || !start.body.maxAngularSpeed.present) return false;
    if (!(g.lateralForceScale >= 0.0f) || !(t.feedback.forceDivisor > 0.0f) || !(t.steering.slewRate > 0.0f) || !(t.visual.wheelSpeedBase >= 1.0e-5f) || !(t.visual.wheelSpeedScale >= 0.0f)) return false;
    if (!(v.water.boxLocal.halfExtents.x >= 0.0f) || !(p.mass > 0.0f) || (!older && !(t.suspension.damperModulationMinAbsorb != t.suspension.damperModulationMaxAbsorb))) return false;
    // (what the core does not keep up: see Unkept)
    const auto &body = start.body; const auto &c = body.current.linearCorrectionSpeed;
    if (c.x != 0.0f || c.y != 0.0f || c.z != 0.0f || std::memcmp(&p.linearDampingScale, &body.physicalParameters.linearFluidFriction, 4u) != 0 || std::memcmp(&p.forceScale, &body.physicalParameters.vehicleContactFeedbackScale, 4u) != 0) return false;
    d.settled = std::memcmp(&p.mass, &body.physicalParameters.mass, 4u) == 0 && std::memcmp(&p.bodyInertiaLike, &body.physicalParameters.impulseInertia, sizeof p.bodyInertiaLike) == 0 && std::memcmp(&p.localCenterOfMass, &body.physicalParameters.localCenterOfMass, 12u) == 0 &&
                std::memcmp(&p.maxStepDistance, &body.physicalParameters.physicalResponseCoefB, 4u) == 0;
    d.turnDamping = body.physicalParameters.physicalResponseCoefA;
    d.gravity = field.vector; d.center = p.localCenterOfMass; d.inertia = p.bodyInertiaLike; d.mass = p.mass; d.inverseMass = 1.0f / p.mass; d.inverseFeedback = 1.0f / t.feedback.forceDivisor;
    d.cap = v.linearSpeedCap; d.mostTurn = start.body.maxAngularSpeed.value; d.halfSpan = v.gearedDrive.wheelLongitudinalSpan * 0.5f; d.reverseBelow = v.reverseGearSpeedThreshold;
    const float range = t.suspension.damperModulationMaxAbsorb - t.suspension.damperModulationMinAbsorb;
    d.damperRange = std::fabs(range); d.damperSign = range < 0.0f ? -1.0f : 1.0f; d.inverseDamper = 1.0f / d.damperRange; d.inverseSlip = 1.0f / g.slipRatioScale; d.inverseGrounded = 1.0f / t.bodyAirResponse.groundedSolidFeedback1;
    // (what the short division and root ask for: the list of their uses is in quick.cuh)
    const auto usual = [](float by) { return by > 1.0e-9f && by < 1.0e9f; };
    const auto sizable = [](float x) { return x == 0.0f || (std::fabs(x) > 1.0e-6f && std::fabs(x) < 1.0e6f); };
    d.halfSide = -g.lateralForceScale * 0.5f; d.sideRest = 1.0f - g.sideFrictionSlipBlend; d.driveSideRest = 1.0f - g.driveSideFrictionSlipBlend;
    d.answer = MakeAnswer(&h, start);
    d.older = {t.engineSpeedNorm * cveh::detail::LegacyEngineSpeedNormScale, 1.0f / (t.engineSpeedNorm * cveh::detail::LegacyEngineSpeedNormScale), t.slipResponse.longitudinalTorqueScale, 0.0f};
    if (older && !usual(d.older.x)) return false;
    if ((!older && !sizable(t.suspension.damperModulationMinAbsorb)) || !usual(d.answer.turnMost) || !sizable(d.answer.ofWheel[0] + 1.0f) || !(std::fabs(g.forceZScale) < 1.0e9f) || !(std::fabs(g.lateralForceScale) < 1.0e9f)) return false;
    if ((!older && (!usual(d.damperRange) || !usual(g.slipRatioScale))) || !usual(t.bodyAirResponse.groundedSolidFeedback1) || !usual(t.visual.wheelSpeedBase) || !usual(p.mass) || !(d.cap < 1.0e9f) ||
        !(t.visual.wheelSpeedScale < 1.0e9f) || !usual(t.suspension.wheelRestDamperAbsorb) || !usual(t.suspension.wheelAbsorbFollowCoef) || !(older || g.currentForceTorqueMin == 0.0f || usual(g.currentForceTorqueMin)) || !(d.mostTurn > 1.0e-5f && d.mostTurn < 1.0e9f)) return false;
    d.waterBox = v.water.boxLocal; d.waterHeight = h.water.present ? h.water.surfaceHeight : -INFINITY;
    { const auto &m = d.inertia; const float rest[6] = {m.basisX.y, m.basisX.z, m.basisY.x, m.basisY.z, m.basisZ.x, m.basisZ.y}; static const float none[6] = {}; if (std::memcmp(rest, none, sizeof none) != 0) return false; }   // (SetDiagonal made it)
    if (!(d.cap > 0.0f)) return false;
    const auto *wheels = reinterpret_cast<const VehicleWheelDefinition *>(&h.wheels.wheels);
    for (std::uint32_t i = 0u; i < 4u; ++i) if ((wheels[i].axle == VehicleWheelAxle::Front) != (i < 2u) || !wheels[i].killsLateralSpeedOnContact) return false;
    // the curves by speed: one list of bounds for all
    const HipTuningCurveId ids[6] = {HipTuningCurveId::MaxSideFrictionFromSpeed, HipTuningCurveId::SteeringDriveTorqueFromSpeed, older ? HipTuningCurveId::RolloverLateralFromSpeed : HipTuningCurveId::SlipResponseSlippingAccelFromSpeed,
                                      HipTuningCurveId::SlipResponseAccelFromSpeed, older ? HipTuningCurveId::SlipResponseAccelFromSpeed : HipTuningCurveId::ReverseGearAccelFromSpeed, HipTuningCurveId::SteerSlowDownFromSpeed};
    std::vector<float> bounds[6], all; std::vector<Stretch> at[6];
    for (std::uint32_t c = 0u; c < 6u; ++c) { if (!MakeStretch(h, ids[c], bounds[c], at[c], older, older && c >= 3u)) return false; all.insert(all.end(), bounds[c].begin(), bounds[c].end()); }
    std::sort(all.begin(), all.end()); all.erase(std::unique(all.begin(), all.end()), all.end());
    if (all.size() > 31u) return false;
    for (std::size_t i = 0u; i < 31u; ++i) d.speedBounds[i] = i < all.size() ? all[i] : INFINITY;
    for (std::size_t r = 0u; r < 32u; ++r) {
        Stretch s[6];
        for (std::uint32_t c = 0u; c < 6u; ++c) {
            std::size_t below = 0u;
            for (const float b : bounds[c]) below += std::lower_bound(all.begin(), all.end(), b) - all.begin() < static_cast<std::ptrdiff_t>(r) ? 1u : 0u;
            s[c] = at[c][below];
        }
        if (s[5].span != 0.0f && any == nullptr) return false;   // (the Stadium car's has steps)
        d.speeds[r] = {s[0], s[1], s[2], {s[3], s[4]}, s[5]};
    }
    if (older) {
        if (!MakeSmall(h, HipTuningCurveId::RolloverLateralCoefficientFromAngle, d.damper, 6u, true) || !MakeLong(h, HipTuningCurveId::LateralContactSlowDownFromSpeed, d.longSide, true, true)) return false;
    } else if (!MakeSmall(h, HipTuningCurveId::SuspensionDamperAbsorbModulation, d.damper, 4u) || !MakeSmall(h, HipTuningCurveId::BurnoutRolloverLateralFromSpeedRatio, d.rollover, 5u) || !MakeSmall(h, HipTuningCurveId::BurnoutRolloverFromSpeed, d.burnout)) return false;
    if (!older && !MakeSmall(h, HipTuningCurveId::LateralContactSlowDownFromSpeed, d.sideSlow)) { if (any == nullptr) return false; any->curves |= MakeLong(h, HipTuningCurveId::LateralContactSlowDownFromSpeed, d.longSide) ? 8u : 2u; }
    SmallCurve air;
    if (MakeSmall(h, HipTuningCurveId::AirControlZScale, air) && !std::isfinite(air.bounds[0])) d.airZScale = air.at[0].value;
    else if (any == nullptr) return false;
    else any->curves |= MakeLong(h, HipTuningCurveId::AirControlZScale, d.longAir) ? 16u : 4u;
    const auto *values = reinterpret_cast<const float *>(base + h.transmissionValues.offset);
    const auto fill = [&](HipTransmissionArrayId id, float *to) { const auto &a = g.transmissionArrays[static_cast<std::size_t>(id)]; for (std::uint32_t i = 0u; i < 8u; ++i) to[i] = i < a.valueCount ? values[a.firstValue + i] : 0.0f; };
    fill(HipTransmissionArrayId::GearSpeedRatio, d.ratio); fill(HipTransmissionArrayId::UpshiftThreshold, d.up); fill(HipTransmissionArrayId::DownshiftThreshold, d.down);
    float bias[8]; fill(HipTransmissionArrayId::TargetInputBias, bias);
    if (!std::isfinite(bias[0]) || !std::isfinite(bias[1]) || !(d.ratio[0] >= 0.0f) || !(d.ratio[1] >= 0.0f)) return false;
    const auto *remap = reinterpret_cast<const std::uint32_t *>(base + h.materialIndexByNaturalId.offset);
    const auto *materials = reinterpret_cast<const VehicleMaterialDefinition *>(base + h.materials.offset);
    d.fake = 0u; d.missing = 0u;
    std::uint32_t fakes = 0u;
    for (std::uint32_t i = 0u; i < 32u; ++i) {
        if (i >= h.materialIndexByNaturalId.count || remap[i] >= h.materials.count) { d.missing |= 1u << i; continue; }
        const auto &m = materials[remap[i]];
        d.blend[i][0] = m.blendableValues.x; d.blend[i][1] = m.blendableValues.y; d.blend[i][2] = m.blendableValues.z; d.blend[i][3] = m.blendableValues.w;
        if (m.usesFakeContactTexture && h.fakeContactTextureRgb.count != 0u) {
            if (fakes == 8u || i == static_cast<std::uint32_t>(EPlugSurfaceMaterialId_Metal)) return false;
            d.fake |= 1u << i; if (!sizable(m.fakeContactSpeedScale) || !sizable(m.fakeContactDepthMax)) return false;
            d.fakes[fakes++] = {{m.fakeContactPeriodX, m.fakeContactPeriodZ}, m.fakeContactSpeedScale, m.fakeContactDepthMax};
        }
    }
    if ((d.missing & 1u) != 0u) return false;
    for (int i = 0; i < 4; ++i) { const GmVec3 &at = start.vehicle.wheels.values[i].currentPose.translation, &rest = h.wheels.wheels[i].restSurfacePose.translation; if (at.x != rest.x || at.z != rest.z) return false; }   // (RespondTogether)
    d.fakeAt = h.fakeContactTextureRgb.offset;
    for (std::uint32_t i = 0u; i < 4u; ++i) {   // (what of the car the ground's knock at a wheel moves: along the wheel's own up)
        const GmVec3 &at = wheels[i].restSurfacePose.translation, lever = {at.x - d.center.x, at.y - d.center.y, at.z - d.center.z};
        const GmMat3 &m = d.inertia; const GmVec3 a = {0.0f * lever.y - lever.z, 0.0f * lever.z - lever.x * 0.0f, lever.x - 0.0f * lever.y};
        const GmVec3 unit = {(m.basisX.x * a.x + m.basisY.x * a.y) + m.basisZ.x * a.z, (m.basisX.y * a.x + m.basisY.y * a.y) + m.basisZ.y * a.z, (m.basisX.z * a.x + m.basisY.z * a.y) + m.basisZ.z * a.z};
        d.fakeMass[i] = d.inverseMass + (lever.x * unit.z - lever.z * unit.x);
        if (!(d.fakeMass[i] > cresp::ScalarEpsilon && d.fakeMass[i] < 1.0e9f)) return false;
    }
    if (h.water.present) {
        const auto &w = h.water; const bool planes = h.waterPlaneIndices.count != 0u || h.waterPlanes.count != 0u || w.outsidePlaneIndex != 0u;
        const auto &cells = planes ? h.waterPlaneIndices : h.waterOccupancy; int power;
        const auto halves = [&](float size) { return size >= 1.0f && size <= 65536.0f && std::frexp(size, &power) == 0.5f; };
        d.waterFrom[0] = w.origin.x; d.waterFrom[1] = w.origin.y; d.waterPerCell[0] = 1.0f / w.cellSize.x; d.waterPerCell[1] = 1.0f / w.cellSize.y; d.waterAbove = w.secondaryCullHeight;
        d.waterCells[0] = w.dimensions.x; d.waterCells[1] = w.dimensions.y; d.waterAt = static_cast<std::uint32_t>(cells.offset); d.waterOutside = planes ? w.outsidePlaneIndex : w.outsideOccupancy;
        d.waterPlain = halves(w.cellSize.x) && halves(w.cellSize.y) && w.dimensions.x < 65536u && w.dimensions.y < 65536u;
        bool any = d.waterOutside == 1u;
        const std::uint64_t all = static_cast<std::uint64_t>(w.dimensions.x) * w.dimensions.y;
        if (all > cells.count) d.waterPlain = 0u; else for (std::uint64_t i = 0u; i < all && !any; ++i) any = reinterpret_cast<const std::uint8_t *>(base + cells.offset)[i] == 1u;
        if (!any && d.waterPlain != 0u) d.waterHeight = -INFINITY;   // (none on this map)
    }
    {   // (a car whose place is above this is out of the water however it stands)
        const GmVec3 &c = d.waterBox.center, &e = d.waterBox.halfExtents;
        if (older) d.waterHeight = -INFINITY;   // (water does nothing to such a car)
        d.waterNear = d.waterHeight + (std::fabs(c.x) + std::fabs(c.y) + std::fabs(c.z) + std::fabs(e.x) + std::fabs(e.y) + std::fabs(e.z)) * 1.001f + 2.0f;
    }
    {
        const auto &u = t.suspension; const auto &a = t.bodyAirResponse; const auto &m = d.inertia;
        d.springs = {u.wheelRestDamperAbsorb, u.wheelAbsorbFollowCoef, u.wheelSpringCoef, u.wheelDamperCoef}; d.middle = {d.center.x, d.center.y, d.center.z, d.halfSide};
        d.damping = {u.damperModulationMinAbsorb, d.damperSign, d.damperRange, d.inverseDamper}; d.sideways = {g.currentTorqueXScale, g.currentTorqueZScale, d.sideRest, g.sideFrictionSlipBlend};
        for (int i = 0; i < 4; ++i) { const GmVec3 &at = h.wheels.wheels[i].forceApplicationPoint; d.atWheel[i] = {at.x, at.y, at.z, h.wheels.wheels[i].restSurfacePose.translation.y}; }
        d.turning = {d.halfSpan, d.driveSideRest, g.driveSideFrictionSlipBlend, g.sideForceToDriveTorqueScale}; d.steers = {t.steering.slewRate, t.steering.assistFullSpeed, t.steering.slowDownScale, g.slippingSteerTorqueScale};
        d.slipping = {g.slipRatioScale, d.inverseSlip, t.slipResponse.slippingAccelScale, d.reverseBelow}; d.pulls = {g.forwardAccelBase, g.forwardAccelSpeedCoef, t.engineSpeedNorm, g.speedLimitForce};
        d.caps = {g.forwardAccelCap, g.forwardAccelCapWhenSlipping, g.forwardAccelCapReverse, g.forwardAccelCapWhenSlippingReverse}; d.ends = {g.reverseSpeedNorm, g.forceZScale, a.groundedSolidFeedback1, d.inverseGrounded};
        d.body = {m.basisX.x, m.basisY.y, m.basisZ.z, d.inverseMass}; d.feedback = {t.feedback.forceDivisor, g.currentForceTorqueMin, d.inverseFeedback, d.mostTurn * d.mostTurn};
        d.airs = {a.airborneSolidFeedback1, a.airborneSolidFeedback0, d.turnDamping, d.cap * d.cap > 1.0e-10f ? d.cap * d.cap : INFINITY};
        d.zoneLinear = -h.zoneLinearDampingCoefficient; d.zoneAngular = -h.zoneAngularDampingCoefficient; d.unusedToo = 0.0f; d.rates = g.input;
        const float highest = std::fmax(a.slopeAdherence1Max, a.slopeAdherence2Max);
        d.steep = a.slopeAdherence1Min <= a.slopeAdherence1Max && a.slopeAdherence2Min <= a.slopeAdherence2Max && a.slopeAdherence1Max > 0.01f && a.slopeAdherence2Max > 0.01f ? highest * highest * 1.00001f : NAN;
    }
    d.covered = older ? LateralCar : 1u;
    return true;
}
inline Drive MakeDrive(const void *configuration, const HipCandidatePhysicsState &start, AnyShapes *any = nullptr) {
    static Drive none; Drive d = none;
    if (!MakeDriveInto(*static_cast<const HipPackedStaticConfigurationHeader *>(configuration), start, d, any)) d.covered = 0u;
    return d;
}
// With race clips: for each set of the car's numbers one with each of the bodies that a car may have with it (clips may change the
// one and leave the other): 'bodies' in a row.
inline std::vector<Drive> MakeClipDrives(const void *configuration, const HipCandidatePhysicsState &start, AnyShapes *any, std::uint32_t &bodies) {
    const auto *first = static_cast<const HipPackedStaticConfigurationHeader *>(configuration);
    const std::uint32_t setups = std::max(first->raceClips.setupCount, 1u);
    std::vector<HipCandidatePhysicsState> cars{start};
    for (std::uint32_t setup = 0u; setup < first->raceClips.setupCount && setups * (cars.size() + 1u) <= 256u; ++setup) {   // (race_clips::detail::CopyBody, UpdateBody)
        const auto &h = first[setup];
        HipCandidatePhysicsState its = start;
        its.body.parameters.mass = h.dynaParameters.mass; its.body.parameters.bodyInertiaLike = h.dynaParameters.inverseBodyInertia;
        its.body.parameters.localCenterOfMass = h.dynaParameters.localCenterOfMass; its.vehicle.gearedDrive.wheelLongitudinalSpan = h.wheelLongitudinalSpan;
        its.body.physicalParameters.physicalResponseCoefA = h.dynaParameters.angularDampingScale;   // (RefreshPhysicalParameters)
        const auto same = [&](const HipCandidatePhysicsState &c) {
            const auto &p = c.body.parameters, &q = its.body.parameters;
            return std::memcmp(&p.mass, &q.mass, 4u) == 0 && std::memcmp(&p.bodyInertiaLike, &q.bodyInertiaLike, sizeof(GmMat3)) == 0 && std::memcmp(&p.localCenterOfMass, &q.localCenterOfMass, sizeof(GmVec3)) == 0 &&
                   std::memcmp(&c.vehicle.gearedDrive.wheelLongitudinalSpan, &its.vehicle.gearedDrive.wheelLongitudinalSpan, 4u) == 0 &&
                   std::memcmp(&c.body.physicalParameters.physicalResponseCoefA, &its.body.physicalParameters.physicalResponseCoefA, 4u) == 0;
        };
        if (std::none_of(cars.begin(), cars.end(), same)) cars.push_back(its);
    }
    bodies = static_cast<std::uint32_t>(cars.size());
    std::vector<Drive> all;
    for (std::uint32_t setup = 0u; setup < setups; ++setup) for (HipCandidatePhysicsState its : cars) {
        if (first->raceClips.setupCount != 0u) its.vehicle.linearSpeedCap = first[setup].linearSpeedCap;   // (InstallSetup)
        all.push_back(MakeDrive(first + setup, its, any));
        if (first[setup].car != first[start.raceClips.setup].car) all.back().covered = 0u;   // (another car's box in the water, its gears ..)
    }
    return all;
}

__device__ __forceinline__ float On(const Stretch &s, float input) {
    const float blend = quick::DivideBy(input - s.position, s.span, s.inverse);
    return (1.0f - blend) * s.value + blend * s.next;
}
template <std::uint32_t Bounds>
__device__ __forceinline__ float On(const SmallCurve &curve, float input) {
    std::uint32_t at = 0u;   // (how many bounds it is above: they never fall, so the last such one says it; in bytes)
#pragma unroll
    for (std::uint32_t i = 0u; i < Bounds; ++i) at = input > curve.bounds[i] ? (i + 1u) * static_cast<std::uint32_t>(sizeof(Stretch)) : at;
    return On(*reinterpret_cast<const Stretch *>(reinterpret_cast<const char *>(curve.at) + at), input);
}

__device__ __forceinline__ float On(const LongCurve &curve, float input) {
    std::uint32_t at = 0u;
#pragma unroll
    for (std::uint32_t step = 8u; step != 0u; step >>= 1u) at += input > curve.bounds[at + step - 1u] ? step : 0u;
    return On(curve.at[at], input);
}

// A curve too long for these (the wide core).
template <typename = void>
__device__ __noinline__ float AnyCurve(const HipPackedStaticConfigurationHeader *configuration, HipTuningCurveId id, float input) { return forevervalidator::simulation::hip::tuning::Evaluate(configuration, id, input); }
// The arcsine for 0 <= value <= 0.25 and sine and cosine for |angle| <= 0.25: the sums of hip_exact_math.cuh in pairs, shorter, as so small
// an angle allows: only the first terms need both halves. Where they do not settle the rounding (one in a thousand) the usual functions do.
// Every binary32 in the range was compared with those (move_angles.cpp of the lab's notes).
struct Angle { float value; bool sure; };
struct Turns { float sine, cosine; bool sure; };
__device__ __forceinline__ Angle SmallAsin(float value) {
    const float square = value * value, squareLow = fmaf(value, value, -square);
    float rest = 0.01396484375f;
    rest = fmaf(square, rest, 0.01735276442307692f); rest = fmaf(square, rest, 0.022372159090909091f); rest = fmaf(square, rest, 0.030381944444444444f);
    rest = fmaf(square, rest, 0.044642857142857144f); rest = fmaf(square, rest, 0.075f);
    const cx::pair::Pair change = cx::pair::Product(cx::pair::Pair{value * square, fmaf(value, square, -(value * square)) + value * squareLow}, cx::pair::SumOrdered(0.1666666716337204f, square * rest));
    // (exact::Asin asks the arctangent with a rounded cosine: what that moves the angle)
    const float cosine = quick::Root((1.0f + value) * (1.0f - value));
    const cx::pair::Pair squared = cx::pair::SumOrdered(1.0f, -square);
    const float off = fmaf(cosine, cosine, -squared.high) - squared.low + squareLow, moved = -0.5f * value * off * fmaf(square, fmaf(square, 0.375f, 0.5f), 1.0f);
    cx::pair::Pair all = cx::pair::SumOrdered(value, change.high);
    all.low += change.low - 2.9802323275873735e-08f * change.high + moved;
    Angle r; r.sure = cx::pair::Round(all, &r.value) && value <= 0.25f && value >= 1.0e-10f; return r;
}
__device__ __forceinline__ Turns SmallTurns(float angle) {
    const float square = angle * angle, squareLow = fmaf(angle, angle, -square);
    float rest = 2.7557318844628753e-06f;
    rest = fmaf(square, rest, -0.00019841270113829523f); rest = fmaf(square, rest, 0.008333333767950535f);
    const cx::pair::Pair change = cx::pair::Product(cx::pair::Pair{angle * square, fmaf(angle, square, -(angle * square)) + angle * squareLow}, cx::pair::SumOrdered(-0.1666666716337204f, square * rest));
    cx::pair::Pair sine = cx::pair::SumOrdered(angle, change.high);
    sine.low += change.low - 2.9802323275873735e-08f * change.high;
    float more = -2.755731998149713e-07f;
    more = fmaf(square, more, 2.4801587642286904e-05f); more = fmaf(square, more, -0.0013888889225199819f); more = fmaf(square, more, 0.0416666679084301f);
    cx::pair::Pair cosine = cx::pair::SumOrdered(1.0f, -0.5f * square);
    cosine.low += -0.5f * squareLow + square * square * more;
    Turns r; const bool first = cx::pair::Round(sine, &r.sine), second = cx::pair::Round(cosine, &r.cosine); r.sure = first && second && fabsf(angle) <= 0.25f; return r;
}
__device__ __noinline__ static float AnyAsin(float value) { return cx::Asin(value); }
// (the one place for the general sine and cosine, whichever is wanted: the same bits as Sin's and Cos', every binary32 up to 16 was compared)
__device__ __noinline__ static cx::SinCosResult AnyTurns(float angle) { return cx::SinCos(angle); }
// An impulse at a point of the world (AddPointImpulse).
__device__ __forceinline__ void Push(Moving &moving, const GmMat3 &rotation, const GmMat3 &inverseInertia, const Answer &car, const GmVec3 &impulse, const GmVec3 &point, const GmVec3 &center, bool &odd) {
    const GmVec3 world = cd::TransformDirection(rotation, impulse);
    GmVec3 linear = {moving.linear.x + world.x * car.inverseMass, moving.linear.y + world.y * car.inverseMass, moving.linear.z + world.z * car.inverseMass};
    const float before = (moving.linear.y * moving.linear.y + moving.linear.x * moving.linear.x) + moving.linear.z * moving.linear.z, after = (linear.y * linear.y + linear.x * linear.x) + linear.z * linear.z;
    moving.linear = Either(before < after && car.growth < after - before, {0.0f, 0.0f, 0.0f}, linear);
    const GmVec3 lever = {point.x - center.x, point.y - center.y, point.z - center.z};
    const GmVec3 turn = cd::TransformDirection(inverseInertia, {lever.y * world.z - lever.z * world.y, lever.z * world.x - world.z * lever.x, world.y * lever.x - lever.y * world.x});
    GmVec3 angular = {moving.angular.x + car.turnScale * turn.x, moving.angular.y + car.turnScaleY * (car.turnScale * turn.y), moving.angular.z + car.turnScale * turn.z};
    const float most = car.turnMost, squared = (angular.y * angular.y + angular.x * angular.x) + angular.z * angular.z;
    if (squared > most * most) {
        odd = odd || !(squared < 1.0e25f);
        const float clamp = quick::Divide(most, quick::Root(squared));
        angular = {angular.x * clamp, angular.y * clamp, angular.z * clamp};
    }
    moving.angular = angular;
}
__device__ __noinline__ static float SlowRamp(float speed, float full) { return AnyTurns(cx::Divide(speed, full) * cfor::HalfPi).sine; }
template <typename Vehicle>
__device__ __noinline__ cfor::DirtSlide SlideOnDirt(const Vehicle &v, const HipPackedStaticConfigurationHeader *configuration, float x, float y, float z) { return cfor::FindDirtSlide(v, configuration, true, {x, y, z}); }
// How the front wheels are turned (VisualSteerYaw; its divisor is 1.0e-5 at least).
__device__ __forceinline__ cx::SinCosResult WheelTurn(const ReplayVehicleTuningVisualSettings &visual, float steering, float speed) {
    const float input = quick::Inverse(fabsf(speed) * visual.wheelSpeedScale + visual.wheelSpeedBase);
    Angle a = SmallAsin(input);
    if (!a.sure) a.value = cfor::SafeTrigInteriorLimit < input ? cfor::HalfPi : AnyAsin(input);
    const float yaw = -steering * a.value;
    const Turns t = SmallTurns(yaw);
    if (!t.sure) return AnyTurns(yaw);
    return {t.sine, t.cosine};
}

// What the forces do not do themselves.
struct NoSums { std::uint32_t replacementOverflowCount; float replacementSumX, replacementSumY, replacementSumZ; };
// (Seen: scripts look at what the forces leave for others to see.)
template <bool Seen, typename State>
__device__ __noinline__ bool MoveAnyCar(State &state, const HipPackedStaticConfigurationHeader *configuration, HipCarKept &kept, float dt, bool newTick) {
#if defined(FOREVERVALIDATOR_CORE_WIDE)   // (the other cars' way too)
    constexpr auto Handling = HipHandlingSpecialization::Generic;
#else
    constexpr auto Handling = HipHandlingSpecialization::GearedDriveWater;
#endif
    if (forevervalidator::simulation::hip::physics::ForcePass<true, Handling, Seen>(state, configuration, dt, newTick, &kept) != cveh::ForceStatus::Success) return false;
    NoSums sums;
    cdyn::PreCollision<true>(state.body, sums, dt);
    // What the response takes for granted (RespondTogether): that nothing is left of the last contacts, or it is told.
    bool left = false; std::uint32_t turbos = 0u;
    for (std::uint32_t i = 0u; i < 4u; ++i) {
        const auto &wheel = state.vehicle.wheels.values[i]; const auto &real = wheel.realTime; const GmVec3 &at = wheel.currentPose.translation, &rest = cfacts::Wheel(configuration, i).restSurfacePose.translation, &normal = real.accumulatedContactNormal;
        left = left || real.contactPresent || real.contactMaterial != EPlugSurfaceMaterialId_Concrete || __float_as_uint(real.maxReplacementY) != 0u || (__float_as_uint(normal.x) | __float_as_uint(normal.y) | __float_as_uint(normal.z)) != 0u;
        turbos |= cresp::TurnsOnTurbo(static_cast<std::uint32_t>(real.contactMaterial)) ? 32u << i : 0u;
        if (at.x != rest.x || at.z != rest.z || at.y != rest.y + -real.damperAbsorb) return false;
    }
    kept.wheels = left ? 31u | turbos : 0u;
    return true;
}
// (What 'kept' is stays in the caller's registers: only a copy has an address.)
template <typename State>
__device__ __forceinline__ bool MoveAnyhow(State &state, const HipPackedStaticConfigurationHeader *configuration, HipCarKept &kept, float dt, bool newTick, [[maybe_unused]] bool closely) {
    HipCarKept its = kept;
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED) && !defined(FOREVERVALIDATOR_CORE_OTHERS)
    const bool moved = closely ? MoveAnyCar<true>(state, configuration, its, dt, newTick) : MoveAnyCar<false>(state, configuration, its, dt, newTick);
#else
    const bool moved = MoveAnyCar<false>(state, configuration, its, dt, newTick);
#endif
    kept = its;
    return moved;
}
__device__ __noinline__ static std::uint32_t PixelAt(float coordinate, float period, std::uint32_t dimension) { return cfor::FakeContactTextureIndex(coordinate, period, dimension); }
template <typename State>
__device__ __noinline__ void TouchTurbo(State &state, const HipPackedStaticConfigurationHeader *configuration, std::uint32_t tick) { cfor::ProcessTurboContacts(state.vehicle, configuration, tick); }
struct TwoFloats { float x, y; };
// A store costs every car of the warp a line of the cache: only where the value is another one.
__device__ __forceinline__ void Put(float &to, float now, float was) { if (__float_as_uint(now) != __float_as_uint(was)) to = now; }
// too small for the short division, but not zero
__device__ __forceinline__ bool Faint(float speed) { return fabsf(speed) < 1.0e-12f && speed != 0.0f; }
template <typename = void>
__device__ __noinline__ TwoFloats Slopes(const HipPackedStaticConfigurationHeader *configuration, float x, float y, float z) {
    // cfor::SlopeAdherence, for a car that does not stand flat (MoveCar)
    const auto &limits = configuration->tuning.bodyAirResponse;
    const float slope = fabsf(cx::DivideRounded(y, cx::Sqrt(y * y + x * x + z * z)));
    TwoFloats r{0.0f, 0.0f};
#pragma unroll 1
    for (std::uint32_t i = 0u; i < 2u; ++i) {   // (SlopeBlend)
        const float least = i == 0u ? limits.slopeAdherence1Min : limits.slopeAdherence2Min, most = i == 0u ? limits.slopeAdherence1Max : limits.slopeAdherence2Max;
        const float blend = !(least <= slope) ? 0.0f : !(most >= slope) ? 1.0f : 1.0f - AnyTurns(cx::Divide(slope - least, most - least) * cfor::HalfPi).cosine;
        (i == 0u ? r.x : r.y) = blend;
    }
    return r;
}

// Whether the car is in water (WaterAcceptsRegion), once its box reaches below the surface.
template <typename State>
__device__ __noinline__ bool InWaterAnyhow(const State &state, const HipPackedStaticConfigurationHeader *configuration) { GmBoxAligned box; return cfor::WaterAcceptsRegion(state, configuration, box); }
// (x, z: the box's middle; high: its upper end)
template <typename State>
__device__ __forceinline__ bool InWater(const Drive &car, const State &state, const HipPackedStaticConfigurationHeader *configuration, float x, float z, float high) {
    const float column = (x - car.waterFrom[0]) * car.waterPerCell[0], line = (z - car.waterFrom[1]) * car.waterPerCell[1];
    if (car.waterPlain == 0u || !(fabsf(column) < 1.0e6f && fabsf(line) < 1.0e6f)) return InWaterAnyhow(state, configuration);
    const int c = static_cast<int>(column), l = static_cast<int>(line);
    const bool inside = static_cast<std::uint32_t>(c) < car.waterCells[0] && static_cast<std::uint32_t>(l) < car.waterCells[1];
    if (!inside) return car.waterOutside == 1u;
    return high > car.waterAbove && *(reinterpret_cast<const std::uint8_t *>(configuration) + car.waterAt + static_cast<std::uint32_t>(l) * car.waterCells[0] + static_cast<std::uint32_t>(c)) == 1u;
}
// What a burnout does to the grip (x), and to the drive: x more, y times as much.
// (SpinGrip: the grip, and how the car pitches at that speed)
__device__ __noinline__ static TwoFloats SpinGrip(const Drive &car, const HipPackedStaticConfigurationHeader *configuration, std::uint32_t since, float kmh) {
    const auto &b = configuration->tuning.gearedDrive.burnout;
    return {cfor::BurnoutFade(b.sideForceFadeScale, AnyTurns(cfor::BurnoutPhase(since, b.durationTicks * 2u)).cosine), On<6u>(car.burnout, kmh)};
}
__device__ __noinline__ static TwoFloats SpinDrive(const HipPackedStaticConfigurationHeader *configuration, bool spins, std::uint32_t since) {
    const auto &b = configuration->tuning.gearedDrive.burnout;
    const float fade = cfor::BurnoutFade(spins ? b.driveFadeScale : b.exitAccelFadeScale, AnyTurns(cfor::BurnoutPhase(since, spins ? b.durationTicks : b.exitDurationTicks)).sine);
    const float delta = cx::FromUnsignedInteger(spins ? 0u : since / b.exitDurationTicks) - 1.0f;
    return {spins ? 0.0f : delta * delta * b.exitBonusAccelScale, fade};
}

// A car on a circle (both pedals, steering), or about to enter one: rare, so the general way's own functions, out of line and with one call, with the
// forces and the phase in the state (the caller stores them before and reads them back). whole: the numbers with their curves.
template <typename State>
__device__ __noinline__ void Circle(State &state, const HipPackedStaticConfigurationHeader *whole, const GmVec3 speed, const GmVec3 turn, bool ground, bool enters) {
    auto &drive = state.vehicle.gearedDrive;
    const float yaw = cfor::VisualSteerYaw(state.vehicle, whole, speed);
#pragma unroll 1
    for (std::uint32_t i = 0u; i < 4u; ++i) cveh::wheel_detail::NormalizeContactNormal(state.vehicle.wheels.values[i].realTime.accumulatedContactNormal);   // (MoveCar has them at length one in registers alone)
    if (enters) { cfor::EnterCircularBurnout(state, whole, speed, yaw); return; }
    cfor::ApplyCircularBurnout<false>(state, whole, speed, turn, yaw, ground, 0);
    if (drive.burnoutPhase != CSceneVehicleCarBurnoutPhase_CircularDrift) { drive.burnoutPhase = CSceneVehicleCarBurnoutPhase_TimedSpin; drive.burnoutStartTick = state.world.tickTimeMs; }
}

// The engine (IntegrateGearedEngine) in registers.
struct Engine { float memory, most, slipScale, cooldown; int gear; std::uint32_t state; bool reverse, spins; };
template <bool Quiet>
__device__ __forceinline__ void OnGround(const Drive &car, const ReplayVehicleEngineInputTuning &rates, Engine &e, bool active, bool slips, float speed, float dt) {
    static_assert(CSceneVehicleCarEngineControlState_Steady < 2 && CSceneVehicleCarEngineControlState_GearShift < 2);
    constexpr std::uint32_t Steady = CSceneVehicleCarEngineControlState_Steady, Shift = CSceneVehicleCarEngineControlState_GearShift, Forward = CSceneVehicleCarEngineControlState_ForwardTransition,
                            Reverse = CSceneVehicleCarEngineControlState_ReverseTransition, Hold = CSceneVehicleCarEngineControlState_BurnoutHold;
    if constexpr (!Quiet) { if (e.spins && e.gear != 0) e.state = Hold; else if (e.state == Hold) e.state = Steady; }
    const bool holds = !Quiet && e.state == Hold;
    const bool turns = !Quiet && (e.state == Forward || e.state == Reverse);
    const float byInput = e.slipScale < cveh::detail::SlipRpmScaleMaximum ? (cveh::detail::SlipRpmScaleMaximum - e.slipScale) * cveh::detail::SlipRpmScaleApproachRate * dt + e.slipScale : cveh::detail::SlipRpmScaleMaximum;
    e.slipScale = holds ? cveh::detail::SlipRpmScaleMaximum : !turns && slips && active ? byInput : 1.0f;
    const std::uint32_t geared = turns ? (e.state == Forward ? 1u : 0u) : e.gear > 0 ? static_cast<std::uint32_t>(e.gear) & 7u : 0u;
    float target = fabsf(speed * e.slipScale) * car.ratio[geared];
    if (!turns && e.reverse == (e.gear != 0)) target = 0.0f;
    if (holds) target = e.most;
    const bool outside = e.state == Forward ? rates.forwardTransitionSpeedHigh < speed || speed < rates.forwardTransitionSpeedLow : speed < rates.reverseTransitionSpeedLow || rates.reverseTransitionSpeedHigh < speed;
    const bool falls = turns ? outside || !active : !(e.memory < target);
    const float fall = turns || !active ? rates.groundInputFall : !slips || (!Quiet && e.spins) ? rates.groundInputBrake : rates.airborneInputFall;
    const float rise = turns ? rates.transitionInputRise : rates.groundInputRise;
    const float next = falls ? e.memory - fall * dt : rise * dt + e.memory;
    const float held = e.memory < e.most ? rates.burnoutHoldInputRise * dt + e.memory : e.most < e.memory ? rates.airborneInputFall * dt + e.memory : e.memory;
    e.memory = holds ? held : next;
    const bool arrives = !holds & turns & falls & (next <= target), passes = !holds & !turns & (falls ? next < target : target < next);
    e.memory = arrives ? target : e.memory; e.state = arrives | passes ? Steady : e.state;
    // UpdateTransmissionTransitions (chosen, not branched: most of the warp's cars come by here, each with its own answers)
    const bool ahead = (rates.forwardTransitionSpeedLow < speed) & (speed < rates.forwardTransitionSpeedHigh) & active & !e.reverse & (e.state == Steady);
    const bool back = (rates.reverseTransitionSpeedLow < speed) & (speed < rates.reverseTransitionSpeedHigh) & active & e.reverse & (e.state == Steady);
    {
        const bool changes = (ahead | back) & ((e.gear == 0) == ahead);
        e.state = ahead ? Forward : back ? Reverse : e.state;
        e.cooldown = changes ? cveh::detail::GearShiftCooldown : e.cooldown; e.gear = changes ? (ahead ? 1 : 0) : e.gear;
    }
    {
        const bool may = (e.state == Steady) | (e.state == Shift), low = e.memory < cveh::detail::GearShiftInputMemoryThreshold;
        const bool starts = may & !e.reverse & (e.gear == 0), stops = may & e.reverse & (e.gear != 0);
        const float pause = stops & (!Quiet && e.spins) ? cveh::detail::BurnoutReverseGearShiftCooldown : cveh::detail::GearShiftCooldown;
        const bool other = (starts | stops) & low;
        const int gear = other ? (starts ? 1 : 0) : e.gear;
        const bool drives = may & !e.reverse & (gear > 0);
        const bool more = (car.up[gear & 7] * e.most < target) & (gear < 5), less = !more & (target < car.down[gear & 7] * e.most) & (gear > 1), shifts = drives & (more | less);
        e.gear = shifts ? (more ? gear + 1 : gear - 1) : gear;
        e.cooldown = shifts ? cveh::detail::GearShiftCooldown : other ? pause : e.cooldown;
        e.state = shifts | starts | stops ? Shift : e.state;
    }
}
__device__ __forceinline__ void RunEngine(const Drive &car, const ReplayVehicleEngineInputTuning &rates, Engine &e, bool active, bool airborne, bool slips, float speed, float dt) {
    if (0.0f < e.cooldown) e.cooldown -= dt;
    if (airborne || 0.0f < e.cooldown) {
        e.memory = active ? rates.airborneInputRise * dt + e.memory : e.memory - rates.airborneInputFall * dt;
    } else {
        // (nearly always the engine neither goes through a transition nor holds a burnout: its way is written out with that known)
        if (e.state < 2u & !e.spins) OnGround<true>(car, rates, e, active, slips, speed, dt); else OnGround<false>(car, rates, e, active, slips, speed, dt);
    }
    // ClampEngineInput
    const float memory = e.memory, least = e.most > memory ? memory : e.most; const bool none = memory <= 0.0f;
    e.memory = none ? 0.0f : least;
}

// The older cars' (IntegrateLegacyEngine, with IntegrateEngine's pause before and ClampEngineInput behind it). before: the speed of the substep before.
__device__ __forceinline__ void OlderEngine(const Drive &car, float &memory, float most, float &cooldown, int &gear, bool reverse, float gate, bool ground, const GmVec3 &before, float dt, bool &strange) {
    if (0.0f < cooldown) cooldown -= dt;
    const bool ready = ground && !(0.0f < cooldown);
    float input = fabsf(gate);
    if (ready) {
        const float squared = (before.z * before.z + cveh::detail::LegacyEngineWeightedSpeedXScale * before.x * before.x) + cveh::detail::LegacyEngineWeightedSpeedYScale * before.y * before.y;
        const bool still = !(squared > 1.0e-20f);
        strange = strange || (still && squared != 0.0f);
        const Four older = All(car.older);
        const std::uint32_t at = gear < 2 ? 0u : static_cast<std::uint32_t>(gear - 1) & 7u;
        const float target = quick::DivideBy(still ? 0.0f : quick::Root(still ? 1.0f : squared), older.x, older.y) * car.ratio[at];
        input = target;
        const bool first = gear == 0, more = (car.up[at] < target) & (gear < 5), less = (target < car.down[at]) & (gear > 1);
        const int next = reverse ? 0 : first ? 1 : more ? gear + 1 : less ? gear - 1 : gear;
        cooldown = next != gear ? cveh::detail::LegacyEngineGearChangeCooldown : cooldown;
        gear = next;
    } else if (!(cooldown < 0.0f) && !(dt + dt < cooldown)) {
        memory -= most * dt * cveh::detail::LegacyEngineCooldownDecayScale;
    }
    const float rate = ready ? cveh::detail::LegacyEngineGroundInputRate : cveh::detail::LegacyEngineAirborneInputRate;
    memory += (most * input - memory) * dt * rate;
    const float least = most > memory ? memory : most; const bool none = memory <= 0.0f;
    memory = none ? 0.0f : least;
}

// The four bytes from contactPresent on: whether there is a contact, its material, whether the wheel slips.
__device__ __forceinline__ std::uint32_t LoadFlags(const CSceneVehicleCar::SSimulationWheel::SRealTimeState &r) {
    static_assert(offsetof(CSceneVehicleCar::SSimulationWheel::SRealTimeState, contactPresent) % 4u == 0u && offsetof(CSceneVehicleCar::SSimulationWheel::SRealTimeState, contactMaterial) == offsetof(CSceneVehicleCar::SSimulationWheel::SRealTimeState, contactPresent) + 1u &&
                  offsetof(CSceneVehicleCar::SSimulationWheel::SRealTimeState, slipping) == offsetof(CSceneVehicleCar::SSimulationWheel::SRealTimeState, contactPresent) + 2u);
    std::uint32_t w; __builtin_memcpy(&w, __builtin_assume_aligned(reinterpret_cast<const char *>(&r) + offsetof(CSceneVehicleCar::SSimulationWheel::SRealTimeState, contactPresent), 4u), 4u); return w;
}
__device__ __forceinline__ void StoreFlags(CSceneVehicleCar::SSimulationWheel::SRealTimeState &r, std::uint32_t w) { __builtin_memcpy(__builtin_assume_aligned(reinterpret_cast<char *>(&r) + offsetof(CSceneVehicleCar::SSimulationWheel::SRealTimeState, contactPresent), 4u), &w, 4u); }

// One pass: the forces, then the body's step. false: the car's tick is not one for the core.
// gravity: the Drive's, or what magnets made of it. goes: false for a car that is through with this tick: nothing happens to it (asked here, so that the warp's
// lanes part at one place: around the call the compiler had to keep a second meeting place in memory and wait for it).
// Lateral: the older cars (covered LateralCar): another engine, another way on the ground, the rest as it is for all.
template <bool Lateral, typename State>
__device__ __forceinline__ bool MoveCarAs(const Drive &car, const GmVec3 &gravity, const HipPackedStaticConfigurationHeader *configuration, State &state, HipCarKept &kept, float dt, bool newTick, const AnyShapes *any, const HipPackedStaticConfigurationHeader *whole, bool goes, bool closely) {
    if constexpr (!AnyCar) whole = configuration;   // (the wide core: with the water's grid, which may be too large for the constants)
    Keep(dt);   // (one number: not the choice between two step lengths made anew for every wheel)
    auto &body = state.body; auto &current = body.current; auto &v = state.vehicle; auto &wheels = v.wheels.values;
    const auto &tuning = configuration->tuning; const auto &drive = tuning.gearedDrive;
    constexpr float Epsilon = 1.0e-5f, Threshold = 0.1f;
    const GmMat3 rotation = current.rotation; const GmVec3 position = current.position;
    const GmVec3 &bx = rotation.basisX, &by = rotation.basisY, &bz = rotation.basisZ;
    GmVec3 linear = current.linearSpeed, angular = current.angularSpeed;
    const auto toCar = [&](const GmVec3 &w) -> GmVec3 { return {bx.x * w.x + bx.y * w.y + bx.z * w.z, by.x * w.x + by.y * w.y + by.z * w.z, bz.x * w.x + bz.y * w.y + bz.z * w.z}; };
    const auto toWorld = [&](const GmVec3 &l) -> GmVec3 { return {bx.x * l.x + by.x * l.y + bz.x * l.z, bx.y * l.x + by.y * l.y + bz.y * l.z, bx.z * l.x + by.z * l.y + bz.z * l.z}; };
    std::uint32_t flags[4] = {LoadFlags(wheels[0].realTime), LoadFlags(wheels[1].realTime), LoadFlags(wheels[2].realTime), LoadFlags(wheels[3].realTime)};
    // (all that the car reads first, in one go: one wait for the memory)
    const float gateA = v.controls.lowSpeedGateA, gateB = v.controls.lowSpeedGateB, wantedSteering = v.controls.steeringControl, forceScale = body.parameters.forceScale, linearDamping = body.parameters.linearDampingScale, angularDamping = body.parameters.angularDampingScale,
                engineMemory = v.engine.engineInputMemory, engineMost = v.engine.engineInputMax, engineSlip = v.engine.slipRpmScale, engineCooldown = v.engine.shiftCooldown, speedBefore = v.gearedDrive.localSpeed.z;
    const int engineGear = v.engine.gearIndex;
    float steering = v.controls.currentSteering;
    bool reverse = v.engine.useLowSpeedGateB;
    const bool slipped = v.slipMemory.active;
    const GmVec3 before = Lateral ? v.gearedDrive.localSpeed : GmVec3{0.0f, 0.0f, speedBefore};
    std::uint32_t engineState = v.gearedDrive.engineState, phase = Lateral ? static_cast<std::uint32_t>(CSceneVehicleCarBurnoutPhase_Inactive) : v.gearedDrive.burnoutPhase, sideTick = v.contacts.lateralSlowDownLastTick;
    const std::uint32_t tick = state.world.tickTimeMs;
    std::uint32_t phaseStored = phase;
    const bool touchedSide = v.contacts.lateralSlowDownContactActive;
    const bool updates = v.mobil.physicsUpdatesEnabled, blockedOnce = v.integration.speedBlocked, blockedTwice = v.integration.speedBlockedSecondary, looks = v.integration.updateWheelVisuals, rolls = v.integration.integrateWheels, runs = v.integration.integrateEngine,
               guarded = v.controls.noGroundFrictionGuard;
    const float special = v.controls.specialContactResponseGate;
    bool boosted = v.turbo.type != CSceneVehicleCar::ETurboType_Inactive;
    const bool forced = v.controls.forcedLowSpeedFriction, both = !forced && gateA > Threshold && gateB > Threshold;
    GmVec3 speed = toCar(linear);
    const std::uint32_t touched = (flags[0] & 1u) << (flags[0] >> 8u & 31u) | (flags[1] & 1u) << (flags[1] >> 8u & 31u) | (flags[2] & 1u) << (flags[2] >> 8u & 31u) | (flags[3] & 1u) << (flags[3] >> 8u & 31u);   // (the materials under the wheels)
    const auto mark = [&](std::uint32_t w) { return ((w & 1u) | (w >> 7u & 62u)); };
    const std::uint32_t marks = mark(flags[0]) | mark(flags[1]) << 8u | mark(flags[2]) << 16u | mark(flags[3]) << 24u;   // (a byte a wheel: the contact, and the material)
    bool strange = false;   // a number that the short divisions and roots are not made for: this tick is the present kernel's
    {
        // Is it a car in no special state? (a material without numbers: the general way finds it, and says so)
        const bool wet = goes && car.waterNear > position.y && [&] {
            const auto &box = car.waterBox;
            const float middle = bx.y * box.center.x + by.y * box.center.y + bz.y * box.center.z + position.y;
            const float half = fabsf(fabsf(bx.y) * box.halfExtents.x + fabsf(by.y) * box.halfExtents.y + fabsf(bz.y) * box.halfExtents.z);
            return car.waterHeight > middle - half && InWater(car, state, whole, bx.x * box.center.x + by.x * box.center.y + bz.x * box.center.z + position.x, bx.z * box.center.x + by.z * box.center.y + bz.z * box.center.z + position.z, middle + half);
        }();
        const std::uint32_t odd = ((touched | 1u << (flags[0] >> 8u & 31u)) & car.missing) | ((flags[0] | flags[1] | flags[2] | flags[3]) & 0xe000u);   // (the first wheel's counts without a contact too; none is above 31)
        const float most = fmaxf(fmaxf(fmaxf(fabsf(linear.x), fabsf(linear.y)), fabsf(linear.z)), fmaxf(fmaxf(fabsf(angular.x), fabsf(angular.y)), fabsf(angular.z)));   // (a NaN: the sum says so)
        const float sum = (linear.x + linear.y + linear.z) + (angular.x + angular.y + angular.z);
        const bool plain = goes && car.covered != 0u && (updates & !blockedOnce & !blockedTwice & looks & rolls & runs & !guarded & !(special > Epsilon)) && !wet &&
                           odd == 0u && most < 1.0e8f && sum == sum && !Faint(speed.x) && !Faint(speed.z) && dt > 1.0e-7f && dt < 1.0e3f;
        if (!plain) return !goes || MoveAnyhow(state, whole, kept, dt, newTick, closely);
    }
    if (kept.wheels > 15u) kept.wheels = 15u;   // (it has gone on)
    // BeginForcePass
    body.write.rotation.basisZ = bz;   // (only a car on a turbo asks how it was turned)
    GmVec3 force, torque;
    {
        const float field = forceScale * car.mass, damping = car.zoneLinear * linearDamping;
        force = {linear.x * damping + (gravity.x * field + 0.0f), linear.y * damping + (gravity.y * field + 0.0f), damping * linear.z + (field * gravity.z + 0.0f)};
        const float turning = car.zoneAngular * angularDamping;
        torque = {angular.x * turning, angular.y * turning, turning * angular.z};
    }
    {
        const std::uint32_t first = marks >> cd::LowestBit(marks & 0x01010101u | 1u << 31u);   // (the first wheel with a contact; 0: none, a material's bits are below 31)
        if ((first & 1u) != 0u && (car.fake >> (first >> 1u & 31u) & 1u) != 0u) {
            // CreateFakeContacts: the bumps of dirt, grass and the like knock the wheels (AbsorbWheel for a contact straight from below that moves nothing)
            const GmMat3 inverseInertia = current.inverseInertiaWorld;
            const GmVec3 center = cd::TransformPoint({rotation, position}, car.center);
            bool moved = false;
#pragma unroll 1
            for (std::uint32_t i = 0u; i < 4u; ++i) {
                if ((flags[i] & 1u) == 0u) continue;
                const std::uint32_t bit = 1u << (flags[i] >> 8u & 31u);
                if ((car.fake & bit) == 0u) break;
                const Drive::Fake &kind = car.fakes[__popc(car.fake & (bit - 1u))];
                const GmVec3 &at = cfacts::Wheel(configuration, i).restSurfacePose.translation;
                const GmVec3 there = {(bx.x * at.x + by.x * at.y) + bz.x * at.z + position.x, (bx.y * at.x + by.y * at.y) + bz.y * at.z + position.y, (bx.z * at.x + by.z * at.y) + bz.z * at.z + position.z};
                const std::uint32_t pixelX = PixelAt(there.x, kind.period[0], VehicleFakeContactTextureWidth), pixelY = PixelAt(there.z, kind.period[1], VehicleFakeContactTextureHeight);
                const std::uint8_t pixel = *(reinterpret_cast<const std::uint8_t *>(car.fakeAt) + (pixelY * VehicleFakeContactTextureWidth + pixelX) * VehicleFakeContactTextureBytesPerPixel);
                if (pixel == 0u) continue;
                float up = (quick::DivideBy(cx::FromUnsignedInteger(pixel), 255.0f, 1.0f / 255.0f) * speed.z) * kind.speed;
                if (kind.most < up) up = kind.most;
                auto &real = wheels[i].realTime;
                real.accumulatedContactNormal = {0.0f + real.accumulatedContactNormal.x, 1.0f + real.accumulatedContactNormal.y, 0.0f + real.accumulatedContactNormal.z};
                real.latestContactPoint = at;
                if (!(-up < 0.0f)) continue;
                // the impulse (ComputeAndApplyContactImpulse, AddPointImpulse), straight up from the wheel's place
                const Answer &answer = car.answer;
                moved = true;
                const float scale = quick::Divide((-answer.ofWheel[0] - 1.0f) * -up, car.fakeMass[i]);
                Moving moving{linear, angular};
                Push(moving, rotation, inverseInertia, answer, {0.0f * scale, scale, scale * 0.0f}, cd::TransformPoint({rotation, position}, at), center, strange);
                linear = moving.linear; angular = moving.angular;
            }
            if (moved) { current.linearSpeed = linear; current.angularSpeed = angular; speed = toCar(linear); strange = strange || Faint(speed.x) || Faint(speed.z) || !(fabsf(speed.x) + fabsf(speed.y) + fabsf(speed.z) < 1.0e8f); }
        }
    }
    const std::uint32_t contacts = (flags[0] & 1u) + (flags[1] & 1u) + (flags[2] & 1u) + (flags[3] & 1u);
    const bool ground = contacts != 0u;
    const bool circles = phase == CSceneVehicleCarBurnoutPhase_CircularDrift;
    // the engine and the steering
    const float gate = !reverse ? gateA : gateB;
    if constexpr (Lateral) {
        float memory = engineMemory, cooldown = engineCooldown; int gear = engineGear;
        if (!forced) OlderEngine(car, memory, engineMost, cooldown, gear, reverse, gate, ground, before, dt, strange); else memory = 0.0f;
        Put(v.engine.engineInputMemory, memory, engineMemory); Put(v.engine.shiftCooldown, cooldown, engineCooldown);
        if (gear != engineGear) v.engine.gearIndex = gear;
    } else {   // (worked out for a car that is held too, and then not taken)
        Engine e{engineMemory, engineMost, engineSlip, engineCooldown, engineGear, engineState, reverse, phase == CSceneVehicleCarBurnoutPhase_TimedSpin || circles};
        RunEngine(car, car.rates, e, gate > Threshold, !ground, slipped, speedBefore, dt);
        Put(v.engine.engineInputMemory, forced ? 0.0f : e.memory, engineMemory); Put(v.engine.slipRpmScale, forced ? engineSlip : e.slipScale, engineSlip); Put(v.engine.shiftCooldown, forced ? engineCooldown : e.cooldown, engineCooldown);
        const int gear = forced ? engineGear : e.gear; const std::uint32_t now = forced ? engineState : e.state;
        if (gear != engineGear) v.engine.gearIndex = gear;
        if (now != engineState) v.gearedDrive.engineState = static_cast<CSceneVehicleCarEngineControlState>(now);
        engineState = now;
    }
    {
        const Four steers = All(car.steers);
        const float wanted = wantedSteering, direction = steering - wanted < 0.0f ? 1.0f : -1.0f, way = steers.x * direction * dt + steering;
        const float was = steering;
        steering = wanted <= steering ? (wanted > way ? wanted : way) : (wanted < way ? wanted : way);
        Put(v.controls.currentSteering, steering, was);
    }
    const Four airs = All(car.airs);
    {
        const float scale = ground ? car.ends.z : airs.x, friction = ground ? 0.0f : airs.y;
        if (scale != forceScale || friction != linearDamping) {   // (it took off or came down)
            body.physicalParameters.vehicleContactFeedbackScale = scale; body.parameters.forceScale = scale;
            body.physicalParameters.linearFluidFriction = friction; body.parameters.linearDampingScale = friction;
        }
        Put(body.parameters.angularDampingScale, airs.z, angularDamping);
        if (car.settled == 0u) { if (!kept.bodyConstants) cdyn::RefreshBodyParameters(state); }   // (asked of the constants first: no branch for the lanes)
        kept.bodyConstants = true;
    }
    const GmVec3 turn = toCar(angular), pull = toCar(force);
    const auto push = [&](const GmVec3 &local) { const GmVec3 w = toWorld(local); force = {force.x + w.x, w.y + force.y, w.z + force.z}; };
    // ApplyFrictionForces
    if ((gate < Epsilon) | forced) {
        const float squared = (speed.y * speed.y + speed.x * speed.x) + speed.z * speed.z;
        if (1.0e-10f < squared) {
            const float inverse = quick::InverseRoot(squared), scale = -tuning.lowSpeedFrictionMagnitude;
            GmVec3 slow = {scale * (inverse * speed.x), speed.y * inverse * scale, scale * (inverse * speed.z)};
            if (!forced) { const float damping = -tuning.lowSpeedLinearDamping; slow = {speed.x * damping + slow.x, speed.y * damping + slow.y, damping * speed.z + slow.z}; }
            push(slow);
        }
    }
    if constexpr (Lateral) {
        if (touchedSide) { const float scale = -On(car.longSide, speed.z * 3.6f); push({speed.x * scale, speed.y * scale, scale * speed.z}); }
    } else {
        std::uint32_t last = sideTick;
        if (touchedSide) { last = tick; v.contacts.lateralSlowDownLastTick = tick; }
        if ((last <= tick) & (tick - last < tuning.slipResponse.lateralSlowDownTickWindow)) {
            const float length = quick::Root(fmaxf((speed.y * speed.y + speed.x * speed.x) + speed.z * speed.z, 1.0e-20f));
            if (Epsilon < length) {
                const float inverse = quick::Inverse(length), scale = -(AnyCar && (any->curves & 10u) != 0u ? ((any->curves & 8u) != 0u ? On(car.longSide, length * 3.6f) : AnyCurve(whole, HipTuningCurveId::LateralContactSlowDownFromSpeed, length * 3.6f)) : On<6u>(car.sideSlow, length * 3.6f));
                push({scale * (speed.x * inverse), speed.y * inverse * scale, scale * (inverse * speed.z)});
            }
        }
    }
    // ClampLinearSpeed
    {
        const float squared = speed.z * speed.z + (speed.y * speed.y + speed.x * speed.x);
        if (airs.w < squared) {
            const float scale = quick::Divide(car.cap, quick::Root(squared));
            speed = {scale * speed.x, speed.y * scale, scale * speed.z};
            linear = toWorld(speed);
            strange = strange || Faint(speed.x) || Faint(speed.z);
        }
    }
    if constexpr (Lateral) v.gearedDrive.localSpeed = speed; else v.gearedDrive.localSpeed.z = speed.z;
    // the wheels' springs (the first way of every wheel, on the ground or not)
    const Four springs = All(car.springs);   // rest, following, spring, damper
    const float perSecond = quick::Inverse(dt);
    struct AtWheel { float absorbed, replaced; GmVec3 point, normal; };
    const auto look = [&](std::uint32_t i) -> AtWheel { const auto &real = wheels[i].realTime; return {real.damperAbsorb, real.maxReplacementY, real.latestContactPoint, real.accumulatedContactNormal}; };
    std::uint32_t faintest = 0xffffffffu;   // (of the springs' steps: below 1e-25, but not zero, is too small for the short division; asked once for all)
    const auto follow = [&](std::uint32_t i, float rest, float before, float replaced) -> TwoFloats {   // the spring's new way and its speed
        auto &wheel = wheels[i]; auto &real = wheel.realTime;
        const float from = before - replaced, target = (springs.x - from) * dt * springs.y + from;
        const float change = target - before, velocity = quick::DivideBy(change, dt, perSecond);
        const std::uint32_t size = (__float_as_uint(change) << 1u) - 1u;   // (a zero counts as the largest)
        faintest = size < faintest ? size : faintest;
        real.damperAbsorb = target; Put(real.maxReplacementY, 0.0f, replaced);
        wheel.currentPose.translation.y = rest + -target;
        return {target, velocity};
    };
    std::uint32_t slips = (flags[0] >> 16u & 1u) | (flags[1] >> 16u & 1u) << 1u | (flags[2] >> 16u & 1u) << 2u | (flags[3] >> 16u & 1u) << 3u;
    // AdvanceBurnout
    bool sideSlips = false;
    if (phase != CSceneVehicleCarBurnoutPhase_Inactive) {
        const auto &burnout = drive.burnout;
        if (phase == CSceneVehicleCarBurnoutPhase_TimedSpin) {
            const std::uint32_t from = v.gearedDrive.burnoutStartTick;
            if (tick < from || tick - from >= burnout.durationTicks) { v.gearedDrive.burnoutExitStartTick = tick; phase = CSceneVehicleCarBurnoutPhase_ExitFade; }
            else sideSlips = true;
        }
        if (phase == CSceneVehicleCarBurnoutPhase_ExitFade) {
            const std::uint32_t from = v.gearedDrive.burnoutExitStartTick;
            if (tick < from || tick - from >= burnout.exitDurationTicks) { phase = CSceneVehicleCarBurnoutPhase_Inactive; v.gearedDrive.wheelSpeedOverrideActive = false; }
            else slips = 15u;
        }
    }
    bool slides = false, enters = false;
    if constexpr (Lateral) {
#pragma unroll 1
        for (std::uint32_t i = 0u; !ground && i < 4u; ++i) follow(i, car.atWheel[i].w, wheels[i].realTime.damperAbsorb, wheels[i].realTime.maxReplacementY);
        if (ground) {
            // ComputeModel3Ground
            const TwoFloats slope = [&]() -> TwoFloats {
                const float squared = pull.y * pull.y + pull.x * pull.x + pull.z * pull.z;
                const bool flat = !(1.0e-10f < squared) || (pull.y * pull.y > car.steep * squared && squared < 1.0e30f);
                if (flat) return {1.0f, 1.0f};
                return Slopes(configuration, pull.x, pull.y, pull.z);
            }();
            const float kmh = speed.z * 3.6f;
            cx::SinCosResult wheelTurn{0.0f, 1.0f};
            if (steering != 0.0f) wheelTurn = WheelTurn(tuning.visual, steering, speed.z);
            std::uint32_t row = 0u;
#pragma unroll
            for (std::uint32_t step = 16u; step != 0u; step >>= 1u) row += kmh > car.speedBounds[row + step - 1u] ? step : 0u;
            const SpeedRow &bySpeed = car.speeds[row];
            const float mostGrip = On(bySpeed.grip, kmh), leans = -On(bySpeed.slipping, kmh) * slope.x;
            const auto place = [&](const GmVec3 &p) -> GmVec3 { return {((by.x * p.y + bx.x * p.x) + bz.x * p.z) + position.x, ((by.y * p.y + bx.y * p.x) + bz.y * p.z) + position.y, ((by.z * p.y + bx.z * p.x) + bz.z * p.z) + position.z}; };
            const Four middle = All(car.middle), sideways4 = All(car.sideways), turning4 = All(car.turning), steers = All(car.steers);
            const GmVec3 center = place({middle.x, middle.y, middle.z});
            const auto twist = [&](const GmVec3 &local) { const GmVec3 w = toWorld(local); torque = {torque.x + w.x, w.y + torque.y, w.z + torque.z}; };
            bool slid = false;
#pragma unroll 1
            for (std::uint32_t i = 0u, bit = 1u; i < 4u; ++i, bit <<= 1u) {
                const AtWheel at = look(i);
                const Four its4 = All(car.atWheel[i]);
                const TwoFloats sprung = follow(i, its4.w, at.absorbed, at.replaced);
                const std::uint32_t what = marks >> i * 8u;
                if ((what & 1u) == 0u) continue;
                {
                    const GmVec3 w = toWorld({0.0f, (springs.x - sprung.x) * springs.z - springs.w * sprung.y, 0.0f}), p = place({its4.x, its4.y, its4.z}), r = {p.x - center.x, p.y - center.y, p.z - center.z};
                    force = {w.x + force.x, force.y + w.y, force.z + w.z};
                    torque = {torque.x + (r.y * w.z - r.z * w.y), torque.y + (r.z * w.x - r.x * w.z), torque.z + (r.x * w.y - r.y * w.x)};
                }
                GmVec3 normal = at.normal;
                {
                    const float squared = (normal.y * normal.y + normal.x * normal.x) + normal.z * normal.z;
                    const bool longs = squared > 1.0e-10f;
                    const float inverse = quick::InverseRoot(longs ? squared : 1.0f);
                    normal.x = longs ? normal.x * inverse : normal.x; normal.y = longs ? normal.y * inverse : normal.y;
                }
                GmVec3 side = {normal.y, -normal.x, 0.0f};
                {
                    const float squared = side.x * side.x + side.y * side.y;
                    const bool longs = squared > 1.0e-10f;
                    const float inverse = quick::InverseRoot(longs ? squared : 1.0f);
                    side.x = longs ? side.x * inverse : 1.0f; side.y = longs ? side.y * inverse : 0.0f;
                }
                if (i < 2u) side = {wheelTurn.cosine * side.x, wheelTurn.cosine * side.y, -wheelTurn.sine + wheelTurn.cosine * side.z};
                const bool slipping = (slips & bit) != 0u;
                const float maximum = car.blend[what >> 1u & 31u][3] * slope.x * mostGrip * (slipping ? drive.slippingSideFrictionScale : 1.0f);
                float wanted = middle.w * ((speed.y * side.y + speed.x * side.x) + speed.z * side.z);
                const bool more = maximum < fabsf(wanted);
                const float less = sideways4.z * (cfor::SignOfSideForce(wanted) * maximum) + sideways4.w * wanted;
                wanted = more ? less : wanted;
                slips = (slips & ~bit) | (more ? bit : 0u); slid = slid | more;
                const GmVec3 pushed = {side.x * wanted, side.y * wanted, side.z * wanted};
                push(pushed);
                const float lean = fabsf(side.y), rollover = leans * On<6u>(car.damper, lean);
                strange = strange || (lean < 1.0e-20f && lean != 0.0f);
                twist({pushed.z * rollover, 0.0f, -rollover * pushed.x});
            }
            // the ground under all wheels, by the first one's
            const float *const under = car.blend[flags[0] >> 8u & 31u];
            const auto average = [&](float b) { const float two = b + b, three = two + b; return contacts == 3u ? three * (1.0f / 3.0f) : b; };
            const float topSpeed = average(under[0]), driving = average(under[1]), braking = average(under[2]), sideways = average(under[3]);
            // UpdateOlderGearDirection
            const float squared = (speed.y * speed.y + speed.x * speed.x) + speed.z * speed.z;
            const bool still = !(squared > 1.0e-20f);
            strange = strange || (still && squared != 0.0f);
            const float fast = still ? 0.0f : quick::Root(still ? 1.0f : squared);
            if (!forced) reverse = fast < All(car.slipping).w ? Threshold < gateB : reverse & !(gateA > Threshold);
            v.engine.useLowSpeedGateB = reverse;
            // ApplyWheelSideTorques: two in front alike, two behind alike
            const float most = mostGrip * sideways;
            {
                const auto sideTorque = [&](float half) {
                    float wanted = middle.w * (speed.x + turn.y * half);
                    const float size = fabsf(wanted);
                    if (most < size) wanted = cfor::SignOfDriveSideForce(wanted) * (turning4.y * most + turning4.z * size);
                    return turning4.w * wanted;
                };
                const float ramp = !(steers.y < fast) ? SlowRamp(fast, steers.y) : 1.0f;
                const float front = sideTorque(turning4.x), assist = (reverse ? -1.0f : 1.0f) * ramp * steering * On(bySpeed.steer, kmh), whenSlipping = assist * steers.w;
                twist({0.0f, (front - ((slips & 1u) != 0u ? whenSlipping : assist)) * turning4.x, 0.0f});
                twist({0.0f, (front - ((slips & 2u) != 0u ? whenSlipping : assist)) * turning4.x, 0.0f});
                const float rear = sideTorque(-turning4.x) * -turning4.x;
                twist({0.0f, rear, 0.0f}); twist({0.0f, rear, 0.0f});
            }
            const float base = On(bySpeed.gear[0], kmh);
            float sidewards = fabsf(middle.w * speed.x);
            if (most < sidewards) sidewards = most;
            const float impulse = v.turbo.impulseScale;
            const float drives = (driving * gateA + (reverse ? -1.0f : 0.0f) * driving * gateB) + (boosted ? impulse : 0.0f);
            float pulled = (base - steers.z * sidewards * fabsf(steering) * On(bySpeed.slowDown, kmh)) * drives;
            if (forced) pulled = boosted ? base * impulse : 0.0f;
            const Four pulls = All(car.pulls), ends = All(car.ends);
            float opposing = 0.0f;
            const bool onwards = speed.z > 0.0f;
            if (onwards | ((speed.z < 0.0f) & forced)) {
                const float slope = pulls.y * speed.z;
                opposing = (onwards ? pulls.x + slope : pulls.x - slope) * (onwards ? gateB : gateA);
                const float cap = braking * (slid ? car.caps.y : car.caps.x);
                if (cap < opposing) { opposing = cap; slips = 15u; }
                if (!onwards) opposing = -opposing;
            }
            if (forced && fabsf(speed.z) < 1.0f) opposing *= fabsf(speed.z);
            float along = pulled - opposing;
            if (pulls.z * topSpeed < speed.z) along = -pulls.w;
            if (speed.z < -(ends.x * topSpeed)) along = pulls.w;
            const float ahead = along * slope.y, uphill = -ends.y * pull.z;
            strange = strange || (fabsf(uphill) < 1.0e-25f && uphill != 0.0f);
            push({0.0f, 0.0f, ahead});
            twist({-ahead * car.older.z, 0.0f, 0.0f});
            push({0.0f, 0.0f, quick::DivideBy(uphill, ends.z, ends.w)});
        }
    } else if (ground && !circles) {
        // ComputeModel6Ground without water and burnout
        const TwoFloats slope = [&]() -> TwoFloats {
            const float squared = pull.y * pull.y + pull.x * pull.x + pull.z * pull.z;
            const bool flat = !(1.0e-10f < squared) || (pull.y * pull.y > car.steep * squared && squared < 1.0e30f);
            if (flat) return {1.0f, 1.0f};
            return Slopes(configuration, pull.x, pull.y, pull.z);
        }();
        const bool spinning = phase == CSceneVehicleCarBurnoutPhase_TimedSpin;
        const float kmh = speed.z * 3.6f;
        TwoFloats spin{1.0f, 0.0f};
        if (spinning) spin = SpinGrip(car, configuration, tick - v.gearedDrive.burnoutStartTick, kmh);
        const float grip = spin.x;
        cx::SinCosResult wheelTurn{0.0f, 1.0f};
        if (steering != 0.0f) wheelTurn = WheelTurn(tuning.visual, steering, speed.z);   // (a zero of either sign: straight)
        std::uint32_t row = 0u;
#pragma unroll
        for (std::uint32_t step = 16u; step != 0u; step >>= 1u) row += kmh > car.speedBounds[row + step - 1u] ? step : 0u;
        const SpeedRow &bySpeed = car.speeds[row];
        const float mostGrip = On(bySpeed.grip, kmh);
        cfor::DirtSlide slide;
        if (speed.z > 6.0f && contacts == 4u && touched == 1u << static_cast<std::uint32_t>(EPlugSurfaceMaterialId_Dirt)) slide = SlideOnDirt(v, configuration, speed.x, speed.y, speed.z);
        static_assert(EPlugSurfaceMaterialId_Dirt == 6);
        const Four feedback = All(car.feedback);
        GmVec3 answer = {v.gearedDrive.scaledCurrentForce.x * -feedback.x, v.gearedDrive.scaledCurrentForce.y * -feedback.x, v.gearedDrive.scaledCurrentForce.z * -feedback.x};
        if (quick::Root(fmaxf(cdyn::detail::Dot(answer, answer), 1.0e-20f)) < feedback.y) answer = {0.0f, 0.0f, 0.0f};
        const auto place = [&](const GmVec3 &p) -> GmVec3 { return {((by.x * p.y + bx.x * p.x) + bz.x * p.z) + position.x, ((by.y * p.y + bx.y * p.x) + bz.y * p.z) + position.y, ((by.z * p.y + bx.z * p.x) + bz.z * p.z) + position.z}; };
        const Four middle = All(car.middle), damping = All(car.damping), sideways4 = All(car.sideways);
        GmVec3 center = place({middle.x, middle.y, middle.z});
        Keep(center.x); Keep(center.y); Keep(center.z);
        const auto turnBy = [&](const GmVec3 &w, const GmVec3 &point) -> GmVec3 {
            const GmVec3 p = place(point), r = {p.x - center.x, p.y - center.y, p.z - center.z};
            return {r.y * w.z - r.z * w.y, r.z * w.x - r.x * w.z, r.x * w.y - r.y * w.x};
        };
        const auto pushTurning = [&](const GmVec3 &w, const GmVec3 &t) { force = {w.x + force.x, force.y + w.y, force.z + w.z}; torque = {torque.x + t.x, torque.y + t.y, torque.z + t.z}; };
        const auto pushAt = [&](const GmVec3 &w, const GmVec3 &point) { pushTurning(w, turnBy(w, point)); };
        // (on dirt: worked out here and kept in memory, in loops as they stand; else the compiler does it ahead of the wheels for every car)
        GmVec3 dirtPush[2], dirtTurn[4];
        if (slide.pushes) {
#pragma unroll 1
            for (std::uint32_t w = 0u; w < 4u; ++w) {
                const GmVec3 by = toWorld(w < 2u ? slide.front : slide.rear);
                dirtPush[w >> 1u] = by; dirtTurn[w] = turnBy(by, cfacts::Wheel(configuration, w).forceApplicationPoint);
            }
        }
        // A push or turn along one axis. What the other two products would add is a zero, whose sign alone could count, and only in a sum that is itself a zero: the force
        // is never -0 (it begins with '+ 0.0f', and only two -0 add up to one); for the torque it is looked at below.
        const auto alongY = [&](float y) -> GmVec3 { return {by.x * y, by.y * y, by.z * y}; };
        const auto twist = [&](const GmVec3 &w) { torque = {torque.x + w.x, w.y + torque.y, w.z + torque.z}; };
        const float brakes = gateB > Threshold ? drive.lowSpeedBSlippingGripScale : 1.0f;
        std::uint32_t seldom = (spinning | slide.drags | slide.pushes) ? 1u : 0u;   // (a number: a truth kept over the loop would be made anew for every wheel)
        Keep(seldom);
        std::uint32_t slid = 0u, bit = 1u;
        AtWheel next = look(0u);
#pragma unroll 1
        for (std::uint32_t i = 0u; i < 4u; ++i, bit <<= 1u) {
            const AtWheel at = next;
            if (i != 3u) next = look(i + 1u);   // (asked for while this one is worked through)
            const Four its4 = All(car.atWheel[i]);
            const TwoFloats sprung = follow(i, its4.w, at.absorbed, at.replaced);
            const std::uint32_t what = marks >> i * 8u;
            if ((what & 1u) == 0u) continue;
            const float absorbed = sprung.x, along = sprung.y;
            const GmVec3 touched = at.point;
            GmVec3 normal = at.normal;
            const GmVec3 point = {its4.x, its4.y, its4.z};
            pushAt(alongY((springs.x - absorbed) * springs.z - springs.w * along), point);
            {
                const float squared = (normal.y * normal.y + normal.x * normal.x) + normal.z * normal.z;
                const bool longs = squared > 1.0e-10f;
                const float inverse = quick::InverseRoot(longs ? squared : 1.0f);
                normal.x = longs ? normal.x * inverse : normal.x; normal.y = longs ? normal.y * inverse : normal.y;
            }
            GmVec3 side = {normal.y, -normal.x, 0.0f};
            {
                const float squared = side.x * side.x + side.y * side.y;
                const bool longs = squared > 1.0e-10f;
                const float inverse = quick::InverseRoot(longs ? squared : 1.0f);
                side.x = longs ? side.x * inverse : 1.0f; side.y = longs ? side.y * inverse : 0.0f;
            }
            if (i < 2u) side = {wheelTurn.cosine * side.x, wheelTurn.cosine * side.y, -wheelTurn.sine};   // (without '+ cosine * 0': the sign of a zero in a push)
            const GmVec3 lever = {touched.x - middle.x, touched.y - middle.y, touched.z - middle.z};
            {
                const float about = -(lever.y * answer.z - lever.z * answer.y) * sideways4.x, along = -(lever.x * answer.y - lever.y * answer.x) * sideways4.y;
                twist({bx.x * about + bz.x * along, bx.y * about + bz.y * along, bx.z * about + bz.z * along});
            }
            const float damper = On<4u>(car.damper, quick::DivideBy((absorbed - damping.x) * damping.y, damping.z, damping.w));
            const bool slipping = (slips & bit) != 0u;
            const float maximum = car.blend[what >> 1u & 31u][3] * slope.x * mostGrip * (slipping ? drive.slippingSideFrictionScale : 1.0f) * (slipping ? brakes : 1.0f) * damper;
            float wanted = middle.w * (speed.x * side.x + speed.y * side.y + speed.z * side.z) * grip;
            const bool more = maximum < fabsf(wanted);
            const float less = sideways4.z * cfor::SignOfSideForce(wanted) * maximum + sideways4.w * wanted;
            wanted = more ? less : wanted;
            const std::uint32_t its = more ? bit : 0u;
            slips = (slips & ~bit) | its; slid |= its;
            if (seldom != 0u) {
                if (spinning) twist({bx.x * spin.y, bx.y * spin.y, bx.z * spin.y});
                // ApplyDirtSlide
                if (slide.drags) push({-0.1f * speed.x, -0.1f * speed.y, -0.1f * speed.z});
                if (slide.pushes) {   // (all of them are asked for before the first is needed)
                    const GmVec3 front = dirtPush[0], rear = dirtPush[1], turns[4] = {dirtTurn[0], dirtTurn[1], dirtTurn[2], dirtTurn[3]};
#pragma unroll
                    for (std::uint32_t w = 0u; w < 4u; ++w) if ((slips >> w & 1u) != 0u) pushTurning(w < 2u ? front : rear, turns[w]);
                }
            }
            push({side.x * wanted, side.y * wanted, side.z * wanted});
        }
        slides = slid != 0u;
        // the ground under all wheels, by the first one's
        const float *const under = car.blend[flags[0] >> 8u & 31u];
        const auto average = [&](float b) { const float two = b + b, three = two + b; return contacts == 3u ? three * (1.0f / 3.0f) : b; };
        const float topSpeed = average(under[0]), driving = average(under[1]), braking = average(under[2]), sideways = average(under[3]);
        if (both | spinning) {
            if (!forced && gateB > Threshold && gateA < Threshold && spinning) { v.gearedDrive.burnoutExitStartTick = tick; phase = CSceneVehicleCarBurnoutPhase_ExitFade; }
            if (both && speed.z < drive.burnout.donutSpeedLow && by.y > 0.75f) {
                phase = CSceneVehicleCarBurnoutPhase_TimedSpin; v.gearedDrive.wheelSpeedOverrideActive = true; v.gearedDrive.burnoutStartTick = tick;
            } else if (both && speed.z < drive.burnout.donutSpeedHigh && speed.z > drive.burnout.donutSpeedLow) {
                // Is the wheels' angle 1e-5 or more (a sine that small is the angle itself: every one near it was tried)? Then the car enters the circle, further
                // down: until then only this counts, that it is in no other phase.
                enters = !(fabsf(wheelTurn.sine) < 1.0e-5f); strange = strange || fabsf(steering) > 1.5f;   // (the inputs go to 1)
                if (enters) phase = CSceneVehicleCarBurnoutPhase_Inactive;
            }
        }
        // UpdateGearDirection
        const Four slipping4 = All(car.slipping), turning4 = All(car.turning), steers = All(car.steers);
        reverse = reverse | ((gateB > Threshold) & (speed.z < slipping4.w) & (fabsf(speed.x) < 2.0f));
        reverse = reverse & !((gateA > Threshold) & ((speed.z > 0.0f) | (fabsf(speed.x) > 2.0f)));
        { const bool idle = (gateA < Threshold) & (gateB < Threshold), falls = !((speed.z > 0.0f) | (fabsf(speed.z) < 2.0f)); reverse = idle ? falls : reverse; }
        reverse = reverse & !(((speed.z > 0.0f) & boosted) | (phase != CSceneVehicleCarBurnoutPhase_Inactive));
        v.engine.useLowSpeedGateB = reverse;
        const auto alongZ = [&](float z) -> GmVec3 { return {bz.x * z, bz.y * z, bz.z * z}; };
        twist(alongZ(-cfor::SignNonNegative(speed.x) * On<5u>(car.rollover, quick::Divide(speed.x * speed.x, fabsf(speed.z) + 1.0f) * 3.6f)));
        const float ramp = [&]() -> float {   // SteerAssistRamp
            const float fast = quick::Root(fmaxf(speed.x * speed.x + speed.y * speed.y + speed.z * speed.z, 1.0e-20f));
            return fast < 0.7f ? 0.0f : fast > steers.y ? 1.0f : SlowRamp(fast, steers.y);
        }();
        // how the wheels turn the car: two in front alike, two behind alike
        const float most = mostGrip * sideways;
        float limit = 0.0f, requested = 0.0f;
        const auto sideTorque = [&](float half) {
            float wanted = middle.w * (speed.x + turn.y * half);
            const float size = fabsf(wanted);
            const bool clips = size > most;
            const float clipped = cfor::SignOfDriveSideForce(wanted) * (turning4.y * most + turning4.z * size), limits = limit + most + most, requests = requested + size + size;
            limit = clips ? limits : limit; requested = clips ? requests : requested; wanted = clips ? clipped : wanted; sideSlips = sideSlips | clips;
            return turning4.w * wanted;
        };
        {
            const float front = sideTorque(turning4.x);
            float assist = ramp * steering * On(bySpeed.steer, kmh);
            if (reverse) assist = -assist;
            const float whenSlipping = assist * steers.w;
            const GmVec3 first = alongY((front - ((slips & 1u) != 0u ? whenSlipping : assist)) * turning4.x), second = alongY((front - ((slips & 2u) != 0u ? whenSlipping : assist)) * turning4.x);
            twist(first); twist(second);
            const GmVec3 rear = alongY(sideTorque(-turning4.x) * -turning4.x);
            twist(rear); twist(rear);
        }
        if ((torque.x == 0.0f) | (torque.y == 0.0f) | (torque.z == 0.0f)) {   // (rare) the zeros left out above: turns along the car's up and ahead have added one with the sign of each axis' part
            const float turning = car.zoneAngular * angularDamping;
            const auto sign = [&](float &sum, float first, float x, float y, float z) {
                if (sum != 0.0f) return;
                if ((__float_as_uint(first) & __float_as_uint(x) & __float_as_uint(y) & __float_as_uint(z)) >> 31u != 0u) strange = true;   // (-0 if all the others were -0 too)
                else sum = 0.0f;
            };
            sign(torque.x, angular.x * turning, bx.x, by.x, bz.x); sign(torque.y, angular.y * turning, bx.y, by.y, bz.y); sign(torque.z, angular.z * turning, bx.z, by.z, bz.z);
        }
        if (sideSlips) v.slipMemory.lastTick = tick;
        const bool slipsMore = limit > Epsilon;
        const float skids = 1.0f - cfor::ClampZeroOne(quick::DivideBy(quick::Divide(requested - limit, slipsMore ? limit : 1.0f), slipping4.x, slipping4.y)), mix = slipsMore ? skids : 1.0f;
        const float slippingPull = slipping4.z * On(bySpeed.slipping, kmh), gearPull = On(reverse ? bySpeed.gear[1] : bySpeed.gear[0], kmh);
        const float drawn = (1.0f - mix) * slippingPull + gearPull * mix, blended = engineState == CSceneVehicleCarEngineControlState_GearShift ? 0.0f : drawn;
        const float boost = gearPull * v.turbo.impulseScale, turbo = boosted ? boost : 0.0f;
        const float slowdown = steers.z * fabsf(steering) * (AnyCar ? On(bySpeed.slowDown, kmh) : bySpeed.slowDown.value) * (reverse ? -1.0f : 1.0f);
        TwoFloats burning{0.0f, 1.0f};
        if (phase != CSceneVehicleCarBurnoutPhase_Inactive) { const bool spins = phase == CSceneVehicleCarBurnoutPhase_TimedSpin; burning = SpinDrive(configuration, spins, tick - (spins ? v.gearedDrive.burnoutStartTick : v.gearedDrive.burnoutExitStartTick)); }
        float pushed = burning.x + burning.y * (turbo + (gateA * driving + (reverse ? -1.0f : 0.0f) * driving * gateB) * blended) - slowdown;
        if (forced) pushed = turbo;
        const Four pulls = All(car.pulls), ends = All(car.ends);
        float opposing = 0.0f;
        const bool onwards = speed.z > 0.0f;
        if (onwards | ((speed.z < 0.0f) & (gateA > Threshold))) {
            if (!onwards && !forced && drive.burnout.reverseForceThreshold < -pushed * tuning.feedback.forceDivisor * speed.z && by.y > 0.75f) {
                v.gearedDrive.burnoutStartTick = tick;
                phase = CSceneVehicleCarBurnoutPhase_TimedSpin;
                v.gearedDrive.wheelSpeedOverrideActive = true;
            }
            float holding = 1.0f;
#pragma unroll
            for (std::uint32_t i = 0u; i < 4u; ++i) holding = (slips >> i & 1u) != 0u ? holding * drive.perSlippingWheelAccelScale : holding;
            const float slope = pulls.y * speed.z;
            opposing = (onwards ? pulls.x + slope : pulls.x - slope) * (onwards ? gateB : gateA) * holding;
            const float cap = braking * (&car.caps.x)[(slides ? 1u : 0u) + (onwards ? 0u : 2u)];
            if (cap < opposing) { opposing = cap; slips = 15u; sideSlips = true; }
        }
        float ahead = pushed - cfor::SignNonNegative(speed.z) * opposing;
        {
            const float held = (ahead < 0.0f ? ahead : -0.0f) - pulls.w; ahead = speed.z > pulls.z * topSpeed ? held : ahead;   // (-0 less x is -x)
            const float eased = (ahead > 0.0f ? ahead : -0.0f) + pulls.w; ahead = speed.z < -ends.x * topSpeed ? eased : ahead;
        }
        const float uphill = -ends.y * pull.z;
        strange = strange || (fabsf(uphill) < 1.0e-25f && uphill != 0.0f);
        const GmVec3 first = alongZ(ahead * slope.y), second = alongZ(quick::DivideBy(uphill, ends.z, ends.w));
        force = {force.x + first.x, first.y + force.y, first.z + force.z};
        force = {force.x + second.x, second.y + force.y, second.z + force.z};
    } else {
#pragma unroll MoveUnroll
        for (std::uint32_t i = 0u; i < 4u; ++i) { const float along = follow(i, car.atWheel[i].w, wheels[i].realTime.damperAbsorb, wheels[i].realTime.maxReplacementY).y; if (circles) wheels[i].realTime.damperVelocity = along; }
        if (phase == CSceneVehicleCarBurnoutPhase_TimedSpin) { v.gearedDrive.burnoutExitStartTick = tick; phase = CSceneVehicleCarBurnoutPhase_ExitFade; }
    }
    strange = strange | (faintest < (0x15f79688u << 1u) - 1u);   // (1e-25)
    if (circles | enters) {
        current.force = force; current.torque = torque;
        Circle(state, whole, speed, turn, ground, enters);
        phase = phaseStored = v.gearedDrive.burnoutPhase;
        if (circles) {
            force = current.force; torque = current.torque; sideSlips = slipped;
            slips = (wheels[0].realTime.slipping ? 1u : 0u) | (wheels[1].realTime.slipping ? 2u : 0u) | (wheels[2].realTime.slipping ? 4u : 0u) | (wheels[3].realTime.slipping ? 8u : 0u);
        }
    }
    if constexpr (!Lateral) if (sideSlips != slipped) v.slipMemory.active = sideSlips;
    // UpdateAirControl
    if (ground) {   // it only remembers
        v.airControl.memoryTick = tick; v.airControl.memoryAngular = turn;
        static_assert(EPlugSurfaceMaterialId_Concrete == 0);
        if ((touched & 0x64000080u) != 0u) { TouchTurbo(state, configuration, tick); boosted = v.turbo.type != CSceneVehicleCar::ETurboType_Inactive; }
    } else {
        GmVec3 twisting = {-turn.x, -turn.y, -turn.z};
        if (v.airControl.refreshMemory) {
            v.airControl.memoryAngular = turn;
        } else if (tick - v.airControl.memoryTick < tuning.bodyAirResponse.airControlMemoryTickWindow) {
            const float wanted = wantedSteering, was = v.airControl.memoryAngular.y;
            const bool against = (Epsilon < wanted && was < 0.0f) || (wanted < -Epsilon && 0.0f < was);
            const bool strong = against ? tuning.bodyAirResponse.airControlYSwitchThreshold < fabsf(turn.y) : (Epsilon < wanted && 0.0f < was) || (wanted < -Epsilon && was < 0.0f);
            const float nowY = against && !strong ? was : turn.y, nowX = !Lateral && Epsilon < gateB && 0.0f < v.airControl.memoryAngular.x ? 0.0f : turn.x;
            v.airControl.memoryAngular.y = nowY; if constexpr (!Lateral) v.airControl.memoryAngular.x = nowX;
            if (strong) twisting = {twisting.x * 3.0f, twisting.y * 3.0f, 3.0f * twisting.z};
            twisting.z *= AnyCar && (any->curves & 20u) != 0u ? ((any->curves & 16u) != 0u ? On(car.longAir, fabsf(turn.z)) : AnyCurve(whole, HipTuningCurveId::AirControlZScale, fabsf(turn.z))) : car.airZScale;
            angular = toWorld({nowX, nowY, turn.z});
        }
        const float length = quick::Root(fmaxf(twisting.z * twisting.z + (twisting.x * twisting.x + twisting.y * twisting.y), 1.0e-20f));
        if (length >= Epsilon) {
            const float inverse = quick::Inverse(length), size = tuning.bodyAirResponse.airTorqueQuadraticCoef * length * length + length * tuning.bodyAirResponse.airTorqueLinearCoef;
            const GmVec3 w = toWorld({size * (inverse * twisting.x), inverse * twisting.y * size, size * (inverse * twisting.z)});
            torque = {torque.x + w.x, w.y + torque.y, w.z + torque.z};
        }
    }
    const GmQuat q = current.rotationQuat; const GmMat3 inverseInertia = current.inverseInertiaWorld;   // (asked for early)
    if (phase != phaseStored) v.gearedDrive.burnoutPhase = static_cast<CSceneVehicleCarBurnoutPhase>(phase);
    if (boosted && tick > v.turbo.endTick) v.turbo.type = CSceneVehicleCar::ETurboType_Inactive;
    {
        const GmVec3 local = toCar(force); const Four feedback = All(car.feedback);
        v.gearedDrive.scaledCurrentForce = {local.x * feedback.z, feedback.z * local.y, local.z * feedback.z};
    }
    // ClearContactScratch, and which wheels slip
    static_assert(EPlugSurfaceMaterialId_Concrete == 0);
#pragma unroll MoveUnroll
    for (std::uint32_t i = 0u; i < 4u; ++i) StoreFlags(wheels[i].realTime, (slips >> i & 1u) << 16u);
    v.contacts.bodyContactPresent = false; v.airControl.refreshMemory = false; v.contacts.lateralSlowDownContactActive = false;
    // dynamics::IntegrateStep
    {
        const Four its4 = All(car.body);   // the inertia's diagonal, 1 by the mass
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)   // (a script may have set a speed that counts for this step alone)
        const GmVec3 once = current.linearCorrectionSpeed;
        GmVec3 there = {(linear.x * dt + position.x) + once.x * dt, (position.y + linear.y * dt) + once.y * dt, (position.z + linear.z * dt) + once.z * dt};
        if ((__float_as_uint(once.x) | __float_as_uint(once.y) | __float_as_uint(once.z)) != 0u) current.linearCorrectionSpeed = {};
#else
        GmVec3 there = {(linear.x * dt + position.x) + 0.0f, (position.y + linear.y * dt) + 0.0f, (position.z + linear.z * dt) + 0.0f};
#endif
        current.linearSpeed = {linear.x + force.x * its4.w * dt, linear.y + force.y * its4.w * dt, linear.z + dt * (force.z * its4.w)};
        const GmVec3 faster = cdyn::detail::Transform(inverseInertia, torque);
        GmMat3 turned = rotation;
        if (1.0e-10f < (angular.y * angular.y + angular.x * angular.x) + angular.z * angular.z) {
            GmQuat to;
            to.w = ((-angular.x * q.x - angular.y * q.y) - q.z * angular.z) * 0.5f * dt + q.w;
            to.x = ((q.w * angular.x + angular.y * q.z) - q.y * angular.z) * 0.5f * dt + q.x;
            to.y = ((angular.y * q.w - q.z * angular.x) + angular.z * q.x) * 0.5f * dt + q.y;
            to.z = dt * (((q.y * angular.x - angular.y * q.x) + q.w * angular.z) * 0.5f) + q.z;
            {
                const float squared = ((to.x * to.x + to.w * to.w) + to.y * to.y) + to.z * to.z;
                strange = strange || !(squared > 1.0e-10f && squared < 1.0e10f);
                const float inverse = quick::InverseRoot(squared);
                to = {to.w * inverse, to.x * inverse, to.y * inverse, to.z * inverse};
            }
            current.rotationQuat = to;
            turned = cdyn::detail::MatrixFromQuaternion(to);
            current.rotation = turned;
            const GmVec3 old = cdyn::detail::Transform(rotation, car.center), now = cdyn::detail::Transform(turned, car.center);
            there = {there.x - (now.x - old.x), there.y - (now.y - old.y), there.z - (now.z - old.z)};
        }
        current.position = there;
        GmVec3 after = {angular.x + faster.x * dt, angular.y + faster.y * dt, angular.z + dt * faster.z};
        const float squared = (after.y * after.y + after.x * after.x) + after.z * after.z;
        if (car.feedback.w < squared) {
            strange = strange || !(squared < 1.0e25f);
            const float scale = quick::Divide(car.mostTurn, quick::Root(squared));
            after = {after.x * scale, scale * after.y, scale * after.z};
        }
        current.angularSpeed = after;
        // Compose(Compose(Transpose(turned), car.inertia), turned), for an inertia that has only its diagonal: the products with zeros count only where a sum is one
        const auto line = [&](float x, float y, float z) { return cdyn::detail::Transform(turned, {x * its4.x, y * its4.y, z * its4.z}); };
        GmMat3 inertia = {line(turned.basisX.x, turned.basisY.x, turned.basisZ.x), line(turned.basisX.y, turned.basisY.y, turned.basisZ.y), line(turned.basisX.z, turned.basisY.z, turned.basisZ.z)};
        if (inertia.basisX.y == 0.0f || inertia.basisX.z == 0.0f || inertia.basisY.z == 0.0f) inertia = cdyn::detail::Compose(cdyn::detail::Compose(cdyn::detail::Transpose(turned), car.inertia), turned);
        current.inverseInertiaWorld = inertia;
    }
    return !strange;
}

// (one way more in a kernel that knows other cars than Stadium's: out of line)
template <typename State>
__device__ __noinline__ bool MoveOlderCar(const Drive &car, const GmVec3 gravity, const HipPackedStaticConfigurationHeader *configuration, State &state, HipCarKept &kept, float dt, bool newTick, const AnyShapes *any, const HipPackedStaticConfigurationHeader *whole, bool closely) {
    return MoveCarAs<true>(car, gravity, configuration, state, kept, dt, newTick, any, whole, true, closely);
}
template <typename State>
__device__ __forceinline__ bool MoveCar(const Drive &car, const GmVec3 &gravity, const HipPackedStaticConfigurationHeader *configuration, State &state, HipCarKept &kept, float dt, bool newTick, const AnyShapes *any = nullptr, const HipPackedStaticConfigurationHeader *whole = nullptr, bool goes = true, bool closely = false) {
    if constexpr (AnyCar) {
        if (car.covered == LateralCar) {
            if (!goes) return true;
            HipCarKept its = kept;   // (only a copy has an address)
            const bool moved = MoveOlderCar(car, gravity, configuration, state, its, dt, newTick, any, whole, closely);
            kept = its;
            return moved;
        }
    }
    return MoveCarAs<false>(car, gravity, configuration, state, kept, dt, newTick, any, whole, goes, closely);
}

// The car's sets of numbers with race clips in the constant memory: where they are, in bytes from the core's Drive on.
struct ClipCars { std::uint32_t headers, stride, table, bodies; };   // (table: for each set and body where its Drive is, 0: none; 0: there are none)
// Which of them a car has for the tick: its header, its Drive and its Answer, in the same bytes. Drive 0: none is just this one (MoveCar goes the general
// way then, the Drive there says so); answer 0: the forces may change the body yet.
struct ClipCar { std::uint32_t header, drive, answer; };
template <typename State>
__device__ __forceinline__ ClipCar FindClipCar(const char *base, const ClipCars &cars, const State &state) {
    const std::uint32_t setup = state.raceClips.setup, *const table = reinterpret_cast<const std::uint32_t *>(base + cars.table) + setup * cars.bodies;
    const auto &p = state.body.parameters; const auto &later = state.body.physicalParameters;
    ClipCar r{cars.headers + setup * cars.stride, 0u, 0u};
    // (all that it is compared with is asked for at once)
    const float mass = p.mass, cap = state.vehicle.linearSpeedCap, half = state.vehicle.gearedDrive.wheelLongitudinalSpan * 0.5f, damping = later.physicalResponseCoefA, massLater = later.mass;
    const GmVec3 center = p.localCenterOfMass, centerLater = later.localCenterOfMass; const GmMat3 inertia = p.bodyInertiaLike, inertiaLater = later.impulseInertia;
    const auto same = [](const GmVec3 &a, const GmVec3 &b) { return (a.x == b.x) & (a.y == b.y) & (a.z == b.z); };
    const auto alike = [&](const GmMat3 &a, const GmMat3 &b) { return same(a.basisX, b.basisX) & same(a.basisY, b.basisY) & same(a.basisZ, b.basisZ); };
    const bool stays = (mass == massLater) & same(center, centerLater) & alike(inertia, inertiaLater);
#pragma unroll 1
    for (std::uint32_t body = 0u; body < cars.bodies; ++body) {
        const std::uint32_t at = table[body];
        const Drive &car = *reinterpret_cast<const Drive *>(base + at);
        if ((at != 0u) & (mass == car.mass) & (damping == car.turnDamping) & (cap == car.cap) & (half == car.halfSpan) & same(center, car.center) & alike(inertia, car.inertia)) { r.drive = at; break; }
    }
    if (r.drive != 0u && stays) r.answer = r.drive + static_cast<std::uint32_t>(offsetof(Drive, answer));
    return r;
}

// The same for a car whose numbers race clips change: which of MakeClipDrives' it drives by is looked up as a tick begins ('its': none
// has just this body, null).
template <typename State>
__device__ __noinline__ bool MoveClipCar(const Drive *cars, std::uint32_t bodies, const HipPackedStaticConfigurationHeader *first, const AnyShapes *any, State &state, HipCarKept &kept, const Drive *&its, float dt, bool newTick) {
    const std::uint32_t setup = state.raceClips.setup;
    if (newTick) {
        const auto &p = state.body.parameters;
        const auto same = [](const GmVec3 &a, const GmVec3 &b) { return a.x == b.x && a.y == b.y && a.z == b.z; };
        its = nullptr;
        for (std::uint32_t body = 0u; body < bodies; ++body) {
            const Drive &car = cars[setup * bodies + body];
            if (p.mass == car.mass && state.body.physicalParameters.physicalResponseCoefA == car.turnDamping && state.vehicle.linearSpeedCap == car.cap && state.vehicle.gearedDrive.wheelLongitudinalSpan * 0.5f == car.halfSpan && same(p.localCenterOfMass, car.center) &&
                same(p.bodyInertiaLike.basisX, car.inertia.basisX) && same(p.bodyInertiaLike.basisY, car.inertia.basisY) && same(p.bodyInertiaLike.basisZ, car.inertia.basisZ)) { its = &car; break; }
        }
    }
    if (its == nullptr) return MoveAnyCar<false>(state, first + setup, kept, dt, newTick);
    return MoveCar(*its, first[setup].raceClips.gravityVaries != 0u ? state.raceClips.gravity : its->gravity, first + setup, state, kept, dt, newTick, any, first + setup);
}
}  // namespace nearlist
