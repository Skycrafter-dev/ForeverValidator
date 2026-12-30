// The forces on a car and the step that its body then makes (physics::ForcePass<true, GearedDriveWater, false> and dynamics::PreCollision),
// written for the search core: the same operations in the same order, but what a car reads is loaded once, stays in registers and is stored
// once, the curves are looked up with one search for all that go by the speed, and what hardly ever happens (a burnout, water, special
// contacts, a car that is held) takes the general functions out of line.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>
#include "simulation/backends/cuda/cuda_physics_step.cuh"
#include "simulation/backends/cuda/core/respond.cuh"
#ifndef MOVE_UNROLL
#define MOVE_UNROLL 4
#endif
namespace nearlist {
constexpr int MoveUnroll = MOVE_UNROLL;
namespace cveh = forevervalidator::simulation::cuda::vehicle;
namespace cfor = forevervalidator::simulation::cuda::vehicle::force_detail;
namespace cdyn = forevervalidator::simulation::cuda::dynamics;

// What of the car's configuration is worth another form: made by the host, the same for all cars of a search, in constant memory.
struct Stretch { float position, span, value, next; };   // span 0: the value all along
struct SpeedRow { Stretch grip, steer, slipping, gear[2]; float slowDown, unused; };
struct SmallCurve { float bounds[6], unused[2]; Stretch at[7]; };
struct Drive {
    float speedBounds[31]; float unused;
    SpeedRow speeds[32];
    SmallCurve damper, rollover, sideSlow, burnout;
    float ratio[8], up[8], down[8];
    float blend[32][4];                 // by the number of the ground's material
    std::uint32_t fake, missing;        // (one bit a material)
    GmVec3 gravity, center; GmMat3 inertia;
    float inverseMass, mass, inverseFeedback, airZScale, cap, mostTurn, halfSpan, reverseBelow;
    GmBoxAligned waterBox; float waterHeight;
    std::uint32_t covered;              // 0: such a car is not driven here
};

inline bool MakeStretch(const CudaPackedStaticConfigurationHeader &h, CudaTuningCurveId id, std::vector<float> &bounds, std::vector<Stretch> &at) {
    const auto &c = h.tuning.curves[static_cast<std::size_t>(id)];
    const auto *k = reinterpret_cast<const CudaTuningCurveKey *>(reinterpret_cast<const char *>(&h) + h.curveKeys.offset) + c.firstKey;
    const std::uint32_t n = c.keyCount;
    bounds.clear(); at.clear();
    if (n == 0u || n > 16u) return false;
    for (std::uint32_t i = 0u; i < n; ++i) if (!std::isfinite(k[i].position) || !std::isfinite(k[i].value)) return false;
    at.push_back({0.0f, 0.0f, k[0].value, 0.0f});
    if (n == 1u) return true;
    if ((c.reserved & CudaTuningCurvePositionsNondecreasing) == 0u) return false;
    const bool steps = c.interpolation == static_cast<std::uint32_t>(ReplayTuningCurveInterpolation::Constant);
    bounds.push_back(std::nextafterf(k[0].position - 1.0e-5f, -INFINITY));   // (>= the limit)
    for (std::uint32_t i = 1u; i < n; ++i) {
        const float span = k[i].position - k[i - 1u].position;
        if (!(span >= 1.0e-5f)) return false;
        at.push_back({k[i - 1u].position, steps ? 0.0f : span, k[i - 1u].value, k[i].value});
        bounds.push_back(k[i].position + 1.0e-5f);
    }
    at.push_back({0.0f, 0.0f, k[n - 1u].value, 0.0f});
    for (std::size_t i = 1u; i < bounds.size(); ++i) if (!(bounds[i - 1u] <= bounds[i])) return false;
    return true;
}
inline bool MakeSmall(const CudaPackedStaticConfigurationHeader &h, CudaTuningCurveId id, SmallCurve &to) {
    std::vector<float> bounds; std::vector<Stretch> at;
    if (!MakeStretch(h, id, bounds, at) || bounds.size() > 6u) return false;
    for (std::size_t i = 0u; i < 6u; ++i) to.bounds[i] = i < bounds.size() ? bounds[i] : INFINITY;
    for (std::size_t i = 0u; i < 7u; ++i) to.at[i] = i < at.size() ? at[i] : at.back();
    return true;
}
inline bool MakeDriveInto(const CudaPackedStaticConfigurationHeader &h, const CudaCandidatePhysicsState &start, Drive &d) {
    const auto *base = reinterpret_cast<const char *>(&h);
    const auto &t = h.tuning; const auto &g = t.gearedDrive; const auto &p = start.body.parameters; const auto &v = start.vehicle;
    if (t.wheelForceMode != static_cast<std::uint32_t>(CSceneVehicleCarWheelForceMode_FollowAbsorbWithImpulse) || t.handlingModel != static_cast<std::uint32_t>(CSceneVehicleCarHandlingModel_GearedDrive)) return false;
    if (h.forceFields.count != 1u || v.wheels.count != 4u) return false;
    const auto &field = *reinterpret_cast<const CudaForceField *>(base + h.forceFields.offset);
    if (field.type != CudaForceFieldType::Uniform || start.body.dynamicType != static_cast<std::uint32_t>(CHmsDyna::EDynamicType_FullAngularDynamics) || !start.body.maxAngularSpeed.present) return false;
    if (!(g.lateralForceScale >= 0.0f) || !(t.feedback.forceDivisor > 0.0f) || !(t.steering.slewRate > 0.0f) || !(t.visual.wheelSpeedBase >= 1.0e-5f) || !(t.visual.wheelSpeedScale >= 0.0f)) return false;
    if (!(v.water.boxLocal.halfExtents.x >= 0.0f) || !(p.mass > 0.0f) || !(t.suspension.damperModulationMinAbsorb != t.suspension.damperModulationMaxAbsorb)) return false;
    d.gravity = field.vector; d.center = p.localCenterOfMass; d.inertia = p.bodyInertiaLike; d.mass = p.mass; d.inverseMass = 1.0f / p.mass; d.inverseFeedback = 1.0f / t.feedback.forceDivisor;
    d.cap = v.linearSpeedCap; d.mostTurn = start.body.maxAngularSpeed.value; d.halfSpan = v.gearedDrive.wheelLongitudinalSpan * 0.5f; d.reverseBelow = v.reverseGearSpeedThreshold;
    d.waterBox = v.water.boxLocal; d.waterHeight = h.water.present ? h.water.surfaceHeight : -INFINITY;
    if (!(d.cap > 0.0f)) return false;
    const auto *wheels = reinterpret_cast<const VehicleWheelDefinition *>(&h.wheels.wheels);
    for (std::uint32_t i = 0u; i < 4u; ++i) if ((wheels[i].axle == VehicleWheelAxle::Front) != (i < 2u) || !wheels[i].killsLateralSpeedOnContact) return false;
    // the curves by speed: one list of bounds for all
    const CudaTuningCurveId ids[6] = {CudaTuningCurveId::MaxSideFrictionFromSpeed, CudaTuningCurveId::SteeringDriveTorqueFromSpeed, CudaTuningCurveId::SlipResponseSlippingAccelFromSpeed,
                                      CudaTuningCurveId::SlipResponseAccelFromSpeed, CudaTuningCurveId::ReverseGearAccelFromSpeed, CudaTuningCurveId::SteerSlowDownFromSpeed};
    std::vector<float> bounds[6], all; std::vector<Stretch> at[6];
    for (std::uint32_t c = 0u; c < 6u; ++c) { if (!MakeStretch(h, ids[c], bounds[c], at[c])) return false; all.insert(all.end(), bounds[c].begin(), bounds[c].end()); }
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
        if (s[5].span != 0.0f) return false;   // (this one has steps)
        d.speeds[r] = {s[0], s[1], s[2], {s[3], s[4]}, s[5].value, 0.0f};
    }
    if (!MakeSmall(h, CudaTuningCurveId::SuspensionDamperAbsorbModulation, d.damper) || !MakeSmall(h, CudaTuningCurveId::BurnoutRolloverLateralFromSpeedRatio, d.rollover) || !MakeSmall(h, CudaTuningCurveId::LateralContactSlowDownFromSpeed, d.sideSlow) || !MakeSmall(h, CudaTuningCurveId::BurnoutRolloverFromSpeed, d.burnout)) return false;
    SmallCurve air; if (!MakeSmall(h, CudaTuningCurveId::AirControlZScale, air) || std::isfinite(air.bounds[0])) return false;
    d.airZScale = air.at[0].value;
    const auto *values = reinterpret_cast<const float *>(base + h.transmissionValues.offset);
    const auto fill = [&](CudaTransmissionArrayId id, float *to) { const auto &a = g.transmissionArrays[static_cast<std::size_t>(id)]; for (std::uint32_t i = 0u; i < 8u; ++i) to[i] = i < a.valueCount ? values[a.firstValue + i] : 0.0f; };
    fill(CudaTransmissionArrayId::GearSpeedRatio, d.ratio); fill(CudaTransmissionArrayId::UpshiftThreshold, d.up); fill(CudaTransmissionArrayId::DownshiftThreshold, d.down);
    float bias[8]; fill(CudaTransmissionArrayId::TargetInputBias, bias);
    if (!std::isfinite(bias[0]) || !std::isfinite(bias[1]) || !(d.ratio[0] >= 0.0f) || !(d.ratio[1] >= 0.0f)) return false;
    const auto *remap = reinterpret_cast<const std::uint32_t *>(base + h.materialIndexByNaturalId.offset);
    const auto *materials = reinterpret_cast<const VehicleMaterialDefinition *>(base + h.materials.offset);
    d.fake = 0u; d.missing = 0u;
    for (std::uint32_t i = 0u; i < 32u; ++i) {
        if (i >= h.materialIndexByNaturalId.count || remap[i] >= h.materials.count) { d.missing |= 1u << i; continue; }
        const auto &m = materials[remap[i]];
        d.blend[i][0] = m.blendableValues.x; d.blend[i][1] = m.blendableValues.y; d.blend[i][2] = m.blendableValues.z; d.blend[i][3] = m.blendableValues.w;
        if (m.usesFakeContactTexture && h.fakeContactTextureRgb.count != 0u) d.fake |= 1u << i;
    }
    if ((d.missing & 1u) != 0u) return false;
    d.covered = 1u;
    return true;
}
inline Drive MakeDrive(const void *configuration, const CudaCandidatePhysicsState &start) {
    static Drive none; Drive d = none;
    if (!MakeDriveInto(*static_cast<const CudaPackedStaticConfigurationHeader *>(configuration), start, d)) d.covered = 0u;
    return d;
}
// With race clips: one for each set of the car's numbers.
inline std::vector<Drive> MakeClipDrives(const void *configuration, const CudaCandidatePhysicsState &start) {
    const auto *first = static_cast<const CudaPackedStaticConfigurationHeader *>(configuration);
    bool good = true;
    std::vector<Drive> all;
    for (std::uint32_t setup = 0u; setup < std::max(first->raceClips.setupCount, 1u); ++setup) {
        const auto &h = first[setup];
        good = good && h.dynaParameters.mass > 0.0f && h.linearSpeedCap > 0.0f && h.car == first->car;
        all.push_back(MakeDrive(&h, start));
    }
    for (Drive &d : all) if (!good) d.covered = 0u;
    return all;
}

__device__ __forceinline__ float On(const Stretch &s, float input) {
    const bool flat = s.span == 0.0f;
    const float blend = cx::Divide(input - s.position, flat ? 1.0f : s.span), between = (1.0f - blend) * s.value + blend * s.next;
    return flat ? s.value : between;
}
__device__ __forceinline__ float On(const SmallCurve &curve, float input) {
    std::uint32_t at = 0u;
#pragma unroll
    for (std::uint32_t i = 0u; i < 6u; ++i) at += input > curve.bounds[i] ? 1u : 0u;
    return On(curve.at[at], input);
}

// What the forces do not do themselves.
struct NoSums { std::uint32_t replacementOverflowCount; float replacementSumX, replacementSumY, replacementSumZ; };
template <typename State>
__device__ __noinline__ bool MoveAnyCar(State &state, const CudaPackedStaticConfigurationHeader *configuration, CudaCarKept &kept, float dt, bool newTick) {
#if defined(FOREVERVALIDATOR_CORE_WIDE)   // (the other cars' way too)
    constexpr auto Handling = CudaHandlingSpecialization::Generic;
#else
    constexpr auto Handling = CudaHandlingSpecialization::GearedDriveWater;
#endif
    if (forevervalidator::simulation::cuda::physics::ForcePass<true, Handling, false>(state, configuration, dt, newTick, &kept) != cveh::ForceStatus::Success) return false;
    NoSums sums;
    cdyn::PreCollision<true>(state.body, sums, dt);
    return true;
}
template <typename State>
__device__ __noinline__ void TouchFakeGround(State &state, const CudaPackedStaticConfigurationHeader *configuration) { cfor::CreateFakeContacts<false>(state, configuration); }
template <typename State>
__device__ __noinline__ void TouchTurbo(State &state, const CudaPackedStaticConfigurationHeader *configuration, std::uint32_t tick) { cfor::ProcessTurboContacts(state.vehicle, configuration, tick); }
struct TwoFloats { float x, y; };
template <typename = void>
__device__ __noinline__ TwoFloats Slopes(const CudaPackedStaticConfigurationHeader *configuration, float x, float y, float z) {
    TwoFloats r{1.0f, 1.0f};
    cfor::SlopeAdherence(configuration, {x, y, z}, r.x, r.y);
    return r;
}

// Whether the car is in water (WaterAcceptsRegion), once its box reaches below the surface.
template <typename State>
__device__ __noinline__ bool InWater(const State &state, const CudaPackedStaticConfigurationHeader *configuration) { GmBoxAligned box; return cfor::WaterAcceptsRegion(state, configuration, box); }
// What a burnout does to the grip (x), and to the drive: x more, y times as much.
__device__ __noinline__ static float SpinGrip(const CudaPackedStaticConfigurationHeader *configuration, std::uint32_t since) {
    const auto &b = configuration->tuning.gearedDrive.burnout;
    return cfor::BurnoutFade(b.sideForceFadeScale, cx::Cos(cfor::BurnoutPhase(since, b.durationTicks * 2u)));
}
__device__ __noinline__ static TwoFloats SpinDrive(const CudaPackedStaticConfigurationHeader *configuration, bool spins, std::uint32_t since) {
    const auto &b = configuration->tuning.gearedDrive.burnout;
    const float fade = cfor::BurnoutFade(spins ? b.driveFadeScale : b.exitAccelFadeScale, cx::Sin(cfor::BurnoutPhase(since, spins ? b.durationTicks : b.exitDurationTicks)));
    const float delta = cx::FromUnsignedInteger(spins ? 0u : since / b.exitDurationTicks) - 1.0f;
    return {spins ? 0.0f : delta * delta * b.exitBonusAccelScale, fade};
}

// The engine (IntegrateGearedEngine) in registers.
struct Engine { float memory, most, slipScale, cooldown; int gear; std::uint32_t state; bool reverse, spins; };
__device__ __forceinline__ void RunEngine(const Drive &car, const ReplayVehicleEngineInputTuning &rates, Engine &e, bool active, bool airborne, bool slips, float speed, float dt) {
    if (0.0f < e.cooldown) e.cooldown -= dt;
    if (airborne || 0.0f < e.cooldown) {
        e.memory = active ? rates.airborneInputRise * dt + e.memory : e.memory - rates.airborneInputFall * dt;
    } else {
        constexpr std::uint32_t Steady = CSceneVehicleCarEngineControlState_Steady, Shift = CSceneVehicleCarEngineControlState_GearShift, Forward = CSceneVehicleCarEngineControlState_ForwardTransition,
                                Reverse = CSceneVehicleCarEngineControlState_ReverseTransition, Hold = CSceneVehicleCarEngineControlState_BurnoutHold;
        if (e.spins && e.gear != 0) e.state = Hold;
        else if (e.state == Hold) e.state = Steady;
        const bool holds = e.state == Hold;
        const bool turns = e.state == Forward || e.state == Reverse;
        const float byInput = e.slipScale < cveh::detail::SlipRpmScaleMaximum ? (cveh::detail::SlipRpmScaleMaximum - e.slipScale) * cveh::detail::SlipRpmScaleApproachRate * dt + e.slipScale : cveh::detail::SlipRpmScaleMaximum;
        e.slipScale = holds ? cveh::detail::SlipRpmScaleMaximum : !turns && slips && active ? byInput : 1.0f;
        const std::uint32_t geared = turns ? (e.state == Forward ? 1u : 0u) : e.gear > 0 ? static_cast<std::uint32_t>(e.gear) & 7u : 0u;
        float target = fabsf(speed * e.slipScale) * car.ratio[geared];
        if (!turns && e.reverse == (e.gear != 0)) target = 0.0f;
        if (holds) target = e.most;
        const bool outside = e.state == Forward ? rates.forwardTransitionSpeedHigh < speed || speed < rates.forwardTransitionSpeedLow : speed < rates.reverseTransitionSpeedLow || rates.reverseTransitionSpeedHigh < speed;
        const bool falls = turns ? outside || !active : !(e.memory < target);
        const float fall = turns || !active ? rates.groundInputFall : !slips || e.spins ? rates.groundInputBrake : rates.airborneInputFall;
        const float rise = turns ? rates.transitionInputRise : rates.groundInputRise;
        const float next = falls ? e.memory - fall * dt : rise * dt + e.memory;
        const float held = e.memory < e.most ? rates.burnoutHoldInputRise * dt + e.memory : e.most < e.memory ? rates.airborneInputFall * dt + e.memory : e.memory;
        e.memory = holds ? held : next;
        if (holds) {
        } else if (turns) {
            if (falls && next <= target) { e.memory = target; e.state = Steady; }
        } else if (falls ? next < target : target < next) e.state = Steady;
        // UpdateTransmissionTransitions
        const bool ahead = rates.forwardTransitionSpeedLow < speed && speed < rates.forwardTransitionSpeedHigh && active && !e.reverse && e.state == Steady;
        const bool back = rates.reverseTransitionSpeedLow < speed && speed < rates.reverseTransitionSpeedHigh && active && e.reverse && e.state == Steady;
        if (ahead || back) {
            e.state = ahead ? Forward : Reverse;
            if ((e.gear == 0) == ahead) { e.cooldown = cveh::detail::GearShiftCooldown; e.gear = ahead ? 1 : 0; }
        }
        if (e.state == Steady || e.state == Shift) {
            if (!e.reverse) {
                if (e.gear == 0) {
                    e.state = Shift;
                    if (e.memory < cveh::detail::GearShiftInputMemoryThreshold) { e.cooldown = cveh::detail::GearShiftCooldown; e.gear = 1; }
                }
                if (e.gear > 0) {
                    const int gear = e.gear;
                    const bool more = car.up[gear & 7] * e.most < target && gear < 5, less = !more && target < car.down[gear & 7] * e.most && gear > 1;
                    if (more || less) { e.cooldown = cveh::detail::GearShiftCooldown; e.gear = more ? gear + 1 : gear - 1; e.state = Shift; }
                }
            } else if (e.gear != 0) {
                e.state = Shift;
                if (e.memory < cveh::detail::GearShiftInputMemoryThreshold) { e.gear = 0; e.cooldown = e.spins ? cveh::detail::BurnoutReverseGearShiftCooldown : cveh::detail::GearShiftCooldown; }
            }
        }
    }
    // ClampEngineInput
    const float memory = e.memory;
    e.memory = memory <= 0.0f ? 0.0f : e.most > memory ? memory : e.most;
}

// The four bytes from contactPresent on: whether there is a contact, its material, whether the wheel slips.
__device__ __forceinline__ std::uint32_t LoadFlags(const CSceneVehicleCar::SSimulationWheel::SRealTimeState &r) {
    static_assert(offsetof(CSceneVehicleCar::SSimulationWheel::SRealTimeState, contactPresent) % 4u == 0u && offsetof(CSceneVehicleCar::SSimulationWheel::SRealTimeState, contactMaterial) == offsetof(CSceneVehicleCar::SSimulationWheel::SRealTimeState, contactPresent) + 1u &&
                  offsetof(CSceneVehicleCar::SSimulationWheel::SRealTimeState, slipping) == offsetof(CSceneVehicleCar::SSimulationWheel::SRealTimeState, contactPresent) + 2u);
    std::uint32_t w; __builtin_memcpy(&w, reinterpret_cast<const char *>(&r) + offsetof(CSceneVehicleCar::SSimulationWheel::SRealTimeState, contactPresent), 4u); return w;
}
__device__ __forceinline__ void StoreFlags(CSceneVehicleCar::SSimulationWheel::SRealTimeState &r, std::uint32_t w) { __builtin_memcpy(reinterpret_cast<char *>(&r) + offsetof(CSceneVehicleCar::SSimulationWheel::SRealTimeState, contactPresent), &w, 4u); }

struct Own { GmVec3 gravity, center; GmMat3 inertia; float inverseMass, mass, cap, mostTurn, halfSpan; };

// One pass: the forces, then the body's step. false: the car's tick is not one for the core.
// own: the numbers that race clips change of a car (Own), the Drive itself where there are none.
template <typename Numbers, typename State>
__device__ __forceinline__ bool MoveCar(const Drive &car, const Numbers &own, const CudaPackedStaticConfigurationHeader *configuration, State &state, CudaCarKept &kept, float dt, bool newTick) {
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
    std::uint32_t engineState = v.gearedDrive.engineState, phase = v.gearedDrive.burnoutPhase, sideTick = v.contacts.lateralSlowDownLastTick;
    const std::uint32_t tick = state.world.tickTimeMs;
    const bool forced = v.controls.forcedLowSpeedFriction, both = !forced && gateA > Threshold && gateB > Threshold;
    GmVec3 speed = toCar(linear);
    {
        // Is it a car in no special state? (a material without numbers: the general way finds it, and says so)
        const auto &box = car.waterBox;
        const float middle = bx.y * box.center.x + by.y * box.center.y + bz.y * box.center.z + position.y;
        const float half = fabsf(fabsf(bx.y) * box.halfExtents.x + fabsf(by.y) * box.halfExtents.y + fabsf(bz.y) * box.halfExtents.z);
        std::uint32_t odd = 0u;
        const bool wet = car.waterHeight > middle - half && InWater(state, configuration);
#pragma unroll
        for (std::uint32_t i = 0u; i < 4u; ++i) { const std::uint32_t id = flags[i] >> 8u & 0xffu; odd |= (i == 0u ? 1u : flags[i] & 1u) & (id > 31u ? 1u : car.missing >> (id & 31u)); }
        const float most = fmaxf(fmaxf(fmaxf(fabsf(linear.x), fabsf(linear.y)), fabsf(linear.z)), fmaxf(fmaxf(fabsf(angular.x), fabsf(angular.y)), fabsf(angular.z)));   // (a NaN: the sum says so)
        const float sum = (linear.x + linear.y + linear.z) + (angular.x + angular.y + angular.z);
        const bool plain = car.covered != 0u && v.mobil.physicsUpdatesEnabled && !v.integration.speedBlocked && !v.integration.speedBlockedSecondary && v.integration.updateWheelVisuals && v.integration.integrateWheels &&
                           v.integration.integrateEngine && phase != CSceneVehicleCarBurnoutPhase_CircularDrift && !v.controls.noGroundFrictionGuard && !wet &&
                           odd == 0u && !(v.controls.specialContactResponseGate > Epsilon) && !(both && speed.z < drive.burnout.donutSpeedHigh + 1.0f && speed.z > drive.burnout.donutSpeedLow - 1.0f) && most < 1.0e8f && sum == sum;
        if (!plain) return MoveAnyCar(state, configuration, kept, dt, newTick);
    }
    // BeginForcePass
    body.write.rotation.basisZ = bz;   // (only a car on a turbo asks how it was turned)
    GmVec3 force, torque;
    {
        const float field = forceScale * own.mass, damping = -configuration->zoneLinearDampingCoefficient * linearDamping;
        force = {linear.x * damping + (own.gravity.x * field + 0.0f), linear.y * damping + (own.gravity.y * field + 0.0f), damping * linear.z + (field * own.gravity.z + 0.0f)};
        const float turning = -configuration->zoneAngularDampingCoefficient * angularDamping;
        torque = {angular.x * turning, angular.y * turning, turning * angular.z};
    }
    {
        const std::uint32_t first = (flags[0] & 1u) != 0u ? flags[0] : (flags[1] & 1u) != 0u ? flags[1] : (flags[2] & 1u) != 0u ? flags[2] : flags[3];
        if ((first & 1u) != 0u && (car.fake >> (first >> 8u & 31u) & 1u) != 0u) {
            TouchFakeGround(state, configuration);
            linear = current.linearSpeed; angular = current.angularSpeed; speed = toCar(linear);
#pragma unroll
            for (std::uint32_t i = 0u; i < 4u; ++i) flags[i] = LoadFlags(wheels[i].realTime);
        }
    }
    const std::uint32_t contacts = (flags[0] & 1u) + (flags[1] & 1u) + (flags[2] & 1u) + (flags[3] & 1u);
    const bool ground = contacts != 0u;
    // the engine and the steering
    const float gate = !reverse ? gateA : gateB;
    if (!forced) {
        Engine e{engineMemory, engineMost, engineSlip, engineCooldown, engineGear, engineState, reverse, phase == CSceneVehicleCarBurnoutPhase_TimedSpin};
        RunEngine(car, drive.input, e, gate > Threshold, !ground, slipped, speedBefore, dt);
        v.engine.engineInputMemory = e.memory; v.engine.slipRpmScale = e.slipScale; v.engine.shiftCooldown = e.cooldown; v.engine.gearIndex = e.gear;
        engineState = e.state; v.gearedDrive.engineState = static_cast<CSceneVehicleCarEngineControlState>(e.state);
    } else {
        v.engine.engineInputMemory = 0.0f;
    }
    {
        const float wanted = wantedSteering, direction = steering - wanted < 0.0f ? 1.0f : -1.0f, way = tuning.steering.slewRate * direction * dt + steering;
        steering = wanted <= steering ? (wanted > way ? wanted : way) : (wanted < way ? wanted : way);
        v.controls.currentSteering = steering;
    }
    {
        const float scale = ground ? tuning.bodyAirResponse.groundedSolidFeedback1 : tuning.bodyAirResponse.airborneSolidFeedback1, friction = ground ? 0.0f : tuning.bodyAirResponse.airborneSolidFeedback0;
        body.physicalParameters.vehicleContactFeedbackScale = scale; body.parameters.forceScale = scale;
        body.physicalParameters.linearFluidFriction = friction; body.parameters.linearDampingScale = friction;
        body.parameters.angularDampingScale = body.physicalParameters.physicalResponseCoefA;
        if (!kept.bodyConstants) { cdyn::RefreshBodyParameters(state); kept.bodyConstants = true; }
    }
    const GmVec3 turn = toCar(angular), pull = toCar(force);
    const auto push = [&](const GmVec3 &local) { const GmVec3 w = toWorld(local); force = {force.x + w.x, w.y + force.y, w.z + force.z}; };
    // ApplyFrictionForces
    if (gate < Epsilon || forced) {
        const float squared = (speed.y * speed.y + speed.x * speed.x) + speed.z * speed.z;
        if (1.0e-10f < squared) {
            const float inverse = cx::Divide(1.0f, cx::Sqrt(squared)), scale = -tuning.lowSpeedFrictionMagnitude;
            GmVec3 slow = {scale * (inverse * speed.x), speed.y * inverse * scale, scale * (inverse * speed.z)};
            if (!forced) { const float damping = -tuning.lowSpeedLinearDamping; slow = {speed.x * damping + slow.x, speed.y * damping + slow.y, damping * speed.z + slow.z}; }
            push(slow);
        }
    }
    {
        std::uint32_t last = sideTick;
        if (v.contacts.lateralSlowDownContactActive) { last = tick; v.contacts.lateralSlowDownLastTick = tick; }
        if (last <= tick && tick - last < tuning.slipResponse.lateralSlowDownTickWindow) {
            const float length = cx::Sqrt((speed.y * speed.y + speed.x * speed.x) + speed.z * speed.z);
            if (Epsilon < length) {
                const float inverse = cx::Divide(1.0f, length), scale = -On(car.sideSlow, length * 3.6f);
                push({scale * (speed.x * inverse), speed.y * inverse * scale, scale * (inverse * speed.z)});
            }
        }
    }
    // ClampLinearSpeed
    {
        const float squared = speed.z * speed.z + (speed.y * speed.y + speed.x * speed.x);
        if (own.cap * own.cap < squared && own.cap * own.cap > 1.0e-10f) {
            const float scale = cx::DivideRounded(own.cap, cx::Sqrt(squared));
            speed = {scale * speed.x, speed.y * scale, scale * speed.z};
            linear = toWorld(speed);
        }
    }
    v.gearedDrive.localSpeed = speed;
    // the wheels' springs (the first way of every wheel, on the ground or not)
    const auto &spring = tuning.suspension;
#pragma unroll MoveUnroll
    for (std::uint32_t i = 0u; i < 4u; ++i) {
        auto &wheel = wheels[i]; auto &real = wheel.realTime;
        const float before = real.damperAbsorb, from = before - real.maxReplacementY, target = (spring.wheelRestDamperAbsorb - from) * dt * spring.wheelAbsorbFollowCoef + from;
        const float velocity = cx::Divide(target - before, dt);
        real.damperVelocity = velocity; real.damperAbsorb = target; real.maxReplacementY = 0.0f;
        wheel.currentPose.translation.y = cfacts::Wheel(configuration, i).restSurfacePose.translation.y + -target;
    }
    std::uint32_t slips = (flags[0] >> 16u & 1u) | (flags[1] >> 16u & 1u) << 1u | (flags[2] >> 16u & 1u) << 2u | (flags[3] >> 16u & 1u) << 3u;
    const auto mark = [&](std::uint32_t w) { return ((w & 1u) | (w >> 7u & 62u)); };
    const std::uint32_t marks = mark(flags[0]) | mark(flags[1]) << 8u | mark(flags[2]) << 16u | mark(flags[3]) << 24u;   // (a byte a wheel: the contact, and the material)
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
    bool slides = false;
    if (ground) {
        // ComputeModel6Ground without water and burnout
        const TwoFloats slope = [&]() -> TwoFloats {
            const auto &limits = tuning.bodyAirResponse;
            const float squared = pull.y * pull.y + pull.x * pull.x + pull.z * pull.z, highest = fmaxf(limits.slopeAdherence1Max, limits.slopeAdherence2Max);
            const bool flat = !(1.0e-10f < squared) || (limits.slopeAdherence1Min <= limits.slopeAdherence1Max && limits.slopeAdherence2Min <= limits.slopeAdherence2Max && limits.slopeAdherence1Max > 0.01f &&
                              limits.slopeAdherence2Max > 0.01f && pull.y * pull.y > highest * highest * 1.00001f * squared && squared < 1.0e30f);
            if (flat) return {1.0f, 1.0f};
            return Slopes(configuration, pull.x, pull.y, pull.z);
        }();
        const bool spinning = phase == CSceneVehicleCarBurnoutPhase_TimedSpin;
        const float grip = spinning ? SpinGrip(configuration, tick - v.gearedDrive.burnoutStartTick) : 1.0f;
        cx::SinCosResult wheelTurn{0.0f, 1.0f};
        if (steering != 0.0f) wheelTurn = cx::SinCos(cfor::VisualSteerYaw(v, configuration, speed));   // (a zero of either sign: straight)
        const float kmh = speed.z * 3.6f;
        std::uint32_t row = 0u;
#pragma unroll
        for (std::uint32_t step = 16u; step != 0u; step >>= 1u) row += kmh > car.speedBounds[row + step - 1u] ? step : 0u;
        const SpeedRow &bySpeed = car.speeds[row];
        const float mostGrip = On(bySpeed.grip, kmh);
        const cfor::DirtSlide slide = cfor::FindDirtSlide(v, configuration, contacts == 4u && ((flags[0] ^ 0x601u) & 0xff01u) == 0u && ((flags[1] ^ 0x601u) & 0xff01u) == 0u && ((flags[2] ^ 0x601u) & 0xff01u) == 0u && ((flags[3] ^ 0x601u) & 0xff01u) == 0u, speed);
        static_assert(EPlugSurfaceMaterialId_Dirt == 6);
        GmVec3 answer = {v.gearedDrive.scaledCurrentForce.x * -tuning.feedback.forceDivisor, v.gearedDrive.scaledCurrentForce.y * -tuning.feedback.forceDivisor, v.gearedDrive.scaledCurrentForce.z * -tuning.feedback.forceDivisor};
        if (cx::Sqrt(cdyn::detail::Dot(answer, answer)) < drive.currentForceTorqueMin) answer = {0.0f, 0.0f, 0.0f};
        const auto place = [&](const GmVec3 &p) -> GmVec3 { return {((by.x * p.y + bx.x * p.x) + bz.x * p.z) + position.x, ((by.y * p.y + bx.y * p.x) + bz.y * p.z) + position.y, ((by.z * p.y + bx.z * p.x) + bz.z * p.z) + position.z}; };
        const GmVec3 center = place(own.center);
        const auto pushAt = [&](const GmVec3 &w, const GmVec3 &point) {
            force = {w.x + force.x, force.y + w.y, force.z + w.z};
            const GmVec3 p = place(point), r = {p.x - center.x, p.y - center.y, p.z - center.z};
            torque = {torque.x + (r.y * w.z - r.z * w.y), torque.y + (r.z * w.x - r.x * w.z), torque.z + (r.x * w.y - r.y * w.x)};
        };
        // a push or turn along one axis: what the other two products leave is a zero, whose sign alone counts
        const GmVec3 onlyY = {bx.x * 0.0f + bz.x * 0.0f, bx.y * 0.0f + bz.y * 0.0f, bx.z * 0.0f + bz.z * 0.0f};
        const auto alongY = [&](float y) -> GmVec3 { return {by.x * y + onlyY.x, by.y * y + onlyY.y, by.z * y + onlyY.z}; };
        const auto twist = [&](const GmVec3 &w) { torque = {torque.x + w.x, w.y + torque.y, w.z + torque.z}; };
        const float brakes = gateB > Threshold ? drive.lowSpeedBSlippingGripScale : 1.0f;
#pragma unroll 1
        for (std::uint32_t i = 0u; i < 4u; ++i) {
            const auto &real = wheels[i].realTime;
            const std::uint32_t what = marks >> i * 8u;
            if ((what & 1u) == 0u) continue;
            const float absorbed = real.damperAbsorb, along = real.damperVelocity;
            const GmVec3 touched = real.latestContactPoint;
            GmVec3 normal = real.accumulatedContactNormal;
            const auto &point = cfacts::Wheel(configuration, i).forceApplicationPoint;
            pushAt(alongY((spring.wheelRestDamperAbsorb - absorbed) * spring.wheelSpringCoef - spring.wheelDamperCoef * along), point);
            {
                const float squared = (normal.y * normal.y + normal.x * normal.x) + normal.z * normal.z;
                const bool longs = squared > 1.0e-10f;
                const float inverse = cx::Divide(1.0f, cx::Sqrt(longs ? squared : 1.0f));
                normal.x = longs ? normal.x * inverse : normal.x; normal.y = longs ? normal.y * inverse : normal.y;
            }
            GmVec3 side = {normal.y, -normal.x, 0.0f};
            {
                const float squared = side.x * side.x + side.y * side.y + 0.0f;
                const bool longs = squared > 1.0e-10f;
                const float inverse = cx::Divide(1.0f, cx::Sqrt(longs ? squared : 1.0f));
                side.x = longs ? side.x * inverse : 1.0f; side.y = longs ? side.y * inverse : 0.0f;
            }
            if (i < 2u) side = {wheelTurn.cosine * side.x, wheelTurn.cosine * side.y, -wheelTurn.sine + wheelTurn.cosine * 0.0f};
            const GmVec3 lever = {touched.x - own.center.x, touched.y - own.center.y, touched.z - own.center.z};
            twist(toWorld({-(lever.y * answer.z - lever.z * answer.y) * drive.currentTorqueXScale, 0.0f, -(lever.x * answer.y - lever.y * answer.x) * drive.currentTorqueZScale}));
            if (spinning) twist(toWorld({On(car.burnout, kmh), 0.0f, 0.0f}));
            const float damper = On(car.damper, cx::Divide(absorbed - spring.damperModulationMinAbsorb, spring.damperModulationMaxAbsorb - spring.damperModulationMinAbsorb));
            const bool slipping = (slips >> i & 1u) != 0u;
            const float maximum = car.blend[what >> 1u & 31u][3] * slope.x * mostGrip * (slipping ? drive.slippingSideFrictionScale : 1.0f) * (slipping ? brakes : 1.0f) * damper;
            float wanted = -drive.lateralForceScale * 0.5f * (speed.x * side.x + speed.y * side.y + speed.z * side.z) * grip;
            const bool more = maximum < fabsf(wanted);
            if (more) wanted = (1.0f - drive.sideFrictionSlipBlend) * cfor::SignOfSideForce(wanted) * maximum + drive.sideFrictionSlipBlend * wanted;
            slips = (slips & ~(1u << i)) | (more ? 1u << i : 0u);
            slides = slides || more;
            if (slide.drags || slide.pushes) {   // ApplyDirtSlide
                if (slide.drags) push({-0.1f * speed.x, -0.1f * speed.y, -0.1f * speed.z});
                if (slide.pushes) for (std::uint32_t w = 0u; w < 4u; ++w) if ((slips >> w & 1u) != 0u) pushAt(toWorld(w < 2u ? slide.front : slide.rear), cfacts::Wheel(configuration, w).forceApplicationPoint);
            }
            push({side.x * wanted, side.y * wanted, side.z * wanted});
        }
        // the ground under all wheels, by the first one's
        const float *const under = car.blend[flags[0] >> 8u & 31u];
        const auto average = [&](float b) { const float two = b + b, three = two + b; return contacts == 3u ? three * cx::Divide(1.0f, 3.0f) : b; };
        const float topSpeed = average(under[0]), driving = average(under[1]), braking = average(under[2]), sideways = average(under[3]);
        if (!forced && gateB > Threshold && gateA < Threshold && spinning) { v.gearedDrive.burnoutExitStartTick = tick; phase = CSceneVehicleCarBurnoutPhase_ExitFade; }
        if (both && speed.z < drive.burnout.donutSpeedLow && by.y > 0.75f) {
            phase = CSceneVehicleCarBurnoutPhase_TimedSpin; v.gearedDrive.wheelSpeedOverrideActive = true; v.gearedDrive.burnoutStartTick = tick;
        } else if (both && speed.z < drive.burnout.donutSpeedHigh && speed.z > drive.burnout.donutSpeedLow) {
            return false;   // (a contact of the fake ground slowed it)
        }
        // UpdateGearDirection
        if (gateB > Threshold && speed.z < car.reverseBelow && fabsf(speed.x) < 2.0f) reverse = true;
        if (gateA > Threshold && (speed.z > 0.0f || fabsf(speed.x) > 2.0f)) reverse = false;
        if (gateA < Threshold && gateB < Threshold) reverse = !(speed.z > 0.0f || fabsf(speed.z) < 2.0f);
        const bool boosted = v.turbo.type != CSceneVehicleCar::ETurboType_Inactive;
        if ((speed.z > 0.0f && boosted) || phase != CSceneVehicleCarBurnoutPhase_Inactive) reverse = false;
        v.engine.useLowSpeedGateB = reverse;
        const GmVec3 onlyZ = {by.x * 0.0f + bx.x * 0.0f, bx.y * 0.0f + by.y * 0.0f, bx.z * 0.0f + by.z * 0.0f};
        const auto alongZ = [&](float z) -> GmVec3 { return {onlyZ.x + bz.x * z, onlyZ.y + bz.y * z, onlyZ.z + bz.z * z}; };
        twist(alongZ(-cfor::SignNonNegative(speed.x) * On(car.rollover, cx::Divide(speed.x * speed.x, fabsf(speed.z) + 1.0f) * 3.6f)));
        const float ramp = cfor::SteerAssistRamp(configuration, speed);
        // how the wheels turn the car: two in front alike, two behind alike
        const float most = mostGrip * sideways;
        float limit = 0.0f, requested = 0.0f;
        const auto sideTorque = [&](float half) {
            float wanted = -drive.lateralForceScale * 0.5f * (speed.x + turn.y * half);
            const float size = fabsf(wanted);
            if (size > most) {
                const float clipped = (1.0f - drive.driveSideFrictionSlipBlend) * most + drive.driveSideFrictionSlipBlend * size;
                limit = limit + most + most; requested = requested + size + size;
                wanted = cfor::SignOfDriveSideForce(wanted) * clipped;
                sideSlips = true;
            }
            return drive.sideForceToDriveTorqueScale * wanted;
        };
        {
            const float front = sideTorque(own.halfSpan);
            float assist = ramp * steering * On(bySpeed.steer, kmh);
            if (reverse) assist = -assist;
            const float whenSlipping = assist * drive.slippingSteerTorqueScale;
            const GmVec3 first = alongY((front - ((slips & 1u) != 0u ? whenSlipping : assist)) * own.halfSpan), second = alongY((front - ((slips & 2u) != 0u ? whenSlipping : assist)) * own.halfSpan);
            twist(first); twist(second);
            const GmVec3 rear = alongY(sideTorque(-own.halfSpan) * -own.halfSpan);
            twist(rear); twist(rear);
        }
        std::uint32_t lastSlip = v.slipMemory.lastTick;
        if (sideSlips) {
            lastSlip = tick; v.slipMemory.lastTick = tick;
            if (!slipped) v.slipMemory.startTick = tick;
            v.slipMemory.elapsedTicks = tick - v.slipMemory.startTick;
        }
        float mix = 1.0f;
        if (tick == lastSlip && limit > Epsilon) mix = 1.0f - cfor::ClampZeroOne(cx::Divide(cx::Divide(requested - limit, limit), drive.slipRatioScale));
        const float slippingPull = tuning.slipResponse.slippingAccelScale * On(bySpeed.slipping, kmh), gearPull = On(reverse ? bySpeed.gear[1] : bySpeed.gear[0], kmh);
        const float blended = engineState == CSceneVehicleCarEngineControlState_GearShift ? 0.0f : (1.0f - mix) * slippingPull + gearPull * mix;
        const float turbo = boosted ? gearPull * v.turbo.impulseScale : 0.0f;
        const float slowdown = tuning.steering.slowDownScale * fabsf(steering) * bySpeed.slowDown * (reverse ? -1.0f : 1.0f);
        TwoFloats burning{0.0f, 1.0f};
        if (phase != CSceneVehicleCarBurnoutPhase_Inactive) { const bool spins = phase == CSceneVehicleCarBurnoutPhase_TimedSpin; burning = SpinDrive(configuration, spins, tick - (spins ? v.gearedDrive.burnoutStartTick : v.gearedDrive.burnoutExitStartTick)); }
        float pushed = burning.x + burning.y * (turbo + (gateA * driving + (reverse ? -1.0f : 0.0f) * driving * gateB) * blended) - slowdown;
        if (forced) pushed = turbo;
        float opposing = 0.0f;
        const bool onwards = speed.z > 0.0f;
        if (onwards || (speed.z < 0.0f && gateA > Threshold)) {
            if (!onwards && !forced && drive.burnout.reverseForceThreshold < -pushed * tuning.feedback.forceDivisor * speed.z && by.y > 0.75f) {
                v.gearedDrive.burnoutStartTick = tick;
                phase = CSceneVehicleCarBurnoutPhase_TimedSpin;
                v.gearedDrive.wheelSpeedOverrideActive = true;
            }
            float holding = 1.0f;
#pragma unroll
            for (std::uint32_t i = 0u; i < 4u; ++i) holding = (slips >> i & 1u) != 0u ? holding * drive.perSlippingWheelAccelScale : holding;
            const float slope = drive.forwardAccelSpeedCoef * speed.z;
            opposing = (onwards ? drive.forwardAccelBase + slope : drive.forwardAccelBase - slope) * (onwards ? gateB : gateA) * holding;
            const float cap = braking * (onwards ? (slides ? drive.forwardAccelCapWhenSlipping : drive.forwardAccelCap) : (slides ? drive.forwardAccelCapWhenSlippingReverse : drive.forwardAccelCapReverse));
            if (cap < opposing) { opposing = cap; slips = 15u; sideSlips = true; }
        }
        float ahead = pushed - cfor::SignNonNegative(speed.z) * opposing;
        if (speed.z > tuning.engineSpeedNorm * topSpeed) ahead = !(ahead < 0.0f) ? -drive.speedLimitForce : ahead - drive.speedLimitForce;
        if (speed.z < -drive.reverseSpeedNorm * topSpeed) ahead = !(ahead > 0.0f) ? drive.speedLimitForce : ahead + drive.speedLimitForce;
        const GmVec3 first = alongZ(ahead * slope.y), second = alongZ(cx::Divide(-drive.forceZScale * pull.z, tuning.bodyAirResponse.groundedSolidFeedback1));
        force = {force.x + first.x, first.y + force.y, first.z + force.z};
        force = {force.x + second.x, second.y + force.y, second.z + force.z};
        v.slipMemory.active = sideSlips;
        // UpdateAirControl: on the ground it only remembers
        v.airControl.memoryTick = tick; v.airControl.memoryAngular = turn;
        bool onTurbo = false;
#pragma unroll
        for (std::uint32_t i = 0u; i < 4u; ++i) onTurbo = onTurbo || ((flags[i] & 1u) != 0u && cresp::TurnsOnTurbo(flags[i] >> 8u & 0xffu));
        if (onTurbo) TouchTurbo(state, configuration, tick);
    } else {
        if (phase == CSceneVehicleCarBurnoutPhase_TimedSpin) { v.gearedDrive.burnoutExitStartTick = tick; phase = CSceneVehicleCarBurnoutPhase_ExitFade; }
        v.slipMemory.active = sideSlips;
        // UpdateAirControl
        GmVec3 twisting = {-turn.x, -turn.y, -turn.z};
        if (v.airControl.refreshMemory) {
            v.airControl.memoryAngular = turn;
        } else if (tick - v.airControl.memoryTick < tuning.bodyAirResponse.airControlMemoryTickWindow) {
            const float wanted = wantedSteering, was = v.airControl.memoryAngular.y;
            const bool against = (Epsilon < wanted && was < 0.0f) || (wanted < -Epsilon && 0.0f < was);
            const bool strong = against ? tuning.bodyAirResponse.airControlYSwitchThreshold < fabsf(turn.y) : (Epsilon < wanted && 0.0f < was) || (wanted < -Epsilon && was < 0.0f);
            const float nowY = against && !strong ? was : turn.y, nowX = Epsilon < gateB && 0.0f < v.airControl.memoryAngular.x ? 0.0f : turn.x;
            v.airControl.memoryAngular.y = nowY; v.airControl.memoryAngular.x = nowX;
            if (strong) twisting = {twisting.x * 3.0f, twisting.y * 3.0f, 3.0f * twisting.z};
            twisting.z *= car.airZScale;
            angular = toWorld({nowX, nowY, turn.z});
        }
        const float length = cx::Sqrt(twisting.z * twisting.z + (twisting.x * twisting.x + twisting.y * twisting.y));
        if (length >= Epsilon) {
            const float inverse = cx::Divide(1.0f, length), size = tuning.bodyAirResponse.airTorqueQuadraticCoef * length * length + length * tuning.bodyAirResponse.airTorqueLinearCoef;
            const GmVec3 w = toWorld({size * (inverse * twisting.x), inverse * twisting.y * size, size * (inverse * twisting.z)});
            torque = {torque.x + w.x, w.y + torque.y, w.z + torque.z};
        }
    }
    v.gearedDrive.burnoutPhase = static_cast<CSceneVehicleCarBurnoutPhase>(phase);
    if (v.turbo.type != CSceneVehicleCar::ETurboType_Inactive && tick > v.turbo.endTick) v.turbo.type = CSceneVehicleCar::ETurboType_Inactive;
    {
        const GmVec3 local = toCar(force);
        v.gearedDrive.scaledCurrentForce = {local.x * car.inverseFeedback, car.inverseFeedback * local.y, local.z * car.inverseFeedback};
    }
    // ClearContactScratch, and which wheels slip
    static_assert(EPlugSurfaceMaterialId_Concrete == 0);
#pragma unroll MoveUnroll
    for (std::uint32_t i = 0u; i < 4u; ++i) { StoreFlags(wheels[i].realTime, (slips >> i & 1u) << 16u); wheels[i].realTime.accumulatedContactNormal = {0.0f, 0.0f, 0.0f}; }
    v.contacts.bodyContactPresent = false; v.airControl.refreshMemory = false; v.contacts.lateralSlowDownContactActive = false;
    current.force = force; current.torque = torque;
    // dynamics::IntegrateStep
    {
        const GmVec3 correction = current.linearCorrectionSpeed;
        GmVec3 there = {(linear.x * dt + position.x) + correction.x * dt, (position.y + linear.y * dt) + correction.y * dt, (position.z + linear.z * dt) + correction.z * dt};
        current.linearCorrectionSpeed = {0.0f, 0.0f, 0.0f};
        current.linearSpeed = {linear.x + force.x * own.inverseMass * dt, linear.y + force.y * own.inverseMass * dt, linear.z + dt * (force.z * own.inverseMass)};
        const GmVec3 faster = cdyn::detail::Transform(current.inverseInertiaWorld, torque);
        GmMat3 turned = rotation;
        if (1.0e-10f < (angular.y * angular.y + angular.x * angular.x) + angular.z * angular.z) {
            const GmQuat q = current.rotationQuat;
            GmQuat to;
            to.w = ((-angular.x * q.x - angular.y * q.y) - q.z * angular.z) * 0.5f * dt + q.w;
            to.x = ((q.w * angular.x + angular.y * q.z) - q.y * angular.z) * 0.5f * dt + q.x;
            to.y = ((angular.y * q.w - q.z * angular.x) + angular.z * q.x) * 0.5f * dt + q.y;
            to.z = dt * (((q.y * angular.x - angular.y * q.x) + q.w * angular.z) * 0.5f) + q.z;
            cdyn::detail::Normalize(to);
            current.rotationQuat = to;
            turned = cdyn::detail::MatrixFromQuaternion(to);
            current.rotation = turned;
            const GmVec3 old = cdyn::detail::Transform(rotation, own.center), now = cdyn::detail::Transform(turned, own.center);
            there = {there.x - (now.x - old.x), there.y - (now.y - old.y), there.z - (now.z - old.z)};
        }
        current.position = there;
        GmVec3 after = {angular.x + faster.x * dt, angular.y + faster.y * dt, angular.z + dt * faster.z};
        const float squared = (after.y * after.y + after.x * after.x) + after.z * after.z;
        if (own.mostTurn * own.mostTurn < squared) {
            const float scale = cx::Divide(own.mostTurn, cx::Sqrt(squared));
            after = {after.x * scale, scale * after.y, scale * after.z};
        }
        current.angularSpeed = after;
        current.inverseInertiaWorld = cdyn::detail::Compose(cdyn::detail::Compose(cdyn::detail::Transpose(turned), own.inertia), turned);
    }
    return true;
}

// The same for a car whose numbers race clips change: one Drive for each set of them, and the body's as they are.
template <typename State>
__device__ __noinline__ bool MoveClipCar(const Drive *cars, const CudaPackedStaticConfigurationHeader *first, State &state, CudaCarKept &kept, float dt, bool newTick) {
    const std::uint32_t setup = state.raceClips.setup;
    const auto &p = state.body.parameters;
    Own own;
    own.gravity = first[setup].raceClips.gravityVaries != 0u ? state.raceClips.gravity : cars[setup].gravity;
    own.center = p.localCenterOfMass; own.inertia = p.bodyInertiaLike; own.mass = p.mass; own.inverseMass = cx::Divide(1.0f, p.mass);
    own.cap = state.vehicle.linearSpeedCap; own.mostTurn = cars[setup].mostTurn; own.halfSpan = state.vehicle.gearedDrive.wheelLongitudinalSpan * 0.5f;
    return MoveCar(cars[setup], own, first + setup, state, kept, dt, newTick);
}
}  // namespace nearlist
