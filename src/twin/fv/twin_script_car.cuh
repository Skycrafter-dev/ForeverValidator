// Twin: the scripts of a TMUnlimiter 2.0 map (scripts of version 1.3 are race_clip_cars.h's).
//
// The scripts see and change the car of the game, in more places than TwinState has. So a car with scripts has the exact
// engines' state beside it (ScriptCar::state) and their program for the scripts runs on that (cuda_race_scripts.cuh), before
// each tick's physics. Twin moves the car: TakeState and GiveState carry it from one to the other. A map without such scripts
// knows nothing of any of this.
//
// Code for the graphics cards; the processor takes it with cuda_code_on_processor.h.
#ifndef TW_FV_TWIN_SCRIPT_CAR_CUH
#define TW_FV_TWIN_SCRIPT_CAR_CUH

#include <cstdint>
#include <cstring>

#include "car_force_consts.h"
#include "car_tuning.h"
#include "forces_io.h"
#include "response.h"
#include "tw_collide.h"
#include "tw_race.h"
#include "tw_state.h"

// The cards' code, which their compilers build without these warnings.
#if defined(__GNUC__) && !defined(__CUDACC__) && !defined(__HIPCC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#pragma GCC diagnostic ignored "-Wdeprecated-copy"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#endif
#if defined(__HIPCC__)
#include "simulation/backends/hip/generated/hip_collision_response.cuh"
#include "simulation/backends/hip/generated/hip_race_scripts.cuh"
#include "simulation/backends/hip/generated/hip_vehicle_after_contacts.cuh"
#else
#include "simulation/backends/cuda/cuda_collision_response.cuh"
#include "simulation/backends/cuda/cuda_race_scripts.cuh"
#include "simulation/backends/cuda/cuda_vehicle_after_contacts.cuh"
#endif
#if defined(__GNUC__) && !defined(__CUDACC__) && !defined(__HIPCC__)
#pragma GCC diagnostic pop
#endif

namespace tw::scripts {

// The exact engine of the same cards: the generated one has Hip where CUDA's has Cuda, and is the same otherwise.
#if defined(__HIPCC__)
namespace exact = forevervalidator::simulation::hip;
using CudaCollision = exact::collision::HipCollision;
#define TW_EXACT_TYPE(name) using Cuda##name = forevervalidator::simulation::Hip##name
#else
namespace exact = forevervalidator::simulation::cuda;
using CudaCollision = exact::collision::CudaCollision;
#define TW_EXACT_TYPE(name) using Cuda##name = forevervalidator::simulation::Cuda##name
#endif
TW_EXACT_TYPE(BlockClock);
TW_EXACT_TYPE(CandidatePhysicsState);
TW_EXACT_TYPE(ControlTick);
TW_EXACT_TYPE(PackedSceneHeader);
TW_EXACT_TYPE(PackedStaticConfigurationHeader);
TW_EXACT_TYPE(RaceScriptPlaces);
TW_EXACT_TYPE(SceneActor);
TW_EXACT_TYPE(SceneSurface);
TW_EXACT_TYPE(SceneOctreeCell);
TW_EXACT_TYPE(SceneTriangle);
TW_EXACT_TYPE(SceneMover);
TW_EXACT_TYPE(SceneSurfaceMotion);
TW_EXACT_TYPE(TuningCurveKey);
TW_EXACT_TYPE(VehicleCollisionShape);
TW_EXACT_TYPE(VehicleTuning);
TW_EXACT_TYPE(PackedRaceScripts);
#undef TW_EXACT_TYPE
using model::CarForceConsts;
using model::TwinState;
using Run = exact::race_scripts::RaceScriptRun<CudaCandidatePhysicsState>;

// What every car on a map with scripts reads.
struct ScriptMap {
    const CudaPackedStaticConfigurationHeader *configuration = nullptr;   // the exact engines' packs
    const CudaPackedSceneHeader *scene = nullptr;
    const CarForceConsts *cars = nullptr;             // of each of the map's setups
    const std::uint32_t *actorOfTrigger = nullptr;    // of each race trigger (TwRaceMap::triggers)
    const std::uint32_t *firstSurface = nullptr;      // of each actor of the scene, and where the last one's end
    CudaRaceScriptPlaces places{};
    std::uint32_t triggerCount = 0u;
    std::uint32_t requiredCps = 0u;
    std::uint32_t changesShapes = 0u;                 // the car can get another size or other shapes
};

// A car with scripts, beside its TwinState and the scripts' own words.
struct ScriptCar {
    CudaCandidatePhysicsState state;   // as the exact engines have it
    race::TwSpawn place;               // TwinState::placedRot 1: the body's matrix is not its quaternion's, but this one
    collide::CarShapes shapes;         // ScriptMap::changesShapes
    GmVec3 scale;                      // how many times its usual size the car is along its x, y and z
    CudaVehicleTuning taken;           // the tuning that the car's numbers have been made of
    std::uint32_t takenSetup;          // and its setup; kNothing: none yet
    std::uint32_t takenMaterials;      // with materials that a script wrote
    std::uint32_t takenWritten;        // which of its numbers scripts had written then (RaceScriptRun::written)
    std::uint32_t changed;             // the car's numbers have to be made again
    std::uint32_t failed;              // a script made a car that Twin has no numbers for
};
constexpr std::uint32_t kNothing = 0xffffffffu;
// So much of a car's numbers is its own: all but the last member.
constexpr std::uint32_t kCarNumbersBytes = static_cast<std::uint32_t>(offsetof(CarForceConsts, fakeTextureRed));

namespace detail {

// One value of TwinState and the same of the exact engines' state.
template <bool kToExact, class A, class B>
__device__ __forceinline__ void Same(A &twin, B &exact) {
    if constexpr (kToExact) exact = static_cast<B>(twin);
    else twin = static_cast<A>(exact);
}
template <bool kToExact>
__device__ __forceinline__ void Same3(float *twin, GmVec3 &exact) {
    Same<kToExact>(twin[0], exact.x);
    Same<kToExact>(twin[1], exact.y);
    Same<kToExact>(twin[2], exact.z);
}

// What both have, as state_fields.inc says it (TwinState's flags are 0 and 1, as bool's conversion makes them).
template <bool kToExact>
__device__ inline void Exchange(TwinState &s, CudaCandidatePhysicsState &c) {
    constexpr bool k = kToExact;
    CHmsDyna::CHmsStateDyna &body = c.body.current;
    Same3<k>(s.pos, body.position);
    Same<k>(s.quat[0], body.rotationQuat.x);
    Same<k>(s.quat[1], body.rotationQuat.y);
    Same<k>(s.quat[2], body.rotationQuat.z);
    Same<k>(s.quat[3], body.rotationQuat.w);
    Same3<k>(s.vel, body.linearSpeed);
    Same3<k>(s.angVel, body.angularSpeed);
    auto &vehicle = c.vehicle;
    for (int w = 0; w < 4; ++w) {
        auto &wheel = vehicle.wheels.values[w].realTime;
        Same<k>(s.absorb[w], wheel.damperAbsorb);
        Same<k>(s.absorbVel[w], wheel.damperVelocity);
        Same<k>(s.maxRepl[w], wheel.maxReplacementY);
        Same3<k>(s.normalSum + 3 * w, wheel.accumulatedContactNormal);
        Same3<k>(s.latestPoint + 3 * w, wheel.latestContactPoint);
        Same<k>(s.peerAxisZ[w], wheel.peerZAxisInCarLocal.z);
        Same<k>(s.contact[w], wheel.contactPresent);
        Same<k>(s.slipping[w], wheel.slipping);
        Same<k>(s.surface[w], wheel.contactMaterial);
    }
    auto &controls = vehicle.controls;
    Same<k>(s.steerCur, controls.currentSteering);
    Same<k>(s.freewheel, controls.forcedLowSpeedFriction);
    Same<k>(s.inWater, controls.noGroundFrictionGuard);
    Same<k>(s.speedBlocked, vehicle.integration.speedBlocked);
    Same<k>(s.speedBlocked2, vehicle.integration.speedBlockedSecondary);
    auto &engine = vehicle.engine;
    Same<k>(s.rpm, engine.engineInputMemory);
    Same<k>(s.slipRpmScale, engine.slipRpmScale);
    Same<k>(s.shiftCooldown, engine.shiftCooldown);
    Same<k>(s.reverse, engine.useLowSpeedGateB);
    Same<k>(s.gear, engine.gearIndex);
    auto &drive = vehicle.gearedDrive;
    Same<k>(s.engineState, drive.engineState);
    Same<k>(s.brnPhase, drive.burnoutPhase);
    Same3<k>(s.localSpeedPrev, drive.localSpeed);
    Same3<k>(s.prevForce, drive.scaledCurrentForce);
    Same3<k>(s.brnCenter, drive.burnoutCenter);
    Same3<k>(s.brnNormal, drive.burnoutContactNormal);
    Same<k>(s.brnBaseRadius, drive.burnoutBaseRadius);
    Same<k>(s.brnTargetRadius, drive.burnoutTargetRadius);
    Same<k>(s.brnDir, drive.burnoutDirection);
    Same<k>(s.brnStartMs, drive.burnoutStartTick);
    Same<k>(s.brnExitStartMs, drive.burnoutExitStartTick);
    auto &turbo = vehicle.turbo;
    Same<k>(s.trbType, turbo.type);
    Same<k>(s.trbEndMs, turbo.endTick);
    Same<k>(s.trbScale, turbo.impulseScale);
    Same<k>(s.trbRouletteOriginMs, turbo.rouletteTickOrigin);
    Same<k>(s.trbPhase, turbo.type2Phase);
    auto &air = vehicle.airControl;
    Same<k>(s.airRefresh, air.refreshMemory);
    Same<k>(s.airMemTickMs, air.memoryTick);
    Same3<k>(s.airMem, air.memoryAngular);
    auto &contacts = vehicle.contacts;
    Same<k>(s.bodyContact, contacts.bodyContactPresent);
    Same<k>(s.latContact, contacts.lateralSlowDownContactActive);
    Same<k>(s.latTickMs, contacts.lateralSlowDownLastTick);
    Same<k>(s.slipActive, vehicle.slipMemory.active);
    Same<k>(s.slipLastTickMs, vehicle.slipMemory.lastTick);
    auto &progress = c.race.progress;
    Same<k>(s.cpCount, progress.checkpointCount);
    Same<k>(s.lapCpCount, progress.currentLapCheckpointCount);
    Same<k>(s.cpEvents, progress.totalCheckpointEventCount);
    Same<k>(s.laps, progress.completedLapCount);
    Same<k>(s.finishCount, progress.finishCount);
    Same<k>(s.raceCompleted, progress.raceCompleted);
    Same<k>(s.cpSlots[0], c.race.checkpointSlotsPassed.words[0]);
    Same<k>(s.cpSlots[1], c.race.checkpointSlotsPassed.words[1]);
    Same<k>(s.respawns, c.incrementalRespawnCount);
}

__device__ __forceinline__ model::M3 RotationOf(const GmMat3 &m) {
    return model::M3{{m.basisX.x, m.basisX.y, m.basisX.z}, {m.basisY.x, m.basisY.y, m.basisY.z}, {m.basisZ.x, m.basisZ.y, m.basisZ.z}};
}
__device__ __forceinline__ GmMat3 MatrixOf(const model::M3 &r) {
    return {{r.c0.x, r.c0.y, r.c0.z}, {r.c1.x, r.c1.y, r.c1.z}, {r.c2.x, r.c2.y, r.c2.z}};
}

// The body's matrix where it is not the quaternion's (TwinState::placedRot).
__device__ __forceinline__ GmMat3 BodyMatrix(const TwinState &s, const ScriptCar &car) {
    if (s.placedRot == 0u) return MatrixOf(model::rot_from_quat(s.quat));
    float m[9];
    std::memcpy(m, car.place.iso, sizeof m);
    return {{m[0], m[1], m[2]}, {m[3], m[4], m[5]}, {m[6], m[7], m[8]}};
}

// What a car that handles as kOlderRadius or kOlderSlip remembers is in the burnout's words (tw_state.h SetOlderMemory).
__device__ inline bool HasOlderMemory(const TwinState &s) {
    std::int32_t bits;
    std::memcpy(&bits, &s.brnNormal[0], sizeof bits);
    return (bits & ~0xff) == model::kOlderTag;
}
__device__ inline void TakeOlderMemory(const TwinState &s, CudaCandidatePhysicsState &c) {
    std::int32_t bits;
    std::memcpy(&bits, &s.brnNormal[0], sizeof bits);
    auto &radius = c.vehicle.radiusSteering;
    auto &slip = c.vehicle.slipMemory;
    radius.phase = (bits & model::kOlderPhase) == model::kOlderDirect     ? CSceneVehicleCarRadiusSteeringPhase_DirectInput
                   : (bits & model::kOlderPhase) == model::kOlderCaptured ? CSceneVehicleCarRadiusSteeringPhase_CapturedSlipAngle
                                                                         : CSceneVehicleCarRadiusSteeringPhase_Idle;
    radius.previousSteerSign = (bits & model::kOlderRight) != 0 ? 1.0f : (bits & model::kOlderLeft) != 0 ? -1.0f : 0.0f;
    radius.steerAngle = s.brnNormal[1];
    slip.steeringMemorySlip = (bits & model::kOlderSteerSlip) != 0;
    std::memcpy(&slip.startTick, &s.brnNormal[2], sizeof slip.startTick);
    std::memcpy(&slip.elapsedTicks, &s.brnCenter[0], sizeof slip.elapsedTicks);
    std::memcpy(&slip.steeringMemoryTick, &s.brnCenter[1], sizeof slip.steeringMemoryTick);
}
__device__ inline void GiveOlderMemory(const CudaCandidatePhysicsState &c, TwinState &s) {
    const auto &radius = c.vehicle.radiusSteering;
    const auto &slip = c.vehicle.slipMemory;
    std::int32_t bits = radius.phase == CSceneVehicleCarRadiusSteeringPhase_DirectInput         ? model::kOlderDirect
                        : radius.phase == CSceneVehicleCarRadiusSteeringPhase_CapturedSlipAngle ? model::kOlderCaptured
                                                                                                : 0;
    if (radius.previousSteerSign != 0.0f) bits |= radius.previousSteerSign > 0.0f ? model::kOlderRight : model::kOlderLeft;
    if (slip.steeringMemorySlip) bits |= model::kOlderSteerSlip;
    bits |= model::kOlderTag;
    std::memcpy(&s.brnNormal[0], &bits, sizeof bits);
    s.brnNormal[1] = radius.steerAngle;
    std::memcpy(&s.brnNormal[2], &slip.startTick, sizeof slip.startTick);
    std::memcpy(&s.brnCenter[0], &slip.elapsedTicks, sizeof slip.elapsedTicks);
    std::memcpy(&s.brnCenter[1], &slip.steeringMemoryTick, sizeof slip.steeringMemoryTick);
}

__device__ __forceinline__ bool SameNumbers(const CudaVehicleTuning &a, const CudaVehicleTuning &b) {
    const std::uint32_t *const x = reinterpret_cast<const std::uint32_t *>(&a), *const y = reinterpret_cast<const std::uint32_t *>(&b);
    std::uint32_t differs = 0u;
    for (std::uint32_t i = 0u; i < sizeof(CudaVehicleTuning) / 4u; ++i) differs |= x[i] ^ y[i];
    return differs == 0u;
}
// As bits.
__device__ __forceinline__ std::uint32_t Differs(float a, float b) {
    std::uint32_t x, y;
    std::memcpy(&x, &a, sizeof x);
    std::memcpy(&y, &b, sizeof y);
    return x ^ y;
}
__device__ __forceinline__ std::uint32_t Differs(const float a[3], const GmVec3 &b) { return Differs(a[0], b.x) | Differs(a[1], b.y) | Differs(a[2], b.z); }

}  // namespace detail

// The car's configuration for what only reads it: the one that all cars share, while no script has written into this car's own.
__device__ __forceinline__ const CudaPackedStaticConfigurationHeader *Configuration(const Run &run) {
    return run.written == 0u && !run.materialsWritten && run.packed->shapeCount == 0u ? run.first + run.setup : run.car;
}

// The car as Twin has it, for the scripts. What only the exact engines have stays as it was. `k`: its numbers.
__device__ __noinline__ inline void TakeState(const TwinState &twin, const CarForceConsts &k, ScriptCar &car) {
    CudaCandidatePhysicsState &c = car.state;
    const std::uint32_t turboEnd = c.vehicle.turbo.endTick;
    const auto turboType = c.vehicle.turbo.type;
    TwinState s = twin;   // (Exchange takes both sides as they come)
    detail::Exchange<true>(s, c);
    for (int w = 0; w < 4; ++w) c.vehicle.wheels.values[w].realTime.peerCorpusId = CHmsCorpusId::FromValue(twin.peerId[w]);
    c.vehicle.turbo.sourceCorpusId = CHmsCorpusId::FromValue(twin.trbSourceId);
    c.body.current.rotation = detail::BodyMatrix(twin, car);
    if (detail::HasOlderMemory(twin)) detail::TakeOlderMemory(twin, c);
    const bool grounded = (twin.groundedPrev & 1u) != 0u;
    if ((twin.groundedPrev & model::kOldFeedback) == 0u) {   // else the body still has what it had
        c.body.parameters.forceScale = grounded ? k.fsGrounded : k.fsAirborne;
        c.body.parameters.linearDampingScale = grounded ? 0.0f : k.ldsAirborne;
    }
    // Twin does not know since when a turbo lasts, which some scripts show.
    if (c.vehicle.turbo.type != CSceneVehicleCar::ETurboType_Inactive &&
        (c.vehicle.turbo.endTick != turboEnd || turboType == CSceneVehicleCar::ETurboType_Inactive))
        c.vehicle.turbo.startTick = twin.tickMs;
}

// The other way, but for the race's progress that Twin counts itself. The body keeps its force scale and damping until the
// car's next forces, which give it new ones: CarTickIn::oldScale (GiveInputs).
__device__ __noinline__ inline void GiveState(ScriptCar &car, const CarForceConsts &k, TwinState &s) {
    CudaCandidatePhysicsState &c = car.state;
    detail::Exchange<false>(s, c);
    for (int w = 0; w < 4; ++w) s.peerId[w] = c.vehicle.wheels.values[w].realTime.peerCorpusId.Value();
    s.trbSourceId = c.vehicle.turbo.sourceCorpusId.Value();
    if ((k.older == model::kOlderRadius || k.older == model::kOlderSlip || (k.changes & model::kCarSlipMemory) != 0u) &&
        c.vehicle.gearedDrive.burnoutPhase != CSceneVehicleCarBurnoutPhase_CircularDrift)
        detail::GiveOlderMemory(c, s);
    const model::M3 turned = model::rot_from_quat(s.quat);
    const GmMat3 &m = c.body.current.rotation;
    const float now[9] = {m.basisX.x, m.basisX.y, m.basisX.z, m.basisY.x, m.basisY.y, m.basisY.z, m.basisZ.x, m.basisZ.y, m.basisZ.z};
    const float of[9] = {turned.c0.x, turned.c0.y, turned.c0.z, turned.c1.x, turned.c1.y, turned.c1.z, turned.c2.x, turned.c2.y, turned.c2.z};
    s.placedRot = 0u;
    for (int i = 0; i < 9; ++i)
        if (now[i] != of[i]) s.placedRot = 1u;
    if (s.placedRot != 0u) std::memcpy(car.place.iso, now, sizeof now);
    s.groundedPrev = static_cast<std::uint8_t>((c.body.parameters.linearDampingScale == 0.0f && c.body.parameters.forceScale == k.fsGrounded ? 1u : 0u) |
                                               model::kOldFeedback);
    s.magnetPull = 0u;   // (the scripts' own gravity has it: MakeCar)
    s.spawnInitialized = c.race.playerSpawnLocation.present ? 1u : 0u;
}

// Whether MakeCar would leave `k`, which it made before, as it is: so it is at nearly every tick. All that MakeCar reads of the
// car is compared here, or cannot have changed.
__device__ __noinline__ inline bool Made(const ScriptMap &map, const Run &run, const ScriptCar &car, const CarForceConsts &k) {
    using detail::Differs;
    const auto &packed = *run.packed;
    if (car.takenSetup != run.setup || map.changesShapes != 0u || packed.shapeCount != 0u) return false;
    if (packed.materialCount != 0u && (run.materialsWritten || car.takenMaterials != 0u)) return false;
    if (packed.facts.firstCurve < 32u && (run.written >> packed.facts.firstCurve) != 0u) return false;
    if ((run.written != 0u || car.takenWritten != 0u) && !detail::SameNumbers(run.car->tuning, car.taken)) return false;
    const CudaCandidatePhysicsState &c = car.state;
    const CHmsDynaParams &body = c.body.parameters;
    std::uint32_t differs = Differs(k.mass, body.mass) | Differs(k.inertiaInvBody[0], body.bodyInertiaLike.basisX.x) |
                            Differs(k.inertiaInvBody[1], body.bodyInertiaLike.basisY.y) | Differs(k.inertiaInvBody[2], body.bodyInertiaLike.basisZ.z) |
                            Differs(k.com, body.localCenterOfMass) | Differs(k.angularDampingScale, body.angularDampingScale) |
                            Differs(k.bodyMaxAngularSpeed, c.body.maxAngularSpeed.present ? fv::AngularSpeedLimit(c.body.maxAngularSpeed.value) : 0.0f) |
                            Differs(k.linearSpeedCap, c.vehicle.linearSpeedCap) | Differs(k.engine.rpmMax, c.vehicle.engine.engineInputMax);
    if (run.first->raceClips.gravityVaries != 0u) differs |= Differs(k.gravity, c.raceClips.gravity);
    for (int w = 0; w < 4; ++w) {
        const auto &wheel = c.vehicle.wheels.values[w];
        differs |= Differs(k.wheel[w].rest, wheel.restPose.translation) | Differs(k.wheel[w].forcePoint, wheel.forceApplicationPoint);
    }
    return differs == 0u;
}

// The numbers of the car as the scripts have left it. `k`: kCarNumbersBytes of it are the car's own. Its fake texture is the
// one of ScriptMap::cars.
__device__ __noinline__ inline void MakeCar(const ScriptMap &map, const Run &run, ScriptCar &car, CarForceConsts &k) {
    const CudaPackedStaticConfigurationHeader &now = *run.car;
    const CudaCandidatePhysicsState &c = car.state;
    const auto &packed = *run.packed;
    const CarForceConsts &made = map.cars[run.setup];
    car.changed = 0u;
    const bool other = car.takenSetup != run.setup;
    if (other) {
        const std::uint32_t *const from = reinterpret_cast<const std::uint32_t *>(&made);
        std::uint32_t *const to = reinterpret_cast<std::uint32_t *>(&k);
        for (std::uint32_t word = 0u; word < kCarNumbersBytes / 4u; ++word) to[word] = from[word];
        k.changes = (k.changes & ~(model::kCarMagnets | model::kCarStrongMagnets)) | model::kCarOfClips;
    }
    // (a script can write into a curve that it has given the car before)
    const bool curves = packed.facts.firstCurve < 32u && (run.written >> packed.facts.firstCurve) != 0u;
    if (curves || !detail::SameNumbers(now.tuning, car.taken) || (other && run.written != 0u)) {
        fv::TakeTuning(now.tuning, k);
        const CudaTuningCurveKey *const keys = exact::tuning::Section<CudaTuningCurveKey>(run.car, now.curveKeys);
        const std::uint32_t keyCount = packed.writtenCurves != 0u
                ? packed.keysOfSetup + packed.writtenCurves * CudaPackedRaceScripts::MaximumCurveKeys
                : now.curveKeys.count;
        if (fv::TakeCurves(now.tuning, keys, keyCount, k) >= 0) car.failed = 1u;
        model::FinalizeTuning(&k);
        car.taken = now.tuning;
    }
    car.takenSetup = run.setup;
    car.takenWritten = run.written;
    if (packed.materialCount != 0u && (run.materialsWritten || car.takenMaterials != 0u)) {
        const VehicleMaterialDefinition *const materials = exact::tuning::Section<VehicleMaterialDefinition>(run.car, now.materials);
        for (std::uint32_t i = 0u; i < k.materialCount; ++i) {
            const std::uint32_t texture = made.material[i].usesFakeTexture;
            fv::TakeMaterial(materials[i], texture != 0u, k.material[i]);
        }
        model::FinalizeMaterials(&k);
        car.takenMaterials = run.materialsWritten ? 1u : 0u;
    }
    const CHmsDynaParams &body = c.body.parameters;
    k.mass = body.mass;
    k.invMass = 1.0f / body.mass;
    k.inertiaInvBody[0] = body.bodyInertiaLike.basisX.x;
    k.inertiaInvBody[1] = body.bodyInertiaLike.basisY.y;
    k.inertiaInvBody[2] = body.bodyInertiaLike.basisZ.z;
    k.com[0] = body.localCenterOfMass.x;
    k.com[1] = body.localCenterOfMass.y;
    k.com[2] = body.localCenterOfMass.z;
    k.angularDampingScale = body.angularDampingScale;
    k.bodyMaxAngularSpeed = c.body.maxAngularSpeed.present ? fv::AngularSpeedLimit(c.body.maxAngularSpeed.value) : 0.0f;
    k.linearSpeedCap = c.vehicle.linearSpeedCap;
    k.engine.rpmMax = c.vehicle.engine.engineInputMax;
    if (run.first->raceClips.gravityVaries != 0u) {
        const GmVec3 &gravity = c.raceClips.gravity;
        k.gravity[0] = gravity.x;
        k.gravity[1] = gravity.y;
        k.gravity[2] = gravity.z;
    }
    for (int w = 0; w < 4; ++w) {
        const auto &wheel = c.vehicle.wheels.values[w];
        k.wheel[w].rest[0] = wheel.restPose.translation.x;
        k.wheel[w].rest[1] = wheel.restPose.translation.y;
        k.wheel[w].rest[2] = wheel.restPose.translation.z;
        k.wheel[w].forcePoint[0] = wheel.forceApplicationPoint.x;
        k.wheel[w].forcePoint[1] = wheel.forceApplicationPoint.y;
        k.wheel[w].forcePoint[2] = wheel.forceApplicationPoint.z;
    }
    model::FinalizeBody(&k);
    car.scale = now.carScale;
    if (map.changesShapes != 0u &&
        fv::TakeShapes(exact::tuning::Section<CudaVehicleCollisionShape>(run.car, now.collisionShapes), now.collisionShapes.count,
                       &exact::facts::Wheel(run.car, 0u), car.shapes) != nullptr)
        car.failed = 1u;
}

// The force scale and damping that the body keeps until the car's next forces (GiveState): again each time that the scripts
// have had the car, also between two steps of a tick, when it may have come to the ground or left it since the tick began.
__device__ inline void GiveFeedback(const ScriptCar &car, model::CarTickIn &in) {
    in.oldScale = car.state.body.parameters.forceScale;
    in.oldDamping = car.state.body.parameters.linearDampingScale;
}

// A script can have the car moved in its next step, on top of its speed. Twin's state does not have that speed.
__device__ inline void Shift(const GmVec3 &speed, float h, TwinState &s) {
    s.pos[0] = s.pos[0] + speed.x * h;
    s.pos[1] = s.pos[1] + speed.y * h;
    s.pos[2] = s.pos[2] + speed.z * h;
}

// A tick's inputs, once the scripts have had them.
__device__ inline void GiveInputs(const ScriptCar &car, std::uint32_t tickMs, model::CarTickIn &in) {
    const CudaCandidatePhysicsState &c = car.state;
    in.gas = c.vehicle.controls.lowSpeedGateA;
    in.brake = c.vehicle.controls.lowSpeedGateB;
    in.steer = c.vehicle.controls.steeringControl;
    in.tickMs = tickMs;
    GiveFeedback(car, in);
}

// What the race's progress did, as Twin's events tell it.
__device__ inline void TellProgress(const ScriptMap &map, const ReplayRaceProgress &before, const ReplayRaceProgress &now, std::uint32_t slot,
                                    TwinState &s, race::TwRaceEvents &events) {
    const std::uint32_t accepted = now.totalCheckpointEventCount - before.totalCheckpointEventCount;
    if (now.finishCount != before.finishCount) {
        events.finish = 1u;
        slot = map.requiredCps;
    }
    if (accepted != 0u || now.finishCount != before.finishCount) {
        events.cpAccepted += accepted != 0u ? accepted : 1u;
        events.cpLastSlot = slot;
        s.acceptedEvents = static_cast<std::uint16_t>(s.acceptedEvents + (accepted != 0u ? accepted : 1u));
    }
    if (now.raceCompleted && !before.raceCompleted) events.raceCompleted = 1u;
}

// A car's numbers in a place of its own.
struct OwnNumbers {
    CarForceConsts &k;
    __device__ const CarForceConsts &Now() const { return k; }
    __device__ void Make(const ScriptMap &map, const Run &run, ScriptCar &car) {
        if (Made(map, run, car, k)) car.changed = 0u;
        else MakeCar(map, run, car, k);
    }
};

// Everything of a tick before its physics: race::TwRaceTickBegin for a map with scripts. Returns how often the car went back
// to a checkpoint.
template <class Numbers>
__device__ __noinline__ std::uint32_t BeforePhysics(const ScriptMap &map, Run &run, ScriptCar &car, Numbers numbers, const CudaControlTick &tick,
                                                    const ReplayScriptInputs &inputs, TwinState &s, race::TwRaceEvents &events) {
    CudaCandidatePhysicsState &c = car.state;
    TakeState(s, numbers.Now(), car);
    c.world.schemePeriodMs = tick.periodMs;
    c.world.tickTimeMs = tick.timeMs;
    c.vehicle.mobil.absorbContactEnabled = true;
    c.vehicle.mobil.physicsUpdatesEnabled = true;
    const ReplayRaceProgress before = c.race.progress;
    const std::uint32_t respawned = exact::race_scripts::BeforePhysics(run, tick, inputs);
    c.incrementalRespawnCount += respawned;
    c.firstStep = false;
    c.body.write = c.body.current;       // the car as the tick found it, for the frame after it
    c.body.temporary = c.body.current;
    s.tickMs = tick.timeMs;
    numbers.Make(map, run, car);
    GiveState(car, numbers.Now(), s);
    TellProgress(map, before, c.race.progress, events.cpLastSlot, s, events);
    s.raceClips.raceStarted = c.raceClips.raceStarted;
    return respawned;
}

// Whether the car passes a waypoint as it touches a race trigger now (race::detail::Checkpoint and Finish).
__device__ inline bool Passes(const ScriptMap &map, const TwinState &s, const CudaSceneActor &actor) {
    if (!actor.hasCheckpoint) return false;
    const auto role = static_cast<BlockRaceRole>(actor.checkpointRole);
    if (role == BlockRaceRole::Checkpoint)
        return actor.checkpointSlot < race::kMaxSlots && !race::detail::SlotPassed(s, actor.checkpointSlot);
    return (role == BlockRaceRole::FinishLine || role == BlockRaceRole::StartFinishLine) && s.raceCompleted == 0u && s.lapCpCount >= map.requiredCps;
}

// The car touches a race trigger.
__device__ __noinline__ inline void MeetTrigger(const ScriptMap &map, Run &run, ScriptCar &car, const CarForceConsts &k, std::uint32_t trigger, TwinState &s,
                                                race::TwRaceEvents &events) {
    if (trigger >= map.triggerCount) return;
    const CudaSceneActor &actor = exact::collision::detail::SceneSection<CudaSceneActor>(map.scene, map.scene->actors)[map.actorOfTrigger[trigger]];
    ++events.contacts;
    if (!Passes(map, s, actor)) {
        if (actor.hasCheckpoint && static_cast<BlockRaceRole>(actor.checkpointRole) == BlockRaceRole::Checkpoint && actor.respawnUsesCurrentTransform)
            s.freewheel = 0u;
        return;
    }
    TakeState(s, k, car);
    const ReplayRaceProgress before = car.state.race.progress;
    exact::race::OnTriggerContact(car.state, actor, run);
    GiveState(car, k, s);
    TellProgress(map, before, car.state.race.progress, actor.checkpointSlot, s, events);
    car.changed = 1u;
}

// ---- contacts that a script handles ----------------------------------------------------------------------------------
// On a map whose scripts have a handler for contacts the exact engines' response works through Twin's contacts.
struct ContactList {   // a scratch of cuda_collision_response.cuh
    static constexpr std::uint32_t kEnd = static_cast<std::uint32_t>(model::kRespMaxContacts);
    static constexpr float kFar = 0.05f;   // metres from which a part is not the one that the car touches
    const ScriptMap *map;
    const Run *run;
    const CudaVehicleCollisionShape *shapes;
    std::uint32_t wheelMaterial;   // that the car's tuning gives its wheels, if any
    const model::RespContact *contacts;
    std::uint8_t order[kEnd];
    std::uint8_t shapeOf[8];   // of each place in the car's tree
    std::uint32_t collisionCount;
    std::uint32_t replacementOverflowCount;
    float replacementSumX, replacementSumY, replacementSumZ;
    exact::collision::OverflowReason overflowReason;

    __device__ CudaCollision Ordered(std::uint32_t index) const {
        const model::RespContact &from = contacts[order[index]];
        CudaCollision to;
        to.separation = {from.Sep[0], from.Sep[1], from.Sep[2]};
        to.impulseNormal = {from.N[0], from.N[1], from.N[2]};
        to.contactPoint = {from.P[0], from.P[1], from.P[2]};
        to.movingShapeIndex = shapeOf[from.shape & 7u];
        const CudaVehicleCollisionShape &shape = shapes[to.movingShapeIndex];
        to.materialA = shape.wheelIndex != UINT32_MAX && wheelMaterial < EPlugSurfaceMaterialId_Count ? wheelMaterial : shape.surfaceMaterial;
        to.materialB = from.material;
        to.staticActorIndex = (from.flags & model::kRespTrigger) != 0u ? map->actorOfTrigger[from.peerId] : from.peerId - 1u;
        to.staticSurfaceIndex = Surface(to.staticActorIndex, to.contactPoint);
        return to;
    }

private:
    // How far a point in the part's own measure is from its triangles. 0 for a part without any.
    __device__ float Away(const CudaSceneSurface &surface, const GmVec3 &at) const {
        if (surface.triangleCount == 0u) return 0.0f;
        const auto *cells = exact::collision::detail::SceneSection<CudaSceneOctreeCell>(map->scene, map->scene->octreeCells) + surface.firstOctreeCell;
        const auto *triangles = exact::collision::detail::SceneSection<CudaSceneTriangle>(map->scene, map->scene->triangles) + surface.firstTriangle;
        const auto *vertices = exact::collision::detail::SceneSection<GmVec3>(map->scene, map->scene->vertices) + surface.firstVertex;
        float least = kFar;
        for (std::uint32_t cell = 0u; cell < surface.octreeCellCount;) {
            const GmBoxAligned &box = cells[cell].bounds;
            if (fabsf(at.x - box.center.x) > box.halfExtents.x + kFar || fabsf(at.y - box.center.y) > box.halfExtents.y + kFar ||
                fabsf(at.z - box.center.z) > box.halfExtents.z + kFar) {
                cell += cells[cell].subtreeEntryCount;
                continue;
            }
            if (cells[cell].containsTriangle != 0u) {
                const CudaSceneTriangle &triangle = triangles[cells[cell].triangleIndex];
                const model::V3 n = Vector(triangle.normal), p = Vector(at);
                const model::V3 corners[3] = {Vector(vertices[triangle.vertexIndices[0]]), Vector(vertices[triangle.vertexIndices[1]]),
                                              Vector(vertices[triangle.vertexIndices[2]])};
                float away = fabsf(model::dot(n, p - corners[0]));
                float outside[2] = {0.0f, 0.0f};   // of the triangle, by either order of its corners
                for (int i = 0; i < 3; ++i) {
                    const model::V3 side = model::cross(n, corners[(i + 1) % 3] - corners[i]);
                    const float length = sqrtf(model::dot(side, side));
                    const float inside = length > 0.0f ? model::dot(side, p - corners[i]) / length : 0.0f;
                    outside[0] = fmaxf(outside[0], -inside);
                    outside[1] = fmaxf(outside[1], inside);
                }
                away = fmaxf(away, fminf(outside[0], outside[1]));
                least = fminf(least, away);
            }
            ++cell;
        }
        return least;
    }
    __device__ static model::V3 Vector(const GmVec3 &v) { return model::V3{v.x, v.y, v.z}; }

    // From the world to a part: of a block that moves, where it is now.
    __device__ GmIso4 ToPart(const CudaSceneSurface &surface, std::uint32_t index) const {
        namespace collision = exact::collision::detail;
        const CudaPackedSceneHeader *scene = map->scene;
        if (!collision::Moves(scene, index)) return surface.worldToLocal;
        const CudaSceneSurfaceMotion motion = collision::SceneSection<CudaSceneSurfaceMotion>(scene, scene->surfaceMotions)[index];
        Run::BlockPlace place;
        GmIso4 location = run->FindBlock(surface.actorIndex, place) && place.moved
                                  ? place.location
                                  : collision::MoverLocation(scene, collision::SceneSection<CudaSceneMover>(scene, scene->movers)[motion.mover],
                                                             run->candidate->raceClips.blockClockMs);
        const GmIso4 *links = collision::SceneSection<GmIso4>(scene, scene->motionLinks) + motion.firstLink;
        for (std::uint32_t link = 0u; link < motion.linkCount; ++link) location = collision::Compose(links[link], location);
        return collision::Inverse(location);
    }

    // Which part of a block is there: the nearest one. A script can ask for its name.
    __device__ std::uint32_t Surface(std::uint32_t actor, const GmVec3 &point) const {
        const std::uint32_t begin = map->firstSurface[actor], end = map->firstSurface[actor + 1u];
        if (end - begin < 2u) return begin;
        const auto *surfaces = exact::collision::detail::SceneSection<CudaSceneSurface>(map->scene, map->scene->surfaces);
        std::uint32_t nearest = begin;
        float least = 3.0e38f;
        for (std::uint32_t i = begin; i < end; ++i) {
            const GmBoxAligned &box = surfaces[i].localBounds;
            const GmVec3 at = exact::collision::detail::TransformPoint(ToPart(surfaces[i], i), point);
            const float x = fmaxf(fabsf(at.x - box.center.x) - box.halfExtents.x, 0.0f), y = fmaxf(fabsf(at.y - box.center.y) - box.halfExtents.y, 0.0f),
                        z = fmaxf(fabsf(at.z - box.center.z) - box.halfExtents.z, 0.0f);
            float away = sqrtf(x * x + y * y + z * z);
            if (away < kFar) away = fmaxf(away, Away(surfaces[i], at));   // (the boxes of parts overlap)
            if (away < least) {
                least = away;
                nearest = i;
            }
        }
        return nearest;
    }
};

// model::RespondR and race::TwRaceOnTriggerHits. `out`: no triggers, they are done.
__device__ __noinline__ inline void RespondToAll(const ScriptMap &map, Run &run, ScriptCar &car, const CarForceConsts &k, const model::M3 &before,
                                                 const model::RespContact *contacts, int count, TwinState &s, race::TwRaceEvents &events, model::RespTick &tick,
                                                 model::RespOut &out) {
    out.triggerCount = 0u;
    out.arms = 0u;
    out.replacement[0] = out.replacement[1] = out.replacement[2] = 0.0f;
    if (count <= 0) return;
    TakeState(s, k, car);
    CudaCandidatePhysicsState &c = car.state;
    c.body.write.rotation = detail::MatrixOf(before);
    auto &body = c.body.current;
    body.inverseInertiaWorld = exact::dynamics::detail::Compose(
            exact::dynamics::detail::Compose(exact::dynamics::detail::Transpose(body.rotation), c.body.parameters.bodyInertiaLike), body.rotation);
    for (int w = 0; w < 4; ++w) {
        auto &wheel = c.vehicle.wheels.values[w];
        wheel.currentPose = wheel.restPose;
        wheel.currentPose.translation.y -= wheel.realTime.damperAbsorb;
    }
    auto &counts = c.vehicle.contacts;
    counts.wheelContactCount = 0u;
    counts.bodyContactCount = 0u;
    counts.bodyContactNormalSum = {};
    ContactList list;
    list.map = &map;
    list.run = &run;
    list.shapes = exact::tuning::Section<CudaVehicleCollisionShape>(run.car, run.car->collisionShapes);
    list.wheelMaterial = static_cast<std::uint32_t>(run.car->tuning.contactResponse.singleMaterial);
    list.contacts = contacts;
    list.collisionCount = static_cast<std::uint32_t>(count);
    list.replacementOverflowCount = 0u;
    list.replacementSumX = list.replacementSumY = list.replacementSumZ = 0.0f;
    for (std::uint8_t &shape : list.shapeOf) shape = 0u;
    for (std::uint32_t i = 0u; i < run.car->collisionShapes.count; ++i) list.shapeOf[list.shapes[i].traversalOrder & 7u] = static_cast<std::uint8_t>(i);
    model::RespSortOrder(contacts, count, list.order);
    const ReplayRaceProgress progress = c.race.progress;
    if (exact::collision::Respond<false, true, true>(map.scene, run.car, c, list, run) != exact::collision::Status::Success) car.failed = 1u;
    exact::dynamics::PostCollision<true>(c.body, list);
    tick.wheelContacts += counts.wheelContactCount;
    tick.bodyContacts += counts.bodyContactCount;
    tick.bodyNormalSum[0] += counts.bodyContactNormalSum.x;
    tick.bodyNormalSum[1] += counts.bodyContactNormalSum.y;
    tick.bodyNormalSum[2] += counts.bodyContactNormalSum.z;
    GiveState(car, k, s);
    std::uint32_t slot = events.cpLastSlot;
    for (int word = 0; word < 2; ++word) {   // (of more than one the last does)
        const std::uint32_t added = c.race.checkpointSlotsPassed.words[word];
        for (std::uint32_t bit = 0u; bit < 32u; ++bit)
            if ((added >> bit & 1u) != 0u && progress.totalCheckpointEventCount != c.race.progress.totalCheckpointEventCount) slot = 32u * word + bit;
    }
    TellProgress(map, progress, c.race.progress, slot, s, events);
    car.changed = 1u;
}

// ---- the end of a tick -----------------------------------------------------------------------------------------------
// What the exact engines show the scripts of the step (AfterContacts), and what the scripts keep of it. Returns how often
// scripts have put the car back during the step.
__device__ __noinline__ inline std::uint32_t AfterPhysics(Run &run, ScriptCar &car, const CarForceConsts &k, const model::RespTick &tick, const TwinState &s) {
    CudaCandidatePhysicsState &c = car.state;
    const GmMat3 rotation = c.body.temporary.rotation;
    TakeState(s, k, car);
    c.body.write = c.body.temporary;
    c.body.write.rotation = rotation;
    auto &contacts = c.vehicle.contacts;
    contacts.wheelContactCount = tick.wheelContacts;
    contacts.bodyContactCount = tick.bodyContacts;
    contacts.bodyContactNormalSum = {tick.bodyNormalSum[0], tick.bodyNormalSum[1], tick.bodyNormalSum[2]};
    exact::vehicle::force_detail::UpdateTurbo(c.vehicle, s.tickMs);
    exact::vehicle::AfterContacts(c, Configuration(run));
    const std::uint32_t respawned = exact::race_scripts::Stepped(run);
    c.incrementalRespawnCount += respawned;
    return respawned;
}

}  // namespace tw::scripts

#endif
