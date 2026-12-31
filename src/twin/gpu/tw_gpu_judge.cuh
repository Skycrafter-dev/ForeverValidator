// Twin GPU engine: the session judge's targets beyond the hand-written ones (tw_gpu_session.cu OnTick): condition
// programs, scripted objectives, checkpoint and distance targets, custom volumes, the entry speed option. The
// evaluation is FV's own CUDA code (extract_cuda_search.py --judge: the evaluator configuration, DeviceSample,
// EvaluateState and the per-tick functions, qualifiers kept) over stand-ins of FV's state types that carry only the
// members it reads, filled from the twin state as the host's TwinPhysics::ReadFull fills FV's. The judge order is
// the kernel's (SimulateSearchCandidatesKernel): condition, scripted, distance reached, checkpoint, EvaluateState.
// FV-free: no FV header; the generated file is FV source copied at build time.
#ifndef TW_GPU_JUDGE_CUH
#define TW_GPU_JUDGE_CUH

#include <cstddef>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>

#include <forevervalidator/experimental/around_walls_table.h>
#include <forevervalidator/experimental/car_trigger_distance.h>
#include <forevervalidator/experimental/ellipsoid_distance.h>
#include <forevervalidator/experimental/gate_entry.h>
#include <forevervalidator/experimental/pose_secondary.h>
#include <forevervalidator/experimental/trigger_groups.h>
#include <forevervalidator/experimental/trigger_zone.h>
#include <forevervalidator/experimental/body_angular_velocity.h>

#include "simulation/backends/scripted_lines.h"
#include "race_clip_cars.h"
#include "tw_gpu_session.h"
#include "tw_gpu_scripts.cuh"
#include "tw_race.h"
#include "tw_search_angle.h"

namespace tw::gpu::dev {
// TMUnlimiterMovedLocation (tw_gpu_k_moving.cu)
__device__ GmIso4 MovedBlockLocation(const tmunlimiter_motion::Keys &motion, const GmIso4 &placed, std::uint32_t clockMs);
}  // namespace tw::gpu::dev

namespace tw::gpu::fvjudge {

using dev::MovedBlockLocation;
namespace scripted_lines = ::forevervalidator::simulation::scripted_lines;

// ---- FV's state types, the members the evaluator reads ----
struct GmVec3 {
    float x, y, z;
};
struct GmQuat {
    float x, y, z, w;
};
struct GmMat3 {
    GmVec3 basisX, basisY, basisZ;
};
struct GmIso4 {
    GmMat3 rotation;
    GmVec3 translation;
};
namespace CHmsDyna {
struct CHmsStateDyna {
    GmQuat rotationQuat;
    GmMat3 rotation;
    GmVec3 position, linearSpeed, angularSpeed;
};
}  // namespace CHmsDyna
namespace CSceneVehicleCar {
enum ETurboType { ETurboType_Inactive = 0, ETurboType_Direct = 1, ETurboType_Roulette = 2 };
}
enum CSceneVehicleCarBurnoutPhase : std::uint32_t { CSceneVehicleCarBurnoutPhase_Inactive = 0u };
enum class EChallengePlayMode : std::uint32_t { Race = 0u, Platform = 1u, Puzzle = 2u, Crazy = 3u, Shortcut = 4u, Stunts = 5u };
struct ReplayRaceProgress {
    std::uint32_t checkpointCount, finishCount, lastPrepareTimeMs, lastAcceptedBlockId, currentLapCheckpointCount,
            totalCheckpointEventCount, completedLapCount, requiredLapCount, requiredCheckpointCount;
    bool raceCompleted;
};
struct CudaCheckpointSlots {
    static constexpr std::size_t WordBits = 32u;
    static constexpr std::size_t WordCount = 2u + race::kMoreSlotWords;   // the twin's slots (race::kMaxSlotsWithMore)
    std::uint32_t words[WordCount];
};
struct WheelRealTime {
    bool contactPresent, slipping;
    std::uint32_t contactMaterial;
};
struct Vehicle {
    struct {
        struct {
            GmVec3 localLinearSpeed;
        } physicsCurrent;
    } frameHistory;
    struct {
        bool forcedLowSpeedFriction;
        float lowSpeedGateA, lowSpeedGateB, steeringControl;   // the tick's inputs (OnTickTargets)
    } controls;
    struct {
        bool lateralSlowDownContactActive;
    } contacts;
    struct {
        std::uint32_t count;
        struct {
            WheelRealTime realTime;
            GmIso4 currentPose;   // the collision shape's pose on the body
        } values[4];
    } wheels;
    struct {
        bool useLowSpeedGateB;
        int gearIndex;
        float engineInputMemory;
    } engine;
    struct {
        float steerAngle;
    } radiusSteering;
    struct {
        CSceneVehicleCar::ETurboType type;
        float type2Phase, impulseScale;
    } turbo;
    struct {
        CSceneVehicleCarBurnoutPhase burnoutPhase;
    } gearedDrive;
};
struct CudaCandidatePhysicsState {
    struct {
        CHmsDyna::CHmsStateDyna current, temporary;
    } body;
    Vehicle vehicle;
    struct {
        CudaCheckpointSlots checkpointSlotsPassed;
        std::uint32_t replayPlayMode;
        ReplayRaceProgress progress;
    } race;
    struct {
        GmVec3 carScale;
        std::uint32_t blockClockMs;
        std::uint32_t car;   // always the race's own
    } raceClips;
};
namespace cuda::facts {
__device__ inline std::uint32_t WheelCount(const Vehicle &vehicle) { return vehicle.wheels.count; }
}  // namespace cuda::facts
struct CudaPackedSceneHeader {};
// The twin's progress names the slot of the tick's last accepted passage in lastAcceptedBlockId.
__device__ inline std::uint32_t CheckpointSlotOfBlock(const CudaPackedSceneHeader *, std::uint32_t slot) { return slot; }
// The evaluator's body-axis angular rates and latest-tick history (FV headers, the same host/device functions).
namespace experimental {
using ::forevervalidator::experimental::ProjectBodyAngularVelocity;
using ::forevervalidator::experimental::TemporalHistory;
using ::forevervalidator::experimental::kMaximumTemporalPredicates;
}  // namespace experimental

namespace experimental::around_walls {
using ::forevervalidator::experimental::around_walls::Path;
// The query with a corner it needs not filled yet: marked for the host (as PathTo marks it) and answered without the
// table's fallback search, which every tick of every lane would run until the batch ends; the batch runs again once
// the host has filled the marked corners (the session's FillDeviceMissedCorners), so this answer is never used.
__device__ inline Path PathTo(const unsigned char *bytes, double x, double y, double z) {
    namespace aw = ::forevervalidator::experimental::around_walls;
    const aw::detail::Table table(bytes);
    const aw::Corner *corners = table.Array<aw::Corner>(table.header->corners);
    const aw::detail::V center{x, y, z};
    std::uint64_t around[8];
    table.CornersAround(center, around);
    std::uint64_t floorPoints[aw::kFloorPoints];
    const int floorCount = table.FloorPointsAround(center, floorPoints);
    bool missing = false;
    for (int c = 0; c < 8; ++c) {
        if (corners[around[c]].direct == aw::kCornerUnfilled) {
            aw::detail::MarkMissed(bytes, around[c]);
            missing = true;
        }
    }
    for (int f = 0; f < floorCount; ++f) {
        if (corners[floorPoints[f]].direct == aw::kCornerUnfilled) {
            aw::detail::MarkMissed(bytes, floorPoints[f]);
            missing = true;
        }
    }
    return missing ? Path{} : aw::PathTo(bytes, x, y, z);
}
}  // namespace experimental::around_walls

// Verbatim CUDA source: its switches cover only the kinds each function handles (nvcc does not warn about the others).
#define FV_VOLUME_HD __host__ __device__
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wswitch"
#endif
#include "twin_cuda_judge_extract.inc"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#undef FV_VOLUME_HD

#include "tw_gpu_distance.cuh"

// ---- the twin state as the evaluator's state (TwinPhysics::ReadFull) ----
__device__ inline void SetAxes(CHmsDyna::CHmsStateDyna &b, const float q[4]) {   // GmMat3::Set(GmQuat)
    const float twoX = q[0] * 2.0f, twoY = q[1] * 2.0f, twoZ = q[2] * 2.0f;
    const float xw2 = q[3] * twoX, yw2 = q[3] * twoY, zw2 = q[3] * twoZ;
    const float xx2 = q[0] * twoX, xy2 = q[0] * twoY, xz2 = q[0] * twoZ;
    const float yy2 = q[1] * twoY, yz2 = q[1] * twoZ, zz2 = q[2] * twoZ;
    b.rotation.basisX = {__fsub_rn(__fsub_rn(1.0f, yy2), zz2), __fadd_rn(xy2, zw2), __fsub_rn(xz2, yw2)};
    b.rotation.basisY = {__fsub_rn(xy2, zw2), __fsub_rn(__fsub_rn(1.0f, xx2), zz2), __fadd_rn(yz2, xw2)};
    b.rotation.basisZ = {__fadd_rn(xz2, yw2), __fsub_rn(yz2, xw2), __fsub_rn(__fsub_rn(1.0f, xx2), yy2)};
}

// What scripts have made of the car (TwinScriptPhysics::Read).
__device__ inline void ReadScripts(const model::TwinState &s, const dev::ScriptedCar &scripts, CudaCandidatePhysicsState &state) {
    state.raceClips.carScale = {scripts.scale[0], scripts.scale[1], scripts.scale[2]};
    state.raceClips.car = static_cast<std::uint16_t>(scripts.car);
    CHmsDyna::CHmsStateDyna &b = state.body.current;
    static_assert(sizeof b.rotation == 9u * sizeof(float));
    memcpy(&b.rotation, scripts.rotation, sizeof b.rotation);
    const auto dot = [](const GmVec3 &a, const GmVec3 &v) {
        return __fadd_rn(__fadd_rn(__fmul_rn(a.x, v.x), __fmul_rn(a.y, v.y)), __fmul_rn(a.z, v.z));
    };
    state.vehicle.frameHistory.physicsCurrent.localLinearSpeed = {
            dot(b.linearSpeed, b.rotation.basisX), dot(b.linearSpeed, b.rotation.basisY), dot(b.linearSpeed, b.rotation.basisZ)};
    for (int i = 0; i < 4; ++i) {
        GmIso4 &pose = state.vehicle.wheels.values[i].currentPose;
        static_assert(sizeof pose == 12u * sizeof(float));
        memcpy(&pose, scripts.wheelRest[i], sizeof pose);
        pose.translation.y = __fsub_rn(pose.translation.y, s.absorb[i]);
    }
}

// The race's part of the state.
__device__ __forceinline__ void ReadRace(const model::TwinState &s, std::uint32_t cpLastSlot, const JudgeConfig &c, CudaCandidatePhysicsState &state) {
    state.race.checkpointSlotsPassed.words[0] = s.cpSlots[0];
    state.race.checkpointSlotsPassed.words[1] = s.cpSlots[1];
    for (std::uint32_t w = 0u; w < race::kMoreSlotWords; ++w)
        state.race.checkpointSlotsPassed.words[2u + w] = c.requiredCheckpoints >= race::kMaxSlots ? race::detail::MoreSlotWord(s, w) : 0u;
    state.race.replayPlayMode = c.playMode;
    ReplayRaceProgress &r = state.race.progress;
    r.checkpointCount = s.cpCount;
    r.finishCount = s.finishCount;
    r.lastPrepareTimeMs = s.tickMs;
    r.lastAcceptedBlockId = cpLastSlot;
    r.currentLapCheckpointCount = s.lapCpCount;
    r.totalCheckpointEventCount = s.cpEvents;
    r.completedLapCount = s.laps;
    r.requiredLapCount = c.requiredLaps;
    r.requiredCheckpointCount = c.requiredCheckpoints;
    r.raceCompleted = s.raceCompleted != 0u;
}

// scripts: the car on a map with scripts, else null (never looked at without kScripts). Without them, only what the
// target and the programs read (JudgeConfig::reads).
template <bool kScripts = false>
__device__ inline void ReadState(const model::TwinState &s, const PreviousTick &previous, std::uint32_t cpLastSlot,
                                 const JudgeConfig &c, CudaCandidatePhysicsState &state, const dev::ScriptedCar *scripts = nullptr) {
    const std::uint32_t reads = kScripts ? static_cast<std::uint32_t>(kReadsAll) : c.reads;
    CHmsDyna::CHmsStateDyna &b = state.body.current, &before = state.body.temporary;
    b.position = {s.pos[0], s.pos[1], s.pos[2]};
    b.linearSpeed = {s.vel[0], s.vel[1], s.vel[2]};
    b.angularSpeed = {s.angVel[0], s.angVel[1], s.angVel[2]};
    b.rotationQuat = {s.quat[0], s.quat[1], s.quat[2], s.quat[3]};
    before.position = {previous.position[0], previous.position[1], previous.position[2]};
    before.linearSpeed = {previous.velocity[0], previous.velocity[1], previous.velocity[2]};
    if ((reads & kReadsAxes) != 0u) {
        SetAxes(b, s.quat);
        const auto dot = [](const GmVec3 &a, const GmVec3 &v) {
            return __fadd_rn(__fadd_rn(__fmul_rn(a.x, v.x), __fmul_rn(a.y, v.y)), __fmul_rn(a.z, v.z));
        };
        state.vehicle.frameHistory.physicsCurrent.localLinearSpeed = {
                dot(b.linearSpeed, b.rotation.basisX), dot(b.linearSpeed, b.rotation.basisY), dot(b.linearSpeed, b.rotation.basisZ)};
    }
    if ((reads & kReadsBefore) != 0u) {
        before.angularSpeed = {previous.angular[0], previous.angular[1], previous.angular[2]};
        before.rotationQuat = {previous.quat[0], previous.quat[1], previous.quat[2], previous.quat[3]};
        SetAxes(before, previous.quat);
    }
    state.vehicle.wheels.count = 4u;
    if ((reads & kReadsWheels) != 0u) {
        for (int i = 0; i < 4; ++i)
            state.vehicle.wheels.values[i].realTime = {s.contact[i] != 0u, s.slipping[i] != 0u, s.surface[i]};
    }
    if ((reads & kReadsShapes) != 0u) {
        const CudaSearchEvaluatorConfiguration &evaluator = *static_cast<const CudaSearchEvaluatorConfiguration *>(c.evaluator);
        const std::uint32_t car = c.clips != nullptr && c.clips->models != nullptr ? c.clips->models[s.raceClips.setup] : 0u;
        const float(*rest)[12] = car == 0u ? evaluator.wheelShapeRestPoses : evaluator.otherCars[car - 1u].wheelShapeRestPoses;
        const float scale = c.clips != nullptr && c.clips->scales != nullptr ? c.clips->scales[s.raceClips.setup] : 1.0f;
        state.raceClips.carScale = {scale, scale, scale};
        state.raceClips.car = static_cast<std::uint16_t>(car);
        state.raceClips.blockClockMs =
                c.clips != nullptr && c.clips->blocks != nullptr ? model::BlockClockOf(*c.clips->blocks, s.raceClips.blockTicks) : 0u;
        for (int i = 0; i < 4; ++i) {
            // at rest, lowered by the damper's absorb (FV's wheel update)
            GmIso4 &pose = state.vehicle.wheels.values[i].currentPose;
            pose.rotation = {{rest[i][0], rest[i][1], rest[i][2]}, {rest[i][3], rest[i][4], rest[i][5]},
                             {rest[i][6], rest[i][7], rest[i][8]}};
            pose.translation = {__fmul_rn(rest[i][9], scale), __fadd_rn(__fmul_rn(rest[i][10], scale), -s.absorb[i]),
                                __fmul_rn(rest[i][11], scale)};
        }
    }
    if ((reads & kReadsCar) != 0u) {
        state.vehicle.controls.forcedLowSpeedFriction = s.freewheel != 0u;
        state.vehicle.contacts.lateralSlowDownContactActive = s.latContact != 0u;
        state.vehicle.engine.useLowSpeedGateB = s.reverse != 0u;
        state.vehicle.engine.gearIndex = s.gear;
        state.vehicle.engine.engineInputMemory = s.rpm;
        state.vehicle.radiusSteering.steerAngle = 0.0f;   // the legacy steering model's (not a twin car)
        state.vehicle.turbo.type = static_cast<CSceneVehicleCar::ETurboType>(s.trbType);
        state.vehicle.turbo.type2Phase = s.trbPhase;
        state.vehicle.turbo.impulseScale = s.trbScale;
        state.vehicle.gearedDrive.burnoutPhase = static_cast<CSceneVehicleCarBurnoutPhase>(s.brnPhase);
    }
    if ((reads & kReadsRace) != 0u) ReadRace(s, cpLastSlot, c, state);
    else state.race.progress.raceCompleted = s.raceCompleted != 0u;
    if constexpr (kScripts) ReadScripts(s, *scripts, state);
}

// The tick's inputs as the car took them (not twin state: the control word's).
__device__ __forceinline__ void ReadInputs(std::uint32_t control, CudaCandidatePhysicsState &state) {
    const race::TwTickInputs inputs = race::TwCtlPhysicsInputs(control);
    state.vehicle.controls.lowSpeedGateA = inputs.gas;
    state.vehicle.controls.lowSpeedGateB = inputs.brake;
    state.vehicle.controls.steeringControl = inputs.steer;
}

__device__ inline void SetBest(JudgeState &j, const DeviceSample &s, std::uint32_t evaluationTick) {
    j.score = s.score;
    j.timeMs = s.timeMs;
    j.detail0 = s.detail0;
    j.detail1 = s.detail1;
    j.evaluationTick = evaluationTick;
    j.valid = 1u;
    j.preciseFinish = s.preciseFinish ? 1u : 0u;
}

__device__ inline std::uint8_t Invalid(JudgeState &j) {   // TickJudge::Invalidate
    j.score = j.timeMs = j.detail0 = j.detail1 = 0.0;
    j.evaluationTick = 0u;
    j.valid = 0u;
    j.preciseFinish = 0u;
    return kJudgeInvalid;
}

// The run is over: its best stands if it met the conditions' windowed rules (TickJudge::Settle).
__device__ inline std::uint8_t Settle(const CudaSearchEvaluatorConfiguration &e, JudgeState &j) {
    if (e.conditionWindowCount != 0u && !ConditionWindowsMet(e, j.windowsMet)) Invalid(j);
    return kJudgeDone;
}
// The target has its result: with windowed rules still open, the run goes on to judge them.
__device__ inline std::uint8_t TargetDone(const CudaSearchEvaluatorConfiguration &e, JudgeState &j, std::int64_t publicTime) {
    if (e.conditionWindowCount != 0u && publicTime < e.conditionWindowsEndMs) {
        j.targetDone = 1u;
        return kJudgeContinue;
    }
    return Settle(e, j);
}

static_assert(sizeof(PreviousTick::values) / sizeof(double) == CudaSearchMaximumPreviousValues);

// The values the programs read as the previous tick's (ReadPreviousValues: car and wheel values), from the judged
// tick's state for the next one (TickJudge::Previous).
template <bool kScripts = false>
__device__ inline void RememberValues(const JudgeConfig &c, const model::TwinState &s, std::uint32_t control, PreviousTick &previous,
                                      const dev::ScriptedCar *scripts = nullptr) {
    if (c.targets == 0u || c.evaluator == nullptr) return;
    const CudaSearchEvaluatorConfiguration &e = *static_cast<const CudaSearchEvaluatorConfiguration *>(c.evaluator);
    if (e.previousValueCount == 0u) return;
    CudaCandidatePhysicsState state;
    ReadState<kScripts>(s, previous, 0xFFFFFFFFu, c, state, scripts);
    ReadInputs(control, state);
    ReadPreviousValues(e, state, previous.values);
}

// 1: a candidate that can no longer beat the batch's incumbent in time ends at once, and a distance is only measured where it can
// count (below); 0: every candidate to its end
#ifndef TW_GPU_PRUNE_TARGETS
#define TW_GPU_PRUNE_TARGETS 1
#endif
// 1: checkpoint and distance targets without conditions read only what they need of the state; 0: all of it
#ifndef TW_GPU_LEAN_TARGETS
#define TW_GPU_LEAN_TARGETS 1
#endif
constexpr double kNotReached = 5e11;   // Distance: a score from here on is a distance (1e12 and more, or a car's depth in the trigger less), below it the time the target was reached

// Whether the tick at publicTime and every later one can only give a worse time than the batch's incumbent. The session's
// choice among a batch's candidates and the incumbent (Execute: the best pick, the count of improvements, both only of scores
// at least as good as the incumbent's) is then the same without this candidate's result.
__device__ __forceinline__ bool TooLate(const JudgeConfig &c, CudaSearchEvaluatorKind kind, std::int64_t publicTime) {
    if (TW_GPU_PRUNE_TARGETS == 0 || c.incumbentValid == 0u || c.maximize != 0u) return false;
    const double time = static_cast<double>(publicTime);
    switch (kind) {
    case CudaSearchEvaluatorKind::Distance:
    case CudaSearchEvaluatorKind::CheckpointEvent:
    case CudaSearchEvaluatorKind::ConditionTimeEarliest: return time > c.incumbentScore;
    case CudaSearchEvaluatorKind::GateEntry:   // (a crossing's time is within the tick)
        return c.incumbentScore < ::forevervalidator::experimental::gate_entry::kMissScoreBase &&
               time - static_cast<double>(c.tickDurationMs) > c.incumbentScore;
    case CudaSearchEvaluatorKind::VolumeEntry:
    case CudaSearchEvaluatorKind::CustomVolumeEntry:   // (a time within the tick; the entry speed option has no time)
        return (c.optionFlags & CudaSearchEntrySpeed) == 0u && time - static_cast<double>(c.tickDurationMs) > c.incumbentScore;
    default: return false;
    }
}

// Distance at a tick that did not reach the target (EvaluateState's case and the judge's rest), measured only where it can be
// better than the judge's best and not worse than the incumbent.
__device__ inline void MeasureDistance(const JudgeConfig &c, const CudaSearchEvaluatorConfiguration &e, const CudaCandidatePhysicsState &state,
                                       std::int64_t publicTime, JudgeState &j) {
    const std::uint32_t index = j.evaluationIndex++;
    double limit = j.valid != 0u ? j.score : 1e301;
    if (TW_GPU_PRUNE_TARGETS != 0 && c.incumbentValid != 0u) {
        if (c.incumbentScore < kNotReached) return;   // it reached the target: no distance beats that
        limit = fmin(limit, c.incumbentScore);
    }
    const double before = 1e12 + distance_target::EventsBeforeTarget(e, state.race.progress) * 1e6;
    const DistanceFast *fast = static_cast<const DistanceFast *>(c.distanceFast);
    const double cutoff = limit - before + 1e-3;   // (scores are 1e-4 apart)
    const GmVec3 &size = state.raceClips.carScale;
    const double distance =
            fast != nullptr && state.raceClips.car == 0u && size.x == 1.0f && size.y == 1.0f && size.z == 1.0f
                    ? CarDistanceWithin(e, *fast, state.race.checkpointSlotsPassed, state.body.current.position, state.body.current.rotationQuat,
                                        cutoff)
                    : distance_target::CarDistance(e, state.race.checkpointSlotsPassed, state.body.current.position,
                                                   state.body.current.rotationQuat, state.raceClips.car, size, state.raceClips.blockClockMs);
    if (distance >= 1e300 || !(distance < cutoff)) return;
    const double score = before + distance;
    if (j.valid != 0u && !(score < j.score)) return;
    j.score = score;
    j.timeMs = static_cast<double>(publicTime);
    j.detail0 = distance;
    j.detail1 = 0.0;
    j.evaluationTick = index;
    j.valid = 1u;
    j.preciseFinish = 0u;
}

// OnTickTargets for the checkpoint and distance targets without conditions, windowed rules or a history.
__device__ inline std::uint8_t OnTickLean(const JudgeConfig &c, const CudaSearchEvaluatorConfiguration &e, const model::TwinState &s,
                                          const PreviousTick &previous, std::uint32_t cpLastSlot, std::int64_t publicTime, JudgeState &j) {
    CudaCandidatePhysicsState state;
    ReadRace(s, cpLastSlot, c, state);
    const bool distance = e.kind == CudaSearchEvaluatorKind::Distance;
    const CheckpointProgressBefore before{previous.counters[0], previous.counters[1], previous.counters[2], previous.counters[3]};
    if (CheckpointEventAccepted(e, state, before, nullptr)) {   // (DistanceTargetReached is the same)
        if (!distance || !j.valid || static_cast<double>(publicTime) < j.score) {
            DeviceSample sample;
            sample.score = static_cast<double>(publicTime);
            sample.timeMs = static_cast<double>(publicTime);
            SetBest(j, sample, j.evaluationIndex);
        }
        return kJudgeDone;
    }
    if (!distance) {
        ++j.evaluationIndex;
        return state.race.progress.raceCompleted ? kJudgeDone : kJudgeContinue;
    }
    state.body.current.position = {s.pos[0], s.pos[1], s.pos[2]};
    state.body.current.rotationQuat = {s.quat[0], s.quat[1], s.quat[2], s.quat[3]};
    const float scale = c.clips != nullptr && c.clips->scales != nullptr ? c.clips->scales[s.raceClips.setup] : 1.0f;
    state.raceClips.carScale = {scale, scale, scale};
    state.raceClips.car = c.clips != nullptr && c.clips->models != nullptr ? static_cast<std::uint16_t>(c.clips->models[s.raceClips.setup]) : 0u;
    state.raceClips.blockClockMs =
            c.clips != nullptr && c.clips->blocks != nullptr ? model::BlockClockOf(*c.clips->blocks, s.raceClips.blockTicks) : 0u;
    MeasureDistance(c, e, state, publicTime, j);
    return kJudgeContinue;
}

// The Gates target (the kernel's EvaluateGates): what an attempt keeps of it from tick to tick lies where the held
// velocity's window does.
__device__ __noinline__ std::uint8_t OnTickGates(const JudgeConfig &c, const CudaSearchEvaluatorConfiguration &e,
                                                 const CudaCandidatePhysicsState &state, const PreviousTick &previous,
                                                 std::int64_t publicTime, JudgeState &j) {
    namespace gates = ::forevervalidator::experimental::gate_entry;
    const gates::Settings settings{reinterpret_cast<const gates::Gate *>(e.customVolumeVertices), e.customVolumeVertexCount,
                                   (e.optionFlags & 1u) != 0u, e.values[0], e.values[1]};
    const gates::Car before{static_cast<double>(publicTime - c.tickDurationMs),
                            previous.position[0], previous.position[1], previous.position[2],
                            {previous.velocity[0], previous.velocity[1], previous.velocity[2]},
                            {previous.quat[0], previous.quat[1], previous.quat[2], previous.quat[3]}};
    const auto &body = state.body.current;
    gates::Car here{static_cast<double>(publicTime), body.position.x, body.position.y, body.position.z,
                    {body.linearSpeed.x, body.linearSpeed.y, body.linearSpeed.z},
                    {body.rotationQuat.x, body.rotationQuat.y, body.rotationQuat.z, body.rotationQuat.w}};
    for (std::uint32_t wheel = 0u; wheel < 4u; ++wheel) {
        const auto contact = static_cast<CudaSearchConditionValue>(
                static_cast<std::uint32_t>(CudaSearchConditionValue::WheelGroundContact0) + wheel);
        here.wheels += ConditionSource(contact, state, 0u, 0.0, 0.0, 0.0, 0.0).x != 0.0 ? 1u : 0u;
    }
    gates::State progress;
    memcpy(&progress, j.velocityHold.scores, sizeof progress);
    DeviceSample sample;
    sample.valid = gates::Observe(settings, before, here, state.race.progress.raceCompleted, progress, sample.score, sample.timeMs);
    memcpy(j.velocityHold.scores, &progress, sizeof progress);
    if (sample.valid && (!j.valid || sample.score < j.score)) SetBest(j, sample, j.evaluationIndex);
    ++j.evaluationIndex;
    return progress.complete != 0u ? TargetDone(e, j, publicTime) : kJudgeContinue;
}

// TickJudge::OnTick for the targets above (the kernel's order); scripted: the job's objective scores then metric
// values (2 x CudaSearchMaximumScriptedObjectives doubles); history: the job's latest ticks (JobHistory).
template <bool kScripts = false>
__device__ inline std::uint8_t OnTickTargets(const JudgeConfig &c, std::uint32_t t, const model::TwinState &s,
                                             std::uint32_t control, const PreviousTick &previous, std::uint32_t cpLastSlot, bool finished,
                                             std::uint64_t finishLowerNs, std::uint64_t iteration,
                                             JudgeState &j, double *scripted, experimental::TemporalHistory *history,
                                             std::int64_t stuntPoints = -1,
                                             bool recordedStuntFinish = false, const dev::ScriptedCar *scripts = nullptr) {
    const CudaSearchEvaluatorConfiguration &e = *static_cast<const CudaSearchEvaluatorConfiguration *>(c.evaluator);
    if constexpr (kScripts)
        if (scripts->givenUp) return Settle(e, j);   // this tick and later ones count for nothing
    const CudaSearchEvaluatorKind kind = e.kind;
    const std::int64_t publicTime = c.branchTimeMs + static_cast<std::int64_t>(t + 1u) * c.tickDurationMs;
    if (c.scoringCount != 0u) {
        if (t != c.scoringTick) return kJudgeContinue;
        CudaCandidatePhysicsState state;
        ReadState<kScripts>(s, previous, cpLastSlot, c, state, scripts);
        for (std::uint32_t i = 0u; i < c.scoringCount; ++i) {
            const auto field = static_cast<CudaSearchConditionValue>(c.scoringFields[i]);
            const auto value = ConditionSource(field, state, 0u, 0.0, 0.0, 0.0, 0.0);
            c.scoringReadings[i] = {c.scoringFields[i], value.x, value.y, value.z, value.vector};
        }
        return kJudgeDone;
    }
    if (j.targetDone == 0u && TooLate(c, kind, publicTime)) return Invalid(j);
    if (publicTime < c.evaluationStartTimeMs && e.conditionWindowCount == 0u &&
        e.temporalConditionReads == 0u) return kJudgeContinue;
    if constexpr (TW_GPU_LEAN_TARGETS != 0 && !kScripts) {
        if ((kind == CudaSearchEvaluatorKind::Distance || kind == CudaSearchEvaluatorKind::CheckpointEvent) && history == nullptr &&
            e.conditionWindowCount == 0u && c.conditionCount == 0u && c.maximize == 0u && !recordedStuntFinish &&
            publicTime >= c.evaluationStartTimeMs) {
            return OnTickLean(c, e, s, previous, cpLastSlot, publicTime, j);
        }
    }
    if (kind == CudaSearchEvaluatorKind::FinishTime && !kScripts && s.raceCompleted == 0u && j.reported == 0u && history == nullptr &&
        e.conditionWindowCount == 0u && c.conditionCount == 0u && !recordedStuntFinish && publicTime >= c.evaluationStartTimeMs) {
        // (no finish yet and nothing else to judge: the end of this function's answer without the state)
        ++j.evaluationIndex;
        if (c.incumbentPrecise && static_cast<double>(publicTime) >= c.incumbentTimeMs) return Invalid(j);
        return kJudgeContinue;
    }
    CudaCandidatePhysicsState state;
    ReadState<kScripts>(s, previous, cpLastSlot, c, state, scripts);
    ReadInputs(control, state);
    if (recordedStuntFinish) state.race.progress.raceCompleted = true;
    const bool completed = state.race.progress.raceCompleted;
    if (history != nullptr) {
        AdvanceTemporalHistory(e, static_cast<const CudaSearchConditionInstruction *>(c.condition), state,
                               publicTime, static_cast<std::uint32_t>(c.tickDurationMs),
                               j.targetDone == 0u && publicTime >= c.evaluationStartTimeMs &&
                                       publicTime <= c.evaluationEndTimeMs,
                               previous.values, stuntPoints, *history);
    }
    // the conditions' windowed rules (the kernel's): on every tick, and once
    // the target has its result only them, to their end
    if (e.conditionWindowCount != 0u) {
        if (!ConditionWindowsTick(e, static_cast<const CudaSearchConditionInstruction *>(c.condition), state, iteration,
                                  c.clock[0], c.clock[1], c.clock[2], publicTime, &j.windowsMet, previous.values,
                                  stuntPoints, history)) {
            return Invalid(j);
        }
        if (j.targetDone != 0u || publicTime > c.evaluationEndTimeMs) {
            return publicTime >= e.conditionWindowsEndMs || completed ? Settle(e, j) : kJudgeContinue;
        }
    }
    if (publicTime < c.evaluationStartTimeMs) return kJudgeContinue;
    if (c.conditionCount != 0u &&
        !EvaluateCondition(static_cast<const CudaSearchConditionInstruction *>(c.condition), c.conditionCount, state, iteration,
                           c.clock[0], c.clock[1], c.clock[2], static_cast<double>(publicTime), previous.values, &e, stuntPoints, history)) {
        ++j.evaluationIndex;
        return completed ? Settle(e, j) : kJudgeContinue;
    }
    const CheckpointProgressBefore before{previous.counters[0], previous.counters[1], previous.counters[2],
                                          previous.counters[3]};
    if (kind == CudaSearchEvaluatorKind::Scripted) {
        DeviceSample sample;
        sample.valid = j.valid != 0u;
        // The helper changes timeMs only when the primary improves.
        sample.timeMs = j.timeMs;
        const std::uint32_t kept = scripted_lines::InSample(e.scriptedObjectiveCount);   // (more lines: in the history)
        for (std::uint32_t i = 0u; i < kept; ++i) {
            sample.objectiveScores[i] = scripted[i];
            sample.metricValues[i] = scripted[CudaSearchMaximumScriptedObjectives + i];
        }
        if (UpdateScriptedSample(e, state, iteration, c.clock[0], c.clock[1], c.clock[2], static_cast<double>(publicTime), &sample,
                                 previous.values, stuntPoints, history)) {
            const auto tick = !j.valid || sample.timeMs != j.timeMs
                    ? j.evaluationIndex : j.evaluationTick;
            SetBest(j, sample, tick);
            for (std::uint32_t i = 0u; i < kept; ++i) {
                scripted[i] = sample.objectiveScores[i];
                scripted[CudaSearchMaximumScriptedObjectives + i] = sample.metricValues[i];
            }
        }
        ++j.evaluationIndex;
        return completed ? Settle(e, j) : kJudgeContinue;
    }
    if (kind == CudaSearchEvaluatorKind::GateEntry) return OnTickGates(c, e, state, previous, publicTime, j);
    if (kind == CudaSearchEvaluatorKind::Distance && DistanceTargetReached(e, state, before, nullptr)) {
        if (!j.valid || static_cast<double>(publicTime) < j.score) {
            DeviceSample sample;
            sample.score = static_cast<double>(publicTime);
            sample.timeMs = static_cast<double>(publicTime);
            SetBest(j, sample, j.evaluationIndex);
        }
        return TargetDone(e, j, publicTime);
    }
    if (kind == CudaSearchEvaluatorKind::CheckpointEvent) {
        if (CheckpointEventAccepted(e, state, before, nullptr)) {
            DeviceSample sample;
            sample.score = static_cast<double>(publicTime);
            sample.timeMs = static_cast<double>(publicTime);
            SetBest(j, sample, j.evaluationIndex);
            return TargetDone(e, j, publicTime);
        }
        ++j.evaluationIndex;
        return completed ? Settle(e, j) : kJudgeContinue;
    }
    if (TW_GPU_LEAN_TARGETS != 0 && kind == CudaSearchEvaluatorKind::Distance && c.maximize == 0u) {
        MeasureDistance(c, e, state, publicTime, j);
        return kJudgeContinue;
    }
    const bool finishTime = kind == CudaSearchEvaluatorKind::FinishTime;
    bool reported = j.reported != 0u;
    if (finishTime && !reported && !completed) {
        ++j.evaluationIndex;
        if (c.incumbentPrecise && static_cast<double>(publicTime) >= c.incumbentTimeMs) return Invalid(j);
        return kJudgeContinue;
    }
    DeviceSample sample = EvaluateState(e, state, state.body.temporary.position, state.body.temporary.linearSpeed,
                                        static_cast<double>(publicTime - c.tickDurationMs), static_cast<double>(publicTime),
                                        stuntPoints < 0 ? 0u : static_cast<std::uint32_t>(stuntPoints), &reported);
    j.reported = reported ? 1u : 0u;
    if (kind == CudaSearchEvaluatorKind::Velocity && sample.valid &&
        (e.optionFlags & ::forevervalidator::experimental::kVelocityHoldOptionFlag) != 0u) {
        sample.valid = j.velocityHold.Observe(t, static_cast<std::uint32_t>(e.values[7]),
                                              e.values[8], sample.score);
    }
    if (finishTime && reported && sample.valid) {
        const std::uint64_t prestartNs = static_cast<std::uint64_t>(c.prestartDurationMs) * 1000000u;
        const double coarseLowerMs = sample.timeMs - static_cast<double>(c.prestartDurationMs) - static_cast<double>(c.tickDurationMs);
        if (c.incumbentPrecise && coarseLowerMs >= c.incumbentTimeMs) return Invalid(j);
        const std::uint64_t lower = finishLowerNs, upper = finishLowerNs + 1u;
        if (!finished || lower < prestartNs || upper < prestartNs) return kJudgeUnsupported;
        if (upper >= c.incumbentUpperNs) return Invalid(j);
        sample.score = static_cast<double>(upper - prestartNs);
        sample.timeMs = sample.score / 1000000.0;
        sample.preciseFinish = true;
    }
    if (sample.valid && (!j.valid || (c.maximize != 0u ? sample.score > j.score : sample.score < j.score))) {
        SetBest(j, sample, j.evaluationIndex);
    }
    ++j.evaluationIndex;
    if (reported && (kind == CudaSearchEvaluatorKind::VolumeEntry || kind == CudaSearchEvaluatorKind::CustomVolumeEntry ||
                     kind == CudaSearchEvaluatorKind::ConditionTimeEarliest ||
                     kind == CudaSearchEvaluatorKind::ConditionTimeLatest)) {
        return TargetDone(e, j, publicTime);
    }
    if (finishTime) {
        if (reported) return TargetDone(e, j, publicTime);
        if (c.incumbentPrecise && static_cast<double>(publicTime) >= c.incumbentTimeMs) return Invalid(j);
    }
    return kJudgeContinue;
}

}  // namespace tw::gpu::fvjudge

#endif
