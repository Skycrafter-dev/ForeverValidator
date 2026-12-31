// Twin GPU engine: the search session's engine (tw_gpu_session.h SearchEngine). One candidate per thread: its start state,
// its controls, after every tick the session's judge (twin_search_executor.cpp TickJudge::OnTick, FV's CUDA
// EvaluateState for the kinds the twin session supports) with its early stop.
//
// The judge's arithmetic is FV's EvaluateState as written (double, compiled without FMA like the host's), so the
// device computes the host's bits; Pose's atan2 is the exception (CUDA's atan2 is not the host libm's), so for Pose the
// device keeps every tick whose device score lies within kPoseMargin of its device best (a superset of the ticks that
// can be the host's best: both atan2 are within a few ulp of the true value) and the host re-judges them exactly.
//
// The tick is dev::RunTick (tw_gpu_tick.cuh); the kernel is the replaceable piece (a lockstep runner with a per-tick
// hook can take its place).
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include "tw_collide.h"
#include "tw_gpu.h"
#include "tw_gpu_judge.cuh"
#include "tw_gpu_packs.cuh"
#include "tw_gpu_session.h"
#include "tw_gpu_util.cuh"
#include "../../simulation/backends/gpu_memory_budget.h"
#include "../../simulation/runtime/replay_stunt_sidecar.h"
#include "../common/twin_stunt_tick.h"
#if defined(__HIPCC__)
#include "../../simulation/backends/hip/generated/hip_exact_math.cuh"
#else
#include "../../simulation/backends/cuda/cuda_exact_math.cuh"
#endif
// tw_gpu_tick.cuh defines RunSubstep out of line (__noinline__ without inline): a second translation unit that
// includes it collides with tw_gpu_queue.cu's at the device link, so this one's copies get their own names.
#define RunSubstep RunSubstepSession
#define RunSubstepK RunSubstepKSession
#define RunTick RunTickSession
#include "tw_gpu_tick.cuh"
#include "tw_gpu_lockstep.cuh"
#include "tw_gpu_arch.cuh"
#include "tw_gpu_capacity.h"
#undef RunTick
#undef RunSubstepK
#undef RunSubstep

namespace tw::gpu {

namespace {

using namespace dev;

// The session's car constants in constant memory (TW_GPU_CONST_CAR, M round 6; SearchEngine::Init uploads them once per
// device): the lane runner's forces and response read them as constant operands and uniform constant loads instead of
// generic loads through DevPacks::k. One car per device at a time (ConstCarSlots), so no launch ever reads another
// engine's constants (the queue runner keeps DevPacks::k).
#ifndef TW_GPU_CONST_CAR
#define TW_GPU_CONST_CAR 1
#endif
alignas(64) __constant__ unsigned char gCarK[sizeof(model::CarForceConsts)];
// Per device: the car constants' bytes in gCarK and the live engines reading them (SearchEngine::Init).
struct ConstCarSlots {
    struct Slot {
        std::vector<unsigned char> bytes;
        int live = 0;
    };
    std::mutex lock;
    std::map<int, Slot> byDevice;
};
ConstCarSlots &CarSlots() {
    static ConstCarSlots slots;
    return slots;
}
// An engine's hold on its device's car constants: Dev's first member, so it is released after the job sets' streams are done.
struct ConstCarHold {
    int device = -1;
    ConstCarHold() = default;
    ConstCarHold(const ConstCarHold &) = delete;
    ConstCarHold &operator=(const ConstCarHold &) = delete;
    ~ConstCarHold() {
        if (device < 0) return;
        ConstCarSlots &slots = CarSlots();
        const std::lock_guard<std::mutex> hold(slots.lock);
        --slots.byDevice[device].live;
    }
};

// The view the judge reads after a tick (TwinPhysics::ReadTick's fields).
struct View {
    const float *pos, *vel, *quat;
    bool raceCompleted;
    std::uint32_t tickMs;
    bool finished;
    std::uint64_t finishLowerNs;
};

struct Sample {
    double score = 0.0, timeMs = 0.0, detail0 = 0.0, detail1 = 0.0;
    bool valid = false;
};

// ---- FV's CUDA EvaluateState (cuda_search_executor.cu), the kinds the twin session supports ----
__device__ bool ContainsVolume(const JudgeConfig &e, const float p[3]) {
    return static_cast<double>(p[0]) >= e.values[0] && static_cast<double>(p[1]) >= e.values[1] &&
           static_cast<double>(p[2]) >= e.values[2] && static_cast<double>(p[0]) <= e.values[3] &&
           static_cast<double>(p[1]) <= e.values[4] && static_cast<double>(p[2]) <= e.values[5];
}

__device__ bool SegmentEntry(const JudgeConfig &e, const float from[3], const float to[3], double *fraction) {
    const double fromValues[3]{from[0], from[1], from[2]};
    const double toValues[3]{to[0], to[1], to[2]};
    for (std::uint32_t axis = 0u; axis < 3u; ++axis) {
        const double sweptMinimum = fromValues[axis] < toValues[axis] ? fromValues[axis] : toValues[axis];
        const double sweptMaximum = fromValues[axis] > toValues[axis] ? fromValues[axis] : toValues[axis];
        if (sweptMaximum < e.values[axis] || sweptMinimum > e.values[axis + 3u]) return false;
    }
    double enter = 0.0;
    double leave = 1.0;
    for (std::uint32_t axis = 0u; axis < 3u; ++axis) {
        const double delta = toValues[axis] - fromValues[axis];
        if (fabs(delta) <= 1e-12) {
            if (fromValues[axis] < e.values[axis] || fromValues[axis] > e.values[axis + 3u]) return false;
            continue;
        }
        double near = (e.values[axis] - fromValues[axis]) / delta;
        double far = (e.values[axis + 3u] - fromValues[axis]) / delta;
        if (near > far) {
            const double swap = near;
            near = far;
            far = swap;
        }
        enter = enter > near ? enter : near;
        leave = leave < far ? leave : far;
        if (enter > leave) return false;
    }
    if (enter < 0.0 || enter > 1.0) return false;
    *fraction = enter;
    return true;
}

// Pose's weighted position error and rotation error (FV's: conjugate(target) * car as a rotation vector in the
// target's axes, weighted), the rotation with the device's atan2 (the host re-judges the near-best ticks exactly).
__device__ void PoseTerms(const JudgeConfig &e, const float pos[3], const float q[4], double *positionError, double *rotationError) {
    const double x = static_cast<double>(pos[0]) - e.values[0];
    const double y = static_cast<double>(pos[1]) - e.values[1];
    const double z = static_cast<double>(pos[2]) - e.values[2];
    *positionError = sqrt((e.values[8] * x * x + e.values[9] * y * y) + e.values[10] * z * z);
    const double tx = -e.values[3], ty = -e.values[4], tz = -e.values[5], tw = e.values[6];
    double rx = tw * q[0] + tx * q[3] + ty * q[2] - tz * q[1];
    double ry = tw * q[1] - tx * q[2] + ty * q[3] + tz * q[0];
    double rz = tw * q[2] + tx * q[1] - ty * q[0] + tz * q[3];
    double rw = tw * q[3] - tx * q[0] - ty * q[1] - tz * q[2];
    if (rw < 0.0) {
        rx = -rx;
        ry = -ry;
        rz = -rz;
        rw = -rw;
    }
    const double sine = sqrt((rx * rx + ry * ry) + rz * rz);
    double rotation = 0.0;
    if (sine > 1e-12) {
        // In the order of pose_target_evaluator.cpp: another one rounds otherwise.
        const double angle = 2.0 * math::SearchAtan2(sine, rw);
        rx = rx / sine * angle;
        ry = ry / sine * angle;
        rz = rz / sine * angle;
        rotation = sqrt((e.values[12] * rx * rx + e.values[11] * ry * ry) + e.values[13] * rz * rz);
    }
    *rotationError = rotation;
}

__device__ Sample EvaluateState(const JudgeConfig &e, const View &v, const float previous[3], double previousTimeMs,
                                double currentTimeMs, bool *reported) {
    Sample result;
    result.timeMs = currentTimeMs;
    switch (static_cast<JudgeKind>(e.kind)) {
    case JudgeKind::Velocity: {
        const double x = v.vel[0];
        const double y = v.vel[1];
        const double z = v.vel[2];
        const double speed = sqrt((x * x + y * y) + z * z);
        double ax = e.values[0], ay = e.values[1], az = e.values[2];
        if ((e.optionFlags & 4u) != 0u) {   // CudaSearchVelocityTowardsPoint: the unit direction to the point
            ax = e.values[4] - static_cast<double>(v.pos[0]);
            ay = e.values[5] - static_cast<double>(v.pos[1]);
            az = e.values[6] - static_cast<double>(v.pos[2]);
            const double length = sqrt((ax * ax + ay * ay) + az * az);
            if (length <= 1e-12) {
                ax = 0.0;
                ay = 0.0;
                az = 0.0;
            } else {
                ax /= length;
                ay /= length;
                az /= length;
            }
        }
        double alignment = 1.0;
        if ((e.optionFlags & 3u) != 0u) {
            alignment = speed <= 1e-12 ? 0.0 : (x * ax + y * ay + z * az) / speed;
            if (alignment < e.values[3]) return result;
        }
        result.score = (e.optionFlags & 1u) != 0u ? x * ax + y * ay + z * az : speed;
        result.detail0 = speed;
        result.detail1 = alignment;
        result.valid = true;
        break;
    }
    case JudgeKind::Point: {
        const double x = static_cast<double>(v.pos[0]) - e.values[0];
        const double y = static_cast<double>(v.pos[1]) - e.values[1];
        const double z = static_cast<double>(v.pos[2]) - e.values[2];
        result.score = sqrt((x * x + y * y) + z * z);
        result.valid = true;
        break;
    }
    case JudgeKind::Pose: {   // device atan2: the host re-judges the near-best ticks
        double positionError = 0.0, rotationError = 0.0;
        PoseTerms(e, v.pos, v.quat, &positionError, &rotationError);
        result.score = (1.0 - e.values[7]) * positionError + e.values[7] * rotationError;
        result.detail0 = positionError;
        result.detail1 = rotationError;
        result.valid = true;
        break;
    }
    case JudgeKind::VolumeEntry:
        if (*reported || ContainsVolume(e, previous)) return result;
        {
            double fraction = 0.0;
            if (!SegmentEntry(e, previous, v.pos, &fraction)) return result;
            *reported = true;
            result.timeMs = previousTimeMs + fraction * (currentTimeMs - previousTimeMs);
            result.score = result.timeMs;
            result.valid = true;
        }
        break;
    case JudgeKind::StuntPoints:
        result.score = 0.0;   // the twin's view carries no stunt score (EvaluationView::stuntsScore = 0)
        result.valid = true;
        break;
    case JudgeKind::FinishTime:
        if (*reported || !v.raceCompleted) return result;
        *reported = true;
        result.timeMs = v.tickMs;
        result.score = result.timeMs;
        result.valid = true;
        break;
    }
    return result;
}

// Within one candidate StrictlyBetter compares scores only (the same event count).
__device__ __forceinline__ bool Better(const Sample &s, const JudgeState &best, bool maximize) {
    if (!s.valid) return false;
    if (!best.valid) return true;
    if (s.score != best.score) return maximize ? s.score > best.score : s.score < best.score;
    return false;
}

__device__ __forceinline__ void Invalidate(JudgeState &j) {
    j.score = j.timeMs = j.detail0 = j.detail1 = 0.0;
    j.evaluationTick = 0u;
    j.valid = 0u;
    j.preciseFinish = 0u;
}

// Pose's near-best ticks: a superset of the ticks whose host score can be the best (device and host atan2 differ by
// a few ulp; the margin is orders of magnitude wider).
__device__ __forceinline__ double PoseMargin(double best) { return 1e-9 * (1.0 + fabs(best)); }

struct PoseTrack {
    double best;   // device best score
    bool any;
};

// TickJudge::OnTick for timeline tick t.
__device__ std::uint8_t OnTick(const JudgeConfig &c, std::uint32_t t, const View &v, JudgeState &j, PoseTrack &pt,
                               SearchResult &out) {
    const JudgeKind kind = static_cast<JudgeKind>(c.kind);
    const bool finishTime = kind == JudgeKind::FinishTime;
    const std::int64_t publicTime = c.branchTimeMs + static_cast<std::int64_t>(t + 1u) * c.tickDurationMs;
    if (kind == JudgeKind::VolumeEntry && TW_GPU_PRUNE_TARGETS != 0 && c.incumbentValid != 0u && c.maximize == 0u &&
        static_cast<double>(publicTime - c.tickDurationMs) > c.incumbentScore) {   // (fvjudge::TooLate)
        Invalidate(j);
        return kJudgeInvalid;
    }
    if (publicTime < c.evaluationStartTimeMs) return kJudgeContinue;
    bool reported = j.reported != 0u;
    if (finishTime && !reported && !v.raceCompleted) {
        ++j.evaluationIndex;
        if (c.incumbentPrecise && static_cast<double>(publicTime) >= c.incumbentTimeMs) {
            Invalidate(j);
            return kJudgeInvalid;
        }
        return kJudgeContinue;
    }
    Sample s = EvaluateState(c, v, j.previous, static_cast<double>(publicTime - c.tickDurationMs), static_cast<double>(publicTime),
                             &reported);
    j.reported = reported ? 1u : 0u;
    if (kind == JudgeKind::Velocity && s.valid &&
        (c.optionFlags & ::forevervalidator::experimental::kVelocityHoldOptionFlag) != 0u) {
        s.valid = j.velocityHold.Observe(t, static_cast<std::uint32_t>(c.values[7]),
                                         c.values[8], s.score);
    }
    bool precise = false;
    if (finishTime && reported && s.valid) {
        const std::uint64_t prestartNs = static_cast<std::uint64_t>(c.prestartDurationMs) * 1000000u;
        const double coarseLowerMs = s.timeMs - static_cast<double>(c.prestartDurationMs) - static_cast<double>(c.tickDurationMs);
        if (c.incumbentPrecise && coarseLowerMs >= c.incumbentTimeMs) {
            Invalidate(j);
            return kJudgeInvalid;
        }
        const std::uint64_t lower = v.finishLowerNs, upper = v.finishLowerNs + 1u;
        if (!v.finished || lower < prestartNs || upper < prestartNs) return kJudgeUnsupported;
        if (upper >= c.incumbentUpperNs) {
            Invalidate(j);
            return kJudgeInvalid;
        }
        s.score = static_cast<double>(upper - prestartNs);
        s.timeMs = s.score / 1000000.0;
        precise = true;
    }
    if (kind == JudgeKind::Pose) {
        // keep the ticks within the margin of the device best (in tick order), drop those the new best leaves behind;
        // a NaN score (StrictlyBetter keeps a first NaN sample) goes to the CPU
        if (s.score != s.score) out.poseOverflow = 1u;
        const double margin = pt.any ? PoseMargin(pt.best) : 0.0;
        if (!pt.any || s.score < pt.best - margin) {
            pt.best = s.score;
            pt.any = true;
            const double m = PoseMargin(pt.best);
            int k = 0;
            for (int i = 0; i < out.poseCount; ++i) {
                double pe = 0.0, re = 0.0;
                PoseTerms(c, out.pose[i].pos, out.pose[i].quat, &pe, &re);
                const double si = (1.0 - c.values[7]) * pe + c.values[7] * re;
                if (si <= pt.best + m) out.pose[k++] = out.pose[i];
            }
            out.poseCount = static_cast<std::uint8_t>(k);
        } else if (s.score < pt.best) {
            pt.best = s.score;
        }
        if (s.score <= pt.best + PoseMargin(pt.best)) {
            if (out.poseCount < kPoseNear) {
                PoseNear &p = out.pose[out.poseCount++];
                p.t = t;
                p.evaluationIndex = j.evaluationIndex;
                for (int a = 0; a < 3; ++a) p.pos[a] = v.pos[a];
                for (int a = 0; a < 4; ++a) p.quat[a] = v.quat[a];
            } else {
                out.poseOverflow = 1u;
            }
        }
    }
    if (Better(s, j, c.maximize != 0u)) {
        j.score = s.score;
        j.timeMs = s.timeMs;
        j.detail0 = s.detail0;
        j.detail1 = s.detail1;
        j.evaluationTick = j.evaluationIndex;
        j.valid = 1u;
        j.preciseFinish = precise ? 1u : 0u;
    }
    ++j.evaluationIndex;
    if (reported && kind == JudgeKind::VolumeEntry) return kJudgeDone;
    if (finishTime) {
        if (reported) return kJudgeDone;
        if (c.incumbentPrecise && static_cast<double>(publicTime) >= c.incumbentTimeMs) {
            Invalidate(j);
            return kJudgeInvalid;
        }
    }
    return kJudgeContinue;
}

struct KernelStats {
    unsigned long long substeps;
    unsigned long long ticks;    // the lane runner's (SubmitJobs: the host does not see the results)
    unsigned long long clk[8];   // FOREVERVALIDATOR_TWIN_GPU_CLOCKS: RunTick's stage cycles [0..5], the judge, the whole thread
    SliceWords slices;           // the lanes' launches
};

// The judged tick's state as the next tick's previous one (JudgeConfig::targets).
__device__ __forceinline__ void Remember(const model::TwinState &s, PreviousTick &p) {
    for (int a = 0; a < 3; ++a) {
        p.position[a] = s.pos[a];
        p.velocity[a] = s.vel[a];
        p.angular[a] = s.angVel[a];
    }
    for (int a = 0; a < 4; ++a) p.quat[a] = s.quat[a];
    p.counters[0] = s.lapCpCount;
    p.counters[1] = s.cpEvents;
    p.counters[2] = s.laps;
    p.counters[3] = s.finishCount;
}

namespace stunt_judge = ::forevervalidator::simulation::stunts;
namespace stunt_input = ::tw::stunts;
#if defined(__HIPCC__)
namespace stunt_math = ::forevervalidator::simulation::hip::exact;
#else
namespace stunt_math = ::forevervalidator::simulation::cuda::exact;
#endif
struct StuntMath {
    __device__ static float Divide(float a,float b) { return stunt_math::Divide(a,b); }
    __device__ static float Sqrt(float a) { return stunt_math::Sqrt(a); }
    __device__ static float Atan2(float y,float x) { return stunt_math::Atan2(y,x); }
};

// A job's history of the latest ticks (null: its programs read none).
__device__ __forceinline__ ::forevervalidator::experimental::TemporalHistory *JobHistory(const JudgeConfig &c, std::uint32_t job) {
    return c.temporalJobs == nullptr ? nullptr
            : reinterpret_cast<::forevervalidator::experimental::TemporalHistory *>(
                      c.temporalJobs + static_cast<std::size_t>(job) * c.temporalWords);
}
// A job's history before its first tick: the shared prefix's, or empty at the branch.
__device__ __forceinline__ void BeginHistory(const JudgeConfig &c, std::uint32_t job, std::uint32_t firstTick) {
    if (c.temporalJobs == nullptr) return;
    if (firstTick == 0u) {
        JobHistory(c, job)->Clear();
        return;
    }
    std::uint64_t *to = c.temporalJobs + static_cast<std::size_t>(job) * c.temporalWords;
    const std::uint64_t *from = c.temporalSeeds +
            static_cast<std::size_t>(c.temporalOwnSeeds ? job : firstTick - 1u) * c.temporalWords;
    for (std::uint32_t w = 0u; w < c.temporalWords; ++w) to[w] = from[w];
}

// A job's objectives before its first tick, unless the host gave each job its own: the shared prefix's, or none.
__device__ __forceinline__ void BeginObjectives(const JudgeConfig &c, std::uint32_t job, std::uint32_t firstTick) {
    if (c.scriptedSeeds == nullptr) return;
    double *to = c.scripted + kScriptedDoubles * job;
    const double *from = firstTick == 0u ? nullptr : c.scriptedSeeds + kScriptedDoubles * (firstTick - 1u);
    for (std::size_t i = 0u; i < kScriptedDoubles; ++i) to[i] = from == nullptr ? 0.0 : from[i];
}

// A tick's stunt points. False: it cannot be told.
__device__ inline bool AdvanceStunts(stunt_judge::CandidateSidecar &sidecar, const stunt_input::TickInputs &inputs, const model::TwinState &s,
                                     const model::RespTick &contacts, std::uint32_t respawned, bool *recordedFinish) {
    if (s.tickMs != inputs.tickTimeMs) return false;
    const stunt_input::TickContacts hit{contacts.wheelContacts, contacts.bodyContacts,
            {contacts.bodyNormalSum[0], contacts.bodyNormalSum[1], contacts.bodyNormalSum[2]}, respawned};
    const auto sample = stunt_input::MakeSample<StuntMath>(s, hit, inputs);
    *recordedFinish = sample.finishRace;
    return stunt_judge::Advance<StuntMath>(sidecar, sample, hit.executedRespawns) == stunt_judge::Status::Success;
}

__device__ inline void BeginStunts(const JudgeConfig &c, std::uint32_t j, const SearchJob &job) {
    c.stuntJobs[j] = *c.stuntSeed;
    if (c.stunts.changes == nullptr) return;
    StuntPlace &place = c.stunts.places[j];
    for (int i = 0; i < 6; ++i) place.lastMs[i] = c.stunts.startMs[i];
    place.next = job.controls / c.stunts.tickCount * c.stunts.stride;
}

// The inputs of the job's tick t (counted from the branch), whose control is at controlIndex. The ticks come in order.
__device__ inline stunt_input::TickInputs StuntInputsOf(const JudgeConfig &c, std::uint32_t j, std::uint32_t t, std::uint32_t controlIndex) {
    if (c.stunts.changes == nullptr) return c.stuntControls[controlIndex];
    stunt_input::TickInputs inputs = c.stunts.ticks[t];
    StuntPlace &place = c.stunts.places[j];
    for (;;) {
        const StuntChange change = c.stunts.changes[place.next];
        if ((change.at >> 3) > t) break;
        place.lastMs[change.at & 7u] = change.timeMs;
        ++place.next;
    }
    for (int i = 0; i < 6; ++i) inputs.inputLastChangeTimeMs[i] = place.lastMs[i];
    return inputs;
}

__device__ __noinline__ std::uint8_t OnStuntTick(const JudgeConfig &c, std::uint32_t job,
        std::uint32_t t, std::uint32_t controlIndex, const model::TwinState &s,
        const model::RespTick &contacts, const race::TwRaceEvents &ev,
        std::uint32_t control, const PreviousTick &previous, bool finished, std::uint64_t finishLowerNs,
        std::uint64_t iteration, JudgeState &judge) {
    auto &sidecar = c.stuntJobs[job];
    const auto inputs = StuntInputsOf(c, job, t, controlIndex);
    bool recordedFinish = false;
    if (!AdvanceStunts(sidecar, inputs, s, contacts, ev.respawned, &recordedFinish)) return kJudgeUnsupported;
    return fvjudge::OnTickTargets(c, t, s, control, previous, ev.cpLastSlot, finished, finishLowerNs,
            iteration, judge, c.scripted != nullptr ? c.scripted + kScriptedDoubles * job : nullptr, JobHistory(c, job),
            sidecar.score.stuntsScore, recordedFinish);
}

__global__ void SearchKernel(DevPacks P, JudgeConfig c, const SearchJob *jobs, std::uint32_t n, const model::TwinState *starts,
                             const std::uint32_t *controls, SearchResult *results, KernelStats *stats, bool clocks) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const SearchJob job = jobs[i];
    model::TwinState s = starts[job.start];
    GpuContacts contacts;
    model::TwinState finishStart;
    SearchResult r;
    r.judge = job.judge;
    if (c.stuntJobs != nullptr) c.stuntJobs[i] = *c.stuntSeed;
    BeginHistory(c, i, job.firstTick);
    BeginObjectives(c, i, job.firstTick);
    r.poseCount = 0u;
    r.poseOverflow = 0u;
    PoseTrack pt{0.0, false};
    std::uint32_t substeps = 0u, lost = 0u, ran = 0u;
    unsigned long long clk[8] = {};
    const long long k0 = clocks ? clock64() : 0;
    std::uint8_t verdict = kJudgeContinue;
    bool finished = false;
    std::uint64_t finishLowerNs = 0u;
    PreviousTick previous;
    Remember(s, previous);
    fvjudge::RememberValues(c, s, job.before, previous);
    for (std::uint32_t k = 0; k < job.ticks; ++k) {
        const bool completedBefore = s.raceCompleted != 0u;
        model::RespTick stuntContacts{};
        race::TwRaceEvents stuntEvents{};
        RunTickSession(P, s, controls[job.controls + k], contacts, finishStart, &substeps, &lost, clocks ? clk : nullptr,
                       c.stuntJobs != nullptr ? &stuntContacts : nullptr, c.stuntJobs != nullptr ? &stuntEvents : nullptr);
        const long long j0 = clocks ? clock64() : 0;
        ++ran;
        // step::StepKernel's sticky Events::finished: the tick in which the race completed (raceCompleted only goes
        // 0 -> 1, together with the tick's race event)
        if (!finished && !completedBefore && s.raceCompleted != 0u) {
            finished = true;
            finishLowerNs = s.finishPresent != 0u ? (static_cast<std::uint64_t>(s.finishLowerNs[1]) << 32) | s.finishLowerNs[0] : 0u;
        }
        if (c.stuntJobs != nullptr) {
            verdict = OnStuntTick(c, i, job.firstTick + k, job.controls + k, s, stuntContacts,
                    stuntEvents, controls[job.controls + k], previous, finished, finishLowerNs, job.iteration, r.judge);
            Remember(s, previous);
            fvjudge::RememberValues(c, s, controls[job.controls + k], previous);
        } else if (c.targets != 0u) {   // (no tick's events here: the slot of its last passage is unknown)
            verdict = fvjudge::OnTickTargets(c, job.firstTick + k, s, controls[job.controls + k], previous, 0xFFFFFFFFu, finished, finishLowerNs, job.iteration, r.judge,
                                             c.scripted != nullptr ? c.scripted + kScriptedDoubles * i : nullptr, JobHistory(c, i));
            Remember(s, previous);
            fvjudge::RememberValues(c, s, controls[job.controls + k], previous);
        } else {
            const View v{s.pos, s.vel, s.quat, s.raceCompleted != 0u, s.tickMs, finished, finishLowerNs};
            verdict = OnTick(c, job.firstTick + k, v, r.judge, pt, r);
        }
        for (int a = 0; a < 3; ++a) r.judge.previous[a] = s.pos[a];
        if (clocks) clk[6] += static_cast<unsigned long long>(clock64() - j0);
        if (verdict != kJudgeContinue) break;
    }
    r.ticks = ran;
    r.verdict = verdict;
    r.lost = lost != 0u ? 1u : 0u;
    results[i] = r;
    atomicAdd(&stats->substeps, static_cast<unsigned long long>(substeps));
    if (clocks) {
        clk[7] = static_cast<unsigned long long>(clock64() - k0);
        for (int k = 0; k < 8; ++k) atomicAdd(&stats->clk[k], clk[k]);
    }
}

// FOREVERVALIDATOR_TWIN_GPU_TAIL (measurement): per warp its start and its exit, per job when a lane took it and when it
// ended (globaltimer, ns) and its ticks; the jobs' count. Null pointers: none.
struct TailRec {
    unsigned long long *warp;   // [2 * warps]: start, exit
    unsigned long long *job;    // [2 * jobs]: taken, done
    std::uint32_t *ticks;       // [jobs]
    std::uint32_t *count;       // the jobs' count
};
// A parked job's judge (LaneJobs::Save / Load).
struct alignas(16) LaneSaved {
    SearchResult r;
    PoseTrack pt;
    PreviousTick previous;
    std::uint64_t finishLowerNs;
    std::uint32_t finished;
};

// The lanes' kernels, by what a map's clips change (DevPacks::clips): nothing, the car's setup and size only, or anything (another
// car, magnets, round shapes, blocks that move). The last one's code costs every tick, also of a map that uses none of it:
// on a Radeon RX 9070 XT the lanes of a map of the second kind ran 17% slower in it.
// A map with scripts (tw_gpu_scripts.cuh) has its own too.
constexpr int kMapPlain = 0, kMapSetups = 1, kMapAll = 2, kMapScripts = 3;

// The jobs on the lockstep lane runner (tw_gpu_lockstep.cuh RunLanes, FOREVERVALIDATOR_TWIN_GPU_SCHEDULE=lanes, the
// default): persistent lanes, one substep a pass, a lane takes the pool's next job when its own is over; the judge
// is the runner's per-tick hook. The pool is the jobs in the host's order (first change, then controls), so warp
// batches take neighbouring jobs.
// kMap: what the map's clips change (LanesMap).
template <int kMap>
struct LaneJobs {
    static constexpr bool kScripts = kMap == kMapScripts;
    static constexpr bool kClips = kMap == kMapSetups || kMap == kMapAll;
    static constexpr bool kOnlySetups = kMap == kMapSetups;
    static constexpr bool kSlices = true;
    std::uint32_t count;
    const SearchJob *jobs;
    const model::TwinState *starts;
    const std::uint32_t *controls;
    SearchResult *results;
    const JudgeConfig *c;
    std::uint32_t lane;
    // the lane's current job's judge
    SearchResult r;
    PoseTrack pt;
    PreviousTick previous;   // JudgeConfig::targets
    std::uint32_t firstTick;
    std::uint8_t verdict;
    bool finished;                 // step::StepKernel's sticky Events::finished
    std::uint64_t finishLowerNs;
    unsigned long long substeps, ticks;
    unsigned long long *tailJob;   // TailRec::job, ticks (null: none)
    std::uint32_t *tailTicks;
    ScriptRun scripts;             // kScripts: JudgeConfig::scripts, with the thread's own place
    const DevPacks *packs;

    __device__ const model::CarForceConsts &Car(const DevPacks &P) const {
        if constexpr (TW_GPU_CONST_CAR != 0) return *reinterpret_cast<const model::CarForceConsts *>(gCarK);
        return *P.k;
    }
    // The precise finish is only the finish time target's (CudaSearchEvaluatorKind's value is the same).
    __device__ bool Refines() const { return kScripts || c->kind == static_cast<std::uint32_t>(JudgeKind::FinishTime); }
    // kScripts
    __device__ const ScriptRun &Scripts() const { return scripts; }
    __device__ std::uint32_t TickOf(std::uint32_t j, std::uint32_t t) const { return jobs[j].firstTick + t; }
    __device__ std::uint32_t InputsOf(std::uint32_t j, std::uint32_t t) const { return c->scripts.inputsAt[jobs[j].controls + t]; }
    __device__ JobRef Ref(std::uint32_t j) const {
        const SearchJob &job = jobs[j];
        return JobRef{0u, starts + job.start, controls + job.controls, job.ticks};
    }
    __device__ JobRef Job(std::uint32_t j) const {
        if (tailJob != nullptr) tailJob[2u * j] = GlobalTimer();
        return Ref(j);
    }
    // parking (FOREVERVALIDATOR_TWIN_GPU_PARK): the judge between two ticks
    static constexpr int kSaveQuads = static_cast<int>(sizeof(LaneSaved) / 16u);
    __device__ std::uint32_t Ticks(std::uint32_t j) const { return jobs[j].ticks; }
    __device__ void Save(std::uint32_t, const ParkSlot &p) {
        LaneSaved v;
        v.r = r;
        v.pt = pt;
        v.previous = previous;
        v.finishLowerNs = finishLowerNs;
        v.finished = finished ? 1u : 0u;
        const uint4 *w = reinterpret_cast<const uint4 *>(&v);
        for (int q = 0; q < kSaveQuads; ++q) __stcg(p.at(q), w[q]);
        if constexpr (kScripts) SaveScripts(scripts, lane);
    }
    __device__ void Load(std::uint32_t j, const ParkSlot &p) {
        LaneSaved v;
        uint4 *w = reinterpret_cast<uint4 *>(&v);
        for (int q = 0; q < kSaveQuads; ++q) w[q] = __ldcg(p.at(q));
        r = v.r;
        pt = v.pt;
        previous = v.previous;
        finishLowerNs = v.finishLowerNs;
        finished = v.finished != 0u;
        firstTick = jobs[j].firstTick;
        verdict = kJudgeContinue;
        if constexpr (kScripts) LoadScripts(scripts, lane, *packs);
    }
    __device__ void Begin(std::uint32_t j) { Begin(j, starts[jobs[j].start]); }
    __device__ void Begin(std::uint32_t j, const model::TwinState &start) {
        const SearchJob &job = jobs[j];
        r.judge = job.judge;
        r.poseCount = 0u;
        r.poseOverflow = 0u;
        pt = PoseTrack{0.0, false};
        if (c->stuntJobs != nullptr) BeginStunts(*c, j, job);
        BeginHistory(*c, j, job.firstTick);
        BeginObjectives(*c, j, job.firstTick);
        if (c->targets != 0u) {
            Remember(start, previous);
            if constexpr (kScripts) {
                const ScriptedCar car = CarOfScripts(scripts, lane);
                fvjudge::RememberValues<true>(*c, start, job.before, previous, &car);
            } else {
                fvjudge::RememberValues(*c, start, job.before, previous);
            }
        }
        firstTick = job.firstTick;
        verdict = kJudgeContinue;
        finished = false;
        finishLowerNs = 0u;
    }
    __device__ bool Tick(std::uint32_t j, std::uint32_t t, model::TwinState &s,
                         const race::TwRaceEvents &ev, const model::RespTick &contacts) {
        if constexpr (kScripts) return ScriptTick(j, t, s, ev, contacts);
        if (t == 0u) Begin(j);
        if (!finished && ev.raceCompleted != 0u) {   // TickContext::finished = the tick's raceEv.raceCompleted
            finished = true;
            finishLowerNs = s.finishPresent != 0u ? (static_cast<std::uint64_t>(s.finishLowerNs[1]) << 32) | s.finishLowerNs[0] : 0u;
        }
        if (c->stuntJobs != nullptr) {
            const auto index = jobs[j].controls + t;
            verdict = OnStuntTick(*c, j, firstTick + t, index, s, contacts, ev,
                    controls[index], previous, finished, finishLowerNs, jobs[j].iteration, r.judge);
            Remember(s, previous);
            fvjudge::RememberValues(*c, s, controls[index], previous);
        } else if (c->targets != 0u) {
            verdict = fvjudge::OnTickTargets(*c, firstTick + t, s, controls[jobs[j].controls + t], previous, ev.cpLastSlot, finished, finishLowerNs, jobs[j].iteration, r.judge,
                                             c->scripted != nullptr ? c->scripted + kScriptedDoubles * j : nullptr, JobHistory(*c, j));
            Remember(s, previous);
            fvjudge::RememberValues(*c, s, controls[jobs[j].controls + t], previous);
        } else {
            const View v{s.pos, s.vel, s.quat, s.raceCompleted != 0u, s.tickMs, finished, finishLowerNs};
            verdict = OnTick(*c, firstTick + t, v, r.judge, pt, r);
        }
        for (int a = 0; a < 3; ++a) r.judge.previous[a] = s.pos[a];
        return verdict == kJudgeContinue;
    }
    __device__ bool ScriptTick(std::uint32_t j, std::uint32_t t, model::TwinState &s, const race::TwRaceEvents &ev, const model::RespTick &contacts) {
        const ScriptedCar car = CarOfScripts(scripts, lane);
        if (car.failed || c->targets == 0u) {
            verdict = kJudgeUnsupported;
            return false;
        }
        if (!finished && ev.raceCompleted != 0u) {
            finished = true;
            finishLowerNs = s.finishPresent != 0u ? (static_cast<std::uint64_t>(s.finishLowerNs[1]) << 32) | s.finishLowerNs[0] : 0u;
        }
        const auto index = jobs[j].controls + t;
        std::int64_t stuntPoints = -1;
        bool recordedFinish = false;
        if (c->stuntJobs != nullptr) {
            auto &sidecar = c->stuntJobs[j];
            if (!AdvanceStunts(sidecar, StuntInputsOf(*c, j, firstTick + t, index), *car.afterStep, contacts, ev.respawned, &recordedFinish)) {
                verdict = kJudgeUnsupported;
                return false;
            }
            stunt_judge::ApplyRespawnPenalty(sidecar.score, car.respawnsAfterStep);
            stuntPoints = static_cast<std::int64_t>(sidecar.score.stuntsScore);
        }
        verdict = fvjudge::OnTickTargets<true>(*c, firstTick + t, s, controls[index], previous, ev.cpLastSlot, finished, finishLowerNs, jobs[j].iteration, r.judge,
                                               c->scripted != nullptr ? c->scripted + kScriptedDoubles * j : nullptr, JobHistory(*c, j), stuntPoints,
                                               recordedFinish, &car);
        Remember(s, previous);
        fvjudge::RememberValues<true>(*c, s, controls[index], previous, &car);
        for (int a = 0; a < 3; ++a) r.judge.previous[a] = s.pos[a];
        return verdict == kJudgeContinue;
    }
    __device__ void Done(std::uint32_t j, std::uint32_t ticks, const LaneCounts &counts) {
        if (ticks == 0u) Begin(j);
        r.ticks = ticks;
        r.verdict = verdict;
        r.lost = counts.lost != 0u ? 1u : 0u;
        results[j] = r;
        substeps += counts.substeps;
        this->ticks += ticks;
        if (tailJob != nullptr) {
            tailJob[2u * j + 1u] = GlobalTimer();
            tailTicks[j] = ticks;
        }
    }
};

// packs: the world's packs as a __grid_constant__ parameter (M round 6: the detection's DevWorld fields, the car shapes and
// the world's pointers, are constant-bank operands instead of generic loads through a pointer)
// kShift: bytes of scratch a thread added for nothing but their size. On AMD the lanes keep about 16 KB a thread there, and
// some sizes are up to 3 times slower with the very same code, or hold the card until the driver resets the display
// (ScratchSizeSafe). Any edit of the judge moves the size, and it differs from one AMD target to the next: so there are
// kScratchEntries entries, and LanesKernel takes a safe one or none. (RunLanes, all of the code, is one function they share,
// except on maps with scripts, where the compiler puts a copy in each.)
template <int kMap, std::size_t kShift>
__global__ void SearchLanesKernel(const TW_GRID_CONSTANT DevPacks packs, const TW_GRID_CONSTANT JudgeConfig c, const SearchJob *jobs, std::uint32_t n,
                                  const model::TwinState *starts, const std::uint32_t *controls, SearchResult *results,
                                  KernelStats *stats, LaneRows rows, unsigned *next, std::uint32_t chunk, const std::uint32_t *count,
                                  TailRec tail) {
#if defined(__HIPCC__)
    [[maybe_unused]] char shift[kShift != 0u ? kShift : 1u];   // (for the whole kernel: in a block of its own it shares its place)
    if constexpr (kShift != 0u) asm volatile("" : : "r"(static_cast<void *>(shift)) : "memory");
#endif
    LaneJobs<kMap> J{count != nullptr ? *count : n, jobs, starts, controls, results, &c};
    J.lane = blockIdx.x * blockDim.x + threadIdx.x;
    J.substeps = 0u;
    J.ticks = 0u;
    J.tailJob = tail.job;
    J.tailTicks = tail.ticks;
    constexpr bool kAtHand = TW_GPU_SCRIPTS_AT_HAND != 0 && kMap == kMapScripts;
    alignas(64) unsigned char mine[kAtHand ? kScriptLaneRoom : 64u];   // (for the whole kernel, as shift)
    if constexpr (kMap == kMapScripts) {
        J.scripts = c.scripts;
        J.scripts.mine = kAtHand ? mine : nullptr;
        J.packs = &packs;
    }
    const std::uint32_t warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (tail.warp != nullptr && (threadIdx.x & 31u) == 0u && tail.warp[2u * warp] == 0u) tail.warp[2u * warp] = GlobalTimer();
    if (tail.count != nullptr && blockIdx.x == 0u && threadIdx.x == 0u) *tail.count = J.count;
    RunLanes<LaneJobs<kMap>, false, false, OnePack>(OnePack{&packs}, J, rows, next, chunk, nullptr);
    if (tail.warp != nullptr && (threadIdx.x & 31u) == 0u) tail.warp[2u * warp + 1u] = GlobalTimer();
    atomicAdd(&stats->substeps, J.substeps);
    atomicAdd(&stats->ticks, J.ticks);
}

using LanesEntry = decltype(&SearchLanesKernel<kMapPlain, 0u>);
// The lanes' entry for the current device (SearchLanesKernel); an error when none has a safe size.
template <int kMap>
bool LanesKernel(LanesEntry *entry, std::string *error) {
    *entry = &SearchLanesKernel<kMap, 0u>;
#if defined(__HIPCC__)
    const LanesEntry entries[kScratchEntries] = {&SearchLanesKernel<kMap, 0u>, &SearchLanesKernel<kMap, kScratchShift>,
                                                 &SearchLanesKernel<kMap, 2u * kScratchShift>};
    std::size_t bytes[kScratchEntries] = {};
    for (int k = 0; k < kScratchEntries; ++k) {
        cudaFuncAttributes a{};
        if (!Check(cudaFuncGetAttributes(&a, entries[k]), "lanes kernel", error)) return false;
        bytes[k] = a.localSizeBytes > 0 ? static_cast<std::size_t>(a.localSizeBytes) : 0u;
    }
    const int safe = SafeScratchEntry(bytes);
    if (safe < 0) {
        *error = std::string(kMap == kMapPlain ? "lanes kernel" : kMap == kMapSetups ? "lanes kernel (clips change the setup)"
                             : kMap == kMapScripts ? "lanes kernel (map with scripts)" : "lanes kernel (map with clips)") + ": no safe scratch size on this GPU (" + std::to_string(bytes[0]) + ", " +
                 std::to_string(bytes[1]) + " and " + std::to_string(bytes[2]) + " bytes a thread)";
        return false;
    }
    *entry = entries[safe];
#else
    (void)error;
#endif
    return true;
}

// A device buffer that keeps its capacity.
struct Grow {
    DevBuffer b;
    bool Fit(std::size_t n, std::string *error) { return n <= b.bytes || b.Alloc(std::max(n, b.bytes + b.bytes / 2u), error); }
};

// Pinned host memory that keeps its capacity.
struct Pinned {
    void *p = nullptr;
    std::size_t bytes = 0;
    Pinned() = default;
    Pinned(const Pinned &) = delete;
    Pinned &operator=(const Pinned &) = delete;
    ~Pinned() {
        if (p != nullptr) cudaFreeHost(p);
    }
    bool Fit(std::size_t n, std::string *error) {
        if (n <= bytes) return true;
        if (p != nullptr) cudaFreeHost(p);
        p = nullptr;
        bytes = 0;
        const std::size_t want = std::max(n, bytes + bytes / 2u);
        if (!Check(cudaMallocHost(&p, want), "cudaMallocHost", error)) return p = nullptr, false;
        bytes = want;
        return true;
    }
};

// A set's lanes' launch, kept for the batch's further launches (slices).
struct LanesLaunch {
    std::uint32_t blocks = 0u;
    DevPacks packs{};
    JudgeConfig config{};
    const SearchJob *jobs = nullptr;
    std::uint32_t n = 0u;
    const model::TwinState *starts = nullptr;
    const std::uint32_t *controls = nullptr, *count = nullptr;
    TailRec tail{};
    std::uint32_t launched = 0u;   // launches queued so far
};

// One job set: host staging, device buffers, its stream.
struct JobSet {
    Pinned hJobs, hControls, hResults;
    Grow dJobs, dControls, dResults;
    DevBuffer stuntJobs, stuntControls, stuntPlaces;
    Pinned hStuntControls;
    std::size_t stuntControlCount = 0u; // host staging count, set by StuntControls
    Pinned hScripted;   // Scripted: the jobs' objectives for the next Submit (scriptedJobs of them), then its results
    Grow dScripted;
    std::size_t scriptedJobs = 0u;
    Pinned hScriptedSeeds;   // ScriptedSeeds: the next SubmitJobs'
    Grow dScriptedSeeds;
    std::size_t scriptedSeeds = 0u;
    Pinned hTemporalSeeds;   // TemporalSeeds: the next Submit's
    Grow dTemporalSeeds, dTemporalJobs;
    Pinned hTemporalJobs;   // KeepHistories
    std::size_t historyWords = 0u;   // ... of a job, to be copied by CopyBack
    std::size_t temporalSeeds = 0u;
    bool temporalOwnSeeds = false;
    bool temporalStaged = false;
    DevBuffer scriptLanes;   // ScriptRun::lanes
    Pinned hScriptAt, hScriptInputs;   // SetScriptInputs: the next Submit's
    Grow dScriptAt, dScriptInputs;
    std::size_t scriptAt = 0u, scriptInputs = 0u;
    DevBuffer stats;
    const void *alive = nullptr;   // SearchEngine::Dev::alive
    Pinned hAlive;                 // ... as the batch's end found it
    Pinned hStats;   // KernelStats (pinned: a copy to pageable memory would make Submit wait for the kernel)
    LaneSpace space; // the lane runner's lanes, rows and pool counter
    LanesLaunch launch;
    double earlierMs = 0.0;   // the batch's launches before e0
    cudaStream_t stream = nullptr;
    cudaStream_t post = nullptr;   // PostStream (null: the set's stream)
    cudaEvent_t e0 = nullptr, e1 = nullptr, up = nullptr;
    cudaEvent_t eP = nullptr;   // MarkPost: the work after the lanes queued (a batch that follows this one waits for it, else e1)
    bool marked = false;
    std::size_t n = 0u;
    std::size_t prepared = 0u;   // ReserveJobs: the lanes are sized for this many jobs
    DevBuffer tail;              // FOREVERVALIDATOR_TWIN_GPU_TAIL: TailRec's arrays for `tailJobs` jobs and the lanes' warps
    std::size_t tailJobs = 0u;
    std::chrono::steady_clock::time_point submitted;
    ~JobSet() {
        if (stream != nullptr) cudaStreamSynchronize(stream);   // a set still in flight (a batch run ahead)
        if (post != nullptr) cudaStreamSynchronize(post);
        if (e0 != nullptr) cudaEventDestroy(e0);
        if (e1 != nullptr) cudaEventDestroy(e1);
        if (up != nullptr) cudaEventDestroy(up);
        if (eP != nullptr) cudaEventDestroy(eP);
        if (stream != nullptr) cudaStreamDestroy(stream);
        if (post != nullptr) cudaStreamDestroy(post);
    }
};

}  // namespace

struct SearchEngine::Dev {
    ConstCarHold carHold;   // first: released last, after the sets' streams (TW_GPU_CONST_CAR)
    CarPacks car;
    std::unique_ptr<ScriptPacks> scripts;   // null: the map has none
    CollisionPacks collision;
    DevBuffer starts[2];   // the start states: Init's and every SetStarts' alternately (Starts: the last ones)
    int startsAt = 0;
    const model::TwinState *Starts() const { return static_cast<const model::TwinState *>(starts[startsAt].ptr); }
    DevBuffer packs;   // the world's DevPacks (the lane runner reads them through a pointer)
    DevBuffer tables;                         // SetTargets
    struct Targets {
        DevBuffer evaluator, condition, fast, triggers;
        bool hasFast = false;   // BuildDistanceFast
        std::size_t conditionBytes = 0u;
    };
    Targets targets[2];   // every SetTargets' alternately, as the start states
    int targetsAt = 0;
    DevBuffer stuntSeed;                      // SetStuntSeed (immutable in flight)
    DevBuffer alive;                          // kAlive, written once: a card that its driver reset has lost it, and may still answer
    static constexpr std::uint64_t kAlive = 0x5ee7a11ce0f7317eull;
    bool Lives(const JobSet &js, std::string *error) const {   // the set's results on the host are the card's
        std::uint64_t now = 0u;
        std::memcpy(&now, js.hAlive.p, sizeof now);
        if (now == kAlive) return true;
        return *error = "the GPU's batch result is invalid (its memory is lost): its driver probably reset it", false;   // (ForeverTAS looks for these words)
    }
    JobSet sets[kMaxSets];
    std::uint32_t temporalWords = 0u;      // SetTemporal
    bool scripted = false;                 // SetScripted
    bool keepHistories = false;            // KeepHistories
    int used = 2;                          // SetSets
    LanesEntry lanes = nullptr;            // Init: LanesKernel, with or without the map's clips
    double timerPerMs = 1e6;               // GlobalTimer's rate
    std::uint32_t planned = 1u;            // the launches queued at once for a batch: what the last ones needed
    bool PrepareLanes(JobSet &js, std::size_t jobs, std::string *error);
    bool Launch(JobSet &js, std::uint32_t launches, std::string *error);
    bool Finished(JobSet &js, SearchStats *stats);
    unsigned long long tailLastEnd = 0u;   // FOREVERVALIDATOR_TWIN_GPU_TAIL: the last batch's kernel end (globaltimer)
};

SearchEngine::SearchEngine() = default;
SearchEngine::~SearchEngine() {
    if (dev_ && std::getenv("TW_GPU_DETECT_STATS") != nullptr) {   // the session's detections, per warp call
        unsigned long long a[CollisionPacks::kDetectStats];
        std::string error;
        if (dev_->collision.DetectStats(a, &error)) CollisionPacks::PrintDetectStats(a);
    }
}

bool SearchEngine::SetStarts(const model::TwinState *starts, std::size_t startCount, std::string *error) {
    if (!dev_) return *error = "twin gpu: the engine is not initialized", false;
    // into the buffer the sets in flight do not read (theirs are the last SetStarts' or Init's), grown only when too small
    // (freeing waits for the device); then the null stream waited for, so the copy (and any other upload on it, such as
    // DeviceGeneration's) is complete before a later launch on a set's stream, which does not wait for the null stream
    Dev &d = *dev_;
    DevBuffer &b = d.starts[1 - d.startsAt];
    const std::size_t bytes = sizeof(model::TwinState) * startCount;
    if (b.bytes < bytes && !b.Alloc(bytes, error)) return false;
    if (bytes != 0u && (!Check(cudaMemcpy(b.ptr, starts, bytes, cudaMemcpyHostToDevice), "starts H2D", error) ||
                        !Check(cudaStreamSynchronize(nullptr), "starts H2D", error))) {
        return false;
    }
    d.startsAt = 1 - d.startsAt;
    return true;
}

bool SearchEngine::Init(const model::CarForceConsts &car, const model::WaterZone *water, const race::TwRaceMap &race,
                        const world::WorldPackView &view, const collide::CarShapes &shapes, const model::TwinState *starts,
                        std::size_t startCount, std::string *error, const HostWorld *world,
                        const model::TwinRaceClips *clips, const HostScripts *scripts) {
    auto d = std::make_unique<Dev>();
    if (scripts != nullptr) {
        if (clips == nullptr) return *error = "SearchEngine: a map with scripts has no clips", false;
        d->scripts = std::make_unique<ScriptPacks>();
        if (!d->scripts->Upload(*scripts, error)) return false;
    }
#if defined(__HIPCC__)
    {   // (wall_clock64's rate, kHz)
        int device = 0, rate = 0;
        if (!Check(cudaGetDevice(&device), "cudaGetDevice", error) ||
            !Check(hipDeviceGetAttribute(&rate, hipDeviceAttributeWallClockRate, device), "wall clock rate", error)) return false;
        if (rate <= 0) return *error = "SearchEngine: the GPU tells no clock rate", false;
        d->timerPerMs = static_cast<double>(rate);
    }
#endif
    bool spheres = shapes.HasSpheres() || shapes.hanging != 0u;   // or shapes that hang on others: DetectSized (the map's own car, and those of its clips)
    for (std::uint32_t i = 0; clips != nullptr && clips->shapes != nullptr && i < clips->carCount; ++i) spheres |= clips->shapes[i].HasSpheres() || clips->shapes[i].hanging != 0u;
    if (!d->car.Upload(car, water, race, error, clips) ||
        !(d->car.dev()->c == nullptr ? LanesKernel<kMapPlain>(&d->lanes, error)
          : scripts != nullptr ? LanesKernel<kMapScripts>(&d->lanes, error)
          : model::OnlySetups(*clips) && !spheres ? LanesKernel<kMapSetups>(&d->lanes, error)
                                                  : LanesKernel<kMapAll>(&d->lanes, error)) ||
        !d->collision.Upload(view, shapes, error, world, spheres) ||
        !d->starts[0].Put(starts, sizeof(model::TwinState) * startCount, error) || !d->alive.Put(&Dev::kAlive, sizeof Dev::kAlive, error))
        return false;
    {
        const CarPacks::Dev *car = d->car.dev();
        const CollisionPacks::Dev *col = d->collision.dev();
        const DevPacks packs{car->k, car->w, car->r, col->w, car->c, car->shapes};
        if (!d->packs.Put(&packs, sizeof packs, error)) return false;
    }
    if (TW_GPU_CONST_CAR != 0 && clips == nullptr) {   // the lane runner's car constants in constant memory (one car per device at a time): the
        // bytes are written only while no live engine on the device reads them (a session after another map's: uploaded again),
        // so no launch ever reads another engine's constants; two live engines with different cars on one device: refused
        ConstCarSlots &slots = CarSlots();
        const std::lock_guard<std::mutex> hold(slots.lock);
        int device = 0;
        if (!Check(cudaGetDevice(&device), "cudaGetDevice", error)) return false;
        ConstCarSlots::Slot &slot = slots.byDevice[device];
        const unsigned char *b = reinterpret_cast<const unsigned char *>(&car);
        if (slot.bytes.size() != sizeof car || !std::equal(slot.bytes.begin(), slot.bytes.end(), b)) {
            if (slot.live != 0) return *error = "SearchEngine: a live engine on this device holds another car's constants (TW_GPU_CONST_CAR)", false;
            if (!Check(cudaMemcpyToSymbol(gCarK, &car, sizeof car), "car constants", error)) return false;
            slot.bytes.assign(b, b + sizeof car);
        }
        ++slot.live;
        d->carHold.device = device;
    }
    // FOREVERVALIDATOR_TWIN_SEARCH_GPU_POST=1: a set's outcomes on a stream of the greatest priority (PostStream)
    const char *postEnv = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_GPU_POST");
    const bool post = postEnv != nullptr && std::strcmp(postEnv, "1") == 0;
    int least = 0, greatest = 0;
    if (!Check(cudaDeviceGetStreamPriorityRange(&least, &greatest), "cudaDeviceGetStreamPriorityRange", error)) return false;
    for (JobSet &js : d->sets) {
        js.alive = d->alive.ptr;
        if (!js.stats.Alloc(sizeof(KernelStats), error) || !js.hStats.Fit(sizeof(KernelStats), error) || !js.hAlive.Fit(sizeof(std::uint64_t), error) ||
            !Check(cudaStreamCreateWithFlags(&js.stream, cudaStreamNonBlocking), "cudaStreamCreate", error) ||
            (post && !Check(cudaStreamCreateWithPriority(&js.post, cudaStreamNonBlocking, greatest), "cudaStreamCreate", error)) ||
            !Check(cudaEventCreate(&js.e0), "cudaEventCreate", error) || !Check(cudaEventCreate(&js.e1), "cudaEventCreate", error) ||
            !Check(cudaEventCreate(&js.up), "cudaEventCreate", error) ||
            !Check(cudaEventCreateWithFlags(&js.eP, cudaEventDisableTiming), "cudaEventCreate", error))
            return false;
    }
    dev_ = std::move(d);
    // one job of no tick on each set: the module's load and the kernel's local memory come with the engine, not with
    // the first batch
    for (int set = 0; set < kMaxSets; ++set) {
        SearchJob *job = Jobs(set, 1u, error);
        if (job == nullptr || Controls(set, 1u, error) == nullptr) return false;
        *job = SearchJob{};
        SearchStats st;
        if (!Submit(set, JudgeConfig{}, 1u, 0u, error) || Collect(set, &st, error) == nullptr) return false;
    }
    return true;
}

std::size_t SearchEngine::WorldBytes() const {
    return dev_ ? dev_->collision.Bytes() + dev_->stuntSeed.bytes : 0u;
}

namespace {
// FOREVERVALIDATOR_TWIN_GPU_SCHEDULE: lanes (default, the lockstep lane runner) | tick (one job a thread, RunTick)
bool LaneSchedule() {
    static const bool lanes = [] {
        const char *v = std::getenv("FOREVERVALIDATOR_TWIN_GPU_SCHEDULE");
        return v == nullptr || std::strcmp(v, "tick") != 0;
    }();
    return lanes;
}
constexpr std::uint32_t kSpareBlocks = 8u;   // SubmitJobs' lane kernel: blocks left free (see there), at most a sixteenth of them
bool TailOn() {   // FOREVERVALIDATOR_TWIN_GPU_TAIL: per batch, the lane kernel's warps and jobs over time (measurement)
    static const bool on = std::getenv("FOREVERVALIDATOR_TWIN_GPU_TAIL") != nullptr;
    return on;
}
// The set's tail record for its lanes and up to `jobs` jobs (allocated when it grows: allocation synchronizes the device).
bool FitTail(JobSet &js, std::size_t jobs, std::string *error) {
    if (!TailOn() || (js.tailJobs >= jobs && js.tail.bytes != 0u)) return true;
    const std::size_t warps = js.space.lanes / 32u;
    if (!js.tail.Alloc(sizeof(unsigned long long) * (2u * warps + 2u * jobs) + sizeof(std::uint32_t) * (jobs + 1u), error)) return false;
    js.tailJobs = jobs;
    return true;
}
TailRec Tail(const JobSet &js) {
    if (!TailOn() || js.tail.bytes == 0u) return TailRec{nullptr, nullptr, nullptr, nullptr};
    const std::size_t warps = js.space.lanes / 32u;
    unsigned long long *w = static_cast<unsigned long long *>(js.tail.ptr);
    std::uint32_t *t = reinterpret_cast<std::uint32_t *>(w + 2u * warps + 2u * js.tailJobs);
    return TailRec{w, w + 2u * warps, t, t + js.tailJobs};
}
// The batch's lane kernel over time (after the set's stream is done).
void PrintTail(const JobSet &js, unsigned long long *lastEnd) {
    const TailRec r = Tail(js);
    if (r.warp == nullptr) return;
    const std::size_t warps = js.space.lanes / 32u;
    std::vector<unsigned long long> w(2u * warps), j(2u * js.tailJobs);
    std::vector<std::uint32_t> ticks(js.tailJobs + 1u);
    if (cudaMemcpy(w.data(), r.warp, sizeof(unsigned long long) * w.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(j.data(), r.job, sizeof(unsigned long long) * j.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(ticks.data(), r.ticks, sizeof(std::uint32_t) * ticks.size(), cudaMemcpyDeviceToHost) != cudaSuccess)
        return;
    const std::size_t count = std::min<std::size_t>(ticks[js.tailJobs], js.tailJobs);
    unsigned long long t0 = ~0ull, t1 = 0u, firstExit = ~0ull, lastTake = 0u;
    double warpNs = 0.0, laneNs = 0.0, tickSum = 0.0, jobNsMax = 0.0;
    std::uint32_t tickMax = 0u;
    std::size_t ran = 0u;   // warps that ran (the spare blocks' do not)
    for (std::size_t k = 0; k < warps; ++k) {
        if (w[2u * k] == 0u) continue;
        ++ran;
        t0 = std::min(t0, w[2u * k]);
        t1 = std::max(t1, w[2u * k + 1u]);
        firstExit = std::min(firstExit, w[2u * k + 1u]);
        warpNs += static_cast<double>(w[2u * k + 1u] - w[2u * k]);
    }
    for (std::size_t k = 0; k < count; ++k) {
        lastTake = std::max(lastTake, j[2u * k]);
        const double d = static_cast<double>(j[2u * k + 1u] - j[2u * k]);
        laneNs += d;
        jobNsMax = std::max(jobNsMax, d);
        tickSum += ticks[k];
        tickMax = std::max(tickMax, ticks[k]);
    }
    const double span = static_cast<double>(t1 - t0);
    unsigned parked = 0u;   // parking: the groups set aside (the rings' pushes)
    if (js.space.Rows().quantum != 0u) {
        unsigned c[lockstep::kRingCounters + 2 * lockstep::kBuckets] = {};
        if (cudaMemcpy(c, js.space.Next(), sizeof c, cudaMemcpyDeviceToHost) == cudaSuccess)
            for (int b = 0; b < lockstep::kBuckets; ++b) parked += c[lockstep::kRingCounters + 2 * b + 1];
    }
    char alive[160];
    int at = 0;
    for (int f = 1; f <= 9; ++f) {   // warps still running at f/10 of the span
        const unsigned long long t = t0 + static_cast<unsigned long long>(span * f / 10.0);
        std::size_t n = 0u;
        for (std::size_t k = 0; k < warps; ++k) n += w[2u * k] != 0u && w[2u * k + 1u] > t ? 1u : 0u;
        at += std::snprintf(alive + at, sizeof alive - at, "%s%.0f", f == 1 ? "" : " ", 100.0 * n / ran);
    }
    if (const char *path = std::getenv("FOREVERVALIDATOR_TWIN_GPU_TAIL_DUMP")) {   // per job: pool index, taken, done (ns from
        // the kernel's first warp start), ticks; a header line per batch with the lanes and the gap after the last kernel
        if (FILE *f = std::fopen(path, "a")) {
            std::fprintf(f, "batch %zu %u %lld\n", count, static_cast<unsigned>(ran * 32u),
                         *lastEnd != 0u ? static_cast<long long>(t0) - static_cast<long long>(*lastEnd) : 0ll);
            for (std::size_t k = 0; k < count; ++k)
                std::fprintf(f, "%zu %lld %lld %u\n", k, static_cast<long long>(j[2u * k]) - static_cast<long long>(t0),
                             static_cast<long long>(j[2u * k + 1u]) - static_cast<long long>(t0), ticks[k]);
            std::fclose(f);
        }
    }
    std::fprintf(stderr,
                 "twin gpu tail: %zu jobs on %u lanes (%.2f a lane), span %.2f ms (starts %+.2f ms after the last kernel's end), "
                 "warps used %.1f%%, lanes used %.1f%%, last job taken at %.1f%%, first warp exit at %.1f%%, warps running at 10..90%%: "
                 "%s; ticks a job mean %.1f max %u, job time mean %.2f max %.2f ms; lane-ms %.0f from %.3f to %.3f ms; %u groups parked\n",
                 count, static_cast<unsigned>(ran * 32u), static_cast<double>(count) / (ran * 32u), span / 1e6,
                 *lastEnd != 0u ? (static_cast<double>(t0) - static_cast<double>(*lastEnd)) / 1e6 : 0.0, 100.0 * warpNs / (ran * span),
                 100.0 * laneNs / (ran * 32u * span), 100.0 * static_cast<double>(lastTake - t0) / span,
                 100.0 * static_cast<double>(firstExit - t0) / span, alive, count ? tickSum / count : 0.0, tickMax,
                 count ? laneNs / count / 1e6 : 0.0, jobNsMax / 1e6, laneNs / 1e6, static_cast<double>(t0 % 1000000000000ull) / 1e6,
                 static_cast<double>(t1 % 1000000000000ull) / 1e6, parked);
    *lastEnd = t1;
}
// FOREVERVALIDATOR_TWIN_GPU_PARK: the lane runner's parking quantum in ticks (default 16; 0: none): a warp's group of jobs is
// set aside at a tick's start when waiting work (the pool's next jobs, a parked group) has more ticks left, so a batch's jobs
// end together instead of in a last round on a few lanes (round 8, E)
constexpr std::uint32_t kParkQuantum = 16u;
std::uint32_t ParkQuantum() {
    static const std::uint32_t q = [] {
        const char *v = std::getenv("FOREVERVALIDATOR_TWIN_GPU_PARK");
        return v != nullptr ? static_cast<std::uint32_t>(std::atoi(v)) : kParkQuantum;
    }();
    return q;
}
std::uint32_t ParkMargin() {   // FOREVERVALIDATOR_TWIN_GPU_PARK_MARGIN: ticks (default half the quantum)
    static const std::uint32_t m = [] {
        const char *v = std::getenv("FOREVERVALIDATOR_TWIN_GPU_PARK_MARGIN");
        return v != nullptr ? static_cast<std::uint32_t>(std::atoi(v)) : ParkQuantum() / 2u;
    }();
    return m;
}
std::uint32_t ParkShift() {   // FOREVERVALIDATOR_TWIN_GPU_PARK_SHIFT: the margin is at least left >> shift (default 2: a quarter)
    static const std::uint32_t m = [] {
        const char *v = std::getenv("FOREVERVALIDATOR_TWIN_GPU_PARK_SHIFT");
        return v != nullptr ? static_cast<std::uint32_t>(std::atoi(v)) : 2u;
    }();
    return m;
}
std::uint32_t ParkRounds() {   // FOREVERVALIDATOR_TWIN_GPU_PARK_ROUNDS: groups park for the pool's jobs in its last rounds only (2)
    static const std::uint32_t m = [] {
        const char *v = std::getenv("FOREVERVALIDATOR_TWIN_GPU_PARK_ROUNDS");
        return v != nullptr ? static_cast<std::uint32_t>(std::atoi(v)) : 2u;
    }();
    return m;
}
std::uint32_t ParkMaxRounds() {   // FOREVERVALIDATOR_TWIN_GPU_PARK_JOBS: parking in a batch of at most this many lanes' worth of jobs (3)
    static const std::uint32_t m = [] {
        const char *v = std::getenv("FOREVERVALIDATOR_TWIN_GPU_PARK_JOBS");
        return v != nullptr ? static_cast<std::uint32_t>(std::atoi(v)) : 3u;
    }();
    return m;
}
std::uint32_t BlockThreads() {   // FOREVERVALIDATOR_TWIN_GPU_BLOCK: threads per block (measurement)
    static const std::uint32_t threads = [] {
        const char *v = std::getenv("FOREVERVALIDATOR_TWIN_GPU_BLOCK");
        const long b = v != nullptr ? std::strtol(v, nullptr, 10) : 0;
        return b >= 32 && b <= 1024 ? static_cast<std::uint32_t>(b) : 64u;
    }();
    return threads;
}
}  // namespace

namespace {
// The longest a launch of the lanes runs before it hands over to the batch's next one: every launch ends within a tick of it.
// A display's watchdog resets the driver after 2 s (Windows; amdgpu since Linux 6.19), and what shares the card waits for a
// launch's end. Each handover costs a little (lanes that wait for the last one's tick): on an RTX 5060 launches of 30 ms cost 2%
// of a finish search and nothing of a checkpoint's; on an RX 9070 XT 100 ms cost up to 4%, 200 ms under 1%. AMD on Windows shows
// nothing new during a launch: shorter there. FOREVERVALIDATOR_TWIN_GPU_LAUNCH_MS: another time, 0: a batch in one launch (checks,
// measurement).
#if defined(__HIPCC__) && defined(_WIN32)
constexpr double kLaunchMs = 100.0;
#elif defined(__HIPCC__)
constexpr double kLaunchMs = 200.0;
#else
constexpr double kLaunchMs = 30.0;
#endif
double LaunchMs() {
    static const double ms = [] {
        const char *v = std::getenv("FOREVERVALIDATOR_TWIN_GPU_LAUNCH_MS");
        return v != nullptr ? std::max(0.0, std::atof(v)) : kLaunchMs;
    }();
    return ms;
}
// So many launches of a batch are queued at once at most, a quarter of a second of them: a search that is stopped waits for
// those that are queued, and a batch may need thousands.
std::uint32_t MostQueued() { return LaunchMs() > 0.0 ? static_cast<std::uint32_t>(std::clamp(250.0 / LaunchMs(), 2.0, 64.0)) : 1u; }
}  // namespace

// Lanes per multiprocessor (compute unit) on a map with scripts; 0: as many as the memory holds.
#ifndef TW_GPU_SCRIPT_LANE_CAP
#if defined(__HIPCC__)
#define TW_GPU_SCRIPT_LANE_CAP 0
#else
#define TW_GPU_SCRIPT_LANE_CAP (TW_GPU_SCRIPTS_AT_HAND != 0 ? 512 : 128)
#endif
#endif

bool SearchEngine::Dev::PrepareLanes(JobSet &js, std::size_t jobs, std::string *error) {
    std::size_t most = 0u;   // lanes
    if (scripts != nullptr) {   // as many cars as fit: a third of what is free for each set
        std::size_t free = 0u, total = 0u;
        if (!Check(cudaMemGetInfo(&free, &total), "cudaMemGetInfo", error)) return false;
        most = std::max<std::size_t>((free + js.scriptLanes.bytes) / 3u / scripts->LaneBytes() / BlockThreads() * BlockThreads(), BlockThreads());
#if TW_GPU_SCRIPT_LANE_CAP
        // A car with scripts is tens of KB: with more of them than the card runs at once every tick reads its lanes' cars from
        // memory again (T4: 12,300 attempts/s with 4,096 lanes, 6,600 with 32,768). The other candidates wait for a lane.
        static const int units = [] {
            int device = 0, count = 0;
            return cudaGetDevice(&device) == cudaSuccess && cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device) == cudaSuccess
                       ? count : 0;
        }();
        // FOREVERVALIDATOR_TWIN_GPU_SCRIPT_LANES (measurement): another count a multiprocessor, 0: no cap.
        static const std::size_t each = [] {
            const char *v = std::getenv("FOREVERVALIDATOR_TWIN_GPU_SCRIPT_LANES");
            return v != nullptr ? static_cast<std::size_t>(std::strtoul(v, nullptr, 10)) : std::size_t{TW_GPU_SCRIPT_LANE_CAP};
        }();
        const std::size_t cap = std::max<std::size_t>(static_cast<std::size_t>(units) * each / BlockThreads(), 1u) * BlockThreads();
        // (a batch a little larger than the cap has a lane for each: the few left over would take a whole run of their own)
        if (units > 0 && each != 0u && jobs > cap + cap / 2u) most = std::min(most, cap);
#endif
    }
    if (!js.space.Prepare(lanes, BlockThreads(), jobs, most, error)) return false;
    if (scripts != nullptr) {
        const std::size_t bytes = scripts->LaneBytes() * js.space.lanes;
        if (bytes > js.scriptLanes.bytes && !js.scriptLanes.Alloc(bytes, error)) return false;
    }
    return js.space.PreparePark(jobs, LaneJobs<kMapPlain>::kSaveQuads, scripts != nullptr ? 0u : ParkQuantum(), ParkMargin(), ParkShift(), ParkRounds(), ParkMaxRounds(), error) &&
           js.space.PrepareSlices(LaneJobs<kMapPlain>::kSaveQuads, static_cast<unsigned long long>(LaunchMs() * timerPerMs), error);
}

// `launches` more launches of the set's batch, one after the other: one that finds no work left ends at once.
bool SearchEngine::Dev::Launch(JobSet &js, std::uint32_t launches, std::string *error) {
    LanesLaunch &l = js.launch;
    KernelStats *stats = static_cast<KernelStats *>(js.stats.ptr);
    launches = js.space.sliceTime == 0ull ? 1u : std::min(launches, MostQueued());
    for (std::uint32_t k = 0u; k < launches; ++k) {
        if (l.launched != 0u &&
            !Check(cudaMemsetAsync(&stats->slices, 0, offsetof(SliceWords, longest), js.stream), "slice", error)) return false;
        lanes<<<l.blocks, js.space.threads, 0, js.stream>>>(l.packs, l.config, l.jobs, l.n, l.starts, l.controls,
                                                            static_cast<SearchResult *>(js.dResults.b.ptr), stats,
                                                            js.space.Rows(l.launched, &stats->slices, tables.bytes != 0u ? 1u : dev::lockstep::kSlicePasses), js.space.Next(), 0u, l.count, l.tail);
        ++l.launched;
        if (!Check(cudaGetLastError(), "SearchLanesKernel launch", error)) return false;
    }
    return true;
}

// The set's launches queued so far are done, its stats on the host: whether the batch is.
bool SearchEngine::Dev::Finished(JobSet &js, SearchStats *stats) {
    const SliceWords &w = static_cast<const KernelStats *>(js.hStats.p)->slices;
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, js.e0, js.e1);
    stats->kernelMs = js.earlierMs + ms;
    stats->launches = 1u;
    stats->longestLaunchMs = stats->kernelMs;
    if (js.space.sliceTime == 0ull || js.launch.launched == 0u) return true;
    if (w.open != 0ull) {
        js.earlierMs = stats->kernelMs;
        return false;
    }
    stats->launches = std::max(1u, static_cast<std::uint32_t>(w.ran));
    stats->longestLaunchMs = static_cast<double>(w.longest) / timerPerMs;
    // one more than needed where the last one may not be enough for the next batch (it costs an empty launch)
    planned = stats->launches + (stats->launches > 1u || stats->longestLaunchMs > 0.6 * LaunchMs() ? 1u : 0u);
    return true;
}

// A batch's stats, and whether the card still has its memory, to the host, on the set's stream.
static bool CopyStats(JobSet &js, std::string *error) {
    return Check(cudaMemcpyAsync(js.hStats.p, js.stats.ptr, sizeof(KernelStats), cudaMemcpyDeviceToHost, js.stream), "stats D2H", error) &&
           Check(cudaMemcpyAsync(js.hAlive.p, js.alive, sizeof(std::uint64_t), cudaMemcpyDeviceToHost, js.stream), "stats D2H", error);
}

// Submit's results to the host, on the set's stream.
static bool CopyBack(JobSet &js, const double *scripted, std::string *error) {
    const std::size_t histories = sizeof(std::uint64_t) * js.historyWords * js.n;
    if (histories != 0u &&
        (!js.hTemporalJobs.Fit(histories, error) ||
         !Check(cudaMemcpyAsync(js.hTemporalJobs.p, js.dTemporalJobs.b.ptr, histories, cudaMemcpyDeviceToHost, js.stream), "histories D2H", error)))
        return false;
    return Check(cudaMemcpyAsync(js.hResults.p, js.dResults.b.ptr, sizeof(SearchResult) * js.n, cudaMemcpyDeviceToHost, js.stream),
                 "results D2H", error) &&
           CopyStats(js, error) &&
           (scripted == nullptr ||
            Check(cudaMemcpyAsync(js.hScripted.p, scripted, sizeof(double) * kScriptedDoubles * js.n, cudaMemcpyDeviceToHost, js.stream),
                  "scripted D2H", error));
}

int SearchEngine::Sets() const { return dev_ ? dev_->used : 2; }

bool SearchEngine::SetSets(int sets, std::string *error) {
    if (!dev_ || sets < 2 || sets > kMaxSets) return *error = "SearchEngine: job sets out of range", false;
    dev_->used = sets;
    return true;
}

std::size_t SearchEngine::SetBytes() const {
    if (!dev_) return 0u;
    const JobSet &js = dev_->sets[0];
    return js.space.tickStart.bytes + js.space.end.bytes + js.space.finishStart.bytes + js.space.park.bytes + js.space.next.bytes +
           js.space.slice.bytes +
           js.dResults.b.bytes + js.dJobs.b.bytes +
           js.dControls.b.bytes + js.tail.bytes +
           js.stuntJobs.bytes + js.stuntControls.bytes + js.stuntPlaces.bytes + js.dTemporalSeeds.b.bytes + js.dTemporalJobs.b.bytes + js.dScripted.b.bytes;
}

bool SearchEngine::SetStuntSeed(const stunt_judge::CandidateSidecar &seed, std::string *error) {
    if (!dev_ || dev_->stuntSeed.bytes != 0u || !seed.ready) {
        if (error) *error = "Twin GPU Stunts seed is invalid or already set";
        return false;
    }
    return dev_->stuntSeed.Put(&seed, sizeof(seed), error);
}

constexpr std::size_t kStuntScratchBudget = 32u * 1024u * 1024u;

std::size_t SearchEngine::MaximumStuntJobs(std::size_t ticksPerJob) const {
    if (!dev_ || dev_->stuntSeed.bytes == 0u) return std::numeric_limits<std::size_t>::max();
    const auto bytes = kStuntScratchBudget / dev_->used;
    if (ticksPerJob > (bytes - sizeof(stunt_judge::CandidateSidecar)) / sizeof(stunt_input::TickInputs))
        return 0u;
    return bytes / (sizeof(stunt_judge::CandidateSidecar) + ticksPerJob * sizeof(stunt_input::TickInputs));
}

// A quarter of the memory that is free before the sets are made, and no more than half of what is left of it without
// the desktop's reserve (gpu_memory_budget.h) and Reserve's scratch: Reserve comes last and is refused inside that reserve.
std::size_t SearchEngine::MaximumStuntSlots(int sets) const {
    std::size_t free = 0u, total = 0u;
    if (cudaMemGetInfo(&free, &total) != cudaSuccess) free = 0u;
    const std::size_t kept = std::max<std::size_t>(512u * 1024u * 1024u, total / 100u * 15u) + 2u * kStuntScratchBudget;
    const std::size_t share = std::min(free / 4u, free > kept ? (free - kept) / 2u : 0u);
    return std::max<std::size_t>(std::max(share, kStuntScratchBudget) / static_cast<std::size_t>(std::max(sets, 1)) /
                                         (sizeof(stunt_judge::CandidateSidecar) + sizeof(StuntPlace)), 1u);
}

bool SearchEngine::Reserve(std::size_t jobs, std::size_t controls, std::string *error) {
    jobs = std::max<std::size_t>(jobs, 1u);
    controls = std::max<std::size_t>(controls, 1u);
    for (int set = 0; set < dev_->used; ++set) {
        JobSet &js = dev_->sets[set];
        if (dev_->stuntSeed.bytes != 0u) {
            const auto budget = kStuntScratchBudget / dev_->used;
            if (jobs > budget / sizeof(stunt_judge::CandidateSidecar) ||
                controls > budget / sizeof(stunt_input::TickInputs)) {
                if (error) *error = "Twin GPU Stunts working-set cap";
                return false;
            }
            const auto judgeBytes = jobs * sizeof(stunt_judge::CandidateSidecar);
            const auto controlBytes = controls * sizeof(stunt_input::TickInputs);
            if (judgeBytes + controlBytes > budget) {
                if (error) *error = "Twin GPU Stunts working-set cap";
                return false;
            }
            const bool newJobs = judgeBytes > js.stuntJobs.bytes;
            const bool newControls = controlBytes > js.stuntControls.bytes;
            if (newJobs || newControls) {
                std::size_t free = 0, total = 0;
                if (!Check(cudaMemGetInfo(&free, &total), "Twin Stunts memory headroom", error) ||
                    !::forevervalidator::simulation::GpuAllocationFitsBudget(
                        (newJobs ? judgeBytes : 0u) + (newControls ? controlBytes : 0u), free, total)) {
                    if (error && error->empty())
                        *error = std::string(::forevervalidator::simulation::kGpuMemoryShortfall) + std::to_string(free >> 20u) + " MiB of the card's " + std::to_string(total >> 20u) +
                                 " are free with approximate physics on it, fewer than what stays free for the desktop: a search for stunt points needs more, or exact physics";
                    return false;
                }
                if ((newJobs && !js.stuntJobs.Alloc(judgeBytes, error)) ||
                    (newControls && !js.stuntControls.Alloc(controlBytes, error)) ||
                    !js.hStuntControls.Fit(controlBytes, error)) return false;
            }
        }
        // the lanes only grow (as ReserveJobs): a smaller batch (the session's baseline, one slot) does not shrink them, so the
        // next full batch does not allocate them again (allocation synchronizes the device: 6 frees and allocations of
        // 0.2 ms before the first batch's generation)
        if (LaneSchedule() && jobs > js.prepared && !GrowCapacity(js.prepared, jobs, [&] {
                return dev_->PrepareLanes(js, jobs, error);
            }))
            return false;
        if (dev_->temporalWords != 0u &&
            !js.dTemporalJobs.Fit(sizeof(std::uint64_t) * dev_->temporalWords * jobs, error)) return false;
        if (!js.hJobs.Fit(sizeof(SearchJob) * jobs, error) || !js.hControls.Fit(sizeof(std::uint32_t) * controls, error) ||
            !js.hResults.Fit(sizeof(SearchResult) * jobs, error) || !js.dJobs.Fit(sizeof(SearchJob) * jobs, error) ||
            !js.dControls.Fit(sizeof(std::uint32_t) * controls, error) || !js.dResults.Fit(sizeof(SearchResult) * jobs, error))
            return false;
    }
    return true;
}

SearchJob *SearchEngine::Jobs(int set, std::size_t n, std::string *error) {
    JobSet &js = dev_->sets[set];
    return js.hJobs.Fit(sizeof(SearchJob) * std::max<std::size_t>(n, 1u), error) ? static_cast<SearchJob *>(js.hJobs.p) : nullptr;
}

std::uint32_t *SearchEngine::Controls(int set, std::size_t count, std::string *error) {
    JobSet &js = dev_->sets[set];
    return js.hControls.Fit(sizeof(std::uint32_t) * std::max<std::size_t>(count, 1u), error) ? static_cast<std::uint32_t *>(js.hControls.p)
                                                                                              : nullptr;
}

stunt_input::TickInputs *SearchEngine::StuntControls(int set, std::size_t count, std::string *error) {
    auto &js = dev_->sets[set];
    if (count > js.stuntControls.bytes / sizeof(stunt_input::TickInputs) ||
        js.hStuntControls.p == nullptr) {
        if (error) *error = "Twin GPU Stunts controls exceed their reservation";
        return nullptr;
    }
    js.stuntControlCount = count;
    return static_cast<stunt_input::TickInputs *>(js.hStuntControls.p);
}

bool SearchEngine::SetScriptStart(const HostScripts &scripts, std::string *error) {
    if (!dev_ || dev_->scripts == nullptr) return *error = "SearchEngine: the map has no scripts", false;
    return dev_->scripts->SetStart(scripts, error);
}

bool SearchEngine::SetScriptInputs(int set, const std::vector<std::uint32_t> &at, const std::vector<ScriptInput> &inputs, std::string *error) {
    JobSet &js = dev_->sets[set];
    if (inputs.size() >= (std::size_t{1u} << 28u)) return *error = "SearchEngine: too many inputs for the scripts", false;
    if (!js.hScriptAt.Fit(sizeof at[0] * std::max<std::size_t>(at.size(), 1u), error) ||
        !js.hScriptInputs.Fit(sizeof(ScriptInput) * std::max<std::size_t>(inputs.size(), 1u), error))
        return false;
    std::copy(at.begin(), at.end(), static_cast<std::uint32_t *>(js.hScriptAt.p));
    std::copy(inputs.begin(), inputs.end(), static_cast<ScriptInput *>(js.hScriptInputs.p));
    js.scriptAt = at.size();
    js.scriptInputs = inputs.size();
    return true;
}

// The histories of the set's next `n` jobs, and the ones they go on from (TemporalSeeds) to the device.
static bool StageTemporal(JobSet &js, std::uint32_t words, std::size_t n, JudgeConfig &config, std::string *error) {
    if (!js.temporalStaged) return *error = "SearchEngine: a history search submitted without its prefix", false;
    const std::size_t bytes = sizeof(std::uint64_t) * words * js.temporalSeeds;
    if (!js.dTemporalJobs.Fit(sizeof(std::uint64_t) * words * n, error) ||
        (bytes != 0u && (!js.dTemporalSeeds.Fit(bytes, error) ||
                         !Check(cudaMemcpyAsync(js.dTemporalSeeds.b.ptr, js.hTemporalSeeds.p, bytes, cudaMemcpyHostToDevice,
                                                js.stream), "temporal seeds H2D", error))))
        return false;
    config.temporalJobs = static_cast<std::uint64_t *>(js.dTemporalJobs.b.ptr);
    config.temporalSeeds = bytes != 0u ? static_cast<const std::uint64_t *>(js.dTemporalSeeds.b.ptr) : nullptr;
    config.temporalWords = words;
    config.temporalOwnSeeds = js.temporalOwnSeeds;
    js.temporalStaged = false;
    return true;
}

bool SearchEngine::Submit(int set, const JudgeConfig &given, std::size_t n, std::size_t controlCount, std::string *error, int after) {
    if (!dev_) return *error = "SearchEngine: not initialized", false;
    Dev &d = *dev_;
    JobSet &js = d.sets[set];
    js.n = n;
    js.submitted = std::chrono::steady_clock::now();
    js.launch.launched = 0u;
    js.earlierMs = 0.0;
    if (n == 0u) return true;
    if (!js.dJobs.Fit(sizeof(SearchJob) * n, error) || !js.dControls.Fit(sizeof(std::uint32_t) * std::max<std::size_t>(controlCount, 1u), error) ||
        !js.dResults.Fit(sizeof(SearchResult) * n, error) || !js.hResults.Fit(sizeof(SearchResult) * n, error))
        return false;
    const CarPacks::Dev *car = d.car.dev();
    const CollisionPacks::Dev *col = d.collision.dev();
    const DevPacks packs{car->k, car->w, car->r, col->w, car->c, car->shapes};
    if (!Check(cudaMemcpyAsync(js.dJobs.b.ptr, js.hJobs.p, sizeof(SearchJob) * n, cudaMemcpyHostToDevice, js.stream), "jobs H2D", error) ||
        (controlCount != 0u && !Check(cudaMemcpyAsync(js.dControls.b.ptr, js.hControls.p, sizeof(std::uint32_t) * controlCount,
                                                      cudaMemcpyHostToDevice, js.stream),
                                      "controls H2D", error)) ||
        !Check(cudaMemsetAsync(js.stats.ptr, 0, sizeof(KernelStats), js.stream), "stats", error))
        return false;
    JudgeConfig config = given;
    config.clips = car->c;
    if (d.scripts != nullptr) {
        if (!LaneSchedule()) return *error = "SearchEngine: a map with scripts needs the lane schedule", false;
        if (js.scriptAt != controlCount) return *error = "SearchEngine: the scripts' inputs are not the controls'", false;
        const std::size_t at = sizeof(std::uint32_t) * controlCount, inputs = sizeof(ScriptInput) * js.scriptInputs;
        if (!js.dScriptAt.Fit(std::max<std::size_t>(at, 4u), error) || !js.dScriptInputs.Fit(std::max<std::size_t>(inputs, sizeof(ScriptInput)), error) ||
            (at != 0u && !Check(cudaMemcpyAsync(js.dScriptAt.b.ptr, js.hScriptAt.p, at, cudaMemcpyHostToDevice, js.stream), "script inputs H2D", error)) ||
            (inputs != 0u &&
             !Check(cudaMemcpyAsync(js.dScriptInputs.b.ptr, js.hScriptInputs.p, inputs, cudaMemcpyHostToDevice, js.stream), "script inputs H2D", error)))
            return false;
        js.scriptAt = js.scriptInputs = 0u;
        config.scripts.map = d.scripts->Now();
        config.scripts.inputsAt = static_cast<const std::uint32_t *>(js.dScriptAt.b.ptr);
        config.scripts.inputs = static_cast<const ScriptInput *>(js.dScriptInputs.b.ptr);
    }
    if (d.stuntSeed.bytes != 0u && config.scoringCount == 0u) {
        if (config.targets == 0u || n > js.stuntJobs.bytes / sizeof(stunt_judge::CandidateSidecar) ||
            controlCount != js.stuntControlCount ||
            controlCount > js.stuntControls.bytes / sizeof(stunt_input::TickInputs)) {
            if (error) *error = "Twin GPU Stunts cannot submit without matching reserved job controls";
            return false;
        }
        if (controlCount != 0u &&
            !Check(cudaMemcpyAsync(js.stuntControls.ptr, js.hStuntControls.p,
                    sizeof(stunt_input::TickInputs) * controlCount, cudaMemcpyHostToDevice, js.stream),
                    "Stunts controls H2D", error)) return false;
        js.stuntControlCount = 0u;
        config.stuntSeed = static_cast<const stunt_judge::CandidateSidecar *>(d.stuntSeed.ptr);
        config.stuntJobs = static_cast<stunt_judge::CandidateSidecar *>(js.stuntJobs.ptr);
        config.stuntControls = static_cast<const stunt_input::TickInputs *>(js.stuntControls.ptr);
    }
    if (config.targets != 0u) {
        config.evaluator = d.targets[d.targetsAt].evaluator.ptr;
        config.condition = d.targets[d.targetsAt].condition.ptr;
        config.distanceFast = d.targets[d.targetsAt].hasFast ? d.targets[d.targetsAt].fast.ptr : nullptr;
        config.scripted = nullptr;
        if (js.scriptedJobs >= n) {
            const std::size_t bytes = sizeof(double) * kScriptedDoubles * n;
            if (!js.dScripted.Fit(bytes, error) ||
                !Check(cudaMemcpyAsync(js.dScripted.b.ptr, js.hScripted.p, bytes, cudaMemcpyHostToDevice, js.stream), "scripted H2D", error))
                return false;
            config.scripted = static_cast<double *>(js.dScripted.b.ptr);
        }
        if (d.temporalWords != 0u && config.scoringCount == 0u && !StageTemporal(js, d.temporalWords, n, config, error)) return false;
        js.historyWords = d.keepHistories && config.scoringCount == 0u ? d.temporalWords : 0u;
    }
    const std::uint32_t threads = BlockThreads();
    static const bool clocks = std::getenv("FOREVERVALIDATOR_TWIN_GPU_CLOCKS") != nullptr;
    const std::uint32_t blocks = static_cast<std::uint32_t>((n + threads - 1u) / threads);
    if (after >= 0 && after != set && !Check(cudaStreamWaitEvent(js.stream, d.sets[after].e1, 0), "cudaStreamWaitEvent", error)) return false;
    if (LaneSchedule()) {
        if (js.space.lanes == 0u && !d.PrepareLanes(js, n, error)) return false;
        if (d.scripts != nullptr) {
            config.scripts.lanes = static_cast<unsigned char *>(js.scriptLanes.ptr);
            config.scripts.laneBytes = d.scripts->LaneBytes();
        }
        if (!js.space.ResetPool(js.stream, error)) return false;
        js.launch = LanesLaunch{js.space.blocks, packs, config, static_cast<const SearchJob *>(js.dJobs.b.ptr), static_cast<std::uint32_t>(n),
                                d.Starts(), static_cast<const std::uint32_t *>(js.dControls.b.ptr), nullptr,
                                TailRec{nullptr, nullptr, nullptr, nullptr}, 0u};
        cudaEventRecord(js.e0, js.stream);
        if (!d.Launch(js, d.planned, error)) return false;
    } else {
    cudaEventRecord(js.e0, js.stream);
    SearchKernel<<<blocks, threads, 0, js.stream>>>(packs, config, static_cast<const SearchJob *>(js.dJobs.b.ptr),
                                                    static_cast<std::uint32_t>(n), d.Starts(),
                                                    static_cast<const std::uint32_t *>(js.dControls.b.ptr),
                                                    static_cast<SearchResult *>(js.dResults.b.ptr), static_cast<KernelStats *>(js.stats.ptr),
                                                    clocks);
    }
    cudaEventRecord(js.e1, js.stream);
    if (!Check(cudaGetLastError(), "SearchKernel launch", error) || !CopyBack(js, config.scripted, error)) return false;
    js.scriptedJobs = 0u;
    return true;
}

std::size_t SearchEngine::TargetBytes() const { return sizeof(fvjudge::CudaSearchEvaluatorConfiguration); }

double *SearchEngine::Scripted(int set, std::size_t n, std::string *error) {
    JobSet &js = dev_->sets[set];
    if (!js.hScripted.Fit(sizeof(double) * kScriptedDoubles * std::max<std::size_t>(n, 1u), error)) return nullptr;
    js.scriptedJobs = n;
    return static_cast<double *>(js.hScripted.p);
}

void SearchEngine::SetScripted() {
    if (dev_) dev_->scripted = true;
}

double *SearchEngine::ScriptedSeeds(int set, std::size_t rows, std::string *error, std::size_t more) {
    JobSet &js = dev_->sets[set];
    if (!js.hScriptedSeeds.Fit(sizeof(double) * (kScriptedDoubles + more) * std::max<std::size_t>(rows, 1u), error)) return nullptr;
    js.scriptedSeeds = rows;
    return static_cast<double *>(js.hScriptedSeeds.p);
}

const double *SearchEngine::DeviceScripted(int set) const {
    return dev_->scripted ? static_cast<const double *>(dev_->sets[set].dScripted.b.ptr) : nullptr;
}

const std::uint64_t *SearchEngine::DeviceHistories(int set) const {
    return static_cast<const std::uint64_t *>(dev_->sets[set].dTemporalJobs.b.ptr);
}
void SearchEngine::KeepHistories() {
    if (dev_) dev_->keepHistories = true;
}
const std::uint64_t *SearchEngine::Histories(int set) const {
    return static_cast<const std::uint64_t *>(dev_->sets[set].hTemporalJobs.p);
}

void SearchEngine::SetTemporal(std::uint32_t words) {
    if (dev_) dev_->temporalWords = words;
}

std::uint64_t *SearchEngine::TemporalSeeds(int set, std::size_t rows, bool own, std::string *error) {
    JobSet &js = dev_->sets[set];
    if (!js.hTemporalSeeds.Fit(sizeof(std::uint64_t) * dev_->temporalWords * std::max<std::size_t>(rows, 1u), error)) return nullptr;
    js.temporalSeeds = rows;
    js.temporalOwnSeeds = own;
    js.temporalStaged = true;
    return static_cast<std::uint64_t *>(js.hTemporalSeeds.p);
}

bool SearchEngine::SetTargets(const void *evaluator, std::size_t evaluatorBytes, const std::vector<TargetTable> &triggers,
                              std::size_t tablesField, const unsigned char *tables, std::size_t tableBytes, const void *condition,
                              std::size_t conditionBytes, std::string *error) {
    if (!dev_) return *error = "SearchEngine: not initialized", false;
    Dev &d = *dev_;
    if (tablesField + sizeof(void *) > evaluatorBytes) return *error = "SearchEngine: tables field out of the evaluator", false;
    if (!d.tables.Put(tables, tableBytes, error)) return false;
    std::vector<unsigned char> copy(static_cast<const unsigned char *>(evaluator), static_cast<const unsigned char *>(evaluator) + evaluatorBytes);
    const void *device = tableBytes != 0u ? d.tables.ptr : nullptr;
    std::memcpy(copy.data() + tablesField, &device, sizeof device);
    // into the buffers the sets in flight do not read, grown only when too small, the copies waited for: as SetStarts
    Dev::Targets &t = d.targets[1 - d.targetsAt];
    const auto padded = [](std::size_t bytes) { return (bytes + 15u) & ~std::size_t{15u}; };
    std::size_t triggerBytes = 0u;
    for (const TargetTable &table : triggers) triggerBytes += padded(table.bytes);
    if (t.triggers.bytes < triggerBytes && !t.triggers.Alloc(triggerBytes, error)) return false;
    std::vector<unsigned char> placed(triggerBytes);
    std::size_t at = 0u;
    for (const TargetTable &table : triggers) {
        if (table.field + sizeof(void *) > evaluatorBytes) return *error = "SearchEngine: table field out of the evaluator", false;
        const void *const there = table.bytes != 0u ? static_cast<const unsigned char *>(t.triggers.ptr) + at : nullptr;
        std::memcpy(copy.data() + table.field, &there, sizeof there);
        if (table.bytes != 0u) std::memcpy(placed.data() + at, table.data, table.bytes);
        at += padded(table.bytes);
    }
    if (triggerBytes != 0u &&
        !Check(cudaMemcpy(t.triggers.ptr, placed.data(), triggerBytes, cudaMemcpyHostToDevice), "triggers H2D", error))
        return false;
    t.hasFast = false;
    if (evaluatorBytes == sizeof(fvjudge::CudaSearchEvaluatorConfiguration) && tableBytes == 0u) {
        const std::vector<unsigned char> fast =
                fvjudge::BuildDistanceFast(*static_cast<const fvjudge::CudaSearchEvaluatorConfiguration *>(evaluator));
        if (!fast.empty()) {
            if ((t.fast.bytes < fast.size() && !t.fast.Alloc(fast.size(), error)) ||
                !Check(cudaMemcpy(t.fast.ptr, fast.data(), fast.size(), cudaMemcpyHostToDevice), "distance H2D", error))
                return false;
            t.hasFast = true;
        }
    }
    if ((t.evaluator.bytes < evaluatorBytes && !t.evaluator.Alloc(evaluatorBytes, error)) ||
        (t.condition.bytes < conditionBytes && !t.condition.Alloc(conditionBytes, error)) ||
        !Check(cudaMemcpy(t.evaluator.ptr, copy.data(), evaluatorBytes, cudaMemcpyHostToDevice), "evaluator H2D", error) ||
        (conditionBytes != 0u &&
         !Check(cudaMemcpy(t.condition.ptr, condition, conditionBytes, cudaMemcpyHostToDevice), "condition H2D", error)) ||
        !Check(cudaStreamSynchronize(nullptr), "targets H2D", error))
        return false;
    t.conditionBytes = conditionBytes;
    d.targetsAt = 1 - d.targetsAt;
    return true;
}

bool SearchEngine::CaptureScoringReadings(
        const JudgeConfig &given, const SearchJob &job,
        const std::uint32_t *controls, std::size_t controlCount,
        const std::vector<std::uint32_t> &fields,
        std::vector<ScoringReading> *readings, std::string *error) {
    if (!dev_ || !readings || !controls || controlCount == 0u ||
        controlCount != job.ticks || fields.empty() || fields.size() > 64u ||
        static_cast<std::uint64_t>(job.firstTick) + job.ticks - 1u > UINT32_MAX)
        return *error = "invalid Twin scoring read probe", false;
    constexpr int set = 0;
    DevBuffer deviceFields, deviceReadings;
    const std::vector<ScoringReading> untouched(fields.size());
    const auto bytes = fields.size() * sizeof(ScoringReading);
    if (!deviceFields.Put(fields.data(), fields.size() * sizeof(fields[0]), error) ||
        !deviceReadings.Put(untouched.data(), bytes, error))
        return false;
    SearchJob *placed = Jobs(set, 1u, error);
    std::uint32_t *placedControls = Controls(set, controlCount, error);
    if (!placed || !placedControls) return false;
    *placed = job;
    placed->controls = 0u;
    std::memcpy(placedControls, controls, controlCount * sizeof(controls[0]));
    JudgeConfig config = given;
    config.targets = 1u;
    config.reads = kReadsAll;
    config.scoringTick = job.firstTick + job.ticks - 1u;
    config.scoringCount = static_cast<std::uint32_t>(fields.size());
    config.scoringFields = static_cast<const std::uint32_t *>(deviceFields.ptr);
    config.scoringReadings = static_cast<ScoringReading *>(deviceReadings.ptr);
    if (!Submit(set, config, 1u, controlCount, error)) return false;
    SearchStats stats;
    const SearchResult *result = Collect(set, &stats, error);
    if (!result) return false;
    if (result->lost || result->verdict != kJudgeDone || result->ticks != controlCount)
        return *error = "Twin GPU scoring tick did not reproduce", false;
    readings->resize(fields.size());
    if (!Check(cudaMemcpy(readings->data(), deviceReadings.ptr, bytes, cudaMemcpyDeviceToHost),
               "reading Twin scoring values", error)) return false;
    for (std::size_t i = 0u; i < fields.size(); ++i)
        if ((*readings)[i].source != fields[i])
            return *error = "Twin GPU did not capture the requested scoring field", false;
    return true;
}

bool SearchEngine::UpdateConditionConstants(const void *condition, std::size_t bytes, std::string *error) {
    if (!dev_ || !condition || bytes == 0u || bytes > dev_->targets[dev_->targetsAt].conditionBytes)
        return *error = "SearchEngine: condition update out of range", false;
    return Check(cudaMemcpy(dev_->targets[dev_->targetsAt].condition.ptr, condition, bytes, cudaMemcpyHostToDevice),
                 "updating Twin condition constants", error);
}

bool SearchEngine::ReadTables(unsigned char *host, std::size_t offset, std::size_t bytes, std::string *error) {
    if (!dev_ || offset + bytes > dev_->tables.bytes) return *error = "SearchEngine: tables read out of range", false;
    return Check(cudaMemcpy(host, static_cast<unsigned char *>(dev_->tables.ptr) + offset, bytes, cudaMemcpyDeviceToHost), "tables D2H",
                 error);
}

bool SearchEngine::WriteTables(const unsigned char *host, std::size_t offset, std::size_t bytes, std::string *error) {
    if (!dev_ || offset + bytes > dev_->tables.bytes) return *error = "SearchEngine: tables write out of range", false;
    return Check(cudaMemcpy(static_cast<unsigned char *>(dev_->tables.ptr) + offset, host, bytes, cudaMemcpyHostToDevice), "tables H2D",
                 error);
}

const SearchResult *SearchEngine::Collect(int set, SearchStats *stats, std::string *error, const std::function<bool()> *cancel) {
    *stats = SearchStats{};
    JobSet &js = dev_->sets[set];
    if (js.n == 0u) return nullptr;
    if (!Check(cudaStreamSynchronize(js.stream), "SearchKernel", error) || !dev_->Lives(js, error)) return nullptr;
    while (!dev_->Finished(js, stats)) {
        if (cancel != nullptr && *cancel && (*cancel)()) {
            stats->cancelled = true;
            return nullptr;
        }
        cudaEventRecord(js.e0, js.stream);
        if (!dev_->Launch(js, js.launch.launched, error)) return nullptr;
        cudaEventRecord(js.e1, js.stream);
        if (!CopyBack(js, js.launch.config.scripted, error) || !Check(cudaStreamSynchronize(js.stream), "SearchKernel", error) ||
            !dev_->Lives(js, error)) return nullptr;
    }
    stats->wallMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - js.submitted).count();
    const KernelStats &ks = *static_cast<const KernelStats *>(js.hStats.p);
    stats->substeps = ks.substeps;
    for (int k = 0; k < 8; ++k) stats->clk[k] = ks.clk[k];
    const SearchResult *out = static_cast<const SearchResult *>(js.hResults.p);
    for (std::size_t i = 0; i < js.n; ++i) stats->ticks += out[i].ticks;
    return out;
}

bool SearchEngine::Rest(std::string *error) {
    for (int set = 0; set < dev_->used; ++set) {
        JobSet &js = dev_->sets[set];
        if (!Check(cudaStreamSynchronize(js.stream), "SearchLanesKernel", error) ||
            (js.post != nullptr && !Check(cudaStreamSynchronize(js.post), "SearchLanesKernel outcomes", error)))
            return false;
    }
    return true;
}

bool SearchEngine::ReserveJobs(std::size_t jobs, std::string *error) {
    jobs = std::max<std::size_t>(jobs, 1u);
    for (int set = 0; set < dev_->used; ++set) {
        JobSet &js = dev_->sets[set];
        if (jobs > js.prepared && !GrowCapacity(js.prepared, jobs, [&] {
                return dev_->PrepareLanes(js, jobs, error);
            }))
            return false;
        if (!js.dResults.Fit(sizeof(SearchResult) * jobs, error) || !FitTail(js, js.prepared, error)) return false;
        if (dev_->stuntSeed.bytes != 0u &&
            ((sizeof(stunt_judge::CandidateSidecar) * jobs > js.stuntJobs.bytes &&
              !js.stuntJobs.Alloc(sizeof(stunt_judge::CandidateSidecar) * jobs, error)) ||
             (sizeof(StuntPlace) * jobs > js.stuntPlaces.bytes && !js.stuntPlaces.Alloc(sizeof(StuntPlace) * jobs, error))))
            return false;
        if (dev_->scripted && !js.dScripted.Fit(sizeof(double) * kScriptedDoubles * jobs, error)) return false;
        if (dev_->temporalWords != 0u && !js.dTemporalJobs.Fit(sizeof(std::uint64_t) * dev_->temporalWords * jobs, error)) return false;
    }
    return true;
}

void *SearchEngine::Stream(int set) const { return dev_->sets[set].stream; }
void SearchEngine::MarkPost(int set) {
    JobSet &js = dev_->sets[set];
    cudaEventRecord(js.eP, js.post != nullptr ? js.post : js.stream);
    js.marked = true;
}
void *SearchEngine::PostStream(int set) const {
    const JobSet &js = dev_->sets[set];
    return js.post != nullptr ? js.post : js.stream;
}

const SearchResult *SearchEngine::DeviceResults(int set) const { return static_cast<const SearchResult *>(dev_->sets[set].dResults.b.ptr); }

// After SubmitJobs' or Continue's launches: their end, and the stats to the host.
static bool EndLanes(JobSet &js, std::string *error) {
    cudaEventRecord(js.e1, js.stream);
    return Check(cudaGetLastError(), "SearchLanesKernel launch", error) &&
           (js.post == nullptr || Check(cudaStreamWaitEvent(js.post, js.e1, 0), "cudaStreamWaitEvent", error)) &&
           CopyStats(js, error);
}

bool SearchEngine::SubmitJobs(int set, const JudgeConfig &config, const SearchJob *jobs, const std::uint32_t *controls,
                              const std::uint32_t *count, std::size_t maxJobs, std::string *error, int after, const ScriptRun &heard,
                              const StuntRun &stunts) {
    if (!dev_) return *error = "SearchEngine: not initialized", false;
    Dev &d = *dev_;
    JobSet &js = d.sets[set];
    js.n = maxJobs;
    js.submitted = std::chrono::steady_clock::now();
    js.launch.launched = 0u;
    js.earlierMs = 0.0;
    if (maxJobs == 0u) return true;
    if (!ReserveJobs(maxJobs, error) || !Check(cudaMemsetAsync(js.stats.ptr, 0, sizeof(KernelStats), js.stream), "stats", error)) return false;
    // after >= 0: the lanes after set `after`'s lanes and the work queued after them (MarkPost: its outcomes' kernel, else waiting for
    // SM slots behind these lanes' blocks: 8 ms on pressforward)
    if (after >= 0 && after != set &&
        !Check(cudaStreamWaitEvent(js.stream, d.sets[after].marked ? d.sets[after].eP : d.sets[after].e1, 0), "cudaStreamWaitEvent", error))
        return false;
    js.marked = false;
    if (!js.space.ResetPool(js.stream, error)) return false;
    // kSpareBlocks fewer blocks than the device holds (FOREVERVALIDATOR_TWIN_GPU_SPARE: another count): the slots where the
    // kernels around the lanes run while a batch run ahead fills the slots this batch's blocks leave. Without them the batch's
    // outcomes' kernel waited for the next batch's blocks to leave (rpg 32,768 a batch: 47 ms), and the next batch's
    // generation for this batch's.
    static const std::uint32_t spareAsked = [] {
        const char *v = std::getenv("FOREVERVALIDATOR_TWIN_GPU_SPARE");
        return v != nullptr ? static_cast<std::uint32_t>(std::atoi(v)) : ~0u;
    }();
    // (a GTX 1060 holds 80 blocks, a 750 Ti 40: 8 of them idle would be a tenth or a fifth of the card)
    // (none where this batch and the next leave slots free anyway: a small batch, or a map with scripts, whose lanes are few)
    const std::uint32_t few = std::min(kSpareBlocks, js.space.blocks / 16u + 1u);
    const std::uint32_t spare = spareAsked != ~0u ? spareAsked : 2u * js.space.blocks + few <= js.space.held ? 0u : few;
    const std::uint32_t blocks = js.space.blocks > spare + 1u ? js.space.blocks - spare : js.space.blocks;
    if (TailOn() && js.tail.bytes != 0u &&
        !Check(cudaMemsetAsync(js.tail.ptr, 0, sizeof(unsigned long long) * 2u * (js.space.lanes / 32u), js.stream), "tail", error))
        return false;
    JudgeConfig judged = config;
    judged.clips = d.car.dev()->c;
    if (judged.targets != 0u) {
        judged.evaluator = d.targets[d.targetsAt].evaluator.ptr;
        judged.condition = d.targets[d.targetsAt].condition.ptr;
        judged.distanceFast = d.targets[d.targetsAt].hasFast ? d.targets[d.targetsAt].fast.ptr : nullptr;
        judged.scripted = nullptr;
        if (d.scripted) {
            const std::size_t bytes = sizeof(double) * kScriptedDoubles * js.scriptedSeeds;
            if (!js.dScriptedSeeds.Fit(std::max<std::size_t>(bytes, sizeof(double)), error) ||
                (bytes != 0u && !Check(cudaMemcpyAsync(js.dScriptedSeeds.b.ptr, js.hScriptedSeeds.p, bytes, cudaMemcpyHostToDevice,
                                                       js.stream), "scripted seeds H2D", error)))
                return false;
            judged.scripted = static_cast<double *>(js.dScripted.b.ptr);
            judged.scriptedSeeds = static_cast<const double *>(js.dScriptedSeeds.b.ptr);
        }
        if (d.temporalWords != 0u && !StageTemporal(js, d.temporalWords, maxJobs, judged, error)) return false;
    }
    if (d.stuntSeed.bytes != 0u) {
        if (stunts.changes == nullptr || judged.targets == 0u) return *error = "SearchEngine: a Stunts map needs its keys' times", false;
        judged.stuntSeed = static_cast<const stunt_judge::CandidateSidecar *>(d.stuntSeed.ptr);
        judged.stuntJobs = static_cast<stunt_judge::CandidateSidecar *>(js.stuntJobs.ptr);
        judged.stunts = stunts;
        judged.stunts.places = static_cast<StuntPlace *>(js.stuntPlaces.ptr);
    }
    if (d.scripts != nullptr) {
        if (heard.inputsAt == nullptr || judged.targets == 0u) return *error = "SearchEngine: a map with scripts needs their inputs", false;
        judged.scripts = ScriptRun{d.scripts->Now(), static_cast<unsigned char *>(js.scriptLanes.ptr), d.scripts->LaneBytes(), heard.inputsAt, heard.inputs};
    }
    const DevPacks packs{d.car.dev()->k, d.car.dev()->w, d.car.dev()->r, d.collision.dev()->w, d.car.dev()->c, d.car.dev()->shapes};   // M: by value (__grid_constant__)
    js.launch = LanesLaunch{blocks, packs, judged, jobs, static_cast<std::uint32_t>(maxJobs), d.Starts(), controls, count,
                            d.scripts != nullptr ? TailRec{nullptr, nullptr, nullptr, nullptr} : Tail(js), 0u};
    cudaEventRecord(js.e0, js.stream);
    if (!d.Launch(js, d.planned, error)) return false;
    return EndLanes(js, error);
}

bool SearchEngine::Continue(int set, std::string *error) {
    JobSet &js = dev_->sets[set];
    cudaEventRecord(js.e0, js.stream);
    return dev_->Launch(js, js.launch.launched, error) && EndLanes(js, error);
}

const unsigned long long *SearchEngine::LanesOpen(int set) const {
    return &static_cast<const KernelStats *>(dev_->sets[set].stats.ptr)->slices.open;
}

bool SearchEngine::Ready(int set) const {
    const JobSet &js = dev_->sets[set];
    return cudaStreamQuery(js.stream) == cudaSuccess && (js.post == nullptr || cudaStreamQuery(js.post) == cudaSuccess);
}

bool SearchEngine::LanesDone(int set) const { return cudaEventQuery(dev_->sets[set].e1) == cudaSuccess; }

bool SearchEngine::Wait(int set, SearchStats *stats, std::string *error) {
    *stats = SearchStats{};
    JobSet &js = dev_->sets[set];
    if (!Check(cudaStreamSynchronize(js.stream), "SearchLanesKernel", error) ||
        (js.post != nullptr && !Check(cudaStreamSynchronize(js.post), "SearchLanesKernel outcomes", error)))
        return false;
    if (js.n == 0u) return true;
    if (!dev_->Lives(js, error)) return false;
    stats->open = !dev_->Finished(js, stats);
    stats->wallMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - js.submitted).count();
    const KernelStats &ks = *static_cast<const KernelStats *>(js.hStats.p);
    stats->substeps = ks.substeps;
    stats->ticks = ks.ticks;
    for (int k = 0; k < 8; ++k) stats->clk[k] = ks.clk[k];
    PrintTail(js, &dev_->tailLastEnd);
    return true;
}

}  // namespace tw::gpu
