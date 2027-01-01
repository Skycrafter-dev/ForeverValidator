// Generated from src/simulation/backends/cuda/cuda_search_device.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// The search's code for the card that its kernels share: the attempts' inputs, conditions, targets and programs, the records between two
// launches, and what the core kernels are launched with. Each kernel file includes it; no kernel is in it.
#ifndef FOREVERVALIDATOR_SIMULATION_BACKENDS_HIP_HIP_SEARCH_DEVICE_CUH
#define FOREVERVALIDATOR_SIMULATION_BACKENDS_HIP_HIP_SEARCH_DEVICE_CUH

#include "simulation/backends/hip/generated/hip_search_executor.h"
#include "simulation/backends/hip/hip_search_arch_adapter.h"
#include "simulation/backends/hip/hip_core_adapter.h"
#include <forevervalidator/experimental/trigger_groups.h>
#include <forevervalidator/experimental/around_walls_fill.h>
#include <forevervalidator/experimental/around_walls_table.h>
#include <forevervalidator/experimental/car_trigger_distance.h>
#include <forevervalidator/experimental/ellipsoid_distance.h>
#include <forevervalidator/experimental/gate_entry.h>
#include <forevervalidator/experimental/body_angular_velocity.h>
#include <forevervalidator/experimental/pose_secondary.h>
#include <forevervalidator/experimental/search_angle.h>
#include <forevervalidator/experimental/velocity_hold.h>
#include <forevervalidator/experimental/temporal_history.h>
#include <forevervalidator/experimental/trigger_zone.h>
#include "simulation/backends/launch_start.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "simulation/backends/hip/generated/hip_candidate_events.cuh"
#include "simulation/backends/hip/generated/hip_custom_volume.cuh"
#include "simulation/backends/hip/generated/hip_sparse_candidate_events.cuh"
#include "simulation/backends/hip/generated/hip_exact_math.cuh"
#include "simulation/backends/hip/generated/hip_finish_time_refinement.cuh"
#include "simulation/backends/hip/generated/hip_modifier_event_ops.cuh"
#include "simulation/backends/hip/generated/hip_physics_step.cuh"
#include "simulation/backends/hip/generated/hip_race_clips.cuh"
#include "simulation/backends/hip/generated/hip_race_scripts.cuh"
#include "simulation/backends/hip/generated/hip_script_kernels.h"
#include "simulation/backends/hip/generated/hip_static_configuration.h"
#include "simulation/backends/hip/generated/hip_scene_layout.h"
#include "simulation/backends/hip/generated/hip_search_branch_state.cuh"
#include "simulation/backends/hip/generated/hip_search_segments.cuh"
#include "simulation/backends/hip/generated/hip_search_winner_selection.cuh"
#include "simulation/backends/ordered_search_admission.h"
#include "simulation/backends/scripted_lines.h"
#include "simulation/backends/hip/generated/hip_slice_timer.cuh"
#include "simulation/backends/hip/generated/hip_stunts.cuh"
#include "simulation/backends/hip/generated/hip_vehicle_transitions.cuh"
#if defined(__HIP_PLATFORM_AMD__)
#include "simulation/backends/hip/hip_scratch_guard.h"
#endif

// 0: every search runs on the kernels of this file alone.
#if !defined(FOREVERVALIDATOR_SEARCH_CORE)
#define FOREVERVALIDATOR_SEARCH_CORE 1
#endif
#if FOREVERVALIDATOR_SEARCH_CORE
// The most cars that are under way at once (about 5 KB each).
#if !defined(FOREVERVALIDATOR_CORE_CARS)
#define FOREVERVALIDATOR_CORE_CARS (1u << 17u)
#endif
#include "simulation/backends/hip/generated/core/core_way.h"
#include "simulation/backends/hip/generated/core/hip_core_kernel.h"
#include "simulation/backends/hip/generated/core/hip_core_tick.cuh"
#endif

namespace forevervalidator::simulation {


namespace {

// (another shape for a trial: both macros, for host and device; and each of
// the search's larger savings can be left out to see what it brings)
#if !defined(FOREVERVALIDATOR_SEARCH_POOL)
#define FOREVERVALIDATOR_SEARCH_POOL 1
#endif
#if !defined(FOREVERVALIDATOR_SEARCH_SNAPSHOTS)
#define FOREVERVALIDATOR_SEARCH_SNAPSHOTS 1
#endif
#if !defined(FOREVERVALIDATOR_SEARCH_STOPS_EARLY)
#define FOREVERVALIDATOR_SEARCH_STOPS_EARLY 1
#endif
// (see StartKeys)
#if !defined(FOREVERVALIDATOR_SEARCH_ORDERS_BY_STEERING)
#define FOREVERVALIDATOR_SEARCH_ORDERS_BY_STEERING 1
#endif
// (see DistanceBounds)
#if !defined(FOREVERVALIDATOR_SEARCH_DISTANCE_BOUNDS)
#define FOREVERVALIDATOR_SEARCH_DISTANCE_BOUNDS 1
#endif
// (0: each candidate drives for itself)
#if !defined(FOREVERVALIDATOR_SEARCH_JOINS_ALIKE)
#define FOREVERVALIDATOR_SEARCH_JOINS_ALIKE 1
#endif
// (0: each candidate drives its beginning itself)
#if !defined(FOREVERVALIDATOR_SEARCH_SHARES_BEGINNINGS)
#define FOREVERVALIDATOR_SEARCH_SHARES_BEGINNINGS 0   // (why: hip_core_arguments.cuh)
#endif
#if !defined(FOREVERVALIDATOR_SEARCH_BLOCK_SIZE)
#define FOREVERVALIDATOR_SEARCH_BLOCK_SIZE 32u
#endif
#if !defined(FOREVERVALIDATOR_SEARCH_MINIMUM_BLOCKS)
#if defined(__HIP_ARCH__) && __HIP_ARCH__ == 750
// (Turing runs at most 16: past that ptxas knows no bound at all)
#define FOREVERVALIDATOR_SEARCH_MINIMUM_BLOCKS 16u
#else
#define FOREVERVALIDATOR_SEARCH_MINIMUM_BLOCKS 17u
#endif
#endif
constexpr std::uint32_t SimulationBlockSize =
        FOREVERVALIDATOR_SEARCH_BLOCK_SIZE;
constexpr std::uint32_t GenerationBlockSize = 128u;
// One kernel for every batch size: within 1% of a 16-block (more registers)
// build on full GPUs, and a third faster on small batches (warp-coherent
// acceleration). Measured on Stadium, 4k-32k candidates. (On sm_86, too,
// ptxas ignores a bound of 17, so there the measured one had none.)
constexpr std::uint32_t SimulationKernelMinimumBlocksPerSm =
        FOREVERVALIDATOR_SEARCH_MINIMUM_BLOCKS;
// The state before one of the last unfinished ticks is kept, so that exact
// finish refinement replays a few ticks instead of a long timeline suffix:
// copying it takes longer than those ticks do for the few that finish.
#if !defined(FOREVERVALIDATOR_SEARCH_FINISH_STATE_TICKS)
#define FOREVERVALIDATOR_SEARCH_FINISH_STATE_TICKS 8u
#endif
constexpr std::uint32_t FinishCheckpointInterval =
        FOREVERVALIDATOR_SEARCH_FINISH_STATE_TICKS;
constexpr std::uint32_t FinishCheckpointInvalidTick = UINT32_MAX;

enum class DeviceCandidateStatus : std::uint32_t {
    Success,
    Cancelled,
    CapacityExceeded,
    UnsupportedPhysicsTransition,
    ScriptMemoryExceeded,
};

using hip_search_detail::ControlsFromState;
using hip_search_detail::DeviceControlState;
using hip_search_detail::DeviceSample;
using hip_search_detail::InvalidCandidateSlot;
using hip_search_detail::MoreScriptedRows;
using hip_search_detail::ApplyControlEvent;
using hip_search_detail::StuntsFromState;
using hip_search_detail::StrictlyBetter;
namespace modifier_ops = hip_search_modifier_detail;
namespace sparse_events = hip::sparse_candidate_events;

struct DeviceBatchSummary {
    HipSearchStatus status = HipSearchStatus::Success;
    std::uint32_t admittedCandidateCount = 0u;
    std::uint32_t evaluatedCandidateCount = 0u;
    std::uint64_t evaluatorCalls = 0u;
    std::uint64_t totalMutationCount = 0u;
    std::uint64_t mutationImprovementCount = 0u;
    std::uint32_t globalEventCount = 0u;
    bool bestChanged = false;
    bool bestValid = false;
    bool bestMutation = false;
    std::uint64_t bestCandidateId = 0u;
    std::uint32_t bestMutationCount = 0u;
};

// What the candidates of a batch add up to, each adding its own (zeroed
// before; slots are kept from 1 and the first from the end, for that).
struct DeviceBatchTally {
    unsigned long long totalMutationCount;
    std::uint32_t evaluatedCandidateCount;
    std::uint32_t lastFailedSlot;
    std::uint32_t scriptMemoryExceeded;
    std::uint32_t improvingCount;
    std::uint32_t firstImprovingFromEnd;
    std::uint32_t lastImprovingSlot;
    // How often the best changes when they are gone through in order.
    std::uint32_t improvements;
};

// The best of ChunkSize neighbouring candidates among those that improve on
// the batch's incumbent (InvalidCandidateSlot: none does).
constexpr std::uint32_t ChunkSize = 32u;
struct ChunkBest {
    double score;
    std::uint32_t eventCount;
    std::uint32_t slot;
};

// A slice's limits: at most `ticks` ticks (UINT32_MAX: none), until the
// timer passes `time` units after the candidate's launch began (0: none).
// Every candidate runs one tick at least.
struct SliceLimits {
    std::uint32_t ticks = UINT32_MAX;
    std::uint64_t time = 0u;

    __host__ __device__ bool Any() const {
        return ticks != UINT32_MAX || time != 0u;
    }
};

constexpr std::uint32_t SliceSlots = 3u;   // (SlicedLaunch::kSlots)
// When the first block of this launch began (launch_start.h). word: 0 before it.
__device__ __forceinline__ std::uint64_t LaunchStarted(std::uint32_t *word) {
    const std::uint64_t now = hip::SliceTimer();
    return LaunchBegan(now, atomicCAS(word, 0u, LaunchMark(now)));
}

__device__ bool IsAnalog(const HipSearchInputEvent &event) {
    return event.valueKind == 2u;
}

__device__ bool IsSwitch(const HipSearchInputEvent &event) {
    return event.valueKind == 1u;
}

__device__ bool IsSteerAction(std::uint32_t action) {
    return action == 4u;
}

__device__ std::int32_t SaturateAnalog(std::int64_t value) {
    if (value < -65536) {
        return -65536;
    }
    if (value > 65536) {
        return 65536;
    }
    return static_cast<std::int32_t>(value);
}

__device__ bool SameEvent(const HipSearchInputEvent &left,
                          const HipSearchInputEvent &right) {
    return left.timeMs == right.timeMs &&
            left.action == right.action &&
            left.valueKind == right.valueKind &&
            left.value == right.value;
}

__device__ HipSearchInputEvent CandidateInputAt(
        const HipSearchInputEvent *baselineInputs,
        const HipSearchInputEvent *materializedInputs,
        const std::int32_t *compactValues,
        const std::uint32_t *compactOffsets,
        bool compact,
        std::uint32_t index,
        std::uint32_t candidateSlot,
        std::uint32_t candidateStride) {
    if (!compact) {
        return materializedInputs[index];
    }
    HipSearchInputEvent result = baselineInputs[index];
    const std::uint32_t offset = compactOffsets[index];
    if (offset != UINT32_MAX) {
        result.value = compactValues[
                static_cast<std::uint64_t>(offset) *
                        candidateStride +
                candidateSlot];
    }
    return result;
}

class CandidateInputCursor {
public:
    __device__ CandidateInputCursor(
            const HipSearchInputEvent *baselineInputs,
            std::uint32_t baselineInputCount,
            const HipSearchInputEvent *materializedInputs,
            const std::int32_t *compactValues,
            const std::uint32_t *compactOffsets,
            bool compactRandom,
            bool compactEdits,
            bool sparseEvents,
            hip::candidate_events::CoalescedEditStorage edits,
            sparse_events::Storage sparseStorage,
            std::uint32_t finalCount,
            std::uint32_t candidateSlot,
            std::uint32_t candidateStride)
        : baselineInputs_(baselineInputs),
          materializedInputs_(materializedInputs),
          compactValues_(compactValues),
          compactOffsets_(compactOffsets),
          compactRandom_(compactRandom),
          compactEdits_(compactEdits),
          sparseEvents_(sparseEvents),
          candidateSlot_(candidateSlot),
          candidateStride_(candidateStride),
          finalCount_(finalCount),
          editCursor_({
                  {baselineInputs, baselineInputCount, 0},
                  edits,
                  candidateSlot,
                  finalCount}),
          sparseCursor_(
                  baselineInputs, sparseStorage,
                  candidateSlot, finalCount) {}

    __device__ bool Next(HipSearchInputEvent *event) {
        if (sparseEvents_) {
            return sparseCursor_.Next(event);
        }
        if (compactEdits_) {
            return editCursor_.Next(event);
        }
        if (index_ >= finalCount_) {
            return false;
        }
        *event = CandidateInputAt(
                baselineInputs_, materializedInputs_,
                compactValues_, compactOffsets_, compactRandom_,
                index_++, candidateSlot_, candidateStride_);
        return true;
    }

private:
    const HipSearchInputEvent *baselineInputs_ = nullptr;
    const HipSearchInputEvent *materializedInputs_ = nullptr;
    const std::int32_t *compactValues_ = nullptr;
    const std::uint32_t *compactOffsets_ = nullptr;
    bool compactRandom_ = false;
    bool compactEdits_ = false;
    bool sparseEvents_ = false;
    std::uint32_t candidateSlot_ = 0u;
    std::uint32_t candidateStride_ = 0u;
    std::uint32_t finalCount_ = 0u;
    std::uint32_t index_ = 0u;
    hip::candidate_events::CandidateCursor editCursor_;
    sparse_events::Cursor sparseCursor_;
};

__device__ void ApplyControlPrefix(HipCandidatePhysicsState &state,
                                   const HipControlTick &tick) {
    state.world.schemePeriodMs = tick.periodMs;
    state.world.tickTimeMs = tick.timeMs;
}

__device__ bool ValidPackedInputs(
        const void *sceneData,
        const void *configurationData) {
    if (sceneData == nullptr || configurationData == nullptr) {
        return false;
    }
    const auto *scene =
            static_cast<const HipPackedSceneHeader *>(sceneData);
    const auto *configuration =
            static_cast<const HipPackedStaticConfigurationHeader *>(
                    configurationData);
    return scene->magic == HipPackedSceneHeader::Magic &&
            scene->schemaVersion == HipPackedSceneHeader::SchemaVersion &&
            configuration->magic ==
                    HipPackedStaticConfigurationHeader::Magic &&
            configuration->schemaVersion ==
                    HipPackedStaticConfigurationHeader::SchemaVersion;
}

__device__ bool ContainsVolume(
        const HipSearchEvaluatorConfiguration &evaluator,
        const GmVec3 &position) {
    return static_cast<double>(position.x) >= evaluator.values[0] &&
            static_cast<double>(position.y) >= evaluator.values[1] &&
            static_cast<double>(position.z) >= evaluator.values[2] &&
            static_cast<double>(position.x) <= evaluator.values[3] &&
            static_cast<double>(position.y) <= evaluator.values[4] &&
            static_cast<double>(position.z) <= evaluator.values[5];
}

__device__ bool SegmentEntry(
        const HipSearchEvaluatorConfiguration &evaluator,
        const GmVec3 &from,
        const GmVec3 &to,
        double *fraction) {
    const double fromValues[3]{from.x, from.y, from.z};
    const double toValues[3]{to.x, to.y, to.z};
    for (std::uint32_t axis = 0u; axis < 3u; ++axis) {
        const double sweptMinimum =
                fromValues[axis] < toValues[axis]
                ? fromValues[axis] : toValues[axis];
        const double sweptMaximum =
                fromValues[axis] > toValues[axis]
                ? fromValues[axis] : toValues[axis];
        if (sweptMaximum < evaluator.values[axis] ||
            sweptMinimum > evaluator.values[axis + 3u]) {
            return false;
        }
    }

    double enter = 0.0;
    double leave = 1.0;
    for (std::uint32_t axis = 0u; axis < 3u; ++axis) {
        const double delta = toValues[axis] - fromValues[axis];
        if (fabs(delta) <= 1e-12) {
            if (fromValues[axis] < evaluator.values[axis] ||
                fromValues[axis] > evaluator.values[axis + 3u]) {
                return false;
            }
            continue;
        }
        double low =
                (evaluator.values[axis] - fromValues[axis]) / delta;
        double high =
                (evaluator.values[axis + 3u] - fromValues[axis]) / delta;
        if (low > high) {
            const double swap = low;
            low = high;
            high = swap;
        }
        enter = enter > low ? enter : low;
        leave = leave < high ? leave : high;
        if (enter > leave) {
            return false;
        }
    }
    if (enter < 0.0 || enter > 1.0) {
        return false;
    }
    *fraction = enter;
    return true;
}

// (The default values are needed: without them nvcc's code for {x} left
// "vector" as it was in the memory, and a number was taken for a vector.)
struct DeviceConditionValue {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    bool vector = false;
};

// An expression's stack: bytes, or the default values would be written into
// all of it before each evaluation. Only what was pushed is read.
struct DeviceConditionStack {
    static constexpr std::uint32_t Places = 32u;
    alignas(DeviceConditionValue) unsigned char bytes[Places * sizeof(DeviceConditionValue)];
    __device__ __forceinline__ DeviceConditionValue &operator[](std::uint32_t place) {
        return reinterpret_cast<DeviceConditionValue *>(bytes)[place];
    }
};

__device__ double ConditionLength(const GmVec3 &value) {
    return sqrt(static_cast<double>(value.x) * value.x +
                static_cast<double>(value.y) * value.y +
                static_cast<double>(value.z) * value.z);
}

__device__ GmVec3 ConditionLocalSpeed(
        const CHmsDyna::CHmsStateDyna &body) {
    const auto dot = [](const GmVec3 &a, const GmVec3 &b) {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    };
    return {
            dot(body.linearSpeed, body.rotation.basisX),
            dot(body.linearSpeed, body.rotation.basisY),
            dot(body.linearSpeed, body.rotation.basisZ)};
}

__device__ DeviceConditionValue ConditionAngles(
        const GmQuat &q) {
    const double sinPitch = 2.0 *
            (static_cast<double>(q.w) * q.x -
             static_cast<double>(q.y) * q.z);
    const double sinYaw = 2.0 *
            (static_cast<double>(q.w) * q.y +
             static_cast<double>(q.x) * q.z);
    const double cosYaw = 1.0 - 2.0 *
            (static_cast<double>(q.x) * q.x +
             static_cast<double>(q.y) * q.y);
    const double sinRoll = 2.0 *
            (static_cast<double>(q.w) * q.z +
             static_cast<double>(q.x) * q.y);
    const double cosRoll = 1.0 - 2.0 *
            (static_cast<double>(q.x) * q.x +
             static_cast<double>(q.z) * q.z);
    const double pitch = fabs(sinPitch) >= 1.0
            ? copysign(1.57079632679489661923, sinPitch)
            : forevervalidator::experimental::SearchAsin(sinPitch);
    DeviceConditionValue angles{
            forevervalidator::experimental::SearchAtan2(sinYaw, cosYaw), pitch,
            forevervalidator::experimental::SearchAtan2(sinRoll, cosRoll), true};
    // A turn has two sets of angles. The one whose roll is within 90 degrees
    // is read: past vertical the pitch goes on to 180, and the yaw and the
    // roll stay as they were. (The products are exact, so that every engine
    // takes the same set.) CPU: ForeverTAS, CarAnglesFromRotation.
    if (cosRoll < 0.0) {
        constexpr double halfTurn = 3.14159265358979323846;
        angles.x -= copysign(halfTurn, angles.x);
        angles.y = copysign(halfTurn, sinPitch) - angles.y;
        angles.z -= copysign(halfTurn, angles.z);
    }
    return angles;
}

// A length of the car's shapes on a car `scale` times as large
// (HipRaceClipState::carScale), as the physics multiplies it.
__device__ inline double ForCarScale(double length, float scale) {
    return static_cast<double>(static_cast<float>(length) * scale);
}

// At least as large as the car is along any axis. A script can turn a size
// negative, which mirrors the car.
__device__ inline float FarthestScale(const GmVec3 &scale) {
    return fmaxf(fmaxf(fabsf(scale.x), fabsf(scale.y)), fabsf(scale.z));
}

// What the radii of a shape are multiplied by: a round one stays round.
__device__ inline GmVec3 RadiiScale(const GmVec3 &scale, bool round) {
    if (!round) return {fabsf(scale.x), fabsf(scale.y), fabsf(scale.z)};
    const float largest = fabsf(fmaxf(fmaxf(scale.x, scale.y), scale.z));
    return {largest, largest, largest};
}

__device__ DeviceConditionValue ConditionSource(
        HipSearchConditionValue source,
        const HipCandidatePhysicsState &state,
        std::uint64_t iterationCount,
        double lastImprovementTimeSeconds,
        double lastRestartTimeSeconds,
        double currentTimeSeconds,
        double raceTimeMs) {
    const CHmsDyna::CHmsStateDyna &current = state.body.current;
    const CHmsDyna::CHmsStateDyna &previous = state.body.temporary;
    // From the body, as the previous tick's: the vehicle's frame history
    // held 0 (car.localvel read 0 everywhere).
    const auto vector = [](const GmVec3 &value) {
        return DeviceConditionValue{value.x, value.y, value.z, true};
    };
    switch (source) {
    case HipSearchConditionValue::Position: return vector(current.position);
    case HipSearchConditionValue::PreviousPosition: return vector(previous.position);
    case HipSearchConditionValue::Velocity: return vector(current.linearSpeed);
    case HipSearchConditionValue::PreviousVelocity: return vector(previous.linearSpeed);
    case HipSearchConditionValue::LocalVelocity: return vector(ConditionLocalSpeed(current));
    case HipSearchConditionValue::PreviousLocalVelocity: return vector(ConditionLocalSpeed(previous));
    case HipSearchConditionValue::AngularVelocity: return vector(current.angularSpeed);
    case HipSearchConditionValue::PreviousAngularVelocity: return vector(previous.angularSpeed);
    case HipSearchConditionValue::BodyAngularVelocity:
    case HipSearchConditionValue::PreviousBodyAngularVelocity: {
        const auto &body = source == HipSearchConditionValue::BodyAngularVelocity ? current : previous;
        const auto bodyRate = experimental::ProjectBodyAngularVelocity(body.rotation, body.angularSpeed);
        return {bodyRate.pitch, bodyRate.yaw, bodyRate.roll, true};
    }
    case HipSearchConditionValue::Yaw: return {ConditionAngles(current.rotationQuat).x};
    case HipSearchConditionValue::Pitch: return {ConditionAngles(current.rotationQuat).y};
    case HipSearchConditionValue::Roll: return {ConditionAngles(current.rotationQuat).z};
    case HipSearchConditionValue::PreviousYaw: return {ConditionAngles(previous.rotationQuat).x};
    case HipSearchConditionValue::PreviousPitch: return {ConditionAngles(previous.rotationQuat).y};
    case HipSearchConditionValue::PreviousRoll: return {ConditionAngles(previous.rotationQuat).z};
    case HipSearchConditionValue::Speed: return {ConditionLength(current.linearSpeed)};
    case HipSearchConditionValue::PreviousSpeed: return {ConditionLength(previous.linearSpeed)};
    case HipSearchConditionValue::LocalSpeed: return {ConditionLength(ConditionLocalSpeed(current))};
    case HipSearchConditionValue::PreviousLocalSpeed: return {ConditionLength(ConditionLocalSpeed(previous))};
    case HipSearchConditionValue::FreeWheeling: return {state.vehicle.controls.forcedLowSpeedFriction ? 1.0 : 0.0};
    case HipSearchConditionValue::LateralContact: return {state.vehicle.contacts.lateralSlowDownContactActive ? 1.0 : 0.0};
    case HipSearchConditionValue::Sliding: {
        bool sliding = false;
        for (std::uint32_t i = 0u; i < hip::facts::WheelCount(state.vehicle); ++i) {
            sliding = sliding || (state.vehicle.wheels.values[i].realTime.contactPresent &&
                                  state.vehicle.wheels.values[i].realTime.slipping);
        }
        return {sliding ? 1.0 : 0.0};
    }
    case HipSearchConditionValue::Gear:
        return {state.vehicle.engine.useLowSpeedGateB ? -1.0 :
                static_cast<double>(state.vehicle.engine.gearIndex)};
    case HipSearchConditionValue::Rpm: return {state.vehicle.engine.engineInputMemory};
    case HipSearchConditionValue::TurningRate: return {state.vehicle.radiusSteering.steerAngle};
    case HipSearchConditionValue::TurboType: return {static_cast<double>(state.vehicle.turbo.type)};
    case HipSearchConditionValue::TurboBoostFactor:
        return {state.vehicle.turbo.type == CSceneVehicleCar::ETurboType_Roulette
                ? static_cast<double>(state.vehicle.turbo.type2Phase) + 1.0
                : state.vehicle.turbo.impulseScale};
    case HipSearchConditionValue::Iterations: return {static_cast<double>(iterationCount)};
    case HipSearchConditionValue::LastImprovementTime: return {lastImprovementTimeSeconds};
    case HipSearchConditionValue::LastRestartTime: return {lastRestartTimeSeconds};
    case HipSearchConditionValue::CurrentTime: return {currentTimeSeconds};
    case HipSearchConditionValue::CompletedLaps:
        return {static_cast<double>(state.race.progress.completedLapCount)};
    case HipSearchConditionValue::CheckpointCount:
        // with every pass of the lap line and the finish
        return {static_cast<double>(state.race.progress.checkpointCount) +
                static_cast<double>(state.race.progress.completedLapCount)};
    case HipSearchConditionValue::InputSteer:
        return {static_cast<double>(state.vehicle.controls.steeringControl) * 65536.0};
    case HipSearchConditionValue::InputAccelerate:
        return {static_cast<double>(state.vehicle.controls.lowSpeedGateA)};
    case HipSearchConditionValue::InputBrake:
        return {static_cast<double>(state.vehicle.controls.lowSpeedGateB)};
    case HipSearchConditionValue::RaceTime: return {raceTimeMs / 1000.0};
    case HipSearchConditionValue::MapCheckpoints:
        return {static_cast<double>(state.race.progress.requiredCheckpointCount)};
    case HipSearchConditionValue::MapLaps:
        return {static_cast<double>(state.race.progress.requiredLapCount)};
    case HipSearchConditionValue::Burnout:
        return {state.vehicle.gearedDrive.burnoutPhase != CSceneVehicleCarBurnoutPhase_Inactive ? 1.0 : 0.0};
    case HipSearchConditionValue::BurnoutPhase:
        return {static_cast<double>(state.vehicle.gearedDrive.burnoutPhase)};
    default: break;
    }
    const std::uint32_t raw = static_cast<std::uint32_t>(source);
    const std::uint32_t ground0 = static_cast<std::uint32_t>(HipSearchConditionValue::WheelGroundContact0);
    const std::uint32_t sliding0 = static_cast<std::uint32_t>(HipSearchConditionValue::WheelSliding0);
    const std::uint32_t surface0 = static_cast<std::uint32_t>(HipSearchConditionValue::WheelSurface0);
    std::uint32_t wheel = 0u;
    if (raw >= ground0 && raw < ground0 + 4u) {
        wheel = raw - ground0;
        return {wheel < hip::facts::WheelCount(state.vehicle) &&
                state.vehicle.wheels.values[wheel].realTime.contactPresent ? 1.0 : 0.0};
    }
    if (raw >= sliding0 && raw < sliding0 + 4u) {
        wheel = raw - sliding0;
        const auto &value = state.vehicle.wheels.values[wheel].realTime;
        return {wheel < hip::facts::WheelCount(state.vehicle) &&
                value.contactPresent && value.slipping ? 1.0 : 0.0};
    }
    wheel = raw - surface0;
    if (raw >= surface0 && raw < surface0 + 4u &&
        wheel < hip::facts::WheelCount(state.vehicle)) {
        const auto &value = state.vehicle.wheels.values[wheel].realTime;
        return {value.contactPresent
                ? static_cast<double>(value.contactMaterial)
                : 65535.0};
    }
    return {};
}

// The values the programs read as the previous tick left them
// (HipSearchEvaluatorConfiguration::previousValues: car, wheel and input
// values), from the state before the tick's step.
__device__ void ReadPreviousValues(
        const HipSearchEvaluatorConfiguration &evaluator,
        const HipCandidatePhysicsState &state,
        double *values) {
    for (std::uint32_t index = 0u;
         index < evaluator.previousValueCount &&
         index < HipSearchMaximumPreviousValues; ++index) {
        values[index] = ConditionSource(
                evaluator.previousValues[index], state, 0u, 0.0, 0.0,
                0.0, 0.0).x;
    }
}

// TMUnlimiterMovedLocation
__device__ __noinline__ GmIso4 MovedBlockLocation(
        const tmunlimiter_motion::Keys &motion, const GmIso4 &placed,
        std::uint32_t clockMs) {
    return tmunlimiter_motion::MovedLocation<hip::collision::detail::MotionMath>(
            motion, placed, clockMs);
}

// A trigger of the evaluator's, where it is now.
struct TriggerPlace {
    const double *trigger;            // distanceTriggers'
    const double (*triangles)[9];     // distanceTriangles
    ::forevervalidator::experimental::car_trigger_distance::Placement placed;

    // From a point to the trigger's box.
    __device__ double BoxDistance(double x, double y, double z) const {
        const auto p = placed.AtRest({x, y, z});
        const double dx = fmax(fmax(trigger[3] - p.x, 0.0), p.x - trigger[6]);
        const double dy = fmax(fmax(trigger[4] - p.y, 0.0), p.y - trigger[7]);
        const double dz = fmax(fmax(trigger[5] - p.z, 0.0), p.z - trigger[8]);
        return sqrt(dx * dx + dy * dy + dz * dz);
    }
    __device__ ::forevervalidator::experimental::car_trigger_distance::Vec Corner(
            std::uint32_t triangle, int corner) const {
        const double *at = triangles[triangle] + corner * 3;
        return placed.Moved({at[0], at[1], at[2]});
    }
};

__device__ __noinline__ ::forevervalidator::experimental::car_trigger_distance::Placement TriggerPlacement(
        const HipSearchEvaluatorConfiguration &evaluator,
        const HipSearchTriggerMotion &motion, std::uint32_t blockClockMs) {
    const ::GmIso4 now = tmunlimiter_motion::FromRest(
            motion.rest,
            MovedBlockLocation({evaluator.distanceMotionKeys + motion.firstKey,
                                motion.keyCount, motion.wave},
                               motion.block, blockClockMs));
    const ::GmMat3 &axes = now.rotation;
    return {{axes.basisX.x, axes.basisX.y, axes.basisX.z},
            {axes.basisY.x, axes.basisY.y, axes.basisY.z},
            {axes.basisZ.x, axes.basisZ.y, axes.basisZ.z},
            {now.translation.x, now.translation.y, now.translation.z},
            true};
}

__device__ inline TriggerPlace PlaceTrigger(
        const HipSearchEvaluatorConfiguration &evaluator,
        std::uint32_t trigger, std::uint32_t blockClockMs) {
    TriggerPlace place{evaluator.distanceTriggers[trigger], evaluator.distanceTriangles, {}};
    const std::uint32_t motion = evaluator.distanceTriggerMotions[trigger];
    if (motion != 0u) {
        place.placed = TriggerPlacement(evaluator, evaluator.distanceMotions[motion - 1u], blockClockMs);
    }
    return place;
}

// The collision shapes of a car of the race (HipRaceClipState::car): the
// evaluator's distanceShape* and body* fields, or another car's.
struct ShapesOfCar {
    std::uint32_t count;
    const double (*shapes)[10];
    const std::uint32_t *sources;
    const std::int32_t *wheels;
    const std::uint32_t *round;
    const double *bodyCenter;
    double bodyRadius;
    double radius;
};

__device__ inline ShapesOfCar CarShapes(
        const HipSearchEvaluatorConfiguration &evaluator, std::uint32_t car) {
    if (car == 0u) {
        return {evaluator.distanceShapeCount, evaluator.distanceShapes, evaluator.distanceShapeSources,
                evaluator.distanceShapeWheels, evaluator.distanceShapeRound, evaluator.bodyCenter, evaluator.bodyRadius, evaluator.values[6]};
    }
    const HipSearchOtherCar &other = evaluator.otherCars[car - 1u];
    return {other.shapeCount, other.shapes, other.shapeSources, other.shapeWheels, other.shapeRound,
            other.bodyCenter, other.bodyRadius, other.radius};
}

// (On a processor doubles cost what floats do, and it measures each pair at once. A test there of what a card does: _AS_ON_A_CARD.)
#if defined(__HIPCC__) || defined(__HIPCC__) || defined(FOREVERVALIDATOR_TRIGGERS_AS_ON_A_CARD)
#define FOREVERVALIDATOR_TRIGGERS_ON_A_CARD 1
#else
#define FOREVERVALIDATOR_TRIGGERS_ON_A_CARD 0
#endif
// How far the car's shapes reach from its place, as far as its wheels are now (less than 0: it lacks one). Only for the race's own car in its own size.
__device__ __forceinline__ float ReachWithWheels(const HipSearchEvaluatorConfiguration &evaluator, const HipCandidatePhysicsState &state) {
    float reach = evaluator.distanceBodyReach;
    for (std::uint32_t s = 0u; s < evaluator.distanceShapeCount; ++s) {
        const std::int32_t wheel = evaluator.distanceShapeWheels[s];
        if (wheel < 0) continue;
        if (static_cast<std::uint32_t>(wheel) >= hip::facts::WheelCount(state.vehicle)) return -1.0f;
        const auto &at = state.vehicle.wheels.values[wheel].currentPose.translation;
        reach = fmaxf(reach, sqrtf(at.x * at.x + at.y * at.y + at.z * at.z) + evaluator.distanceRoughShapes[s].longest);
    }
    return reach;
}
// As a float that is no less.
__device__ __forceinline__ float RoughlyAtMost(double matters) {
    const float least = static_cast<float>(matters);
    return least + fabsf(least) * 1.2e-7f + 1.0e-30f;
}
// Whether what is so far away from the car's place is farther from all of the car than `most`.
__device__ __forceinline__ bool IsFarFromCar(float square, float reach, float most) {
    namespace metric = ::forevervalidator::experimental::car_trigger_distance;
    const float within = (most + reach) * metric::kRoughShare + metric::kRoughMetres;
    return within > 0.0f && square > within * within;
}
// Matches the CPU ConditionProgram's current-state collision distance.
// Unlike the ordinary Distance target, this uses neither a coarse far-field
// value nor a route proxy. Moving wheels are the native judge's current poses.
// Of a distance of more than `matters` nobody asks how much more it is: any
// larger number may be the answer. compared: it is compared with that number and
// nothing else, so any number on the same side of it may be the answer as well.
// bounds: only what floats say of it is asked for, and nothing is measured.
struct TriggerBounds {
    float least = 0.0f, most = 0.0f;   // it is from least to most (less than 0: 0), or no less than least, which is as large as what matters
    bool known = false;                // (false: nothing is said)
    float square = 0.0f;               // (from the car's place to the nearest box, squared, where the whole car is farther away than what matters)
};
__device__ __noinline__ double CarTriggerDistanceAtState(
        const HipSearchEvaluatorConfiguration &evaluator,
        const HipCandidatePhysicsState &state, double selector, double matters = DBL_MAX, bool compared = false, TriggerBounds *bounds = nullptr) {
    namespace metric = ::forevervalidator::experimental::car_trigger_distance;
    const auto asVec = [](const GmVec3 &value) -> metric::Vec { return {value.x, value.y, value.z}; };
    const auto asRough = [](const GmVec3 &value) -> metric::RoughVec { return {value.x, value.y, value.z}; };
    const auto &body = state.body.current;
    const metric::Vec position = asVec(body.position);
    const auto &q = body.rotationQuat;
    const metric::Quat rotation{q.x, q.y, q.z, q.w};
    const metric::RoughQuat roughRotation{q.x, q.y, q.z, q.w};
    const GmVec3 carScale = state.raceClips.carScale;
    const ShapesOfCar car = CarShapes(evaluator, state.raceClips.car);
    const auto radiiOf = [&](std::uint32_t s) -> metric::Vec {
        const double *shape = car.shapes[s];
        const GmVec3 scale = RadiiScale(carScale, car.round[s] != 0u);
        return {ForCarScale(shape[7], scale.x), ForCarScale(shape[8], scale.y), ForCarScale(shape[9], scale.z)};
    };
    const auto centerOf = [&](std::uint32_t s) -> metric::Vec {
        const double *shape = car.shapes[s];
        return {ForCarScale(shape[0], carScale.x), ForCarScale(shape[1], carScale.y), ForCarScale(shape[2], carScale.z)};
    };

    const auto selects = [&](const HipSearchRoughTrigger &trigger) {
        // The table tags finish as -1; the script requests it as -2.
        const std::int32_t wanted = static_cast<std::int32_t>(selector);
        return wanted == -2 ? trigger.slot == -1 : wanted == -1 ? trigger.slot >= 0 : trigger.slot == wanted;
    };
    const auto wayFrom = [&](const HipSearchRoughTrigger &rough) -> metric::RoughVec {
        return {body.position.x - rough.place[0], body.position.y - rough.place[1], body.position.z - rough.place[2]};
    };
    const auto roughSquare = [&](const HipSearchRoughTrigger &rough) {
        return metric::RoughBoxSquare({rough.lower[0], rough.lower[1], rough.lower[2]},
                                      {rough.upper[0], rough.upper[1], rough.upper[2]}, wayFrom(rough));
    };
    const bool ownShapes = state.raceClips.car == 0u && carScale.x == 1.0f && carScale.y == 1.0f && carScale.z == 1.0f;
#if FOREVERVALIDATOR_TRIGGERS_ON_A_CARD
    // On most ticks the whole car is farther from the triggers' boxes than what matters, and nothing else is asked.
    if (ownShapes && matters >= 0.0 && matters < static_cast<double>(FLT_MAX)) {
        const float reach = ReachWithWheels(evaluator, state), beyond = RoughlyAtMost(matters);
        float nearestBox = FLT_MAX;
        bool far = reach >= 0.0f, any = false;
        for (std::uint32_t i = 0u; i < evaluator.carTriggerExpressionCount && far; ++i) {
            const HipSearchRoughTrigger &trigger = evaluator.distanceRoughTriggers[i];
            if (!selects(trigger)) continue;
            any = true;
            const float square = trigger.isRough == HipSearchRoughTrigger::RoughAndClosed ? roughSquare(trigger) : 0.0f;
            far = IsFarFromCar(square, reach, beyond);
            nearestBox = fminf(nearestBox, square);
        }
        if (far && any) {
            if (bounds != nullptr) { *bounds = {beyond, FLT_MAX, true, nearestBox}; return 0.0; }
            return matters + 1.0;
        }
    }
#endif

    // The shapes in small numbers, from the car's place.
    constexpr std::uint32_t MostShapes = sizeof(evaluator.distanceShapes) / sizeof(evaluator.distanceShapes[0]);
    metric::RoughShape rough[MostShapes];
    std::uint32_t shapes = 0u;
    bool lacksWheel = false;   // (what comes after it is not measured)
    for (std::uint32_t s = 0u; s < car.count; ++s) {
        metric::RoughVec center, x, y, z;
        const std::int32_t wheel = car.wheels[s];
        const auto own = [&](const float *of) -> metric::RoughVec { return {of[0], of[1], of[2]}; };
        const HipSearchRoughShape &known = evaluator.distanceRoughShapes[s];   // (if ownShapes)
        if (wheel < 0 && ownShapes) {
            center = own(known.center);
            x = own(known.axes[0]);
            y = own(known.axes[1]);
            z = own(known.axes[2]);
        } else if (wheel < 0) {
            const double *shape = car.shapes[s];
            const metric::RoughQuat turn{static_cast<float>(shape[3]), static_cast<float>(shape[4]),
                                         static_cast<float>(shape[5]), static_cast<float>(shape[6])};
            center = metric::Rough(centerOf(s));
            x = metric::Rotate(turn, {1.0f, 0.0f, 0.0f});
            y = metric::Rotate(turn, {0.0f, 1.0f, 0.0f});
            z = metric::Rotate(turn, {0.0f, 0.0f, 1.0f});
        } else if (static_cast<std::uint32_t>(wheel) < hip::facts::WheelCount(state.vehicle)) {
            const auto &local = state.vehicle.wheels.values[wheel].currentPose;
            center = asRough(local.translation);
            x = asRough(local.rotation.basisX);
            y = asRough(local.rotation.basisY);
            z = asRough(local.rotation.basisZ);
        } else {
            lacksWheel = true;
            break;
        }
        rough[s] = metric::MakeRoughShape(metric::Rotate(roughRotation, center), metric::Rotate(roughRotation, x),
                                          metric::Rotate(roughRotation, y), metric::Rotate(roughRotation, z),
                                          ownShapes ? own(known.radii) : metric::Rough(radiiOf(s)));
        ++shapes;
    }

    metric::RoughShapeLanes lanes;
    static_assert(MostShapes <= metric::RoughShapeLanes::Most && MostShapes <= 32u);
    if (metric::kRoughShapeLanes) {
        for (std::uint32_t s = 0u; s < shapes; ++s) lanes.Add(rough[s]);
        lanes.Close();
    }

    // The pairs that may be the nearest: mostly those of the triangles around
    // one corner. Each with what it is at least.
    constexpr std::uint32_t MostPairs = 16u;
    struct Pair {
        float least;
        std::uint32_t trigger, triangle, shape;
    } pairs[MostPairs];
    std::uint32_t pairCount = 0u;
    float most = FLT_MAX;   // the nearest is no farther than this, or than what matters
    double best = DBL_MAX;
    // Whether a triangle has a distance (none has where the car is behind all
    // of them): from then on only what matters is looked for.
    bool measurable = false;
    const auto limit = [&] {
        measurable = true;
        if (lacksWheel || !(matters < static_cast<double>(FLT_MAX))) return;
        most = fminf(most, RoughlyAtMost(matters));
    };
    const auto keepNearPairs = [&] {
        std::uint32_t kept = 0u;
        for (std::uint32_t k = 0u; k < pairCount; ++k) {
            if (!(pairs[k].least > most)) pairs[kept++] = pairs[k];
        }
        pairCount = kept;
    };
    const auto poseOf = [&](std::uint32_t s) -> metric::Pose {
        const metric::Vec radii = radiiOf(s);
        if (car.wheels[s] >= 0) {
            const auto &local = state.vehicle.wheels.values[car.wheels[s]].currentPose;
            return metric::WheelPose(position, rotation, asVec(local.translation),
                                     asVec(local.rotation.basisX), asVec(local.rotation.basisY),
                                     asVec(local.rotation.basisZ), radii);
        }
        const double *shape = car.shapes[s];
        return metric::BodyPose(position, rotation, centerOf(s),
                                {shape[3], shape[4], shape[5], shape[6]}, radii);
    };
    const auto measurePairs = [&] {
        for (std::uint32_t k = 0u; k < pairCount; ++k) {
            const Pair &pair = pairs[k];
            const metric::Pose pose = poseOf(pair.shape);
            const TriggerPlace place = PlaceTrigger(evaluator, pair.trigger, state.raceClips.blockClockMs);
            const double distance = metric::Measure(
                    pose, place.Corner(pair.triangle, 0), place.Corner(pair.triangle, 1), place.Corner(pair.triangle, 2));
            if (distance < best) best = distance;
        }
        pairCount = 0u;
    };
#if FOREVERVALIDATOR_TRIGGERS_ON_A_CARD
    // Of the pairs that floats cannot tell apart, those that twice as long
    // numbers can: far away floats leave dozens, and this mostly one or two.
    const auto refinePairs = [&] {
        if (pairCount < 2u) return;
        const metric::FineQuat fineRotation{metric::FineOf(rotation.x), metric::FineOf(rotation.y),
                                             metric::FineOf(rotation.z), metric::FineOf(rotation.w)};
        metric::Fine atLeast[MostPairs];
        metric::Fine atMost{most, 0.0f};
        for (std::uint32_t s = 0u; s < shapes; ++s) {
            std::uint32_t next = 0u;
            while (next < pairCount && pairs[next].shape != s) ++next;
            if (next == pairCount) continue;
            metric::FineShape fine;
            if (car.wheels[s] >= 0) {
                const auto &local = state.vehicle.wheels.values[car.wheels[s]].currentPose;
                fine = metric::FineWheelShape(fineRotation, asVec(local.translation), asVec(local.rotation.basisX),
                                              asVec(local.rotation.basisY), asVec(local.rotation.basisZ), radiiOf(s));
            } else {
                const double *shape = car.shapes[s];
                fine = metric::FineBodyShape(fineRotation, centerOf(s), {shape[3], shape[4], shape[5], shape[6]}, radiiOf(s));
            }
            for (; next < pairCount; ++next) {
                const Pair &pair = pairs[next];
                if (pair.shape != s) continue;
                const TriggerPlace place = PlaceTrigger(evaluator, pair.trigger, state.raceClips.blockClockMs);
                metric::FineVec corners[3];
                for (int c = 0; c < 3; ++c) corners[c] = metric::FineOf(place.Corner(pair.triangle, c) - position);
                const metric::FineDistance found = metric::MeasureFinely(fine, corners[0], corners[1], corners[2]);
                atLeast[next] = found.isBehind ? metric::Fine{FLT_MAX, 0.0f} : found.metres + metric::Fine{-found.error, 0.0f};
                const metric::Fine highest = found.metres + metric::Fine{found.error, 0.0f};
                if (found.isInFront && highest < atMost) atMost = highest;
            }
        }
        std::uint32_t kept = 0u;
        for (std::uint32_t k = 0u; k < pairCount; ++k) {
            if (!(atMost < atLeast[k])) pairs[kept++] = pairs[k];
        }
        pairCount = kept;
        most = atMost.high;   // (isFar allows for the rounding, and so does what follows)
        if (atMost.low > 0.0f) most += fabsf(most) * 1.2e-7f;
    };
#endif
    // How near a box comes to the car's place, and whether a shape of the car
    // may be as near to what is in it as what is known already.
    float carReach = 0.0f;
    for (std::uint32_t s = 0u; s < shapes; ++s) {
        const float reach = sqrtf(metric::Dot(rough[s].center, rough[s].center)) + rough[s].longest;
        if (reach > carReach) carReach = reach;
    }
    const auto isFar = [&](float square, float reach) { return IsFarFromCar(square, reach, most); };
    const auto triggerSquare = [&](std::uint32_t i) {
        const HipSearchRoughTrigger &rough = evaluator.distanceRoughTriggers[i];
        if (rough.isRough != 0u) return roughSquare(rough);
        const TriggerPlace place = PlaceTrigger(evaluator, i, state.raceClips.blockClockMs);
        const metric::Vec at = place.placed.AtRest(position);
        const double *const box = place.trigger;
        return metric::RoughBoxSquare(metric::Rough(metric::Vec{box[3], box[4], box[5]} - at),
                                      metric::Rough(metric::Vec{box[6], box[7], box[8]} - at), {0.0f, 0.0f, 0.0f});
    };
    // The nearest first: then the others are mostly too far away already by
    // their boxes, the triggers and then the triangles.
#if !FOREVERVALIDATOR_TRIGGERS_ON_A_CARD
    // On the processor doubles cost as much as floats: each pair at once, and
    // the car's shapes and the triangles' boxes only once.
    metric::Pose poses[MostShapes];
    std::uint32_t posed = 0u;
    constexpr std::uint32_t MostBoxes = 64u;
    metric::RoughBox boxes[MostBoxes];
#endif
    std::uint32_t nearest = UINT32_MAX;
    float nearestSquare = FLT_MAX;
    for (std::uint32_t i = 0u; i < evaluator.carTriggerExpressionCount; ++i) {
        if (!selects(evaluator.distanceRoughTriggers[i])) continue;
        const float square = triggerSquare(i);
        if (nearest == UINT32_MAX || square < nearestSquare) {
            nearest = i;
            nearestSquare = square;
        }
        if (lacksWheel) break;
    }
    if (nearest == UINT32_MAX) return DBL_MAX;
    // Whether a pair says for sure that the distance is less than the number it is compared with: then how much less matters to nobody.
    float surely = 0.0f;
    const auto isLess = [&](const metric::RoughDistance &found) {
        if (!compared || !found.isInFront || lacksWheel) return false;
        surely = found.metres + found.error;
        surely += fabsf(surely) * 1.2e-7f + 1.0e-30f;
        return static_cast<double>(surely) < matters && matters > 0.0;
    };
    float upper = FLT_MAX;   // (of the pairs that have a distance for sure)
    std::uint32_t firstTurn = 0u;
#if FOREVERVALIDATOR_TRIGGERS_ON_A_CARD
    // Of a few triangles (a box has twelve) each at once in doubles: the cars
    // of a warp then all do the same, which looking for the likely pairs costs
    // more than it saves. (Not where it is compared: floats mostly tell.)
    constexpr double FewTriangles = 16.0;
    if (bounds == nullptr && !compared && evaluator.distanceTriggers[nearest][2] <= FewTriangles) {
        const TriggerPlace place = PlaceTrigger(evaluator, nearest, state.raceClips.blockClockMs);
        const auto first = static_cast<std::uint32_t>(place.trigger[1]);
        const auto count = static_cast<std::uint32_t>(place.trigger[2]);
        for (std::uint32_t s = 0u; s < shapes; ++s) {
            const metric::Pose pose = poseOf(s);
            const double radius = fmax(fmax(pose.radii.x, pose.radii.y), pose.radii.z);
            const double atLeast = place.BoxDistance(pose.center.x, pose.center.y, pose.center.z) - radius;
            if (atLeast >= best || (best < DBL_MAX && !lacksWheel && (matters < 0.0 || atLeast > matters))) continue;
            for (std::uint32_t t = first; t < first + count; ++t) {
                const double distance = metric::Measure(pose, place.Corner(t, 0), place.Corner(t, 1), place.Corner(t, 2));
                if (distance < best) best = distance;
            }
            if (best <= 0.0) return 0.0;
        }
        if (best < static_cast<double>(most)) most = static_cast<float>(best);
        if (lacksWheel) return DBL_MAX;
        if (best < DBL_MAX) limit();
        firstTurn = 1u;
    }
#endif
    for (std::uint32_t turn = firstTurn; turn <= evaluator.carTriggerExpressionCount; ++turn) {
        const std::uint32_t i = turn == 0u ? nearest : turn - 1u;
        if (turn != 0u && (i == nearest || !selects(evaluator.distanceRoughTriggers[i]) || isFar(triggerSquare(i), carReach))) continue;
        const TriggerPlace place = PlaceTrigger(evaluator, i, state.raceClips.blockClockMs);
        const auto first = static_cast<std::uint32_t>(place.trigger[1]);
        const auto count = static_cast<std::uint32_t>(place.trigger[2]);
        if (count == 0u) continue;
        const HipSearchRoughTrigger &roughTrigger = evaluator.distanceRoughTriggers[i];
        const metric::RoughVec way = wayFrom(roughTrigger);
        const auto cornerOf = [&](std::uint32_t t, int corner) -> metric::RoughVec {
            if (roughTrigger.isRough == 0u) return metric::Rough(place.Corner(t, corner) - position);
            const float *const at = evaluator.distanceRoughTriangles[t] + corner * 3;
            return metric::RoughVec{at[0], at[1], at[2]} - way;
        };
        std::uint32_t nearestTriangle = 0u;
        float nearestTriangleSquare = FLT_MAX;
        for (std::uint32_t look = 0u; look <= 2u * count; ++look) {
            const bool looksOnly = look < count;
            const std::uint32_t t = looksOnly ? look : look == count ? nearestTriangle : look - count - 1u;
            if (look > count && t == nearestTriangle) continue;
#if !FOREVERVALIDATOR_TRIGGERS_ON_A_CARD
            metric::RoughBox made;
            metric::RoughBox &box = t < MostBoxes ? boxes[t] : made;
            if (looksOnly || t >= MostBoxes) {
                if (roughTrigger.isRough != 0u) {
                    box = metric::BoxOfTriangle(evaluator.distanceRoughTriangles[first + t], way);
                } else {
                    const metric::RoughVec a = cornerOf(first + t, 0), b = cornerOf(first + t, 1), c = cornerOf(first + t, 2);
                    box = {metric::Lowest(metric::Lowest(a, b), c), metric::Highest(metric::Highest(a, b), c)};
                }
            }
            const metric::RoughVec low = box.low, high = box.high;
#else
            const metric::RoughVec a = cornerOf(first + t, 0);
            const metric::RoughVec b = cornerOf(first + t, 1);
            const metric::RoughVec c = cornerOf(first + t, 2);
            const metric::RoughVec low = metric::Lowest(metric::Lowest(a, b), c), high = metric::Highest(metric::Highest(a, b), c);
#endif
            const float square = metric::RoughBoxSquare(low, high, {0.0f, 0.0f, 0.0f});
            if (looksOnly) {
                if (square < nearestTriangleSquare) {
                    nearestTriangle = t;
                    nearestTriangleSquare = square;
                }
                continue;
            }
            if (isFar(square, carReach)) continue;
            const std::uint32_t near = lanes.Near(low, high, most);
            if (metric::kRoughShapeLanes && near == 0u) continue;
            for (std::uint32_t s = 0u; s < shapes; ++s) {
                if (metric::kRoughShapeLanes && (near >> s & 1u) == 0u) continue;
                if (isFar(metric::RoughBoxSquare(low, high, rough[s].center), rough[s].longest)) continue;
#if !FOREVERVALIDATOR_TRIGGERS_ON_A_CARD
                if ((posed >> s & 1u) == 0u) {
                    poses[s] = poseOf(s);
                    posed |= 1u << s;
                }
                const double distance = metric::Measure(poses[s], place.Corner(first + t, 0), place.Corner(first + t, 1), place.Corner(first + t, 2));
                if (distance < best) best = distance;
                if (best < static_cast<double>(most)) most = static_cast<float>(best);   // (isFar allows for the rounding)
                if (!measurable && distance < DBL_MAX) limit();
                if (measurable && matters < 0.0 && !lacksWheel) return 0.0;
                continue;
#else
                const metric::RoughDistance found = metric::MeasureRoughly(rough[s], a, b, c);
                const float least = found.metres - found.error;
                if (found.isBehind || least > most) continue;
                if (isLess(found)) return surely > 0.0f ? static_cast<double>(surely) : 0.0;
                if (found.isInFront && found.metres + found.error < upper) upper = found.metres + found.error;
                if (found.isInFront && found.metres + found.error < most) most = found.metres + found.error;
                if (!measurable && found.isInFront) {
                    limit();
                    if (matters < 0.0 && !lacksWheel) return 0.0;
                    if (least > most) continue;
                }
                if (pairCount == MostPairs) keepNearPairs();
                if (pairCount == MostPairs) {
                    if (bounds != nullptr) return 0.0;   // (too many for floats)
                    refinePairs();
                    if (pairCount > MostPairs / 2u) measurePairs();
                }
                pairs[pairCount++] = {least, i, first + t, s};
#endif
            }
        }
        if (lacksWheel) break;
    }
    keepNearPairs();
#if FOREVERVALIDATOR_TRIGGERS_ON_A_CARD
    if (bounds != nullptr) {
        float least = most;
        for (std::uint32_t k = 0u; k < pairCount; ++k) if (pairs[k].least < least) least = pairs[k].least;
        // (sums of floats: a rounding or two)
        const float highest = upper + fabsf(upper) * 1.2e-7f;
        *bounds = {least > 0.0f ? least * (1.0f - 1.2e-7f) : 0.0f, highest > 0.0f ? highest : 0.0f, measurable && !lacksWheel};
        return 0.0;
    }
    refinePairs();
#endif
    measurePairs();
    // The public expression measures clearance: touching and penetration both
    // mean zero, not a negative depth.
    if (best <= 0.0) return 0.0;
    if (lacksWheel) return DBL_MAX;
    return best == DBL_MAX && measurable && matters < static_cast<double>(FLT_MAX) ? matters + 1.0 : best;
}

struct DeviceExpressionResult {
    double value = 0.0;
    bool valid = false;
};

__device__ bool ReadsLatestTicks(HipSearchConditionOpcode opcode) {
    return opcode >= HipSearchConditionOpcode::TicksAtLeast && opcode <= HipSearchConditionOpcode::FirstTick;
}

// TriggerEntryTime, TriggerEntrySpeed and TriggerDistance (`point`'s): where
// `use` finds the zone's numbers was checked when the program was bound.
__device__ __noinline__ double TriggerZoneValue(
        const HipSearchConditionInstruction *use,
        const HipCandidatePhysicsState &state,
        double raceTimeMs,
        const DeviceConditionValue &point) {
    namespace zones = ::forevervalidator::experimental::trigger_zone;
    const HipSearchConditionInstruction *const zone = zones::Zone(use);
    if (use->opcode == HipSearchConditionOpcode::TriggerDistance)
        return zones::Distance(zone, {point.x, point.y, point.z});
    const auto asPoint = [](const GmVec3 &value) -> zones::Point { return {value.x, value.y, value.z}; };
    const CHmsDyna::CHmsStateDyna &before = state.body.temporary;
    const CHmsDyna::CHmsStateDyna &now = state.body.current;
    double fraction = 0.0;
    if (!zones::Enters(zone, asPoint(before.position), asPoint(now.position), &fraction)) return 0.0;
    return use->opcode == HipSearchConditionOpcode::TriggerEntryTime
            ? zones::EntrySeconds(raceTimeMs, fraction)
            : zones::EntrySpeed(asPoint(before.linearSpeed), asPoint(now.linearSpeed), fraction);
}

// What a read of the latest ticks answers on the tick recorded last. Its bounds
// and slot were checked when the program was bound. On its own, so programs
// without such a read keep the registers it needs.
__device__ __noinline__ DeviceExpressionResult ReadLatestTicks(
        const HipSearchConditionInstruction &instruction, const experimental::TemporalHistory &history) {
    const auto slot = static_cast<std::uint32_t>(instruction.value);
    const auto width = static_cast<std::uint32_t>(instruction.x);
    if (instruction.opcode == HipSearchConditionOpcode::TicksAtLeast) {
        const auto answer = history.ticks.AtLeast(slot, width, static_cast<std::uint32_t>(instruction.y));
        return {answer.holds ? 1.0 : 0.0, answer.known};
    }
    if (instruction.opcode == HipSearchConditionOpcode::FirstTick)
        return {history.ticks.First(slot) ? 1.0 : 0.0, true};
    const auto answer = instruction.opcode == HipSearchConditionOpcode::TickAgo ? history.scalars.Ago(slot, width)
                      : instruction.opcode == HipSearchConditionOpcode::SumTicks ? history.scalars.Sum(slot, width)
                                                                                  : history.scalars.Maximum(slot, width);
    return {answer.value, answer.known};
}

__device__ __noinline__ DeviceExpressionResult EvaluateExpression(
        const HipSearchConditionInstruction *instructions,
        std::uint32_t instructionCount,
        const HipCandidatePhysicsState &state,
        std::uint64_t iterationCount,
        double lastImprovementTimeSeconds,
        double lastRestartTimeSeconds,
        double currentTimeSeconds,
        double raceTimeMs,
        const double *previous,
        const HipSearchEvaluatorConfiguration *geometry,
        std::int64_t stuntPoints = -1,
        const experimental::TemporalHistory *history = nullptr,
        double known = DBL_MAX) {   // of a distance alone: a larger one than this changes nothing
    if (instructionCount == 0u) {
        return {1.0, true};
    }
    DeviceConditionStack stack;
    std::uint32_t size = 0u;
    for (std::uint32_t index = 0u; index < instructionCount; ++index) {
        const HipSearchConditionInstruction instruction = instructions[index];
        if (instruction.opcode >= HipSearchConditionOpcode::TriggerEntryTime) {
            const bool distance = instruction.opcode == HipSearchConditionOpcode::TriggerDistance;
            if (distance ? size == 0u || !stack[size - 1u].vector : size >= 32u) return {};
            if (!distance) stack[size++] = {};
            stack[size - 1u] = {TriggerZoneValue(instructions + index, state, raceTimeMs, stack[size - 1u])};
            index += static_cast<std::uint32_t>(instruction.z);
            continue;
        }
        if (instruction.opcode == HipSearchConditionOpcode::Constant) {
            if (size >= 32u) return {};
            stack[size++] = {instruction.x};
            continue;
        }
        if (instruction.opcode == HipSearchConditionOpcode::ConstantVector) {
            if (size >= 32u) return {};
            stack[size++] = {instruction.x, instruction.y, instruction.z, true};
            continue;
        }
        if (instruction.opcode == HipSearchConditionOpcode::CarTriggerDistance) {
            if (size >= 32u || geometry == nullptr) return {};
            // (compared with a number right away: how much more it is than that matters to nobody)
            double matters = known;
            bool compared = false;
            if (index + 2u < instructionCount && instructions[index + 1u].opcode == HipSearchConditionOpcode::Constant &&
                (instructions[index + 2u].opcode == HipSearchConditionOpcode::Less || instructions[index + 2u].opcode == HipSearchConditionOpcode::LessOrEqual ||
                 instructions[index + 2u].opcode == HipSearchConditionOpcode::Greater || instructions[index + 2u].opcode == HipSearchConditionOpcode::GreaterOrEqual)) {
                matters = instructions[index + 1u].x;
                compared = true;
            }
            const double distance = CarTriggerDistanceAtState(*geometry, state, instruction.x, matters, compared);
            if (distance == DBL_MAX || !isfinite(distance)) return {};
            stack[size++] = {distance};
            continue;
        }
        if (instruction.opcode == HipSearchConditionOpcode::StuntPoints) {
            // Abort the expression on missing data, before any arithmetic,
            // negation or comparison can turn it into a valid tick.
            if (size >= 32u || stuntPoints < 0) return {};
            stack[size++] = {static_cast<double>(stuntPoints)};
            continue;
        }
        if (instruction.opcode == HipSearchConditionOpcode::Previous) {
            // (read before the tick's step, at its place in x)
            const std::uint32_t place = static_cast<std::uint32_t>(instruction.x);
            if (size >= 32u || previous == nullptr ||
                place >= HipSearchMaximumPreviousValues) return {};
            stack[size++] = {previous[place]};
            continue;
        }
        if (instruction.opcode == HipSearchConditionOpcode::Scalar ||
            instruction.opcode == HipSearchConditionOpcode::Vector) {
            if (size >= 32u) return {};
            DeviceConditionValue value = ConditionSource(
                    instruction.value, state, iterationCount,
                    lastImprovementTimeSeconds,
                    lastRestartTimeSeconds, currentTimeSeconds, raceTimeMs);
            if (instruction.opcode == HipSearchConditionOpcode::Scalar &&
                value.vector) {
                const int component = static_cast<int>(instruction.x);
                value = {component == 1 ? value.x
                         : component == 2 ? value.y
                         : component == 3 ? value.z : 0.0};
            }
            if ((instruction.opcode == HipSearchConditionOpcode::Scalar &&
                 value.vector) ||
                (instruction.opcode == HipSearchConditionOpcode::Vector &&
                 !value.vector)) return {};
            stack[size++] = value;
            continue;
        }
        if (instruction.opcode == HipSearchConditionOpcode::KilometersPerHour ||
            instruction.opcode == HipSearchConditionOpcode::Degrees) {
            if (size == 0u || stack[size - 1u].vector) return {};
            stack[size - 1u].x *= instruction.opcode ==
                    HipSearchConditionOpcode::KilometersPerHour
                    ? 3.6 : 57.2957795130823208768;
            continue;
        }
        if (instruction.opcode == HipSearchConditionOpcode::WheelShapeDistance) {
            // (the wheel's radii in x, y, z, put there by the search: none
            // for a wheel without a shape)
            const std::uint32_t wheel = static_cast<std::uint32_t>(instruction.value) -
                    static_cast<std::uint32_t>(HipSearchConditionValue::WheelShape0);
            if (size == 0u || !stack[size - 1u].vector || wheel >= hip::facts::WheelCount(state.vehicle) ||
                !(instruction.x > 0.0)) return {};
            const GmMat3 &rotation = state.body.current.rotation;
            const GmVec3 &position = state.body.current.position;
            const GmMat3 &turn = state.vehicle.wheels.values[wheel].currentPose.rotation;
            const GmVec3 &shift = state.vehicle.wheels.values[wheel].currentPose.translation;
            const float body[12] = {rotation.basisX.x, rotation.basisX.y, rotation.basisX.z,
                                    rotation.basisY.x, rotation.basisY.y, rotation.basisY.z,
                                    rotation.basisZ.x, rotation.basisZ.y, rotation.basisZ.z,
                                    position.x, position.y, position.z};
            const float onBody[12] = {turn.basisX.x, turn.basisX.y, turn.basisX.z,
                                      turn.basisY.x, turn.basisY.y, turn.basisY.z,
                                      turn.basisZ.x, turn.basisZ.y, turn.basisZ.z,
                                      shift.x, shift.y, shift.z};
            const DeviceConditionValue point = stack[size - 1u];
            const std::uint32_t car = state.raceClips.car;
            const float *const other =
                    car == 0u || geometry == nullptr ? nullptr : geometry->otherCars[car - 1u].wheelRadii[wheel];
            const bool round = geometry != nullptr &&
                               (car == 0u ? geometry->wheelRound : geometry->otherCars[car - 1u].wheelRound)[wheel] != 0u;
            const GmVec3 scale = RadiiScale(state.raceClips.carScale, round);
            stack[size - 1u] = {forevervalidator::experimental::WheelShapeDistance(
                    body, onBody,
                    ForCarScale(other == nullptr ? instruction.x : other[0], scale.x),
                    ForCarScale(other == nullptr ? instruction.y : other[1], scale.y),
                    ForCarScale(other == nullptr ? instruction.z : other[2], scale.z),
                    point.x, point.y, point.z)};
            continue;
        }
        if (instruction.opcode == HipSearchConditionOpcode::Absolute ||
            instruction.opcode == HipSearchConditionOpcode::SquareRoot ||
            instruction.opcode == HipSearchConditionOpcode::Round) {
            if (size == 0u || stack[size - 1u].vector) return {};
            double &x = stack[size - 1u].x;
            x = instruction.opcode == HipSearchConditionOpcode::Absolute ? fabs(x)
                : instruction.opcode == HipSearchConditionOpcode::SquareRoot ? sqrt(x)
                                                                               : round(x);
            continue;
        }
        if (ReadsLatestTicks(instruction.opcode)) {
            if (history == nullptr || size >= 32u) return {};
            const DeviceExpressionResult answer = ReadLatestTicks(instructions[index], *history);   // (not the copy: it stays in registers)
            if (!answer.valid) return {};
            stack[size++] = {answer.value};
            index += static_cast<std::uint32_t>(instruction.z);   // (its body was judged when the tick was recorded)
            continue;
        }
        if (size < 2u) return {};
        const DeviceConditionValue right = stack[--size];
        DeviceConditionValue &left = stack[size - 1u];
        switch (instruction.opcode) {
        case HipSearchConditionOpcode::Distance:
            if (!left.vector || !right.vector) return {};
            left = {sqrt((left.x-right.x)*(left.x-right.x) +
                         (left.y-right.y)*(left.y-right.y) +
                         (left.z-right.z)*(left.z-right.z))};
            break;
        case HipSearchConditionOpcode::Add: left.x += right.x; break;
        case HipSearchConditionOpcode::Subtract: left.x -= right.x; break;
        case HipSearchConditionOpcode::Multiply: left.x *= right.x; break;
        case HipSearchConditionOpcode::Divide: left.x = right.x == 0.0 ? 0.0 : left.x / right.x; break;
        case HipSearchConditionOpcode::Greater: left = {left.x > right.x ? 1.0 : 0.0}; break;
        case HipSearchConditionOpcode::Less: left = {left.x < right.x ? 1.0 : 0.0}; break;
        case HipSearchConditionOpcode::GreaterOrEqual: left = {left.x >= right.x ? 1.0 : 0.0}; break;
        case HipSearchConditionOpcode::LessOrEqual: left = {left.x <= right.x ? 1.0 : 0.0}; break;
        case HipSearchConditionOpcode::Equal: left = {left.x == right.x ? 1.0 : 0.0}; break;
        case HipSearchConditionOpcode::NotEqual: left = {left.x != right.x ? 1.0 : 0.0}; break;
        case HipSearchConditionOpcode::LogicalAnd: left = {left.x != 0.0 && right.x != 0.0 ? 1.0 : 0.0}; break;
        case HipSearchConditionOpcode::LogicalOr: left = {left.x != 0.0 || right.x != 0.0 ? 1.0 : 0.0}; break;
        case HipSearchConditionOpcode::Minimum: left = {right.x < left.x ? right.x : left.x}; break;
        case HipSearchConditionOpcode::Maximum: left = {right.x > left.x ? right.x : left.x}; break;
        default: return {};
        }
    }
    // (a square root of a negative: no value, as on the CPU)
    if (size != 1u || stack[0].vector || !isfinite(stack[0].x)) return {};
    return {stack[0].x, true};
}

// The tick's answers and values of a program's reads of the latest ticks: the
// `count` reads at `places`, a read inside another one before it, so that the
// outer one's body finds the inner one's answer of this tick.
__device__ void RecordLatestTicks(
        const HipSearchConditionInstruction *instructions, const std::uint32_t *places, std::uint32_t count,
        const HipCandidatePhysicsState &state, double publicTime, const double *previous,
        const HipSearchEvaluatorConfiguration &evaluator, std::int64_t stuntPoints,
        experimental::TemporalHistory &history) {
    for (std::uint32_t i = 0u; i < count; ++i) {
        const auto &instruction = instructions[places[i]];
        const auto slot = static_cast<std::uint32_t>(instruction.value);
        const auto sample = EvaluateExpression(&instruction + 1, static_cast<std::uint32_t>(instruction.z), state,
                0u, 0.0, 0.0, 0.0, publicTime, previous, &evaluator, stuntPoints, &history);
        if (instruction.opcode == HipSearchConditionOpcode::TicksAtLeast) {
            history.ticks.Record(slot, sample.valid, sample.valid && sample.value != 0.0);
        } else if (instruction.opcode == HipSearchConditionOpcode::FirstTick) {
            history.ticks.RecordFirst(slot, sample.valid && sample.value != 0.0);
        } else {
            history.scalars.Record(slot, sample.valid, sample.value);
        }
    }
}

// One observed tick into a candidate's history, before its programs are
// judged. The Custom target's reads start with its time window. Only for
// searches with such reads: on its own, so the others' tick loop has no more
// than a call it never takes.
__device__ __noinline__ void AdvanceTemporalHistory(
        const HipSearchEvaluatorConfiguration &evaluator,
        const HipSearchConditionInstruction *condition, const HipCandidatePhysicsState &state,
        std::int64_t publicTime, std::uint32_t tickDurationMs, bool observeTarget,
        const double *previous, std::int64_t stuntPoints, experimental::TemporalHistory &history) {
    history.Begin(publicTime, tickDurationMs, evaluator.temporalPredicateCount, evaluator.temporalScalarCount);
    RecordLatestTicks(condition, evaluator.temporalReads, evaluator.temporalConditionReads, state,
                      static_cast<double>(publicTime), previous, evaluator, stuntPoints, history);
    if (observeTarget)
        RecordLatestTicks(evaluator.scriptedInstructions, evaluator.temporalReads + evaluator.temporalConditionReads,
                          evaluator.temporalScriptedReads, state, static_cast<double>(publicTime), previous, evaluator,
                          stuntPoints, history);
}

// The car's speed against a number, which most conditions are, where floats can
// tell: a card does doubles at a 64th of their rate. False: they cannot, or it
// is something else. (The square in floats is off by less than 2e-7 of it, as
// that of the number is.)
__device__ __forceinline__ bool SpeedComparison(
        const HipSearchConditionInstruction *instructions, std::uint32_t count,
        const HipCandidatePhysicsState &state, bool *holds) {
    if (count != 3u) return false;
    const auto value = instructions[0].opcode, number = instructions[1].opcode, comparison = instructions[2].opcode;
    const auto source = instructions[0].value;
    const float than = static_cast<float>(instructions[1].x);
    const bool greater = comparison == HipSearchConditionOpcode::Greater || comparison == HipSearchConditionOpcode::GreaterOrEqual;
    if (value != HipSearchConditionOpcode::Scalar || number != HipSearchConditionOpcode::Constant ||
        (!greater && comparison != HipSearchConditionOpcode::Less && comparison != HipSearchConditionOpcode::LessOrEqual) ||
        (source != HipSearchConditionValue::Speed && source != HipSearchConditionValue::LocalSpeed)) return false;
    const GmVec3 speed = source == HipSearchConditionValue::Speed ? state.body.current.linearSpeed : ConditionLocalSpeed(state.body.current);
    const float square = speed.x * speed.x + speed.y * speed.y + speed.z * speed.z, limit = than * than;
    if (!(than >= 0.0f && square > 1.0e-30f && square < 1.0e30f && limit < 1.0e30f)) return false;
    const bool more = square * (1.0f - 1.0e-6f) > limit * (1.0f + 1.0e-6f), less = square * (1.0f + 1.0e-6f) < limit * (1.0f - 1.0e-6f);
    *holds = greater ? more : less;
    return more || less;
}

// The car's distance to triggers against a number: without the stack of a program. False: it is something else.
__device__ __forceinline__ bool TriggerComparison(
        const HipSearchConditionInstruction *instructions, std::uint32_t count, const HipCandidatePhysicsState &state,
        const HipSearchEvaluatorConfiguration *geometry, bool *holds) {
    if (count != 3u || geometry == nullptr || instructions[0].opcode != HipSearchConditionOpcode::CarTriggerDistance ||
        instructions[1].opcode != HipSearchConditionOpcode::Constant) return false;
    const auto comparison = instructions[2].opcode;
    const bool less = comparison == HipSearchConditionOpcode::Less, atMost = comparison == HipSearchConditionOpcode::LessOrEqual,
               more = comparison == HipSearchConditionOpcode::Greater, atLeast = comparison == HipSearchConditionOpcode::GreaterOrEqual;
    if (!less && !atMost && !more && !atLeast) return false;
    const double than = instructions[1].x, distance = CarTriggerDistanceAtState(*geometry, state, instructions[0].x, than, true);
    *holds = distance != DBL_MAX && isfinite(distance) && (less ? distance < than : atMost ? distance <= than : more ? distance > than : distance >= than);
    return true;
}

__device__ bool EvaluateCondition(
        const HipSearchConditionInstruction *instructions,
        std::uint32_t instructionCount,
        const HipCandidatePhysicsState &state,
        std::uint64_t iterationCount,
        double lastImprovementTimeSeconds,
        double lastRestartTimeSeconds,
        double currentTimeSeconds,
        double raceTimeMs,
        const double *previous,
        const HipSearchEvaluatorConfiguration *geometry,
        std::int64_t stuntPoints = -1,
        const experimental::TemporalHistory *history = nullptr) {
#if FOREVERVALIDATOR_TRIGGERS_ON_A_CARD
    bool holds = false;
    if (SpeedComparison(instructions, instructionCount, state, &holds) || TriggerComparison(instructions, instructionCount, state, geometry, &holds)) return holds;
#endif
    const DeviceExpressionResult result = EvaluateExpression(
            instructions, instructionCount, state, iterationCount,
            lastImprovementTimeSeconds, lastRestartTimeSeconds,
            currentTimeSeconds, raceTimeMs, previous, geometry, stuntPoints, history);
    return result.valid && result.value != 0.0;
}

// The conditions' windowed rules on a tick at race time publicTime (always:
// must hold on each tick of its window; once: on one of them, `met` keeping
// which). False once the run can't meet them: an `always` rule fails, or a
// `once` rule's window ends unmet.
__device__ bool ConditionWindowsTick(
        const HipSearchEvaluatorConfiguration &evaluator,
        const HipSearchConditionInstruction *condition,
        const HipCandidatePhysicsState &state,
        std::uint64_t iterationCount,
        double lastImprovementTimeSeconds,
        double lastRestartTimeSeconds,
        double currentTimeSeconds,
        std::int64_t publicTime,
        std::uint32_t *met,
        const double *previous,
        std::int64_t stuntPoints = -1,
        const experimental::TemporalHistory *history = nullptr) {
    for (std::uint32_t index = 0u; index < evaluator.conditionWindowCount; ++index) {
        const HipSearchConditionWindow &window = evaluator.conditionWindows[index];
        const std::uint32_t bit = 1u << index;
        if (window.once != 0u && (*met & bit) != 0u) continue;
        if (publicTime >= window.fromMs && publicTime <= window.toMs) {
            const bool holds = EvaluateCondition(
                    condition + window.first, window.count, state, iterationCount,
                    lastImprovementTimeSeconds, lastRestartTimeSeconds, currentTimeSeconds,
                    static_cast<double>(publicTime), previous, &evaluator, stuntPoints, history);
            if (window.once != 0u) {
                if (holds) *met |= bit;
            } else if (!holds) {
                return false;
            }
        } else if (window.once != 0u && publicTime > window.toMs) {
            return false;
        }
    }
    return true;
}

// Whether a rule after the tick at publicTime may still end the run or is not
// met yet: if none does, the rest of the run changes nothing.
__device__ bool ConditionWindowsOpen(
        const HipSearchEvaluatorConfiguration &evaluator,
        std::uint32_t met, std::int64_t publicTime) {
    for (std::uint32_t index = 0u; index < evaluator.conditionWindowCount; ++index) {
        const HipSearchConditionWindow &window = evaluator.conditionWindows[index];
        if (window.toMs > publicTime && (window.once == 0u || (met & (1u << index)) == 0u)) return true;
    }
    return false;
}

// At a run's end: every `once` rule met.
__device__ bool ConditionWindowsMet(
        const HipSearchEvaluatorConfiguration &evaluator,
        std::uint32_t met) {
    for (std::uint32_t index = 0u; index < evaluator.conditionWindowCount; ++index) {
        if (evaluator.conditionWindows[index].once != 0u && (met & (1u << index)) == 0u) return false;
    }
    return true;
}

__device__ __forceinline__ double ScriptedScore(const HipSearchScriptedObjective &objective, double value) {
    return objective.kind == 0u ? -value
            : objective.kind == 1u ? value
            : -fabs(value - objective.target);
}

// The lines beyond the sample's own (scripted_lines.h): all their values at
// this tick first, then each one's best.
__device__ __noinline__ bool ReadMoreScriptedLines(
        const HipSearchEvaluatorConfiguration &evaluator,
        const HipCandidatePhysicsState &state,
        std::uint64_t iterationCount,
        double lastImprovementTimeSeconds,
        double lastRestartTimeSeconds,
        double currentTimeSeconds,
        double currentTimeMs,
        const double *previous,
        std::int64_t stuntPoints,
        const experimental::TemporalHistory *history,
        std::uint64_t *rows) {
    for (std::uint32_t line = scripted_lines::Kept; line < evaluator.scriptedObjectiveCount; ++line, rows += scripted_lines::RowWords) {
        const HipSearchScriptedObjective objective = scripted_lines::Line<HipSearchScriptedObjective>(evaluator, line);
        const DeviceExpressionResult expression = EvaluateExpression(
                evaluator.scriptedInstructions + objective.firstInstruction, objective.instructionCount, state, iterationCount,
                lastImprovementTimeSeconds, lastRestartTimeSeconds, currentTimeSeconds, currentTimeMs,
                previous, &evaluator, stuntPoints, history);
        if (!expression.valid || !isfinite(expression.value) || !isfinite(ScriptedScore(objective, expression.value))) return false;
        scripted_lines::Put(rows + 2u, expression.value);
    }
    return true;
}
__device__ __noinline__ void KeepMoreScriptedLines(
        const HipSearchEvaluatorConfiguration &evaluator, bool first, std::uint64_t *rows) {
    for (std::uint32_t line = scripted_lines::Kept; line < evaluator.scriptedObjectiveCount; ++line, rows += scripted_lines::RowWords) {
        const double value = scripted_lines::Number(rows + 2u);
        const double score = ScriptedScore(scripted_lines::Line<HipSearchScriptedObjective>(evaluator, line), value);
        if (first || score > scripted_lines::Number(rows)) {
            scripted_lines::Put(rows, score);
            scripted_lines::Put(rows + 1u, value);
        }
    }
}

__device__ bool UpdateScriptedSample(
        const HipSearchEvaluatorConfiguration &evaluator,
        const HipCandidatePhysicsState &state,
        std::uint64_t iterationCount,
        double lastImprovementTimeSeconds,
        double lastRestartTimeSeconds,
        double currentTimeSeconds,
        double currentTimeMs,
        DeviceSample *sample,
        const double *previous,
        std::int64_t stuntPoints = -1,
        const experimental::TemporalHistory *history = nullptr) {
    double values[16];
    double scores[16];
    const std::uint32_t kept = scripted_lines::InSample(evaluator.scriptedObjectiveCount);
    for (std::uint32_t i = 0u;
         i < kept; ++i) {
        const HipSearchScriptedObjective objective =
                evaluator.scriptedObjectives[i];
        const DeviceExpressionResult expression = EvaluateExpression(
                &evaluator.scriptedInstructions[
                        objective.firstInstruction],
                objective.instructionCount, state, iterationCount,
                lastImprovementTimeSeconds,
                lastRestartTimeSeconds, currentTimeSeconds, currentTimeMs,
                previous, &evaluator, stuntPoints, history,
                sample->valid && objective.kind == 0u && objective.instructionCount == 1u ? -sample->objectiveScores[i] : DBL_MAX);
        values[i] = expression.value;
        if (!expression.valid || !isfinite(values[i])) return false;
        scores[i] = objective.kind == 0u
                ? -values[i]
                : objective.kind == 1u
                  ? values[i]
                  : -fabs(values[i] - objective.target);
        if (!isfinite(scores[i])) return false;
    }
    if (kept != evaluator.scriptedObjectiveCount) {
        if (history == nullptr) return false;
        std::uint64_t *const rows = reinterpret_cast<std::uint64_t *>(const_cast<experimental::TemporalHistory *>(history)) +
                scripted_lines::HistoryWords(evaluator);
        if (!ReadMoreScriptedLines(evaluator, state, iterationCount, lastImprovementTimeSeconds, lastRestartTimeSeconds,
                                   currentTimeSeconds, currentTimeMs, previous, stuntPoints, history, rows)) return false;
        KeepMoreScriptedLines(evaluator, !sample->valid, rows);
    }
    // the time is when the first objective reached its best
    if (!sample->valid || scores[0] > sample->objectiveScores[0]) {
        sample->timeMs = currentTimeMs;
    }
    for (std::uint32_t i = 0u;
         i < kept; ++i) {
        if (!sample->valid ||
            scores[i] > sample->objectiveScores[i]) {
            sample->objectiveScores[i] = scores[i];
            sample->metricValues[i] = values[i];
        }
    }
    sample->valid = true;
    sample->scriptedObjectiveCount =
            evaluator.scriptedObjectiveCount;
    sample->score = sample->objectiveScores[0];
    return true;
}

// Speed at a fraction of the tick, as the interpolated entry time is.
__device__ inline double EntrySpeed(const GmVec3 &previous,
                                    const GmVec3 &current,
                                    double fraction) {
    const double x = previous.x + (current.x - previous.x) * fraction;
    const double y = previous.y + (current.y - previous.y) * fraction;
    const double z = previous.z + (current.z - previous.z) * fraction;
    return sqrt((x * x + y * y) + z * z);
}

namespace distance_target {

struct Vec {
    double x;
    double y;
    double z;
};

__device__ inline Vec Add(Vec a, Vec b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__device__ inline Vec Sub(Vec a, Vec b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ inline Vec Mul(Vec a, double s) { return {a.x * s, a.y * s, a.z * s}; }
__device__ inline double Dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ inline Vec Cross(Vec a, Vec b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

// q * v * conjugate(q), q = (x, y, z, w).
__device__ inline Vec Rotate(double qx, double qy, double qz, double qw, Vec v) {
    const Vec axis{qx, qy, qz};
    const Vec t = Mul(Cross(axis, v), 2.0);
    return Add(Add(v, Mul(t, qw)), Cross(axis, t));
}

// Closest point of triangle abc to the origin (Ericson 5.1.5).
__device__ inline Vec ClosestToOrigin(Vec a, Vec b, Vec c) {
    const Vec ab = Sub(b, a);
    const Vec ac = Sub(c, a);
    const double d1 = -Dot(ab, a);
    const double d2 = -Dot(ac, a);
    if (d1 <= 0.0 && d2 <= 0.0) return a;
    const double d3 = -Dot(ab, b);
    const double d4 = -Dot(ac, b);
    if (d3 >= 0.0 && d4 <= d3) return b;
    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) return Add(a, Mul(ab, d1 / (d1 - d3)));
    const double d5 = -Dot(ab, c);
    const double d6 = -Dot(ac, c);
    if (d6 >= 0.0 && d5 <= d6) return c;
    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) return Add(a, Mul(ac, d2 / (d2 - d6)));
    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        return Add(b, Mul(Sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6))));
    }
    const double denominator = 1.0 / (va + vb + vc);
    return Add(a, Add(Mul(ab, vb * denominator), Mul(ac, vc * denominator)));
}

// A triangle in a shape's unit-sphere space (corners moved into its frame and
// scaled by its radii) against the sphere: the gap in metres, or minus how
// deep they overlap (a touch the game did not count). As the game looks for
// contacts, a shape only meets a triangle's front (corners counter-clockwise
// seen from the centre): behind its plane, nothing (1e300)
// (distance_target_evaluator.cpp's ShapeDistance in ForeverTAS).
__device__ inline double UnitTriangleDistance(const Vec corners[3], const double *radii) {
    const Vec normal = Cross(Sub(corners[1], corners[0]), Sub(corners[2], corners[0]));
    if (Dot(corners[0], normal) > 0.0) return 1e300;
    const Vec closest = ClosestToOrigin(corners[0], corners[1], corners[2]);
    const double length = sqrt(Dot(closest, closest));
    if (length > 1.0) {
        const Vec gap = Sub(closest, Mul(closest, 1.0 / length));
        const Vec metres{gap.x * radii[0], gap.y * radii[1], gap.z * radii[2]};
        return sqrt(Dot(metres, metres));
    }
    const double normalLength = sqrt(Dot(normal, normal));
    const Vec out = length > 1e-12 ? Mul(closest, 1.0 / length)
            : normalLength > 0.0 ? Mul(normal, -1.0 / normalLength) : Vec{0.0, 1.0, 0.0};
    const Vec depth = Sub(out, closest);
    const Vec metres{depth.x * radii[0], depth.y * radii[1], depth.z * radii[2]};
    return -sqrt(Dot(metres, metres));
}

// One trigger's triangles against the car's collision shapes, each shape a
// unit sphere once the triangles are moved into its frame and scaled by its
// radii (distance_target_evaluator.cpp in ForeverTAS).
__device__ inline double TriggerDistance(
        const ShapesOfCar &car,
        const TriggerPlace &place,
        const Vec &p,
        const GmQuat &rotation,
        const GmVec3 &carScale) {
    double best = 1e300;
    const std::uint32_t first = static_cast<std::uint32_t>(place.trigger[1]);
    const std::uint32_t count = static_cast<std::uint32_t>(place.trigger[2]);
    for (std::uint32_t s = 0u; s < car.count; ++s) {
        const double *shape = car.shapes[s];
        const Vec center = Add(p, Rotate(rotation.x, rotation.y, rotation.z,
                                         rotation.w, {ForCarScale(shape[0], carScale.x),
                                                      ForCarScale(shape[1], carScale.y),
                                                      ForCarScale(shape[2], carScale.z)}));
        // orientation = rotation * shape rotation
        const double ax = rotation.x, ay = rotation.y, az = rotation.z, aw = rotation.w;
        const double bx = shape[3], by = shape[4], bz = shape[5], bw = shape[6];
        const double ox = aw * bx + ax * bw + ay * bz - az * by;
        const double oy = aw * by - ax * bz + ay * bw + az * bx;
        const double oz = aw * bz + ax * by - ay * bx + az * bw;
        const double ow = aw * bw - ax * bx - ay * by - az * bz;
        const GmVec3 radiiScale = RadiiScale(carScale, car.round[s] != 0u);
        const double radii[3] = {ForCarScale(shape[7], radiiScale.x), ForCarScale(shape[8], radiiScale.y),
                                 ForCarScale(shape[9], radiiScale.z)};
        const Vec inverseRadii{1.0 / radii[0], 1.0 / radii[1], 1.0 / radii[2]};
        for (std::uint32_t t = first; t < first + count; ++t) {
            Vec corners[3];
            for (int c = 0; c < 3; ++c) {
                const auto corner = place.Corner(t, c);
                const Vec local = Rotate(-ox, -oy, -oz, ow,
                        Sub({corner.x, corner.y, corner.z}, center));
                corners[c] = {local.x * inverseRadii.x, local.y * inverseRadii.y,
                              local.z * inverseRadii.z};
            }
            best = fmin(best, UnitTriangleDistance(corners, radii));
        }
    }
    return best;
}

__device__ inline bool SlotPassed(const HipCheckpointSlots &slots,
                                  std::uint32_t slot) {
    return slot / 32u < HipCheckpointSlots::WordCount &&
            ((slots.words[slot / 32u] >> (slot % 32u)) & 1u) != 0u;
}

// How far the car's shapes reach from its body centre along a unit
// direction (support function of the ellipsoids; ForeverTAS's Reach).
__device__ inline double BodyReach(const ShapesOfCar &car,
                                   const GmQuat &rotation, Vec direction, const GmVec3 &carScale) {
    const Vec local = Rotate(-rotation.x, -rotation.y, -rotation.z, rotation.w, direction);
    double farthest = 0.0;
    for (std::uint32_t s = 0u; s < car.count; ++s) {
        const double *shape = car.shapes[s];
        const Vec inShape = Rotate(-shape[3], -shape[4], -shape[5], shape[6], local);
        const GmVec3 radiiScale = RadiiScale(carScale, car.round[s] != 0u);
        const Vec scaled{inShape.x * ForCarScale(shape[7], radiiScale.x), inShape.y * ForCarScale(shape[8], radiiScale.y),
                         inShape.z * ForCarScale(shape[9], radiiScale.z)};
        const Vec offset{ForCarScale(shape[0], carScale.x) - car.bodyCenter[0] * carScale.x,
                         ForCarScale(shape[1], carScale.y) - car.bodyCenter[1] * carScale.y,
                         ForCarScale(shape[2], carScale.z) - car.bodyCenter[2] * carScale.z};
        farthest = fmax(farthest, Dot(offset, local) + sqrt(Dot(scaled, scaled)));
    }
    return farthest;
}

// Around walls: the car's way to one trigger, never shorter than straight
// (ForeverTAS's DistanceSession::Observe).
__device__ inline double AroundDistance(const HipSearchEvaluatorConfiguration &evaluator,
                                        const ShapesOfCar &car,
                                        std::uint32_t trigger, double straight,
                                        const Vec &p, const GmQuat &rotation, const GmVec3 &carScale) {
    const Vec body = Add(p, Rotate(rotation.x, rotation.y, rotation.z, rotation.w,
                                   {car.bodyCenter[0] * carScale.x, car.bodyCenter[1] * carScale.y,
                                    car.bodyCenter[2] * carScale.z}));
    const experimental::around_walls::Path path = experimental::around_walls::PathTo(
            evaluator.aroundWalls + evaluator.aroundWallsOffsets[trigger], body.x, body.y,
            body.z);
    // Near a trigger in plain sight, the exact distance.
    if (path.inSight && straight <= 4.0) return straight;
    // The path starts at the sphere; the body reaches farther towards
    // where it first bends (or the trigger).
    const Vec toward = Sub({path.via[0], path.via[1], path.via[2]}, body);
    const double span = sqrt(Dot(toward, toward));
    const double reach = span > 1e-9 ? BodyReach(car, rotation, Mul(toward, 1.0 / span), carScale)
                                     : car.bodyRadius;
    const double around = path.length - fmin(span, fmax(0.0, reach - car.bodyRadius));
    return fmax(straight, around);
}

// The closest the car is to the target's triggers: the slot's, or with any
// slot the checkpoints not taken yet this lap (all once every one is), each
// trigger's straight distance from straightTo; around walls from the body
// at p, but straight to a trigger that moves: the ways are found once.
template <typename StraightTo>
__device__ inline double NearestTrigger(
        const HipSearchEvaluatorConfiguration &evaluator,
        const ShapesOfCar &car,
        const HipCheckpointSlots &passed,
        const Vec &p,
        const GmQuat &rotation,
        const GmVec3 &carScale,
        std::uint32_t blockClockMs,
        const StraightTo &straightTo) {
    const bool anySlot = evaluator.values[0] == 0.0 && evaluator.values[3] < 0.0;
    bool anyOpen = false;
    for (std::uint32_t i = 0u; i < evaluator.distanceTriggerCount; ++i) {
        const double slot = evaluator.distanceTriggers[i][0];
        anyOpen |= slot < 0.0 || !SlotPassed(passed, static_cast<std::uint32_t>(slot));
    }
    const auto straightOf = [&](std::uint32_t i) {
        const double slot = evaluator.distanceTriggers[i][0];
        if (anySlot && anyOpen && slot >= 0.0 && SlotPassed(passed, static_cast<std::uint32_t>(slot))) return 1e300;
        return straightTo(PlaceTrigger(evaluator, i, blockClockMs));
    };
    double best = 1e300;
    if (evaluator.aroundWalls == nullptr) {
        for (std::uint32_t i = 0u; i < evaluator.distanceTriggerCount; ++i) best = fmin(best, straightOf(i));
        return best;
    }
    // Around walls: straight-nearest first; the way around is never
    // shorter, so a trigger straight-farther than the best way so far is
    // not measured. Of many triggers, some at a time.
    constexpr std::uint32_t AtOnce = 32u;
    double straight[AtOnce];
    for (std::uint32_t first = 0u; first < evaluator.distanceTriggerCount; first += AtOnce) {
        const std::uint32_t left = evaluator.distanceTriggerCount - first;
        const std::uint32_t count = left < AtOnce ? left : AtOnce;
        for (std::uint32_t i = 0u; i < count; ++i) straight[i] = straightOf(first + i);
        for (;;) {
            std::uint32_t next = count;
            for (std::uint32_t i = 0u; i < count; ++i) {
                if (straight[i] < 1e300 && (next == count || straight[i] < straight[next])) next = i;
            }
            if (next == count || straight[next] >= best) break;
            best = fmin(best, evaluator.distanceTriggerMotions[first + next] != 0u
                                      ? straight[next]
                                      : AroundDistance(evaluator, car, first + next, straight[next], p, rotation, carScale));
            straight[next] = 1e300;
        }
    }
    return best;
}

// At the tick's end: the car's shapes car-local. Far from a trigger its box
// stands in.
template <typename = void>
__device__ __noinline__ double CarDistance(
        const HipSearchEvaluatorConfiguration &evaluator,
        const HipCheckpointSlots &passed,
        const GmVec3 &position,
        const GmQuat &rotation,
        std::uint32_t carNumber,
        const GmVec3 &carScale,
        std::uint32_t blockClockMs) {
    const Vec p{position.x, position.y, position.z};
    const ShapesOfCar car = CarShapes(evaluator, carNumber);
    return NearestTrigger(evaluator, car, passed, p, rotation, carScale, blockClockMs, [&](const TriggerPlace &place) {
        const double coarse = place.BoxDistance(p.x, p.y, p.z) - car.radius * FarthestScale(carScale);
        return coarse > 4.0 ? coarse : TriggerDistance(car, place, p, rotation, carScale);
    });
}

// Checkpoints (and finishes) still to come before the target.
__device__ inline double EventsBeforeTarget(
        const HipSearchEvaluatorConfiguration &evaluator,
        const ReplayRaceProgress &progress) {
    const double perLap = static_cast<double>(progress.requiredCheckpointCount) + 1.0;
    const double target = (evaluator.values[2] - 1.0) * perLap +
            (evaluator.values[0] != 0.0
                     ? static_cast<double>(progress.requiredCheckpointCount)
                     : evaluator.values[1]);
    const double done = static_cast<double>(progress.completedLapCount) * perLap +
            static_cast<double>(progress.currentLapCheckpointCount);
    return fmax(target - done, 0.0);
}

}  // namespace distance_target

__device__ DeviceSample EvaluateState(
        const HipSearchEvaluatorConfiguration &evaluator,
        const HipCandidatePhysicsState &state,
        const GmVec3 &previousPosition,
        const GmVec3 &previousVelocity,
        double previousTimeMs,
        double currentTimeMs,
        std::uint32_t stuntsScore,
        bool *reported,
        const double *checkDistance = nullptr) {
    DeviceSample result;
    result.timeMs = currentTimeMs;
    const GmVec3 &position = state.body.current.position;
    switch (evaluator.kind) {
    case HipSearchEvaluatorKind::Velocity: {
        const GmVec3 &velocity = state.body.current.linearSpeed;
        const double x = velocity.x;
        const double y = velocity.y;
        const double z = velocity.z;
        const double speed = sqrt((x * x + y * y) + z * z);
        double ax = evaluator.values[0];
        double ay = evaluator.values[1];
        double az = evaluator.values[2];
        if ((evaluator.optionFlags & HipSearchVelocityTowardsPoint) != 0u) {
            ax = evaluator.values[4] - static_cast<double>(position.x);
            ay = evaluator.values[5] - static_cast<double>(position.y);
            az = evaluator.values[6] - static_cast<double>(position.z);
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
        if ((evaluator.optionFlags & 3u) != 0u) {
            alignment = speed <= 1e-12
                    ? 0.0
                    : (x * ax + y * ay + z * az) / speed;
            if (alignment < evaluator.values[3]) {
                return result;
            }
        }
        result.score = (evaluator.optionFlags & 1u) != 0u
                ? x * ax + y * ay + z * az
                : speed;
        result.detail0 = speed;
        result.detail1 = alignment;
        result.valid = true;
        break;
    }
    case HipSearchEvaluatorKind::Point: {
        const double x = static_cast<double>(position.x) -
                evaluator.values[0];
        const double y = static_cast<double>(position.y) -
                evaluator.values[1];
        const double z = static_cast<double>(position.z) -
                evaluator.values[2];
        result.score = sqrt((x * x + y * y) + z * z);
        result.valid = true;
        break;
    }
    case HipSearchEvaluatorKind::Pose: {
        const double x = static_cast<double>(position.x) -
                evaluator.values[0];
        const double y = static_cast<double>(position.y) -
                evaluator.values[1];
        const double z = static_cast<double>(position.z) -
                evaluator.values[2];
        const double positionError =
                sqrt((evaluator.values[8] * x * x +
                      evaluator.values[9] * y * y) +
                     evaluator.values[10] * z * z);
        // conjugate(target) * car, as a rotation vector in the target's
        // axes: x pitch, y yaw, z roll (pose_target_evaluator.cpp).
        const GmQuat &rotation = state.body.current.rotationQuat;
        const double tx = -evaluator.values[3];
        const double ty = -evaluator.values[4];
        const double tz = -evaluator.values[5];
        const double tw = evaluator.values[6];
        double rx = tw * rotation.x + tx * rotation.w + ty * rotation.z - tz * rotation.y;
        double ry = tw * rotation.y - tx * rotation.z + ty * rotation.w + tz * rotation.x;
        double rz = tw * rotation.z + tx * rotation.y - ty * rotation.x + tz * rotation.w;
        double rw = tw * rotation.w - tx * rotation.x - ty * rotation.y - tz * rotation.z;
        if (rw < 0.0) {
            rx = -rx;
            ry = -ry;
            rz = -rz;
            rw = -rw;
        }
        const double sine = sqrt((rx * rx + ry * ry) + rz * rz);
        double rotationError = 0.0;
        if (sine > 1e-12) {
            // In the order of pose_target_evaluator.cpp: another one rounds otherwise.
            const double angle = 2.0 * forevervalidator::experimental::SearchAtan2(sine, rw);
            rx = rx / sine * angle;
            ry = ry / sine * angle;
            rz = rz / sine * angle;
            rotationError = sqrt((evaluator.values[12] * rx * rx +
                                  evaluator.values[11] * ry * ry) +
                                 evaluator.values[13] * rz * rz);
        }
        result.score =
                (1.0 - evaluator.values[7]) * positionError +
                evaluator.values[7] * rotationError;
        namespace secondary = forevervalidator::experimental::pose_secondary;
        const auto mode = secondary::FromFlags(evaluator.optionFlags);
        if (secondary::Qualifies(mode, result.score, evaluator.values[14])) {
            const GmVec3 &velocity = state.body.current.linearSpeed;
            result.score = secondary::Rank(mode, secondary::Metric(
                    mode, currentTimeMs, {velocity.x, velocity.y, velocity.z}));
        }
        result.detail0 = positionError;
        result.detail1 = rotationError;
        result.valid = true;
        break;
    }
    case HipSearchEvaluatorKind::VolumeEntry:
        if (*reported || ContainsVolume(evaluator, previousPosition)) {
            return result;
        } else {
            double fraction = 0.0;
            if (!SegmentEntry(
                        evaluator, previousPosition, position,
                        &fraction)) {
                return result;
            }
            *reported = true;
            result.timeMs = previousTimeMs +
                    fraction * (currentTimeMs - previousTimeMs);
            result.score = (evaluator.optionFlags & HipSearchEntrySpeed) != 0u
                    ? EntrySpeed(previousVelocity,
                                 state.body.current.linearSpeed, fraction)
                    : result.timeMs;
            result.valid = true;
        }
        break;
    case HipSearchEvaluatorKind::CustomVolumeEntry: {
        using namespace hip::custom_volume;
        if (*reported || Contains(evaluator, Project(evaluator,
                    previousPosition.x, previousPosition.y, previousPosition.z))) {
            return result;
        }
        double fraction = 0.0;
        if (!hip::custom_volume::SegmentEntry(evaluator,
                    previousPosition.x, previousPosition.y, previousPosition.z,
                    position.x, position.y, position.z, &fraction)) return result;
        *reported = true;
        result.timeMs = previousTimeMs + fraction * (currentTimeMs - previousTimeMs);
        result.score = (evaluator.optionFlags & HipSearchEntrySpeed) != 0u
                ? EntrySpeed(previousVelocity, state.body.current.linearSpeed,
                             fraction)
                : result.timeMs;
        result.valid = true;
        break;
    }
    case HipSearchEvaluatorKind::Distance: {
        // Reaching the target is handled with the checkpoint counters
        // before this; here only the closest distance so far counts:
        // measured at the tick's contact checks (checkDistance) when it
        // was, else at its end; below 0 overlapping without a touch the
        // game counted.
        const double distance = checkDistance != nullptr
                ? *checkDistance
                : distance_target::CarDistance(
                          evaluator, state.race.checkpointSlotsPassed, position,
                          state.body.current.rotationQuat, state.raceClips.car, state.raceClips.carScale,
                          state.raceClips.blockClockMs);
        // (no trigger face the car could meet from here: inside one)
        if (distance >= 1e300) return result;
        result.score = 1e12 +
                distance_target::EventsBeforeTarget(evaluator, state.race.progress) * 1e6 +
                distance;
        result.detail0 = distance;
        result.valid = true;
        break;
    }
    case HipSearchEvaluatorKind::StuntPoints:
        result.score = static_cast<double>(stuntsScore);
        result.valid = true;
        break;
    case HipSearchEvaluatorKind::FinishTime:
        if (*reported || !state.race.progress.raceCompleted) {
            return result;
        }
        *reported = true;
        result.timeMs =
                state.race.progress.lastPrepareTimeMs;
        result.score = result.timeMs;
        result.valid = true;
        break;
    case HipSearchEvaluatorKind::ConditionTimeEarliest:
    case HipSearchEvaluatorKind::ConditionTimeLatest:
        // Only reached once the search conditions hold; the first such tick
        // is the candidate's score.
        if (*reported) {
            return result;
        }
        *reported = true;
        result.timeMs = currentTimeMs;
        result.score = currentTimeMs;
        result.valid = true;
        break;
    }
    return result;
}

// What an attempt keeps of the Gates target from tick to tick lies where the
// held velocity's window does (no search has both): gate_entry::State, then
// the car's rotation before the tick (x y z w).
static_assert(sizeof(experimental::gate_entry::State) == 16u &&
              sizeof(experimental::VelocityHold::scores) >= 32u);

// Before every tick's step.
__device__ __forceinline__ void KeepRotationForGates(
        const GmQuat &rotation, experimental::VelocityHold &kept) {
    const float before[4] = {rotation.x, rotation.y, rotation.z, rotation.w};
    memcpy(kept.scores + 2, before, sizeof before);
}

// The Gates target on a tick that the conditions accept; *over: no later tick
// can give a better sample.
__device__ __noinline__ DeviceSample EvaluateGates(
        const HipSearchEvaluatorConfiguration &evaluator,
        const HipCandidatePhysicsState &state,
        const GmVec3 &previousPosition,
        const GmVec3 &previousVelocity,
        double previousTimeMs,
        double currentTimeMs,
        bool raceCompleted,
        experimental::VelocityHold &kept,
        bool *over) {
    namespace gates = experimental::gate_entry;
    const gates::Settings settings{
            reinterpret_cast<const gates::Gate *>(evaluator.customVolumeVertices),
            evaluator.customVolumeVertexCount,
            (evaluator.optionFlags & 1u) != 0u,
            evaluator.values[0], evaluator.values[1]};
    gates::Car before{previousTimeMs,
                      previousPosition.x, previousPosition.y, previousPosition.z,
                      {previousVelocity.x, previousVelocity.y, previousVelocity.z}};
    memcpy(before.rotation, kept.scores + 2, sizeof before.rotation);
    const auto &body = state.body.current;
    gates::Car here{currentTimeMs,
                    body.position.x, body.position.y, body.position.z,
                    {body.linearSpeed.x, body.linearSpeed.y, body.linearSpeed.z},
                    {body.rotationQuat.x, body.rotationQuat.y,
                     body.rotationQuat.z, body.rotationQuat.w}};
    for (std::uint32_t wheel = 0u; wheel < hip::facts::WheelCount(state.vehicle) && wheel < 4u; ++wheel) {
        here.wheels += state.vehicle.wheels.values[wheel].realTime.contactPresent ? 1u : 0u;
    }
    gates::State progress;
    memcpy(&progress, kept.scores, sizeof progress);
    DeviceSample result;
    result.valid = gates::Observe(settings, before, here, raceCompleted,
                                  progress, result.score, result.timeMs);
    memcpy(kept.scores, &progress, sizeof progress);
    *over = progress.complete != 0u;
    return result;
}

// The baseline's tick loop (TransferSimulationLoop's record) every
// `interval` ticks from the branch, one after the other: a candidate begins
// at the last one before its first change. And the slot each lane runs:
// neighbours in the order of their first changes, so that a warp's
// candidates begin, and end, at about the same tick.
struct BaselineSnapshots {
    const std::uint32_t *words = nullptr;
    std::uint32_t recordWords = 0u;
    std::uint32_t interval = 0u;
    std::uint32_t count = 0u;
    // No candidate begins past this tick.
    std::uint32_t lastTick = 0u;
    const std::uint32_t *startTicks = nullptr;
    const std::uint32_t *order = nullptr;
    // With scripts, what they had done by then: HipRaceScriptState and the
    // memory, for each snapshot.
    const std::uint32_t *scripts = nullptr;
    std::uint32_t scriptWords = 0u;

    __device__ const std::uint32_t *ScriptsAt(std::uint32_t snapshot, const std::uint32_t *atBranch) const {
        return snapshot == 0u || scripts == nullptr ? atBranch : scripts + static_cast<std::size_t>(snapshot) * scriptWords;
    }
    // What the baseline's programs remembered at each (TemporalHistory and
    // the lines behind it; null: they remember nothing).
    const std::uint64_t *histories = nullptr;

    // Into a candidate's own place, of 'words' words.
    __device__ void CopyHistory(std::uint32_t snapshot, std::uint32_t words, void *to) const {
        const std::uint64_t *const from = histories + static_cast<std::size_t>(snapshot) * words;
        for (std::uint32_t i = 0u; i < words; ++i) static_cast<std::uint64_t *>(to)[i] = from[i];
    }
    __device__ std::uint32_t At(std::uint32_t slot) const {
        const std::uint32_t tick =
                startTicks[slot] < lastTick ? startTicks[slot] : lastTick;
        const std::uint32_t index = tick / interval;
        return index < count ? index : count - 1u;
    }
};

// Race counters captured before a tick.
struct CheckpointProgressBefore {
    std::uint32_t lapCheckpoints = 0u;
    std::uint32_t events = 0u;
    std::uint32_t laps = 0u;
    std::uint32_t finishes = 0u;
};

// The configured checkpoint or finish as a number among all that the race takes, from 1 on: each lap takes all its checkpoints and
// then the finish. 0: there is none such.
__device__ __forceinline__ std::uint64_t ConfiguredEvent(const HipSearchEvaluatorConfiguration &evaluator, std::uint32_t required) {
    const double ordinal = evaluator.values[0] != 0.0 ? static_cast<double>(required) : evaluator.values[1];
    if (!(evaluator.values[2] >= 1.0) || !(ordinal >= 0.0) || ordinal > static_cast<double>(required) ||
        (evaluator.values[0] == 0.0 && ordinal == static_cast<double>(required))) {
        return 0u;
    }
    return (static_cast<std::uint64_t>(evaluator.values[2]) - 1u) * (static_cast<std::uint64_t>(required) + 1u) + static_cast<std::uint64_t>(ordinal) + 1u;
}
// ... if its map slot is asked for too (race::AwaitEvent); 0: not.
__device__ __forceinline__ std::uint32_t AwaitedEvent(const HipSearchEvaluatorConfiguration &evaluator, std::uint32_t required) {
    if ((evaluator.kind != HipSearchEvaluatorKind::CheckpointEvent && evaluator.kind != HipSearchEvaluatorKind::Distance) ||
        evaluator.values[0] != 0.0 || evaluator.values[3] < 0.0) {
        return 0u;
    }
    const std::uint64_t event = ConfiguredEvent(evaluator, required);
    return event <= UINT32_MAX ? static_cast<std::uint32_t>(event) : 0u;
}

// Whether this tick accepted the configured checkpoint or finish: its number
// is among those taken in the tick, however many they were, and the slot of
// a checkpoint is what the race read when it took that one.
__device__ bool CheckpointEventAccepted(
        const HipSearchEvaluatorConfiguration &evaluator,
        const HipCandidatePhysicsState &state,
        const CheckpointProgressBefore &before) {
    const ReplayRaceProgress &after = state.race.progress;
    if (after.totalCheckpointEventCount == before.events &&
        after.finishCount == before.finishes) {
        return false;
    }
    const bool finishTarget = evaluator.values[0] != 0.0;
    const bool anySlot = evaluator.values[3] < 0.0;
    const std::uint32_t slot =
            anySlot ? 0u : static_cast<std::uint32_t>(evaluator.values[3]);
    const std::uint64_t eventIndex =
            static_cast<std::uint64_t>(evaluator.values[4]) |
            (static_cast<std::uint64_t>(evaluator.values[5]) << 32u);
    const std::uint64_t event = ConfiguredEvent(evaluator, after.requiredCheckpointCount);
    if (event == 0u || (eventIndex != 0u && eventIndex != event)) return false;
    if (finishTarget && !anySlot && slot != after.requiredCheckpointCount) return false;
    // (the finish of a shortcut race is none of the counted ones)
    const bool shortcut =
            state.race.replayPlayMode ==
            static_cast<std::uint32_t>(EChallengePlayMode::Shortcut);
    if (finishTarget && shortcut) {
        return after.finishCount != before.finishes && evaluator.values[2] == static_cast<double>(before.laps) + 1.0;
    }
    if (event <= before.events || event > after.totalCheckpointEventCount) return false;
    return finishTarget || anySlot || hip::race::AwaitedSlotWas(state.race, slot);
}

// Whether this tick reached the Distance target: its selectors are the
// CheckpointEvent ones.
__device__ bool DistanceTargetReached(
        const HipSearchEvaluatorConfiguration &evaluator,
        const HipCandidatePhysicsState &state,
        const CheckpointProgressBefore &before) {
    return CheckpointEventAccepted(evaluator, state, before);
}

// The race time (ms) after whose tick no candidate can improve on the
// incumbent any more, for the targets whose samples only get worse with time
// (ForeverTAS's LatestImprovingTimeMs); infinity for the others. A tick at
// that time may still equal the incumbent's score with fewer inputs.
__device__ double LastImprovingTimeMs(
        const HipSearchEvaluatorConfiguration &evaluator,
        const DeviceSample &incumbent) {
    if (!incumbent.valid || FOREVERVALIDATOR_SEARCH_STOPS_EARLY == 0) {
        return INFINITY;
    }
    switch (evaluator.kind) {
    case HipSearchEvaluatorKind::FinishTime:
        return incumbent.preciseFinish ? incumbent.timeMs : INFINITY;
    case HipSearchEvaluatorKind::CheckpointEvent:
    case HipSearchEvaluatorKind::ConditionTimeEarliest:
        return incumbent.score;
    case HipSearchEvaluatorKind::Distance:
        // (from 1e12 on: the target not reached)
        return incumbent.score < 1e12 ? incumbent.score : INFINITY;
    case HipSearchEvaluatorKind::GateEntry:
        // (above: the last gate not passed)
        return incumbent.score < experimental::gate_entry::kMissScoreBase
                ? incumbent.timeMs : INFINITY;
    case HipSearchEvaluatorKind::VolumeEntry:
    case HipSearchEvaluatorKind::CustomVolumeEntry:
        // (the tick after may enter at the very time this one ended)
        return (evaluator.optionFlags & HipSearchEntrySpeed) == 0u
                ? floor(incumbent.score) + 1.0 : INFINITY;
    default:
        return INFINITY;
    }
}

__host__ __device__ bool MaximizesScore(
        HipSearchEvaluatorKind kind, std::uint32_t optionFlags) {
    return kind == HipSearchEvaluatorKind::Velocity ||
            kind == HipSearchEvaluatorKind::StuntPoints ||
            kind == HipSearchEvaluatorKind::ConditionTimeLatest ||
            ((kind == HipSearchEvaluatorKind::VolumeEntry ||
              kind == HipSearchEvaluatorKind::CustomVolumeEntry) &&
             (optionFlags & HipSearchEntrySpeed) != 0u);
}

// Triangle t of the trigger's against a shape of these radii placed there.
__device__ __forceinline__ double PosedShapeDistance(
        const GmIso4 &world, const GmVec3 &size, const TriggerPlace &place,
        std::uint32_t t) {
    using namespace distance_target;
    const Vec axisX{world.rotation.basisX.x, world.rotation.basisX.y, world.rotation.basisX.z};
    const Vec axisY{world.rotation.basisY.x, world.rotation.basisY.y, world.rotation.basisY.z};
    const Vec axisZ{world.rotation.basisZ.x, world.rotation.basisZ.y, world.rotation.basisZ.z};
    const Vec centre{world.translation.x, world.translation.y, world.translation.z};
    const double radii[3] = {size.x, size.y, size.z};
    const Vec inverseRadii{1.0 / radii[0], 1.0 / radii[1], 1.0 / radii[2]};
    Vec corners[3];
    for (int c = 0; c < 3; ++c) {
        const auto corner = place.Corner(t, c);
        const Vec d = Sub({corner.x, corner.y, corner.z}, centre);
        corners[c] = {Dot(axisX, d) * inverseRadii.x, Dot(axisY, d) * inverseRadii.y,
                      Dot(axisZ, d) * inverseRadii.z};
    }
    return UnitTriangleDistance(corners, radii);
}

// The Distance target at a contact check (ForeverTAS's DistanceAtCheck):
// each of the car's collision shapes where this check placed it (the wheels
// by their suspension and steering), the body as the dynamics moved it for
// the way around walls.
__device__ __noinline__ double DistanceAtCheck(
        const HipSearchEvaluatorConfiguration &evaluator,
        const HipPackedStaticConfigurationHeader *configuration,
        const HipCheckpointSlots &passed,
        const HipCandidatePhysicsState &candidate) {
    using namespace distance_target;
    const HipVehicleCollisionShape *shapes =
            hip::tuning::Section<HipVehicleCollisionShape>(
                    configuration, configuration->collisionShapes);
    const GmIso4 body = hip::collision::detail::BodyPose(candidate.body);
    const GmVec3 &position = candidate.body.current.position;
    const Vec p{position.x, position.y, position.z};
    const ShapesOfCar car = CarShapes(evaluator, candidate.raceClips.car);
    const auto placed = [&](std::uint32_t s) {
        return hip::collision::detail::ShapeWorldPose(
                car.sources[s], shapes, candidate, body);
    };
    // (the configuration has the shapes as large as the car is now)
    const auto radiiOf = [&](std::uint32_t s) -> const GmVec3 & {
        return shapes[car.sources[s]].localBounds.halfExtents;
    };
    const GmVec3 &carScale = candidate.raceClips.carScale;
    return NearestTrigger(evaluator, car, passed, p, candidate.body.current.rotationQuat, carScale,
                          candidate.raceClips.blockClockMs, [&](const TriggerPlace &place) {
        double coarse = 1e300;
        for (std::uint32_t s = 0u; s < car.count; ++s) {
            const GmVec3 &c = placed(s).translation;
            const GmVec3 &size = radiiOf(s);
            coarse = fmin(coarse, place.BoxDistance(c.x, c.y, c.z) -
                                          fmax(fmax(size.x, size.y), size.z));
        }
        if (coarse > 4.0) return coarse;
        double best = 1e300;
        const std::uint32_t first = static_cast<std::uint32_t>(place.trigger[1]);
        const std::uint32_t count = static_cast<std::uint32_t>(place.trigger[2]);
        for (std::uint32_t s = 0u; s < car.count; ++s) {
            const GmIso4 world = placed(s);
            for (std::uint32_t t = first; t < first + count; ++t) {
                best = fmin(best, PosedShapeDistance(world, radiiOf(s), place, t));
            }
        }
        return best;
    });
}

// The Distance target's triggers in single precision, for telling from below
// how near the car can be to them: cards for games run double precision at
// 1/32 or 1/64 of their speed. Only what can still be nearer than `cutoff`,
// past which nothing changes, is measured in double precision, as before.
// Why the bounds hold. A shape is an ellipsoid (centre c, largest radius R);
// UnitTriangleDistance is, with q the triangle's point nearest in the shape's
// unit-sphere space and r its radii,
//   1e300                      behind the triangle's plane,
//   |q o r| (1 - 1 / |q|)      for |q| > 1,
//   at least -(1 - |q|) R      for |q| <= 1.
// The point of the track that q stands for is on the triangle, at |q o r| <=
// |q| R from c, so both are at least dist(c, triangle) - R; and that distance
// is at least the one to the triangle's plane, to its box and to the
// trigger's box.
struct DistanceTriggerBounds {
    float lower[3];
    float upper[3];
    // for what single precision rounds, in metres
    float room;
    std::int32_t slot;   // -1: a finish
    std::uint32_t first;
    std::uint32_t count;
    std::uint32_t trigger;   // the evaluator's
};
// Triggers near each other (TriggerGroups).
struct DistanceGroupBounds {
    float lower[3];
    float upper[3];
    float room;
    std::uint32_t first;
    std::uint32_t count;
};
struct DistanceTriangleBounds {
    float normal[3];   // (0: too thin to tell its sides)
    float offset;
    float lower[3];
    float upper[3];
};
// What follows it: its groups, all their triggers and the triangles.
struct DistanceBounds {
    std::uint32_t groupCount;
    std::uint32_t triggerCount;
    std::uint32_t triangleCount;
    std::uint32_t anySlot;

    __host__ __device__ const DistanceGroupBounds *Groups() const {
        return reinterpret_cast<const DistanceGroupBounds *>(this + 1);
    }
    __host__ __device__ const DistanceTriggerBounds *Triggers() const {
        return reinterpret_cast<const DistanceTriggerBounds *>(Groups() + groupCount);
    }
    __host__ __device__ const DistanceTriangleBounds *Triangles() const {
        return reinterpret_cast<const DistanceTriangleBounds *>(Triggers() + triggerCount);
    }
};

// Empty: triggers these bounds do not hold for (some move). They are then
// measured in double precision only. The evaluator points at tables of the
// host.
__host__ inline std::vector<unsigned char> BuildDistanceBounds(
        const HipSearchEvaluatorConfiguration &evaluator) {
    if (FOREVERVALIDATOR_SEARCH_DISTANCE_BOUNDS == 0 ||
        evaluator.kind != HipSearchEvaluatorKind::Distance ||
        evaluator.distanceTriggerCount == 0u) {
        return {};
    }
    DistanceBounds bounds{};
    const auto usual = [](double value) {
        return value > -1e5 && value < 1e5;
    };
    bounds.triggerCount = evaluator.distanceTriggerCount;
    bounds.anySlot =
            evaluator.values[0] == 0.0 && evaluator.values[3] < 0.0 ? 1u : 0u;
    const experimental::TriggerGroups grouped = experimental::TriggerGroups::Of(
            evaluator.distanceTriggers, 3u, bounds.triggerCount);
    bounds.groupCount = static_cast<std::uint32_t>(grouped.firsts.size() - 1u);
    std::vector<DistanceGroupBounds> groups(bounds.groupCount);
    std::vector<DistanceTriggerBounds> triggers(bounds.triggerCount);
    std::vector<DistanceTriangleBounds> triangles;
    for (std::uint32_t at = 0u; at < bounds.triggerCount; ++at) {
        const std::uint32_t i = grouped.order[at];
        const double *trigger = evaluator.distanceTriggers[i];
        if (evaluator.distanceTriggerMotions[i] != 0u) return {};
        for (int k = 0; k < 9; ++k) {
            if (!usual(trigger[k])) return {};
        }
        DistanceTriggerBounds &own = triggers[at];
        own.trigger = i;
        own.slot = trigger[0] < 0.0 ? -1 : static_cast<std::int32_t>(trigger[0]);
        own.first = static_cast<std::uint32_t>(trigger[1]);
        own.count = static_cast<std::uint32_t>(trigger[2]);
        double farthest = 0.0;
        for (int k = 0; k < 3; ++k) {
            own.lower[k] = static_cast<float>(trigger[3 + k]);
            own.upper[k] = static_cast<float>(trigger[6 + k]);
            farthest = std::fmax(farthest, std::fmax(std::fabs(trigger[3 + k]),
                                                     std::fabs(trigger[6 + k])));
        }
        own.room = static_cast<float>(2e-3 + 4e-6 * farthest);
        if (own.first + own.count > evaluator.distanceTriangleCount) return {};
        const std::uint32_t firstTriangle = own.first;
        own.first = static_cast<std::uint32_t>(triangles.size());
        for (std::uint32_t t = firstTriangle; t < firstTriangle + own.count; ++t) {
            const double *corners = evaluator.distanceTriangles[t];
            DistanceTriangleBounds &triangle = triangles.emplace_back();
            double sides[2][3];
            double longest = 0.0;
            for (int k = 0; k < 3; ++k) {
                const double a = corners[k];
                const double b = corners[3 + k];
                const double c = corners[6 + k];
                const double low = std::fmin(std::fmin(a, b), c);
                const double high = std::fmax(std::fmax(a, b), c);
                if (!(low >= trigger[3 + k] && high <= trigger[6 + k])) {
                    return {};
                }
                triangle.lower[k] = static_cast<float>(low);
                triangle.upper[k] = static_cast<float>(high);
                sides[0][k] = b - a;
                sides[1][k] = c - a;
                longest = std::fmax(longest, high - low);
            }
            const double normal[3] = {
                    sides[0][1] * sides[1][2] - sides[0][2] * sides[1][1],
                    sides[0][2] * sides[1][0] - sides[0][0] * sides[1][2],
                    sides[0][0] * sides[1][1] - sides[0][1] * sides[1][0]};
            const double length =
                    std::sqrt(normal[0] * normal[0] + normal[1] * normal[1] +
                              normal[2] * normal[2]);
            // (a sliver's side is not sure in double precision either)
            for (int k = 0; k < 3; ++k) triangle.normal[k] = 0.0f;
            triangle.offset = 0.0f;
            if (length > 1e-6 &&
                length > 1e-6 * longest * longest * std::fmax(longest, 1.0)) {
                double offset = 0.0;
                for (int k = 0; k < 3; ++k) {
                    triangle.normal[k] = static_cast<float>(normal[k] / length);
                    offset += normal[k] / length * corners[k];
                }
                triangle.offset = static_cast<float>(offset);
            }
        }
    }
    for (std::uint32_t g = 0u; g < bounds.groupCount; ++g) {
        DistanceGroupBounds &group = groups[g];
        group.first = grouped.firsts[g];
        group.count = grouped.firsts[g + 1u] - group.first;
        for (int k = 0; k < 3; ++k) {
            group.lower[k] = INFINITY;
            group.upper[k] = -INFINITY;
        }
        for (std::uint32_t at = group.first; at < group.first + group.count; ++at) {
            for (int k = 0; k < 3; ++k) {
                group.lower[k] = std::fmin(group.lower[k], triggers[at].lower[k]);
                group.upper[k] = std::fmax(group.upper[k], triggers[at].upper[k]);
            }
            group.room = std::fmax(group.room, triggers[at].room);
        }
    }
    bounds.triangleCount = static_cast<std::uint32_t>(triangles.size());
    std::vector<unsigned char> packed(sizeof(bounds));
    std::memcpy(packed.data(), &bounds, sizeof(bounds));
    const auto append = [&](const auto &rows) {
        const auto *const bytes = reinterpret_cast<const unsigned char *>(rows.data());
        packed.insert(packed.end(), bytes, bytes + rows.size() * sizeof(rows[0]));
    };
    append(groups);
    append(triggers);
    append(triangles);
    return packed;
}

// From a box (of one point, or more) to another.
__device__ __forceinline__ float BoxGap(
        const float *lower, const float *upper,
        const float *otherLower, const float *otherUpper) {
    const float x = fmaxf(fmaxf(otherLower[0] - upper[0], lower[0] - otherUpper[0]), 0.0f);
    const float y = fmaxf(fmaxf(otherLower[1] - upper[1], lower[1] - otherUpper[1]), 0.0f);
    const float z = fmaxf(fmaxf(otherLower[2] - upper[2], lower[2] - otherUpper[2]), 0.0f);
    return sqrtf(x * x + y * y + z * z);
}

// Not below `value` once rounded.
__device__ __forceinline__ float RoundedUp(double value) {
    const float rounded = static_cast<float>(value < -1e6 ? -1e6 : value);
    return rounded + fabsf(rounded) * 1e-6f + 1e-6f;
}

// DistanceAtCheck where that is below `cutoff`, else a number not below it.
__device__ __noinline__ double DistanceAtCheckWithin(
        const HipSearchEvaluatorConfiguration &evaluator,
        const DistanceBounds &bounds,
        const HipPackedStaticConfigurationHeader *configuration,
        const HipCheckpointSlots &passed,
        const HipCandidatePhysicsState &candidate,
        double cutoff) {
    using namespace distance_target;
    constexpr float Less = 1.0f - 1e-5f;
    constexpr float More = 1.0f + 1e-5f;
    const HipVehicleCollisionShape *shapes =
            hip::tuning::Section<HipVehicleCollisionShape>(
                    configuration, configuration->collisionShapes);
    const GmIso4 body = hip::collision::detail::BodyPose(candidate.body);
    const ShapesOfCar car = CarShapes(evaluator, candidate.raceClips.car);
    const GmVec3 &carScale = candidate.raceClips.carScale;
    const bool upright =
            carScale.x > 0.0f && carScale.y > 0.0f && carScale.z > 0.0f;
    float centers[HipSearchMaximumDistanceShapes][3];
    float reach[HipSearchMaximumDistanceShapes];
    float lower[3] = {INFINITY, INFINITY, INFINITY};
    float upper[3] = {-INFINITY, -INFINITY, -INFINITY};
    float farthest = 0.0f;
    for (std::uint32_t s = 0u; s < car.count; ++s) {
        const GmVec3 center = hip::collision::detail::ShapeWorldPose(
                car.sources[s], shapes, candidate, body).translation;
        const GmVec3 &size = shapes[car.sources[s]].localBounds.halfExtents;
        centers[s][0] = center.x;
        centers[s][1] = center.y;
        centers[s][2] = center.z;
        for (std::uint32_t k = 0u; k < 3u; ++k) {
            lower[k] = fminf(lower[k], centers[s][k]);
            upper[k] = fmaxf(upper[k], centers[s][k]);
        }
        // (no bound for a shape as thin as that)
        reach[s] = size.x >= 1e-3f && size.y >= 1e-3f && size.z >= 1e-3f
                ? fmaxf(fmaxf(size.x, size.y), size.z) : INFINITY;
        farthest = fmaxf(farthest, reach[s]);
    }
    const DistanceTriggerBounds *const triggers = bounds.Triggers();
    const DistanceTriangleBounds *const triangles = bounds.Triangles();
    bool open = false;
    if (bounds.anySlot != 0u) {
        for (std::uint32_t i = 0u; i < bounds.triggerCount; ++i) {
            open = open || triggers[i].slot < 0 ||
                    !SlotPassed(passed, static_cast<std::uint32_t>(
                                                triggers[i].slot));
        }
    }

    double best = 1e300;
    float bound = RoundedUp(cutoff);
    // (one loop for groups and triggers: the threads measure together)
    std::uint32_t group = 0u;
    for (std::uint32_t i = 0u; i < bounds.triggerCount; ++i) {
        for (; group < bounds.groupCount && bounds.Groups()[group].first == i; ++group) {
            const DistanceGroupBounds &around = bounds.Groups()[group];
            if (bounds.groupCount == 1u ||
                BoxGap(lower, upper, around.lower, around.upper) * Less -
                                farthest - around.room < bound) {
                ++group;
                break;
            }
            i += around.count;
        }
        if (i == bounds.triggerCount) break;
        const DistanceTriggerBounds &trigger = triggers[i];
        if (open && trigger.slot >= 0 &&
            SlotPassed(passed, static_cast<std::uint32_t>(trigger.slot))) {
            continue;
        }
        const float room = trigger.room;
        if (BoxGap(lower, upper, trigger.lower, trigger.upper) * Less -
                    farthest - room >= bound) {
            continue;
        }
        // The nearest shape's centre to the trigger's box, less its radius.
        float least = INFINITY;
        float most = INFINITY;
        for (std::uint32_t s = 0u; s < car.count; ++s) {
            const float gap = BoxGap(centers[s], centers[s],
                                     trigger.lower, trigger.upper);
            least = fminf(least, gap * Less - reach[s] - room);
            most = reach[s] == INFINITY
                    ? most : fminf(most, gap * More - reach[s] + room);
        }
        if (least >= bound) continue;
        const TriggerPlace place{evaluator.distanceTriggers[trigger.trigger],
                                 evaluator.distanceTriangles, {}};
        const auto firstTriangle = static_cast<std::uint32_t>(place.trigger[1]);
        double straight = 1e300;
        for (std::uint32_t s = 0u; s < car.count; ++s) {
            if (BoxGap(centers[s], centers[s], trigger.lower, trigger.upper) *
                                Less - reach[s] - room > most) {
                continue;
            }
            const GmVec3 &size =
                    shapes[car.sources[s]].localBounds.halfExtents;
            straight = fmin(straight,
                            place.BoxDistance(centers[s][0], centers[s][1],
                                              centers[s][2]) -
                                    fmax(fmax(size.x, size.y), size.z));
        }
        if (!(straight > 4.0)) {
            straight = 1e300;
            const std::uint32_t pairs = trigger.count * car.count;
            // (INFINITY: surely behind the triangle)
            const auto atLeast = [&](std::uint32_t pair) {
                const std::uint32_t s = pair / trigger.count;
                const DistanceTriangleBounds &triangle =
                        triangles[trigger.first + pair - s * trigger.count];
                const float *c = centers[s];
                const float height = triangle.normal[0] * c[0] +
                        triangle.normal[1] * c[1] +
                        triangle.normal[2] * c[2] - triangle.offset;
                if (upright && height < -room && reach[s] != INFINITY) {
                    return INFINITY;
                }
                return fmaxf(fabsf(height),
                             BoxGap(c, c, triangle.lower, triangle.upper)) *
                        Less - reach[s] - room;
            };
            std::uint32_t nearest = 0u;
            float nearestLeast = INFINITY;
            for (std::uint32_t pair = 0u; pair < pairs; ++pair) {
                const float distance = atLeast(pair);
                if (distance < nearestLeast) {
                    nearestLeast = distance;
                    nearest = pair;
                }
            }
            float pairBound = bound;
            std::uint32_t pair = nearestLeast < pairBound ? nearest : pairs;
            // (the threads each look for their next pair, then measure)
            for (std::uint32_t next = 0u; pair < pairs;) {
                const std::uint32_t s = pair / trigger.count;
                const std::uint32_t t =
                        firstTriangle + pair - s * trigger.count;
                const GmIso4 world = hip::collision::detail::ShapeWorldPose(
                        car.sources[s], shapes, candidate, body);
                const GmVec3 &size =
                        shapes[car.sources[s]].localBounds.halfExtents;
                straight = fmin(straight, PosedShapeDistance(world, size, place, t));
                pairBound = fminf(pairBound, RoundedUp(straight));
                for (pair = pairs; next < pairs; ++next) {
                    if (next != nearest && atLeast(next) < pairBound) {
                        pair = next++;
                        break;
                    }
                }
            }
        }
        if (!(straight < fmin(cutoff, best))) continue;
        // (the way around walls is never shorter than straight)
        best = fmin(best,
                    evaluator.aroundWalls == nullptr
                            ? straight
                            : AroundDistance(
                                      evaluator, car, trigger.trigger, straight,
                                      {candidate.body.current.position.x,
                                       candidate.body.current.position.y,
                                       candidate.body.current.position.z},
                                      candidate.body.current.rotationQuat,
                                      carScale));
        bound = fminf(bound, RoundedUp(best));
    }
    return best;
}

// How near the Distance target's measure must be at this tick's contact
// checks to change anything: nearer than the candidate has been, and better
// than the incumbent. (A tie with the incumbent is won by fewer inputs.)
__device__ double DistanceCutoff(
        const HipSearchEvaluatorConfiguration &evaluator,
        const HipCandidatePhysicsState &state,
        const DeviceSample &localBest, const DeviceSample &incumbent) {
    const ReplayRaceProgress &progress = state.race.progress;
    const double events =
            distance_target::EventsBeforeTarget(evaluator, progress);
    // (a tick that takes a checkpoint or finishes a lap is measured at its
    // end, except where a lap has no checkpoint that must be taken)
    if (events != 0.0 &&
        (progress.requiredCheckpointCount == 0u ||
         state.race.replayPlayMode ==
                 static_cast<std::uint32_t>(EChallengePlayMode::Shortcut))) {
        return 1e300;
    }
    // (as EvaluateState's score; scores there are 1.2e-4 apart)
    const double before = 1e12 + events * 1e6;
    double cutoff = 1e300;
    if (localBest.valid) cutoff = localBest.score - before;
    if (incumbent.valid) {
        cutoff = fmin(cutoff, incumbent.score - before + 1e-3);
    }
    return cutoff;
}

// Between which numbers DistanceAtCheck is, in single precision: for telling
// one check from another. least: or no less than `limit`, where that is
// lower. most INFINITY: not known (then least is -INFINITY), or no trigger face
// that the car surely looks at.
struct DistanceBetween {
    float least, most;
};
__device__ __noinline__ DistanceBetween DistanceRoughlyAtCheck(
        const HipSearchEvaluatorConfiguration &evaluator,
        const DistanceBounds &bounds,
        const HipPackedStaticConfigurationHeader *configuration,
        const HipCheckpointSlots &passed,
        const HipCandidatePhysicsState &candidate,
        float limit) {
    using namespace distance_target;
    namespace metric = ::forevervalidator::experimental::car_trigger_distance;
    constexpr float Less = 1.0f - 1e-5f;
    constexpr float More = 1.0f + 1e-5f;
    // (not INFINITY: MSVC spells it as a double too large for a float, which no constant may be)
    constexpr float Endless = std::numeric_limits<float>::infinity();
    constexpr DistanceBetween Unknown{-Endless, Endless};
    const HipVehicleCollisionShape *shapes =
            hip::tuning::Section<HipVehicleCollisionShape>(
                    configuration, configuration->collisionShapes);
    const GmIso4 body = hip::collision::detail::BodyPose(candidate.body);
    const ShapesOfCar car = CarShapes(evaluator, candidate.raceClips.car);
    const GmVec3 &carScale = candidate.raceClips.carScale;
    if (!(carScale.x > 0.0f && carScale.y > 0.0f && carScale.z > 0.0f)) return Unknown;
    float centers[HipSearchMaximumDistanceShapes][3];
    float reach[HipSearchMaximumDistanceShapes];
    float lower[3] = {INFINITY, INFINITY, INFINITY};
    float upper[3] = {-INFINITY, -INFINITY, -INFINITY};
    float farthest = 0.0f;
    for (std::uint32_t s = 0u; s < car.count; ++s) {
        const GmVec3 center = hip::collision::detail::ShapeWorldPose(
                car.sources[s], shapes, candidate, body).translation;
        const GmVec3 &size = shapes[car.sources[s]].localBounds.halfExtents;
        if (!(size.x >= 1e-3f && size.y >= 1e-3f && size.z >= 1e-3f)) return Unknown;
        centers[s][0] = center.x;
        centers[s][1] = center.y;
        centers[s][2] = center.z;
        for (std::uint32_t k = 0u; k < 3u; ++k) {
            lower[k] = fminf(lower[k], centers[s][k]);
            upper[k] = fmaxf(upper[k], centers[s][k]);
        }
        reach[s] = fmaxf(fmaxf(size.x, size.y), size.z);
        farthest = fmaxf(farthest, reach[s]);
    }
    const DistanceTriggerBounds *const triggers = bounds.Triggers();
    const DistanceTriangleBounds *const triangles = bounds.Triangles();
    bool open = false;
    if (bounds.anySlot != 0u) {
        for (std::uint32_t i = 0u; i < bounds.triggerCount; ++i) {
            open = open || triggers[i].slot < 0 ||
                    !SlotPassed(passed, static_cast<std::uint32_t>(
                                                triggers[i].slot));
        }
    }
    DistanceBetween found{limit, INFINITY};
    std::uint32_t group = 0u;
    for (std::uint32_t i = 0u; i < bounds.triggerCount; ++i) {
        const float bound = fminf(limit, found.most);
        for (; group < bounds.groupCount && bounds.Groups()[group].first == i; ++group) {
            const DistanceGroupBounds &around = bounds.Groups()[group];
            if (bounds.groupCount == 1u ||
                BoxGap(lower, upper, around.lower, around.upper) * Less -
                                farthest - around.room < bound) {
                ++group;
                break;
            }
            i += around.count;
        }
        if (i == bounds.triggerCount) break;
        const DistanceTriggerBounds &trigger = triggers[i];
        if (open && trigger.slot >= 0 &&
            SlotPassed(passed, static_cast<std::uint32_t>(trigger.slot))) {
            continue;
        }
        const float room = trigger.room;
        if (BoxGap(lower, upper, trigger.lower, trigger.upper) * Less -
                    farthest - room >= bound) {
            continue;
        }
        // Far from it, the way to its box counts.
        DistanceBetween box{INFINITY, INFINITY};
        for (std::uint32_t s = 0u; s < car.count; ++s) {
            const float gap = BoxGap(centers[s], centers[s],
                                     trigger.lower, trigger.upper);
            box.least = fminf(box.least, gap * Less - reach[s] - room);
            box.most = fminf(box.most, gap * More - reach[s] + room);
        }
        if (box.least >= bound) continue;
        if (box.least > 4.0f) {
            found.least = fminf(found.least, box.least);
            found.most = fminf(found.most, box.most);
            continue;
        }
        const HipSearchRoughTrigger &small = evaluator.distanceRoughTriggers[trigger.trigger];
        if (box.most >= 4.0f || small.isRough == 0u) return Unknown;
        const auto firstTriangle = static_cast<std::uint32_t>(
                evaluator.distanceTriggers[trigger.trigger][1]);
        const std::uint32_t pairs = trigger.count * car.count;
        const auto next = [&](std::uint32_t pair) {   // (the threads each look for their next pair, then measure)
            for (; pair < pairs; ++pair) {
                const std::uint32_t s = pair / trigger.count;
                const DistanceTriangleBounds &triangle =
                        triangles[trigger.first + pair - s * trigger.count];
                const float *c = centers[s];
                const float height = triangle.normal[0] * c[0] +
                        triangle.normal[1] * c[1] +
                        triangle.normal[2] * c[2] - triangle.offset;
                if (height < -room) continue;   // (surely behind it)
                if (fmaxf(fabsf(height), BoxGap(c, c, triangle.lower, triangle.upper)) *
                                Less - reach[s] - room < fminf(limit, found.most)) {
                    break;
                }
            }
            return pair;
        };
        for (std::uint32_t pair = next(0u); pair < pairs; pair = next(pair + 1u)) {
            const std::uint32_t s = pair / trigger.count;
            const GmIso4 world = hip::collision::detail::ShapeWorldPose(
                    car.sources[s], shapes, candidate, body);
            const GmVec3 &size = shapes[car.sources[s]].localBounds.halfExtents;
            const auto axis = [](const GmVec3 &of) -> metric::RoughVec { return {of.x, of.y, of.z}; };
            const metric::RoughShape shape = metric::MakeRoughShape(
                    {world.translation.x - small.place[0], world.translation.y - small.place[1],
                     world.translation.z - small.place[2]},
                    axis(world.rotation.basisX), axis(world.rotation.basisY),
                    axis(world.rotation.basisZ), axis(size));
            const float *const corners = evaluator.distanceRoughTriangles[
                    firstTriangle + pair - s * trigger.count];
            const metric::RoughDistance about = metric::MeasureRoughly(
                    shape, {corners[0], corners[1], corners[2]},
                    {corners[3], corners[4], corners[5]}, {corners[6], corners[7], corners[8]});
            if (about.isBehind) continue;
            if (!(about.error < 1.0f)) return Unknown;
            found.least = fminf(found.least, about.metres - about.error);
            if (about.isInFront) found.most = fminf(found.most, about.metres + about.error);
        }
    }
    return found;
}

// While a car drives towards its target nearly every check is its nearest so
// far, and the exact distance of all but the last of these is never asked for
// again. So the search core keeps where the car was at the nearest one, tells
// the next ones from it in single precision, and measures it once, when the
// attempt's best is wanted. Checks that are too close to tell are measured
// then and there: the best is the same one, with the same bits.
struct DistancePlace {
    GmVec3 position;
    GmQuat rotationQuat;
    GmMat3 rotation;
    float wheels[4];

    __device__ __forceinline__ void Take(const HipCandidatePhysicsState &from) {
        position = from.body.current.position;
        rotationQuat = from.body.current.rotationQuat;
        rotation = from.body.current.rotation;
        for (std::uint32_t w = 0u; w < 4u; ++w) wheels[w] = from.vehicle.wheels.values[w].currentPose.translation.y;
    }
    __device__ __forceinline__ void Put(HipCandidatePhysicsState &to) const {
        to.body.current.position = position;
        to.body.current.rotationQuat = rotationQuat;
        to.body.current.rotation = rotation;
        for (std::uint32_t w = 0u; w < 4u; ++w) to.vehicle.wheels.values[w].currentPose.translation.y = wheels[w];
    }
};
struct DistanceLater {
    bool there = false;
    bool known = false;   // the exact one is 'value'
    float least = 0.0f, most = 0.0f;
    double value = 0.0;
    std::uint32_t evaluationTick = 0u;
    std::int64_t timeMs = 0;
    DistancePlace place;
};
struct DistancesLater {
    DistanceLater kept;   // the attempt's best so far, better than its best sample
    DistanceLater here;   // the present tick's nearest, better than all of them
};

// The Distance target's nearest at each of a tick's contact checks, with the
// slots taken before the tick (the kernel measures at the tick's end
// instead when the tick takes one).
struct DistanceCheckObserver {
    const HipSearchEvaluatorConfiguration *evaluator = nullptr;   // null: none
    const HipPackedStaticConfigurationHeader *configuration = nullptr;
    const HipCheckpointSlots *passed = nullptr;
    double *nearest = nullptr;
    std::uint32_t *checks = nullptr;
    // (null: every check in double precision)
    const DistanceBounds *bounds = nullptr;
    // From this on a distance changes nothing (DistanceCutoff).
    double cutoff = 1e300;

    __device__ void operator()(const HipCandidatePhysicsState &candidate) const {
        if (evaluator == nullptr) return;
        ++*checks;
        if (bounds == nullptr) {
            *nearest = fmin(*nearest, DistanceAtCheck(*evaluator, configuration, *passed, candidate));
        } else if (cutoff > -1e6) {
            const double distance = DistanceAtCheckWithin(
                    *evaluator, *bounds, configuration, *passed, candidate,
                    fmin(cutoff, *nearest));
            if (distance < cutoff) *nearest = fmin(*nearest, distance);
        }
    }

    // The exact distance of a check that waited for it. place: where the car
    // is now, and will be again.
    __device__ double Settle(HipCandidatePhysicsState &candidate, const DistanceLater &one) const {
        if (one.known) return one.value;
        DistancePlace now;
        now.Take(candidate);
        one.place.Put(candidate);
        const double distance = DistanceAtCheckWithin(
                *evaluator, *bounds, configuration, *passed, candidate,
                static_cast<double>(one.most) + 1.0);
        now.Put(candidate);
        return distance;
    }
    // operator(), with what can wait left for later.
    __device__ __noinline__ void Look(HipCandidatePhysicsState &candidate, DistancesLater &later) const {
        ++*checks;
        if (!(cutoff > -1e6)) return;
        const auto limit = [&]() {   // (as DistanceCutoff has it from a sample)
            if (!later.kept.there || !later.kept.known) return cutoff;
            const double before = 1e12 + distance_target::EventsBeforeTarget(*evaluator, candidate.race.progress) * 1e6;
            return fmin(cutoff, (before + later.kept.value) - before);
        };
        const double nearestYet = fmin(limit(), *nearest);
        float most = nearestYet > 1e30 ? INFINITY : RoundedUp(nearestYet);
        float least = nearestYet > 1e30 ? INFINITY : -RoundedUp(-nearestYet);
        const auto include = [&](const DistanceLater &one) {
            if (!one.there || one.known) return;
            most = fminf(most, one.most);
            least = fminf(least, one.least);
        };
        include(later.kept);
        include(later.here);
        const DistanceBetween found = DistanceRoughlyAtCheck(
                *evaluator, *bounds, configuration, *passed, candidate, most);
        if (found.least >= most) return;
        // (scores are 1.2e-4 apart)
        if (found.most + fabsf(found.most) * 1e-6f + 5e-4f < least) {
            later.here.there = true;
            later.here.known = false;
            later.here.least = found.least;
            later.here.most = found.most;
            later.here.place.Take(candidate);
            return;
        }
        if (later.here.there) {
            *nearest = fmin(*nearest, Settle(candidate, later.here));
            later.here.there = false;
        } else if (later.kept.there && !later.kept.known && !(*nearest < static_cast<double>(later.kept.least))) {
            later.kept.value = Settle(candidate, later.kept);
            later.kept.known = true;
        }
        const double most2 = limit();
        const double distance = DistanceAtCheckWithin(
                *evaluator, *bounds, configuration, *passed, candidate,
                fmin(most2, *nearest));
        if (distance < most2) *nearest = fmin(*nearest, distance);
    }
};

__device__ inline bool SameSlots(const HipCheckpointSlots &a, const HipCheckpointSlots &b) {
    for (std::size_t word = 0u; word < HipCheckpointSlots::WordCount; ++word) {
        if (a.words[word] != b.words[word]) return false;
    }
    return true;
}


// A candidate's tick loop between two launches of a sliced simulation (each
// launch runs every candidate on from where it stopped, for a limited time,
// so that no launch holds the GPU long: the display shares it). Word 0 says
// how far the candidate is (ResumeOver ...); the loop's values follow, its next tick
// first, word w of a slot at words[w * stride + slot] (neighbouring
// candidates' words side by side).
constexpr std::uint32_t ResumePaused = 0u;
constexpr std::uint32_t ResumeOver = 1u;
// (any other: not begun)
constexpr int ResumeNotBegunByte = 2;
template <bool Saving>
class ResumeRecord {
public:
    __device__ ResumeRecord(
            std::uint32_t *words, std::uint32_t stride, std::uint32_t slot,
            std::uint32_t next = 1u)
        : words_(words), stride_(stride), slot_(slot), next_(next) {}

    template <typename T>
    __device__ void Transfer(T &value) {
        static_assert(std::is_trivially_copyable_v<T>);
        unsigned char *bytes = reinterpret_cast<unsigned char *>(&value);
        constexpr std::uint32_t FullWords =
                static_cast<std::uint32_t>(sizeof(T) / 4u);
        for (std::uint32_t index = 0u; index < FullWords; ++index) {
            TransferBytes(bytes + 4u * index, 4u);
        }
        if constexpr (sizeof(T) % 4u != 0u) {
            TransferBytes(bytes + 4u * FullWords, sizeof(T) % 4u);
        }
    }

private:
    __device__ void TransferBytes(unsigned char *bytes, std::uint32_t count) {
        std::uint32_t &word =
                words_[static_cast<std::size_t>(next_++) * stride_ + slot_];
        if constexpr (Saving) {
            std::uint32_t value = 0u;
            memcpy(&value, bytes, count);
            word = value;
        } else {
            const std::uint32_t value = word;
            memcpy(bytes, &value, count);
        }
    }

    std::uint32_t *words_;
    std::uint32_t stride_;
    std::uint32_t slot_;
    std::uint32_t next_;
};

// The core's records (CoreArguments): word 0 of all of them first, then each record's words together, word w at [w]: the cars of a
// warp are neighbours on the map, and their records lie anywhere.
__device__ __forceinline__ std::uint32_t *CoreRecordAt(std::uint32_t *words, std::uint32_t lanes, std::uint32_t recordWords, std::uint32_t lane) {
    return words + lanes + static_cast<std::size_t>(lane) * recordWords;
}

using hip::SliceTimer;

template <typename T>
constexpr std::uint32_t ResumeWords() {
    return static_cast<std::uint32_t>((sizeof(T) + 3u) / 4u);
}

// A candidate's state, all of it.
// Its stunts come last in the record, so that all else has its place without
// them too (the core's records).
template <typename Record>
__device__ void TransferSearchStunts(Record &, HipCandidatePhysicsState &) {}

template <typename Record>
__device__ void TransferSearchStunts(
        Record &record, HipSearchStuntState &state) {
    record.Transfer(state.stunts);
    record.Transfer(state.stuntEvents.count);
}

template <typename State>
constexpr std::uint32_t SearchStateResumeWords() {
    if constexpr (std::is_same_v<State, HipSearchStuntState>) {
        return ResumeWords<HipCandidatePhysicsState>() +
                ResumeWords<HipStuntState>() + 1u;
    } else {
        return ResumeWords<State>();
    }
}

static_assert(std::is_trivially_copyable_v<CandidateInputCursor>);

// SimulateSearchCandidatesKernel's tick loop: the state, then the rest in
// this order (TransferSimulationLoop). Not what the scratch memory keeps from
// tick to tick: that only saves work, and another candidate has it by then.
template <typename State>
constexpr std::uint32_t SimulationResumeWords() {
    return 1u + SearchStateResumeWords<State>() +
            ResumeWords<CandidateInputCursor>() +
            ResumeWords<HipSearchInputEvent>() +
            ResumeWords<DeviceControlState>() +
            ResumeWords<DeviceSample>() + ResumeWords<experimental::VelocityHold>() + 3u;
}

template <typename Record, typename State>
__device__ void TransferSimulationLoop(
        Record &record,
        std::uint32_t &tickIndex,
        State &state,
        CandidateInputCursor &inputCursor,
        HipSearchInputEvent &nextEvent,
        bool &hasNextEvent,
        DeviceControlState &controlState,
        DeviceSample &localBest,
        std::uint32_t &evaluationIndex,
        bool &evaluatorReported,
        std::uint32_t &windowsMet,
        bool &targetDone,
        experimental::VelocityHold &velocityHold) {
    record.Transfer(tickIndex);
    record.Transfer(static_cast<HipCandidatePhysicsState &>(state));
    record.Transfer(inputCursor);
    record.Transfer(nextEvent);
    record.Transfer(controlState);
    record.Transfer(localBest);
    record.Transfer(velocityHold);
    record.Transfer(evaluationIndex);
    // (with the conditions' windowed rules: the `once` ones met, bits 8 on)
    std::uint32_t flags =
            (hasNextEvent ? 1u : 0u) | (evaluatorReported ? 2u : 0u) | (targetDone ? 4u : 0u) |
            ((windowsMet & 0xffffu) << 8u);
    record.Transfer(flags);
    hasNextEvent = (flags & 1u) != 0u;
    evaluatorReported = (flags & 2u) != 0u;
    targetDone = (flags & 4u) != 0u;
    windowsMet = (flags >> 8u) & 0xffffu;
    TransferSearchStunts(record, state);
}

// CaptureSearchWinnerStateKernel's: its state is the captured one.
constexpr std::uint32_t CaptureResumeWords() {
    return 1u +
            ResumeWords<hip::collision::HipCollisionSearchScratch>() +
            ResumeWords<CandidateInputCursor>() +
            ResumeWords<HipSearchInputEvent>() +
            ResumeWords<DeviceControlState>() + 2u;
}

template <typename Record>
__device__ void TransferCaptureLoop(
        Record &record,
        std::uint32_t &tickIndex,
        hip::collision::HipCollisionSearchScratch &scratch,
        CandidateInputCursor &inputCursor,
        HipSearchInputEvent &nextEvent,
        bool &hasNextEvent,
        DeviceControlState &controlState) {
    record.Transfer(tickIndex);
    record.Transfer(scratch);
    record.Transfer(inputCursor);
    record.Transfer(nextEvent);
    record.Transfer(controlState);
    std::uint32_t flags = hasNextEvent ? 1u : 0u;
    record.Transfer(flags);
    hasNextEvent = flags != 0u;
}

// A candidate's state before it is made: from the branch, or for a resumed
// candidate from its record alone (not copying the branch's first).
template <typename State>
union SearchStateStorage {
    __device__ SearchStateStorage() {}
    State value;
};

// (what a map without scripts has no use for)
struct NoSearchStateStorage {};

// (into its place: a copy on the way is 4 KB more of every thread's stack, and the driver keeps a stack for all that the card can hold)
template <typename State, bool SimulateStunts>
__device__ void LoadSearchState(
        State &state,
        const HipCandidateState *branchState) {
    hip::race::CopyWhole(static_cast<const HipCandidatePhysicsState &>(*branchState), static_cast<HipCandidatePhysicsState &>(state));
    if constexpr (SimulateStunts) {
        hip::race::CopyWhole(branchState->stunts, state.stunts);
        state.stuntEvents = {branchState->stuntEvents.count};
    }
}

// Between the winner's state while it is driven and the captured one, which
// has the stunt events from the start.
__device__ void LoadCaptureState(HipCandidateState &captured, HipCaptureState &state) {
    hip::race::CopyWhole(static_cast<const HipCandidatePhysicsState &>(captured), static_cast<HipCandidatePhysicsState &>(state));
    hip::race::CopyWhole(captured.vehiclePassthrough, state.vehiclePassthrough);
    hip::race::CopyWhole(captured.stunts, state.stunts);
    state.stuntEvents = {captured.stuntEvents.count, captured.stuntEvents.values};
}

__device__ void StoreCaptureState(
        const HipCaptureState &state, HipCandidateState &captured) {
    hip::race::CopyWhole(static_cast<const HipCandidatePhysicsState &>(state), static_cast<HipCandidatePhysicsState &>(captured));
    hip::race::CopyWhole(state.vehiclePassthrough, captured.vehiclePassthrough);
    hip::race::CopyWhole(state.stunts, captured.stunts);
    captured.stuntEvents.count = state.stuntEvents.count;
}

// The present kernel runs for the core's rare ticks when all cars had their turn, in every so many-th round of turns or when one
// car in so many waits for it.
#if !defined(FOREVERVALIDATOR_CORE_COLD_ROUNDS)
#define FOREVERVALIDATOR_CORE_COLD_ROUNDS 3u
#endif
#if !defined(FOREVERVALIDATOR_CORE_COLD_SHARE)
#define FOREVERVALIDATOR_CORE_COLD_SHARE 16
#endif
// With the core, scratch memory for the present kernel is there for one in so many of the blocks that the GPU runs at once.
#if !defined(FOREVERVALIDATOR_CORE_SCRATCH_SHARE)
#define FOREVERVALIDATOR_CORE_SCRATCH_SHARE 4u
#endif
// How many cars a round of turns is for, in halves of what the card drives at once: those that are least far in the race (and
// a quarter of all at the least). 3: x1.09 on a RTX 5060 against rounds for all; 2: x1.08, 4: x1.05, 1: x0.97.
#if !defined(FOREVERVALIDATOR_CORE_ABREAST)
#define FOREVERVALIDATOR_CORE_ABREAST 3u
#endif
// How many it takes to a warp, at the most.
#if !defined(FOREVERVALIDATOR_CORE_COLD_CARS)
#define FOREVERVALIDATOR_CORE_COLD_CARS 4u
#endif

// The blocks of a batch's candidates, taken one after the other by the
// launch's blocks, of which the GPU runs all at once. The candidates that a
// slice's end stops are put into groups anew for the next one
// (GroupKey), whose first launch blocks go on with them; the others, and
// each that is done with its own, take the next. So every slice fills the
// GPU, whatever the batch's size; the candidates with the most ticks to run
// (those that begin first, see StartKeys) are over before the last are taken,
// which leaves few to run alone in the end; and the scratch memory and the
// records between two slices are one lane's of the GPU instead of one
// candidate's.
struct CandidatePool {
    // how many were taken
    std::uint32_t *taken = nullptr;
    // (0: no pool, each block of the launch has its own)
    std::uint32_t blocks = 0u;
    std::uint32_t resumeStride = 0u;
    // Whose record each worker goes on with (UINT32_MAX: none), and the lane
    // that each record is of.
    const std::uint32_t *order = nullptr;
    const std::uint32_t *lanes = nullptr;
    // For the next slice: the records, their lanes and keys (UINT32_MAX: no
    // record).
    std::uint32_t *nextWords = nullptr;
    std::uint32_t *nextLanes = nullptr;
    std::uint32_t *nextKeys = nullptr;
    std::uint32_t recordWords = 0u;   // not 0: the core's records (CoreRecordAt), resumeStride of them
    // Not null: only the candidates that the core kernel left to this one
    // (CoreArguments), how many and then which, and each lane's candidate.
    const std::uint32_t *cold = nullptr;
    const std::uint32_t *who = nullptr;
    // The core's round of turns (CoreArguments). Fewer than coldLeast wait for a later one, as long as the core has others to go on with.
    const std::uint32_t *coreTurns = nullptr, *coreGoesOn = nullptr, *coreRounds = nullptr;
    const std::uint32_t *coreWarps = nullptr;
    std::uint32_t coldLeast = 0u, coldCars = 0u;   // (coldCars: so many to a warp at the most)
};

// The order that groups of 32 are made in between two slices: cars that take
// the same number of steps in a tick, and are near each other. They meet the
// same ground, so that what one of the 32 has to do most others have too.
// It changes no result.
__device__ std::uint32_t GroupKey(const HipCandidatePhysicsState &state) {
    const auto &body = state.body.current;
    const auto length = [](const GmVec3 &v) {
        return sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
    };
    const float steps = (length(body.linearSpeed) + length(body.angularSpeed)) *
            0.01f / state.body.parameters.maxStepDistance;
    // (also for one that is nowhere)
    std::uint32_t key = steps > 0.0f
            ? (steps < 14.0f ? static_cast<std::uint32_t>(steps) : 14u) : 0u;
    // in eighths of a metre, bit by bit in turn; places 2 km apart are one
    const auto place = [](float value) {
        const float eighths = value * 8.0f;
        return eighths > -1e9f && eighths < 1e9f
                ? static_cast<std::uint32_t>(
                          static_cast<std::int32_t>(eighths)) : 0u;
    };
    const std::uint32_t x = place(body.position.x);
    const std::uint32_t z = place(body.position.z);
    for (std::uint32_t bit = 14u; bit-- != 0u;) {
        key = key << 2u | (x >> bit & 1u) << 1u | (z >> bit & 1u);
    }
    return key;
}


// Every candidate's experimental::TemporalHistory, each in `wordStride` words
// (none for programs that read only the current and previous tick), and
// behind it the lines that a Custom target has beyond the sample's own.
struct TemporalBuffers {
    std::uint64_t *words = nullptr;
    std::uint32_t wordStride = 0u;
    __device__ experimental::TemporalHistory *At(std::uint32_t slot) const {
        return words == nullptr ? nullptr
                : reinterpret_cast<experimental::TemporalHistory *>(words + static_cast<std::size_t>(slot) * wordStride);
    }
};

#if defined(CORE_SAYS_SAMPLES)
inline void SayCoreTick(const char *who, std::uint32_t slot, std::uint32_t tick, const HipCandidatePhysicsState &s) {
    static const int wanted = std::getenv("FOREVERVALIDATOR_CORE_SLOT") ? std::atoi(std::getenv("FOREVERVALIDATOR_CORE_SLOT")) : -1;
    if (static_cast<int>(slot) != wanted) return;
    std::string line = "T " + std::to_string(tick);
    char text[64];
#define CORE_HOT(offset, member) { std::uint32_t v = 0u; std::memcpy(&v, &s.member, sizeof(s.member) < 4u ? sizeof(s.member) : 4u); std::snprintf(text, sizeof text, " %s=%08x", #member, v); line += text; }
#include "simulation/backends/hip/generated/core/hip_core_words.inc"
    std::fprintf(stderr, "%s %s\n", line.c_str(), who);
}
#endif
#if FOREVERVALIDATOR_SEARCH_CORE
#include "simulation/backends/hip/generated/core/hip_core_arguments.cuh"
#endif

}  // namespace
}  // namespace forevervalidator::simulation

#endif
