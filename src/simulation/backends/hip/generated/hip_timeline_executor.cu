// Generated from src/simulation/backends/cuda/cuda_timeline_executor.cu by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
#include "simulation/backends/hip/generated/hip_timeline_executor.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <limits>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

#include "simulation/backends/hip/generated/hip_scene_storage.h"
#include "simulation/backends/hip/generated/hip_static_configuration.h"
#include "simulation/backends/hip/generated/hip_finish_time_refinement.cuh"
#include "simulation/backends/hip/generated/hip_physics_step.cuh"
#include "simulation/backends/hip/generated/hip_race_clips.cuh"
#include "simulation/backends/hip/generated/hip_race_scripts.cuh"
#include "simulation/backends/hip/generated/hip_script_kernels.h"
#include "simulation/backends/hip/generated/hip_slice_timer.cuh"
#include "simulation/backends/hip/generated/hip_stunts.cuh"
#include "simulation/backends/hip/generated/hip_vehicle_powertrain.cuh"
#include "simulation/backends/hip/generated/hip_vehicle_transitions.cuh"
#include "simulation/backends/hip/generated/hip_vehicle_wheels.cuh"
#include "simulation/backends/gpu_memory_budget.h"
#if defined(__HIP_PLATFORM_AMD__)
#include "simulation/backends/hip/hip_scratch_guard.h"
#endif

namespace forevervalidator::simulation {
namespace {

constexpr std::uint64_t MaximumTotalTicks = 100000000u;
constexpr std::uint64_t MaximumTotalObservations = 10000000u;

// A kernel runs the ticks in launches of about this long, one after another:
// a race can take a minute on one thread of the card, and Windows resets a
// card that a single launch holds for two seconds.
constexpr double LaunchMilliseconds = 30.0;
// A candidate's cursor, the tick its next launch starts at, once it is over.
constexpr std::uint32_t TimelineOver = UINT32_MAX;

struct DeviceTimelineDescriptor {
    std::uint64_t firstTick = 0u;
    std::uint32_t tickCount = 0u;
    std::uint64_t firstObservation = 0u;
    std::uint32_t observationCapacity = 0u;
};

struct DeviceTimelineResult {
    HipTimelineStatus status =
            HipTimelineStatus::InvalidArgument;
    std::uint32_t failureTick = UINT32_MAX;
    std::uint32_t failureDetail = 0u;
    std::uint32_t executedTickCount = 0u;
    std::uint32_t executedRespawnCount = 0u;
    std::uint32_t observationCount = 0u;
};

using DeviceFinishRefinement = hip::finish::Refinement;

template<typename T>
class DeviceAllocation {
public:
    ~DeviceAllocation() { Reset(); }
    DeviceAllocation() = default;
    DeviceAllocation(const DeviceAllocation &) = delete;
    DeviceAllocation &operator=(const DeviceAllocation &) = delete;

    bool Allocate(std::size_t count) {
        Reset();
        count_ = count;
        if (count == 0u) {
            return true;
        }
        if (count > std::numeric_limits<std::size_t>::max() /
                            sizeof(T)) {
            return false;
        }
        if (hipMalloc(
                    reinterpret_cast<void **>(&data_),
                    count * sizeof(T)) != hipSuccess) {
            data_ = nullptr;
            count_ = 0u;
            return false;
        }
        return true;
    }

    void Reset() {
        if (data_ != nullptr) {
            hipFree(data_);
        }
        data_ = nullptr;
        count_ = 0u;
    }

    T *Get() const { return data_; }
    std::size_t Bytes() const { return count_ * sizeof(T); }

private:
    T *data_ = nullptr;
    std::size_t count_ = 0u;
};

class Event {
public:
    Event() {
        valid_ = hipEventCreate(&event_) == hipSuccess;
    }
    ~Event() {
        if (valid_) hipEventDestroy(event_);
    }
    bool Valid() const { return valid_; }
    hipEvent_t Get() const { return event_; }

private:
    hipEvent_t event_{};
    bool valid_ = false;
};

__device__ bool ValidPackedInputs(
        const void *sceneData,
        const void *configurationData) {
    if (sceneData == nullptr || configurationData == nullptr) {
        return false;
    }
    const auto *scene =
            static_cast<const HipPackedSceneHeader *>(sceneData);
    const auto *configuration =
            static_cast<
                    const HipPackedStaticConfigurationHeader *>(
                    configurationData);
    return scene->magic == HipPackedSceneHeader::Magic &&
           scene->schemaVersion ==
                   HipPackedSceneHeader::SchemaVersion &&
           configuration->magic ==
                   HipPackedStaticConfigurationHeader::Magic &&
           configuration->schemaVersion ==
                   HipPackedStaticConfigurationHeader::SchemaVersion;
}

__device__ void ApplyControlAndTimingPrefix(
        HipCandidateState &state,
        const HipControlTick &tick,
        bool applyControls) {
    state.world.schemePeriodMs = tick.periodMs;
    state.world.tickTimeMs = tick.timeMs;
    if (!applyControls) return;
    state.vehicle.controls.lowSpeedGateA =
            tick.controls.lowSpeedGateA;
    state.vehicle.controls.lowSpeedGateB =
            tick.controls.lowSpeedGateB;
    state.vehicle.controls.steeringControl =
            tick.controls.steering;
    state.vehicle.frameHistory.physicsCurrent.lowSpeedGateA =
            tick.controls.lowSpeedGateA;
    state.vehicle.frameHistory.physicsCurrent.lowSpeedGateB =
            tick.controls.lowSpeedGateB;
    state.vehicle.frameHistory.physicsCurrent.steeringControl =
            tick.controls.steering;
}

__device__ void RecordObservation(
        const HipCandidateState &state,
        const HipControlTick &tick,
        HipTimelineObservation &observation) {
    observation.simulatedPosition =
            state.body.current.position;
    observation.writePosition = state.body.write.position;
    observation.hasComparison = tick.hasComparisonTarget;
    observation.comparisonTarget = tick.comparisonTarget;
    if (tick.hasComparisonTarget) {
        observation.comparisonDelta = {
                state.body.write.position.x -
                        tick.comparisonTarget.x,
                state.body.write.position.y -
                        tick.comparisonTarget.y,
                state.body.write.position.z -
                        tick.comparisonTarget.z,
        };
        const GmVec3 &delta = observation.comparisonDelta;
        observation.comparisonDistance = hip::exact::Sqrt(
                (delta.x * delta.x + delta.y * delta.y) +
                delta.z * delta.z);
    }
    observation.hasFinishTick =
            state.race.progress.raceCompleted;
    observation.finishTickMs =
            state.race.progress.lastPrepareTimeMs;
}

template <bool Scripted>
__global__ void RefineFinishTimesKernel(
        const void *sceneData,
        const void *configurationData,
        HipCandidateState *states,
        const DeviceTimelineDescriptor *descriptors,
        const HipControlTick *ticks,
        const std::uint8_t *required,
        DeviceFinishRefinement *outputs,
        hip::collision::HipCollisionScratch *scratch,
        std::uint32_t *cursors,
        std::uint64_t launchTime,
        std::uint32_t candidateCount,
        HipRaceScriptLaunch scriptLaunch) {
    const std::uint32_t candidate =
            blockIdx.x * blockDim.x + threadIdx.x;
    if (candidate >= candidateCount || cursors[candidate] == TimelineOver) {
        return;
    }
    const std::uint32_t start = cursors[candidate];
    // (over, unless this launch ends with it still running)
    cursors[candidate] = TimelineOver;
    if (!required[candidate]) {
        return;
    }
    const std::uint64_t started = hip::SliceTimer();
    auto *scene = static_cast<const HipPackedSceneHeader *>(sceneData);
    auto *configuration =
            static_cast<const HipPackedStaticConfigurationHeader *>(
                    configurationData);
    HipCandidateState &state = states[candidate];
    hip::finish::KeptCar kept;
    const DeviceTimelineDescriptor descriptor = descriptors[candidate];
    auto scripts = hip::race_scripts::OpenLaunch<Scripted>(
            static_cast<HipCandidatePhysicsState &>(state),
            configurationData, sceneData, scriptLaunch, candidate, start == 0u);
    for (std::uint32_t index = start;
         index < descriptor.tickCount; ++index) {
        if (index != start && hip::SliceTimer() - started >= launchTime) {
            cursors[candidate] = index;
            return;
        }
        const HipControlTick &tick =
                ticks[descriptor.firstTick + index];
        ApplyControlAndTimingPrefix(state, tick, false);
        if (!Scripted && !state.firstStep) {
            hip::race_clips::PrepareStep(
                    state, tick, configuration);
        }
        state.vehicle.mobil.absorbContactEnabled = true;
        state.vehicle.mobil.physicsUpdatesEnabled =
                (tick.actionFlags &
                 HipControlActionSuppressVehicleForceCallbacks) == 0u;
        if constexpr (Scripted) {
            state.incrementalRespawnCount +=
                    hip::race_scripts::BeforePhysics(
                            scripts, tick,
                            scriptLaunch.inputs[
                                    descriptor.firstTick + index]);
        }
        for (std::uint32_t respawn = 0u;
             !Scripted && respawn < tick.respawnAtCheckpointCount; ++respawn) {
            if (hip::race_clips::Respawn(
                        state, configuration, tick)) {
                ++state.incrementalRespawnCount;
            }
        }
        const hip::physics::Status status =
                hip::finish::StepAndRefine(
                scene,
                hip::race_scripts::CarConfiguration(
                        configuration, state, scripts),
                state, tick, scratch[candidate], outputs[candidate],
                kept.car, 1u,
                ~std::uint64_t{0}, scripts);
        if (status != hip::physics::Status::Success) {
            outputs[candidate].failed = true;
            return;
        }
        if (outputs[candidate].present ||
            outputs[candidate].failed) {
            return;
        }
        if constexpr (Scripted) {
            state.incrementalRespawnCount +=
                    hip::race_scripts::Stepped(scripts);
            if (state.race.progress.raceCompleted) {
                hip::finish::FinishAtTickStart(
                        tick, ~std::uint64_t{0}, outputs[candidate]);
                return;
            }
        }
        hip::race_scripts::FinishStep(
                configuration, state, tick.timeMs, scripts);
        state.firstStep = false;
    }
    outputs[candidate].failed = true;
}

template <bool Scripted>
__global__ void ExecuteTimelineKernel(
        const void *sceneData,
        const void *configurationData,
        HipCandidateState *states,
        const DeviceTimelineDescriptor *descriptors,
        const HipControlTick *ticks,
        HipTimelineObservation *observations,
        DeviceTimelineResult *results,
        hip::collision::HipCollisionScratch *scratch,
        const std::uint32_t *cancellation,
        std::uint32_t *cursors,
        std::uint64_t launchTime,
        std::uint32_t candidateCount,
        HipRaceScriptLaunch scriptLaunch) {
    const std::uint32_t candidate =
            blockIdx.x * blockDim.x + threadIdx.x;
    if (candidate >= candidateCount || cursors[candidate] == TimelineOver) {
        return;
    }
    const std::uint32_t start = cursors[candidate];
    // (over, unless this launch ends with it still running)
    cursors[candidate] = TimelineOver;
    const std::uint64_t started = hip::SliceTimer();
    DeviceTimelineResult &result = results[candidate];
    HipCandidateState &state = states[candidate];
    if (!ValidPackedInputs(sceneData, configurationData)) {
        result.status = HipTimelineStatus::InvalidArgument;
        return;
    }
    if (state.schemaVersion != HipCandidateState::SchemaVersion ||
        state.vehicle.wheels.count != hip::facts::WheelCount(state.vehicle)) {
        result.status = HipTimelineStatus::SchemaMismatch;
        return;
    }
    const DeviceTimelineDescriptor descriptor =
            descriptors[candidate];
    if (descriptor.tickCount == 0u) {
        result.status = HipTimelineStatus::Success;
        result.failureTick = UINT32_MAX;
        return;
    }
    auto scripts = hip::race_scripts::OpenLaunch<Scripted>(
            state, configurationData, sceneData, scriptLaunch, candidate,
            start == 0u);
    for (std::uint32_t index = start;
         index < descriptor.tickCount; ++index) {
        if (index != start && hip::SliceTimer() - started >= launchTime) {
            cursors[candidate] = index;
            return;
        }
        if (atomicAdd(
                    const_cast<std::uint32_t *>(cancellation),
                    0u) != 0u) {
            result.status = HipTimelineStatus::Cancelled;
            result.failureTick = index;
            return;
        }
        const HipControlTick &tick =
                ticks[descriptor.firstTick + index];
        ApplyControlAndTimingPrefix(state, tick, false);
        if (!Scripted && !state.firstStep) {
            hip::race_clips::PrepareStep(
                    state, tick,
                    static_cast<const
                            HipPackedStaticConfigurationHeader *>(
                            configurationData));
        }
        state.vehicle.mobil.absorbContactEnabled = true;
        state.vehicle.mobil.physicsUpdatesEnabled =
                (tick.actionFlags &
                 HipControlActionSuppressVehicleForceCallbacks) == 0u;
        const auto respawned = [&]() {
            ++result.executedRespawnCount;
            ++state.incrementalRespawnCount;
            hip::stunts::ApplyRespawnPenalty(state.stunts);
        };
        if constexpr (Scripted) {
            for (std::uint32_t count = hip::race_scripts::BeforePhysics(
                         scripts, tick,
                         scriptLaunch.inputs[descriptor.firstTick + index]);
                 count != 0u; --count) {
                respawned();
            }
        }
        for (std::uint32_t respawn = 0u;
             !Scripted && respawn < tick.respawnAtCheckpointCount;
             ++respawn) {
            if (hip::race_clips::Respawn(
                        state,
                        static_cast<const
                                HipPackedStaticConfigurationHeader *>(
                                configurationData),
                        tick)) {
                respawned();
            }
        }
        const hip::physics::Status physicsStatus =
                hip::physics::Step(
                        static_cast<
                                const HipPackedSceneHeader *>(
                                sceneData),
                        hip::race_scripts::CarConfiguration(
                                configurationData, state, scripts),
                        state, scratch[candidate], {}, scripts);
        if (physicsStatus != hip::physics::Status::Success) {
            result.status =
                    HipTimelineStatus::
                            UnsupportedPhysicsTransition;
            result.failureTick = index;
            result.failureDetail =
                    static_cast<std::uint32_t>(physicsStatus) +
                    1000u * static_cast<std::uint32_t>(
                            scratch[candidate].overflowReason) +
                    100000u * scratch[candidate].collisionCount;
            return;
        }
        hip::collision::detail::CaptureReplacementOverflow(
                scratch[candidate],
                state.collisionReplacementOverflow);
        if (state.stuntsEnabled) {
            const hip::stunts::Status stuntStatus =
                    hip::stunts::Update(state, tick);
            if (stuntStatus != hip::stunts::Status::Success) {
                result.status =
                        HipTimelineStatus::CapacityExceeded;
                result.failureTick = index;
                result.failureDetail =
                        static_cast<std::uint32_t>(stuntStatus);
                return;
            }
        }
        if constexpr (Scripted) {
            for (std::uint32_t count = hip::race_scripts::Stepped(scripts);
                 count != 0u; --count) {
                respawned();
            }
            if (scripts.Failed()) {
                result.status = HipTimelineStatus::CapacityExceeded;
                result.failureTick = index;
                return;
            }
        }
        if (tick.observe) {
            if (result.observationCount >=
                descriptor.observationCapacity) {
                result.status =
                        HipTimelineStatus::CapacityExceeded;
                result.failureTick = index;
                return;
            }
            RecordObservation(
                    state, tick,
                    observations[
                            descriptor.firstObservation +
                            result.observationCount]);
            ++result.observationCount;
        }
        // (a car that takes the place of another in the frame after the tick
        // comes somewhere else: the tick's own place was before that)
        hip::race_scripts::FinishStep(
                configurationData, state, tick.timeMs, scripts);
        state.firstStep = false;
        ++state.controlCursor;
        ++result.executedTickCount;
    }
    result.status = HipTimelineStatus::Success;
    result.failureTick = UINT32_MAX;
}

std::string HipFailure(const char *operation, hipError_t error) {
    if (error == hipErrorMemoryAllocation) return std::string(kGpuMemoryShortfall) + "none was left for " + operation;
    return std::string(operation) + " failed: " +
           hipGetErrorName(error) + " (" +
           hipGetErrorString(error) + ")";
}

}  // namespace

#if defined(FOREVERVALIDATOR_HIP_SCRIPT_KERNELS)

const void *HipScriptTimelineKernel() {
    return reinterpret_cast<const void *>(ExecuteTimelineKernel<true>);
}

const void *HipScriptTimelineFinishKernel() {
    return reinterpret_cast<const void *>(RefineFinishTimesKernel<true>);
}

#else

HipTimelineBatchResult ExecuteHipTimelineBatch(
        const void *deviceScene,
        const void *deviceStaticConfiguration,
        const std::vector<HipCandidateTimelineInput> &candidates,
        bool cancellationRequested,
        const HipPackedRaceScripts *scripts) noexcept {
    HipTimelineBatchResult result;
    if (deviceScene == nullptr ||
        deviceStaticConfiguration == nullptr ||
        candidates.empty() ||
        candidates.size() >
                std::numeric_limits<std::uint32_t>::max()) {
        result.status = HipTimelineStatus::InvalidArgument;
        result.diagnostic = "invalid HIP timeline batch";
        return result;
    }
    try {
        std::vector<HipCandidateState> states;
        std::vector<DeviceTimelineDescriptor> descriptors;
        std::vector<HipControlTick> ticks;
        std::vector<ReplayScriptInputs> scriptInputs;
        std::uint64_t observationCount = 0u;
        std::uint64_t tickCount = 0u;
        states.reserve(candidates.size());
        descriptors.reserve(candidates.size());
        for (const HipCandidateTimelineInput &candidate :
             candidates) {
            if (candidate.ticks.size() >
                        MaximumTotalTicks - tickCount) {
                result.status =
                        HipTimelineStatus::CapacityExceeded;
                result.diagnostic =
                        "HIP timeline tick capacity exceeded";
                return result;
            }
            const std::uint64_t candidateObservations =
                    static_cast<std::uint64_t>(std::count_if(
                            candidate.ticks.begin(),
                            candidate.ticks.end(),
                            [](const HipControlTick &tick) {
                                return tick.observe;
                            }));
            if (candidateObservations >
                        MaximumTotalObservations - observationCount) {
                result.status =
                        HipTimelineStatus::CapacityExceeded;
                result.diagnostic =
                        "HIP observation capacity exceeded";
                return result;
            }
            DeviceTimelineDescriptor descriptor;
            descriptor.firstTick = tickCount;
            descriptor.tickCount =
                    static_cast<std::uint32_t>(
                            candidate.ticks.size());
            descriptor.firstObservation = observationCount;
            descriptor.observationCapacity =
                    static_cast<std::uint32_t>(
                            candidateObservations);
            states.push_back(candidate.initialState);
            descriptors.push_back(descriptor);
            ticks.insert(ticks.end(), candidate.ticks.begin(),
                         candidate.ticks.end());
            if (scripts != nullptr) {
                scriptInputs.insert(scriptInputs.end(),
                                    candidate.scriptInputs.begin(),
                                    candidate.scriptInputs.end());
                scriptInputs.resize(ticks.size());
            }
            tickCount += candidate.ticks.size();
            observationCount += candidateObservations;
        }
        std::vector<HipTimelineObservation> observations(
                observationCount);
        std::vector<DeviceTimelineResult> deviceResults(
                candidates.size());

        result.metrics.candidateCount = candidates.size();
        result.metrics.tickCount = tickCount;
        result.metrics.observationCapacity = observationCount;

        const auto allocationStart =
                std::chrono::steady_clock::now();
        DeviceAllocation<HipCandidateState> deviceStates;
        DeviceAllocation<DeviceTimelineDescriptor> deviceDescriptors;
        DeviceAllocation<HipControlTick> deviceTicks;
        DeviceAllocation<HipTimelineObservation> deviceObservations;
        DeviceAllocation<DeviceTimelineResult> deviceResultsAllocation;
        DeviceAllocation<hip::collision::HipCollisionScratch>
                deviceScratch;
        DeviceAllocation<std::uint32_t> deviceCancellation;
        DeviceAllocation<std::uint32_t> deviceCursors;
        DeviceAllocation<std::uint32_t> deviceScriptWords;
        DeviceAllocation<ReplayScriptInputs> deviceScriptInputs;
        HipRaceScriptLaunch scriptLaunch;
        if (scripts != nullptr) {
            scriptLaunch.places = PlaceHipRaceScripts(
                    *scripts, scripts->memoryWords, true);
        }
        if (!deviceStates.Allocate(states.size()) ||
            !deviceDescriptors.Allocate(descriptors.size()) ||
            !deviceTicks.Allocate(ticks.size()) ||
            !deviceObservations.Allocate(observations.size()) ||
            !deviceResultsAllocation.Allocate(deviceResults.size()) ||
            !deviceScratch.Allocate(candidates.size()) ||
            !deviceCancellation.Allocate(1u) ||
            !deviceCursors.Allocate(candidates.size()) ||
            !deviceScriptWords.Allocate(candidates.size() *
                                        scriptLaunch.places.words) ||
            !deviceScriptInputs.Allocate(scriptInputs.size())) {
            result.status = HipTimelineStatus::DeviceFailure;
            result.diagnostic =
                    "HIP timeline device allocation failed";
            return result;
        }
        const auto allocationEnd =
                std::chrono::steady_clock::now();
        result.metrics.allocationMilliseconds =
                std::chrono::duration<double, std::milli>(
                        allocationEnd - allocationStart).count();
        result.metrics.peakDeviceBytes =
                deviceStates.Bytes() + deviceDescriptors.Bytes() +
                deviceTicks.Bytes() + deviceObservations.Bytes() +
                deviceResultsAllocation.Bytes() +
                deviceScratch.Bytes() +
                deviceCancellation.Bytes() + deviceCursors.Bytes() +
                deviceScriptWords.Bytes() +
                deviceScriptInputs.Bytes();
        scriptLaunch.words = deviceScriptWords.Get();
        scriptLaunch.inputs = deviceScriptInputs.Get();
        // Every candidate's scripts as they start.
        const auto uploadScripts = [&]() {
            for (std::size_t index = 0u;
                 scripts != nullptr && index < candidates.size(); ++index) {
                const std::vector<std::uint32_t> words = PackHipCandidateScripts(
                        candidates[index].scripts);
                const hipError_t copyError = hipMemcpy(
                        deviceScriptWords.Get() +
                                index * scriptLaunch.places.words,
                        words.data(), words.size() * sizeof(std::uint32_t),
                        hipMemcpyHostToDevice);
                if (copyError != hipSuccess) return copyError;
            }
            return hipSuccess;
        };

        const auto transferStart =
                std::chrono::steady_clock::now();
#define COPY_TO_DEVICE(allocation, source)                                    \
        do {                                                                   \
            if (!(source).empty()) {                                           \
                const hipError_t copyError = hipMemcpy(                      \
                        (allocation).Get(), (source).data(),                    \
                        (allocation).Bytes(), hipMemcpyHostToDevice);          \
                if (copyError != hipSuccess) {                                \
                    result.status = HipTimelineStatus::DeviceFailure;          \
                    result.diagnostic = HipFailure(                            \
                            "HIP host-to-device transfer", copyError);         \
                    return result;                                             \
                }                                                              \
            }                                                                  \
        } while (false)
        COPY_TO_DEVICE(deviceStates, states);
        COPY_TO_DEVICE(deviceDescriptors, descriptors);
        COPY_TO_DEVICE(deviceTicks, ticks);
        COPY_TO_DEVICE(deviceResultsAllocation, deviceResults);
        COPY_TO_DEVICE(deviceScriptInputs, scriptInputs);
#undef COPY_TO_DEVICE
        const std::uint32_t cancellation =
                cancellationRequested ? 1u : 0u;
        hipError_t hipResult = hipMemcpy(
                deviceCancellation.Get(), &cancellation,
                sizeof(cancellation), hipMemcpyHostToDevice);
        if (hipResult == hipSuccess) hipResult = uploadScripts();
        if (hipResult != hipSuccess) {
            result.status = HipTimelineStatus::DeviceFailure;
            result.diagnostic = HipFailure(
                    "HIP cancellation transfer", hipResult);
            return result;
        }
        const auto transferEnd =
                std::chrono::steady_clock::now();
        result.metrics.transferMilliseconds =
                std::chrono::duration<double, std::milli>(
                        transferEnd - transferStart).count();
        result.metrics.hostToDeviceBytes =
                deviceStates.Bytes() + deviceDescriptors.Bytes() +
                deviceTicks.Bytes() + deviceResultsAllocation.Bytes() +
                sizeof(cancellation);

        int device = 0;
        hipResult = hipGetDevice(&device);
        const std::uint64_t launchTime = static_cast<std::uint64_t>(
                LaunchMilliseconds *
                (hipResult == hipSuccess
                         ? hip::SliceTimerTicksPerMillisecond(device)
                         : 0.0));
        if (launchTime == 0u) {
            result.status = HipTimelineStatus::DeviceFailure;
            result.diagnostic = "reading the rate of the card's timer failed";
            return result;
        }
        // Launches until no candidate runs any more.
        std::vector<std::uint32_t> cursors(candidates.size());
        const auto runToTheEnd = [&](const auto &launch) {
            hipError_t error = hipMemset(
                    deviceCursors.Get(), 0, deviceCursors.Bytes());
            while (error == hipSuccess) {
                launch();
                error = hipGetLastError();
                if (error == hipSuccess) {
                    error = hipMemcpy(
                            cursors.data(), deviceCursors.Get(),
                            deviceCursors.Bytes(), hipMemcpyDeviceToHost);
                }
                if (error == hipSuccess &&
                    std::all_of(cursors.begin(), cursors.end(),
                                [](std::uint32_t cursor) {
                                    return cursor == TimelineOver;
                                })) {
                    break;
                }
            }
            return error;
        };

        Event kernelStart;
        Event kernelEnd;
        if (!kernelStart.Valid() || !kernelEnd.Valid()) {
            result.status = HipTimelineStatus::DeviceFailure;
            result.diagnostic = "HIP event creation failed";
            return result;
        }
        hipEventRecord(kernelStart.Get());
        // Each candidate owns a long, register-heavy serial timeline.
        // A one-thread block lets the scheduler spread independent candidates
        // across SMs instead of pinning an entire batch to one SM.
        constexpr std::uint32_t Threads = 1u;
        const std::uint32_t blocks =
                (static_cast<std::uint32_t>(candidates.size()) +
                 Threads - 1u) /
                Threads;
        const auto unscripted = &ExecuteTimelineKernel<false>;
        const auto execute = scripts != nullptr
                ? HipScriptKernelAs<std::remove_const_t<decltype(unscripted)>>(
                          HipScriptTimelineKernel())
                : unscripted;
#if defined(__HIP_PLATFORM_AMD__)
        if (!hip_scratch::Safe(
                    {{"timeline", reinterpret_cast<const void *>(execute)},
                     {"timeline finish refinement",
                      scripts != nullptr ? HipScriptTimelineFinishKernel()
                                         : reinterpret_cast<const void *>(
                                                   RefineFinishTimesKernel<false>)}},
                    &result.diagnostic)) {
            result.status = HipTimelineStatus::DeviceFailure;
            return result;
        }
#endif
        hipResult = runToTheEnd([&]() {
            execute<<<blocks, Threads>>>(
                    deviceScene, deviceStaticConfiguration,
                    deviceStates.Get(), deviceDescriptors.Get(),
                    deviceTicks.Get(), deviceObservations.Get(),
                    deviceResultsAllocation.Get(),
                    deviceScratch.Get(),
                    deviceCancellation.Get(), deviceCursors.Get(), launchTime,
                    static_cast<std::uint32_t>(candidates.size()),
                    scriptLaunch);
        });
        if (hipResult != hipSuccess) {
            result.status = HipTimelineStatus::DeviceFailure;
            result.diagnostic =
                    HipFailure("HIP timeline launch", hipResult);
            return result;
        }
        hipEventRecord(kernelEnd.Get());
        const auto synchronizationStart =
                std::chrono::steady_clock::now();
        hipResult = hipEventSynchronize(kernelEnd.Get());
        const auto synchronizationEnd =
                std::chrono::steady_clock::now();
        if (hipResult != hipSuccess) {
            result.status = HipTimelineStatus::DeviceFailure;
            result.diagnostic =
                    HipFailure("HIP timeline synchronization",
                                hipResult);
            return result;
        }
        float kernelMilliseconds = 0.0f;
        hipEventElapsedTime(
                &kernelMilliseconds, kernelStart.Get(),
                kernelEnd.Get());
        result.metrics.kernelMilliseconds = kernelMilliseconds;
        result.metrics.synchronizationMilliseconds =
                std::chrono::duration<double, std::milli>(
                        synchronizationEnd -
                        synchronizationStart).count();

        const auto downloadStart =
                std::chrono::steady_clock::now();
        hipResult = hipMemcpy(
                states.data(), deviceStates.Get(),
                deviceStates.Bytes(), hipMemcpyDeviceToHost);
        if (hipResult == hipSuccess) {
            hipResult = hipMemcpy(
                    deviceResults.data(),
                    deviceResultsAllocation.Get(),
                    deviceResultsAllocation.Bytes(),
                    hipMemcpyDeviceToHost);
        }
        if (hipResult == hipSuccess && !observations.empty()) {
            hipResult = hipMemcpy(
                    observations.data(), deviceObservations.Get(),
                    deviceObservations.Bytes(),
                    hipMemcpyDeviceToHost);
        }
        std::vector<HipCandidateScripts> finalScripts(candidates.size());
        for (std::size_t index = 0u; scripts != nullptr &&
             hipResult == hipSuccess && index < candidates.size(); ++index) {
            std::vector<std::uint32_t> words(
                    HipRaceScriptPlaces::Memory +
                    scriptLaunch.places.memoryWords);
            hipResult = hipMemcpy(
                    words.data(),
                    deviceScriptWords.Get() + index * scriptLaunch.places.words,
                    words.size() * sizeof(std::uint32_t),
                    hipMemcpyDeviceToHost);
            finalScripts[index] = UnpackHipCandidateScripts(words);
        }
        if (hipResult != hipSuccess) {
            result.status = HipTimelineStatus::DeviceFailure;
            result.diagnostic = HipFailure(
                    "HIP device-to-host transfer", hipResult);
            return result;
        }
        const auto downloadEnd =
                std::chrono::steady_clock::now();
        result.metrics.transferMilliseconds +=
                std::chrono::duration<double, std::milli>(
                        downloadEnd - downloadStart).count();
        result.metrics.deviceToHostBytes =
                deviceStates.Bytes() +
                deviceResultsAllocation.Bytes() +
                deviceObservations.Bytes();

        std::vector<std::uint8_t> finishRefinementRequired(
                candidates.size(), 0u);
        bool anyFinishRefinement = false;
        for (std::size_t index = 0u;
             index < candidates.size(); ++index) {
            const bool required =
                    deviceResults[index].status ==
                            HipTimelineStatus::Success &&
                    !candidates[index].initialState.
                            race.progress.raceCompleted &&
                    states[index].race.progress.raceCompleted &&
                    !states[index].finishTime.present;
            finishRefinementRequired[index] = required ? 1u : 0u;
            anyFinishRefinement = anyFinishRefinement || required;
        }
        if (anyFinishRefinement) {
            std::vector<HipCandidateState> refinementStates;
            std::vector<DeviceFinishRefinement> finishRefinements(
                    candidates.size());
            refinementStates.reserve(candidates.size());
            for (const HipCandidateTimelineInput &candidate :
                 candidates) {
                refinementStates.push_back(candidate.initialState);
            }
            DeviceAllocation<std::uint8_t> deviceFinishRequired;
            DeviceAllocation<DeviceFinishRefinement>
                    deviceFinishRefinements;
            if (!deviceFinishRequired.Allocate(candidates.size()) ||
                !deviceFinishRefinements.Allocate(candidates.size())) {
                result.status = HipTimelineStatus::DeviceFailure;
                result.diagnostic =
                        "HIP finish refinement allocation failed";
                return result;
            }
            result.metrics.peakDeviceBytes +=
                    deviceFinishRequired.Bytes() +
                    deviceFinishRefinements.Bytes();
            const auto refinementTransferStart =
                    std::chrono::steady_clock::now();
            hipResult = hipMemcpy(
                    deviceStates.Get(), refinementStates.data(),
                    deviceStates.Bytes(), hipMemcpyHostToDevice);
            if (hipResult == hipSuccess) {
                hipResult = hipMemcpy(
                        deviceFinishRequired.Get(),
                        finishRefinementRequired.data(),
                        deviceFinishRequired.Bytes(),
                        hipMemcpyHostToDevice);
            }
            if (hipResult == hipSuccess) {
                hipResult = hipMemcpy(
                        deviceFinishRefinements.Get(),
                        finishRefinements.data(),
                        deviceFinishRefinements.Bytes(),
                        hipMemcpyHostToDevice);
            }
            if (hipResult == hipSuccess) hipResult = uploadScripts();
            if (hipResult != hipSuccess) {
                result.status = HipTimelineStatus::DeviceFailure;
                result.diagnostic = HipFailure(
                        "HIP finish refinement upload",
                        hipResult);
                return result;
            }
            result.metrics.hostToDeviceBytes +=
                    deviceStates.Bytes() +
                    deviceFinishRequired.Bytes() +
                    deviceFinishRefinements.Bytes();

            Event refinementStart;
            Event refinementEnd;
            if (!refinementStart.Valid() ||
                !refinementEnd.Valid()) {
                result.status = HipTimelineStatus::DeviceFailure;
                result.diagnostic =
                        "HIP finish refinement event creation failed";
                return result;
            }
            hipEventRecord(refinementStart.Get());
            const auto unscripted = &RefineFinishTimesKernel<false>;
            const auto refine = scripts != nullptr
                    ? HipScriptKernelAs<
                              std::remove_const_t<decltype(unscripted)>>(
                              HipScriptTimelineFinishKernel())
                    : unscripted;
            hipResult = runToTheEnd([&]() {
                refine<<<blocks, Threads>>>(
                        deviceScene, deviceStaticConfiguration,
                        deviceStates.Get(), deviceDescriptors.Get(),
                        deviceTicks.Get(), deviceFinishRequired.Get(),
                        deviceFinishRefinements.Get(),
                        deviceScratch.Get(), deviceCursors.Get(), launchTime,
                        static_cast<std::uint32_t>(
                                candidates.size()),
                        scriptLaunch);
            });
            if (hipResult == hipSuccess) {
                hipEventRecord(refinementEnd.Get());
                hipResult =
                        hipEventSynchronize(refinementEnd.Get());
            }
            if (hipResult != hipSuccess) {
                result.status = HipTimelineStatus::DeviceFailure;
                result.diagnostic = HipFailure(
                        "HIP finish refinement", hipResult);
                return result;
            }
            float refinementMilliseconds = 0.0f;
            hipEventElapsedTime(
                    &refinementMilliseconds,
                    refinementStart.Get(),
                    refinementEnd.Get());
            result.metrics.kernelMilliseconds +=
                    refinementMilliseconds;
            hipResult = hipMemcpy(
                    finishRefinements.data(),
                    deviceFinishRefinements.Get(),
                    deviceFinishRefinements.Bytes(),
                    hipMemcpyDeviceToHost);
            if (hipResult != hipSuccess) {
                result.status = HipTimelineStatus::DeviceFailure;
                result.diagnostic = HipFailure(
                        "HIP finish refinement download",
                        hipResult);
                return result;
            }
            const auto refinementTransferEnd =
                    std::chrono::steady_clock::now();
            result.metrics.transferMilliseconds +=
                    std::chrono::duration<double, std::milli>(
                            refinementTransferEnd -
                            refinementTransferStart).count();
            result.metrics.deviceToHostBytes +=
                    deviceFinishRefinements.Bytes();
            for (std::size_t index = 0u;
                 index < candidates.size(); ++index) {
                if (!finishRefinementRequired[index]) {
                    continue;
                }
                if (finishRefinements[index].failed ||
                    !finishRefinements[index].present ||
                    !finishRefinements[index].estimate.IsValid()) {
                    result.status =
                            HipTimelineStatus::DeviceFailure;
                    result.diagnostic =
                            "HIP finish refinement failed";
                    return result;
                }
                states[index].finishTime.present = true;
                states[index].finishTime.value =
                        finishRefinements[index].estimate;
            }
        }

        result.candidates.resize(candidates.size());
        result.status = HipTimelineStatus::Success;
        for (std::size_t index = 0u;
             index < candidates.size(); ++index) {
            HipCandidateTimelineOutput &output =
                    result.candidates[index];
            const DeviceTimelineResult &deviceOutput =
                    deviceResults[index];
            output.status = deviceOutput.status;
            output.failureTick = deviceOutput.failureTick;
            output.failureDetail = deviceOutput.failureDetail;
            output.executedTickCount =
                    deviceOutput.executedTickCount;
            output.executedRespawnCount =
                    deviceOutput.executedRespawnCount;
            output.finalState = states[index];
            OrderStuntHistories(output.finalState.stunts);
            output.scripts = std::move(finalScripts[index]);
            const DeviceTimelineDescriptor &descriptor =
                    descriptors[index];
            const std::uint32_t outputObservationCount =
                    std::min(
                            deviceOutput.observationCount,
                            descriptor.observationCapacity);
            output.observations.assign(
                    observations.begin() +
                            descriptor.firstObservation,
                    observations.begin() +
                            descriptor.firstObservation +
                            outputObservationCount);
            if (output.status != HipTimelineStatus::Success &&
                result.status == HipTimelineStatus::Success) {
                result.status = output.status;
            }
        }
        result.winnerCandidateIndex =
                SelectHipTimelineWinner(result.candidates);
        if (result.winnerCandidateIndex.has_value()) {
            result.winnerCandidateId =
                    result.candidates[*result.winnerCandidateIndex].
                            finalState.candidateId;
        }
        result.diagnostic =
                std::string("HIP timeline kernel completed with status ") +
                HipTimelineStatusName(result.status);
        return result;
    } catch (const std::bad_alloc &) {
        result.status = HipTimelineStatus::CapacityExceeded;
        result.diagnostic =
                "HIP timeline host allocation failed";
        return result;
    } catch (...) {
        result.status = HipTimelineStatus::DeviceFailure;
        result.diagnostic =
                "unexpected HIP timeline execution failure";
        return result;
    }
}

#endif

}  // namespace forevervalidator::simulation
