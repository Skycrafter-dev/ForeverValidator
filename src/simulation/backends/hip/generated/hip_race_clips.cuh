// Generated from src/simulation/backends/cuda/cuda_race_clips.cuh by tools/hipify_backend.py. Do not edit.
#ifndef FOREVERVALIDATOR_HIP_RACE_CLIPS_CUH
#define FOREVERVALIDATOR_HIP_RACE_CLIPS_CUH

#include "engine/game/race_clip_steps.h"
#include "simulation/backends/hip/generated/hip_state_layout.h"
#include "simulation/backends/hip/generated/hip_static_configuration.h"
#include "simulation/backends/hip/generated/hip_timeline_executor.h"
#include "simulation/backends/hip/generated/hip_tuning.cuh"
#include "simulation/backends/hip/generated/hip_vehicle_forces.cuh"
#include "simulation/backends/hip/generated/hip_vehicle_transitions.cuh"

// A map's race clips during a run, as ReplayVehicleSimulation follows them.
// `first` is the packed configuration's first header everywhere.
namespace forevervalidator::simulation::hip::race_clips {

// The configuration of the car as the clips have changed it so far.
__device__ inline const HipPackedStaticConfigurationHeader *CarConfiguration(
        const HipPackedStaticConfigurationHeader *first,
        const HipCandidatePhysicsState &candidate) {
    return first + candidate.raceClips.setup;
}

__device__ inline RaceClipTables Tables(
        const HipPackedStaticConfigurationHeader *first) {
    const HipPackedRaceClips &packed = first->raceClips;
    RaceClipTables tables;
    tables.sideEffects = tuning::Section<RaceCarSideEffects>(
            first, packed.sideEffects);
    tables.nextSetup = tuning::Section<std::uint32_t>(
            first, packed.nextSetup);
    tables.clips = tuning::Section<RaceClip>(first, packed.clips);
    tables.clipAtCell = tuning::Section<std::int32_t>(
            first, packed.clipAtCell);
    tables.boxes = tuning::Section<RaceTriggerBox>(first, packed.boxes);
    tables.boxGroups = tuning::Section<std::uint32_t>(
            first, packed.boxGroups);
    tables.groups = tuning::Section<RaceTriggerGroup>(first, packed.groups);
    tables.startDelays = tuning::Section<std::uint8_t>(
            first, packed.startDelays);
    tables.sideEffectCount = packed.sideEffects.count;
    tables.boxCount = packed.boxes.count;
    tables.startDelayCount = packed.startDelays.count;
    tables.cellSize = packed.cellSize;
    tables.firstCell = packed.firstCell;
    tables.cellCount = packed.cellCount;
    tables.carPointHeight = packed.carPointHeight;
    return tables;
}

namespace detail {

// ReplayVehicleSimulation::InstallCurrentSetup; the rest is read from the
// configuration. The wheels move to their new places in the next step.
__device__ inline void InstallSetup(
        HipCandidatePhysicsState &candidate,
        const HipPackedStaticConfigurationHeader *configuration) {
    candidate.vehicle.linearSpeedCap = configuration->linearSpeedCap;
    candidate.raceClips.carScale = configuration->carScale;
    for (std::uint32_t index = 0u; index < candidate.vehicle.wheels.count;
         ++index) {
        HipWheelState &wheel = candidate.vehicle.wheels.values[index];
        const VehicleWheelDefinition &definition =
                facts::Wheel(configuration, index);
        wheel.restPose.translation = definition.restSurfacePose.translation;
        wheel.rollingRadius = definition.rollingRadius;
    }
}

__device__ inline void CopyBody(
        HipDynamicBodyState &body,
        const ReplayDynaParameters &from) {
    body.parameters.mass = from.mass;
    body.parameters.bodyInertiaLike = from.inverseBodyInertia;
    body.parameters.linearDampingScale = from.linearDampingScale;
    body.parameters.angularDampingScale = from.angularDampingScale;
    body.parameters.maxStepDistance = from.maxStepDistance;
    body.parameters.forceScale = from.forceScale;
    body.parameters.localCenterOfMass = from.localCenterOfMass;
}

// CSceneVehicleCar::UpdateBodyFromTuning
__device__ inline void UpdateBody(
        HipCandidatePhysicsState &candidate,
        const HipPackedStaticConfigurationHeader *configuration) {
    const ReplayVehicleTuningBodyAirResponse &air =
            configuration->tuning.bodyAirResponse;
    CopyBody(candidate.body, configuration->dynaParameters);
    if (!vehicle::force_detail::IsGroundContact(candidate.vehicle)) {
        candidate.body.parameters.forceScale = air.airborneSolidFeedback1;
        candidate.body.parameters.linearDampingScale =
                air.airborneSolidFeedback0;
    }
    transition::RefreshPhysicalParameters(candidate);
    candidate.vehicle.engine.engineInputMax =
            configuration->tuning.gearedDrive.input.engineInputMaximum;
}

}  // namespace detail

// ReplayVehicleSimulation::RaceTimeMs
__device__ inline std::uint32_t RaceTimeMs(
        const HipRaceClipState &state,
        std::uint32_t timeMs) {
    return state.raceStarted != 0u && timeMs > state.raceStartTimeMs
            ? timeMs - state.raceStartTimeMs
            : 0u;
}

// ReplayVehicleSimulation::RunRaceClips
__device__ inline void Run(
        const HipPackedStaticConfigurationHeader *first,
        HipCandidatePhysicsState &candidate,
        std::uint32_t timeMs) {
    HipRaceClipState &state = candidate.raceClips;
    if (candidate.race.progress.raceCompleted ||
        (first->raceClips.waitsForStart != 0u && state.raceStarted == 0u)) {
        return;
    }
    const std::uint32_t raceTimeMs = RaceTimeMs(state, timeMs);
    CHmsDyna::CHmsStateDyna &body = candidate.body.current;
    const float speedKmh =
            ::race_clips::Dot(body.rotation.basisZ, body.linearSpeed) * 3.6f;
    RaceClipProgress progress = state.Progress();
    const RaceCarUpdate update = AdvanceRaceClips(
            Tables(first), {body.rotation, body.position}, speedKmh,
            raceTimeMs, progress, body.linearSpeed);
    const HipPackedStaticConfigurationHeader *before =
            CarConfiguration(first, candidate);
    if (before->magnets != 0u) {
        state.gravity = ::race_clips::MagnetGravity(
                candidate.body.write.rotation, before->strongMagnets != 0u,
                candidate.vehicle.frameHistory.physicsPrevious.forwardSpeed,
                before->linearSpeedCap,
                first->raceClips.strongMagnetsOf13 != 0u);
    }
    state.SetProgress(progress);
    const HipPackedStaticConfigurationHeader *configuration =
            CarConfiguration(first, candidate);
    if (update.setup) {
        detail::InstallSetup(candidate, configuration);
        if (configuration->magnets == 0u || before->magnets == 0u) {
            state.gravity = configuration->gravity;
        }
    }
    if (update.body) {
        detail::UpdateBody(candidate, configuration);
    }
}

// transition::PrepareStep with the triggers that act right before the first
// race step.
template<typename Candidate>
__device__ inline void PrepareStep(
        Candidate &candidate,
        const HipControlTick &tick,
        const HipPackedStaticConfigurationHeader *first) {
    transition::PrepareStep(
            candidate, tick, CarConfiguration(first, candidate));
    if ((tick.actionFlags & HipControlActionResetAtRaceStart) != 0u) {
        candidate.raceClips.raceStarted = 1u;
        candidate.raceClips.raceStartTimeMs = tick.timeMs;
        if (first->raceClips.waitsForStart != 0u) {
            Run(first, candidate, tick.timeMs);
        }
    }
}

// The car's own setup.
__device__ inline void Reset(
        const HipPackedStaticConfigurationHeader *first,
        HipCandidatePhysicsState &candidate) {
    RaceClipProgress progress = candidate.raceClips.Progress();
    ResetRaceClips(Tables(first), progress);
    candidate.raceClips.SetProgress(progress);
    candidate.raceClips.gravity = first->gravity;
    detail::InstallSetup(candidate, first);
}

// transition::Respawn, which leaves the body's constants as they are.
template<typename Candidate>
__device__ inline bool Respawn(
        Candidate &candidate,
        const HipPackedStaticConfigurationHeader *first,
        std::uint32_t timeMs) {
    const bool clips = first->raceClips.setupCount != 0u;
    const bool triggers = clips && first->raceClips.waitsForStart != 0u;
    if (triggers && candidate.race.playerSpawnLocation.present) {
        Reset(first, candidate);
        detail::UpdateBody(candidate, first);
    }
    const HipPackedStaticConfigurationHeader *configuration =
            CarConfiguration(first, candidate);
    if (clips && candidate.race.playerSpawnLocation.present) {
        // Placing the body takes its new centre of mass.
        detail::CopyBody(candidate.body, configuration->dynaParameters);
    }
    if (!transition::Respawn(candidate, configuration)) {
        return false;
    }
    if (clips) {
        if (!triggers) {
            Reset(first, candidate);
        }
        Run(first, candidate, timeMs);
    }
    return true;
}

// The game draws after a frame's ticks, and moves the blocks then.
__device__ inline void MoveBlocks(
        const HipPackedStaticConfigurationHeader *first,
        HipRaceClipState &state,
        std::uint32_t timeMs) {
    const std::uint32_t *without = tuning::Section<std::uint32_t>(
            first, first->ticksWithoutFrame);
    std::uint32_t begin = 0u;
    std::uint32_t end = first->ticksWithoutFrame.count;
    while (begin < end) {
        const std::uint32_t middle = begin + (end - begin) / 2u;
        if (without[middle] == timeMs) return;
        if (without[middle] < timeMs) {
            begin = middle + 1u;
        } else {
            end = middle;
        }
    }
    state.blockClockMs = first->blockClock == HipBlockClock::RaceTime
            ? RaceTimeMs(state, timeMs)
            : first->raceClockMs + timeMs;
}

// The end of a tick, after everything else that looks at the car.
__device__ inline void FinishStep(
        const HipPackedStaticConfigurationHeader *first,
        HipCandidatePhysicsState &candidate,
        std::uint32_t timeMs) {
    if (first->raceClips.setupCount != 0u) {
        Run(first, candidate, timeMs);
    }
    if (first->blockClock != HipBlockClock::Still) {
        MoveBlocks(first, candidate.raceClips, timeMs);
    }
}

}  // namespace forevervalidator::simulation::hip::race_clips

#endif
