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
    tables.bodySetup = tuning::Section<std::uint32_t>(
            first, packed.bodySetup);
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
    if (packed.carChangesOfAction.count != 0u) {
        tables.carChangesOfAction = tuning::Section<RaceCarChanges>(
                first, packed.carChangesOfAction);
        tables.carChanges = tuning::Section<std::uint8_t>(
                first, packed.carChanges);
    }
    if (packed.carPointHeightOfSetup.count != 0u) {
        tables.carPointHeightOfSetup = tuning::Section<float>(
                first, packed.carPointHeightOfSetup);
    }
    tables.bodyAsOnGround = packed.bodyAsOnGround != 0u;
    if (packed.clipScripts.count != 0u) {
        tables.clipScripts = tuning::Section<RaceClipScriptRange>(
                first, packed.clipScripts);
        tables.scriptBytes = tuning::Section<std::uint8_t>(
                first, packed.scriptBytes);
        tables.countsDistance = packed.countsDistance != 0u;
    }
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
        const HipPackedStaticConfigurationHeader *configuration,
        bool asOnGround) {
    const ReplayVehicleTuningBodyAirResponse &air =
            configuration->tuning.bodyAirResponse;
    CopyBody(candidate.body, configuration->dynaParameters);
    if (!asOnGround &&
        !vehicle::force_detail::IsGroundContact(candidate.vehicle)) {
        candidate.body.parameters.forceScale = air.airborneSolidFeedback1;
        candidate.body.parameters.linearDampingScale =
                air.airborneSolidFeedback0;
    }
    transition::RefreshPhysicalParameters(candidate);
    candidate.vehicle.engine.engineInputMax =
            configuration->tuning.gearedDrive.input.engineInputMaximum;
    candidate.vehicle.gearedDrive.wheelLongitudinalSpan =
            configuration->wheelLongitudinalSpan;
}

// ReplayVehicleSimulation::ChangeCar. `setup` is the one the car in the race
// has; returns the one the car that takes its place was left in. Only on maps
// that change cars, so it stays out of the way of the others.
template<typename Candidate>
__device__ __noinline__ std::uint32_t ChangeCar(
        const HipPackedStaticConfigurationHeader *first,
        Candidate &candidate,
        std::uint32_t setup,
        std::uint32_t car) {
    HipRaceClipState &state = candidate.raceClips;
    const std::uint32_t before = first[setup].car;
    if (before == car) {
        return setup;
    }
    state.parkedSetups[before] = static_cast<std::uint16_t>(setup);
    setup = state.parkedSetups[car];
    state.car = static_cast<std::uint16_t>(car);
    const HipPackedStaticConfigurationHeader *configuration = first + setup;

    const float raised = configuration->dynaParameters.localCenterOfMass.y;
    for (CHmsDyna::CHmsStateDyna *body :
         {&candidate.body.current, &candidate.body.write,
          &candidate.body.temporary}) {
        const GmVec3 &up = body->rotation.basisY;
        body->position.x += up.x * raised;
        body->position.y += up.y * raised;
        body->position.z += up.z * raised;
    }

    // What a car has from its model and what no reset gives back.
    HipVehicleState &vehicle = candidate.vehicle;
    const VehicleInitialParameters &initial = configuration->initialParameters;
    vehicle.reverseGearSpeedThreshold = initial.reverseGearSpeedThreshold;
    vehicle.water.boxLocal = initial.waterBoxLocal;
    vehicle.feedback.forwardSpring.value = 0.0f;
    vehicle.feedback.forwardSpring.target = 0.0f;
    vehicle.feedback.forwardSpring.velocity = 0.0f;
    vehicle.feedback.sideSpring.value = 0.0f;
    vehicle.feedback.sideSpring.target = 0.0f;
    vehicle.feedback.sideSpring.velocity = 0.0f;
    vehicle.feedback.ramp0 = 0.0f;
    vehicle.feedback.ramp1 = 0.0f;
    vehicle.gearedDrive.burnoutBaseRadius = 1.0f;
    vehicle.gearedDrive.burnoutTargetRadius = 2.0f;
    for (std::uint32_t index = 0u; index < vehicle.wheels.count; ++index) {
        HipWheelState &wheel = vehicle.wheels.values[index];
        const VehicleWheelDefinition &definition =
                facts::Wheel(configuration, index);
        wheel.killsLateralSpeedOnContact =
                definition.killsLateralSpeedOnContact;
        wheel.axle = static_cast<std::uint32_t>(definition.axle);
        wheel.forceApplicationPoint = definition.forceApplicationPoint;
        wheel.restPose.rotation = definition.restSurfacePose.rotation;
        wheel.previousPhysics.contactMaterial =
                CSceneVehicleCar::SSimulationWheel::SState{}.contactMaterial;
        wheel.currentPhysics.contactMaterial =
                wheel.previousPhysics.contactMaterial;
    }
    InstallSetup(candidate, configuration);

    transition::BeginRaceSimulation(vehicle.integration);
    vehicle.turbo.rouletteTickOrigin =
            state.raceStarted != 0u ? state.raceStartTimeMs : 0u;
    transition::detail::ResetVehicleBetweenFrames(candidate, configuration);
    return setup;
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

// ReplayVehicleSimulation::TurnMagnets
__device__ inline void TurnMagnets(
        const HipPackedStaticConfigurationHeader *first,
        HipCandidatePhysicsState &candidate) {
    const HipPackedStaticConfigurationHeader *setup =
            CarConfiguration(first, candidate);
    if (setup->magnets == 0u) return;
    candidate.raceClips.gravity = ::race_clips::MagnetGravity(
            candidate.body.write.rotation, setup->strongMagnets != 0u,
            candidate.vehicle.frameHistory.physicsPrevious.forwardSpeed,
            setup->linearSpeedCap,
            first->raceClips.strongMagnetsOf13 != 0u);
}

// ReplayVehicleSimulation::DrawFrame. Whether another car came.
template<typename Candidate>
__device__ __noinline__ bool Run(
        const HipPackedStaticConfigurationHeader *first,
        Candidate &candidate,
        std::uint32_t timeMs) {
    HipRaceClipState &state = candidate.raceClips;
    if (candidate.race.progress.raceCompleted ||
        (first->raceClips.waitsForStart != 0u && state.raceStarted == 0u)) {
        return false;
    }
    const std::uint32_t raceTimeMs = RaceTimeMs(state, timeMs);
    CHmsDyna::CHmsStateDyna &body = candidate.body.current;
    const float speedKmh =
            ::race_clips::Dot(body.rotation.basisZ, body.linearSpeed) * 3.6f;
    RaceClipProgress progress = state.Progress();
    RaceClipBody moved{body.position, body.linearSpeed, body.angularSpeed};
    const RaceCarUpdate update = AdvanceRaceClips(
            Tables(first), {body.rotation, body.position}, speedKmh,
            raceTimeMs, progress, moved);
    body.position = moved.position;
    body.linearSpeed = moved.speed;
    body.angularSpeed = moved.spin;
    const HipPackedStaticConfigurationHeader *before =
            CarConfiguration(first, candidate);
    TurnMagnets(first, candidate);
    std::uint32_t installed = state.setup;
    for (std::uint32_t index = 0u; index < update.carChangeCount; ++index) {
        installed = detail::ChangeCar(
                first, candidate, installed, update.carChanges[index]);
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
    if (update.body != RaceCarUpdate::NoBody) {
        detail::UpdateBody(
                candidate, first + update.body, update.bodyAsOnGround);
    }
    if (update.freeWheeling != ERaceCarFreeWheeling::Stays) {
        candidate.vehicle.controls.forcedLowSpeedFriction =
                update.freeWheeling == ERaceCarFreeWheeling::Starts;
    }
    return update.carChangeCount != 0u;
}

// transition::PrepareStep with the triggers that act right before the first
// race step.
template<typename Candidate>
__device__ inline void PrepareStep(
        Candidate &candidate,
        const HipControlTick &tick,
        const HipPackedStaticConfigurationHeader *first,
        bool bodyConstantsAreThere = false) {
    transition::PrepareStep(
            candidate, tick, CarConfiguration(first, candidate),
            bodyConstantsAreThere);
    if ((tick.actionFlags & HipControlActionResetAtRaceStart) != 0u) {
        candidate.raceClips.raceStarted = 1u;
        candidate.raceClips.raceStartTimeMs = tick.timeMs;
        if (first->raceClips.waitsForStart != 0u) {
            Run(first, candidate, tick.timeMs);
        }
    }
}

// ReplayVehicleSimulation::ResetRaceClips: the race's own car as it is made.
template<typename Candidate>
__device__ inline void Reset(
        const HipPackedStaticConfigurationHeader *first,
        Candidate &candidate) {
    if (CarConfiguration(first, candidate)->car != 0u) {
        detail::ChangeCar(first, candidate, candidate.raceClips.setup, 0u);
    }
    RaceClipProgress progress = candidate.raceClips.Progress();
    ResetRaceClips(Tables(first), progress);
    candidate.raceClips.SetProgress(progress);
    candidate.raceClips.gravity = first->gravity;
    detail::InstallSetup(candidate, first);
}

// transition::Respawn, which leaves the body's constants as they are. Not
// `draws`: the scripts of the map see to the frames.
template<typename Candidate>
__device__ inline bool Respawn(
        Candidate &candidate,
        const HipPackedStaticConfigurationHeader *first,
        const HipControlTick &tick,
        bool draws = true) {
    const bool clips = first->raceClips.setupCount != 0u;
    const bool resetsBefore =
            clips && first->raceClips.resetsBeforeRespawn != 0u;
    if (resetsBefore && candidate.race.playerSpawnLocation.present) {
        Reset(first, candidate);
        detail::UpdateBody(
                candidate, first, first->raceClips.bodyAsOnGround != 0u);
    }
    const HipPackedStaticConfigurationHeader *configuration =
            CarConfiguration(first, candidate);
    if (clips && candidate.race.playerSpawnLocation.present) {
        // Placing the body takes its new centre of mass.
        detail::CopyBody(candidate.body, configuration->dynaParameters);
    }
    if (!transition::Respawn(candidate, configuration, tick.controls)) {
        return false;
    }
    if (clips) {
        if (!resetsBefore) {
            Reset(first, candidate);
        }
        if (draws) Run(first, candidate, tick.timeMs);
    }
    return true;
}

// The game draws after a frame's ticks, and moves the blocks then: at the time
// the next tick begins.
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
            ? RaceTimeMs(state, timeMs + 10u)
            : first->raceClockMs + timeMs;
}

// The end of a tick, after everything else that looks at the car.
template<typename Candidate>
__device__ inline void FinishStep(
        const HipPackedStaticConfigurationHeader *first,
        Candidate &candidate,
        std::uint32_t timeMs) {
    if (first->raceClips.setupCount != 0u) {
        // The game gives the car the keys of the next step before it draws a
        // frame. A car that comes in that frame does not get them.
        candidate.raceClips.missesControls =
                Run(first, candidate, timeMs) ? 1u : 0u;
    }
    if (first->blockClock != HipBlockClock::Still) {
        MoveBlocks(first, candidate.raceClips, timeMs);
    }
}

}  // namespace forevervalidator::simulation::hip::race_clips

#endif
