#include "simulation/runtime/replay_simulation_runtime.h"

#include "simulation/backends/optimized_cpu/optimized_cpu_vehicle_forces.h"
#include "simulation/backends/cuda/cuda_backend.h"
#include "simulation/backends/cuda/cuda_vehicle_cpu_reference.h"
#include "simulation/runtime/replay_deterministic_execution.h"
#include "simulation/runtime/replay_finish_time_estimator.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <new>
#include <typeinfo>
#include <utility>

#include "engine/core/binary32_math.h"
#include "engine/physics/geometry/gm_surface.h"
#include "engine/rendering/plug_tree.h"
#include "engine/physics/dynamics/hms_item.h"
#include "engine/physics/collision/gm_collision_buffer.h"
#include "simulation/backends/simulation_backend.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_car_step.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_static_surface_transform_cache.h"
#include "simulation/runtime/replay_environment.h"
#include "simulation/replay/replay_map_scene.h"
#include "simulation/runtime/replay_physics_world.h"
#include "simulation/runtime/replay_vehicle_body.h"
#include "simulation/runtime/replay_vehicle_simulation.h"
#include "simulation/runtime/replay_validation_spawn.h"
#include "engine/game/game_random_sequence.h"
#include "engine/game/trackmania_race.h"
namespace {

// The state before the tick that finishes the race is kept every tick where a
// finish is near, otherwise every so many ticks: the ticks in between are run
// again from it once the race is finished.
constexpr std::size_t FinishKeepTicks = 32u;
constexpr float FinishNearDistance = 64.0f;

enum FinishProbePhysicsPath : std::uint8_t {
    FinishProbeReference,
    FinishProbeOptimizedCpu,
    FinishProbeOptimizedCpuCached,
    FinishProbeOptimizedCpuNativeBinary32,
    FinishProbeOptimizedCpuNativeBinary32Cached,
};

class ProjectionHash {
public:
    template<typename T>
    void Add(const T &value) noexcept {
        AddBytes(&value, sizeof(value));
    }

    // A structure with padding, which holds anything: all of its fields instead,
    // and the size of the padding, so that no field is forgotten.
    template<std::size_t Padding, typename T, typename... Fields>
    void AddFields(const T &, const Fields &...fields) noexcept {
        static_assert(sizeof(T) == (sizeof(Fields) + ...) + Padding,
                      "a field is missing");
        (Add(fields), ...);
    }

    void Add(const CTrackManiaPlayer::RuntimeClone &player) noexcept {
        AddFields<3u>(player, player.previousSpawnLocation,
                      player.currentSpawnLocation, player.eventPrepared);
    }

    void Add(const CHmsDyna::CHmsStateDyna &state) noexcept {
        AddFields<3u>(state, state.rotationQuat, state.rotation, state.position,
                      state.linearSpeed, state.linearCorrectionSpeed,
                      state.angularSpeed, state.force, state.torque,
                      state.inverseInertiaWorld, state.tweakedLinearSpeedValid,
                      state.tweakedLinearSpeed);
    }

    void Add(const CSceneVehicle::SEventSlot &slot) noexcept {
        AddFields<3u>(slot, slot.initialized, slot.value);
    }

    template<std::size_t Count>
    void Add(const std::array<CSceneVehicle::SEventSlot, Count> &slots) noexcept {
        for (const CSceneVehicle::SEventSlot &slot : slots) Add(slot);
    }

    void Add(const CSceneVehicle::SWaterState &water) noexcept {
        AddFields<3u>(water, water.boxLocal, water.splashPending,
                      water.splashLocalSpeed);
    }

    void Add(const CSceneVehicleCar::SSimulationWheel::SRealTimeState &wheel)
            noexcept {
        AddFields<4u>(wheel, wheel.damperAbsorb, wheel.damperVelocity,
                      wheel.maxReplacementY, wheel.visualRotation,
                      wheel.contactFrame, wheel.latestContactPoint,
                      wheel.wheelAngularSpeed, wheel.contactPresent,
                      wheel.contactMaterial, wheel.slipping,
                      wheel.peerZAxisInCarLocal, wheel.peerCorpusId,
                      wheel.contactNormalSampleCount,
                      wheel.accumulatedContactNormal, wheel.wheelSpinAngle,
                      wheel.currentVisualSteerAngle,
                      wheel.targetVisualSteerAngle, wheel.rejectedNormalContact,
                      wheel.rejectedNormalContactPoint);
    }

    void Add(const CSceneVehicleCar::SSimulationWheel::SState &wheel) noexcept {
        AddFields<4u>(wheel, wheel.damperAbsorb, wheel.wheelSpinAngle,
                      wheel.currentVisualSteerAngle, wheel.contactMaterial,
                      wheel.contactPresent, wheel.slipping,
                      wheel.worldSurfacePoint, wheel.localSurfacePoint,
                      wheel.visualRotation, wheel.rejectedNormalContact,
                      wheel.rejectedNormalContactPoint);
    }

    void Add(const CSceneVehicleCar::SControls &controls) noexcept {
        AddFields<1u>(controls, controls.lowSpeedGateA, controls.lowSpeedGateB,
                      controls.steeringControl,
                      controls.specialContactResponseGate,
                      controls.currentSteering, controls.forcedLowSpeedFriction,
                      controls.specialContactResponseMode,
                      controls.noGroundFrictionGuard);
    }

    void Add(const CSceneVehicleCar::SEngine &engine) noexcept {
        AddFields<3u>(engine, engine.engineInputMax,
                      engine.lowSpeedFeedbackGateScale,
                      engine.lowSpeedFeedbackFrictionScale,
                      engine.lowSpeedFeedbackForce, engine.engineInputMemory,
                      engine.targetTransmissionInput, engine.slipRpmScale,
                      engine.shiftCooldown, engine.useLowSpeedGateB,
                      engine.gearIndex);
    }

    void Add(const CSceneVehicleCar::SGearedDriveState &drive) noexcept {
        AddFields<2u>(drive, drive.engineState, drive.burnoutPhase,
                      drive.wheelSpeedOverrideActive, drive.frameIso,
                      drive.scaledCurrentForce, drive.burnoutCenter,
                      drive.burnoutBaseRadius, drive.burnoutTargetRadius,
                      drive.burnoutStartTick, drive.burnoutExitStartTick,
                      drive.burnoutContactNormal, drive.burnoutDirection,
                      drive.localSpeed, drive.activeSteerSlowDownScale,
                      drive.wheelDriveSpeedInhibited, drive.inputWindowExceeded,
                      drive.shiftDirection, drive.wheelLongitudinalSpan);
    }

    void Add(const CSceneVehicleCar::SContacts &contacts) noexcept {
        AddFields<4u>(contacts, contacts.bodyImpactState,
                      contacts.lastBodyContactMaterial,
                      contacts.lastWheelContactMaterial,
                      contacts.bodyContactPresent,
                      contacts.lateralSlowDownContactActive,
                      contacts.lateralSlowDownLastTick,
                      contacts.specialContactImpulseCooldownUntil,
                      contacts.frontWheelImpactState,
                      contacts.rearWheelImpactState,
                      contacts.peakRearWheelImpactState,
                      contacts.peakFrontWheelImpactState,
                      contacts.peakBodyImpactState,
                      contacts.peakWheelImpactMaterial,
                      contacts.peakBodyImpactMaterial,
                      contacts.frontWheelImpactBucket,
                      contacts.rearWheelImpactBucket, contacts.bodyImpactBucket,
                      contacts.wheelContactCount, contacts.bodyContactCount,
                      contacts.bodyContactPointSum,
                      contacts.bodyContactNormalSum);
    }

    void Add(const CSceneVehicleCar::SVehicleCarState &state) noexcept {
        const CSceneVehicle::SVehicleState &vehicle = state;
        AddFields<9u>(state, vehicle, state.engineInputMemory,
                      state.airControlRefreshMemory, state.engineControlState,
                      state.shiftDirection, state.hasWheelContact,
                      state.hasBodyContact, state.bodyContactVerticalAngle,
                      state.bodyContactZPositive,
                      state.bodyContactHorizontalAngle,
                      state.noGroundFrictionGuard);
    }

    void Add(const CSceneVehicleCar::SFrameHistory &history) noexcept {
        AddFields<0u>(history, history.physicsPrevious, history.physicsCurrent,
                      history.asyncCurrent, history.asyncPrevious);
    }

    void Add(const CTrackManiaPlayer &player) noexcept {
        Add(player.CaptureRuntimeClone());
    }

    template<typename T>
    void AddOptional(const std::optional<T> &value) noexcept {
        const bool present = value.has_value();
        Add(present);
        if (present) {
            Add(*value);
        }
    }

    template<typename T>
    void AddVector(const std::vector<T> &values) noexcept {
        Add(values.size());
        for (const T &value : values) {
            Add(value);
        }
    }

    void AddBoolVector(const std::vector<bool> &values) noexcept {
        Add(values.size());
        for (bool value : values) {
            Add(value);
        }
    }

    std::uint64_t Value() const noexcept { return value_; }

private:
    void AddBytes(const void *data, std::size_t size) noexcept {
        const auto *bytes = static_cast<const unsigned char *>(data);
        for (std::size_t index = 0u; index < size; ++index) {
            value_ ^= bytes[index];
            value_ *= 1099511628211ull;
        }
    }

    std::uint64_t value_ = 1469598103934665603ull;
};

std::uint64_t HashDynamicBody(
        const ReplayVehicleBody::RuntimeClone &body) {
    ProjectionHash hash;
    hash.AddOptional(body.maxAngularSpeed);
    hash.Add(body.dynaParams);
    hash.Add(body.physicalParameters);
    hash.Add(body.tempState);
    hash.Add(body.writeState);
    hash.Add(body.currentState);
    hash.AddVector(body.pendingCollisionReplacements);
    hash.Add(body.isDynamicActive);
    hash.Add(body.dynamicType);
    hash.Add(body.corpusLocalIso);
    return hash.Value();
}

void AddRaceProgress(ProjectionHash &hash,
                     const ReplayRaceProgress &progress) {
    hash.Add(progress.installedTriggerCount);
    hash.Add(progress.preparedEventCount);
    hash.Add(progress.checkpointCount);
    hash.Add(progress.finishCount);
    hash.Add(progress.freewheelClearCount);
    hash.Add(progress.lastBlockRole);
    hash.Add(progress.lastPrepareTimeMs);
    hash.Add(progress.lastAcceptedBlockId);
    hash.Add(progress.lastContactBlockId);
    hash.Add(progress.currentLapCheckpointCount);
    hash.Add(progress.totalCheckpointEventCount);
    hash.Add(progress.completedLapCount);
    hash.Add(progress.requiredLapCount);
    hash.Add(progress.requiredCheckpointCount);
    hash.Add(progress.raceCompleted);
    if (progress.raceGivenUp) {
        hash.Add(progress.raceGivenUp);
    }
}

void AddStuntState(ProjectionHash &hash,
                   const ReplayStuntSimulationState &state) {
    hash.Add(state.tickTimeMs);
    hash.Add(state.inputQueryTimeOffsetMs);
    hash.Add(state.raceStart);
    hash.Add(state.finishRace);
    hash.Add(state.vehicleLocation);
    hash.Add(state.forwardSpeed);
    hash.Add(state.sideSpeed);
    hash.Add(state.hasWheelContact);
    hash.Add(state.hasBodyContact);
    hash.Add(state.bodyContactVerticalAngle);
    hash.Add(state.bodyContactHorizontalAngle);
    hash.Add(state.noGroundFrictionGuard);
    hash.Add(state.inputLastChangeTimeMs);
}

void AddStuntEvent(ProjectionHash &hash,
                   const ReplayStuntEvent &event) {
    hash.Add(event.figure);
    hash.Add(event.degree);
    hash.Add(event.score);
    hash.Add(event.bonus);
    hash.Add(event.straightLanding);
    hash.Add(event.reverseLanding);
    hash.Add(event.masterJump);
    hash.Add(event.chain);
}

void AddStuntEvents(
        ProjectionHash &hash,
        const std::vector<ReplayStuntEvent> &events) {
    hash.Add(events.size());
    for (const ReplayStuntEvent &event : events) {
        AddStuntEvent(hash, event);
    }
}

void AddWheel(ProjectionHash &hash,
              const CSceneVehicleCar::SSimulationWheel &wheel) {
    hash.Add(wheel.killsLateralSpeedOnContact);
    hash.Add(wheel.axle);
    hash.Add(wheel.rollingRadius);
    hash.Add(wheel.surfaceHandler.RestPose());
    hash.Add(wheel.surfaceHandler.CurrentPose());
    hash.Add(wheel.forceApplicationPoint);
    hash.Add(wheel.realTimeState);
    hash.Add(wheel.previousPhysicsState);
    hash.Add(wheel.currentPhysicsState);
    hash.Add(wheel.previousAsyncState);
    hash.Add(wheel.asyncState);
}


void AddAirControl(ProjectionHash &hash,
                   const CSceneVehicleCar::SAirControl &air) {
    hash.Add(air.refreshMemory);
    hash.Add(air.memoryTick);
    hash.Add(air.memoryAngular);
}

void AddRadiusSteering(
        ProjectionHash &hash,
        const CSceneVehicleCar::SRadiusSteeringState &radius) {
    hash.Add(radius.steerAngle);
    hash.Add(radius.previousSteerSign);
    hash.Add(radius.phase);
}

void AddSlipMemory(
        ProjectionHash &hash,
        const CSceneVehicleCar::SSlipMemoryState &slip) {
    hash.Add(slip.active);
    hash.Add(slip.lastTick);
    hash.Add(slip.startTick);
    hash.Add(slip.elapsedTicks);
    hash.Add(slip.steeringMemoryTick);
    hash.Add(slip.steeringMemorySlip);
}

std::uint64_t HashPowertrain(
        const CSceneVehicleCar::RuntimeClone &car) {
    ProjectionHash hash;
    hash.Add(car.controls);
    hash.Add(car.feedback);
    hash.Add(car.integration);
    hash.Add(car.engine);
    hash.Add(car.turbo);
    AddAirControl(hash, car.airControl);
    AddRadiusSteering(hash, car.radiusSteering);
    AddSlipMemory(hash, car.slipMemory);
    hash.Add(car.gearedDrive);
    hash.Add(car.lastComputeForcesTick);
    hash.Add(car.dynaPartSprings);
    hash.Add(car.forceAccumulators);
    return hash.Value();
}


std::uint64_t HashVehicle(
        const ReplayVehicleSimulation::RuntimeClone &vehicle) {
    const CSceneVehicleCar::RuntimeClone &car = vehicle.car;
    ProjectionHash hash;
    hash.Add(car.vehicle.mobil);
    hash.Add(car.vehicle.vehicleEvents);
    hash.Add(car.vehicle.water);
    hash.Add(car.vehicle.updateAsync);
    hash.Add(car.vehicle.networked);
    hash.Add(car.vehicle.predictionDelayTicks);
    hash.AddOptional(car.vehicle.stateSampleWindow);
    hash.Add(car.vehicle.asyncPeriodSeconds);
    hash.Add(car.wheels.size());
    for (const CSceneVehicleCar::SSimulationWheel &wheel : car.wheels) {
        AddWheel(hash, wheel);
    }
    hash.Add(HashPowertrain(car));
    hash.Add(car.linearSpeedCap);
    hash.Add(car.frameHistory);
    hash.Add(car.reverseGearSpeedThreshold);
    hash.Add(car.contacts);
    hash.AddBoolVector(vehicle.wheelSurfaces.movedByUpdateSurface);
    if (vehicle.raceClips != RaceClipProgress{}) {
        hash.Add(vehicle.raceClips.setup);
        hash.Add(vehicle.raceClips.lastClip);
        hash.Add(vehicle.raceClips.started);
        hash.Add(vehicle.raceClips.crossing);
        hash.Add(vehicle.raceClips.waited);
        if (vehicle.raceClips.distance != 0.0f) {
            hash.Add(vehicle.raceClips.distance);
        }
        if (vehicle.missesControls) hash.Add(true);
        for (const std::uint16_t setup : vehicle.parkedSetups) {
            hash.Add(setup);
        }
    }
    if (!vehicle.scripts.memory.empty()) {
        hash.AddVector(vehicle.scripts.memory);
        hash.Add(vehicle.scripts.respawnCount);
        hash.Add(vehicle.scripts.stopped);
    }
    return hash.Value();
}


std::uint64_t HashRace(const CTrackManiaRace::RuntimeClone &race) {
    ProjectionHash hash;
    hash.Add(race.player);
    hash.AddVector(race.checkpointSlotsPassed);
    hash.AddOptional(race.playerSpawnLocation);
    hash.AddOptional(race.lastAcceptedSpawnLocation);
    hash.Add(race.currentSpawnLocationInitialized);
    hash.Add(race.preparedEventTimeMs);
    hash.Add(race.replayPlayMode);
    hash.Add(race.replayNbLaps);
    AddRaceProgress(hash, race.progress);
    hash.Add(race.replayStuntsEnabled);
    hash.Add(race.replayStuntStateAvailable);
    hash.Add(race.replayStuntsTimeLimitMs);
    hash.Add(race.replayStuntsRaceStartTimeMs);
    AddStuntState(hash, race.replayStuntState);
    for (const CTrackManiaRace::ReplayStuntInputSnapshot &snapshot :
         race.replayStuntInputHistory) {
        hash.Add(snapshot.tickTimeMs);
        hash.Add(snapshot.lastChangeTimeMs);
    }
    hash.Add(race.replayStuntInputHistorySize);
    hash.Add(race.replayStuntLocationHistory);
    hash.Add(race.replayStuntLocationHistorySize);
    hash.Add(race.replayStuntPreviousLocation);
    hash.Add(race.replayStuntTakeoffLocation);
    hash.Add(race.replayStuntRotation);
    hash.Add(race.replayStuntLandingDirection);
    hash.Add(race.replayStuntTakeoffTick);
    hash.Add(race.replayStuntLandingTick);
    hash.Add(race.replayStuntPreviousLandingTick);
    hash.Add(race.replayStuntChain);
    hash.Add(race.replayStuntComboWindowMs);
    hash.Add(race.replayStuntInProgress);
    hash.Add(race.replayStuntMasterJump);
    hash.Add(race.replayStuntBadLanding);
    hash.AddOptional(race.replayStuntScoreAtTimeLimit);
    hash.Add(race.replayStuntFigureScores);
    hash.Add(race.stuntsScore);
    AddStuntEvents(hash, race.stuntEvents);
    return hash.Value();
}

CHmsItem::Properties ReplayVehicleItemProperties() {
    CHmsItem::Properties properties;
    properties.contactInterest = CHmsItem::EContactInterest_Local;
    properties.collisionGroup = CHmsItem::ECollisionGroup_Dynamic;
    properties.dynamicType = CHmsItem::EDynamicType_Normal;
    properties.active = true;
    properties.shadowTexCastedEnabled = true;
    properties.shadowFakeEnabled = true;
    properties.lightLensFlareEnabled = true;
    properties.shadowTexCastedCount = 1u;
    properties.shadowCasterGroupMask = 2u;
    properties.shadowReceiverGroupMask = 0xff6u;
    return properties;
}

}  // namespace

ReplayStuntSimulationState BuildReplayStuntSimulationState(
        const ReplaySimulationStepExecution &execution,
        const CSceneVehicleCar::SVehicleCarState &physics,
        const ReplayControlTick &tick) {
    ReplayStuntSimulationState state;
    state.tickTimeMs = tick.timeMs;
    state.inputQueryTimeOffsetMs = tick.periodMs;
    state.raceStart = tick.actions.resetAtRaceStart;
    state.finishRace = tick.actions.finishRace;
    state.vehicleLocation.Set(
            execution.writeFrame.rotation,
            execution.writeFrame.position);
    state.forwardSpeed = physics.forwardSpeed;
    state.sideSpeed = physics.sideSpeed;
    state.hasWheelContact = physics.hasWheelContact;
    state.hasBodyContact = physics.hasBodyContact;
    state.bodyContactVerticalAngle = physics.bodyContactVerticalAngle;
    state.bodyContactHorizontalAngle = physics.bodyContactHorizontalAngle;
    state.noGroundFrictionGuard = physics.noGroundFrictionGuard;
    state.inputLastChangeTimeMs = tick.stuntsInput.lastChangeTimeMs;
    return state;
}

struct ReplaySimulationRuntime::State : CHmsCollisionSubstepObserver,
                                        CHmsDyna::ContactCheckObserver {
    struct Snapshot {
        RuntimeClone runtime;
        CTrackManiaRace::RuntimeClone race;
    };

    State(CTrackManiaRace &race,
          forevervalidator::SimulationBackend requestedBackend)
        : vehicle(race),
          race(race),
          backend(forevervalidator::simulation::ResolveLeafBackend(
                  requestedBackend)) {
        race.SetCurrentTransformCheckpointFreewheelClearEnabled(
                backend == forevervalidator::SimulationBackend::Reference ||
                backend == forevervalidator::SimulationBackend::OptimizedCpu ||
                backend == forevervalidator::SimulationBackend::Cuda ||
                backend == forevervalidator::SimulationBackend::Hip ||
                backend == forevervalidator::SimulationBackend::Vulkan);
    }

    void BeforeCollisionSubstep(CHmsCorpus &corpus, float dt) override;
    void AfterCollisionSubstep(CHmsCorpus &corpus, float dt) override;

    ReplayPhysicsWorld world;
    ReplayEnvironment environment;
    ReplayVehicleBody body;
    ReplayVehicleSimulation vehicle;
    CTrackManiaRace &race;
    forevervalidator::SimulationBackend backend;
    const ReplaySimulationDefinition *definition = nullptr;
    bool staticSceneReady = false;
    bool firstStep = true;
    bool stuntsEnabled = false;
    // Whether the map has race clips, scripts or blocks that move: then every
    // tick has more to do than the car.
    enum class Scenery : std::uint8_t { Still, Moving };
    Scenery scenery = Scenery::Moving;
    bool recordContactChecks = false;
    // What RunPlainTicks has found out for its ticks. Holds until something
    // else than they changes the race.
    struct PlainTicks {
        OptimizedCpuCarStep step;
        bool isReady = false;
        // No curve has changed while the latest revision is this one.
        std::uint64_t curveRevision = 0u;
        // The ticks that go the general way before it is asked again.
        std::uint32_t refused = 0u;
        // Whether the zone is open for such ticks. It stays so from call to
        // call. Meanwhile the boxes of the car's tree wait, and the car's block
        // has what its objects have, so that all else has to call EndPlainTicks
        // before it reads the one or changes the other.
        bool isOpen = false;
    };
    PlainTicks plain;

    void OpenPlainTicks(void) {
        if (!plain.isOpen) {
            world.Zone().OpenOptimizedCpuPlainTicks(
                    *optimizedCpuStaticTransforms, optimizedCpuVehicleForces);
            plain.isOpen = true;
        }
    }
    void ClosePlainTicks(void) {
        if (plain.isOpen) {
            plain.isOpen = false;
            world.Zone().CloseOptimizedCpuPlainTicks(
                    *optimizedCpuStaticTransforms, optimizedCpuVehicleForces);
        }
    }
    void EndPlainTicks(void) {
        ClosePlainTicks();
        plain.isReady = false;
    }
    std::vector<GmIso4> contactCheckShapes;
    std::vector<ReplaySimulationRuntime::ContactCheckBody> contactCheckBodies;

    // How many frames the game drew between a tick and the next one.
    std::uint32_t FramesAfter(std::uint32_t timeMs) const noexcept {
        const std::vector<std::uint32_t> &without =
                definition->ticksWithoutFrame;
        if (std::binary_search(without.begin(), without.end(), timeMs)) {
            return 0u;
        }
        const std::vector<std::uint32_t> &more =
                definition->ticksWithMoreFrames;
        const auto found =
                std::equal_range(more.begin(), more.end(), timeMs);
        return 1u + static_cast<std::uint32_t>(found.second - found.first);
    }

    // While the car runs through its finish again, what its steps have left of
    // its view waits. The state it comes back to is one of CapturePhysicsClone.
    class CarViewWait {
    public:
        explicit CarViewWait(State &state) noexcept : state_(state) {
            state_.optimizedCpuVehicleForces.SwapCarView();
        }
        ~CarViewWait() {
            state_.optimizedCpuVehicleForces.DiscardCarView();
            state_.optimizedCpuVehicleForces.SwapCarView();
        }
        CarViewWait(const CarViewWait &) = delete;
        CarViewWait &operator=(const CarViewWait &) = delete;

    private:
        State &state_;
    };

    // Works out what the steps have left of the car's view, with the rounding
    // of the steps whoever asks.
    void SettleCar(void) {
        if (!optimizedCpuVehicleForces.HasCarView()) {
            return;
        }
        const tmnf::simulation::DeterministicExecutionScope scope;
        optimizedCpuVehicleForces.SettleCar();
    }

    void Respawn(const ReplayControlTick &tick,
                 std::uint32_t count,
                 ReplaySimulationStepExecution &execution) {
        for (; count != 0u; --count) {
            if (vehicle.Respawn(tick.timeMs, body)) {
                ++execution.respawnExecutedCount;
                race.ApplyReplayStuntRespawnPenalty(tick.timeMs);
            }
        }
    }

    // What the player did in the tick, and the frames drawn before its physics.
    void BeforePhysics(const ReplayControlTick &tick,
                       ReplaySimulationStepExecution &execution) {
        std::uint32_t respawns = tick.actions.respawnAtCheckpointCount;
        if (vehicle.HearsInputs()) {
            for (std::uint32_t index = 0u; index < tick.scriptInputs.count;
                 ++index) {
                const ReplayScriptInput &input =
                        tick.scriptInputs.inputs[index];
                const bool handled =
                        vehicle.RunScriptInput(input, tick.timeMs, body);
                if (input.kind == ReplayScriptInputKind::Respawn &&
                    input.value != 0 && respawns != 0u) {
                    --respawns;
                    if (!handled) Respawn(tick, 1u, execution);
                }
            }
        }
        Respawn(tick, respawns, execution);
        if (!vehicle.HasRaceClips()) return;
        vehicle.RunScriptFrames(tick.timeMs, body,
                                FramesAfter(tick.timeMs - tick.periodMs));
        environment.SetGravity(vehicle.Gravity());
    }

    // What is read of the car's frames after a native tick.
    void ShowFrames(ReplaySimulationStepExecution &execution) noexcept {
        const CHmsDyna &dyna = body.Dyna();
        execution.simulatedFrame.position = dyna.CurrentState().position;
        execution.writeFrame.rotation = dyna.WriteState().rotation;
        execution.writeFrame.position = dyna.WriteState().position;
    }

    void UpdateStunts(const CSceneVehicleCar &car,
                      const ReplayControlTick &tick,
                      const ReplaySimulationStepExecution &execution) {
        race.SetReplayStuntSimulationState(BuildReplayStuntSimulationState(
                execution, car.ReplayPhysicsState(), tick));
        race.UpdateStunts();
    }

    void AfterScriptedStep(const ReplayControlTick &tick,
                           ReplaySimulationStepExecution &execution) {
        vehicle.SteppedForScripts(body);
        for (std::uint32_t count = vehicle.TakeScriptRespawns(); count != 0u;
             --count) {
            ++execution.respawnExecutedCount;
            race.ApplyReplayStuntRespawnPenalty(tick.timeMs);
        }
    }

    // The game draws after a frame's ticks, and moves the blocks then: at the
    // time the next tick begins.
    void MoveBlocks(const ReplayControlTick &tick) noexcept {
        if (definition->blockPeriodsMs.empty() ||
            FramesAfter(tick.timeMs) == 0u) {
            return;
        }
        world.MoveBlocks(definition->blocksMoveFromRaceStart
                                 ? vehicle.RaceTimeMs(tick.timeMs +
                                                      tick.periodMs)
                                 : definition->raceClockMs + tick.timeMs);
    }

    // A tick's contact checks, logged afresh while asked (let go once the
    // step is done).
    void BeginContactChecks() {
        contactCheckShapes.clear();
        contactCheckBodies.clear();
        if (recordContactChecks) body.Dyna().SetContactCheckObserver(this);
    }

    // Each shape where the contact search finds it: its tree's location
    // composed down from the car's corpus, as the search composes it.
    void OnContactCheck() override {
        const std::vector<CPlugTree *> &shapes = vehicle.CollisionModel().ShapesInArchiveOrder();
        contactCheckBodies.push_back({body.Dyna().CurrentState().rotationQuat,
                                      body.Dyna().CurrentState().position,
                                      vehicle.CarScale(),
                                      world.BlockClockMs(),
                                      static_cast<std::uint32_t>(
                                              vehicle.CarNumber())});
        const std::size_t first = contactCheckShapes.size();
        GmIso4 identity;
        identity.SetIdentity();
        contactCheckShapes.resize(first + shapes.size(), identity);
        const CPlugTree *root = body.Corpus().CollisionTree();
        if (root == nullptr) return;
        const auto visit = [&](const auto &self, const CPlugTree &tree, const GmIso4 &parent) -> void {
            GmIso4 iso;
            tree.ComposeCollisionIso(parent, iso);
            for (std::size_t index = 0u; index < shapes.size(); ++index) {
                if (shapes[index] == &tree) contactCheckShapes[first + index] = iso;
            }
            for (u32 child = 0u; child < tree.GetChildCount(); ++child) {
                if (const CPlugTree *next = tree.GetChild(child)) self(self, *next, iso);
            }
        };
        visit(visit, *root, *body.Corpus().LocationIso());
    }
    Phase phase = Phase::Detached;
    forevervalidator::simulation::OptimizedCpuVehicleForceContext
            optimizedCpuVehicleForces;
    std::unique_ptr<OptimizedCpuStaticSurfaceTransformCache>
            optimizedCpuStaticTransforms;
    std::optional<forevervalidator::FinishTimeEstimate> finishTime;
    bool captureFinishTransition = false;
    bool finishTransitionFound = false;
    bool finishBeforeSubstep = false;
    double finishElapsedSeconds = 0.0;
    double finishSubstepStartSeconds = 0.0;
    float finishSubstepDurationSeconds = 0.0f;
    std::optional<Snapshot> finishSubstepSnapshot;
    // The state before the first of finishTicks, and the ticks since then.
    Snapshot finishTickSnapshot;
    std::uint32_t finishTickRandomState = 0u;
    std::vector<ReplayControlTick> finishTicks;
    std::vector<GmVec3> finishPlaces;
    bool repeatingFinishTicks = false;

    // Whether nothing but the finish is left of the race.
    bool FinishIsNext() const noexcept {
        const ReplayRaceProgress &progress = race.Progress();
        return progress.currentLapCheckpointCount >=
                       progress.requiredCheckpointCount &&
               (progress.requiredLapCount == 0u ||
                progress.completedLapCount + 1u >= progress.requiredLapCount);
    }

    bool IsNearFinish() noexcept {
        const GmVec3 &position = body.Dyna().CurrentState().position;
        for (const GmVec3 &place : finishPlaces) {
            if (std::fabs(position.x - place.x) < FinishNearDistance &&
                std::fabs(position.y - place.y) < FinishNearDistance &&
                std::fabs(position.z - place.z) < FinishNearDistance) {
                return true;
            }
        }
        return false;
    }
};

void ReplaySimulationRuntime::State::BeforeCollisionSubstep(
        CHmsCorpus &corpus, float dt) {
    (void)dt;
    if (!captureFinishTransition || finishTransitionFound ||
        &corpus != &body.Corpus()) {
        return;
    }
    optimizedCpuVehicleForces.FinishWheels();
    Snapshot snapshot;
    snapshot.runtime.world = world.CaptureRuntimeClone();
    snapshot.runtime.body = body.CaptureRuntimeClone();
    snapshot.runtime.vehicle = vehicle.CaptureRuntimeClone();
    snapshot.runtime.finishTime = finishTime;
    snapshot.runtime.firstStep = firstStep;
    snapshot.runtime.stuntsEnabled = stuntsEnabled;
    snapshot.race = race.CaptureRuntimeClone();
    finishSubstepSnapshot = std::move(snapshot);
    finishSubstepStartSeconds = finishElapsedSeconds;
    finishBeforeSubstep = race.Progress().raceCompleted;
}

void ReplaySimulationRuntime::State::AfterCollisionSubstep(
        CHmsCorpus &corpus, float dt) {
    if (!captureFinishTransition || &corpus != &body.Corpus()) {
        return;
    }
    if (!finishTransitionFound && !finishBeforeSubstep &&
        race.Progress().raceCompleted) {
        finishTransitionFound = true;
        finishSubstepDurationSeconds = dt;
    }
    finishElapsedSeconds += static_cast<double>(dt);
}

ReplaySimulationRuntime::ReplaySimulationRuntime(
        CTrackManiaRace &race,
        forevervalidator::SimulationBackend backend)
    : state_(std::make_unique<State>(race, backend)) {}

ReplaySimulationRuntime::~ReplaySimulationRuntime() = default;

ReplaySimulationRunResult ReplaySimulationRuntime::Start(
        const ReplaySimulationDefinition &definition,
        ReplayMapScene &mapScene,
        const GmIso4 &spawnLocation,
        const ReplayControlTick &firstTick,
        std::uint32_t validationSeed) {
    State &state = *state_;
    state.EndPlainTicks();
    state.optimizedCpuVehicleForces.Reset();
    state.plain.refused = 0u;
    state.finishTime.reset();
    state.captureFinishTransition = false;
    state.finishTransitionFound = false;
    state.finishSubstepSnapshot.reset();
    state.finishTicks.clear();
    state.finishTicks.reserve(FinishKeepTicks);
    state.definition = &definition;
    const ReplayMapSceneResult sceneResult = state.world.ConnectMapScene(
            mapScene, &state.vehicle.Car(), state.race);
    if (sceneResult != ReplayMapSceneResult::Ready) {
        return MapReplaySceneResult(sceneResult);
    }
    state.finishPlaces = state.race.FinishPlaces();

    state.body.InitializeAtSpawn(
            definition.vehicle.dynaParameters, spawnLocation);
    state.body.ConstructItem(ReplayVehicleItemProperties());
    state.body.BuildCorpus();
    state.body.InstallEmptyCollisionTree();
    state.environment.Build(definition.environment);
    state.world.ForgetEnvironment();
    state.environment.InstallWater(
            state.world.Zone(),
            state.world.CollisionZone(),
            definition.environment.water);
    state.world.AddVehicleBody(state.body.Corpus());
    state.staticSceneReady = mapScene.IsActive();

    const ReplayVehiclePreparationResult vehicleResult = state.vehicle.Start(
            definition, firstTick, state.body, state.staticSceneReady);
    if (vehicleResult != ReplayVehiclePreparationResult::Ready) {
        return ReplaySimulationRunResult::VehicleCollisionModelFailed;
    }
    const std::optional<ReplayDynaParameters> parameters =
            state.vehicle.BuildDynaParameters();
    if (parameters.has_value()) {
        state.body.InstallDynaParameters(*parameters);
    }
    state.stuntsEnabled = firstTick.actions.enableStuntsSimulation;
    state.race.ConfigureReplayStuntsSimulation(
            state.stuntsEnabled,
            firstTick.actions.stuntsTimeLimitMs);
    const std::optional<GmIso4> scriptSpawn =
            state.vehicle.TakeScriptSpawn(firstTick);
    state.body.SetSpawnLocation(
            BuildReplayValidationSpawnLocation(
                    scriptSpawn.value_or(spawnLocation), validationSeed));
    state.vehicle.RunStartTriggers(firstTick, state.body);
    state.world.MoveBlocks(
            definition.blocksMoveFromRaceStart
                    ? 0u
                    : definition.raceClockMs + firstTick.timeMs -
                              firstTick.periodMs);
    state.scenery = state.vehicle.HasRaceClips() ||
                            !definition.blockPeriodsMs.empty()
                    ? State::Scenery::Moving
                    : State::Scenery::Still;
    state.optimizedCpuVehicleForces.SetScripts(
            {state.vehicle.HasScripts() ? &state.vehicle.ScriptCallsInStep()
                                        : nullptr,
             state.vehicle.ScriptsRunInStep()});
    state.optimizedCpuVehicleForces.SetSizeMayChange(
            state.vehicle.ScriptsChangeSize());
    // Clips without sizes put in other cars and tunings, which BeginTick sees,
    // and move the car between ticks.
    state.optimizedCpuVehicleForces.SetCarStaysTheSame(
            !state.vehicle.ChangesSize());
    state.firstStep = true;
    state.phase = Phase::Idle;
    return ReplaySimulationRunResult::Success;
}

void ReplaySimulationRuntime::PrepareOptimizedCpuStaticTransforms(
        OptimizedCpuMeshSidecars *kept) noexcept {
    State &state = *state_;
    state.EndPlainTicks();
    state.optimizedCpuStaticTransforms.reset();
    if (!forevervalidator::simulation::UsesOptimizedCpuFoundation(
                state.backend) ||
        state.definition == nullptr || state.phase != Phase::Idle) {
        return;
    }
    // They hold for surfaces that always collide.
    const RaceClipPlan &clips = state.definition->raceClips;
    if (clips.scripts != nullptr && clips.scripts->switchesStaticBlocks) {
        return;
    }
    try {
        auto transforms =
                std::make_unique<OptimizedCpuStaticSurfaceTransformCache>();
        if (transforms->TryRebuild(state.world.CollisionZone(), kept)) {
            state.optimizedCpuStaticTransforms = std::move(transforms);
        }
    } catch (const std::bad_alloc &) {
    }
}

void ReplaySimulationRuntime::
CertifyOptimizedCpuStaticTransformsForAdvance(void) noexcept {
    State &state = *state_;
    if (state.optimizedCpuStaticTransforms != nullptr) {
        CPlugTree *movingTree = state.body.Corpus().CollisionTree();
        if (!state.optimizedCpuStaticTransforms->IsCertifiedFor(
                    state.world.CollisionZone())) {
            state.EndPlainTicks();
        }
        state.optimizedCpuStaticTransforms->CertifyForRuntimeAdvance(
                state.world.CollisionZone(), movingTree);
    }
}

ReplaySimulationStepExecution ReplaySimulationRuntime::Step(
        const ReplayControlTick &tick) {
    if (state_->backend == forevervalidator::SimulationBackend::Cuda ||
        state_->backend == forevervalidator::SimulationBackend::Hip ||
        state_->backend == forevervalidator::SimulationBackend::Vulkan) {
        ReplaySimulationStepExecution execution;
        execution.result =
                ReplaySimulationRunResult::CudaExecutionFailed;
        return execution;
    }
    return StepOnProcessor(tick);
}

ReplaySimulationStepExecution ReplaySimulationRuntime::StepOnProcessor(
        const ReplayControlTick &tick) {
    State &state = *state_;
    state.SettleCar();
    ReplaySimulationStepExecution execution;
    if (state.definition == nullptr || state.phase != Phase::Idle) {
        execution.result = ReplaySimulationRunResult::InvalidControlTimeline;
        return execution;
    }
    state.EndPlainTicks();
    state.race.ClearAcceptedCheckpointEvents();
    const bool finishPreCaptured =
            !state.captureFinishTransition &&
            !state.race.Progress().raceCompleted &&
            CaptureRuntimeClone(state.finishTickSnapshot.runtime);
    state.finishTicks.clear();
    if (finishPreCaptured) {
        state.race.CaptureFinishTickClone(
                state.finishTickSnapshot.race);
    }
    state.phase = Phase::Stepping;

    if (!state.firstStep) {
        state.vehicle.PrepareStep(tick, state.body);
    }

    CSceneVehicleCar &car = state.vehicle.Car();
    car.EnableAbsorbContactCallback(1);
    car.EnablePhysicsUpdates(!tick.actions.suppressVehicleForceCallbacks);
    state.world.InstallEnvironment(
            state.environment,
            state.definition->environment,
            !tick.actions.suppressVehicleForceCallbacks);
    state.world.SetSimulationTime(tick);

    state.BeforePhysics(tick, execution);

    state.BeginContactChecks();
    state.world.Step();
    state.body.Dyna().SetContactCheckObserver(nullptr);
    execution.simulatedFrame = state.body.CaptureCurrentFrame();
    execution.writeFrame = state.body.CaptureWriteState();
    if (state.stuntsEnabled) {
        const CSceneVehicleCar::SVehicleCarState &physics =
                car.ReplayPhysicsState();
        const ReplayStuntSimulationState stuntState =
                BuildReplayStuntSimulationState(
                        execution, physics, tick);
        state.race.SetReplayStuntSimulationState(stuntState);
        state.race.UpdateStunts();
    }
    state.vehicle.RunRaceClips(tick.timeMs, state.body);
    state.AfterScriptedStep(tick, execution);
    state.MoveBlocks(tick);
    execution.finishTickMs = state.vehicle.FinishTimeMs();
    state.firstStep = false;
    state.phase = Phase::Idle;
    if (finishPreCaptured &&
        !state.finishTickSnapshot.race.progress.raceCompleted &&
        state.race.Progress().raceCompleted) {
        EstimateFinishTime(
                tick, FinishProbeReference,
                state.finishTickSnapshot.runtime,
                state.finishTickSnapshot.race);
    }
    execution.finishTime = state.finishTime;
    return execution;
}

ReplaySimulationStepExecution ReplaySimulationRuntime::StepOptimizedCpu(
        const ReplayControlTick &tick) {
    State &state = *state_;
    state.SettleCar();
    ReplaySimulationStepExecution execution;
    if (state.definition == nullptr || state.phase != Phase::Idle) {
        execution.result = ReplaySimulationRunResult::InvalidControlTimeline;
        return execution;
    }
    if (state.stuntsEnabled &&
        !state.definition->optimizedCpuStadiumSpecializationsEnabled) {
        return Step(tick);
    }
    state.EndPlainTicks();
    state.race.ClearAcceptedCheckpointEvents();
    const bool finishPreCaptured =
            !state.captureFinishTransition &&
            !state.race.Progress().raceCompleted &&
            CaptureRuntimeClone(state.finishTickSnapshot.runtime);
    state.finishTicks.clear();
    if (finishPreCaptured) {
        state.race.CaptureFinishTickClone(
                state.finishTickSnapshot.race);
    }
    state.phase = Phase::Stepping;

    if (!state.firstStep) {
        state.vehicle.PrepareStep(tick, state.body);
    }

    CSceneVehicleCar &car = state.vehicle.Car();
    car.EnableAbsorbContactCallback(1);
    car.EnablePhysicsUpdates(!tick.actions.suppressVehicleForceCallbacks);
    state.world.InstallEnvironment(
            state.environment,
            state.definition->environment,
            !tick.actions.suppressVehicleForceCallbacks);
    state.world.SetSimulationTime(tick);

    state.BeforePhysics(tick, execution);

    state.BeginContactChecks();
    if (state.optimizedCpuStaticTransforms != nullptr &&
        state.optimizedCpuStaticTransforms->IsCertifiedFor(
                state.world.CollisionZone())) {
        state.world.StepOptimizedCpuCached(
                *state.optimizedCpuStaticTransforms);
    } else {
        state.world.StepOptimizedCpu();
    }
    state.body.Dyna().SetContactCheckObserver(nullptr);
    execution.simulatedFrame = state.body.CaptureCurrentFrame();
    execution.writeFrame = state.body.CaptureWriteState();
    if (state.stuntsEnabled) {
        const CSceneVehicleCar::SVehicleCarState &physics =
                car.ReplayPhysicsState();
        const ReplayStuntSimulationState stuntState =
                BuildReplayStuntSimulationState(
                        execution, physics, tick);
        state.race.SetReplayStuntSimulationState(stuntState);
        state.race.UpdateStunts();
    }
    state.vehicle.RunRaceClips(tick.timeMs, state.body);
    state.AfterScriptedStep(tick, execution);
    state.MoveBlocks(tick);
    execution.finishTickMs = state.vehicle.FinishTimeMs();
    state.firstStep = false;
    state.phase = Phase::Idle;
    const std::uint8_t finishPath =
            state.optimizedCpuStaticTransforms != nullptr &&
                    state.optimizedCpuStaticTransforms->IsCertifiedFor(
                            state.world.CollisionZone())
            ? FinishProbeOptimizedCpuCached
            : FinishProbeOptimizedCpu;
    if (finishPreCaptured &&
        !state.finishTickSnapshot.race.progress.raceCompleted &&
        state.race.Progress().raceCompleted) {
        EstimateFinishTime(
                tick, finishPath,
                state.finishTickSnapshot.runtime,
                state.finishTickSnapshot.race);
    }
    execution.finishTime = state.finishTime;
    return execution;
}

ReplaySimulationStepExecution
ReplaySimulationRuntime::StepOptimizedCpuNativeBinary32(
        const ReplayControlTick &tick) {
    ReplaySimulationStepExecution execution;
    StepOptimizedCpuNativeBinary32(tick, execution);
    return execution;
}

void ReplaySimulationRuntime::StepOptimizedCpuNativeBinary32(
        const ReplayControlTick &tick,
        ReplaySimulationStepExecution &execution) {
    State &state = *state_;
    if (state.definition == nullptr || state.phase != Phase::Idle) {
        execution = {};
        execution.result = ReplaySimulationRunResult::InvalidControlTimeline;
        return;
    }
    state.EndPlainTicks();
    execution.result = ReplaySimulationRunResult::Success;
    execution.respawnExecutedCount = 0u;
    state.race.ClearAcceptedCheckpointEvents();
    if (state.firstStep || state.scenery != State::Scenery::Still ||
        state.stuntsEnabled || tick.actions.establishRaceSpawn ||
        tick.actions.suppressVehicleForceCallbacks ||
        tick.actions.resetAtRaceStart ||
        tick.actions.enableStuntsSimulation ||
        tick.actions.respawnAtCheckpointCount != 0u) {
        state.SettleCar();
    }
    const bool finishPreCaptured =
            !state.captureFinishTransition &&
            !state.race.Progress().raceCompleted &&
            KeepFinishTick(tick);
    state.phase = Phase::Stepping;

    if (!state.firstStep) {
        state.vehicle.PrepareStep(tick, state.body);
    }

    CSceneVehicleCar &car = state.vehicle.Car();
    car.EnsurePhysicsCallbacks(
            1,
            tick.actions.suppressVehicleForceCallbacks ? 0 : 1);
    state.world.InstallEnvironment(
            state.environment,
            state.definition->environment,
            !tick.actions.suppressVehicleForceCallbacks);
    state.world.SetSimulationTime(tick);

    if (state.scenery == State::Scenery::Still) {
        state.Respawn(tick, tick.actions.respawnAtCheckpointCount, execution);
    } else {
        state.BeforePhysics(tick, execution);
        state.optimizedCpuVehicleForces.SetSizeMayChange(
                state.vehicle.ScriptsChangeSize());
    }

    // Another car may have come since.
    CSceneVehicleCar &driven = state.vehicle.Car();
    CHmsItem *enabledItem = driven.HmsItem();
    CHmsItem::CCallback *enabledComputeForcesCallback =
            enabledItem != nullptr
                    ? enabledItem->CallbackGet(
                              CHmsItem::ECallback_ComputeForces)
                    : nullptr;
    state.optimizedCpuVehicleForces.BeginTick(
            driven,
            forevervalidator::simulation::
                    OptimizedCpuBinary32MathPath::X86Sse2,
            enabledComputeForcesCallback);
    state.BeginContactChecks();
    if (state.optimizedCpuStaticTransforms != nullptr &&
        state.optimizedCpuStaticTransforms->IsCertifiedFor(
                state.world.CollisionZone())) {
        state.world.StepOptimizedCpuNativeBinary32Cached(
                *state.optimizedCpuStaticTransforms,
                state.optimizedCpuVehicleForces);
    } else {
        state.world.StepOptimizedCpuNativeBinary32(
                state.optimizedCpuVehicleForces);
    }
    state.body.Dyna().SetContactCheckObserver(nullptr);
    state.ShowFrames(execution);
    if (state.stuntsEnabled) {
        state.UpdateStunts(car, tick, execution);
    }
    if (state.scenery != State::Scenery::Still) {
        if (state.vehicle.HasRaceClips()) {
            // They read and change what the steps left for later.
            state.SettleCar();
        }
        state.vehicle.RunRaceClips(tick.timeMs, state.body);
        state.AfterScriptedStep(tick, execution);
        state.MoveBlocks(tick);
    }
    state.vehicle.ReadFinishTimeMs(execution.finishTickMs);
    state.firstStep = false;
    state.phase = Phase::Idle;
    if (finishPreCaptured && state.race.Progress().raceCompleted &&
        !state.finishTickSnapshot.race.progress.raceCompleted) {
        EstimateFinishTimeAfter(tick);
    }
    execution.finishTime = state.finishTime;
}

// After the native tick that finished the race, with the ticks before it kept.
void ReplaySimulationRuntime::EstimateFinishTimeAfter(
        const ReplayControlTick &tick) {
    State &state = *state_;
    if (!RepeatFinishTicks()) {
        return;
    }
    const std::uint8_t finishPath =
            state.optimizedCpuStaticTransforms != nullptr &&
                    state.optimizedCpuStaticTransforms->IsCertifiedFor(
                            state.world.CollisionZone())
            ? FinishProbeOptimizedCpuNativeBinary32Cached
            : FinishProbeOptimizedCpuNativeBinary32;
    EstimateFinishTime(
            tick, finishPath,
            state.finishTickSnapshot.runtime,
            state.finishTickSnapshot.race);
}

namespace {

// How many ticks see what a tick leaves behind for them: a tick's state of the
// car as it is shown holds the one before, too.
constexpr std::size_t SeenTicks = 2u;

bool OnlyDrives(const ReplayRaceTransitionActions &actions) noexcept {
    return !actions.establishRaceSpawn &&
           !actions.suppressVehicleForceCallbacks &&
           !actions.resetAtRaceStart && actions.respawnAtCheckpointCount == 0u;
}

}  // namespace

// Does what each tick does before its steps and finds out whether the coming
// ticks need none of it.
bool ReplaySimulationRuntime::BeginPlainTicks() {
    constexpr std::uint32_t RefusedTicks = 64u;
    State &state = *state_;
    State::PlainTicks &plain = state.plain;
    state.EndPlainTicks();
    if (plain.refused != 0u) {
        --plain.refused;
        return false;
    }
    plain.refused = RefusedTicks;
    CSceneVehicleCar &car = state.vehicle.Car();
    car.EnsurePhysicsCallbacks(1, 1);
    CHmsItem *item = car.HmsItem();
    CHmsCorpus &corpus = state.body.Corpus();
    if (item != &state.body.Item() || corpus.Item() != item) {
        return false;
    }
    state.world.InstallEnvironment(
            state.environment, state.definition->environment, true);
    state.world.InstallSimulationTimeAsCurrent();
    state.body.InstallPhysicalParameters(state.body.CaptureDynaParameters());
    state.optimizedCpuVehicleForces.BeginTick(
            car,
            forevervalidator::simulation::
                    OptimizedCpuBinary32MathPath::X86Sse2,
            item->CallbackGet(CHmsItem::ECallback_ComputeForces));
    if (state.optimizedCpuVehicleForces.TickCorpus() != &corpus ||
        !state.world.Zone().BeginOptimizedCpuPlainTicks(corpus, plain.step)) {
        return false;
    }
    plain.curveRevision = CFuncKeys::LatestStorageRevision();
    plain.refused = 0u;
    plain.isReady = true;
    return true;
}

std::size_t ReplaySimulationRuntime::RunPlainTicks(
        const ReplayControlTick *ticks, std::size_t count) {
    State &state = *state_;
    if (count == 0u || state.definition == nullptr ||
        state.phase != Phase::Idle || state.firstStep ||
        state.scenery != State::Scenery::Still || state.recordContactChecks ||
        state.captureFinishTransition ||
        state.optimizedCpuStaticTransforms == nullptr ||
        !state.optimizedCpuStaticTransforms->IsCertifiedFor(
                state.world.CollisionZone()) ||
        !OnlyDrives(ticks[0].actions)) {
        return 0u;
    }
    // As StepOptimizedCpuNativeBinary32Cached has it for each tick.
    Binary32::NativeSqrtScope nativeSqrtScope;
    if (state.plain.isReady && state.plain.curveRevision ==
                                       CFuncKeys::LatestStorageRevision()) {
        // Another race may have been current since.
        state.world.InstallSimulationTimeAsCurrent();
    } else if (!BeginPlainTicks()) {
        return 0u;
    }
    OptimizedCpuCarStep &step = state.plain.step;
    CSceneVehicleCar &car = state.vehicle.Car();
    CHmsCorpus &corpus = state.body.Corpus();
    const ReplayRaceProgress &progress = state.race.Progress();
    // An exception leaves the race as it is, but no tick may follow like that.
    struct Opened {
        State &state;
        bool isDone = false;
        ~Opened(void) {
            if (!isDone) {
                state.EndPlainTicks();
            }
        }
    } opened{state};
    state.OpenPlainTicks();
    std::optional<ReplaySimulationStepExecution> stuntFrames;
    if (state.stuntsEnabled) {
        stuntFrames.emplace();
    }
    bool finishIsNext = state.FinishIsNext();
    // The ticks from here on are not in finishTicks yet.
    std::size_t firstUnkept = 0u;
    const auto keepTicks = [&](std::size_t end) {
        state.finishTicks.insert(
                state.finishTicks.end(), ticks + firstUnkept, ticks + end);
        firstUnkept = end;
    };

    std::size_t done = 0u;
    while (done != count && OnlyDrives(ticks[done].actions)) {
        const ReplayControlTick &tick = ticks[done];
        state.race.ClearAcceptedCheckpointEvents();
        const bool wasCompleted = progress.raceCompleted;
        if (!wasCompleted) {
            const std::size_t kept =
                    state.finishTicks.size() + (done - firstUnkept);
            if (kept == 0u || kept >= FinishKeepTicks ||
                (finishIsNext && state.IsNearFinish())) {
                CaptureFinishTickSnapshot();
                firstUnkept = done;
            }
        } else {
            firstUnkept = done + 1u;
        }
        state.phase = Phase::Stepping;
        state.vehicle.PreparePlainStep(tick);
        state.world.SetSimulationTimeOfCurrent(tick);
        const bool isSeen = count - done <= SeenTicks ||
                            stuntFrames.has_value();
        const bool goesOn = state.world.Zone().PhysicsStep2OptimizedCpuPlain(
                *state.optimizedCpuStaticTransforms,
                state.optimizedCpuVehicleForces,
                corpus,
                step,
                isSeen,
                stuntFrames.has_value());
        if (stuntFrames.has_value()) {
            state.ShowFrames(*stuntFrames);
            state.UpdateStunts(car, tick, *stuntFrames);
        }
        state.phase = Phase::Idle;
        ++done;
        if (goesOn) {
            continue;
        }
        // Anything may be otherwise now.
        state.EndPlainTicks();
        if (!wasCompleted && progress.raceCompleted) {
            keepTicks(done);
            if (!state.finishTickSnapshot.race.progress.raceCompleted) {
                EstimateFinishTimeAfter(tick);
            }
            opened.isDone = true;
            return done;
        }
        if (!BeginPlainTicks()) {
            break;
        }
        state.OpenPlainTicks();
        finishIsNext = state.FinishIsNext();
    }
    keepTicks(done);
    opened.isDone = true;
    return done;
}

void ReplaySimulationRuntime::ShowPlainTick(
        ReplaySimulationStepExecution &execution) const {
    execution.result = ReplaySimulationRunResult::Success;
    execution.respawnExecutedCount = 0u;
    state_->ShowFrames(execution);
    execution.finishTickMs = state_->vehicle.FinishTimeMs();
    execution.finishTime = state_->finishTime;
}

// Keeps what the finish time's estimate needs of the state before this tick.
bool ReplaySimulationRuntime::KeepFinishTick(const ReplayControlTick &tick) {
    State &state = *state_;
    if (state.repeatingFinishTicks) {
        return false;
    }
    // A state that is gone back to has the speed limit of the car's setup, not
    // one that a script gave it.
    if (state.finishTicks.empty() || state.vehicle.HasScripts() ||
        state.finishTicks.size() >= FinishKeepTicks ||
        (state.FinishIsNext() && state.IsNearFinish())) {
        if (!CaptureFinishTickSnapshot()) {
            return false;
        }
    }
    state.finishTicks.push_back(tick);
    return true;
}

bool ReplaySimulationRuntime::CaptureFinishTickSnapshot() {
    State &state = *state_;
    state.finishTicks.clear();
    // Ticks that follow each other keep some of the car's state to themselves.
    state.optimizedCpuVehicleForces.StoreCar();
    if (!CapturePhysicsClone(state.finishTickSnapshot.runtime)) {
        return false;
    }
    state.race.CaptureFinishTickClone(state.finishTickSnapshot.race);
    state.finishTickRandomState = tmnf::simulation::CaptureGameRandomState();
    return true;
}

// Brings the kept state to the tick that has just finished the race, by the
// ticks before it. The race is as it was after that.
bool ReplaySimulationRuntime::RepeatFinishTicks() {
    State &state = *state_;
    if (state.finishTicks.size() <= 1u) {
        return true;
    }
    std::optional<RuntimeClone> finalRuntime = CapturePhysicsClone();
    const State::CarViewWait wait{state};
    CTrackManiaRace::RuntimeClone finalRace =
            state.race.CaptureRuntimeClone();
    const std::uint32_t finalRandomState =
            tmnf::simulation::CaptureGameRandomState();
    if (!finalRuntime.has_value() ||
        !state.race.PrepareRuntimeCloneRestore(
                state.finishTickSnapshot.race) ||
        !PrepareRuntimeCloneRestore(state.finishTickSnapshot.runtime)) {
        return false;
    }
    const std::vector<ReplayControlTick> ticks = state.finishTicks;
    state.race.RestoreRuntimeClone(state.finishTickSnapshot.race);
    RestoreRuntimeClone(state.finishTickSnapshot.runtime);
    tmnf::simulation::RestoreGameRandomState(state.finishTickRandomState);
    state.repeatingFinishTicks = true;
    for (std::size_t index = 0u; index + 1u < ticks.size(); ++index) {
        StepOptimizedCpuNativeBinary32(ticks[index]);
    }
    state.repeatingFinishTicks = false;
    bool ready = CaptureRuntimeClone(state.finishTickSnapshot.runtime);
    state.race.CaptureFinishTickClone(state.finishTickSnapshot.race);

    ready = state.race.PrepareRuntimeCloneRestore(finalRace) &&
            PrepareRuntimeCloneRestore(*finalRuntime) && ready;
    state.race.RestoreRuntimeClone(std::move(finalRace));
    RestoreRuntimeClone(std::move(*finalRuntime));
    tmnf::simulation::RestoreGameRandomState(finalRandomState);
    return ready;
}

std::optional<std::uint32_t> ReplaySimulationRuntime::FinishTimeMs() const {
    return state_->vehicle.FinishTimeMs();
}

void ReplaySimulationRuntime::ReadFinishTimeMs(
        std::optional<std::uint32_t> &result) const {
    state_->vehicle.ReadFinishTimeMs(result);
}

std::optional<forevervalidator::FinishTimeEstimate>
ReplaySimulationRuntime::FinishTime() const {
    return state_->finishTime;
}

bool ReplaySimulationRuntime::ProbeFinishSubstep(
        float dt, std::uint8_t physicsPath) {
    State &state = *state_;
    if (state.phase != Phase::Idle || !(dt > 0.0f)) {
        return false;
    }
    state.EndPlainTicks();

    CSceneVehicleCar &car = state.vehicle.Car();
    CHmsItem *item = car.HmsItem();
    CHmsItem::CCallback *computeForcesCallback =
            item != nullptr
                    ? item->CallbackGet(
                              CHmsItem::ECallback_ComputeForces)
                    : nullptr;
    CHmsCorpus &corpus = state.body.Corpus();
    CHmsDyna &dyna = state.body.Dyna();
    CHmsCollisionManagerSZone &collisionZone =
            state.world.CollisionZone();
    CHmsCollisionBuffer collisionBuffer;
    state.world.InstallSimulationTimeAsCurrent();
    collisionZone.PrepareCollisions();
    state.phase = Phase::Stepping;

    const bool nativeBinary32 =
            physicsPath == FinishProbeOptimizedCpuNativeBinary32 ||
            physicsPath ==
                    FinishProbeOptimizedCpuNativeBinary32Cached;
    if (nativeBinary32) {
        state.optimizedCpuVehicleForces.BeginTick(
                car,
                forevervalidator::simulation::
                        OptimizedCpuBinary32MathPath::X86Sse2,
                computeForcesCallback);
        state.world.Zone().ComputeCorpusForcesOptimizedCpuVehicle(
                &corpus, dt, state.optimizedCpuVehicleForces);
    } else {
        state.world.Zone().ComputeCorpusForces(&corpus, dt);
    }
    dyna.DoPreCollisionDynamic(dt);

    switch (physicsPath) {
    case FinishProbeOptimizedCpu:
        collisionZone.DetectCollisionsCorpusOptimizedCpu(
                collisionBuffer, &corpus);
        break;
    case FinishProbeOptimizedCpuCached:
        if (state.optimizedCpuStaticTransforms == nullptr) {
            state.phase = Phase::Idle;
            return false;
        }
        collisionZone.DetectCollisionsCorpusOptimizedCpuCached(
                collisionBuffer, &corpus,
                *state.optimizedCpuStaticTransforms);
        break;
    case FinishProbeOptimizedCpuNativeBinary32:
        collisionZone.DetectCollisionsCorpusOptimizedCpuNativeBinary32(
                collisionBuffer, &corpus);
        break;
    case FinishProbeOptimizedCpuNativeBinary32Cached:
        if (state.optimizedCpuStaticTransforms == nullptr) {
            state.phase = Phase::Idle;
            return false;
        }
        collisionZone.
                DetectCollisionsCorpusOptimizedCpuNativeBinary32Cached(
                        collisionBuffer, &corpus,
                        *state.optimizedCpuStaticTransforms);
        break;
    case FinishProbeReference:
    default:
        collisionZone.DetectCollisionsCorpus(
                collisionBuffer, &corpus);
        break;
    }
    state.world.Zone().ComputeCollisionResponse(collisionBuffer);
    dyna.DoPostCollisionDynamic();
    const bool finished = state.race.Progress().raceCompleted;
    state.phase = Phase::Idle;
    return finished;
}

void ReplaySimulationRuntime::EstimateFinishTime(
        const ReplayControlTick &tick,
        std::uint8_t physicsPath,
        RuntimeClone preTickRuntime,
        CTrackManiaRace::RuntimeClone preTickRace) {
    State &state = *state_;
    std::optional<RuntimeClone> finalRuntime = CapturePhysicsClone();
    const State::CarViewWait wait{state};
    if (!finalRuntime.has_value()) {
        return;
    }
    CTrackManiaRace::RuntimeClone finalRace =
            state.race.CaptureRuntimeClone();
    if (!state.race.PrepareRuntimeCloneRestore(preTickRace) ||
        !PrepareRuntimeCloneRestore(preTickRuntime)) {
        return;
    }

    state.race.RestoreRuntimeClone(std::move(preTickRace));
    RestoreRuntimeClone(std::move(preTickRuntime));
    state.captureFinishTransition = true;
    state.finishTransitionFound = false;
    state.finishBeforeSubstep = false;
    state.finishElapsedSeconds = 0.0;
    state.finishSubstepStartSeconds = 0.0;
    state.finishSubstepDurationSeconds = 0.0f;
    state.finishSubstepSnapshot.reset();
    state.world.Zone().SetCollisionSubstepObserver(&state);

    ReplaySimulationStepExecution replay;
    switch (physicsPath) {
    case FinishProbeOptimizedCpu:
    case FinishProbeOptimizedCpuCached:
        replay = StepOptimizedCpu(tick);
        break;
    case FinishProbeOptimizedCpuNativeBinary32:
    case FinishProbeOptimizedCpuNativeBinary32Cached:
        replay = StepOptimizedCpuNativeBinary32(tick);
        break;
    case FinishProbeReference:
    default:
        replay = Step(tick);
        break;
    }
    state.world.Zone().SetCollisionSubstepObserver(nullptr);
    state.captureFinishTransition = false;

    std::optional<State::Snapshot> transition =
            std::move(state.finishSubstepSnapshot);
    const bool transitionReady =
            replay.result == ReplaySimulationRunResult::Success &&
            state.finishTransitionFound && transition.has_value();
    // A finish that moves came to the car before its first substep.
    const bool finishedAtTickStart =
            replay.result == ReplaySimulationRunResult::Success &&
            !state.finishTransitionFound &&
            state.race.Progress().raceCompleted;
    const ReplayFinishSubstep substep{
            tick.timeMs,
            tick.periodMs,
            state.finishSubstepStartSeconds,
            state.finishSubstepDurationSeconds,
    };

    if (!state.race.PrepareRuntimeCloneRestore(finalRace) ||
        !PrepareRuntimeCloneRestore(*finalRuntime)) {
        return;
    }
    state.race.RestoreRuntimeClone(finalRace);
    RestoreRuntimeClone(*finalRuntime);
    if (finishedAtTickStart) {
        state.finishTime = ReplayFinishTimeAtTickStart(tick.timeMs);
    }
    if (!transitionReady) {
        return;
    }

    const State::Snapshot exactPreSubstep = std::move(*transition);
    const auto restoreExactPreSubstep = [&]() {
        if (!state.race.PrepareRuntimeCloneRestore(
                    exactPreSubstep.race) ||
            !PrepareRuntimeCloneRestore(
                    exactPreSubstep.runtime)) {
            return false;
        }
        state.race.RestoreRuntimeClone(exactPreSubstep.race);
        RestoreRuntimeClone(exactPreSubstep.runtime);
        return true;
    };
    const std::optional<forevervalidator::FinishTimeEstimate> estimate =
            RefineReplayFinishTime(
                    substep,
                    [&](float partialDt) {
                        return restoreExactPreSubstep() &&
                               ProbeFinishSubstep(
                                       partialDt, physicsPath);
                    });

    if (!state.race.PrepareRuntimeCloneRestore(finalRace) ||
        !PrepareRuntimeCloneRestore(*finalRuntime)) {
        return;
    }
    state.race.RestoreRuntimeClone(std::move(finalRace));
    RestoreRuntimeClone(std::move(*finalRuntime));
    state.finishTime = estimate;
}

std::optional<std::uint32_t> ReplaySimulationRuntime::StuntsScore() const {
    if (!state_->stuntsEnabled) {
        return std::nullopt;
    }
    return state_->race.StuntsScore();
}

std::uint32_t
ReplaySimulationRuntime::DynamicCollisionCorpusCountForTesting(void) const {
    const CHmsCollisionManager::SGroup *group =
            state_->world.CollisionZone().GroupAtOrNull(
                    static_cast<std::uint32_t>(
                            CHmsItem::ECollisionGroup_Dynamic) -
                    1u);
    return group != nullptr ? group->NonStaticCorpusCount() : 0u;
}

bool ReplaySimulationRuntime::StepPhysicsKernelReferenceForTesting(
        const ReplayControlTick &tick) {
    State &state = *state_;
    if (state.definition == nullptr || state.phase != Phase::Idle) {
        return false;
    }
    state.EndPlainTicks();
    CSceneVehicleCar &car = state.vehicle.Car();
    car.EnableAbsorbContactCallback(1);
    car.EnablePhysicsUpdates(true);
    CHmsItem *item = car.HmsItem();
    CHmsItem::CCallback *computeForcesCallback =
            item != nullptr
                    ? item->CallbackGet(
                              CHmsItem::ECallback_ComputeForces)
                    : nullptr;
    state.world.InstallEnvironment(
            state.environment, state.definition->environment, true);
    state.world.SetSimulationTime(tick);
    state.optimizedCpuVehicleForces.BeginTick(
            car,
            forevervalidator::simulation::
                    OptimizedCpuBinary32MathPath::X86Sse2,
            computeForcesCallback);
    state.world.StepOptimizedCpuNativeBinary32(
            state.optimizedCpuVehicleForces);
    return true;
}

void ReplaySimulationRuntime::SetRecordContactChecks(bool record) {
    state_->EndPlainTicks();
    state_->recordContactChecks = record;
    state_->contactCheckShapes.clear();
    state_->contactCheckBodies.clear();
}

const std::vector<ReplaySimulationRuntime::ContactCheckBody> &
ReplaySimulationRuntime::ContactCheckBodies() const {
    return state_->contactCheckBodies;
}

const std::vector<GmIso4> &ReplaySimulationRuntime::ContactCheckShapes() const {
    return state_->contactCheckShapes;
}

std::uint32_t ReplaySimulationRuntime::BlockClockMs() const {
    return state_->world.BlockClockMs();
}

GmVec3 ReplaySimulationRuntime::CarScale() const {
    return state_->vehicle.CarScale();
}

std::uint32_t ReplaySimulationRuntime::CarNumber() const {
    return static_cast<std::uint32_t>(state_->vehicle.CarNumber());
}

std::size_t ReplaySimulationRuntime::ContactCheckShapeCount() const {
    // Of the car the checks were made with; another one may have come since.
    return state_->contactCheckBodies.empty()
                   ? 0u
                   : state_->contactCheckShapes.size() /
                             state_->contactCheckBodies.size();
}

std::array<ReplaySimulationRuntime::WheelShape, 4> ReplaySimulationRuntime::CurrentWheelShapes() const {
    std::array<WheelShape, 4> result{};
    for (std::size_t index = 0u; index < result.size(); ++index) {
        const GmIso4 *pose = nullptr;
        if (ReadCurrentWheelShape(index, pose, result[index].radii)) {
            result[index].pose = *pose;
        }
    }
    return result;
}

bool ReplaySimulationRuntime::ReadCurrentWheelShape(
        std::size_t index, const GmIso4 *&pose, GmVec3 &radii) const {
    const CSceneVehicleCar &car = state_->vehicle.Car();
    if (index >= std::min<std::size_t>(car.WheelGetCount(), 4u)) return false;
    const CSceneVehicleCar::SSimulationWheel &wheel = car.WheelAt(static_cast<u32>(index));
    const CPlugTree *tree = wheel.surfaceHandler.Tree();
    const CPlugSurface *surface = tree != nullptr ? tree->Surface() : nullptr;
    const GmSurf *geometry = surface != nullptr ? surface->Geometry() : nullptr;
    if (geometry == nullptr) return false;
    if (typeid(*geometry) == typeid(GmSurfEllipsoid)) {
        const auto &ellipsoid = static_cast<const GmSurfEllipsoid &>(*geometry);
        radii = GmVec3{std::fabs(ellipsoid.radii.x), std::fabs(ellipsoid.radii.y),
                       std::fabs(ellipsoid.radii.z)};
    } else if (typeid(*geometry) == typeid(GmSurfSphere)) {
        const float radius = std::fabs(static_cast<const GmSurfSphere &>(*geometry).radius);
        radii = GmVec3{radius, radius, radius};
    } else {
        return false;
    }
    pose = &wheel.surfaceHandler.CurrentPose();
    return true;
}

ReplayDynaFrameState ReplaySimulationRuntime::CurrentFrame() const {
    return state_->body.CaptureCurrentFrame();
}

void ReplaySimulationRuntime::ReadCurrentFrame(
        ReplayDynaFrameState &frame) const {
    state_->body.CaptureCurrentFrame(frame);
}

GmVec3 ReplaySimulationRuntime::RecordedPosition() const {
    return state_->body.CaptureWriteState().position;
}

ReplayVehicleControlState ReplaySimulationRuntime::CurrentControls() const {
    const CSceneVehicleCar::SControlInput input =
            state_->vehicle.Car().ControlInput();
    return {input.lowSpeedGateA, input.lowSpeedGateB, input.steering};
}

ReplayRaceCameraVehicleState
ReplaySimulationRuntime::CurrentRaceCameraState() const {
    ReplayRaceCameraVehicleState result;
    const CSceneVehicleCar &car = state_->vehicle.Car();
    const CSceneVehicleCar::SVehicleCarState &physics =
            car.ReplayPhysicsState();
    result.signedSpeed = physics.forwardSpeed;
    result.turbo = physics.turboActive != 0u ? 1.0f : 0.0f;
    result.gearChanged =
            physics.engineControlState ==
            CSceneVehicleCarEngineControlState_GearShift;
    const std::size_t wheelCount =
            std::min<std::size_t>(car.WheelGetCount(), 4u);
    for (std::size_t index = 0u; index < wheelCount; ++index) {
        const CSceneVehicleCar::SSimulationWheel &wheel =
                car.WheelAt(static_cast<u32>(index));
        result.wheelContact[index] =
                wheel.currentPhysicsState.contactPresent;
        // The asynchronous wheel state (the native SetBlend of the two last
        // physics samples) keeps contact only when both samples have it.
        // Validator playback does not run that scene update, so derive it.
        result.wheelHasSurface[index] =
                wheel.previousPhysicsState.contactPresent &&
                wheel.currentPhysicsState.contactPresent;
    }
    return result;
}

std::optional<float> ReplaySimulationRuntime::IntersectStaticSegment(
        const GmVec3 &start, const GmVec3 &delta) const {
    float fraction = 0.0f;
    EPlugSurfaceMaterialId material = EPlugSurfaceMaterialId_Concrete;
    return state_->world.CollisionZone().IntersectSegment3(
                   CHmsItem::ECollisionGroup_Static, start, delta, fraction, material)
            ? std::optional<float>(fraction) : std::nullopt;
}

CSceneVehicleCar::SConditionState
ReplaySimulationRuntime::CurrentConditionState() const {
    return state_->vehicle.Car().ConditionState();
}


std::uint64_t ReplaySimulationRuntimeSemanticHash(
        const ReplaySimulationRuntime::RuntimeClone &clone) {
    ProjectionHash hash;
    hash.Add(clone.world);
    hash.Add(HashDynamicBody(clone.body));
    hash.Add(HashVehicle(clone.vehicle));
    hash.AddOptional(clone.finishTime);
    hash.Add(clone.firstStep);
    hash.Add(clone.stuntsEnabled);
    return hash.Value();
}

std::uint64_t ReplayRaceRuntimeSemanticHash(
        const CTrackManiaRace::RuntimeClone &clone) {
    return HashRace(clone);
}

const ReplayRaceProgress &ReplaySimulationRuntime::RaceProgress() const {
    return state_->race.Progress();
}

std::optional<std::uint32_t>
ReplaySimulationRuntime::ApplyReplayStuntTimePenalty(
        std::uint32_t overtimeMs) {
    if (!state_->stuntsEnabled) {
        return std::nullopt;
    }
    state_->race.ApplyReplayStuntTimePenalty(overtimeMs);
    return state_->race.StuntsScore();
}

std::optional<ReplaySimulationRuntime::RuntimeClone>
ReplaySimulationRuntime::CaptureRuntimeClone() const {
    RuntimeClone clone;
    if (!CaptureRuntimeClone(clone)) {
        return std::nullopt;
    }
    return clone;
}

bool ReplaySimulationRuntime::CaptureRuntimeClone(
        RuntimeClone &clone) const {
    if (state_->phase != Phase::Idle || state_->definition == nullptr) {
        return false;
    }
    if (state_->plain.isOpen) {
        state_->optimizedCpuVehicleForces.StoreCar();
    }
    state_->SettleCar();
    return CapturePhysicsClone(clone);
}

std::optional<ReplaySimulationRuntime::RuntimeClone>
ReplaySimulationRuntime::CapturePhysicsClone() const {
    RuntimeClone clone;
    if (state_->phase != Phase::Idle || state_->definition == nullptr ||
        !CapturePhysicsClone(clone)) {
        return std::nullopt;
    }
    return clone;
}

bool ReplaySimulationRuntime::CapturePhysicsClone(
        RuntimeClone &clone) const {
    clone.world = state_->world.CaptureRuntimeClone();
    state_->body.CaptureRuntimeClone(clone.body);
    state_->vehicle.CaptureRuntimeClone(clone.vehicle);
    clone.finishTime = state_->finishTime;
    clone.firstStep = state_->firstStep;
    clone.stuntsEnabled = state_->stuntsEnabled;
    return true;
}

std::optional<ReplaySimulationRuntime::RuntimeClone>
ReplaySimulationRuntime::CaptureVehiclePrefixReferenceForTesting(
        float dt) {
    State &state = *state_;
    if (state.phase != Phase::Idle || state.definition == nullptr ||
        !(dt > 0.0f)) {
        return std::nullopt;
    }
    state.EndPlainTicks();
    std::optional<RuntimeClone> before = CaptureRuntimeClone();
    if (!before.has_value()) {
        return std::nullopt;
    }
    CudaVehicleCpuReferenceAccess::IntegrateVehicle(
            state.vehicle.Car(), dt);
    std::optional<RuntimeClone> after = CaptureRuntimeClone();
    RestoreRuntimeClone(std::move(*before));
    return after;
}

std::optional<ReplaySimulationRuntime::RuntimeClone>
ReplaySimulationRuntime::CaptureVehicleForceReferenceForTesting(
        float dt) {
    State &state = *state_;
    if (state.phase != Phase::Idle || state.definition == nullptr ||
        !(dt > 0.0f)) {
        return std::nullopt;
    }
    state.EndPlainTicks();
    std::optional<RuntimeClone> before = CaptureRuntimeClone();
    if (!before.has_value()) {
        return std::nullopt;
    }
    ReplayControlTick tick;
    tick.periodMs = before->world.schemePeriodMs;
    tick.timeMs = before->world.tickTimeMs;
    state.world.SetSimulationTime(tick);
    CudaVehicleCpuReferenceAccess::ComputeForces(
            state.vehicle.Car(), dt);
    std::optional<RuntimeClone> after = CaptureRuntimeClone();
    RestoreRuntimeClone(std::move(*before));
    return after;
}

std::optional<ReplaySimulationRuntime::RuntimeClone>
ReplaySimulationRuntime::CaptureCollisionSubstepReferenceForTesting(
        float dt) {
    State &state = *state_;
    if (state.phase != Phase::Idle || state.definition == nullptr ||
        !(dt > 0.0f)) {
        return std::nullopt;
    }
    state.EndPlainTicks();
    std::optional<RuntimeClone> before = CaptureRuntimeClone();
    if (!before.has_value()) {
        return std::nullopt;
    }
    CSceneVehicleCar &car = state.vehicle.Car();
    CHmsItem *item = car.HmsItem();
    CHmsItem::CCallback *callback =
            item != nullptr
                    ? item->CallbackGet(
                              CHmsItem::ECallback_ComputeForces)
                    : nullptr;
    state.world.InstallEnvironment(
            state.environment, state.definition->environment, true);
    state.optimizedCpuVehicleForces.BeginTick(
            car,
            forevervalidator::simulation::
                    OptimizedCpuBinary32MathPath::X86Sse2,
            callback);
    state.world.Zone().ComputeCorpusForcesOptimizedCpuVehicle(
            &state.body.Corpus(), dt,
            state.optimizedCpuVehicleForces);
    state.body.Dyna().DoPreCollisionDynamic(dt);
    CHmsCollisionBuffer buffer;
    state.world.CollisionZone().
            DetectCollisionsCorpusOptimizedCpuNativeBinary32(
                    buffer, &state.body.Corpus());
    state.world.Zone().ComputeCollisionResponse(buffer);
    state.body.Dyna().DoPostCollisionDynamic();
    std::optional<RuntimeClone> after = CaptureRuntimeClone();
    RestoreRuntimeClone(std::move(*before));
    return after;
}

std::optional<ReplaySimulationRuntime::RuntimeClone>
ReplaySimulationRuntime::CapturePreCollisionReferenceForTesting(
        float dt) {
    State &state = *state_;
    if (state.phase != Phase::Idle || state.definition == nullptr ||
        !(dt > 0.0f)) {
        return std::nullopt;
    }
    state.EndPlainTicks();
    std::optional<RuntimeClone> before = CaptureRuntimeClone();
    if (!before.has_value()) return std::nullopt;
    CSceneVehicleCar &car = state.vehicle.Car();
    CHmsItem *item = car.HmsItem();
    CHmsItem::CCallback *callback =
            item != nullptr
                    ? item->CallbackGet(
                              CHmsItem::ECallback_ComputeForces)
                    : nullptr;
    state.world.InstallEnvironment(
            state.environment, state.definition->environment, true);
    state.optimizedCpuVehicleForces.BeginTick(
            car,
            forevervalidator::simulation::
                    OptimizedCpuBinary32MathPath::X86Sse2,
            callback);
    state.world.Zone().ComputeCorpusForcesOptimizedCpuVehicle(
            &state.body.Corpus(), dt,
            state.optimizedCpuVehicleForces);
    state.body.Dyna().DoPreCollisionDynamic(dt);
    std::optional<RuntimeClone> after = CaptureRuntimeClone();
    RestoreRuntimeClone(std::move(*before));
    return after;
}

std::optional<ReplaySimulationRuntime::RuntimeClone>
ReplaySimulationRuntime::CaptureForcePassReferenceForTesting(float dt) {
    State &state = *state_;
    if (state.phase != Phase::Idle || state.definition == nullptr ||
        !(dt > 0.0f)) {
        return std::nullopt;
    }
    state.EndPlainTicks();
    std::optional<RuntimeClone> before = CaptureRuntimeClone();
    if (!before.has_value()) return std::nullopt;
    CSceneVehicleCar &car = state.vehicle.Car();
    CHmsItem *item = car.HmsItem();
    CHmsItem::CCallback *callback =
            item != nullptr
                    ? item->CallbackGet(
                              CHmsItem::ECallback_ComputeForces)
                    : nullptr;
    state.world.InstallEnvironment(
            state.environment, state.definition->environment, true);
    state.optimizedCpuVehicleForces.BeginTick(
            car,
            forevervalidator::simulation::
                    OptimizedCpuBinary32MathPath::X86Sse2,
            callback);
    state.world.Zone().ComputeCorpusForcesOptimizedCpuVehicle(
            &state.body.Corpus(), dt,
            state.optimizedCpuVehicleForces);
    std::optional<RuntimeClone> after = CaptureRuntimeClone();
    RestoreRuntimeClone(std::move(*before));
    return after;
}

std::optional<std::vector<GmCollision>>
ReplaySimulationRuntime::CaptureCollisionReferenceForTesting(void) {
    State &state = *state_;
    if (state.phase != Phase::Idle || state.definition == nullptr) {
        return std::nullopt;
    }
    state.EndPlainTicks();
    try {
        CHmsCollisionBuffer buffer;
        state.world.CollisionZone().
                DetectCollisionsCorpusOptimizedCpuNativeBinary32(
                        buffer, &state.body.Corpus());
        buffer.SortForCollisionResponse();
        std::vector<GmCollision> collisions;
        collisions.reserve(buffer.PhysicalCollisionCount());
        for (std::uint32_t index = 0u;
             index < buffer.PhysicalCollisionCount(); ++index) {
            const SHmsPhysicalCollision *collision =
                    buffer.PhysicalCollisionAtOrNull(index);
            if (collision != nullptr) {
                collisions.push_back(
                        static_cast<const GmCollision &>(*collision));
            }
        }
        return collisions;
    } catch (const std::bad_alloc &) {
        return std::nullopt;
    }
}

bool ReplaySimulationRuntime::
ApplyCollisionResponseReferenceForTesting(void) {
    State &state = *state_;
    if (state.phase != Phase::Idle || state.definition == nullptr) {
        return false;
    }
    state.EndPlainTicks();
    state.world.InstallSimulationTimeAsCurrent();
    CHmsCollisionBuffer buffer;
    state.world.CollisionZone().
            DetectCollisionsCorpusOptimizedCpuNativeBinary32(
                    buffer, &state.body.Corpus());
    state.world.Zone().ComputeCollisionResponse(buffer);
    return true;
}

bool ReplaySimulationRuntime::PrepareStepForTesting(
        const ReplayControlTick &tick) {
    State &state = *state_;
    if (state.phase != Phase::Idle || state.definition == nullptr) {
        return false;
    }
    state.EndPlainTicks();
    state.race.ClearAcceptedCheckpointEvents();
    if (!state.firstStep) {
        state.vehicle.PrepareStep(tick, state.body);
    }
    state.vehicle.Car().EnableAbsorbContactCallback(1);
    state.vehicle.Car().EnablePhysicsUpdates(
            !tick.actions.suppressVehicleForceCallbacks);
    state.world.SetSimulationTime(tick);
    return true;
}

bool ReplaySimulationRuntime::PrepareRuntimeCloneRestore(
        const RuntimeClone &clone) {
    return state_->phase == Phase::Idle &&
           state_->definition != nullptr &&
           state_->body.PrepareRuntimeCloneRestore(clone.body) &&
           state_->vehicle.CanRestoreRuntimeClone(clone.vehicle);
}

void ReplaySimulationRuntime::RestoreRuntimeClone(
        RuntimeClone clone) noexcept {
    state_->EndPlainTicks();
    state_->optimizedCpuVehicleForces.DiscardCarView();
    state_->finishTicks.clear();
    state_->plain.refused = 0u;
    state_->world.RestoreRuntimeClone(clone.world);
    state_->body.RestoreRuntimeClone(std::move(clone.body));
    state_->vehicle.RestoreRuntimeClone(clone.vehicle);
    if (state_->optimizedCpuStaticTransforms != nullptr) {
        state_->optimizedCpuStaticTransforms->ClearRuntimeTemporalCandidates(
                state_->world.CollisionZone(),
                state_->body.Corpus().CollisionTree());
    }
    state_->firstStep = clone.firstStep;
    state_->stuntsEnabled = clone.stuntsEnabled;
    state_->finishTime = clone.finishTime;
    state_->phase = Phase::Idle;
}

ReplaySimulationRuntime::Phase
ReplaySimulationRuntime::CurrentPhase() const noexcept {
    return state_->phase;
}

std::optional<OptimizedCpuStaticSceneFingerprint>
ReplaySimulationRuntime::
        CaptureOptimizedCpuStaticSceneFingerprintForTesting(
                const CHmsCollisionManagerSZone &expectedPersistentZone)
                const noexcept {
    State &state = *state_;
    if (!forevervalidator::simulation::UsesOptimizedCpuFoundation(
                state.backend) ||
        state.phase != Phase::Idle ||
        state.optimizedCpuStaticTransforms == nullptr ||
        &state.world.CollisionZone() != &expectedPersistentZone ||
        !state.optimizedCpuStaticTransforms->IsFor(
                expectedPersistentZone)) {
        return std::nullopt;
    }
    return state.optimizedCpuStaticTransforms->
            CaptureSourceFingerprintForTesting();
}
