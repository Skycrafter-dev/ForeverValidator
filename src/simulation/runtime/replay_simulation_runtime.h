#ifndef TMNF_REPLAY_SIMULATION_RUNTIME_H
#define TMNF_REPLAY_SIMULATION_RUNTIME_H

#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

#include <forevervalidator/validation.h>

#include "simulation/backends/optimized_cpu/optimized_cpu_static_scene_fingerprint.h"
#include "simulation/control/replay_control_timeline.h"
#include "simulation/runtime/replay_dyna_frame_state.h"
#include "simulation/runtime/replay_physics_world.h"
#include "simulation/runtime/replay_simulation_result.h"
#include "simulation/runtime/replay_vehicle_body.h"
#include "simulation/runtime/replay_vehicle_simulation.h"
#include "engine/game/trackmania_race.h"
#include "engine/scene/scene_vehicle_car.h"
class CTrackManiaRace;
class OptimizedCpuMeshSidecars;
class ReplayMapScene;
struct ReplaySimulationDefinition;
struct ReplayTickRecorder;

struct ReplaySimulationStepExecution {
    ReplaySimulationRunResult result = ReplaySimulationRunResult::Success;
    ReplayDynaFrameState simulatedFrame{};
    ReplayDynaFrameState writeFrame{};
    std::optional<std::uint32_t> finishTickMs;
    std::optional<forevervalidator::FinishTimeEstimate> finishTime;
    std::uint32_t respawnExecutedCount = 0u;
};

struct ReplayRaceCameraVehicleState {
    float signedSpeed = 0.0f;
    float turbo = 0.0f;
    float cameraFlightTransition = 0.0f;
    bool burning = false;
    bool gearChanged = false;
    std::array<bool, 4> wheelContact{{true, true, true, true}};
    std::array<bool, 4> wheelHasSurface{{true, true, true, true}};
    GmVec3 cameraSupportUp{0.0f, 1.0f, 0.0f};
};


ReplayStuntSimulationState BuildReplayStuntSimulationState(
        const ReplaySimulationStepExecution &execution,
        const CSceneVehicleCar::SVehicleCarState &physics,
        const ReplayControlTick &tick);

class ReplaySimulationRuntime {
public:
    enum class Phase : std::uint8_t {
        Detached,
        Idle,
        Stepping,
    };

    struct RuntimeClone {
        ReplayPhysicsWorld::RuntimeClone world{};
        ReplayVehicleBody::RuntimeClone body{};
        ReplayVehicleSimulation::RuntimeClone vehicle{};
        std::optional<forevervalidator::FinishTimeEstimate> finishTime;
        bool firstStep = true;
        bool stuntsEnabled = false;
    };
    ReplaySimulationRuntime(
            CTrackManiaRace &race,
            forevervalidator::SimulationBackend backend);
    ~ReplaySimulationRuntime();

    ReplaySimulationRuntime(const ReplaySimulationRuntime &) = delete;
    ReplaySimulationRuntime &operator=(const ReplaySimulationRuntime &) = delete;

    ReplaySimulationRunResult Start(
            const ReplaySimulationDefinition &definition,
            ReplayMapScene &mapScene,
            const GmIso4 &spawnLocation,
            const ReplayControlTick &firstTick,
            std::uint32_t validationSeed);
    ReplaySimulationStepExecution Step(
            const ReplayControlTick &tick);
    // Step for a race that a graphics card runs otherwise.
    ReplaySimulationStepExecution StepOnProcessor(
            const ReplayControlTick &tick);
    ReplaySimulationStepExecution StepOptimizedCpu(
            const ReplayControlTick &tick);
    ReplaySimulationStepExecution StepOptimizedCpuNativeBinary32(
            const ReplayControlTick &tick);
    // The same into an execution that can be of an earlier tick.
    void StepOptimizedCpuNativeBinary32(
            const ReplayControlTick &tick,
            ReplaySimulationStepExecution &execution);
    // StepOptimizedCpuNativeBinary32 for as many of these ticks as possible,
    // back to back: ticks that only drive, in a race with one car and still
    // blocks, with nobody that looks before the last of them is done. Says how
    // many it has done.
    std::size_t RunPlainTicks(
            const ReplayControlTick *ticks,
            std::size_t count,
            ReplayTickRecorder *recorder = nullptr);
    // What a step would tell of the last tick that RunPlainTicks has done.
    void ShowPlainTick(ReplaySimulationStepExecution &execution) const;
    // What the tick that is just done has left.
    void RecordTick(ReplayTickRecorder &recorder);
    void PrepareOptimizedCpuStaticTransforms(
            OptimizedCpuMeshSidecars *kept) noexcept;
    void CertifyOptimizedCpuStaticTransformsForAdvance(void) noexcept;
    std::optional<OptimizedCpuStaticSceneFingerprint>
            CaptureOptimizedCpuStaticSceneFingerprintForTesting(
                    const CHmsCollisionManagerSZone &expectedPersistentZone)
                    const noexcept;
    std::optional<std::uint32_t> FinishTimeMs() const;
    void ReadFinishTimeMs(std::optional<std::uint32_t> &result) const;
    std::optional<forevervalidator::FinishTimeEstimate> FinishTime() const;
    std::optional<std::uint32_t> StuntsScore() const;
    ReplayDynaFrameState CurrentFrame() const;
    // Into the caller's: a copy of what was just written waits for it.
    void ReadCurrentFrame(ReplayDynaFrameState &frame) const;
    // Where the last tick started from, as a recording has it.
    GmVec3 RecordedPosition() const;
    // At each contact check of the last tick (each substep, once its
    // pre-collision move put the car where its contacts are looked for):
    // the world pose of each of the car's collision shapes (the collision
    // model's archive order), ContactCheckShapeCount a check; while asked.
    void SetRecordContactChecks(bool record);
    // A finish later than this has no FinishTime (none: every one has).
    void SetLatestFinishTime(std::optional<std::uint64_t> latestNs);
    const std::vector<GmIso4> &ContactCheckShapes() const;
    // The car's body at each of those checks (its dynamics' pose).
    struct ContactCheckBody {
        GmQuat rotation{};
        GmVec3 position{};
        GmVec3 carScale{1.0f, 1.0f, 1.0f};
        std::uint32_t blockClockMs = 0u;
        std::uint32_t car = 0u;
    };
    GmVec3 CarScale() const;
    // The clock that the blocks which move are placed by now.
    std::uint32_t BlockClockMs() const;
    // ReplayVehicleSimulation::CarNumber.
    std::uint32_t CarNumber() const;
    const std::vector<ContactCheckBody> &ContactCheckBodies() const;
    std::size_t ContactCheckShapeCount() const;
    // Each wheel's collision shape: its surface's pose on the body (its
    // suspension's), and its radii (a sphere's radius on all three); radii 0
    // for a wheel it lacks.
    struct WheelShape {
        GmIso4 pose{};
        GmVec3 radii{};
    };
    std::array<WheelShape, 4> CurrentWheelShapes() const;
    // One of them; false, with nothing said, for a wheel that the car lacks.
    bool ReadCurrentWheelShape(std::size_t index,
                               const GmIso4 *&pose,
                               GmVec3 &radii) const;
    ReplayVehicleControlState CurrentControls() const;
    ReplayRaceCameraVehicleState CurrentRaceCameraState() const;
    // The fraction along start..start+delta of the first static collision
    // face the segment enters (the race cameras' query), if any.
    std::optional<float> IntersectStaticSegment(
            const GmVec3 &start, const GmVec3 &delta) const;
    CSceneVehicleCar::SConditionState CurrentConditionState() const;
    const ReplayRaceProgress &RaceProgress() const;
    std::optional<std::uint32_t> ApplyReplayStuntTimePenalty(
            std::uint32_t overtimeMs);
    std::optional<RuntimeClone> CaptureRuntimeClone() const;
    bool CaptureRuntimeClone(RuntimeClone &clone) const;
    std::optional<RuntimeClone>
            CaptureVehiclePrefixReferenceForTesting(float dt);
    std::optional<RuntimeClone>
            CaptureVehicleForceReferenceForTesting(float dt);
    std::optional<RuntimeClone>
            CaptureCollisionSubstepReferenceForTesting(float dt);
    std::optional<RuntimeClone>
            CapturePreCollisionReferenceForTesting(float dt);
    std::optional<RuntimeClone>
            CaptureForcePassReferenceForTesting(float dt);
    std::optional<std::vector<GmCollision>>
            CaptureCollisionReferenceForTesting(void);
    bool ApplyCollisionResponseReferenceForTesting(void);
    std::uint32_t DynamicCollisionCorpusCountForTesting(void) const;
    bool StepPhysicsKernelReferenceForTesting(
            const ReplayControlTick &tick);
    bool PrepareStepForTesting(const ReplayControlTick &tick);
    bool PrepareRuntimeCloneRestore(const RuntimeClone &clone);
    void RestoreRuntimeClone(const RuntimeClone &clone) noexcept;
    Phase CurrentPhase() const noexcept;

private:
    // CaptureRuntimeClone without what is only looked at, which can be old.
    bool CapturePhysicsClone(RuntimeClone &clone) const;
    void EstimateFinishTime(
            const ReplayControlTick &tick,
            std::uint8_t physicsPath,
            const RuntimeClone &preTickRuntime,
            const CTrackManiaRace::RuntimeClone &preTickRace);
    bool ProbeFinishSubstep(float dt, std::uint8_t physicsPath);
    struct PlainTicksGuard;
    void RunNextPlainTick(const ReplayControlTick &tick);
    bool KeepFinishTick(const ReplayControlTick &tick);
    bool CaptureFinishTickSnapshot();
    void RepeatFinishTicks();
    void EstimateFinishTimeAfter(const ReplayControlTick &tick,
                                 bool isAsStepsLeftIt);
    bool FindFinishTimeOfLastTick(const ReplayControlTick &tick);
    bool BeginPlainTicks();

    struct State;
    struct Snapshot {
        RuntimeClone runtime;
        CTrackManiaRace::RuntimeClone race;
    };
    std::optional<Snapshot> CaptureFinalState() const;
    void EstimateFinishTimeFromHere(
            const ReplayControlTick &tick,
            std::uint8_t physicsPath,
            const Snapshot &final);
    std::unique_ptr<State> state_;
};

std::uint64_t ReplaySimulationRuntimeSemanticHash(
        const ReplaySimulationRuntime::RuntimeClone &clone);
std::uint64_t ReplayRaceRuntimeSemanticHash(
        const CTrackManiaRace::RuntimeClone &clone);

#endif
