#ifndef TMNF_REPLAY_SIMULATION_SESSION_H
#define TMNF_REPLAY_SIMULATION_SESSION_H

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <forevervalidator/experimental/physics_sandbox.h>
#include "engine/game/game_ctn_types.h"
#include "simulation/replay/replay_challenge_construction.h"
#include "simulation/control/replay_control_timeline.h"
#include "simulation/runtime/replay_simulation_definition.h"
#include "simulation/runtime/replay_simulation_result.h"
#include "simulation/runtime/replay_simulation_runtime.h"
#include "simulation/runtime/replay_trajectory_observation.h"
#include "simulation/runtime/replay_dyna_frame_state.h"
#include "simulation/backends/cuda/cuda_scene_storage.h"
#include "simulation/backends/cuda/cuda_static_configuration_storage.h"
#include "simulation/backends/cuda/cuda_timeline_executor.h"
#include "simulation/backends/cuda/cuda_search_executor.h"
#if FOREVERVALIDATOR_HAS_HIP
#include "simulation/backends/hip/generated/hip_search_executor.h"
#endif
#include "simulation/backends/vulkan/vulkan_search_executor.h"
#include "engine/scene/static_scene_model.h"
#include "engine/game/trackmania_race.h"
struct ReplayTickRecorder;
struct ReplaySimulationTimelineResult {
    ReplaySimulationRunResult result =
            ReplaySimulationRunResult::InvalidControlTimeline;
    std::vector<ReplayTrajectoryObservation> observations;
    bool raceCompleted = false;
    std::optional<std::uint32_t> finishTimeMs;
    std::optional<forevervalidator::FinishTimeEstimate> finishTime;
    std::optional<std::uint32_t> stuntsScore;
    std::uint32_t executedRespawnCount = 0u;
};

// But for the parts that are read one by one where they go.
struct ReplaySimulationStateValues {
    ReplayDynaFrameState frame{};
    ReplayVehicleControlState controls{};
    ReplayRaceProgress race{};
    std::optional<std::uint32_t> finishTimeMs;
    std::optional<forevervalidator::FinishTimeEstimate> finishTime;
    std::optional<std::uint32_t> stuntsScore;
    std::uint32_t respawnCount = 0u;
    float signedSpeed = 0.0f;
    float turbo = 0.0f;
    float cameraFlightTransition = 0.0f;
    bool burning = false;
    bool gearChanged = false;
    std::array<bool, 4> wheelContact{{true, true, true, true}};
    std::array<bool, 4> wheelHasSurface{{true, true, true, true}};
    GmVec3 cameraSupportUp{0.0f, 1.0f, 0.0f};
    GmVec3 localSpeed{};
    bool freeWheeling = false;
    bool lateralContact = false;
    bool sliding = false;
    std::int32_t gear = 0;
    float rpm = 0.0f;
    float turningRate = 0.0f;
    std::uint32_t turboType = 0u;
    float turboBoostFactor = 0.0f;
    std::uint32_t burnoutPhase = 0u;
    std::array<bool, 4> wheelSliding{{false, false, false, false}};
    std::array<std::uint16_t, 4> wheelSurface{{0u, 0u, 0u, 0u}};
    std::vector<ReplayAcceptedCheckpointEvent> acceptedCheckpointEvents;
    // Each contact check of the tick: the car's collision shapes' world
    // poses, contactCheckShapeCount a check (SetRecordContactChecks).
    std::vector<GmIso4> contactCheckShapes;
    std::size_t contactCheckShapeCount = 0u;
    std::vector<ReplaySimulationRuntime::ContactCheckBody> contactCheckBodies;
    GmVec3 carScale{1.0f, 1.0f, 1.0f};
    std::uint32_t blockClockMs = 0u;
    std::uint32_t car = 0u;
};

struct ReplaySimulationStateView : ReplaySimulationStateValues {
    std::array<ReplaySimulationRuntime::WheelShape, 4> wheelShapes{};
    std::array<std::uint32_t, 32> passedCheckpointSlots{};
};

struct ReplayCudaVehiclePrefixDifferential {
    bool success = false;
    std::size_t checkedBytes = 0u;
    std::size_t firstMismatchByte = SIZE_MAX;
    std::uint8_t cpuByte = 0u;
    std::uint8_t gpuByte = 0u;
    std::string diagnostic;
};

struct ReplayStaticCollisionTriangle {
    GmVec3 a{};
    GmVec3 b{};
    GmVec3 c{};
    // EPlugSurfaceMaterialId, or 0xff where the surface names none.
    std::uint8_t material = 0xffu;
    // part of a block's helper (StaticScenePurpose::Helper)
    bool helper = false;
    std::int32_t blockMotion = -1;  // its index in BlockMotions()
};

// A checkpoint or finish trigger surface (see
// PhysicsSandboxCheckpointTrigger).
struct ReplayCheckpointTriggerSurface {
    forevervalidator::experimental::PhysicsSandboxCheckpointTriggerRole role =
            forevervalidator::experimental::
                    PhysicsSandboxCheckpointTriggerRole::Checkpoint;
    std::uint32_t checkpointSlot = 0u;
    std::vector<ReplayStaticCollisionTriangle> triangles;
    std::int32_t blockMotion = -1;
};

// A model that moves through keys, and where it is at rest.
struct ReplayBlockMotion {
    TMUnlimiterMover mover;
    GmIso4 rest;
};

struct ReplaySimulationInstanceClone {
    CTrackManiaRace::RuntimeClone race;
    ReplaySimulationRuntime::RuntimeClone runtime;
    std::uint32_t incrementalRespawnCount = 0u;
    std::uint32_t randomState = 1u;
};

std::uint64_t ReplaySimulationInstanceSemanticHash(
        const ReplaySimulationInstanceClone &clone);

void ClassifyPhysicsSandboxRenderLayers(
        forevervalidator::experimental::PhysicsSandboxRenderScene &scene);

std::uint32_t PhysicsSandboxRenderLodLevelForVisualMip(
        std::uint32_t parentLodLevel,
        std::uint32_t mipLevel,
        std::uint32_t mipLevelCount);

class ReplaySimulationSession {
public:
    explicit ReplaySimulationSession(
            forevervalidator::SimulationBackend backend);
    ~ReplaySimulationSession();

    ReplaySimulationSession(const ReplaySimulationSession &) = delete;
    ReplaySimulationSession &operator=(const ReplaySimulationSession &) = delete;

    std::unique_ptr<ReplaySimulationSession> ClonePrepared() const;
    // The same prepared scene on another backend: on a graphics card it is
    // uploaded, not loaded again. Null for Twin, which has no session.
    std::unique_ptr<ReplaySimulationSession> ClonePrepared(
            forevervalidator::SimulationBackend backend) const;

    // SimulationBackend::Twin (docs/twin/integration.md): the session runs as
    // optimized_cpu; SimulateTimeline runs the ticks up to and including
    // `handoffMs` (the prestart, = PhysicsSandbox race time 0) on FV
    // and hands the rest to the twin (or, with the debug delegate, keeps
    // stepping FV optimized_cpu).
    void ConfigureTwinTimeline(
            const forevervalidator::TwinValidationOptions &options,
            std::uint32_t handoffMs);
    const std::string &TwinDiagnostic() const noexcept;
    // Twin world compile inputs (src/twin/fv/twin_world_build.h): the
    // installed static models and the race start spawn (the first start
    // line's spawn, the location SimulateTimeline starts the runtime at).
    const StaticSceneModelCollection &StaticModels() const noexcept;
    bool StartSpawnLocation(std::uint32_t startLine, GmIso4 &location) const;
    std::vector<GmIso4> StartLineSpawnLocations() const;
    // Tells the map's scripts what the game knows about its blocks.
    void DescribeBlocks(TMUnlimiterMapScripts &scripts) const;
    // The twin's compiled world for this scene, under the key of what it is
    // compiled from: made by build unless this session or a copy of it has
    // one (a search starts a twin session again for every promoted best, and
    // rebuilds the bests on a copy). One that is being made is waited for.
    // Dropped with the scene (Reset, PreloadChallenge, InstallStaticScene).
    std::shared_ptr<const void> TwinWorldFor(
            std::uint64_t key,
            const std::function<std::shared_ptr<const void>()> &build) const;

    void Reset();
    bool PreloadChallenge(CGameCtnChallengeConstruction &construction);
    bool InstallStaticScene(StaticSceneModelCollection models);
    void ActivateStaticScene();
    void ConfigureReplayRace(EChallengePlayMode playMode,
                             bool isLapRace,
                             std::uint32_t lapCount);

    ReplaySimulationTimelineResult SimulateTimeline(
            const ReplaySimulationDefinition &simulationDefinition,
            const std::vector<ReplayControlTick> &controlTicks,
            std::uint32_t validationSeed);
    ReplaySimulationRunResult StartIncremental(
            const ReplaySimulationDefinition &simulationDefinition,
            const ReplayControlTick &firstTick,
            std::uint32_t validationSeed);
    // With a recorder, on a processor: what each of the ticks has left too.
    ReplaySimulationTimelineResult AdvanceIncremental(
            const std::vector<ReplayControlTick> &controlTicks,
            std::size_t begin,
            std::size_t count,
            ReplayTickRecorder *recorder = nullptr);
    // The same for ticks that need not lie in a plan. firstTick is the number
    // of the first one, which the GPU backends ask for.
    ReplaySimulationTimelineResult AdvanceIncremental(
            const ReplayControlTick *controlTicks,
            std::size_t count,
            std::size_t firstTick,
            ReplayTickRecorder *recorder = nullptr);
    // The same without a look at the race afterwards.
    ReplaySimulationRunResult AdvanceTicks(
            const ReplayControlTick *controlTicks,
            std::size_t count,
            std::size_t firstTick,
            ReplayTickRecorder *recorder = nullptr);
    std::optional<ReplaySimulationStateView> CurrentState() const;
    // The same into ones that may hold an earlier state of this session, whose
    // memory is used again. False if there is no state.
    bool ReadCurrentState(
            ReplaySimulationStateValues &result,
            std::array<std::uint32_t, 32> &passedCheckpointSlots) const;
    // A wheel's shape. False if the backend or the car has none.
    bool ReadCurrentWheelShape(std::size_t index,
                               const GmIso4 *&pose,
                               GmVec3 &radii) const;
    // Where the last tick started from, as a recording has it.
    GmVec3 RecordedPosition() const;
    // Each tick's contact check poses in CurrentState (CPU backends).
    void SetRecordContactChecks(bool record);
    void SetLatestFinishTime(std::optional<std::uint64_t> latestNs);
    std::optional<float> IntersectStaticSegment(
            const GmVec3 &start, const GmVec3 &delta) const;
    std::optional<OptimizedCpuStaticSceneFingerprint>
            CaptureOptimizedCpuStaticSceneFingerprintForTesting(
                    void) const noexcept;
    std::optional<
            forevervalidator::simulation::CudaSceneTransferMetrics>
            CudaSceneTransferMetricsForTesting(void) const;
    std::optional<forevervalidator::simulation::
                          CudaStaticConfigurationTransferMetrics>
            CudaStaticConfigurationTransferMetricsForTesting(void) const;
    const std::string &CudaInitializationDiagnostic() const noexcept;
    std::optional<forevervalidator::simulation::
                          CudaTimelineExecutionMetrics>
            CudaTimelineMetricsForTesting(void) const;
    forevervalidator::simulation::CudaTimelineBatchResult
            ExecuteCudaCandidateBatchForTesting(
                    const std::vector<ReplayControlTick> &ticks,
                    std::uint32_t candidateCount,
                    bool mutateControls,
                    std::uint64_t initialControlCursor,
                    bool cancellationRequested = false);
    ReplayCudaVehiclePrefixDifferential
            RunCudaCandidateBatchDifferentialForTesting(
                    const std::vector<ReplayControlTick> &ticks,
                    std::uint32_t candidateCount,
                    bool mutateControls,
                    std::uint64_t initialControlCursor);
    ReplayCudaVehiclePrefixDifferential
            RunCudaVehiclePrefixDifferentialForTesting(float dt);
    ReplayCudaVehiclePrefixDifferential
            RunCudaVehicleForceDifferentialForTesting(float dt);
    ReplayCudaVehiclePrefixDifferential
            RunCudaCollisionDifferentialForTesting(void);
    ReplayCudaVehiclePrefixDifferential
            RunCudaPhysicsStepDifferentialForTesting(void);
    ReplayCudaVehiclePrefixDifferential
            RunCudaCollisionSubstepDifferentialForTesting(float dt);
    ReplayCudaVehiclePrefixDifferential
            RunCudaPreCollisionDifferentialForTesting(float dt);
    ReplayCudaVehiclePrefixDifferential
            RunCudaTimelineTickDifferentialForTesting(
                    const ReplayControlTick &tick);
    bool StageCudaTimelinePrefixForTesting(
            const ReplayControlTick &tick);
    bool StageCollisionSubstepForTesting(float dt);
    bool StageCudaPreCollisionForTesting(float dt = 0.0f);
    const std::vector<ReplayStaticCollisionTriangle> &
            StaticCollisionTriangles() const noexcept;
    const std::vector<ReplayCheckpointTriggerSurface> &
            CheckpointTriggerSurfaces() const noexcept;
    const std::vector<ReplayBlockMotion> &BlockMotions() const noexcept;
    forevervalidator::experimental::PhysicsSandboxRenderSceneHandle
            StaticRenderScene() const noexcept;
    std::optional<std::uint32_t> ApplyReplayStuntTimePenalty(
            std::uint32_t overtimeMs);
    std::shared_ptr<const ReplaySimulationInstanceClone>
            CaptureRuntimeClone() const;
    std::unique_ptr<forevervalidator::simulation::CudaSearchExecutor>
            CreateCudaSearchExecutor(
                    forevervalidator::simulation::
                            CudaSearchExecutorConfiguration &&configuration,
                    std::uint64_t initialControlCursor,
                    std::string *diagnostic,
                    std::unique_ptr<forevervalidator::simulation::CudaSearchExecutor>
                            previous = {},
                    std::vector<ReplayControlTick> baselineTicks = {}) const;
#if FOREVERVALIDATOR_HAS_HIP
    std::unique_ptr<forevervalidator::simulation::HipSearchExecutor>
            CreateHipSearchExecutor(
                    forevervalidator::simulation::
                            CudaSearchExecutorConfiguration &&configuration,
                    std::uint64_t initialControlCursor,
                    std::string *diagnostic,
                    std::unique_ptr<forevervalidator::simulation::HipSearchExecutor>
                            previous = {},
                    std::vector<ReplayControlTick> baselineTicks = {}) const;
#endif
    std::unique_ptr<forevervalidator::simulation::VulkanSearchExecutor>
            CreateVulkanSearchExecutor(
                    forevervalidator::simulation::
                            CudaSearchExecutorConfiguration &&configuration,
                    std::uint64_t initialControlCursor,
                    std::string *diagnostic) const;
    bool PrepareRuntimeCloneRestore(
            const ReplaySimulationInstanceClone &clone);
    void RestoreRuntimeClone(
            const ReplaySimulationInstanceClone &clone) noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

#endif
