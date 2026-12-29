#ifndef TMNF_REPLAY_PHYSICS_WORLD_H
#define TMNF_REPLAY_PHYSICS_WORLD_H

#include <optional>

#include "simulation/control/replay_control_timeline.h"
#include "simulation/runtime/replay_environment_definition.h"
#include "engine/physics/collision/hms_collision_manager.h"
#include "engine/physics/world/hms_zone.h"
#include "engine/core/mw_cmd_buffer_core.h"
#include "simulation/runtime/replay_environment.h"
#include "simulation/replay/replay_map_scene.h"
struct CHmsCorpus;
class CSceneVehicleCar;
class CTrackManiaRace;
class OptimizedCpuStaticSurfaceTransformCache;
namespace forevervalidator::simulation {
class OptimizedCpuVehicleForceContext;
}

class ReplayPhysicsWorld {
public:
    struct RuntimeClone {
        std::uint32_t schemePeriodMs = 0u;
        std::uint32_t tickTimeMs = 0u;
        std::uint32_t blockClockMs = 0u;
    };
    ReplayPhysicsWorld();

    ReplayMapSceneResult ConnectMapScene(
            ReplayMapScene &mapScene,
            CSceneVehicleCar *vehicle,
            CTrackManiaRace &race);
    void InstallEnvironment(
            ReplayEnvironment &environment,
            const ReplayEnvironmentDefinition &definition,
            bool vehicleForceCallbacksEnabled);
    // Before the environment is built anew.
    void ForgetEnvironment() noexcept { installedForceCallbacks_.reset(); }
    void AddVehicleBody(CHmsCorpus &corpus);
    void SetSimulationTime(const ReplayControlTick &tick);
    // The same once this world's clock is the current one.
    void SetSimulationTimeOfCurrent(const ReplayControlTick &tick) {
        commandBuffer_.SetSimulationTime(tick.periodMs, tick.timeMs);
    }
    void InstallSimulationTimeAsCurrent() {
        commandBuffer_.InstallAsCurrent();
    }
    // Puts the blocks that move where they are when their clock shows this
    // time.
    void MoveBlocks(std::uint32_t clockMs) noexcept;
    std::uint32_t BlockClockMs() const noexcept { return blockClockMs_; }
    void Step();
    void StepOptimizedCpu();
    void StepOptimizedCpuNativeBinary32(
            forevervalidator::simulation::
                    OptimizedCpuVehicleForceContext &vehicleForceContext);
    void StepOptimizedCpuCached(
            const OptimizedCpuStaticSurfaceTransformCache &transforms);
    void StepOptimizedCpuNativeBinary32Cached(
            const OptimizedCpuStaticSurfaceTransformCache &transforms,
            forevervalidator::simulation::
                    OptimizedCpuVehicleForceContext &vehicleForceContext);

    CHmsZoneDynamic &Zone() { return zone_; }
    CHmsCollisionManagerSZone &CollisionZone() { return *collisionZone_; }
    RuntimeClone CaptureRuntimeClone() const noexcept;
    void RestoreRuntimeClone(const RuntimeClone &clone) noexcept;

private:
    CHmsCollisionManagerSZone localCollisionZone_{0u, nullptr};
    CHmsZoneDynamic zone_;
    CHmsCollisionManagerSZone *collisionZone_ = &localCollisionZone_;
    CMwCmdBufferCore commandBuffer_;
    ReplayMapScene *mapScene_ = nullptr;
    std::uint32_t blockClockMs_ = 0u;
    // How the environment was installed last. Nothing else changes it.
    std::optional<bool> installedForceCallbacks_;
};

#endif
