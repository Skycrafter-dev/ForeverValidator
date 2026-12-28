#pragma once

#include <cstdint>
#include <memory>

#include "engine/physics/dynamics/hms_item.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_binary32_math.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vehicle_collision_bounds_plan.h"

struct CPlugTree;
class CSceneVehicleCar;
class CSceneVehicleCarTuning;
class CSceneVehicleCarWheelSurfaceObserver;
struct CHmsCorpus;

namespace forevervalidator::simulation {

struct OptimizedCpuCompiledVehicleTuning;

// Per-runtime routing state for exact native vehicle-force specializations.
// It never replaces the item's callback: a mismatch therefore falls through to
// the authoritative callback before any vehicle-owned state is changed.
class OptimizedCpuVehicleForceContext final {
public:
    OptimizedCpuVehicleForceContext(void);
    ~OptimizedCpuVehicleForceContext(void);

    OptimizedCpuVehicleForceContext(
            const OptimizedCpuVehicleForceContext &) = delete;
    OptimizedCpuVehicleForceContext &operator=(
            const OptimizedCpuVehicleForceContext &) = delete;

    void BeginTick(
            CSceneVehicleCar &car,
            OptimizedCpuBinary32MathPath mathPath,
            CHmsItem::CCallback *enabledComputeForcesCallback) noexcept;
    void Reset(void) noexcept;

    bool IsTickEligible(void) const noexcept { return tickEligible_; }
    bool WouldUseSpecializationFor(
            const CHmsItem *item) const noexcept;
    bool TryComputeOwnerForces(CHmsCorpus *corpus, float dt);

private:
    bool CompileTuning(CSceneVehicleCar &car,
                       const CSceneVehicleCarTuning &tuning) noexcept;

    CSceneVehicleCar *car_ = nullptr;
    CHmsItem *item_ = nullptr;
    CSceneVehicleCarTuning *tuning_ = nullptr;
    CPlugTree *collisionTree_ = nullptr;
    CSceneVehicleCarWheelSurfaceObserver *wheelSurfaceObserver_ = nullptr;
    CHmsItem::CCallback *canonicalCallback_ = nullptr;
    std::unique_ptr<OptimizedCpuCompiledVehicleTuning> compiledTuning_;
    // No curve has changed since the tuning was last compared while the latest
    // revision of all curves is this one.
    std::uint64_t comparedCurveRevision_ = 0u;
    OptimizedCpuVehicleCollisionBoundsPlan collisionBoundsPlan_;
    bool collisionBoundsPlanAttempted_ = false;
    bool wheelSurfaceObserverPreservesDynamics_ = true;
    bool stableEligible_ = false;
    bool tickEligible_ = false;
};

}  // namespace forevervalidator::simulation
