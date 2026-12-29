#pragma once

#include <array>
#include <cstdint>
#include <memory>

#include "engine/physics/dynamics/hms_item.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_binary32_math.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vehicle_collision_bounds_plan.h"

struct CPlugTree;
class CSceneVehicleCar;
class CSceneVehicleCarTuning;
class CSceneVehicleCarWheelSurfaceObserver;
class CSceneVehicleWaterZone;
struct CPlugPhysicalParameters;
struct CHmsCorpus;

namespace forevervalidator::simulation {

struct OptimizedCpuCompiledVehicleTuning;
struct OptimizedCpuFlatCar;

// What a step does to the wheels that only the end of the tick shows: the next
// step would do it again. The last step of a tick does it for all of them.
struct OptimizedCpuVehicleLateWheels {
    // The last directions of the ground under each wheel, one bit for each
    // wheel that has touched it.
    float normalX[4]{};
    float normalY[4]{};
    float normalZ[4]{};
    int touching = 0;
    // How far the front wheels are turned.
    float steering = 0.0f;
    float yawDenominator = 0.0f;
    bool turned = false;
    // Whether the observer of the wheel surfaces has news to hear, and whether
    // it can wait for them.
    bool surfacesMoved = false;
    bool surfacesMayWait = false;
    // Whether the shapes can have another size than when their bounds were
    // compiled.
    bool sizeMayChange = false;

    bool IsClear(void) const noexcept {
        return !turned && touching == 0 && !surfacesMoved;
    }
    void Clear(void) noexcept {
        touching = 0;
        turned = false;
        surfacesMoved = false;
    }
};

// What the forces of a tick's steps read about the car's body and zone.
struct OptimizedCpuVehicleTickBody {
    // The zone's water, or null.
    const CSceneVehicleWaterZone *water = nullptr;
    CPlugPhysicalParameters *solid = nullptr;
    // Whether a step of this tick has copied the solid's parameters.
    bool parametersAreCurrent = false;
};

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
    // What the map's scripts can do in the middle of a tick, if it has any.
    struct Scripts {
        // Counts the times they were called there. The next step starts anew
        // then: the car may be another one.
        const std::uint32_t *calls = nullptr;
        bool readWheels = false;
        // Another one when the car's tuning is a new object, which may lie where
        // an older one was.
        std::uint32_t tuningNumber = 0u;
    };
    // Between ticks, with nothing left of the car's view.
    void SetScripts(const Scripts &scripts) noexcept;
    // Whether the car's shapes can have another size in each tick.
    void SetSizeMayChange(bool mayChange) noexcept {
        lateWheels_.sizeMayChange = mayChange;
    }

    // The bounds of the car's tree in a tick whose steps keep to this path and
    // that no script interrupts, or null.
    const OptimizedCpuVehicleCollisionBoundsPlan *BoundsOfTick(
            void) const noexcept {
        return scripts_.calls == nullptr && tickCorpus_ != nullptr &&
                       collisionBoundsPlan_.IsFor(collisionTree_)
                ? &collisionBoundsPlan_
                : nullptr;
    }
    bool SizeMayChange(void) const noexcept {
        return lateWheels_.sizeMayChange;
    }
    CHmsCorpus *TickCorpus(void) const noexcept { return tickCorpus_; }
    // Whether nothing changes what the car is made of while the race runs.
    void SetCarStaysTheSame(bool staysTheSame) noexcept {
        carStaysTheSame_ = staysTheSame;
    }
    OptimizedCpuFlatCar &FlatCar(void) noexcept { return *flatCar_; }
    // Brings the car's objects up to date. Its block goes on from there until
    // the next BeginTick.
    void StoreCar(void);
    // The car's body alone, between ticks that run back to back.
    void ShowBody(void);
    // What the steps left of the car that is only looked at: works it out, or
    // forgets it because the car gets another state.
    void SettleCar(void);
    bool HasCarView(void) const noexcept;
    void DiscardCarView(void) noexcept;
    // Lets it wait while the car is in another state, and brings it back.
    void SwapCarView(void) noexcept;

    bool IsTickEligible(void) const noexcept { return tickEligible_; }
    bool WouldUseSpecializationFor(
            const CHmsItem *item) const noexcept;
    bool TryComputeOwnerForces(CHmsCorpus *corpus, float dt);

    // Whether more steps of the same tick follow the next one. It may leave
    // some work to them then.
    void SetStepsFollow(bool stepsFollow) noexcept {
        stepsFollow_ = stepsFollow && !scripts_.readWheels;
    }
    // Does the work that is left now.
    void FinishWheels(void);
    // The rotations that the wheels are seen in.
    void TurnedWheels(float steering,
                      float yawDenominator,
                      std::array<GmMat3, 4u> &rotations) const;

private:
    friend struct OptimizedCpuFlatCar;

    bool CompileTuning(CSceneVehicleCar &car,
                       const CSceneVehicleCarTuning &tuning) noexcept;
    void BeginAfterScripts(const CHmsCorpus &corpus);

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
    bool stepsFollow_ = false;
    Scripts scripts_;
    // How often they had been called when the tick, or the rest of it, began.
    std::uint32_t scriptCalls_ = 0u;
    OptimizedCpuVehicleTickBody tickBody_;
    // The car's corpus in a tick that takes this path.
    CHmsCorpus *tickCorpus_ = nullptr;
    OptimizedCpuVehicleLateWheels lateWheels_;
    std::unique_ptr<OptimizedCpuFlatCar> flatCar_;
    bool carStaysTheSame_ = false;
};

}  // namespace forevervalidator::simulation
