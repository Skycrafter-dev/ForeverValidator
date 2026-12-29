#pragma once

#include <cstddef>
#include <vector>

#include "engine/core/engine_types.h"
#include "engine/physics/collision/hms_collision.h"
#include "engine/physics/collision/hms_collision_manager.h"
#include "engine/physics/dynamics/hms_corpus_registry.h"
#include "engine/physics/dynamics/hms_force_field.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_branch_hints.h"
struct CHmsCorpus;
class CHmsCollisionSubstepObserver {
public:
    virtual ~CHmsCollisionSubstepObserver() = default;
    virtual void BeforeCollisionSubstep(CHmsCorpus &corpus, float dt) = 0;
    virtual void AfterCollisionSubstep(CHmsCorpus &corpus, float dt) = 0;
};
class OptimizedCpuStaticSurfaceTransformCache;
class OptimizedCpuPassContacts;
struct OptimizedCpuCarStep;
namespace forevervalidator::simulation {
class OptimizedCpuVehicleForceContext;
struct OptimizedCpuFlatCar;
}

struct CHmsZone {
    CHmsZone(void);
    virtual ~CHmsZone(void);
    virtual CHmsCollisionManagerSZone *GetCollisionZone(void);
    CSceneVehicleWaterZone *WaterZone(void);
    const CSceneVehicleWaterZone *WaterZone(void) const;
    void CorpusChangeCat(unsigned long indexInCategory,
                         EHmsCorpusCat oldCategory,
                         EHmsCorpusCat newCategory);
    void CorpusChangeBuild(CHmsCorpus *corpus, int enabled);
    void CorpusChangeLightEmitter(CHmsCorpus *corpus, int enabled);
    void AddField(CHmsForceField *field);
    void RemoveField(CHmsForceField *field);
    virtual void AddCorpus(CHmsCorpus *corpus);
    virtual void RemoveCorpus(CHmsCorpus *corpus);
    void ChangeCorpusCategory(CHmsCorpus &corpus,
                              EHmsCorpusCat newCategory);
    bool AppendWaterPlaneEq(const GmVec4 &plane);
    std::size_t WaterPlaneEqCount(void) const;
    const GmVec4 *WaterPlaneEqAt(std::size_t index) const;

protected:
    bool ContainsCorpus(const CHmsCorpus &corpus) const {
        return corpusesByCategory_.Find(corpus).has_value();
    }
    CHmsCorpus *FirstCorpusOrNull(void) const {
        return corpusesByCategory_.FirstOrNull();
    }
    bool HasForceFields(void) const {
        return !forceFields_.empty();
    }
    CHmsForceField *LastForceField(void) const {
        return forceFields_.empty() ? nullptr : forceFields_.back();
    }
    const std::vector<CHmsForceField *> &ForceFields(void) const {
        return forceFields_;
    }

private:
    CHmsCorpusCategoryStore corpusesByCategory_;
    std::vector<CHmsCorpus *> buildCorpuses_;
    std::vector<CHmsCorpus *> lightEmitterCorpuses_;
    std::vector<CHmsForceField *> forceFields_;
    std::vector<GmVec4> waterPlaneEqs_;
};

struct CHmsZoneDynamic : CHmsZone {
    CHmsZoneDynamic(void);
    ~CHmsZoneDynamic(void) override;
    CHmsCollisionManagerSZone *GetCollisionZone(void) override;
    void BindCollisionManager(CHmsCollisionManagerSZone &managerZone);
    void UnbindCollisionManager(
            const CHmsCollisionManagerSZone &managerZone);
    void ResetSimulationState(void);
    void SetCollisionManagerZone(CHmsCollisionManagerSZone &managerZone);
    void ResetForceFields(float linearDamping, float angularDamping);
    void SetCollisionSubstepObserver(
            CHmsCollisionSubstepObserver *observer) noexcept {
        collisionSubstepObserver_ = observer;
    }
    void ComputeCorpusForces(
            CHmsCorpus *corpus,
            float dt);
    // Before a step whose tick's end replaces the write state, keepsPlaceOnly
    // leaves all of it but the place as it was.
    void ComputeCorpusForcesOptimizedCpuVehicle(
            CHmsCorpus *corpus,
            float dt,
            forevervalidator::simulation::
                    OptimizedCpuVehicleForceContext &context,
            bool keepsPlaceOnly = false);
    void AddCorpus(CHmsCorpus *corpus) override;
    void RemoveCorpus(CHmsCorpus *corpus) override;
    void SolveImpulse(
            const SHmsPhysicalCollision &collision,
            CHmsPhysicalContact *contactA,
            CHmsPhysicalContact *contactB);
    void ComputeCollisionResponse(
            void);
    void ComputeCollisionResponse(
            CHmsCollisionBuffer &collisionBuffer);
    void ComputeCollisionResponseOptimizedCpu(
            void);
    void PhysicsStep2(
            void);
    void PhysicsStep2OptimizedCpu(
            void);
    void PhysicsStep2OptimizedCpuNativeBinary32(
            forevervalidator::simulation::
                    OptimizedCpuVehicleForceContext &context);
    void PhysicsStep2OptimizedCpuCached(
            const OptimizedCpuStaticSurfaceTransformCache &transforms);
    void PhysicsStep2OptimizedCpuNativeBinary32Cached(
            const OptimizedCpuStaticSurfaceTransformCache &transforms,
            forevervalidator::simulation::
                    OptimizedCpuVehicleForceContext &context);
    // Whether this body is the only one that moves, no observer hears of its
    // steps and it takes the direct way. Holds until a contact goes the general
    // way. Prepares the collisions for all ticks until then.
    bool BeginOptimizedCpuPlainTicks(
            CHmsCorpus &corpus,
            OptimizedCpuCarStep &car);
    // Around ticks of that body that follow each other. In between its objects
    // may be behind.
    void OpenOptimizedCpuPlainTicks(
            const OptimizedCpuStaticSurfaceTransformCache &transforms,
            forevervalidator::simulation::
                    OptimizedCpuVehicleForceContext &context);
    void CloseOptimizedCpuPlainTicks(
            const OptimizedCpuStaticSurfaceTransformCache &transforms,
            forevervalidator::simulation::
                    OptimizedCpuVehicleForceContext &context);
    // PhysicsStep2OptimizedCpuNativeBinary32Cached for that body. An unseen
    // tick leaves what the next one replaces: the states before the tick, what
    // the wheels show and, if the car is in its block, its objects. A seen one
    // leaves in the objects what the state view reads, and with a watcher the
    // car's whole frame. False when Begin has to be asked again.
    FV_TICK_CALL bool PhysicsStep2OptimizedCpuPlain(
            const OptimizedCpuStaticSurfaceTransformCache &transforms,
            forevervalidator::simulation::
                    OptimizedCpuVehicleForceContext &context,
            CHmsCorpus &corpus,
            OptimizedCpuCarStep &car,
            bool isSeen,
            bool hasWatcher);

    // One step of that body after BeginTick, as in a tick that has only this one:
    // for the search of the moment of the finish.
    void StepOnceOptimizedCpuNativeBinary32Cached(
            const OptimizedCpuStaticSurfaceTransformCache &transforms,
            forevervalidator::simulation::
                    OptimizedCpuVehicleForceContext &context,
            CHmsCorpus &corpus,
            float dt);

private:
    void NotifyBeforeCollisionSubstep(CHmsCorpus &corpus, float dt) {
        if (collisionSubstepObserver_ != nullptr) {
            collisionSubstepObserver_->BeforeCollisionSubstep(corpus, dt);
        }
    }
    void NotifyAfterCollisionSubstep(CHmsCorpus &corpus, float dt) {
        if (collisionSubstepObserver_ != nullptr) {
            collisionSubstepObserver_->AfterCollisionSubstep(corpus, dt);
        }
    }

    void PhysicsStep2OptimizedCpuCachedImpl(
            const OptimizedCpuStaticSurfaceTransformCache &transforms,
            bool nativeBinary32,
            forevervalidator::simulation::
                    OptimizedCpuVehicleForceContext *vehicleForceContext);

    // One step of a body with dynamics. FinishOptimizedCpuCachedStep does what
    // the straight way of a car leaves.
    template <typename Detect, typename ComputeForces>
    FV_TICK_CALL void FinishOptimizedCpuCachedStep(
            CHmsCorpus &corpus,
            float dt,
            const Detect &detectCollisions,
            const ComputeForces &computeForces,
            OptimizedCpuCarStep &car,
            bool stepsFollow,
            bool isSeen,
            bool isMade,
            forevervalidator::simulation::OptimizedCpuFlatCar *flat,
            OptimizedCpuCarTick &carTick,
            const OptimizedCpuPassContacts *contacts);
    template <bool StepsFollow, typename Detect, typename ComputeForces>
    FV_TICK_CALL void StepOptimizedCpuCachedBodyOnce(
            CHmsCorpus &corpus,
            float dt,
            const Detect &detectCollisions,
            const ComputeForces &computeForces,
            OptimizedCpuCarStep &car,
            bool isSeen,
            forevervalidator::simulation::OptimizedCpuFlatCar *flat,
            OptimizedCpuCarTick &carTick);

    // One tick of a body with dynamics, in as many steps as its speed asks for.
    template <typename Detect, typename ComputeForces>
    FV_TICK_CALL void StepOptimizedCpuCachedBody(
            CHmsCorpus &corpus,
            float dt,
            u32 substeps,
            const Detect &detectCollisions,
            const ComputeForces &computeForces,
            OptimizedCpuCarStep &car,
            bool isSeen,
            forevervalidator::simulation::OptimizedCpuFlatCar *flat,
            OptimizedCpuCarTick &carTick);

    forevervalidator::simulation::OptimizedCpuFlatCar *TryBeginFlatCar(
            CHmsCorpus &corpus,
            forevervalidator::simulation::
                    OptimizedCpuVehicleForceContext *context);

    // How the last tick was split into steps.
    struct StepPlan {
        float dt = 0.0f;
        u32 count = 0u;
        float splitDt = 0.0f;
        float lastDt = 0.0f;
    };

    StepPlan optimizedCpuStepPlan_;
    float linearDampingCoef_ = 1.0f;
    float angularDampingCoef_ = 1.0f;
    std::vector<CHmsCorpus *> dynamicCorpuses_;
    std::vector<CHmsCorpus *> zombieCorpuses_;
    CHmsCollisionBuffer collisionBuffer_;
    CHmsCollisionManagerSZone *collisionManagerZone_ = nullptr;
    CHmsCollisionSubstepObserver *collisionSubstepObserver_ = nullptr;
};
