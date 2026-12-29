// OptimizedCpu physics step using immutable static-transform sidecars.

#include "engine/core/binary32_math.h"
#include "engine/core/mw_cmd_buffer_core.h"
#include "engine/physics/collision/hms_collision_manager.h"
#include "engine/physics/dynamics/hms_corpus.h"
#include "engine/physics/dynamics/hms_dyna.h"
#include "engine/physics/world/hms_zone.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_binary32_math.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_car_step.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_static_surface_transform_cache.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vehicle_forces.h"

namespace {

constexpr u32 CachedPhysicsStepMaxSubsteps = 1000u;
constexpr float CachedPhysicsStepMwTimeToSeconds = 0.001f;

float CachedPhysicsStepSecondsFromMwTime(u32 schemePeriodMwTime) {
    return static_cast<float>(static_cast<int32_t>(schemePeriodMwTime)) *
           CachedPhysicsStepMwTimeToSeconds;
}

u32 CachedPhysicsStepSubstepCount(
        float linearSpeedLength,
        float angularSpeedLength,
        float dt,
        float maxStepDistance) {
    const float speedSum = linearSpeedLength + angularSpeedLength;
    const float scaled = (speedSum * dt) / maxStepDistance;
    return Binary32::TruncateToUint32Modulo(scaled) + 1u;
}

float CachedPhysicsStepLength(float lengthSquared, bool nativeBinary32) {
    return nativeBinary32
            ? forevervalidator::simulation::OptimizedCpuBinary32SqrtX86Sse2(
                      lengthSquared)
            : CIsqrt(lengthSquared);
}

}  // namespace

void CHmsZoneDynamic::PhysicsStep2OptimizedCpuCachedImpl(
        const OptimizedCpuStaticSurfaceTransformCache &transforms,
        bool nativeBinary32,
        forevervalidator::simulation::
                OptimizedCpuVehicleForceContext *vehicleForceContext) {
    const auto detectCollisions =
            [&transforms, nativeBinary32](
                    CHmsCollisionManagerSZone &collisionManagerZone,
                    CHmsCollisionBuffer &collisionBuffer,
                    CHmsCorpus *corpus) {
        if (nativeBinary32) {
            collisionManagerZone.
                    DetectCollisionsCorpusOptimizedCpuNativeBinary32Cached(
                            collisionBuffer, corpus, transforms);
        } else {
            collisionManagerZone.DetectCollisionsCorpusOptimizedCpuCached(
                    collisionBuffer, corpus, transforms);
        }
    };
    const auto computeForces =
            [this, vehicleForceContext](
                    CHmsCorpus *corpus, float dt, bool stepsFollow) {
        if (vehicleForceContext != nullptr) {
            vehicleForceContext->SetStepsFollow(stepsFollow);
            ComputeCorpusForcesOptimizedCpuVehicle(
                    corpus, dt, *vehicleForceContext);
        } else {
            ComputeCorpusForces(corpus, dt);
        }
    };
    float dt = CachedPhysicsStepSecondsFromMwTime(
            CMwCmdBufferCore::Current()->Timer().GetSchemePeriod());
    u32 corpusCount = static_cast<u32>(dynamicCorpuses_.size());
    for (u32 corpusIndex = 0; corpusIndex < corpusCount; corpusIndex++) {
        CHmsCorpus *corpus = dynamicCorpuses_[corpusIndex];
        if (!corpus->IsExcludedFromInitialForcePass()) {
            computeForces(corpus, dt, false);
            corpus->Dynamics()->DoPreCollisionDynamicOptimizedCpu(dt);
        }
    }
    collisionManagerZone_->PrepareCollisions();
    CHmsCollisionManagerSZone *collisionManagerZone = collisionManagerZone_;
    for (u32 groupIndex = 0;
         groupIndex < CHmsCollisionManager_GroupCount;
         groupIndex++) {
        CHmsCollisionManagerSGroup *group =
                collisionManagerZone->GroupAtOrNull(groupIndex);
        if (group->IsDisabled()) {
            continue;
        }

        u32 groupCorpusCount = group->NonStaticCorpusCount();
        for (u32 groupCorpusIndex = 0;
             groupCorpusIndex < groupCorpusCount;
             groupCorpusIndex++) {
            CHmsCorpus *corpus = group->NonStaticCorpusAt(groupCorpusIndex);
            CHmsDyna *dyna = corpus->Dynamics();

            if (dyna == 0) {
                collisionBuffer_.Clear();
                detectCollisions(
                        *collisionManagerZone, collisionBuffer_, corpus);
                ComputeCollisionResponseOptimizedCpu();
                continue;
            }
            if (!dyna->IsDynamicActive()) {
                continue;
            }

            dyna->CopyStateToTemp();
            float maxStepDistance = dyna->Parameters().maxStepDistance;
            GmVec3 linearSpeed;
            GmVec3 angularSpeed;
            dyna->GetLinearSpeed(linearSpeed);
            dyna->GetAngularSpeed(angularSpeed);

            float linearSpeedLength = CachedPhysicsStepLength(
                    (linearSpeed.y * linearSpeed.y +
                     linearSpeed.x * linearSpeed.x) +
                            linearSpeed.z * linearSpeed.z,
                    nativeBinary32);
            float angularSpeedLength = CachedPhysicsStepLength(
                    (angularSpeed.x * angularSpeed.x +
                     angularSpeed.y * angularSpeed.y) +
                            angularSpeed.z * angularSpeed.z,
                    nativeBinary32);
            u32 substeps = CachedPhysicsStepSubstepCount(
                    linearSpeedLength,
                    angularSpeedLength,
                    dt,
                    maxStepDistance);
            if (substeps > CachedPhysicsStepMaxSubsteps) {
                substeps = CachedPhysicsStepMaxSubsteps;
            }
            // A step distance below zero, which a map can set, may count none.
            if (substeps == 0u) {
                substeps = 1u;
            }

            OptimizedCpuCarStep car;
            car.Begin(*corpus);
            const auto runSubstep = [&](float substepDt, bool stepsFollow) {
                NotifyBeforeCollisionSubstep(*corpus, substepDt);
                if (car.Direct()) {
                    car.TurnEarly(substepDt);
                    computeForces(corpus, substepDt, stepsFollow);
                    car.Integrate(substepDt);
                } else {
                    computeForces(corpus, substepDt, stepsFollow);
                    dyna->DoPreCollisionDynamicOptimizedCpu(substepDt);
                }
                collisionBuffer_.Clear();
                detectCollisions(
                        *collisionManagerZone, collisionBuffer_, corpus);
                if (car.Direct()) {
                    car.Respond(collisionBuffer_);
                    car.Settle();
                } else {
                    ComputeCollisionResponseOptimizedCpu();
                    dyna->DoPostCollisionDynamic();
                }
                NotifyAfterCollisionSubstep(*corpus, substepDt);
            };

            // Most ticks are split like the one before. Read from there, the
            // steps' length does not wait for this tick's square roots: only
            // the comparison does.
            StepPlan &plan = optimizedCpuStepPlan_;
            if (plan.count != substeps || !(plan.dt == dt)) {
                plan.dt = dt;
                plan.count = substeps;
                plan.splitDt = dt / Binary32::FromUnsignedInteger(substeps);
                plan.lastDt = dt;
                for (u32 index = 1u; index < substeps; index++) {
                    plan.lastDt = plan.lastDt - plan.splitDt;
                }
            }
            for (u32 remainingSplitCount = plan.count - 1u;
                 remainingSplitCount != 0u;
                 remainingSplitCount--) {
                runSubstep(plan.splitDt, true);
            }
            runSubstep(plan.lastDt, false);
            dyna->CopyTempToState();
        }
    }

    for (u32 corpusIndex = 0; corpusIndex < corpusCount; corpusIndex++) {
        CHmsCorpus *corpus = dynamicCorpuses_[corpusIndex];
        corpus->NotifyOwnerAfterContacts();
    }
}

void CHmsZoneDynamic::PhysicsStep2OptimizedCpuCached(
        const OptimizedCpuStaticSurfaceTransformCache &transforms) {
    PhysicsStep2OptimizedCpuCachedImpl(transforms, false, nullptr);
}

void CHmsZoneDynamic::PhysicsStep2OptimizedCpuNativeBinary32Cached(
        const OptimizedCpuStaticSurfaceTransformCache &transforms,
        forevervalidator::simulation::
                OptimizedCpuVehicleForceContext &vehicleForceContext) {
    PhysicsStep2OptimizedCpuCachedImpl(
            transforms, true, &vehicleForceContext);
}
