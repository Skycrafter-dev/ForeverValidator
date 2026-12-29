#include "simulation/backends/optimized_cpu/optimized_cpu_float_rules.h"
// OptimizedCpu physics step routed to native-binary32 collision kernels.

#include "engine/core/binary32_math.h"
#include "engine/core/mw_cmd_buffer_core.h"
#include "engine/physics/collision/hms_collision_manager.h"
#include "engine/physics/dynamics/hms_corpus.h"
#include "engine/physics/dynamics/hms_dyna.h"
#include "engine/physics/world/hms_zone.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vehicle_forces.h"

namespace {

constexpr u32 PhysicsStep2MaxSubsteps = 1000u;
constexpr float MwTimeToSeconds = 0.001f;

float SecondsFromMwTime(u32 schemePeriodMwTime) {
    return static_cast<float>(static_cast<int32_t>(schemePeriodMwTime)) *
           MwTimeToSeconds;
}

u32 ComputeNativeBinary32StepSubstepCount(
        float linearSpeedLength,
        float angularSpeedLength,
        float dt,
        float maxStepDistance) {
    const float speedSum = linearSpeedLength + angularSpeedLength;
    const float scaled = (speedSum * dt) / maxStepDistance;
    return Binary32::TruncateToUint32Modulo(scaled) + 1u;
}

}  // namespace

void CHmsZoneDynamic::PhysicsStep2OptimizedCpuNativeBinary32(
        forevervalidator::simulation::
                OptimizedCpuVehicleForceContext &vehicleForceContext) {
    float dt = SecondsFromMwTime(
            CMwCmdBufferCore::Current()->Timer().GetSchemePeriod());
    u32 corpusCount = static_cast<u32>(dynamicCorpuses_.size());
    for (u32 corpusIndex = 0; corpusIndex < corpusCount; corpusIndex++) {
        CHmsCorpus *corpus = dynamicCorpuses_[corpusIndex];
        if (!corpus->IsExcludedFromInitialForcePass()) {
            ComputeCorpusForcesOptimizedCpuVehicle(
                    corpus, dt, vehicleForceContext);
            corpus->Dynamics()->DoPreCollisionDynamic(dt);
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
            CHmsCorpus *corpus =
                    group->NonStaticCorpusAt(groupCorpusIndex);
            CHmsDyna *dyna = corpus->Dynamics();

            if (dyna == 0) {
                collisionBuffer_.Clear();
                collisionManagerZone->
                        DetectCollisionsCorpusOptimizedCpuNativeBinary32(
                                collisionBuffer_, corpus);
                ComputeCollisionResponse();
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

            float linearSpeedLength =
                    linearSpeed.PhysicsStep2LinearSpeedLength();
            float angularSpeedLength =
                    angularSpeed.PhysicsStep2AngularSpeedLength();
            u32 substeps = ComputeNativeBinary32StepSubstepCount(
                    linearSpeedLength,
                    angularSpeedLength,
                    dt,
                    maxStepDistance);
            if (substeps > PhysicsStep2MaxSubsteps) {
                substeps = PhysicsStep2MaxSubsteps;
            }

            float remainingDt = dt;
            if (substeps > 1) {
                float splitDt =
                        ((dt) / Binary32::FromUnsignedInteger((substeps)));
                for (u32 remainingSplitCount = substeps - 1;
                     remainingSplitCount != 0;
                     remainingSplitCount--) {
                    NotifyBeforeCollisionSubstep(*corpus, splitDt);
                    vehicleForceContext.SetStepsFollow(true);
                    ComputeCorpusForcesOptimizedCpuVehicle(
                            corpus, splitDt, vehicleForceContext);
                    dyna->DoPreCollisionDynamic(splitDt);
                    collisionBuffer_.Clear();
                    collisionManagerZone->
                            DetectCollisionsCorpusOptimizedCpuNativeBinary32(
                                    collisionBuffer_, corpus);
                    ComputeCollisionResponse();
                    dyna->DoPostCollisionDynamic();
                    NotifyAfterCollisionSubstep(*corpus, splitDt);
                    remainingDt = ((remainingDt) - (splitDt));
                }
            }

            NotifyBeforeCollisionSubstep(*corpus, remainingDt);
            vehicleForceContext.SetStepsFollow(false);
            ComputeCorpusForcesOptimizedCpuVehicle(
                    corpus, remainingDt, vehicleForceContext);
            dyna->DoPreCollisionDynamic(remainingDt);
            collisionBuffer_.Clear();
            collisionManagerZone->
                    DetectCollisionsCorpusOptimizedCpuNativeBinary32(
                            collisionBuffer_, corpus);
            ComputeCollisionResponse();
            dyna->DoPostCollisionDynamic();
            NotifyAfterCollisionSubstep(*corpus, remainingDt);
            dyna->CopyTempToState();
        }
    }

    for (u32 corpusIndex = 0; corpusIndex < corpusCount; corpusIndex++) {
        CHmsCorpus *corpus = dynamicCorpuses_[corpusIndex];
        corpus->NotifyOwnerAfterContacts();
    }
}
