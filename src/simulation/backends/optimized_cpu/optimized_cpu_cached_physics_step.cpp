#include "simulation/backends/optimized_cpu/optimized_cpu_float_rules.h"
// OptimizedCpu physics step using immutable static-transform sidecars.

#include <optional>
#include <typeinfo>
#include <utility>

#include "engine/core/binary32_math.h"
#include "engine/core/mw_cmd_buffer_core.h"
#include "engine/physics/collision/hms_collision_manager.h"
#include "engine/physics/dynamics/hms_corpus.h"
#include "engine/physics/dynamics/hms_dyna.h"
#include "engine/physics/dynamics/hms_force_field.h"
#include "engine/physics/world/hms_zone.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_binary32_math.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_branch_hints.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_car_step.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_flat_car.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_static_surface_transform_cache.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vehicle_forces.h"

#if defined(__GNUC__) || defined(__clang__)
#define FV_CACHED_STEP_NOINLINE __attribute__((noinline))
#define FV_CACHED_STEP_LAMBDA __attribute__((always_inline))
#else
#define FV_CACHED_STEP_NOINLINE __declspec(noinline)
#define FV_CACHED_STEP_LAMBDA
#endif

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

// How many steps a tick is split into.
u32 CachedPhysicsStepSubsteps(const GmVec3 &linearSpeed,
                              const GmVec3 &angularSpeed,
                              float dt,
                              float maxStepDistance,
                              bool nativeBinary32) {
    const float linearSpeedLength = CachedPhysicsStepLength(
            (linearSpeed.y * linearSpeed.y + linearSpeed.x * linearSpeed.x) +
                    linearSpeed.z * linearSpeed.z,
            nativeBinary32);
    const float angularSpeedLength = CachedPhysicsStepLength(
            (angularSpeed.x * angularSpeed.x +
             angularSpeed.y * angularSpeed.y) +
                    angularSpeed.z * angularSpeed.z,
            nativeBinary32);
    u32 substeps = CachedPhysicsStepSubstepCount(
            linearSpeedLength, angularSpeedLength, dt, maxStepDistance);
    if (substeps > CachedPhysicsStepMaxSubsteps) {
        substeps = CachedPhysicsStepMaxSubsteps;
    }
    // A step distance below zero, which a map can set, may count none.
    return substeps == 0u ? 1u : substeps;
}

// All steps of a tick but the last one. Each of the first ones has a branch of
// its own that asks whether it is due: as most ticks have as many steps as the
// one before, these always go the same way, where the end of a loop would have to
// be told from its last turn.
template <typename Run, std::size_t... Index>
GM_INLINE void RunCachedPhysicsStepsAheadOfLast(
        u32 count, const Run &run, std::index_sequence<Index...>) {
    const bool mayBeMore = ((count > Index && (run(), true)) && ...);
    if (mayBeMore) {
        for (u32 done = sizeof...(Index); done < count; ++done) {
            run();
        }
    }
}

}  // namespace

#if FOREVERVALIDATOR_INLINE_X86_BINARY32
// The car as one block, if the coming steps can take it that way.
forevervalidator::simulation::OptimizedCpuFlatCar *
CHmsZoneDynamic::TryBeginFlatCar(
        CHmsCorpus &corpus,
        forevervalidator::simulation::
                OptimizedCpuVehicleForceContext *context) {
    if (context == nullptr || collisionSubstepObserver_ != nullptr ||
        ForceFields().size() > 1u) {
        return nullptr;
    }
    forevervalidator::simulation::OptimizedCpuFlatCar::Zone zone{
            {}, false, linearDampingCoef_, angularDampingCoef_};
    if (!ForceFields().empty()) {
        const CHmsForceField &field = *ForceFields().front();
        if (typeid(field) != typeid(CHmsForceFieldUniform)) {
            return nullptr;
        }
        const auto &uniform = static_cast<const CHmsForceFieldUniform &>(field);
        zone.gravity = uniform.value;
        zone.hasGravity = uniform.hasValue;
    }
    forevervalidator::simulation::OptimizedCpuFlatCar &flat =
            context->FlatCar();
    return flat.Begin(corpus, zone, *context) ? &flat : nullptr;
}
#endif

namespace {

// A step of the car that is one block and the answer to its contacts, if both
// take the straight way. Otherwise either the step has not been made, or the
// contacts wait for the general answer: those of a pass or, if there are none
// here, those that are still to be found.
enum class FlatStep { Done, IsNotMade, WantsAnswer };

#if FOREVERVALIDATOR_INLINE_X86_BINARY32
template <bool StepsFollow>
GM_INLINE FlatStep StepFlatCar(
        forevervalidator::simulation::OptimizedCpuFlatCar &flat,
        OptimizedCpuCarTick &tick,
        CHmsCollisionManagerSZone &zone,
        CHmsCorpus &corpus,
        float dt,
        bool isSeen,
        const OptimizedCpuPassContacts *&contacts) {
    contacts = nullptr;
    if (FV_UNLIKELY(!flat.Step(dt)) && !flat.StepOrBurnOut(dt)) {
        return FlatStep::IsNotMade;
    }
    if (FV_UNLIKELY(isSeen && flat.IsWatched())) {
        flat.ShowContactCheck();
    }
#if FOREVERVALIDATOR_OPTIMIZED_CPU_PASS_CONTACTS
    contacts = tick.FindContactsOfPlainCar(
            zone, corpus, flat.Rotation(), flat.Position(), &flat);
    if (FV_LIKELY(contacts != nullptr)) {
        // Between two ticks of a run that nobody sees, the block goes on.
        if (!StepsFollow && isSeen) {
            flat.PublishPose();
        }
        if (FV_LIKELY(flat.RespondToPass(*contacts, tick.shapes.owners,
                                         StepsFollow || !isSeen))) {
            return FlatStep::Done;
        }
    }
#else
    (void)tick;
    (void)zone;
    (void)corpus;
    (void)isSeen;
#endif
    return FlatStep::WantsAnswer;
}
#endif

}  // namespace

// The rest of a step that StepFlatCar did not finish, or all of it.
template <typename Detect, typename ComputeForces>
FV_CACHED_STEP_NOINLINE void CHmsZoneDynamic::FinishOptimizedCpuCachedStep(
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
        const OptimizedCpuPassContacts *contacts) {
#if FOREVERVALIDATOR_INLINE_X86_BINARY32
    if (flat != nullptr) {
        if (isMade) {
            flat->PublishPose();
            collisionBuffer_.Clear();
#if FOREVERVALIDATOR_OPTIMIZED_CPU_PASS_CONTACTS
            if (contacts != nullptr) {
                carTick.shapes.contacts.MergeInto(
                        carTick.shapes.owners, collisionBuffer_);
            } else if (collisionManagerZone_->HasQueuedSphereContacts()) {
                collisionManagerZone_->MergeQueuedSphereContacts(
                        collisionBuffer_);
            } else
#endif
            {
                detectCollisions(
                        *collisionManagerZone_, collisionBuffer_, &corpus);
            }
            flat->Respond(collisionBuffer_, stepsFollow || !isSeen);
            return;
        }
        flat->Leave();
        flat->LoseStart();
    }
#else
    (void)flat;
#endif
    (void)isMade;
    (void)carTick;
    (void)contacts;
    CHmsDyna &dyna = *corpus.Dynamics();
    NotifyBeforeCollisionSubstep(corpus, dt);
    if (car.Direct()) {
        car.TurnEarly(dt);
        computeForces(&corpus, dt, stepsFollow || !isSeen);
        car.Integrate(dt);
    } else {
        computeForces(&corpus, dt, stepsFollow || !isSeen);
        dyna.DoPreCollisionDynamicOptimizedCpu(dt);
    }
    collisionBuffer_.Clear();
    detectCollisions(*collisionManagerZone_, collisionBuffer_, &corpus);
    if (car.Direct()) {
        car.Respond(collisionBuffer_,
                    (!stepsFollow && isSeen) ||
                            collisionSubstepObserver_ != nullptr);
        car.Settle();
    } else {
        ComputeCollisionResponseOptimizedCpu();
        dyna.DoPostCollisionDynamic();
    }
    if (collisionSubstepObserver_ != nullptr) {
        NotifyAfterCollisionSubstep(corpus, dt);
        car.Forget();
    }
#if FOREVERVALIDATOR_INLINE_X86_BINARY32
    if (flat != nullptr) {
        flat->Return();
    }
#endif
}

template <bool StepsFollow, typename Detect, typename ComputeForces>
GM_INLINE void CHmsZoneDynamic::StepOptimizedCpuCachedBodyOnce(
        CHmsCorpus &corpus,
        float dt,
        const Detect &detectCollisions,
        const ComputeForces &computeForces,
        OptimizedCpuCarStep &car,
        bool isSeen,
        forevervalidator::simulation::OptimizedCpuFlatCar *flat,
        OptimizedCpuCarTick &carTick) {
    FlatStep result = FlatStep::IsNotMade;
    const OptimizedCpuPassContacts *contacts = nullptr;
#if FOREVERVALIDATOR_INLINE_X86_BINARY32
    if (flat != nullptr) {
        result = StepFlatCar<StepsFollow>(*flat, carTick,
                                          *collisionManagerZone_, corpus, dt,
                                          isSeen, contacts);
        if (FV_LIKELY(result == FlatStep::Done)) {
            return;
        }
    }
#endif
    FinishOptimizedCpuCachedStep(corpus, dt, detectCollisions, computeForces,
                                 car, StepsFollow, isSeen,
                                 result == FlatStep::WantsAnswer, flat,
                                 carTick, contacts);
}

template <typename Detect, typename ComputeForces>
void CHmsZoneDynamic::StepOptimizedCpuCachedBody(
        CHmsCorpus &corpus,
        float dt,
        u32 substeps,
        const Detect &detectCollisions,
        const ComputeForces &computeForces,
        OptimizedCpuCarStep &car,
        bool isSeen,
        forevervalidator::simulation::OptimizedCpuFlatCar *flat,
        OptimizedCpuCarTick &carTick) {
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
    RunCachedPhysicsStepsAheadOfLast(
            plan.count - 1u,
            [&]() FV_CACHED_STEP_LAMBDA {
                StepOptimizedCpuCachedBodyOnce<true>(
                        corpus, plan.splitDt, detectCollisions, computeForces,
                        car, isSeen, flat, carTick);
            },
            std::make_index_sequence<12u>{});
    StepOptimizedCpuCachedBodyOnce<false>(corpus, plan.lastDt, detectCollisions,
                                          computeForces, car, isSeen, flat,
                                          carTick);
}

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
    // Ends whichever way the tick does.
    struct CarTickScope {
        OptimizedCpuCarTick &tick;
        ~CarTickScope(void) { tick.End(); }
    } carTick{transforms.CarTick()};
    CHmsCorpus *const car = nativeBinary32 && vehicleForceContext != nullptr &&
                    vehicleForceContext->BoundsOfTick() != nullptr
            ? vehicleForceContext->TickCorpus()
            : nullptr;
    if (car != nullptr) {
        carTick.tick.Begin(vehicleForceContext->BoundsOfTick());
    }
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
    const auto planCarTick = [&](void) {
        GmVec3 speed;
        car->Dynamics()->GetLinearSpeed(speed);
        return carTick.tick.Plan(*collisionManagerZone_, *car, transforms,
                                 speed.LengthSquaredForCollision(),
                                 vehicleForceContext->SizeMayChange());
    };
    if (car == nullptr || !planCarTick()) {
        carTick.tick.End();
        collisionManagerZone_->PrepareCollisionsOptimizedCpu();
    }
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
            GmVec3 linearSpeed;
            GmVec3 angularSpeed;
            dyna->GetLinearSpeed(linearSpeed);
            dyna->GetAngularSpeed(angularSpeed);
            const u32 substeps = CachedPhysicsStepSubsteps(
                    linearSpeed, angularSpeed, dt,
                    dyna->Parameters().maxStepDistance, nativeBinary32);
            forevervalidator::simulation::OptimizedCpuFlatCar *flat = nullptr;
#if FOREVERVALIDATOR_INLINE_X86_BINARY32
            flat = TryBeginFlatCar(*corpus, vehicleForceContext);
#endif
            OptimizedCpuCarStep carStep;
            carStep.Begin(*corpus);
            StepOptimizedCpuCachedBody(*corpus, dt, substeps, detectCollisions,
                                       computeForces, carStep, true, flat,
                                       carTick.tick);
#if FOREVERVALIDATOR_INLINE_X86_BINARY32
            if (flat != nullptr) {
                flat->EndTick();
            }
#endif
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

void CHmsZoneDynamic::StepOnceOptimizedCpuNativeBinary32Cached(
        const OptimizedCpuStaticSurfaceTransformCache &transforms,
        forevervalidator::simulation::
                OptimizedCpuVehicleForceContext &context,
        CHmsCorpus &corpus,
        float dt) {
    // Ends whichever way the step does.
    struct CarTickScope {
        OptimizedCpuCarTick &tick;
        ~CarTickScope(void) { tick.End(); }
    } carTick{transforms.CarTick()};
    CHmsDyna &dyna = *corpus.Dynamics();
    if (context.BoundsOfTick() != nullptr && context.TickCorpus() == &corpus) {
        carTick.tick.Begin(context.BoundsOfTick());
    }
    if (!carTick.tick.IsOpen() ||
        !carTick.tick.Plan(
                *collisionManagerZone_, corpus, transforms,
                dyna.CurrentState().linearSpeed.LengthSquaredForCollision(),
                context.SizeMayChange())) {
        carTick.tick.End();
        collisionManagerZone_->PrepareCollisionsOptimizedCpu();
    }
    forevervalidator::simulation::OptimizedCpuFlatCar *flat = nullptr;
#if FOREVERVALIDATOR_INLINE_X86_BINARY32
    flat = TryBeginFlatCar(corpus, &context);
#endif
    OptimizedCpuCarStep carStep;
    carStep.Begin(corpus);
    StepOptimizedCpuCachedBody(
            corpus, dt, 1u,
            [&transforms](CHmsCollisionManagerSZone &collisionManagerZone,
                          CHmsCollisionBuffer &collisionBuffer,
                          CHmsCorpus *body) {
                collisionManagerZone.
                        DetectCollisionsCorpusOptimizedCpuNativeBinary32Cached(
                                collisionBuffer, body, transforms);
            },
            [this, &context](CHmsCorpus *body, float step, bool stepsFollow) {
                context.SetStepsFollow(stepsFollow);
                ComputeCorpusForcesOptimizedCpuVehicle(body, step, context);
            },
            carStep, true, flat, carTick.tick);
#if FOREVERVALIDATOR_INLINE_X86_BINARY32
    if (flat != nullptr) {
        flat->ForgetTick();
    }
#endif
}

bool CHmsZoneDynamic::BeginOptimizedCpuPlainTicks(
        CHmsCorpus &corpus, OptimizedCpuCarStep &car) {
    if (collisionSubstepObserver_ != nullptr ||
        collisionManagerZone_ == nullptr || dynamicCorpuses_.size() != 1u ||
        dynamicCorpuses_[0] != &corpus ||
        !corpus.IsExcludedFromInitialForcePass() ||
        !corpus.Dynamics()->IsDynamicActive()) {
        return false;
    }
    u32 found = 0u;
    for (u32 groupIndex = 0u; groupIndex < CHmsCollisionManager_GroupCount;
         groupIndex++) {
        const CHmsCollisionManagerSGroup &group =
                *collisionManagerZone_->GroupAtOrNull(groupIndex);
        if (group.IsDisabled()) {
            continue;
        }
        for (u32 index = 0u; index < group.NonStaticCorpusCount(); index++) {
            if (group.NonStaticCorpusAt(index) != &corpus) {
                return false;
            }
            found++;
        }
    }
    if (found != 1u || !car.Begin(corpus)) {
        return false;
    }
    car.ForgetOther();
    // Which bodies may meet depends on their speeds only between two groups
    // that both have moving ones.
    collisionManagerZone_->PrepareCollisionsOptimizedCpu();
    return true;
}

void CHmsZoneDynamic::OpenOptimizedCpuPlainTicks(
        const OptimizedCpuStaticSurfaceTransformCache &transforms,
        forevervalidator::simulation::
                OptimizedCpuVehicleForceContext &context) {
    if (context.BoundsOfTick() != nullptr) {
        transforms.CarTick().Begin(context.BoundsOfTick());
    }
}

void CHmsZoneDynamic::CloseOptimizedCpuPlainTicks(
        const OptimizedCpuStaticSurfaceTransformCache &transforms,
        forevervalidator::simulation::
                OptimizedCpuVehicleForceContext &context) {
    context.StoreCar();
    transforms.CarTick().End();
}

bool CHmsZoneDynamic::PhysicsStep2OptimizedCpuPlain(
        const OptimizedCpuStaticSurfaceTransformCache &transforms,
        forevervalidator::simulation::
                OptimizedCpuVehicleForceContext &context,
        CHmsCorpus &corpus,
        OptimizedCpuCarStep &car,
        bool isSeen,
        bool hasWatcher) {
    CHmsDyna &dyna = *corpus.Dynamics();
    const float dt = CachedPhysicsStepSecondsFromMwTime(
            CMwCmdBufferCore::Current()->Timer().GetSchemePeriod());
    forevervalidator::simulation::OptimizedCpuFlatCar *flat = nullptr;
#if FOREVERVALIDATOR_INLINE_X86_BINARY32
    if (context.FlatCar().IsOn()) {
        flat = &context.FlatCar();
    } else {
        if (car.RepeatsHeldTick(dt) && !dyna.HasContactCheckObserver()) {
            car.RepeatHeldTick(isSeen);
            car.EndTick(isSeen);
            return true;
        }
        flat = context.FlatCar().Resume() ? &context.FlatCar()
                                          : TryBeginFlatCar(corpus, &context);
        car.ForgetHeldTick();
    }
    if (flat != nullptr) {
        flat->BeginRunTick(isSeen);
    }
#endif
    std::optional<CHmsDyna::CHmsStateDyna> heldBody;
    if (flat == nullptr && car.IsHeld()) {
        heldBody.emplace(dyna.CurrentState());
    }
    if (isSeen) {
        dyna.CopyStateToTemp();
    }
    GmVec3 linearSpeed = dyna.CurrentState().linearSpeed;
    GmVec3 angularSpeed = dyna.CurrentState().angularSpeed;
#if FOREVERVALIDATOR_INLINE_X86_BINARY32
    if (flat != nullptr) {
        linearSpeed = flat->LinearSpeed();
        angularSpeed = flat->AngularSpeed();
    }
#endif
    OptimizedCpuCarTick &carTick = transforms.CarTick();
    if (carTick.IsOpen() &&
        !carTick.Plan(*collisionManagerZone_, corpus, transforms,
                      linearSpeed.LengthSquaredForCollision(),
                      context.SizeMayChange(), flat)) {
        carTick.End();
    }
    const u32 substeps =
            CachedPhysicsStepSubsteps(linearSpeed, angularSpeed, dt,
                                      dyna.Parameters().maxStepDistance, true);
    StepOptimizedCpuCachedBody(
            corpus, dt, substeps,
            [&transforms](CHmsCollisionManagerSZone &collisionManagerZone,
                          CHmsCollisionBuffer &collisionBuffer,
                          CHmsCorpus *body) {
                collisionManagerZone.
                        DetectCollisionsCorpusOptimizedCpuNativeBinary32Cached(
                                collisionBuffer, body, transforms);
            },
            [this, &context](CHmsCorpus *body, float step, bool stepsFollow) {
                context.SetStepsFollow(stepsFollow);
                ComputeCorpusForcesOptimizedCpuVehicle(
                        body, step, context, true);
            },
            car, isSeen, flat, carTick);
    bool goesOn = car.Direct() && !car.MetOther();
#if FOREVERVALIDATOR_INLINE_X86_BINARY32
    if (flat != nullptr) {
        goesOn = goesOn && !flat->MetOther();
        if (!isSeen) {
            flat->EndRunTick();
            return goesOn;
        }
        if (!hasWatcher && flat->KeepTick()) {
            dyna.CopyTempToState();
            return goesOn;
        }
        flat->EndTick();
    }
#endif
    if (isSeen) {
        dyna.CopyTempToState();
    }
    if (heldBody.has_value() && substeps == 1u) {
        car.NoteHeldTick(dt, *heldBody, collisionBuffer_);
    }
    car.EndTick(isSeen);
    return goesOn;
}

#undef FV_CACHED_STEP_NOINLINE
#undef FV_CACHED_STEP_LAMBDA
