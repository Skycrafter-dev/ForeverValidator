// Generated from src/simulation/backends/cuda/cuda_finish_time_refinement.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
#ifndef FOREVERVALIDATOR_HIP_FINISH_TIME_REFINEMENT_CUH
#define FOREVERVALIDATOR_HIP_FINISH_TIME_REFINEMENT_CUH

#include <cstdint>

#include <forevervalidator/finish_time.h>

#include "simulation/backends/hip/generated/hip_exact_math.cuh"
#include "simulation/backends/hip/generated/hip_finish_time_origin.cuh"
#include "simulation/backends/hip/generated/hip_physics_step.cuh"

namespace forevervalidator::simulation::hip::finish {

// Room for a car, empty.
union KeptCar {
    __device__ KeptCar() {}
    HipCandidatePhysicsState car;
};

struct Refinement {
    bool present = false;
    bool failed = false;
    bool rejected = false;
    forevervalidator::FinishTimeEstimate estimate{};
    // What a launch leaves to the next one: the attempt itself (its kept car says from which tick), or the search within the substep that finishes.
    enum Left : std::uint32_t { Nothing = 0u, Attempt = 1u, Substep = 2u };
    std::uint32_t left = Nothing;
    double startNs = 0.0;   // (of that substep)
    double lower = 0.0;
    double upper = 0.0;
};

// Whether a launch has lasted long enough: asked after each of the search's tries, 24 of them for a tick of 10 ms.
struct NeverOver {
    __device__ bool operator()() const { return false; }
};

// What a search's batch knows of its own finishes while they are measured. An attempt that is certainly after one with a lower number can be neither the
// batch's best nor one of its improvements, which are counted in the order of the numbers: measuring it can end there.
struct EarlierFinishes {
    static constexpr std::uint32_t Groups = 64u;
    unsigned long long *bests = nullptr;   // for each group of numbers: no finish of the groups before it can be later than this (Groups of them)
    std::uint32_t group = 0u;
    __device__ static std::uint32_t GroupOf(std::uint32_t slot, std::uint32_t slots) { return static_cast<std::uint32_t>(static_cast<std::uint64_t>(slot) * Groups / slots); }
    __device__ std::uint64_t Bound() const { return *reinterpret_cast<const volatile unsigned long long *>(bests + group); }
    __device__ void Finishes(std::uint64_t upperNs) const {
        for (std::uint32_t g = group + 1u; g < Groups && upperNs < *reinterpret_cast<const volatile unsigned long long *>(bests + g); ++g) {
            atomicMin(bests + g, static_cast<unsigned long long>(upperNs));
        }
    }
};
struct NoEarlierFinishes {
    __device__ std::uint64_t Bound() const { return ~std::uint64_t{0}; }
    __device__ void Finishes(std::uint64_t) const {}
};

template <
        bool TrackCollisionDiagnostics,
        bool ReuseWheelPassInvariants,
        bool TrustedInputs,
        bool CompactReplacements,
        bool EightOrderedEllipsoids,
        bool WarpCoherentAcceleration,
        typename Scratch,
        typename Scripts>
__device__ inline physics::Status ProbeFinishSubstep(
        const HipPackedSceneHeader *scene,
        const HipPackedStaticConfigurationHeader *configuration,
        HipCandidatePhysicsState &candidate,
        float dt,
        Scratch &scratch,
        Scripts &scripts) {
    const vehicle::ForceStatus forceStatus =
            physics::ForcePass<
                    ReuseWheelPassInvariants,
                    HipHandlingSpecialization::Generic>(
                    candidate, configuration, dt);
    if (forceStatus != vehicle::ForceStatus::Success) {
        return static_cast<physics::Status>(
                static_cast<std::uint32_t>(
                        physics::Status::UnsupportedForceBase) +
                static_cast<std::uint32_t>(forceStatus));
    }
    dynamics::PreCollision<CompactReplacements>(
            candidate.body, scratch, dt);
    // Every surface, not only triggers: the contacts are merged together, so
    // a wall touched with the finish (a bug finish) can change which trigger
    // contacts remain, as on the CPU.
    const collision::Status collisionStatus =
            collision::Detect<
                    TrackCollisionDiagnostics,
                    TrustedInputs,
                    EightOrderedEllipsoids,
                    WarpCoherentAcceleration,
                    false>(
                    scene, configuration, candidate, scratch, scripts);
    if (collisionStatus != collision::Status::Success) {
        return static_cast<physics::Status>(
                static_cast<std::uint32_t>(
                        physics::Status::CollisionFailureBase) +
                static_cast<std::uint32_t>(collisionStatus));
    }
    const HipSceneActor *actors =
            collision::detail::SceneSection<HipSceneActor>(
                    scene, scene->actors);
    for (std::uint32_t index = 0u;
         index < scratch.collisionCount; ++index) {
        decltype(auto) contact =
                collision::detail::OrderedCollisionAt(scratch, index);
        if (contact.staticActorIndex >= scene->actors.count) {
            return static_cast<physics::Status>(
                    static_cast<std::uint32_t>(
                            physics::Status::CollisionFailureBase) +
                    static_cast<std::uint32_t>(
                            collision::Status::InvalidScene));
        }
        const HipSceneActor &actor =
                actors[contact.staticActorIndex];
        if (static_cast<std::uint32_t>(
                    actor.itemProperties.collisionGroup) == 1u) {
            race::OnTriggerContact(candidate, actor, scripts);
        }
    }
    return physics::Status::Success;
}

// The search for the finish within the substep that begins with preSubstep: goes on from what output knows (lower, upper).
template <
        bool TrackCollisionDiagnostics = true,
        bool ReuseWheelPassInvariants = false,
        bool TrustedInputs = false,
        bool CompactReplacements = false,
        bool EightOrderedEllipsoids = false,
        bool WarpCoherentAcceleration = false,
        typename Scratch,
        typename Scripts = const race_scripts::NoRaceScripts,
        typename Earlier = NoEarlierFinishes,
        typename Over = NeverOver>
__device__ inline void RefineSubstep(
        const HipPackedSceneHeader *scene,
        const HipPackedStaticConfigurationHeader *configuration,
        const HipCandidatePhysicsState &preSubstep,
        HipCandidatePhysicsState &probe,   // (for the tries: nothing of it is read)
        Scratch &scratch,
        Refinement &output,
        std::uint64_t targetResolutionNs = 1u,
        std::uint64_t incumbentUpperNs =
                ~std::uint64_t{0},
        Scripts &scripts = race_scripts::NoRaceScripts{},
        const Earlier &earlier = Earlier{},
        const Over &over = Over{}) {
    const double substepStartNs = output.startNs;
    double lower = output.lower;
    double upper = output.upper;
    output.left = Refinement::Nothing;
    const auto late = [&]() {
        return lower >= static_cast<double>(incumbentUpperNs) || lower >= static_cast<double>(earlier.Bound());
    };
    if (late()) {
        output.rejected = true;
        return;
    }
    for (;;) {
        const std::uint64_t intervalLower =
                static_cast<std::uint64_t>(floor(lower));
        const std::uint64_t intervalUpper =
                static_cast<std::uint64_t>(ceil(upper));
        if (intervalUpper >= intervalLower &&
            intervalUpper - intervalLower <= targetResolutionNs) {
            break;
        }
        const std::uint64_t firstInterior =
                static_cast<std::uint64_t>(floor(lower)) + 1u;
        const std::uint64_t upperCeiling =
                static_cast<std::uint64_t>(ceil(upper));
        if (upperCeiling == 0u || firstInterior >= upperCeiling) {
            break;
        }
        const std::uint64_t lastInterior = upperCeiling - 1u;
        const std::uint64_t candidateNs =
                firstInterior +
                (lastInterior - firstInterior) / 2u;
        const float partialDt = static_cast<float>(
                (static_cast<double>(candidateNs) -
                 substepStartNs) /
                1000000000.0);
        if (!(partialDt > 0.0f)) {
            lower = static_cast<double>(candidateNs);
            if (late()) {
                output.rejected = true;
                return;
            }
            continue;
        }
        race::CopyWhole(preSubstep, probe);
        if constexpr (Scripts::Runs) {
            scripts.candidate = &probe;
            scripts.TakeKept();
        }
        const physics::Status status =
                ProbeFinishSubstep<
                        TrackCollisionDiagnostics,
                        ReuseWheelPassInvariants,
                        TrustedInputs,
                        CompactReplacements,
                        EightOrderedEllipsoids,
                        WarpCoherentAcceleration>(
                        scene, configuration, probe,
                        partialDt, scratch, scripts);
        if (status != physics::Status::Success) {
            output.failed = true;
            return;
        }
        if (probe.race.progress.raceCompleted) {
            upper = static_cast<double>(candidateNs);
            earlier.Finishes(candidateNs);
        } else {
            lower = static_cast<double>(candidateNs);
        }
        if (late()) {
            output.rejected = true;
            return;
        }
        if (over()) {
            output.lower = lower;
            output.upper = upper;
            output.left = Refinement::Substep;
            return;
        }
    }
    // (at the very time it can still win with fewer inputs)
    if (upper > static_cast<double>(incumbentUpperNs)) {
        output.rejected = true;
        return;
    }
    output.estimate.lowerBoundNs =
            static_cast<std::uint64_t>(floor(lower));
    output.estimate.upperBoundNs =
            static_cast<std::uint64_t>(ceil(upper));
    output.estimate.estimatedNs = output.estimate.upperBoundNs;
    output.present = output.estimate.lowerBoundNs < output.estimate.upperBoundNs &&
                     output.estimate.upperBoundNs - output.estimate.lowerBoundNs <=
                             targetResolutionNs;
    output.failed = !output.present;
}

// ReplayFinishTimeAtTickStart: for a finish that no substep passed.
__device__ inline void FinishAtTickStart(
        const HipControlTick &tick,
        std::uint64_t incumbentUpperNs,
        Refinement &output) {
    const std::uint64_t tickStartNs = TickStartNanoseconds(tick.timeMs);
    output.rejected = tickStartNs > incumbentUpperNs;
    output.present = !output.rejected && tickStartNs != 0u;
    output.failed = !output.rejected && !output.present;
    output.estimate.lowerBoundNs = tickStartNs - 1u;
    output.estimate.upperBoundNs = tickStartNs;
    output.estimate.estimatedNs = tickStartNs;
}

template <
        bool TrackCollisionDiagnostics = true,
        bool ReuseWheelPassInvariants = false,
        bool TrustedInputs = false,
        bool CompactReplacements = false,
        bool EightOrderedEllipsoids = false,
        bool WarpCoherentAcceleration = false,
        typename Scratch,
        typename Scripts = const race_scripts::NoRaceScripts,
        typename Earlier = NoEarlierFinishes,
        typename Over = NeverOver>
__device__ inline physics::Status StepAndRefine(
        const HipPackedSceneHeader *scene,
        const HipPackedStaticConfigurationHeader *configuration,
        HipCandidatePhysicsState &candidate,
        const HipControlTick &tick,
        Scratch &scratch,
        Refinement &output,
        HipCandidatePhysicsState &preSubstep,   // (for the car as a substep begins)
        std::uint64_t targetResolutionNs = 1u,
        std::uint64_t incumbentUpperNs =
                ~std::uint64_t{0},
        Scripts &scripts = race_scripts::NoRaceScripts{},
        const Earlier &earlier = Earlier{},
        const Over &over = Over{}) {
    const float dt =
            __int2float_rn(static_cast<std::int32_t>(
                    candidate.world.schemePeriodMs)) *
            0.001f;
    const bool raced = candidate.race.progress.raceCompleted;
    if constexpr (Scripts::Runs) {
        if (raced) {
            // A script did it before the physics.
            FinishAtTickStart(tick, incumbentUpperNs, output);
            return physics::Status::Success;
        }
    }
    if (scene->movers.count != 0u) {
        const collision::Status status = collision::MeetMovingTriggers(
                scene, configuration, candidate, scratch, scripts);
        if (status != collision::Status::Success) {
            return static_cast<physics::Status>(
                    static_cast<std::uint32_t>(
                            physics::Status::CollisionFailureBase) +
                    static_cast<std::uint32_t>(status));
        }
        if (!raced && candidate.race.progress.raceCompleted) {
            // The finish came to the car, right as the tick began.
            FinishAtTickStart(tick, incumbentUpperNs, output);
            return physics::Status::Success;
        }
    }
    if (candidate.body.dynamicActive) {
        candidate.body.temporary = candidate.body.current;
        const GmVec3 &linear = candidate.body.current.linearSpeed;
        const GmVec3 &angular = candidate.body.current.angularSpeed;
        const float linearLength = exact::Sqrt(
                (linear.y * linear.y + linear.x * linear.x) +
                linear.z * linear.z);
        const float angularLength = exact::Sqrt(
                (angular.x * angular.x + angular.y * angular.y) +
                angular.z * angular.z);
        const float scaled =
                exact::Divide(
                        (linearLength + angularLength) * dt,
                        candidate.body.parameters.maxStepDistance);
        std::uint32_t substeps =
                exact::TruncateToUint32Modulo(scaled) + 1u;
        if (substeps > 1000u) substeps = 1000u;

        float remaining = dt;
        double elapsed = 0.0;
        const std::uint64_t tickStartNs =
                TickStartNanoseconds(tick.timeMs);
        for (std::uint32_t index = 0u; index < substeps; ++index) {
            const float substepDt = index + 1u < substeps
                    ? exact::Divide(
                              dt, exact::FromUnsignedInteger(substeps))
                    : remaining;
            race::CopyWhole(static_cast<const HipCandidatePhysicsState &>(candidate), preSubstep);
            if constexpr (Scripts::Runs) scripts.Keep();
            const bool wasFinished =
                    preSubstep.race.progress.raceCompleted;
            const physics::Status status =
                    physics::CollisionSubstep<
                            TrackCollisionDiagnostics,
                            ReuseWheelPassInvariants,
                            TrustedInputs,
                            CompactReplacements,
                            EightOrderedEllipsoids,
                            WarpCoherentAcceleration,
                            HipHandlingSpecialization::Generic>(
                            scene, configuration, candidate,
                            substepDt, scratch, {}, scripts);
            if (status != physics::Status::Success) {
                return status;
            }
            if (!wasFinished &&
                candidate.race.progress.raceCompleted) {
                output.startNs =
                        static_cast<double>(tickStartNs) +
                        elapsed * 1000000000.0;
                output.lower = output.startNs;
                output.upper =
                        output.lower + static_cast<double>(substepDt) * 1000000000.0;
                if (!(output.lower >= static_cast<double>(incumbentUpperNs) ||
                      output.lower >= static_cast<double>(earlier.Bound()))) {
                    earlier.Finishes(static_cast<std::uint64_t>(ceil(output.upper)));
                }
                RefineSubstep<
                        TrackCollisionDiagnostics,
                        ReuseWheelPassInvariants,
                        TrustedInputs,
                        CompactReplacements,
                        EightOrderedEllipsoids,
                        WarpCoherentAcceleration>(
                        // (the car goes no further: its place is free, and a
                        // third state would be 4 KB more of every stack)
                        scene, configuration, preSubstep, candidate,
                        scratch, output, targetResolutionNs,
                        incumbentUpperNs, scripts, earlier, over);
                if constexpr (Scripts::Runs) scripts.candidate = &candidate;
                return status;
            }
            elapsed += static_cast<double>(substepDt);
            remaining -= substepDt;
        }
        candidate.body.write = candidate.body.temporary;
    }
    if (candidate.vehicle.mobil.physicsUpdatesEnabled) {
        vehicle::AfterContacts(candidate, configuration);
    }
    return physics::Status::Success;
}

}  // namespace forevervalidator::simulation::hip::finish

#endif
