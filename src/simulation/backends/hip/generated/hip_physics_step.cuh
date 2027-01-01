// Generated from src/simulation/backends/cuda/cuda_physics_step.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
#ifndef FOREVERVALIDATOR_HIP_PHYSICS_STEP_CUH
#define FOREVERVALIDATOR_HIP_PHYSICS_STEP_CUH

#include "simulation/backends/hip/generated/hip_collision_response.cuh"
#include "simulation/backends/hip/generated/hip_dynamics.cuh"
#include "simulation/backends/hip/generated/hip_environment.cuh"
#include "simulation/backends/hip/generated/hip_vehicle_after_contacts.cuh"
#include "simulation/backends/hip/generated/hip_vehicle_forces.cuh"

namespace forevervalidator::simulation::hip::physics {

enum class Status : std::uint32_t {
    Success,
    UnsupportedVehicleForce,
    UnsupportedForceBase = 100u,
    CollisionFailureBase = 200u,
};

// Told at each contact check: each substep, once PreCollision has moved the
// body to where its contacts are then looked for (the CPU's
// CHmsDyna::ContactCheckObserver).
struct NoContactCheckObserver {
    __device__ void operator()(const HipCandidatePhysicsState &) const {}
};

template <
        bool ReuseWheelPassInvariants = false,
        HipHandlingSpecialization Handling =
                HipHandlingSpecialization::Generic,
        bool Seen = true>
__device__ inline vehicle::ForceStatus ForcePass(
        HipCandidatePhysicsState &candidate,
        const HipPackedStaticConfigurationHeader *configuration,
        float dt,
        bool newTick = true,
        HipCarKept *kept = nullptr) {
    environment::BeginForcePass<Seen>(
            candidate.body, configuration, candidate.raceClips.gravity);
    if (!candidate.vehicle.mobil.physicsUpdatesEnabled) {
        return vehicle::ForceStatus::Success;
    }
    return vehicle::ComputeForcesModel6<
            ReuseWheelPassInvariants,
            Handling,
            Seen>(
            candidate, configuration, dt, newTick, kept);
}

// The candidate's HipCollisionSearchScratch::carKept.
template <typename Scratch>
__device__ __forceinline__ auto KeptOf(Scratch &scratch, int)
        -> decltype(&scratch.carKept) {
    return &scratch.carKept;
}

template <typename Scratch>
__device__ __forceinline__ HipCarKept *KeptOf(Scratch &, long) {
    return nullptr;
}

template <
        bool TrackCollisionDiagnostics = true,
        bool ReuseWheelPassInvariants = false,
        bool TrustedInputs = false,
        bool CompactReplacements = false,
        bool EightOrderedEllipsoids = false,
        bool WarpCoherentAcceleration = false,
        HipHandlingSpecialization Handling =
                HipHandlingSpecialization::Generic,
        bool Seen = true,
        bool CountsContacts = Seen,
        typename Scratch = collision::HipCollisionScratch,
        typename ContactCheckObserver = NoContactCheckObserver,
        typename Scripts = const race_scripts::NoRaceScripts>
__device__ inline Status CollisionSubstep(
        const HipPackedSceneHeader *scene,
        const HipPackedStaticConfigurationHeader *configuration,
        HipCandidatePhysicsState &candidate,
        float dt,
        Scratch &scratch,
        const ContactCheckObserver &observer = {},
        Scripts &scripts = race_scripts::NoRaceScripts{},
        bool newTick = true) {
    const vehicle::ForceStatus forceStatus =
            ForcePass<
                    ReuseWheelPassInvariants,
                    Handling,
                    Seen>(
                    candidate, configuration, dt, newTick,
                    KeptOf(scratch, 0));
    if (forceStatus != vehicle::ForceStatus::Success) {
        return static_cast<Status>(
                static_cast<std::uint32_t>(
                        Status::UnsupportedForceBase) +
                static_cast<std::uint32_t>(forceStatus));
    }
    dynamics::PreCollision<CompactReplacements>(
            candidate.body, scratch, dt);
    observer(candidate);
    collision::Status collisionStatus =
            collision::Detect<
                    TrackCollisionDiagnostics,
                    TrustedInputs,
                    EightOrderedEllipsoids,
                    WarpCoherentAcceleration>(
                    scene, configuration, candidate, scratch, scripts);
    if (collisionStatus == collision::Status::Success) {
        collisionStatus =
                collision::Respond<
                        TrackCollisionDiagnostics,
                        TrustedInputs,
                        CompactReplacements,
                        Seen,
                        CountsContacts>(
                        scene, configuration, candidate, scratch, scripts);
    }
    if (collisionStatus != collision::Status::Success) {
        return static_cast<Status>(
                static_cast<std::uint32_t>(
                        Status::CollisionFailureBase) +
                static_cast<std::uint32_t>(collisionStatus));
    }
    dynamics::PostCollision<CompactReplacements>(
            candidate.body, scratch);
    return Status::Success;
}

// CountsStunts: the stunts follow each tick. Without output snapshots they get
// what they read of them, and no more.
template <
        bool TrackCollisionDiagnostics = true,
        bool ReuseWheelPassInvariants = false,
        bool TrustedInputs = false,
        bool CompactReplacements = false,
        bool EightOrderedEllipsoids = false,
        bool WarpCoherentAcceleration = false,
        bool WriteOutputSnapshots = true,
        HipHandlingSpecialization Handling =
                HipHandlingSpecialization::Generic,
        bool CountsStunts = false,
        typename Scratch = collision::HipCollisionScratch,
        typename ContactCheckObserver = NoContactCheckObserver,
        typename Scripts = const race_scripts::NoRaceScripts>
__device__ inline Status Step(
        const HipPackedSceneHeader *scene,
        const HipPackedStaticConfigurationHeader *configuration,
        HipCandidatePhysicsState &candidate,
        Scratch &scratch,
        const ContactCheckObserver &observer = {},
        Scripts &scripts = race_scripts::NoRaceScripts{},
        bool keepsTickStart = true) {
    // keepsTickStart: whether somebody reads body.temporary, the state that the
    // tick began with.
    constexpr bool Seen = !FOREVERVALIDATOR_GPU_SEARCH_UNSEEN ||
            WriteOutputSnapshots || Scripts::Runs;
    const float dt =
            __int2float_rn(static_cast<std::int32_t>(
                    candidate.world.schemePeriodMs)) *
            0.001f;
    if (scene->movers.count != 0u) {
        const collision::Status status = collision::MeetMovingTriggers(
                scene, configuration, candidate, scratch, scripts);
        if (status != collision::Status::Success) {
            return static_cast<Status>(
                    static_cast<std::uint32_t>(
                            Status::CollisionFailureBase) +
                    static_cast<std::uint32_t>(status));
        }
    }
    // StadiumCar is registered in the dynamic collision group, so the
    // authoritative zone excludes it from the initial ungrouped force pass.
    if (candidate.body.dynamicActive) {
        if constexpr (Seen) {
            candidate.body.temporary = candidate.body.current;
        } else if (CountsStunts || keepsTickStart ||
                   configuration->raceClips.setupCount != 0u) {
            CopyMotion(candidate.body.current, candidate.body.temporary);
        }
        const GmVec3 &linear =
                candidate.body.current.linearSpeed;
        const GmVec3 &angular =
                candidate.body.current.angularSpeed;
        const float linearLength = exact::Sqrt(
                (linear.y * linear.y + linear.x * linear.x) +
                linear.z * linear.z);
        const float angularLength = exact::Sqrt(
                (angular.x * angular.x +
                 angular.y * angular.y) +
                angular.z * angular.z);
        const float scaled =
                exact::Divide(
                        (linearLength + angularLength) * dt,
                        candidate.body.parameters.maxStepDistance);
        std::uint32_t substeps =
                exact::TruncateToUint32Modulo(scaled) + 1u;
        if (substeps > 1000u) substeps = 1000u;
        float remaining = dt;
        if (substeps > 1u) {
            const float split = exact::Divide(
                    dt, exact::FromUnsignedInteger(substeps));
            for (std::uint32_t count = substeps - 1u;
                 count != 0u; --count) {
                const Status status =
                        CollisionSubstep<
                                TrackCollisionDiagnostics,
                                ReuseWheelPassInvariants,
                                TrustedInputs,
                                CompactReplacements,
                                EightOrderedEllipsoids,
                                WarpCoherentAcceleration,
                                Handling,
                                Seen,
                                Seen || CountsStunts>(
                                scene, configuration, candidate,
                                split, scratch, observer, scripts,
                                count == substeps - 1u);
                if (status != Status::Success) return status;
                remaining -= split;
            }
        }
        const Status finalStatus =
                CollisionSubstep<
                        TrackCollisionDiagnostics,
                        ReuseWheelPassInvariants,
                        TrustedInputs,
                        CompactReplacements,
                        EightOrderedEllipsoids,
                        WarpCoherentAcceleration,
                        Handling,
                        Seen,
                        Seen || CountsStunts>(
                        scene, configuration, candidate,
                        remaining, scratch, observer, scripts,
                        substeps == 1u);
        if (finalStatus != Status::Success) {
            return finalStatus;
        }
        if constexpr (Seen) {
            candidate.body.write = candidate.body.temporary;
        } else {
            // (magnets, a change of the car and the stunts read it)
            if (CountsStunts ||
                configuration->raceClips.setupCount != 0u) {
                CopyPlace(candidate.body.temporary, candidate.body.write);
            }
        }
    }
    if (candidate.vehicle.mobil.physicsUpdatesEnabled) {
        if constexpr (WriteOutputSnapshots) {
            vehicle::AfterContacts(candidate, configuration);
        } else if constexpr (CountsStunts && !Seen) {
            vehicle::AfterContactsForStunts(candidate);
        } else if constexpr (Scripts::Runs) {
            const std::uint32_t reads = scripts.packed->frameReads;
            if (CountsStunts ||
                (reads & ::forevervalidator::scripts::ReadsWholeFrame) != 0u) {
                vehicle::AfterContacts(candidate, configuration);
            } else {
                vehicle::AfterContactsForScripts<Seen>(
                        candidate, configuration, reads);
            }
        } else {
            vehicle::AfterContactsWithoutSnapshots<Seen>(
                    candidate, configuration);
        }
    }
    return Status::Success;
}

}  // namespace forevervalidator::simulation::hip::physics

#endif
