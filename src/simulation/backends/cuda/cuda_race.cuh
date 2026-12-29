#ifndef FOREVERVALIDATOR_CUDA_RACE_CUH
#define FOREVERVALIDATOR_CUDA_RACE_CUH

#include "engine/scripts/script_host.h"
#include "simulation/backends/cuda/cuda_race_scripts_layout.h"
#include "simulation/backends/cuda/cuda_scene_layout.h"
#include "simulation/backends/cuda/cuda_state_layout.h"

namespace forevervalidator::simulation::cuda::race {

using race_scripts::NoRaceScripts;

// CTrackManiaRace::IsOver
__device__ inline bool IsOver(const ReplayRaceProgress &progress) {
    return progress.raceCompleted || progress.raceGivenUp;
}

namespace detail {

__device__ inline void SetSpawn(
        CudaRacePhysicsState &race,
        const GmIso4 &spawn,
        bool updateHistory) {
    if (updateHistory) {
        race.player.previousSpawnLocation = spawn;
    }
    race.player.currentSpawnLocation = spawn;
}

__device__ inline void ClearFreewheel(
        CudaCandidatePhysicsState &candidate) {
    candidate.vehicle.controls.forcedLowSpeedFriction = false;
    ++candidate.race.progress.freewheelClearCount;
}

__device__ inline bool AcceptCheckpointSlot(
        CudaCandidatePhysicsState &candidate,
        std::uint32_t checkpointIndex,
        std::uint32_t checkpointSlot,
        const GmIso4 &spawn,
        bool hasSpawn) {
    CudaRacePhysicsState &race = candidate.race;
    if (race.progress.raceGivenUp ||
        checkpointIndex >= race.checkpointSlotsPassed.count ||
        checkpointSlot >= race.checkpointSlotsPassed.count ||
        race.checkpointSlotsPassed.Get(checkpointSlot)) {
        return false;
    }
    race.checkpointSlotsPassed.Set(checkpointSlot);
    if (checkpointIndex !=
        race.progress.requiredCheckpointCount) {
        ++race.progress.currentLapCheckpointCount;
        ++race.progress.checkpointCount;
    }
    ++race.progress.totalCheckpointEventCount;
    if (hasSpawn) {
        if (!race.currentSpawnLocationInitialized) {
            race.player.previousSpawnLocation = spawn;
            race.currentSpawnLocationInitialized = true;
        }
        race.lastAcceptedSpawnLocation.present = true;
        race.lastAcceptedSpawnLocation.value = spawn;
        race.playerSpawnLocation.present = true;
        race.playerSpawnLocation.value = spawn;
        SetSpawn(race, spawn, false);
    } else {
        SetSpawn(
                race, race.player.previousSpawnLocation, false);
        if (race.currentSpawnLocationInitialized) {
            race.playerSpawnLocation.present = true;
            race.playerSpawnLocation.value =
                    race.player.previousSpawnLocation;
        }
    }
    ClearFreewheel(candidate);
    return true;
}

template <typename Scripts>
__device__ inline void Checkpoint(
        CudaCandidatePhysicsState &candidate,
        const CudaSceneActor &actor,
        Scripts &scripts) {
    CudaRacePhysicsState &race = candidate.race;
    race.progress.lastBlockRole = actor.checkpointRole;
    race.progress.lastContactBlockId = actor.raceBlockId;
    if (actor.respawnUsesCurrentTransform) {
        ClearFreewheel(candidate);
    }
    if (actor.checkpointSlot == UINT32_MAX) return;
    GmIso4 spawn{};
    bool hasSpawn = false;
    if (actor.respawnUsesCurrentTransform) {
        spawn = race.player.currentSpawnLocation;
        hasSpawn = true;
    } else if (actor.hasCheckpointSpawn) {
        spawn = actor.checkpointSpawn;
        hasSpawn = true;
    }
    if (AcceptCheckpointSlot(
                candidate,
                race.progress.currentLapCheckpointCount,
                actor.checkpointSlot, spawn, hasSpawn)) {
        race.progress.lastAcceptedBlockId =
                race.progress.lastContactBlockId;
        if constexpr (Scripts::Runs) {
            scripts.PassWaypoint(
                    ::forevervalidator::scripts::ScriptWaypoint::CheckPoint,
                    actor.raceBlockId);
        }
    }
}

template <typename Scripts>
__device__ inline void Finish(
        CudaCandidatePhysicsState &candidate,
        const CudaSceneActor &actor,
        Scripts &scripts) {
    CudaRacePhysicsState &race = candidate.race;
    ReplayRaceProgress &progress = race.progress;
    progress.lastBlockRole = actor.checkpointRole;
    if (IsOver(progress) ||
        progress.currentLapCheckpointCount <
                progress.requiredCheckpointCount) {
        return;
    }
    if (race.replayPlayMode ==
        static_cast<std::uint32_t>(
                EChallengePlayMode::Shortcut)) {
        if constexpr (Scripts::Runs) {
            scripts.PassWaypoint(
                    ::forevervalidator::scripts::ScriptWaypoint::Finish,
                    actor.raceBlockId);
        }
        ++progress.finishCount;
        progress.completedLapCount = 1u;
        progress.raceCompleted = true;
        return;
    }
    const std::uint32_t finishSlot =
            progress.requiredCheckpointCount;
    const GmIso4 unusedSpawn{};
    if (!AcceptCheckpointSlot(
                candidate, finishSlot, finishSlot,
                unusedSpawn, false)) {
        return;
    }
    if constexpr (Scripts::Runs) {
        const bool last = progress.requiredLapCount != 0u &&
                progress.completedLapCount + 1u >= progress.requiredLapCount;
        scripts.PassWaypoint(
                last ? ::forevervalidator::scripts::ScriptWaypoint::Finish
                     : ::forevervalidator::scripts::ScriptWaypoint::Lap,
                actor.raceBlockId);
    }
    ++progress.finishCount;
    ++progress.completedLapCount;
    if (progress.requiredLapCount != 0u &&
        progress.completedLapCount >=
                progress.requiredLapCount) {
        progress.raceCompleted = true;
        return;
    }
    race.checkpointSlotsPassed.Clear();
    progress.currentLapCheckpointCount = 0u;
}

}  // namespace detail

template <typename Scripts = const NoRaceScripts>
__device__ inline void OnTriggerContact(
        CudaCandidatePhysicsState &candidate,
        const CudaSceneActor &actor,
        Scripts &scripts = NoRaceScripts{}) {
    if (!actor.hasCheckpoint ||
        actor.checkpointRole ==
                static_cast<std::uint32_t>(
                        BlockRaceRole::None)) {
        return;
    }
#if defined(FOREVERVALIDATOR_CUDA_CORE_KERNEL)
    // (the present kernel makes such a tick: core/cuda_search_core.cuh)
    candidate.race.player.eventPrepared = true;
    return;
#endif
    candidate.race.preparedEventTimeMs =
            candidate.world.tickTimeMs;
    candidate.race.player.eventPrepared = true;
    candidate.race.progress.lastPrepareTimeMs =
            candidate.world.tickTimeMs;
    ++candidate.race.progress.preparedEventCount;
    switch (static_cast<BlockRaceRole>(
            actor.checkpointRole)) {
    case BlockRaceRole::Checkpoint:
        detail::Checkpoint(candidate, actor, scripts);
        return;
    case BlockRaceRole::FinishLine:
    case BlockRaceRole::StartFinishLine:
        detail::Finish(candidate, actor, scripts);
        return;
    default:
        return;
    }
}

}  // namespace forevervalidator::simulation::cuda::race

#endif
