// Generated from src/simulation/backends/cuda/cuda_race.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
#ifndef FOREVERVALIDATOR_HIP_RACE_CUH
#define FOREVERVALIDATOR_HIP_RACE_CUH

#include "engine/scripts/script_host.h"
#include "simulation/backends/hip/generated/hip_race_scripts_layout.h"
#include "simulation/backends/hip/generated/hip_scene_layout.h"
#include "simulation/backends/hip/generated/hip_state_layout.h"

namespace forevervalidator::simulation::hip::race {

using race_scripts::NoRaceScripts;

// CTrackManiaRace::IsOver
__device__ inline bool IsOver(const ReplayRaceProgress &progress) {
    return progress.raceCompleted || progress.raceGivenUp;
}

namespace detail {

__device__ inline void SetSpawn(
        HipRacePhysicsState &race,
        const GmIso4 &spawn,
        bool updateHistory) {
    if (updateHistory) {
        race.player.previousSpawnLocation = spawn;
    }
    race.player.currentSpawnLocation = spawn;
}

template <typename Candidate>
__device__ inline void ClearFreewheel(
        Candidate &candidate) {
    candidate.vehicle.controls.forcedLowSpeedFriction = false;
    ++candidate.race.progress.freewheelClearCount;
}

template <typename Candidate>
__device__ inline bool AcceptCheckpointSlot(
        Candidate &candidate,
        std::uint32_t checkpointIndex,
        std::uint32_t checkpointSlot,
        const GmIso4 &spawn,
        bool hasSpawn) {
    HipRacePhysicsState &race = candidate.race;
    if (race.progress.raceGivenUp ||
        checkpointIndex >= race.checkpointSlotsPassed.count ||
        checkpointSlot >= race.checkpointSlotsPassed.count ||
        race.checkpointSlotsPassed.Get(checkpointSlot)) {
        return false;
    }
    if (race.awaits == HipRacePhysicsState::Awaits::Event && --race.awaited == 0u) {
        race.awaits = HipRacePhysicsState::Awaits::Read;
        race.awaited = static_cast<std::uint16_t>(checkpointSlot);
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

template <typename Candidate, typename Scripts>
__device__ inline void Checkpoint(
        Candidate &candidate,
        const HipSceneActor &actor,
        Scripts &scripts) {
    HipRacePhysicsState &race = candidate.race;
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

template <typename Candidate, typename Scripts>
__device__ inline void Finish(
        Candidate &candidate,
        const HipSceneActor &actor,
        Scripts &scripts) {
    HipRacePhysicsState &race = candidate.race;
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

template <typename Scripts = const NoRaceScripts, typename Candidate>
__device__ inline void OnTriggerContact(
        Candidate &candidate,
        const HipSceneActor &actor,
        Scripts &scripts = NoRaceScripts{}) {
    if (!actor.hasCheckpoint ||
        actor.checkpointRole ==
                static_cast<std::uint32_t>(
                        BlockRaceRole::None)) {
        return;
    }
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

// The checkpoint or finish of the race with the number 'event' (from 1 on; 0: none), if this tick takes it.
__device__ __forceinline__ void AwaitEvent(HipRacePhysicsState &race, std::uint32_t event) {
    const std::uint32_t taken = race.progress.totalCheckpointEventCount;
    const bool near = event > taken && event - taken <= UINT16_MAX;
    race.awaits = near ? HipRacePhysicsState::Awaits::Event : HipRacePhysicsState::Awaits::Nothing;
    race.awaited = near ? static_cast<std::uint16_t>(event - taken) : std::uint16_t{0u};
}
__device__ __forceinline__ bool AwaitedSlotWas(const HipRacePhysicsState &race, std::uint32_t slot) {
    return race.awaits == HipRacePhysicsState::Awaits::Read && race.awaited == slot;
}

// How far a car was before a tick.
struct ProgressBefore {
    std::uint32_t lapCheckpoints = 0u;
    std::uint32_t events = 0u;
    std::uint32_t laps = 0u;
    std::uint32_t finishes = 0u;
};

// Words of a record, 16 bytes at a time where they lie so, and eight such loads under way together.
__device__ __forceinline__ void LoadWords(const std::uint32_t *from, std::uint32_t *to, std::uint32_t count) {
    std::uint32_t w = 0u;
    for (; w < count && (reinterpret_cast<std::uintptr_t>(from + w) & 15u) != 0u; ++w) to[w] = from[w];
#pragma unroll 1
    for (; w + 32u <= count; w += 32u) {
        uint4 four[8];
#pragma unroll
        for (std::uint32_t q = 0u; q < 8u; ++q) four[q] = *reinterpret_cast<const uint4 *>(from + w + 4u * q);
#pragma unroll
        for (std::uint32_t q = 0u; q < 8u; ++q) { to[w + 4u * q] = four[q].x; to[w + 4u * q + 1u] = four[q].y; to[w + 4u * q + 2u] = four[q].z; to[w + 4u * q + 3u] = four[q].w; }
    }
#pragma unroll 1
    for (; w + 4u <= count; w += 4u) {
        const uint4 four = *reinterpret_cast<const uint4 *>(from + w);
        to[w] = four.x; to[w + 1u] = four.y; to[w + 2u] = four.z; to[w + 3u] = four.w;
    }
#pragma unroll 1
    for (; w < count; ++w) to[w] = from[w];
}
// A large struct into its place, some words at a time. (As an assignment the compiler reads all of it into registers before it writes any: 4 KB
// of a car's state went to the stack on the way, and the driver keeps a stack of that size for each thread that the card can hold.)
template <typename T>
__device__ __forceinline__ void CopyWhole(const T &from, T &to) {
    static_assert(std::is_trivially_copyable_v<T> && sizeof(T) % 4u == 0u && alignof(T) >= 4u);
    constexpr std::uint32_t Words = sizeof(T) / 4u, Whole = Words / 8u * 8u;
    const auto *const source = reinterpret_cast<const std::uint32_t *>(&from);
    auto *const target = reinterpret_cast<std::uint32_t *>(&to);
#pragma unroll 1
    for (std::uint32_t w = 0u; w < Whole; w += 8u) {
        std::uint32_t some[8];
#pragma unroll
        for (std::uint32_t k = 0u; k < 8u; ++k) some[k] = source[w + k];
#pragma unroll
        for (std::uint32_t k = 0u; k < 8u; ++k) target[w + k] = some[k];
    }
#pragma unroll 1
    for (std::uint32_t w = Whole; w < Words; ++w) target[w] = source[w];
}

// The search core's own way with triggers: the car's race is only in its record, as the core loads it. The first trigger that
// the car touches brings it here, and it goes back when the record is saved.
class CoreTriggers {
public:
    __device__ __forceinline__ CoreTriggers() {}
    __device__ __forceinline__ void Reset(const std::uint32_t *stateWords, std::uint32_t awaited) {   // (where the car's race is read when it is wanted; AwaitEvent)
        words_ = stateWords; awaited_ = awaited; here_ = false; touched_ = false;
    }
    __device__ __forceinline__ void BeginTick() { touched_ = false; }
    __device__ __forceinline__ bool Touched() const { return touched_; }     // in this tick
    __device__ __forceinline__ bool Here() const { return here_; }
    __device__ __forceinline__ const HipRacePhysicsState &Race() const { return its_.car.race; }
    __device__ __forceinline__ const ProgressBefore &Before() const { return before_; }
    // Whether the tick took a checkpoint or a finish.
    __device__ __forceinline__ bool Took() const {
        return touched_ && (its_.car.race.progress.totalCheckpointEventCount != before_.events || its_.car.race.progress.finishCount != before_.finishes);
    }
    // Whether the contact ends the car's low speed friction.
    __device__ __noinline__ bool Touch(const HipSceneActor *actor, std::uint32_t tickTimeMs) {
        if (!here_) { Move(nullptr); here_ = true; }
        auto &car = its_.car;
        if (!touched_) {
            const ReplayRaceProgress &at = car.race.progress;
            before_ = {at.currentLapCheckpointCount, at.totalCheckpointEventCount, at.completedLapCount, at.finishCount};
            touched_ = true;
            AwaitEvent(car.race, awaited_);
        }
        car.world.tickTimeMs = tickTimeMs;
        car.vehicle.controls.forcedLowSpeedFriction = true;
        OnTriggerContact(car, *actor);
        return !car.vehicle.controls.forcedLowSpeedFriction;
    }
    __device__ __noinline__ void Save(std::uint32_t *stateWords) { words_ = stateWords; Move(stateWords); }

private:
    struct Car {   // (what OnTriggerContact reads and writes of a car)
        struct { std::uint32_t tickTimeMs; } world;
        struct { struct { bool forcedLowSpeedFriction; } controls; } vehicle;
        HipRacePhysicsState race;
    };
    union Its {
        Car car;
        __device__ __forceinline__ Its() {}
    };
    __device__ __forceinline__ void Move(std::uint32_t *to) {   // (null: from the words)
        static_assert(sizeof(HipRacePhysicsState) % 4u == 0u && offsetof(HipCandidatePhysicsState, race) % 4u == 0u);
        auto *const race = reinterpret_cast<std::uint32_t *>(&its_.car.race);
        constexpr std::uint32_t Words = sizeof(HipRacePhysicsState) / 4u, At = offsetof(HipCandidatePhysicsState, race) / 4u;
        if (to == nullptr) { LoadWords(words_ + At, race, Words); return; }
#pragma unroll(1)   // (rare, and long otherwise)
        for (std::uint32_t w = 0u; w < Words; ++w) to[At + w] = race[w];
    }
    const std::uint32_t *words_;
    std::uint32_t awaited_;
    bool here_, touched_;
    ProgressBefore before_;
    Its its_;
};

}  // namespace forevervalidator::simulation::hip::race

#endif
