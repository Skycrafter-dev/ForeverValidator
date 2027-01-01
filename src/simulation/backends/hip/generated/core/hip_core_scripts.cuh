// Generated from src/simulation/backends/cuda/core/cuda_core_scripts.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// The scripts of a map with any, in the search core (FOREVERVALIDATOR_CORE_SCRIPTED): the present kernel's own code
// (hip_race_scripts.cuh), called between the ticks. What scripts have in the middle of a tick (a checkpoint that the car takes)
// is left to the present kernel.
#pragma once
#include "simulation/backends/hip/generated/hip_race_scripts.cuh"

namespace forevervalidator::simulation::hip::core {

using ScriptRun = race_scripts::RaceScriptRun<HipCandidatePhysicsState>;

// Whether a trigger asks a script: then the tick is not one for the core.
struct AsksScripts {
    static constexpr bool Runs = true;
    bool asked = false;
    __device__ __forceinline__ void PassWaypoint(::forevervalidator::scripts::ScriptWaypoint, std::uint32_t) { asked = true; }
};

// The words that a candidate's scripts begin with (race_scripts::OpenLaunch). start: at the branch, or where it begins.
__device__ __noinline__ static void StartScripts(const HipRaceScriptLaunch &launch, const std::uint32_t *start, std::uint32_t slot) {
    std::uint32_t *const words = launch.words + static_cast<std::uint64_t>(slot) * launch.places.words;
    words[launch.places.installed] = 0u;
    if (start == nullptr) return;
    const std::uint32_t used = HipRaceScriptPlaces::Memory + start[HipRaceScriptPlaces::Memory + ::forevervalidator::scripts::ScriptMemory::HeapTop];
    for (std::uint32_t word = 0u; word < used; ++word) words[word] = start[word];
}

// The stack and the memory of the scripts of the car at hand. Of its own words each car has the next ones at another place of the
// card's memory; here the cars of a warp have theirs side by side, and it is one line for all of them.
struct ScriptsAtHand {
    static constexpr std::uint32_t StackWords = 1024u, MemoryWords = 1024u;
    std::uint32_t stack[StackWords];
    std::uint32_t words[HipRaceScriptPlaces::Memory + MemoryWords];
    std::uint32_t *there = nullptr;   // the car's own words, if the memory is here

    __device__ __forceinline__ static void Copy(std::uint32_t *to, const std::uint32_t *from) {
        const std::uint32_t used = HipRaceScriptPlaces::Memory + from[HipRaceScriptPlaces::Memory + ::forevervalidator::scripts::ScriptMemory::HeapTop];
        // (as many loads as can be under way at once: one after the other each would be waited for)
        constexpr std::uint32_t Together = 16u;
        std::uint32_t word = 0u;
#pragma unroll 1
        for (; word + Together <= used; word += Together) {
            std::uint32_t some[Together];
#pragma unroll
            for (std::uint32_t k = 0u; k < Together; ++k) some[k] = from[word + k];
#pragma unroll
            for (std::uint32_t k = 0u; k < Together; ++k) to[word + k] = some[k];
        }
#pragma unroll 1
        for (; word < used; ++word) to[word] = from[word];
    }
};

// A car's scripts for its turn, from the words as the car's record goes with them; and as they were then, if the turn's ticks do
// not count after all.
__device__ __noinline__ static void OpenScripts(ScriptsAtHand &hand, ScriptRun &run, HipCandidatePhysicsState &state, const void *configuration, const void *scene, const HipRaceScriptLaunch &launch, std::uint32_t slot, HipSizedCar *sizes, std::uint32_t number) {
    run = race_scripts::Open(state, static_cast<const HipPackedStaticConfigurationHeader *>(configuration), static_cast<const HipPackedSceneHeader *>(scene), launch.places,
                             launch.words + static_cast<std::uint64_t>(slot) * launch.places.words);
    run.sizes = sizes;
    run.launch = number;
    if (launch.places.stackWords <= ScriptsAtHand::StackWords) run.stack = hand.stack;
    hand.there = nullptr;
    if (launch.places.memoryWords <= ScriptsAtHand::MemoryWords) {
        hand.there = reinterpret_cast<std::uint32_t *>(run.state);
        ScriptsAtHand::Copy(hand.words, hand.there);
        run.state = reinterpret_cast<HipRaceScriptState *>(hand.words);
        run.memory = hand.words + HipRaceScriptPlaces::Memory;
    }
    if (run.installed[0] != 0u) {
        run.setup = run.installed[1];
        run.written = run.installed[2];
        run.materialsWritten = run.installed[3] != 0u;
        if (sizes != nullptr) {
            const std::uint32_t *const scale = race_scripts::detail::HostWords(run, ::forevervalidator::scripts::host_memory::CarScale);
            const HipSizedCar *const one = race_scripts::detail::FindSized(run, run.setup, scale[0], scale[1], scale[2]);
            if (one != nullptr) run.shared = &one->numbers;
        }
    } else {
        race_scripts::Restore(run);
    }
    if (hand.there == nullptr) run.Keep();
}
__device__ __noinline__ static void TakeBackScripts(ScriptsAtHand &hand, ScriptRun &run) {
    if (hand.there == nullptr) ScriptsAtHand::Copy(reinterpret_cast<std::uint32_t *>(run.state), run.kept);
    run.installed[0] = 0u;
}
// The end of a turn.
__device__ __noinline__ static void SaveScripts(const ScriptsAtHand &hand) {
    if (hand.there != nullptr) ScriptsAtHand::Copy(hand.there, hand.words);
}
// The car's numbers for the physics: what many cars have in common, as long as no script has changed any, or only its size.
__device__ __forceinline__ const HipPackedStaticConfigurationHeader *Numbers(const ScriptRun &run) {
    if (run.written != 0u || run.materialsWritten) return run.car;
    return run.sizes == nullptr ? run.first + run.setup : run.shared != nullptr ? run.shared : run.car;
}

// The car with the size that its scripts gave it, for the launches after this one: where there is a place, and nobody else in this one does it. Its place, or Count.
__device__ __noinline__ static std::uint32_t KeepSized(const ScriptRun &run, std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    const std::uint32_t tag = race_scripts::detail::TagOfSize(run.setup, x, y, z);
    for (std::uint32_t index = 0u; index < HipSizedCar::Tries; ++index) {
        const std::uint32_t at = (tag + index) % HipSizedCar::Count;
        HipSizedCar &one = run.sizes[at];
        const std::uint32_t there = atomicCAS(&one.tag, 0u, tag);
        if (there == tag) return HipSizedCar::Count;
        if (there != 0u) continue;
        const HipPackedStaticConfigurationHeader *const from = run.first + run.setup;
        const std::uint32_t *const source = reinterpret_cast<const std::uint32_t *>(from);
        std::uint32_t *const target = reinterpret_cast<std::uint32_t *>(&one.numbers);
        for (std::uint32_t word = 0u; word < sizeof(one.numbers) / 4u; ++word) target[word] = source[word];
        race_scripts::detail::MoveSections(one.numbers, from);
        one.numbers.wheels = run.car->wheels;
        one.numbers.carScale = run.car->carScale;
        const HipVehicleCollisionShape *const shapes = tuning::Section<HipVehicleCollisionShape>(run.car, run.car->collisionShapes);
        for (std::uint32_t shape = 0u; shape < 8u && shape < run.car->collisionShapes.count; ++shape) one.shapes[shape] = shapes[shape];
        one.numbers.collisionShapes.offset = reinterpret_cast<std::uint64_t>(one.shapes) - reinterpret_cast<std::uint64_t>(&one.numbers);
        one.setup = run.setup;
        one.scale[0] = x; one.scale[1] = y; one.scale[2] = z;
        one.madeIn = run.launch;
        return at;
    }
    return HipSizedCar::Count;
}

// All that a tick does before its physics.
__device__ __noinline__ static void BeginTickWithScripts(ScriptRun &run, HipCandidatePhysicsState &state, const HipControlTick &tick, const ReplayScriptInputs &inputs, bool closely) {
    state.incrementalRespawnCount += race_scripts::BeforePhysics(run, tick, inputs);
    if (closely) state.body.temporary = state.body.current; else CopyMotion(state.body.current, state.body.temporary);
}

// ... and after it. previousPosition, previousVelocity: before the tick's scripts.
__device__ __noinline__ static void EndTickWithScripts(ScriptRun &run, HipCandidatePhysicsState &state, const GmVec3 &previousPosition, const GmVec3 &previousVelocity, bool closely) {
    if (state.body.dynamicActive) { if (closely) state.body.write = state.body.temporary; else CopyPlace(state.body.temporary, state.body.write); }
    state.body.temporary.position = previousPosition;
    state.body.temporary.linearSpeed = previousVelocity;
    state.incrementalRespawnCount += race_scripts::Stepped(run);
    if (!run.Failed()) race_scripts::FinishStep(run.first, state, state.world.tickTimeMs, run);
    run.installed[1] = run.setup;
    run.installed[2] = run.written;
    run.installed[3] = run.materialsWritten ? 1u : 0u;
    run.installed[0] = 1u;
}

}  // namespace forevervalidator::simulation::hip::core
