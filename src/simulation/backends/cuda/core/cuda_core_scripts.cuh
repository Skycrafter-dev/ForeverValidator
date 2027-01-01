// The scripts of a map with any, in the search core (FOREVERVALIDATOR_CORE_SCRIPTED): the present kernel's own code
// (cuda_race_scripts.cuh), called between the ticks. What scripts have in the middle of a tick (a checkpoint that the car takes)
// is left to the present kernel.
#pragma once
#include "simulation/backends/cuda/cuda_race_scripts.cuh"

namespace forevervalidator::simulation::cuda::core {

using ScriptRun = race_scripts::RaceScriptRun<CudaCandidatePhysicsState>;

// Whether a trigger asks a script: then the tick is not one for the core.
struct AsksScripts {
    static constexpr bool Runs = true;
    bool asked = false;
    __device__ __forceinline__ void PassWaypoint(::forevervalidator::scripts::ScriptWaypoint, std::uint32_t) { asked = true; }
};

// The words that a candidate's scripts begin with (race_scripts::OpenLaunch). start: at the branch, or where it begins.
__device__ __noinline__ static void StartScripts(const CudaRaceScriptLaunch &launch, const std::uint32_t *start, std::uint32_t slot) {
    std::uint32_t *const words = launch.words + static_cast<std::uint64_t>(slot) * launch.places.words;
    words[launch.places.installed] = 0u;
    if (start == nullptr) return;
    const std::uint32_t used = CudaRaceScriptPlaces::Memory + start[CudaRaceScriptPlaces::Memory + ::forevervalidator::scripts::ScriptMemory::HeapTop];
    for (std::uint32_t word = 0u; word < used; ++word) words[word] = start[word];
}

// The stack and the memory of the scripts of the car at hand. Of its own words each car has the next ones at another place of the
// card's memory; here the cars of a warp have theirs side by side, and it is one line for all of them.
struct ScriptsAtHand {
    static constexpr std::uint32_t StackWords = 1024u, MemoryWords = 1024u;
    std::uint32_t stack[StackWords];
    std::uint32_t words[CudaRaceScriptPlaces::Memory + MemoryWords];
    std::uint32_t *there = nullptr;   // the car's own words, if the memory is here

    __device__ __forceinline__ static void Copy(std::uint32_t *to, const std::uint32_t *from) {
        const std::uint32_t used = CudaRaceScriptPlaces::Memory + from[CudaRaceScriptPlaces::Memory + ::forevervalidator::scripts::ScriptMemory::HeapTop];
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
__device__ __noinline__ static void OpenScripts(ScriptsAtHand &hand, ScriptRun &run, CudaCandidatePhysicsState &state, const void *configuration, const void *scene, const CudaRaceScriptLaunch &launch, std::uint32_t slot) {
    run = race_scripts::Open(state, static_cast<const CudaPackedStaticConfigurationHeader *>(configuration), static_cast<const CudaPackedSceneHeader *>(scene), launch.places,
                             launch.words + static_cast<std::uint64_t>(slot) * launch.places.words);
    run.sized = run.packed->shapeCount != 0u;
    if (launch.places.stackWords <= ScriptsAtHand::StackWords) run.stack = hand.stack;
    hand.there = nullptr;
    if (launch.places.memoryWords <= ScriptsAtHand::MemoryWords) {
        hand.there = reinterpret_cast<std::uint32_t *>(run.state);
        ScriptsAtHand::Copy(hand.words, hand.there);
        run.state = reinterpret_cast<CudaRaceScriptState *>(hand.words);
        run.memory = hand.words + CudaRaceScriptPlaces::Memory;
    }
    if (run.installed[0] != 0u) {
        run.setup = run.installed[1];
        run.written = run.installed[2];
        run.materialsWritten = run.installed[3] != 0u;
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
// The car's numbers for the physics: what many cars have in common, as long as no script has changed any. (Where scripts change its size, always its own: they do it within a tick, too.)
__device__ __forceinline__ const CudaPackedStaticConfigurationHeader *Numbers(const ScriptRun &run) {
    return run.written == 0u && !run.materialsWritten && !run.sized ? run.first + run.setup : run.car;
}

// All that a tick does before its physics.
__device__ __noinline__ static void BeginTickWithScripts(ScriptRun &run, CudaCandidatePhysicsState &state, const CudaControlTick &tick, const ReplayScriptInputs &inputs, bool closely) {
    state.incrementalRespawnCount += race_scripts::BeforePhysics(run, tick, inputs);
    if (closely) state.body.temporary = state.body.current; else CopyMotion(state.body.current, state.body.temporary);
}

// ... and after it. previousPosition, previousVelocity: before the tick's scripts.
__device__ __noinline__ static void EndTickWithScripts(ScriptRun &run, CudaCandidatePhysicsState &state, const GmVec3 &previousPosition, const GmVec3 &previousVelocity, bool closely) {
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

}  // namespace forevervalidator::simulation::cuda::core
