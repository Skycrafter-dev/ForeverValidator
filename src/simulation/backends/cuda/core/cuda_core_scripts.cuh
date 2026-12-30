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

// The words that a candidate's scripts begin with (race_scripts::OpenLaunch).
__device__ __noinline__ void StartScripts(const CudaRaceScriptLaunch &launch, std::uint32_t slot) {
    if (launch.start == nullptr) return;
    std::uint32_t *const words = launch.words + static_cast<std::uint64_t>(slot) * launch.places.words;
    const std::uint32_t used = CudaRaceScriptPlaces::Memory + launch.start[CudaRaceScriptPlaces::Memory + ::forevervalidator::scripts::ScriptMemory::HeapTop];
    for (std::uint32_t word = 0u; word < used; ++word) words[word] = launch.start[word];
}

// A car's scripts for its turn, from the words as the car's record goes with them; and as they were then, if the turn's ticks do
// not count after all.
__device__ __noinline__ void OpenScripts(ScriptRun &run, CudaCandidatePhysicsState &state, const void *configuration, const void *scene, const CudaRaceScriptLaunch &launch, std::uint32_t slot) {
    run = race_scripts::OpenLaunch<true>(state, configuration, scene, launch, slot, false);
    run.Keep();
}
__device__ __noinline__ void TakeBackScripts(ScriptRun &run) {
    std::uint32_t *const to = reinterpret_cast<std::uint32_t *>(run.state);
    const std::uint32_t used = CudaRaceScriptPlaces::Memory + run.kept[CudaRaceScriptPlaces::Memory + ::forevervalidator::scripts::ScriptMemory::HeapTop];
    for (std::uint32_t word = 0u; word < used; ++word) to[word] = run.kept[word];
}

// All that a tick does before its physics.
__device__ __noinline__ void BeginTickWithScripts(ScriptRun &run, CudaCandidatePhysicsState &state, const CudaControlTick &tick, const ReplayScriptInputs &inputs) {
    state.incrementalRespawnCount += race_scripts::BeforePhysics(run, tick, inputs);
    state.body.temporary = state.body.current;
}

// ... and after it. previousPosition, previousVelocity: before the tick's scripts.
__device__ __noinline__ void EndTickWithScripts(ScriptRun &run, CudaCandidatePhysicsState &state, const GmVec3 &previousPosition, const GmVec3 &previousVelocity) {
    if (state.body.dynamicActive) state.body.write = state.body.temporary;
    state.body.temporary.position = previousPosition;
    state.body.temporary.linearSpeed = previousVelocity;
    state.incrementalRespawnCount += race_scripts::Stepped(run);
    if (!run.Failed()) race_scripts::FinishStep(run.first, state, state.world.tickTimeMs, run);
}

}  // namespace forevervalidator::simulation::cuda::core
