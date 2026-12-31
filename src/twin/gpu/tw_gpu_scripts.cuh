// Twin GPU engine: a map with TMUnlimiter 2.0 scripts (fv/twin_script_car.cuh), as the session's lanes call it. The module
// tw_gpu_k_scripts.cu; no kernel for another kind of map calls any of this.
#ifndef TW_GPU_SCRIPTS_CUH
#define TW_GPU_SCRIPTS_CUH

#include "forces_io.h"
#include "response.h"
#include "tw_gpu.h"
#include "tw_gpu_session.h"
#include "tw_race.h"
#include "tw_state.h"

// 1: a lane keeps its car and its scripts' memory in the thread's own memory, which the cards interleave: one line holds a word of
// every lane of a warp, where each lane's own place in the card's memory (0) is a line for each of them.
#ifndef TW_GPU_SCRIPTS_AT_HAND
#if defined(__HIPCC__)
#define TW_GPU_SCRIPTS_AT_HAND 0   // (scratch sizes: tw_gpu_session.cu ScratchSizeSafe)
#else
#define TW_GPU_SCRIPTS_AT_HAND 1
#endif
#endif

namespace tw::gpu::dev {

struct DevPacks;

constexpr std::size_t kScriptLaneRoom = 20u * 1024u;

// What a lane's car has that TwinState has not, for the judge, after a tick.
struct ScriptedCar {
    const void *rotation;                // of the body: GmMat3
    const void *wheelRest[4];            // the wheels' poses at rest: GmIso4
    const model::TwinState *afterStep;   // the tick's last step, before the scripts saw it
    float scale[3];
    std::uint32_t car;                   // CSceneVehicleCar's kind
    std::uint32_t respawnsAfterStep;
    bool givenUp;
    bool failed;                         // a script did what cannot be worked out here
};

// A candidate takes the lane, at the start of the session's timeline; s: its state.
__device__ void BeginScripts(const ScriptRun &run, std::uint32_t lane, const DevPacks &packs, model::TwinState &s);
// TwinStages::TickBegin. tick: of the session's timeline; inputs: ScriptRun::inputsAt's of the tick.
__device__ void BeginScriptTick(const ScriptRun &run, std::uint32_t lane, std::uint32_t tick, std::uint32_t control, std::uint32_t inputs,
                                model::TwinState &s, model::CarTickIn &in, race::TwRaceEvents &ev, std::uint32_t *lost);
// One substep. False: the car touches the finish in it, and nothing of its response is done (askFinish: only then).
__device__ bool ScriptSubstep(const ScriptRun &run, std::uint32_t lane, model::TwinState &s, model::CarTickIn &in, float h, bool askFinish,
                              model::RespTick &tick, race::TwRaceEvents &ev, GpuContacts &contacts, std::uint32_t *lost);
// Whether the car touches the finish within h of the substep's start `s`; no script hears of it.
__device__ bool TouchesFinish(const ScriptRun &run, std::uint32_t lane, model::TwinState &s, const model::CarTickIn &in, float h,
                              GpuContacts &contacts, std::uint32_t *lost);
// TwinStages::TickEnd. finishedInStep: a substep of the tick completed the race.
__device__ void EndScriptTick(const ScriptRun &run, std::uint32_t lane, model::TwinState &s, const model::RespTick &tick, race::TwRaceEvents &ev,
                              bool finishedInStep);
// A lane between two launches of a batch (LaneRows::slice): its car to the card's memory, and from there.
__device__ void SaveScripts(const ScriptRun &run, std::uint32_t lane);
__device__ void LoadScripts(const ScriptRun &run, std::uint32_t lane, const DevPacks &packs);
__device__ ScriptedCar CarOfScripts(const ScriptRun &run, std::uint32_t lane);

}  // namespace tw::gpu::dev

#endif
