// Twin on the processor for a map of TMUnlimiter 2.0 with scripts (twin_script_car.cuh): a candidate whose car, collision shapes
// and blocks are its own.
#ifndef TW_FV_TWIN_SCRIPT_PHYSICS_H
#define TW_FV_TWIN_SCRIPT_PHYSICS_H

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "race_clip_cars.h"
#include "simulation/backends/cuda/cuda_state_layout.h"
#include "tw_isa.h"
#include "tw_state.h"
#include "tw_step.h"

namespace tw::gpu {
struct HostScripts;
struct ScriptInput;
}  // namespace tw::gpu
struct ReplayControlTick;
struct ReplayScriptInputs;
struct ReplaySimulationInstanceClone;
namespace forevervalidator::simulation {
struct CudaControlTick;
struct CudaHostScene;
struct CudaHostStaticConfiguration;
}  // namespace forevervalidator::simulation

namespace tw::fv {

struct TwinWorldPacks;

// What all cars on the map share: the exact engines' packs, in which the scripts' program is, and Twin's numbers beside them.
struct ScriptWorld;
// `packs`: with everything but its `scripts`.
std::shared_ptr<const ScriptWorld> CompileScriptWorld(const forevervalidator::simulation::CudaHostScene &scene,
                                                      const forevervalidator::simulation::CudaHostStaticConfiguration &config,
                                                      const TwinWorldPacks &packs, std::string *diag);

// Where candidates start.
struct ScriptStart {
    forevervalidator::simulation::CudaCandidatePhysicsState car;
    std::vector<std::uint32_t> words;   // PackCudaCandidateScripts
};
bool ImportScriptStart(const ReplaySimulationInstanceClone &clone, ScriptStart *out, std::string *diag);

// A search's input among those that a tick's scripts hear (`action`: a PhysicsSandboxInputAction).
void AddScriptInput(std::uint32_t action, bool active, std::int32_t analog, ReplayScriptInputs *inputs);

// The map's scripts and where candidates start, for the graphics cards; `timeline`: from there on, kept in `ticks`. All
// of it outlives *out.
void ShareScripts(const TwinWorldPacks &packs, const ScriptStart &start, const ReplayControlTick *timeline, std::size_t count,
                  std::vector<forevervalidator::simulation::CudaControlTick> *ticks, tw::gpu::HostScripts *out);
// What a tick's scripts hear, after those of the ticks before it (tw::gpu::ScriptRun::inputsAt and inputs).
void ShareScriptInputs(const ReplayScriptInputs &heard, std::vector<std::uint32_t> *at, std::vector<tw::gpu::ScriptInput> *inputs);

class ScriptPhysics {
public:
    // `packs` with its `scripts` outlives this.
    explicit ScriptPhysics(const TwinWorldPacks &packs);
    ~ScriptPhysics();

    bool Begin(const ScriptStart &start);
    // Everything the next ticks depend on, and back to it, or to that of another ScriptPhysics on the same map.
    struct Place;
    std::shared_ptr<const Place> Save() const;
    void Resume(const Place &place);
    // False: a script needs more than there is, or made a car that Twin has no numbers for.
    bool Step(const ReplayControlTick &tick);
    // One tick of up to 16 cars side by side, the same as Step of each. lanes: of the world's ISA variant (TickTable::newHostCars).
    // cars[l] may be null; works[l]: as Step returns it.
    static void StepTogether(const tw::isa::TickTable &table, void *lanes, ScriptPhysics *const *cars, const ReplayControlTick *const *ticks,
                             int count, bool *works);

    const tw::model::TwinState &State() const;
    // The car as its scripts see it, after the tick.
    const forevervalidator::simulation::CudaCandidatePhysicsState &Car() const;
    GmVec3 CarScale() const;
    std::uint32_t CarModel() const;
    const tw::step::Events &Events() const;             // of the tick
    // The tick between its physics and the scripts' frame after it.
    const tw::model::TwinState &AfterStep() const;
    std::uint32_t RespawnsBeforeStep() const;
    std::uint32_t RespawnsAfterStep() const;
    // The memory of the scripts, as ReplayVehicleScripts::RuntimeClone has it.
    std::vector<std::uint32_t> ScriptMemory() const;

    struct Impl;

private:
    void Take(const Place &place);
    std::unique_ptr<Impl> impl_;
};

}  // namespace tw::fv

#endif
