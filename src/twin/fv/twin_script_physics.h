// Twin on the processor for a map of TMUnlimiter 2.0 with scripts (twin_script_car.cuh): one candidate at a time, whose car,
// collision shapes and blocks are its own.
#ifndef TW_FV_TWIN_SCRIPT_PHYSICS_H
#define TW_FV_TWIN_SCRIPT_PHYSICS_H

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "race_clip_cars.h"
#include "simulation/backends/cuda/cuda_state_layout.h"
#include "tw_state.h"
#include "tw_step.h"

struct ReplayControlTick;
struct ReplayScriptInputs;
struct ReplaySimulationInstanceClone;
namespace forevervalidator::simulation {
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

class ScriptPhysics {
public:
    // `packs` with its `scripts` outlives this.
    explicit ScriptPhysics(const TwinWorldPacks &packs);
    ~ScriptPhysics();

    bool Begin(const ScriptStart &start);
    // False: a script needs more than there is, or made a car that Twin has no numbers for.
    bool Step(const ReplayControlTick &tick);

    const tw::model::TwinState &State() const;
    // The car as its scripts see it, after the tick.
    const forevervalidator::simulation::CudaCandidatePhysicsState &Car() const;
    float CarScale() const;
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
    std::unique_ptr<Impl> impl_;
};

}  // namespace tw::fv

#endif
