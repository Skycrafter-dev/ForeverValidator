#ifndef TMNF_REPLAY_VEHICLE_SCRIPTS_H
#define TMNF_REPLAY_VEHICLE_SCRIPTS_H

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "engine/game/race_clip_plan.h"
#include "engine/game/race_script_frame.h"

class ReplayVehicleBody;
class ReplayVehicleSimulation;

// Runs a map's scripts on the processor for one race.
class ReplayVehicleScripts {
public:
    struct RuntimeClone {
        // The used part of the race's ScriptMemory.
        std::vector<std::uint32_t> memory;
        std::uint32_t respawnCount = 0u;
        // A script did something that is not simulated; none run any more.
        bool stopped = false;
    };

    ReplayVehicleScripts(const RaceClipPlan &plan,
                         ReplayVehicleSimulation &vehicle);

    void Initialise(ReplayVehicleBody &body, std::uint32_t timeMs);
    // A drawn frame.
    void FrameBeforeStart(ReplayVehicleBody &body,
                          const RaceScriptPlayer &player);
    void Frame(ReplayVehicleBody &body, const RaceScriptPlayer &player);
    void Event(forevervalidator::scripts::ScriptEvent event,
               ReplayVehicleBody &body, const RaceScriptPlayer &player);

    // Whether a script took it from the game.
    bool Input(const RaceScriptInput &input, ReplayVehicleBody &body,
               const RaceScriptPlayer &player);

    // The car has passed a block, whose number is that in the map's list.
    void Waypoint(forevervalidator::scripts::ScriptEvent event,
                  std::uint32_t block, ReplayVehicleBody &body,
                  const RaceScriptPlayer &player);
    // Whether a script took the contact from the car.
    bool Contact(RaceScriptContact &contact, ReplayVehicleBody &body,
                 const RaceScriptPlayer &player);
    // A script is at work.
    bool Runs() const { return runs_; }
    const RaceScriptPlan &Plan() const { return *plan_.scripts; }

    // The car gets its own numbers and the race its gravity back.
    void Respawn(ReplayVehicleBody &body);
    // The game has made a step.
    void Stepped(ReplayVehicleBody &body);
    // scripts::host_memory::CarPlaces
    const std::uint32_t *CarPlaces() const {
        return Host(forevervalidator::scripts::host_memory::CarPlaces);
    }
    // Where the scripts have put the start, nothing if they have not.
    void KeepSpawn(const GmIso4 &location);
    std::optional<GmIso4> KeptSpawn() const;
    // The size that they gave the car, nothing if they gave none.
    void SetCarScale(const GmVec3 &scale);
    std::optional<GmVec3> CarScale() const;
    void ForgetCarScale() { SetCarScale({}); }
    std::uint32_t RespawnCount() const { return respawnCount_; }
    void RespawnedByScript() { ++ownRespawns_; }
    std::uint32_t TakeOwnRespawns() {
        return std::exchange(ownRespawns_, 0u);
    }
    bool Stopped() const { return stopped_; }

    // What scripts wrote over numbers of the car's tuning, null when they
    // wrote nothing; the same pointer as long as the numbers are the same.
    const ReplayVehicleTuningDefinition *Tuning(std::uint32_t setup);
    // Another one each time these numbers are not those of the last call.
    std::uint32_t TuningNumber() const { return tuningNumber_; }
    // What they wrote over the materials of the car, vehicle_material::Words
    // for each, null when they wrote nothing.
    const std::uint32_t *Materials() const;
    // Whether the car may lack some of these numbers: something could change
    // them since ReplayVehicleSimulation::InstallScriptTuning.
    bool NumbersMayWait() const { return numbersMayWait_; }
    void SetNumbersMayWait(bool mayWait) { numbersMayWait_ = mayWait; }

    void Capture(RuntimeClone &clone) const;
    void Restore(const RuntimeClone &clone);

    // Makes the block of this record collide and stand as the scripts say.
    void PlaceBlock(std::uint32_t record);

private:
    void TakeVariables(const std::vector<std::uint32_t> &memory);
    template <class Action>
    void Run(ReplayVehicleBody &body, Action action);
    const std::uint32_t *Host(std::uint32_t offset) const;
    std::uint32_t *HostToChange(std::uint32_t offset) {
        return const_cast<std::uint32_t *>(Host(offset));
    }
    std::uint32_t Word(std::uint32_t address) const;
    std::optional<ReplayTuningCurveDefinition> Curve(
            std::uint32_t object) const;
    void PlaceBlocks();

    const RaceClipPlan &plan_;
    ReplayVehicleSimulation &vehicle_;
    forevervalidator::scripts::ScriptProgram program_;
    RaceClipTables tables_;
    std::vector<std::uint32_t> memory_;
    std::vector<std::uint32_t> stack_;
    std::vector<std::uint32_t> changeable_;  // records of blocks
    std::uint32_t respawnCount_ = 0u;
    std::uint32_t ownRespawns_ = 0u;
    bool stopped_ = false;
    bool runs_ = false;
    // A block may be other than the map has it.
    bool blocksChanged_ = true;

    ReplayVehicleTuningDefinition tuning_{};
    std::vector<std::uint32_t> tuningOf_;  // the setup and what scripts wrote
    std::vector<std::uint32_t> nextTuningOf_;
    std::uint32_t tuningNumber_ = 0u;
    bool numbersMayWait_ = true;
};

#endif
