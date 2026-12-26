#ifndef TMNF_REPLAY_VEHICLE_SCRIPTS_H
#define TMNF_REPLAY_VEHICLE_SCRIPTS_H

#include <cstdint>
#include <memory>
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

    void Initialise(ReplayVehicleBody &body);
    // A drawn frame.
    void Frame(ReplayVehicleBody &body, const RaceScriptPlayer &player);
    void Event(forevervalidator::scripts::ScriptEvent event,
               ReplayVehicleBody &body, const RaceScriptPlayer &player);

    void Input(const RaceScriptInput &input, ReplayVehicleBody &body,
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
    void Respawn();
    std::uint32_t RespawnCount() const { return respawnCount_; }
    bool Stopped() const { return stopped_; }

    // What scripts wrote over numbers of the car's tuning, null when they
    // wrote nothing; the same pointer as long as the numbers are the same.
    const ReplayVehicleTuningDefinition *Tuning(std::uint32_t setup);
    // Null without one that a script set.
    const GmVec3 *Gravity() const;

    void Capture(RuntimeClone &clone) const;
    void Restore(const RuntimeClone &clone);

private:
    template <class Action>
    void Run(ReplayVehicleBody &body, Action action);
    const std::uint32_t *Host(std::uint32_t offset) const;

    const RaceClipPlan &plan_;
    ReplayVehicleSimulation &vehicle_;
    forevervalidator::scripts::ScriptProgram program_;
    RaceClipTables tables_;
    std::vector<std::uint32_t> memory_;
    std::vector<std::uint32_t> stack_;
    std::uint32_t respawnCount_ = 0u;
    bool stopped_ = false;
    bool runs_ = false;

    ReplayVehicleTuningDefinition tuning_{};
    std::vector<std::uint32_t> tuningOf_;  // the setup and what scripts wrote
    mutable GmVec3 gravity_{};
};

#endif
