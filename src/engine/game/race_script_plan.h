#ifndef TMNF_RACE_SCRIPT_PLAN_H
#define TMNF_RACE_SCRIPT_PLAN_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "engine/game/race_car_setup.h"
#include "engine/game/replay_vehicle_simulation_definition.h"
#include "engine/game/race_clip_steps.h"
#include "engine/game/tmunlimiter_clips.h"
#include "engine/game/tmunlimiter_scripts.h"
#include "engine/scripts/script_facts.h"
#include "engine/scripts/script_image.h"

// The scripts of a TMUnlimiter 2.0 map as an engine runs them, or a program
// without any for a map whose triggers have to be followed frame by frame.
struct RaceScriptPlan {
    forevervalidator::scripts::ScriptImage image;
    forevervalidator::scripts::ScriptFacts facts;
    std::vector<RaceGroupScripts> groups;
    // For each of the map's blocks its number in the map's list, which counts
    // trigger boxes too, and the way back, RaceScriptContact::NoBlock for a
    // box.
    std::vector<std::uint32_t> numberOfPlacement;
    std::vector<std::uint32_t> placementOfNumber;
    // Blocks that stay in place can lose their collision.
    bool switchesStaticBlocks = false;
    // Scripts may look at something of the car that a search need not keep.
    bool looksClosely = false;
    std::uint32_t frameReads = 0u;  // forevervalidator::scripts::CarFrameReads

    bool Handles(forevervalidator::scripts::ScriptEvent event) const;
};

// Whether scripts can change the block at a placement: move it, or turn its
// collision off and on.
bool RaceScriptsChangeBlock(const RaceScriptPlan &plan,
                            std::uint32_t placement);

// `switches` are the changes that switch blocks, for each set in the order in
// which it makes them. `setups` are the race's and `materials` those of its cars; `runSet` changes a car as a parameter set does, or as
// the change to the car with a name does, counted on behind the sets. Null
// when the scripts use a number of the car that is not simulated.
std::shared_ptr<const RaceScriptPlan> BuildRaceScriptPlan(
        const TMUnlimiterClips &clips, const std::vector<RaceCarSetup> &setups,
        const std::vector<std::string> &carNames,
        const std::vector<std::vector<TMUnlimiterParameterChange>> &switches,
        const std::vector<const VehicleMaterialSetDefinition *> &materials,
        const std::function<RaceCarSideEffects(std::size_t set,
                                               RaceCarSetup &car)> &runSet);

#endif
