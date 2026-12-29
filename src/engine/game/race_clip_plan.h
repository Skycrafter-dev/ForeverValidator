#ifndef TMNF_RACE_CLIP_PLAN_H
#define TMNF_RACE_CLIP_PLAN_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "engine/core/gm_types.h"
#include "engine/game/map_world.h"
#include "engine/game/replay_vehicle_simulation_definition.h"
#include "engine/game/race_car_setup.h"
#include "engine/game/race_clip_steps.h"
#include "engine/game/race_script_plan.h"
#include "engine/game/tmunlimiter_clips.h"
#include "engine/game/tmunlimiter_map.h"

// What the MediaTracker clips and the triggers of a TMUnlimiter map do to a
// car, worked out before the race: every state they can bring the car into, and
// which action leads from which state to which. An engine only follows a few
// numbers per car (RaceClipProgress) and looks the rest up.

// A car that triggers can put in place of the race's own.
struct RaceCarChoice {
    std::string name;
    VehicleSimulationDefinition vehicle;
};

struct RaceClipPlan {
    // First each car as it is made, in the order of RaceCarSetup::car.
    std::vector<RaceCarSetup> setups;
    // What each action does besides the setup. A clip's action has its number.
    std::vector<RaceCarSideEffects> sideEffects;
    // Setup after an action: nextSetup[setup * sideEffects.size() + action].
    std::vector<std::uint32_t> nextSetup;
    // As nextSetup: the setup from which an action has the car's body worked
    // out again, RaceCarUpdate::NoBody without. What a map changes behind that
    // in the same action only reaches the body with the car's next forces.
    std::vector<std::uint32_t> bodySetup;
    // What that action does to the car on the way there, for each entry of
    // nextSetup: other cars (a range of `carChanges`), free wheeling. Empty
    // when no action does any of it.
    std::vector<RaceCarChanges> carChangesOfAction;
    std::vector<std::uint8_t> carChanges;
    // Whether any setup has another scale than 1 or scripts give the car one.
    bool changesScale = false;
    bool hasMagnets = false;
    bool strongMagnetsOf13 = false;  // MagnetGravity
    // Versions 2.0.0 and 2.0.1: RaceCarUpdate::bodyAsOnGround whenever a car's
    // body is worked out again. Only a recording tells whether it was driven
    // with one of them.
    bool bodyAsOnGround = false;

    std::vector<RaceClip> clips;
    // Version 1.3: the scripts of the clips, empty when none has one.
    std::vector<RaceClipScriptRange> clipScripts;
    std::vector<std::uint8_t> scriptBytes;
    bool countsDistance = false;  // RaceClipProgress::distance

    // The clip of every cell in the box around the triggers, None without one.
    GmVec3 cellSize{0.0f, 0.0f, 0.0f};
    GmInt3 firstCell{0, 0, 0};
    GmInt3 cellCount{0, 0, 0};
    std::vector<std::int32_t> clipAtCell;

    // A ball around a trigger's box, somewhat larger than it.
    struct BoxReach {
        GmVec3 center{0.0f, 0.0f, 0.0f};
        float radiusSquared = 0.0f;
    };

    std::vector<RaceTriggerBox> boxes;
    std::vector<BoxReach> boxReaches;  // for each of them
    std::vector<std::uint32_t> boxGroups;
    std::vector<RaceTriggerGroup> groups;
    // The point of the car that has to be in a box: this far above its origin.
    float carPointHeight = 0.0f;
    // The same for each setup, when they are not all the same car.
    std::vector<float> carPointHeightOfSetup;

    // The game looks at all of this once per drawn frame, so a clip starts up
    // to a frame after the car could start it. One entry for each time
    // something is due for a car: the ticks until the frame. Later ones, or all
    // without entries, happen at once, as at 100 fps and more. Only a recording
    // tells the frames it was driven with.
    std::vector<std::uint8_t> startDelays;

    // Version 2.0: null without scripts. With them a frame runs the scripts
    // and then the triggers, see RaceScripts.
    std::shared_ptr<const RaceScriptPlan> scripts;
    // The random numbers that a recording's scripts got, as far as it tells
    // them (ScriptMemory::Draws).
    std::vector<std::uint16_t> scriptDraws;
    // The memory that the try before left to a recording's scripts: their
    // variables stay when the player starts the race again. Null when they
    // have the values from the map's loading.
    std::shared_ptr<const std::vector<std::uint32_t>> scriptStart;

    bool Active() const {
        return !clips.empty() || !boxes.empty() || scripts != nullptr;
    }
    // Clips start during the countdown too. Triggers wait for the start of the
    // race and act right before its first step.
    bool WaitsForStart() const {
        return !boxes.empty() || scripts != nullptr;
    }
    // Whether a car gets its own parameters back before the game's reset at a
    // respawn, which takes the gravity of the first tick from them.
    bool resetsBeforeRespawn = false;
    RaceClipTables Tables() const;
    std::int32_t ClipAt(const GmVec3 &position) const;
    // False if no trigger's box holds the point.
    bool IsNearBox(const GmVec3 &point) const;

    // The end of a race tick. Changes the car's body; the caller does what
    // else has to be done to the car.
    RaceCarUpdate Advance(const GmIso4 &car, float speedKmh,
                          std::uint32_t raceTimeMs,
                          RaceClipProgress &progress, RaceClipBody &body) const;
    void Reset(RaceClipProgress &progress) const;
};

// Whether a plan covers everything these clips or triggers do.
bool RaceClipsAreSimulated(const TMUnlimiterClips &clips,
                           ETMUnlimiterVersion version);

// Whether any of them runs a script of version 1.3.
bool RaceClipsHaveScripts(const TMUnlimiterClips &clips);
// Whether any of these uses the mouse, or a distance that depends on the
// frames the player's PC drew.
bool RaceClipScriptsDependOnPlayer(const TMUnlimiterClips &clips);

// Whether that takes more than RaceClipPlan::Tables: each frame by itself, or
// blocks that are switched (RaceClipPlan::scripts).
bool RaceClipsNeedEveryFrame(const TMUnlimiterClips &clips);

// Whether they can pull a car towards its own floor.
bool RaceClipsUseMagnets(const TMUnlimiterClips &clips,
                         ETMUnlimiterVersion version);

// Whether version 1.3.0.2 (EMapWorld::TMUnlimiter1302) does something else to
// the car in these clips of a map of version 1.3.
bool TMUnlimiter1302RunsClipsDifferently(const TMUnlimiterClips &clips);

// Whether version 2.0 (EMapWorld::TMUnlimiter20) does something else to the car
// in these clips of a map of an older version.
bool TMUnlimiter20RunsClipsDifferently(const TMUnlimiterClips &clips);

// Whether triggers of these clips ask for other tunings of a car.
bool RaceClipsChangeTuning(const TMUnlimiterClips &clips);

// The names of the cars that triggers of these clips ask for and may have.
std::vector<std::string> CarsOfRaceClips(const TMUnlimiterClips &clips);

// A number that differs between maps whose clips or triggers do; never 0.
std::uint64_t RaceClipsFingerprint(const TMUnlimiterClips &clips);

// An inactive plan when nothing changes the car. The cells are the map's. The
// race starts with `vehicle`; RaceCarSetup::car is 0 for it and else one more
// than the number in `otherCars`.
RaceClipPlan BuildRaceClipPlan(const TMUnlimiterClips &clips,
                               ETMUnlimiterVersion version, EMapWorld world,
                               const GmVec3 &cellSize,
                               const VehicleSimulationDefinition &vehicle,
                               const std::string &vehicleName = {},
                               const std::vector<RaceCarChoice> &otherCars = {});

#endif
