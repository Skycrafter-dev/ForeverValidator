#ifndef TMNF_TMUNLIMITER_CLIPS_H
#define TMNF_TMUNLIMITER_CLIPS_H

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "engine/core/gm_types.h"
#include "engine/game/replay_vehicle_tuning_definition.h"
#include "engine/game/tmunlimiter_map.h"
#include "engine/game/tmunlimiter_scripts.h"

// MediaTracker clips a race starts, and what TMUnlimiter lets them do to the
// car. The game itself only shows them.

enum class EMediaClipCondition : std::uint8_t {
    None = 0,
    TimeBelow = 1,
    TimeAbove = 2,
    AlreadyStarted = 3,
    SpeedBelow = 4,
    SpeedAbove = 5,
    NotYetStarted = 6,
};

struct MediaClipTrigger {
    std::vector<GmNat3> cells;
    EMediaClipCondition condition = EMediaClipCondition::None;
    float value = 0.0f;
};

// In the order of version 1.3's list. "Scale" multiplies the car's original
// value, "Set" replaces it.
enum class ETMUnlimiterEffect : std::uint8_t {
    SetAirGravity,  // the ground's keeps its size and takes the sign
    SetGravity,
    InvertGravity,
    SetMaximumSpeedForward,
    SetMaximumSpeedBackward,
    SetYellowBoost,
    SetRedBoost,
    AddAcceleration,
    ScaleAcceleration,
    SetYellowBoostDuration,
    SetRedBoostDuration,
    SetDriftDeceleration,
    SetAirDeceleration,
    ScaleSteering,
    SetSlopeAcceleration,
    SetBodyFriction,
    ScaleGrip,
    SetIdling,
    SetBraking,
    ScaleWaterBounce,
    ScaleAirStability,
    SetCarScale,
    SetEngineVolume,
    AddSpeedX,
    AddSpeedY,
    AddSpeedZ,
    SetGravityX,
    SetGravityY,
    SetGravityZ,
    ResetEverything,
    ResetGravity,
    ResetMaximumSpeeds,
    ResetMaximumSpeedForward,
    ResetMaximumSpeedBackward,
    ResetBoosts,
    ResetYellowBoost,
    ResetRedBoost,
    ResetAcceleration,
    ResetBoostDurations,
    ResetYellowBoostDuration,
    ResetRedBoostDuration,
    ResetDriftDeceleration,
    ResetAirDeceleration,
    ResetSteering,
    ResetSlopeAcceleration,
    ResetBodyFriction,
    ResetGrip,
    ResetIdling,
    ResetBraking,
    ResetWaterBounce,
    ResetAirStability,
    ResetEngineVolume,
    ResetCarScale,
    ResetGravityAxes,
    StartClip,
    StartAndShowClip,
    AddScript,
    RemoveScript,
    SetMoodTime,
    MoodTimeRuns,
    MoodTimeStops,
    SetMoodTimeSpeed,
    MagnetsOn,
    MagnetsOff,
    MagnetsFollowSpeed,
    ShowBlocks,
    HideBlocks,
    BlocksWithoutCollision,
    BlocksWithCollision,
    ScaleGravity,
    ScaleMaximumSpeedForward,
    ScaleMaximumSpeedBackward,
    ScaleYellowBoost,
    ScaleRedBoost,
    ScaleYellowBoostDuration,
    ScaleRedBoostDuration,
    ScaleDriftDeceleration,
    ScaleAirDeceleration,
    ScaleSlopeAcceleration,
    ScaleBodyFriction,
    ScaleIdling,
    ScaleBraking,
};

struct TMUnlimiterClipEffect {
    ETMUnlimiterEffect effect = ETMUnlimiterEffect::ResetEverything;
    float value = 0.0f;
    std::string blocks;  // the group of the four block effects
};

struct TMUnlimiterClip {
    std::uint32_t clip = 0u;  // index in the race's clips
    std::vector<TMUnlimiterClipEffect> effects;
    // Version 1.3: what the clip runs instead of effects, race_clip_script.h.
    std::vector<std::uint8_t> script{};
};

enum class ETMUnlimiterParameterOperation : std::uint8_t {
    None = 0,  // of a parameter that is an action, such as every reset
    Set = 1,
    Multiply = 2,  // the car's original value
};

// Version 2.0 changes the car by sets of parameters instead of effects.
struct TMUnlimiterParameterChange {
    std::uint16_t parameter = 0u;  // its number in the mod's list
    ETMUnlimiterParameterOperation operation =
            ETMUnlimiterParameterOperation::None;
    float value = 0.0f;
    std::uint32_t natural = 0u;  // instead of `value` for a whole number
    std::string text;
    // A curve, or a list with a number for each gear, in place of the car's own.
    ReplayTuningCurveDefinition curve{};
    std::vector<float> list{};
};

struct TMUnlimiterParameterSet {
    std::string name;
    std::vector<TMUnlimiterParameterChange> changes;
};

// A parameter that switches the picture or the collision of the blocks in the
// group that its text names.
struct TMUnlimiterBlockSwitch {
    bool collision = false;  // else the picture
    bool on = false;
};
inline std::optional<TMUnlimiterBlockSwitch> BlockSwitchOf(
        const TMUnlimiterParameterChange &change) {
    constexpr std::uint16_t First = 59u;
    if (change.operation != ETMUnlimiterParameterOperation::None ||
        change.parameter < First || change.parameter >= First + 4u) {
        return std::nullopt;
    }
    const std::uint32_t number = change.parameter - First;
    return TMUnlimiterBlockSwitch{number >= 2u, number % 2u == 0u};
}

// What happens while a car is in any trigger block of the group.
struct TMUnlimiterTriggerGroup {
    static constexpr std::uint32_t None = 0xffffffffu;

    EMediaClipCondition condition = EMediaClipCondition::None;
    float value = 0.0f;
    // Parameter sets.
    std::uint32_t enter = None;
    std::uint32_t inside = None;  // once per drawn frame
    std::uint32_t leave = None;

    std::string name;
    // Functions of the map's scripts in place of the above.
    std::uint32_t conditionScript = None;
    std::uint32_t enterScript = None;
    std::uint32_t insideScript = None;
    std::uint32_t leaveScript = None;

    bool RunsScripts() const {
        return conditionScript != None || enterScript != None ||
               insideScript != None || leaveScript != None;
    }
};

// An invisible box as large as one cell of the map.
struct TMUnlimiterTriggerBlock {
    std::uint32_t coordinate[3] = {};
    std::uint8_t direction = 0u;
    TMUnlimiterBlockChange change;
    std::vector<std::uint32_t> groups;
    std::uint32_t block = 0u;  // in TMUnlimiterMapScripts::blocks
};

struct TMUnlimiterClips {
    std::vector<MediaClipTrigger> triggers;
    std::vector<TMUnlimiterClip> clips;
    // Version 0.7 keeps the effects in a part of the trigger that the game's
    // editor also fills, so the map alone does not prove that they ran.
    bool storedInTriggers = false;

    // Version 2.0's triggers, which have nothing to do with the clips.
    std::vector<TMUnlimiterParameterSet> parameterSets;
    std::vector<TMUnlimiterTriggerGroup> triggerGroups;
    std::vector<TMUnlimiterTriggerBlock> triggerBlocks;
    // Null without scripts, or with ones that cannot run. Without a program
    // when only parameter sets need to know the map's blocks.
    std::shared_ptr<const TMUnlimiterMapScripts> scripts;
    // The names of the cars the triggers may turn the player's car into.
    std::vector<std::string> cars;

    // Whether anything here can change a car.
    bool Any() const {
        return !clips.empty() || !triggerBlocks.empty() || scripts != nullptr;
    }
};

#endif
