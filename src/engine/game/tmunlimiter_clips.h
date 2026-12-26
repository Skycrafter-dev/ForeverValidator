#ifndef TMNF_TMUNLIMITER_CLIPS_H
#define TMNF_TMUNLIMITER_CLIPS_H

#include <cstdint>
#include <string>
#include <vector>

#include "engine/core/gm_types.h"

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
};

struct TMUnlimiterClips {
    std::vector<MediaClipTrigger> triggers;
    std::vector<TMUnlimiterClip> clips;
    // Version 0.7 keeps the effects in a part of the trigger that the game's
    // editor also fills, so the map alone does not prove that they ran.
    bool storedInTriggers = false;
};

#endif
