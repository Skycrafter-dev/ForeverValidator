#ifndef TMNF_RACE_CLIP_PLAN_H
#define TMNF_RACE_CLIP_PLAN_H

#include <cstddef>
#include <cstdint>
#include <vector>

#include "engine/core/gm_types.h"
#include "engine/game/replay_vehicle_simulation_definition.h"
#include "engine/game/tmunlimiter_clips.h"
#include "engine/game/tmunlimiter_map.h"

// What the MediaTracker clips of a TMUnlimiter map do to a car, worked out
// before the race: every state its effects can bring the car into, and which
// clip leads from which state to which. An engine only follows three numbers
// per car (RaceClipProgress) and looks the rest up.

enum class ERaceGravity : std::uint8_t {
    Fixed,
    // "Magnets": always towards the car's floor.
    CarFloor,
    CarFloorBySpeed,
};

// A car as clips can change it. The first setup of a plan is the original car.
struct RaceCarSetup {
    ReplayVehicleTuningDefinition tuning{};
    float linearSpeedCap = 0.0f;
    ERaceGravity gravityMode = ERaceGravity::Fixed;
    GmVec3 gravity{0.0f, -10.0f, 0.0f};
};

inline constexpr std::uint8_t NoRaceClipBit = 0xffu;

// When a clip may start. Times are the race's, in milliseconds.
struct RaceClipCondition {
    EMediaClipCondition condition = EMediaClipCondition::None;
    float speed = 0.0f;           // km/h, forwards
    std::uint32_t timeMs = 0u;    // TimeBelow: before it, TimeAbove: from it on
    std::uint8_t startedBit = NoRaceClipBit;  // of the clip it asks about
};

struct RaceClip {
    RaceClipCondition condition{};
    // The bit another clip's condition asks for, once this one has started.
    std::uint8_t startedBit = NoRaceClipBit;
    // Added to the car's speed, in the map's axes.
    GmVec3 addedSpeed{0.0f, 0.0f, 0.0f};
};

struct RaceClipProgress {
    static constexpr std::int32_t None = -1;

    std::uint32_t setup = 0u;
    std::int32_t lastClip = None;
    std::uint64_t started = 0u;
    // The entry of RaceClipPlan::startDelays for the next start, and the ticks
    // that start has waited for already.
    std::uint16_t crossing = 0u;
    std::uint16_t waited = 0u;

    bool operator==(const RaceClipProgress &other) const {
        return setup == other.setup && lastClip == other.lastClip &&
               started == other.started && crossing == other.crossing &&
               waited == other.waited;
    }
    bool operator!=(const RaceClipProgress &other) const {
        return !(*this == other);
    }
};

struct RaceClipPlan {
    std::vector<RaceCarSetup> setups;
    std::vector<RaceClip> clips;
    // Setup after a clip: nextSetup[setup * clips.size() + clip].
    std::vector<std::uint32_t> nextSetup;

    // The clip of every cell in the box around the triggers, None without one.
    GmVec3 cellSize{0.0f, 0.0f, 0.0f};
    GmInt3 firstCell{0, 0, 0};
    GmInt3 cellCount{0, 0, 0};
    std::vector<std::int32_t> clipAtCell;

    // The game looks at the triggers once per drawn frame, so a clip starts up
    // to a frame after the car could start it. One entry for each time a car
    // comes to where it can start a clip: the ticks until the frame. Later
    // ones, or all without entries, start at once, as at 100 fps and more.
    // Only a recording tells the frames it was driven with.
    std::vector<std::uint8_t> startDelays;

    bool Active() const { return !clips.empty(); }
    std::int32_t ClipAt(const GmVec3 &position) const;

    // The end of a race tick: starts the clip the car is in, if any. Returns
    // whether one started; the caller then installs the setup and adds the
    // clip's speed.
    bool Advance(const GmVec3 &position, float speedKmh, std::uint32_t raceTimeMs,
                 RaceClipProgress &progress) const;
};

// Whether a plan covers every effect of these clips.
bool RaceClipsAreSimulated(const TMUnlimiterClips &clips,
                           ETMUnlimiterVersion version);

// A plan without clips when nothing changes the car.
RaceClipPlan BuildRaceClipPlan(const TMUnlimiterClips &clips,
                               ETMUnlimiterVersion version,
                               const GmVec3 &cellSize,
                               const VehicleSimulationDefinition &vehicle);

#endif
