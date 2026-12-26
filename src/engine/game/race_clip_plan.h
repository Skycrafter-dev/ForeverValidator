#ifndef TMNF_RACE_CLIP_PLAN_H
#define TMNF_RACE_CLIP_PLAN_H

#include <cstddef>
#include <cstdint>
#include <vector>

#include "engine/core/gm_types.h"
#include "engine/game/replay_vehicle_simulation_definition.h"
#include "engine/game/race_car_setup.h"
#include "engine/game/tmunlimiter_clips.h"
#include "engine/game/tmunlimiter_map.h"

// What the MediaTracker clips and the triggers of a TMUnlimiter map do to a
// car, worked out before the race: every state they can bring the car into, and
// which action leads from which state to which. An engine only follows a few
// numbers per car (RaceClipProgress) and looks the rest up.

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
};

// Version 2.0: a box in the map with some of the groups.
struct RaceTriggerBox {
    GmIso4 location{};
    GmVec3 center{0.0f, 0.0f, 0.0f};  // from `location`
    GmVec3 halfSize{0.0f, 0.0f, 0.0f};
    // In RaceClipPlan::boxGroups.
    std::uint32_t firstGroup = 0u;
    std::uint32_t groupCount = 0u;
};

// What happens to a car in the boxes of a group. A group whose condition does
// not hold is as good as left.
struct RaceTriggerGroup {
    static constexpr std::uint32_t NoAction = 0xffffffffu;

    RaceClipCondition condition{};
    std::uint32_t enter = NoAction;
    std::uint32_t inside = NoAction;
    std::uint32_t leave = NoAction;
};

struct RaceClipProgress {
    static constexpr std::int32_t None = -1;

    std::uint32_t setup = 0u;
    std::int32_t lastClip = None;
    // One bit per clip another one asks about, or per group the car is in.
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

// What the caller has to do to a car after RaceClipPlan::Advance.
struct RaceCarUpdate {
    bool setup = false;  // install the setup with the new number
    bool body = false;   // work the car's body out again from its tuning
};

struct RaceClipPlan {
    std::vector<RaceCarSetup> setups;
    // What each action does besides the setup. A clip's action has its number.
    std::vector<RaceCarSideEffects> sideEffects;
    // Setup after an action: nextSetup[setup * sideEffects.size() + action].
    std::vector<std::uint32_t> nextSetup;

    std::vector<RaceClip> clips;

    // The clip of every cell in the box around the triggers, None without one.
    GmVec3 cellSize{0.0f, 0.0f, 0.0f};
    GmInt3 firstCell{0, 0, 0};
    GmInt3 cellCount{0, 0, 0};
    std::vector<std::int32_t> clipAtCell;

    std::vector<RaceTriggerBox> boxes;
    std::vector<std::uint32_t> boxGroups;
    std::vector<RaceTriggerGroup> groups;
    // The point of the car that has to be in a box: this far above its origin.
    float carPointHeight = 0.0f;

    // The game looks at all of this once per drawn frame, so a clip starts up
    // to a frame after the car could start it. One entry for each time
    // something is due for a car: the ticks until the frame. Later ones, or all
    // without entries, happen at once, as at 100 fps and more. Only a recording
    // tells the frames it was driven with.
    std::vector<std::uint8_t> startDelays;

    bool Active() const { return !clips.empty() || !boxes.empty(); }
    // Clips start during the countdown too. Triggers wait for the start of the
    // race and act right before its first step.
    bool WaitsForStart() const { return !boxes.empty(); }
    std::int32_t ClipAt(const GmVec3 &position) const;

    // The end of a race tick. Changes the car's speed; the caller does what
    // else has to be done to the car.
    RaceCarUpdate Advance(const GmIso4 &car, float speedKmh,
                          std::uint32_t raceTimeMs,
                          RaceClipProgress &progress, GmVec3 &speed) const;

private:
    bool WaitForFrame(RaceClipProgress &progress) const;
    void EndCrossing(RaceClipProgress &progress) const;
    void Run(std::uint32_t action, RaceClipProgress &progress,
             GmVec3 &speed, RaceCarUpdate &update) const;
    RaceCarUpdate AdvanceClips(const GmVec3 &position, float speedKmh,
                               std::uint32_t raceTimeMs,
                               RaceClipProgress &progress,
                               GmVec3 &speed) const;
    RaceCarUpdate AdvanceTriggers(const GmIso4 &car, float speedKmh,
                                  std::uint32_t raceTimeMs,
                                  RaceClipProgress &progress,
                                  GmVec3 &speed) const;
};

// Whether a plan covers everything these clips or triggers do.
bool RaceClipsAreSimulated(const TMUnlimiterClips &clips,
                           ETMUnlimiterVersion version);

// An inactive plan when nothing changes the car. The cells are the map's.
RaceClipPlan BuildRaceClipPlan(const TMUnlimiterClips &clips,
                               ETMUnlimiterVersion version,
                               const GmVec3 &cellSize,
                               const VehicleSimulationDefinition &vehicle);

#endif
