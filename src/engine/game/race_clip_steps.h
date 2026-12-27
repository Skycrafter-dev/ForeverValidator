#ifndef TMNF_RACE_CLIP_STEPS_H
#define TMNF_RACE_CLIP_STEPS_H

#include <cmath>
#include <cstdint>

#include "engine/core/gm_types.h"
#include "engine/game/race_car_setup.h"
#include "engine/game/race_clip_script.h"
#include "engine/game/tmunlimiter_clips.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FV_RACE_CLIP_HD __host__ __device__
#else
#define FV_RACE_CLIP_HD
#endif

// One tick of the clips and triggers of a RaceClipPlan, for every engine: the
// same code runs on the processor and on graphics cards.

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
    std::uint32_t block = 0u;  // in TMUnlimiterMapScripts::blocks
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

// The scripts that a trigger group runs in place of its condition and its
// parameter sets: functions of the map's program.
struct RaceGroupScripts {
    static constexpr std::uint32_t None = 0xffffffffu;
    std::uint32_t condition = None;
    std::uint32_t enter = None;
    std::uint32_t inside = None;
    std::uint32_t leave = None;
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
    // What the game adds up for its own display: whole km/h times
    // milliseconds. Only counted with RaceClipTables::countsDistance.
    float distance = 0.0f;

    FV_RACE_CLIP_HD bool operator==(const RaceClipProgress &other) const {
        return setup == other.setup && lastClip == other.lastClip &&
               started == other.started && crossing == other.crossing &&
               waited == other.waited && distance == other.distance;
    }
    FV_RACE_CLIP_HD bool operator!=(const RaceClipProgress &other) const {
        return !(*this == other);
    }
};

// What the caller has to do to a car after AdvanceRaceClips.
struct RaceCarUpdate {
    static constexpr std::uint32_t NoBody = 0xffffffffu;
    bool setup = false;  // install the setup with the new number
    // Work the car's body out again, from the setup with this number.
    std::uint32_t body = NoBody;
    // Even in the air the car then has the weight and the friction it has on
    // the ground, until its next forces are worked out.
    bool bodyAsOnGround = false;
    // Before both: put these cars (RaceCarSetup::car) in place of the one there
    // is, one after the other.
    std::uint32_t carChangeCount = 0u;
    std::uint8_t carChanges[MaximumCarChanges] = {};
    // After both.
    ERaceCarFreeWheeling freeWheeling = ERaceCarFreeWheeling::Stays;
};

// What a script can change of a car, in the map's axes.
struct RaceClipBody {
    GmVec3 position{0.0f, 0.0f, 0.0f};
    GmVec3 speed{0.0f, 0.0f, 0.0f};
    GmVec3 spin{0.0f, 0.0f, 0.0f};
};

// The script of a clip, a range of RaceClipTables::scriptBytes.
struct RaceClipScriptRange {
    std::uint32_t first = 0u;
    std::uint32_t size = 0u;  // 0: the clip runs its effects
};

// What an action does to the car itself: the cars it puts in place of each
// other, in `carChanges`, and what holds for the last one.
struct RaceCarChanges {
    std::uint32_t first = 0u;
    std::uint32_t count = 0u;
    ERaceCarFreeWheeling freeWheeling = ERaceCarFreeWheeling::Stays;
    bool bodyAsOnGround = false;  // RaceCarUpdate
};

// A RaceClipPlan where the engine keeps it.
struct RaceClipTables {
    const RaceCarSideEffects *sideEffects = nullptr;
    const std::uint32_t *nextSetup = nullptr;
    const std::uint32_t *bodySetup = nullptr;
    // For the same entries; both null unless a car can change into another.
    const RaceCarChanges *carChangesOfAction = nullptr;
    const std::uint8_t *carChanges = nullptr;
    const RaceClip *clips = nullptr;
    const std::int32_t *clipAtCell = nullptr;
    const RaceTriggerBox *boxes = nullptr;
    const std::uint32_t *boxGroups = nullptr;
    const RaceTriggerGroup *groups = nullptr;
    const std::uint8_t *startDelays = nullptr;
    const std::uint16_t *scriptDraws = nullptr;
    // For each clip; null when none of them has a script.
    const RaceClipScriptRange *clipScripts = nullptr;
    const std::uint8_t *scriptBytes = nullptr;
    std::uint32_t sideEffectCount = 0u;
    std::uint32_t boxCount = 0u;
    std::uint32_t startDelayCount = 0u;
    std::uint32_t scriptDrawCount = 0u;
    GmVec3 cellSize{0.0f, 0.0f, 0.0f};
    GmInt3 firstCell{0, 0, 0};
    GmInt3 cellCount{0, 0, 0};
    float carPointHeight = 0.0f;
    const float *carPointHeightOfSetup = nullptr;  // instead, unless null
    bool bodyAsOnGround = false;  // RaceClipPlan
    bool countsDistance = false;
};

namespace race_clips {

FV_RACE_CLIP_HD inline float Dot(const GmVec3 &a, const GmVec3 &b) {
    const float xy = a.x * b.x + a.y * b.y;
    return xy + a.z * b.z;
}

FV_RACE_CLIP_HD inline std::int32_t CellOf(float position, float size) {
    const float cell = position / size;
    // Far outside every map, and not a number.
    if (!(std::fabs(cell) < 1.0e6f)) return -1;
    return static_cast<std::int32_t>(cell);
}

FV_RACE_CLIP_HD inline bool ConditionHolds(const RaceClipCondition &condition,
                                           float speedKmh,
                                           std::uint32_t raceTimeMs,
                                           std::uint64_t started) {
    const bool wasStarted =
            condition.startedBit != NoRaceClipBit &&
            ((started >> condition.startedBit) & 1u) != 0u;
    switch (condition.condition) {
    case EMediaClipCondition::None: return true;
    case EMediaClipCondition::TimeBelow: return raceTimeMs < condition.timeMs;
    case EMediaClipCondition::TimeAbove: return raceTimeMs >= condition.timeMs;
    case EMediaClipCondition::AlreadyStarted: return wasStarted;
    case EMediaClipCondition::SpeedBelow: return speedKmh < condition.speed;
    case EMediaClipCondition::SpeedAbove: return speedKmh > condition.speed;
    case EMediaClipCondition::NotYetStarted: return !wasStarted;
    }
    return false;
}

// The gravity of a car with magnets from a frame on. The rounding of the
// steps is the mod's, and differs between its versions.
FV_RACE_CLIP_HD inline GmVec3 MagnetGravity(const GmMat3 &car, bool strong,
                                            float forwardSpeed,
                                            float speedCap,
                                            bool version13) {
    const GmVec3 &up = car.basisY;
    if (!strong) return {up.x * -10.0f, up.y * -10.0f, up.z * -10.0f};
    const float share = forwardSpeed / speedCap;
    const float added = share * 21.37f;
    const float strength = added + 1.0f;
    const float first = version13 ? strength : -10.0f;
    const float second = version13 ? -10.0f : strength;
    const GmVec3 scaled{up.x * first, up.y * first, up.z * first};
    return {scaled.x * second, scaled.y * second, scaled.z * second};
}

// The clip of the cell a point is in.
FV_RACE_CLIP_HD inline std::int32_t ClipAt(const RaceClipTables &tables,
                                           const GmVec3 &position) {
    const std::int32_t x =
            CellOf(position.x, tables.cellSize.x) - tables.firstCell.x;
    const std::int32_t y =
            CellOf(position.y, tables.cellSize.y) - tables.firstCell.y;
    const std::int32_t z =
            CellOf(position.z, tables.cellSize.z) - tables.firstCell.z;
    if (x < 0 || y < 0 || z < 0 || x >= tables.cellCount.x ||
        y >= tables.cellCount.y || z >= tables.cellCount.z) {
        return RaceClipProgress::None;
    }
    return tables.clipAtCell[(y * tables.cellCount.z + z) *
                                     tables.cellCount.x +
                             x];
}

FV_RACE_CLIP_HD inline void EndCrossing(const RaceClipTables &tables,
                                        RaceClipProgress &progress) {
    progress.waited = 0u;
    if (progress.crossing < tables.startDelayCount) ++progress.crossing;
}

// Whether what is due for the car has to wait for the next frame.
FV_RACE_CLIP_HD inline bool WaitForFrame(const RaceClipTables &tables,
                                         RaceClipProgress &progress) {
    if (progress.crossing < tables.startDelayCount &&
        progress.waited < tables.startDelays[progress.crossing]) {
        ++progress.waited;
        return true;
    }
    EndCrossing(tables, progress);
    return false;
}

// CarsChange: whether an action of the map can put another car in place of the
// one there is. False only leaves out work that such a map does not have, for
// graphics cards: a list written at a changing index costs them memory.
template <bool CarsChange = true>
FV_RACE_CLIP_HD inline void Run(const RaceClipTables &tables,
                                std::uint32_t action,
                                RaceClipProgress &progress, GmVec3 &speed,
                                RaceCarUpdate &update) {
    const RaceCarSideEffects &effects = tables.sideEffects[action];
    speed.x += effects.addedSpeed.x;
    speed.y += effects.addedSpeed.y;
    speed.z += effects.addedSpeed.z;
    const std::uint32_t before = progress.setup;
    const std::uint32_t entry = before * tables.sideEffectCount + action;
    progress.setup = tables.nextSetup[entry];
    if (tables.bodySetup[entry] != RaceCarUpdate::NoBody) {
        update.body = tables.bodySetup[entry];
        update.bodyAsOnGround =
                tables.bodyAsOnGround ||
                (tables.carChangesOfAction != nullptr &&
                 tables.carChangesOfAction[entry].bodyAsOnGround);
    }
    update.setup = update.setup || progress.setup != before;
    if (tables.carChangesOfAction == nullptr) return;
    const RaceCarChanges &changes = tables.carChangesOfAction[entry];
    if constexpr (CarsChange) {
        for (std::uint32_t index = 0u; index < changes.count; ++index) {
            // The car at the end is what counts if there are too many.
            const std::uint32_t slot =
                    update.carChangeCount < MaximumCarChanges
                            ? update.carChangeCount++
                            : MaximumCarChanges - 1u;
            update.carChanges[slot] = tables.carChanges[changes.first + index];
        }
    }
    // Another car comes without it.
    if (changes.count != 0u ||
        changes.freeWheeling != ERaceCarFreeWheeling::Stays) {
        update.freeWheeling = changes.freeWheeling;
    }
}

// What the script of a clip asks of the game.
struct ScriptHost {
    const RaceClipTables &tables;
    const GmVec3 position;
    float speedKmh;
    std::int32_t clip;
    RaceClipProgress &progress;
    RaceClipBody &body;
    RaceCarUpdate &update;

    FV_RACE_CLIP_HD race_clip_scripts::Value Get(std::uint32_t function) const {
        namespace scripts = race_clip_scripts;
        switch (function) {
        case scripts::CarX: return scripts::OfReal(position.x);
        case scripts::CarY: return scripts::OfReal(position.y);
        case scripts::CarZ: return scripts::OfReal(position.z);
        case scripts::SpeedX: return scripts::OfReal(body.speed.x);
        case scripts::SpeedY: return scripts::OfReal(body.speed.y);
        case scripts::SpeedZ: return scripts::OfReal(body.speed.z);
        case scripts::SpinX: return scripts::OfReal(body.spin.x);
        case scripts::SpinY: return scripts::OfReal(body.spin.y);
        case scripts::SpinZ: return scripts::OfReal(body.spin.z);
        case scripts::OwnClip: return scripts::OfInt(clip);
        case scripts::DisplaySpeed:
            return scripts::OfInt(scripts::Truncate(std::fabs(speedKmh)));
        case scripts::DisplayDistance:
            return scripts::OfInt(scripts::Truncate(
                    static_cast<double>(progress.distance) / 3600.0));
        default: return scripts::OfReal(0.0f);  // the mouse
        }
    }

    FV_RACE_CLIP_HD void Do(std::uint32_t function,
                            const race_clip_scripts::Value &argument) {
        namespace scripts = race_clip_scripts;
        if (function == scripts::RunEffects) {
            const std::int32_t number =
                    argument.type == scripts::Float
                            ? scripts::Truncate(argument.real)
                            : argument.integer;
            if (number >= 0 && static_cast<std::uint32_t>(number) <
                                       tables.sideEffectCount) {
                Run(tables, static_cast<std::uint32_t>(number), progress,
                    body.speed, update);
            }
            return;
        }
        const auto value = static_cast<float>(scripts::NumberOf(argument));
        switch (function) {
        case scripts::SetPositionX: body.position.x = value; break;
        case scripts::SetPositionY: body.position.y = value; break;
        case scripts::SetPositionZ: body.position.z = value; break;
        case scripts::SetSpeedX: body.speed.x = value; break;
        case scripts::SetSpeedY: body.speed.y = value; break;
        case scripts::SetSpeedZ: body.speed.z = value; break;
        case scripts::SetSpinX: body.spin.x = value; break;
        case scripts::SetSpinY: body.spin.y = value; break;
        case scripts::SetSpinZ: body.spin.z = value; break;
        default: break;
        }
    }
};

// Without Scripts: for a map whose clips have none, whose code then has nothing
// of them either. CarsChange: as for Run.
template<bool Scripts = true, bool CarsChange = true>
FV_RACE_CLIP_HD inline RaceCarUpdate AdvanceClips(
        const RaceClipTables &tables, const GmVec3 &position, float speedKmh,
        std::uint32_t raceTimeMs, RaceClipProgress &progress,
        RaceClipBody &body) {
    RaceCarUpdate update;
    const std::int32_t clip = ClipAt(tables, position);
    if (clip == RaceClipProgress::None || clip == progress.lastClip ||
        !ConditionHolds(tables.clips[clip].condition, speedKmh, raceTimeMs,
                        progress.started)) {
        // Gone again before a frame was drawn.
        if (progress.waited != 0u) EndCrossing(tables, progress);
        return update;
    }
    if (WaitForFrame(tables, progress)) return update;
    const RaceClip &started = tables.clips[clip];
    // A clip with a script is over at once and starts again with the next frame
    // while the car is there; one with effects waits for another clip.
    const bool isScript = Scripts && tables.clipScripts != nullptr &&
                          tables.clipScripts[clip].size != 0u;
    progress.lastClip = isScript ? RaceClipProgress::None : clip;
    if (started.startedBit != NoRaceClipBit) {
        progress.started |= std::uint64_t{1} << started.startedBit;
    }
    if constexpr (Scripts) {
        if (isScript) {
            const RaceClipScriptRange &script = tables.clipScripts[clip];
            ScriptHost host{tables, position, speedKmh, clip,
                            progress, body, update};
            race_clip_scripts::Machine<ScriptHost>(
                    tables.scriptBytes + script.first, script.size, host)
                    .Run();
            return update;
        }
    }
    Run<CarsChange>(tables, static_cast<std::uint32_t>(clip), progress,
                    body.speed, update);
    return update;
}

// Whether a point of the map is in a box.
FV_RACE_CLIP_HD inline bool IsInside(const RaceTriggerBox &box,
                                     const GmVec3 &point) {
    const GmVec3 offset{point.x - box.location.translation.x,
                        point.y - box.location.translation.y,
                        point.z - box.location.translation.z};
    const GmMat3 &axes = box.location.rotation;
    return std::fabs(Dot(axes.basisX, offset) - box.center.x) <=
                   box.halfSize.x &&
           std::fabs(Dot(axes.basisY, offset) - box.center.y) <=
                   box.halfSize.y &&
           std::fabs(Dot(axes.basisZ, offset) - box.center.z) <= box.halfSize.z;
}

// The point of a car that has to be in a box.
FV_RACE_CLIP_HD inline GmVec3 CarPoint(const RaceClipTables &tables,
                                       const GmIso4 &car,
                                       std::uint32_t setup) {
    const float height = tables.carPointHeightOfSetup == nullptr
                                 ? tables.carPointHeight
                                 : tables.carPointHeightOfSetup[setup];
    const GmVec3 local{0.0f, height, 0.0f};
    const GmMat3 &axes = car.rotation;
    return {Dot({axes.basisX.x, axes.basisY.x, axes.basisZ.x}, local) +
                    car.translation.x,
            Dot({axes.basisX.y, axes.basisY.y, axes.basisZ.y}, local) +
                    car.translation.y,
            Dot({axes.basisX.z, axes.basisY.z, axes.basisZ.z}, local) +
                    car.translation.z};
}

template <bool CarsChange = true>
FV_RACE_CLIP_HD inline RaceCarUpdate AdvanceTriggers(
        const RaceClipTables &tables, const GmIso4 &car, float speedKmh,
        std::uint32_t raceTimeMs, RaceClipProgress &progress, GmVec3 &speed) {
    const GmVec3 point = CarPoint(tables, car, progress.setup);
    RaceClipProgress after = progress;
    GmVec3 afterSpeed = speed;
    RaceCarUpdate update;
    std::uint64_t in = 0u;
    for (std::uint32_t number = 0u; number < tables.boxCount; ++number) {
        const RaceTriggerBox &box = tables.boxes[number];
        if (!IsInside(box, point)) continue;
        for (std::uint32_t index = 0u; index < box.groupCount; ++index) {
            const std::uint32_t groupNumber =
                    tables.boxGroups[box.firstGroup + index];
            const RaceTriggerGroup &group = tables.groups[groupNumber];
            if (!ConditionHolds(group.condition, speedKmh, raceTimeMs, 0u)) {
                continue;
            }
            const std::uint64_t bit = std::uint64_t{1} << groupNumber;
            in |= bit;
            const std::uint32_t action = (after.started & bit) != 0u
                                                 ? group.inside
                                                 : group.enter;
            if (action != RaceTriggerGroup::NoAction) {
                Run<CarsChange>(tables, action, after, afterSpeed, update);
            }
            after.started |= bit;
        }
    }
    for (std::uint32_t number = 0u; after.started != in; ++number) {
        const std::uint64_t bit = std::uint64_t{1} << number;
        if ((after.started & bit) == 0u || (in & bit) != 0u) continue;
        after.started &= ~bit;
        const RaceTriggerGroup &group = tables.groups[number];
        if (group.leave != RaceTriggerGroup::NoAction &&
            ConditionHolds(group.condition, speedKmh, raceTimeMs, 0u)) {
            Run<CarsChange>(tables, group.leave, after, afterSpeed, update);
        }
    }
    const bool moved = afterSpeed.x != speed.x || afterSpeed.y != speed.y ||
                       afterSpeed.z != speed.z;
    if (!moved && !update.setup && update.body == RaceCarUpdate::NoBody &&
        update.carChangeCount == 0u &&
        after.started == progress.started) {
        if (progress.waited != 0u) EndCrossing(tables, progress);
        return {};
    }
    if (WaitForFrame(tables, progress)) return {};
    after.crossing = progress.crossing;
    after.waited = progress.waited;
    progress = after;
    speed = afterSpeed;
    return update;
}

}  // namespace race_clips

// A respawn gives the car its own setup back, before the game resets the car
// for triggers and after that for clips. Clips can start again then.
FV_RACE_CLIP_HD inline void ResetRaceClips(const RaceClipTables &tables,
                                           RaceClipProgress &progress) {
    progress.setup = 0u;
    if (tables.boxCount != 0u) return;
    if (progress.waited != 0u) race_clips::EndCrossing(tables, progress);
    progress.lastClip = RaceClipProgress::None;
    progress.started = 0u;
}

// The end of a race tick, or a respawn: the car is at the checkpoint for the
// frames before its next physics step. Changes the car's body; the caller does
// what else has to be done to the car. Scripts, CarsChange: as for
// AdvanceClips.
template<bool Scripts = true, bool CarsChange = true>
FV_RACE_CLIP_HD inline RaceCarUpdate AdvanceRaceClips(
        const RaceClipTables &tables, const GmIso4 &car, float speedKmh,
        std::uint32_t raceTimeMs, RaceClipProgress &progress,
        RaceClipBody &body) {
    if (tables.boxCount != 0u) {
        return race_clips::AdvanceTriggers<CarsChange>(
                tables, car, speedKmh, raceTimeMs, progress, body.speed);
    }
    const RaceCarUpdate update = race_clips::AdvanceClips<Scripts, CarsChange>(
            tables, car.translation, speedKmh, raceTimeMs, progress, body);
    // A frame counts the time since the one before with the speed that the one
    // before showed.
    if (tables.countsDistance) {
        progress.distance += std::floor(std::fabs(speedKmh)) * 10.0f;
    }
    return update;
}

// For maps whose clips have no scripts.
FV_RACE_CLIP_HD inline RaceCarUpdate AdvanceRaceClips(
        const RaceClipTables &tables, const GmIso4 &car, float speedKmh,
        std::uint32_t raceTimeMs, RaceClipProgress &progress, GmVec3 &speed) {
    RaceClipBody body;
    body.position = car.translation;
    body.speed = speed;
    const RaceCarUpdate update = AdvanceRaceClips(tables, car, speedKmh,
                                                  raceTimeMs, progress, body);
    speed = body.speed;
    return update;
}

#endif
