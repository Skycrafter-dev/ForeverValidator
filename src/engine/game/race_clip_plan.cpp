#include "engine/game/race_clip_plan.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <cstring>
#include <unordered_map>
#include <utility>

#include "engine/game/game_ctn_block.h"
#include "engine/scene/tmunlimiter_placement.h"

namespace {

constexpr float MilliPerUnit = 1000.0f;
constexpr std::size_t MaximumSetups = 16384u;
constexpr std::uint8_t MaximumStartedBits = 64u;
constexpr std::uint32_t MaximumCell = 4096u;

using Curve = std::optional<ReplayTuningCurveDefinition>;

void ScaleCurve(const Curve &original, float factor, Curve &curve) {
    curve = original;
    if (!curve) return;
    for (ReplayTuningCurveKey &key : curve->keys) key.value *= factor;
}

void OffsetCurve(const Curve &original, float amount, Curve &curve) {
    curve = original;
    if (!curve) return;
    for (ReplayTuningCurveKey &key : curve->keys) key.value += amount;
}

std::uint32_t BoostMilliseconds(float seconds, EMapWorld world) {
    const double value = static_cast<double>(std::max(seconds, 0.0f) *
                                             MilliPerUnit);
    if (world == EMapWorld::TMUnlimiter1302 && value >= 4294967296.0) {
        return std::numeric_limits<std::uint32_t>::max();
    }
    // As the low half of a 64-bit conversion.
    if (!(value < 9.2e18)) return 0u;
    return static_cast<std::uint32_t>(
            static_cast<std::uint64_t>(static_cast<std::int64_t>(value)));
}

float FloatFromBits(std::uint32_t bits) {
    float value;
    static_assert(sizeof(value) == sizeof(bits), "binary32");
    std::copy_n(reinterpret_cast<const unsigned char *>(&bits), sizeof(bits),
                reinterpret_cast<unsigned char *>(&value));
    return value;
}

std::uint32_t BitsFromFloat(float value) {
    std::uint32_t bits;
    std::copy_n(reinterpret_cast<const unsigned char *>(&value), sizeof(bits),
                reinterpret_cast<unsigned char *>(&bits));
    return bits;
}

// Applies one effect as the mod's version does. False: not followed yet.
bool Apply(const TMUnlimiterClipEffect &change, ETMUnlimiterVersion version,
           EMapWorld world, const RaceCarSetup &original, RaceCarSetup &car,
           GmVec3 &addedSpeed) {
    using Effect = ETMUnlimiterEffect;
    const float value = change.value;
    const ReplayVehicleTuningDefinition &from = original.tuning;
    ReplayVehicleTuningDefinition &tuning = car.tuning;
    auto &body = tuning.bodyAirResponse;
    auto &drive = tuning.gearedDrive;
    auto &turbo = tuning.turbo;
    const auto &fromBody = from.bodyAirResponse;
    const auto &fromTurbo = from.turbo;
    // Version 1.3 writes the red boost where the yellow one's duration is and
    // the yellow duration where the red boost is.
    const bool swapped = version == ETMUnlimiterVersion::V13;

    const auto setRedBoost = [&](float strength) {
        if (swapped) {
            turbo.durationA = BitsFromFloat(strength);
        } else {
            turbo.impulseScaleB = strength;
        }
    };
    const auto setYellowDuration = [&](float seconds) {
        const std::uint32_t duration = BoostMilliseconds(seconds, world);
        if (swapped) {
            turbo.impulseScaleB = FloatFromBits(duration);
        } else {
            turbo.durationA = duration;
        }
    };
    const auto setMaximumSpeedForward = [&](float thousandths) {
        const float speed = thousandths / MilliPerUnit * original.linearSpeedCap;
        car.linearSpeedCap =
                thousandths > MilliPerUnit ? speed : original.linearSpeedCap;
        tuning.engineSpeedNorm = speed;
    };
    const auto setMaximumSpeedBackward = [&](float thousandths) {
        drive.transmission.reverseSpeedNorm =
                thousandths / MilliPerUnit *
                from.gearedDrive.transmission.reverseSpeedNorm;
    };
    const auto resetGravityAxes = [&] {
        car.gravity = original.gravity;
    };

    switch (change.effect) {
    case Effect::SetAirGravity:
        if (value == 0.0f) return true;
        // Version 1.3.0.2 works the sign out and then loses it.
        body.groundedSolidFeedback1 =
                world == EMapWorld::TMUnlimiter1302
                        ? fromBody.groundedSolidFeedback1
                        : std::copysign(fromBody.groundedSolidFeedback1,
                                        value);
        body.airborneSolidFeedback1 = value;
        return true;
    case Effect::SetGravity:
        if (value == 0.0f) return true;
        body.groundedSolidFeedback1 = value;
        body.airborneSolidFeedback1 = value;
        return true;
    case Effect::InvertGravity:
        body.groundedSolidFeedback1 = -body.groundedSolidFeedback1;
        body.airborneSolidFeedback1 = -body.airborneSolidFeedback1;
        return true;
    case Effect::SetMaximumSpeedForward:
        setMaximumSpeedForward(value);
        return true;
    case Effect::SetMaximumSpeedBackward:
        setMaximumSpeedBackward(value);
        return true;
    case Effect::SetYellowBoost:
        turbo.impulseScaleA = value;
        return true;
    case Effect::SetRedBoost:
        setRedBoost(value);
        return true;
    case Effect::AddAcceleration:
        OffsetCurve(from.curves.slipResponseAccelFromSpeed, value,
                    tuning.curves.slipResponseAccelFromSpeed);
        return true;
    case Effect::ScaleAcceleration:
        ScaleCurve(from.curves.slipResponseAccelFromSpeed, value,
                   tuning.curves.slipResponseAccelFromSpeed);
        return true;
    case Effect::SetYellowBoostDuration:
        setYellowDuration(value);
        return true;
    case Effect::SetRedBoostDuration:
        turbo.durationB = BoostMilliseconds(value, world);
        return true;
    case Effect::SetDriftDeceleration:
        drive.forwardAccelCapWhenSlipping = value;
        return true;
    case Effect::SetAirDeceleration:
        body.airborneSolidFeedback0 = value;
        return true;
    case Effect::ScaleSteering:
        ScaleCurve(from.curves.steeringDriveTorqueFromSpeed, value,
                   tuning.curves.steeringDriveTorqueFromSpeed);
        return true;
    case Effect::SetSlopeAcceleration:
        drive.forceZScale = value;
        return true;
    case Effect::SetBodyFriction:
        tuning.contactResponse.bodyContactTangentLimitOther = value;
        if (version == ETMUnlimiterVersion::V13) {
            tuning.contactResponse.bodyContactTangentLimitMetal = value;
        }
        return true;
    case Effect::ScaleGrip:
        ScaleCurve(from.curves.maxSideFrictionFromSpeed, value,
                   tuning.curves.maxSideFrictionFromSpeed);
        return true;
    case Effect::SetIdling:
        tuning.lowSpeedFrictionMagnitude =
                from.lowSpeedFrictionMagnitude * value;
        tuning.lowSpeedLinearDamping = value;
        return true;
    case Effect::SetBraking:
        drive.forwardAccelCap = value;
        return true;
    case Effect::ScaleWaterBounce:
        ScaleCurve(from.curves.splashVerticalImpulse, value,
                   tuning.curves.splashVerticalImpulse);
        return true;
    case Effect::ScaleAirStability: {
        const float factor = version == ETMUnlimiterVersion::V13
                ? std::fabs(value)
                : (value > 0.0f ? value : 0.0f);
        body.airTorqueQuadraticCoef = fromBody.airTorqueQuadraticCoef * factor;
        body.airTorqueLinearCoef = fromBody.airTorqueLinearCoef * factor;
        return true;
    }
    case Effect::AddSpeedX:
        addedSpeed.x += value;
        return true;
    case Effect::AddSpeedY:
        addedSpeed.y += value;
        return true;
    case Effect::AddSpeedZ:
        addedSpeed.z += value;
        return true;
    case Effect::SetGravityX:
        car.gravity.x = value;
        return true;
    case Effect::SetGravityY:
        car.gravity.y = value;
        return true;
    case Effect::SetGravityZ:
        car.gravity.z = value;
        return true;

    case Effect::ResetEverything: {
        // The gravity's direction and the magnets are not the car's.
        const GmVec3 gravity = car.gravity;
        const bool magnets = car.magnets;
        const bool strongMagnets = car.strongMagnets;
        car = original;
        car.gravity = gravity;
        car.magnets = magnets;
        car.strongMagnets = strongMagnets;
        return true;
    }
    case Effect::ResetGravity:
        body.groundedSolidFeedback1 = fromBody.groundedSolidFeedback1;
        body.airborneSolidFeedback1 = fromBody.airborneSolidFeedback1;
        return true;
    case Effect::ResetMaximumSpeeds:
        drive.transmission.reverseSpeedNorm =
                from.gearedDrive.transmission.reverseSpeedNorm;
        [[fallthrough]];
    case Effect::ResetMaximumSpeedForward:
        car.linearSpeedCap = original.linearSpeedCap;
        tuning.engineSpeedNorm = from.engineSpeedNorm;
        return true;
    case Effect::ResetMaximumSpeedBackward:
        drive.transmission.reverseSpeedNorm =
                from.gearedDrive.transmission.reverseSpeedNorm;
        return true;
    case Effect::ResetBoosts:
        turbo.impulseScaleA = fromTurbo.impulseScaleA;
        [[fallthrough]];
    case Effect::ResetRedBoost:
        if (swapped) {
            turbo.durationA = fromTurbo.durationA;
        } else {
            turbo.impulseScaleB = fromTurbo.impulseScaleB;
        }
        return true;
    case Effect::ResetYellowBoost:
        turbo.impulseScaleA = fromTurbo.impulseScaleA;
        return true;
    case Effect::ResetAcceleration:
        tuning.curves.slipResponseAccelFromSpeed =
                from.curves.slipResponseAccelFromSpeed;
        return true;
    case Effect::ResetBoostDurations:
        turbo.durationB = fromTurbo.durationB;
        [[fallthrough]];
    case Effect::ResetYellowBoostDuration:
        if (swapped) {
            turbo.impulseScaleB = fromTurbo.impulseScaleB;
        } else {
            turbo.durationA = fromTurbo.durationA;
        }
        return true;
    case Effect::ResetRedBoostDuration:
        turbo.durationB = fromTurbo.durationB;
        return true;
    case Effect::ResetDriftDeceleration:
        drive.forwardAccelCapWhenSlipping =
                from.gearedDrive.forwardAccelCapWhenSlipping;
        return true;
    case Effect::ResetAirDeceleration:
        body.airborneSolidFeedback0 = fromBody.airborneSolidFeedback0;
        return true;
    case Effect::ResetSteering:
        tuning.curves.steeringDriveTorqueFromSpeed =
                from.curves.steeringDriveTorqueFromSpeed;
        return true;
    case Effect::ResetSlopeAcceleration:
        drive.forceZScale = from.gearedDrive.forceZScale;
        return true;
    case Effect::ResetBodyFriction:
        tuning.contactResponse.bodyContactTangentLimitOther =
                from.contactResponse.bodyContactTangentLimitOther;
        if (version == ETMUnlimiterVersion::V13) {
            tuning.contactResponse.bodyContactTangentLimitMetal =
                    from.contactResponse.bodyContactTangentLimitMetal;
        }
        return true;
    case Effect::ResetGrip:
        tuning.curves.maxSideFrictionFromSpeed =
                from.curves.maxSideFrictionFromSpeed;
        return true;
    case Effect::ResetIdling:
        tuning.lowSpeedFrictionMagnitude = from.lowSpeedFrictionMagnitude;
        tuning.lowSpeedLinearDamping = from.lowSpeedLinearDamping;
        return true;
    case Effect::ResetBraking:
        drive.forwardAccelCap = from.gearedDrive.forwardAccelCap;
        return true;
    case Effect::ResetWaterBounce:
        tuning.curves.splashVerticalImpulse = from.curves.splashVerticalImpulse;
        return true;
    case Effect::ResetAirStability:
        body.airTorqueQuadraticCoef = fromBody.airTorqueQuadraticCoef;
        body.airTorqueLinearCoef = fromBody.airTorqueLinearCoef;
        return true;
    case Effect::ResetGravityAxes:
        resetGravityAxes();
        return true;

    // Version 2.0 keeps the strength of the magnets for the next time.
    case Effect::MagnetsOn:
        resetGravityAxes();
        car.magnets = true;
        car.strongMagnets = car.strongMagnets && !IsTMUnlimiter13World(world);
        return true;
    case Effect::MagnetsOff:
        resetGravityAxes();
        car.magnets = false;
        car.strongMagnets = car.strongMagnets && !IsTMUnlimiter13World(world);
        return true;
    case Effect::MagnetsFollowSpeed:
        resetGravityAxes();
        car.magnets = true;
        car.strongMagnets = !car.strongMagnets;
        return true;

    // The multiplying forms, which only version 1.3 has.
    case Effect::ScaleGravity:
        if (value == 0.0f) return true;
        body.groundedSolidFeedback1 = fromBody.groundedSolidFeedback1 * value;
        body.airborneSolidFeedback1 = fromBody.airborneSolidFeedback1 * value;
        return true;
    case Effect::ScaleYellowBoost:
        turbo.impulseScaleA = fromTurbo.impulseScaleA * value;
        return true;
    case Effect::ScaleRedBoost:
        setRedBoost(FloatFromBits(fromTurbo.durationA) * value);
        return true;
    // These two take the milliseconds of the car for seconds.
    case Effect::ScaleYellowBoostDuration:
        setYellowDuration(
                static_cast<float>(BitsFromFloat(fromTurbo.impulseScaleB)) *
                std::max(value, 0.0f));
        return true;
    case Effect::ScaleRedBoostDuration:
        turbo.durationB = BoostMilliseconds(
                static_cast<float>(fromTurbo.durationB) * std::max(value, 0.0f),
                world);
        return true;
    case Effect::ScaleMaximumSpeedForward:
        setMaximumSpeedForward(value * MilliPerUnit);
        return true;
    case Effect::ScaleMaximumSpeedBackward:
        setMaximumSpeedBackward(value * MilliPerUnit);
        return true;
    case Effect::ScaleBodyFriction: {
        auto &contact = tuning.contactResponse;
        contact.bodyContactTangentLimitOther =
                from.contactResponse.bodyContactTangentLimitOther * value;
        contact.bodyContactTangentLimitMetal =
                from.contactResponse.bodyContactTangentLimitMetal * value;
        return true;
    }
    case Effect::ScaleIdling:
        tuning.lowSpeedFrictionMagnitude =
                from.lowSpeedFrictionMagnitude * value;
        tuning.lowSpeedLinearDamping = from.lowSpeedLinearDamping * value;
        return true;
    case Effect::ScaleDriftDeceleration:
        drive.forwardAccelCapWhenSlipping =
                from.gearedDrive.forwardAccelCapWhenSlipping * value;
        return true;
    case Effect::ScaleAirDeceleration:
        body.airborneSolidFeedback0 = fromBody.airborneSolidFeedback0 * value;
        return true;
    case Effect::ScaleSlopeAcceleration:
        drive.forceZScale = from.gearedDrive.forceZScale * value;
        return true;
    case Effect::ScaleBraking:
        drive.forwardAccelCap = from.gearedDrive.forwardAccelCap * value;
        return true;

    // Only seen or heard.
    case Effect::SetEngineVolume:
    case Effect::ResetEngineVolume:
    case Effect::SetMoodTime:
    case Effect::MoodTimeRuns:
    case Effect::MoodTimeStops:
    case Effect::SetMoodTimeSpeed:
    case Effect::ShowBlocks:
    case Effect::HideBlocks:
        return true;

    // Older versions do not have it.
    case Effect::SetCarScale:
        car.scale = version == ETMUnlimiterVersion::V13
                            ? std::clamp(value, 0.5f, 2.0f)
                            : original.scale;
        return true;
    case Effect::ResetCarScale:
        car.scale = original.scale;
        return true;

    case Effect::StartClip:
    case Effect::StartAndShowClip:
    case Effect::AddScript:
    case Effect::RemoveScript:
    case Effect::BlocksWithoutCollision:
    case Effect::BlocksWithCollision:
        return false;
    }
    return false;
}

// The first race time, in ticks of 10 ms, whose seconds pass the test.
template <typename Passes>
std::uint32_t FirstTimeMs(float seconds, Passes passes) {
    if (!(seconds > 0.0f)) return passes(0.0f) ? 0u : 10u;
    const double limit = static_cast<double>(seconds) * 1000.0;
    if (limit > 4.0e9) return std::numeric_limits<std::uint32_t>::max();
    std::uint32_t time = static_cast<std::uint32_t>(limit) / 10u * 10u;
    time = time > 20u ? time - 20u : 0u;
    while (!passes(static_cast<float>(time) * 0.001f)) time += 10u;
    return time;
}

RaceClipCondition ConditionOf(const MediaClipTrigger &trigger) {
    RaceClipCondition condition;
    condition.condition = trigger.condition;
    switch (trigger.condition) {
    case EMediaClipCondition::TimeBelow:
        condition.timeMs = FirstTimeMs(trigger.value, [&](float seconds) {
            return seconds >= trigger.value;
        });
        break;
    case EMediaClipCondition::TimeAbove:
        condition.timeMs = FirstTimeMs(trigger.value, [&](float seconds) {
            return seconds > trigger.value;
        });
        break;
    case EMediaClipCondition::SpeedBelow:
    case EMediaClipCondition::SpeedAbove:
        condition.speed = trigger.value;
        break;
    case EMediaClipCondition::None:
    case EMediaClipCondition::AlreadyStarted:
    case EMediaClipCondition::NotYetStarted:
        break;
    }
    return condition;
}

bool AsksForClip(EMediaClipCondition condition) {
    return condition == EMediaClipCondition::AlreadyStarted ||
           condition == EMediaClipCondition::NotYetStarted;
}

bool PlaceTriggers(const TMUnlimiterClips &clips, RaceClipPlan &plan) {
    GmInt3 low{0, 0, 0};
    GmInt3 high{0, 0, 0};
    bool any = false;
    for (const MediaClipTrigger &trigger : clips.triggers) {
        for (const GmNat3 &cell : trigger.cells) {
            if (cell.x > MaximumCell || cell.y > MaximumCell ||
                cell.z > MaximumCell) {
                continue;
            }
            const GmInt3 at{static_cast<std::int32_t>(cell.x),
                            static_cast<std::int32_t>(cell.y),
                            static_cast<std::int32_t>(cell.z)};
            if (!any) low = high = at;
            any = true;
            low = {std::min(low.x, at.x), std::min(low.y, at.y),
                   std::min(low.z, at.z)};
            high = {std::max(high.x, at.x), std::max(high.y, at.y),
                    std::max(high.z, at.z)};
        }
    }
    if (!any) return false;
    plan.firstCell = low;
    plan.cellCount = {high.x - low.x + 1, high.y - low.y + 1,
                      high.z - low.z + 1};
    const auto cells = static_cast<std::uint64_t>(plan.cellCount.x) *
                       static_cast<std::uint64_t>(plan.cellCount.y) *
                       static_cast<std::uint64_t>(plan.cellCount.z);
    if (cells > (1u << 26)) return false;
    plan.clipAtCell.assign(static_cast<std::size_t>(cells),
                           RaceClipProgress::None);
    for (std::size_t clip = 0u; clip < clips.triggers.size(); ++clip) {
        for (const GmNat3 &cell : clips.triggers[clip].cells) {
            if (cell.x > MaximumCell || cell.y > MaximumCell ||
                cell.z > MaximumCell) {
                continue;
            }
            const auto x = static_cast<std::size_t>(
                    static_cast<std::int32_t>(cell.x) - low.x);
            const auto y = static_cast<std::size_t>(
                    static_cast<std::int32_t>(cell.y) - low.y);
            const auto z = static_cast<std::size_t>(
                    static_cast<std::int32_t>(cell.z) - low.z);
            std::int32_t &at = plan.clipAtCell
                    [(y * static_cast<std::size_t>(plan.cellCount.z) + z) *
                             static_cast<std::size_t>(plan.cellCount.x) +
                     x];
            // The first clip of the list wins.
            if (at == RaceClipProgress::None) {
                at = static_cast<std::int32_t>(clip);
            }
        }
    }
    return true;
}

// Clips that some condition asks about get a bit each.
bool NumberStartedClips(const TMUnlimiterClips &clips, RaceClipPlan &plan) {
    std::uint8_t used = 0u;
    const auto number = [&](EMediaClipCondition condition, float value,
                            RaceClipCondition &out) {
        // A clip that does not exist never started.
        if (!AsksForClip(condition) || !(value > -1.0f) ||
            !(value < static_cast<float>(clips.triggers.size()))) {
            return true;
        }
        RaceClip &asked = plan.clips[static_cast<std::size_t>(value)];
        if (asked.startedBit == NoRaceClipBit) {
            if (used == MaximumStartedBits) return false;
            asked.startedBit = used++;
        }
        out.startedBit = asked.startedBit;
        return true;
    };
    for (std::size_t index = 0u; index < clips.triggers.size(); ++index) {
        const MediaClipTrigger &trigger = clips.triggers[index];
        if (!number(trigger.condition, trigger.value,
                    plan.clips[index].condition)) {
            return false;
        }
    }
    for (std::size_t index = 0u; index < plan.groups.size(); ++index) {
        const TMUnlimiterTriggerGroup &group = clips.triggerGroups[index];
        if (!number(group.condition, group.value,
                    plan.groups[index].condition)) {
            return false;
        }
    }
    return true;
}

}  // namespace

RaceClipTables RaceClipPlan::Tables() const {
    RaceClipTables tables;
    tables.sideEffects = sideEffects.data();
    tables.nextSetup = nextSetup.data();
    tables.bodySetup = bodySetup.data();
    if (!carChangesOfAction.empty()) {
        tables.carChangesOfAction = carChangesOfAction.data();
        tables.carChanges = carChanges.data();
    }
    if (!carPointHeightOfSetup.empty()) {
        tables.carPointHeightOfSetup = carPointHeightOfSetup.data();
    }
    tables.clips = clips.data();
    tables.clipAtCell = clipAtCell.data();
    tables.boxes = boxes.data();
    tables.boxGroups = boxGroups.data();
    tables.groups = groups.data();
    tables.startDelays = startDelays.data();
    tables.sideEffectCount = static_cast<std::uint32_t>(sideEffects.size());
    tables.boxCount = static_cast<std::uint32_t>(boxes.size());
    tables.startDelayCount = static_cast<std::uint32_t>(startDelays.size());
    if (!clipScripts.empty()) {
        tables.clipScripts = clipScripts.data();
        tables.scriptBytes = scriptBytes.data();
        tables.countsDistance = countsDistance;
    }
    tables.scriptDraws = scriptDraws.data();
    tables.scriptDrawCount = static_cast<std::uint32_t>(scriptDraws.size());
    tables.cellSize = cellSize;
    tables.firstCell = firstCell;
    tables.cellCount = cellCount;
    tables.carPointHeight = carPointHeight;
    tables.bodyAsOnGround = bodyAsOnGround;
    return tables;
}

std::int32_t RaceClipPlan::ClipAt(const GmVec3 &position) const {
    return race_clips::ClipAt(Tables(), position);
}

bool RaceClipPlan::IsNearBox(const GmVec3 &point) const {
    return boxReaches.size() != boxes.size() ||
           std::any_of(boxReaches.begin(), boxReaches.end(),
                       [&](const BoxReach &reach) {
                           const GmVec3 offset{point.x - reach.center.x,
                                               point.y - reach.center.y,
                                               point.z - reach.center.z};
                           return !(race_clips::Dot(offset, offset) >
                                    reach.radiusSquared);
                       });
}

RaceCarUpdate RaceClipPlan::Advance(const GmIso4 &car, float speedKmh,
                                    std::uint32_t raceTimeMs,
                                    RaceClipProgress &progress,
                                    RaceClipBody &body) const {
    const RaceClipTables tables = Tables();
    // Most cars are in no trigger and nowhere near one. A speed that is not a
    // number counts as one that a trigger changed.
    const bool isSpeedKnown = body.speed.x == body.speed.x &&
                              body.speed.y == body.speed.y &&
                              body.speed.z == body.speed.z;
    if (tables.boxCount != 0u && progress.started == 0u &&
        progress.waited == 0u && isSpeedKnown &&
        !IsNearBox(race_clips::CarPoint(tables, car, progress.setup))) {
        return {};
    }
    return AdvanceRaceClips(tables, car, speedKmh, raceTimeMs, progress, body);
}

void RaceClipPlan::Reset(RaceClipProgress &progress) const {
    ResetRaceClips(Tables(), progress);
}

namespace {

// The changes of a set with those of the sets it runs by name.
constexpr int MaximumNesting = 8;
constexpr std::uint16_t RunParameterSet = 56u;

bool ApplyParameterSet(const std::vector<TMUnlimiterParameterSet> &sets,
                       const TMUnlimiterParameterSet &set, int nesting,
                       const std::vector<RaceCarModel> &cars,
                       RaceCarSetup &car, RaceCarSideEffects &effects,
                       std::vector<std::uint32_t> &carChanges,
                       std::optional<RaceCarSetup> &body) {
    if (nesting == MaximumNesting) return false;
    bool simulated = true;
    for (const TMUnlimiterParameterChange &change : set.changes) {
        if (BlockSwitchOf(change).has_value()) continue;
        if (change.parameter != RunParameterSet) {
            simulated &= ApplyParameter(change, cars, car, effects,
                                        carChanges, body);
            continue;
        }
        const auto named = std::find_if(
                sets.begin(), sets.end(),
                [&](const auto &other) { return other.name == change.text; });
        if (change.operation == ETMUnlimiterParameterOperation::None &&
            named != sets.end()) {
            simulated &= ApplyParameterSet(sets, *named, nesting + 1, cars,
                                           car, effects, carChanges, body);
        }
    }
    return simulated;
}

// The changes that switch blocks, of a set and of those it runs by name.
void AddBlockSwitches(const std::vector<TMUnlimiterParameterSet> &sets,
                      const TMUnlimiterParameterSet &set, int nesting,
                      std::vector<TMUnlimiterParameterChange> &out) {
    if (nesting == MaximumNesting) return;
    for (const TMUnlimiterParameterChange &change : set.changes) {
        if (BlockSwitchOf(change).has_value()) {
            out.push_back(change);
        } else if (change.parameter == RunParameterSet &&
                   change.operation == ETMUnlimiterParameterOperation::None) {
            const auto named = std::find_if(
                    sets.begin(), sets.end(),
                    [&](const auto &other) { return other.name == change.text; });
            if (named != sets.end()) {
                AddBlockSwitches(sets, *named, nesting + 1, out);
            }
        }
    }
}

// An action of a plan: what it does to a car, and ApplyParameter's car changes
// and body.
using RaceAction =
        std::function<void(RaceCarSetup &car, RaceCarSideEffects &effects,
                           std::vector<std::uint32_t> &carChanges,
                           std::optional<RaceCarSetup> &body)>;

// Follows every action from every setup it can meet. False with too many.
bool FollowActions(const std::vector<RaceAction> &actions,
                   const std::vector<RaceCarModel> &cars, RaceClipPlan &plan) {
    for (std::uint32_t car = 0u; car < cars.size(); ++car) {
        plan.setups.push_back(cars[car].original);
        plan.setups.back().car = car;
    }
    plan.sideEffects.resize(actions.size());
    // The number of a car, MaximumSetups with too many.
    std::unordered_multimap<std::uint64_t, std::uint32_t> numbers;
    for (std::uint32_t car = 0u; car < plan.setups.size(); ++car) {
        numbers.emplace(RaceCarKey(plan.setups[car]), car);
    }
    const auto numberOf = [&plan, &numbers](const RaceCarSetup &car) {
        const std::uint64_t key = RaceCarKey(car);
        const auto [first, last] = numbers.equal_range(key);
        const auto known = std::find_if(first, last, [&](const auto &other) {
            return SameRaceCar(car, plan.setups[other.second]);
        });
        if (known != last) return known->second;
        const std::uint32_t number =
                static_cast<std::uint32_t>(plan.setups.size());
        if (number < MaximumSetups) {
            plan.changesScale |= car.scale != 1.0f;
            plan.hasMagnets |= car.magnets;
            plan.setups.push_back(car);
            numbers.emplace(key, number);
        }
        return number;
    };
    // Some setups only ever give a car its body.
    std::vector<bool> isDriven{true};
    std::vector<bool> isDone;
    for (std::size_t setup = 0u; setup < plan.setups.size(); ++setup) {
        isDriven.resize(plan.setups.size());
        isDone.resize(plan.setups.size());
        if (!isDriven[setup] || isDone[setup]) continue;
        isDone[setup] = true;
        std::size_t first = plan.setups.size();
        const std::size_t row = setup * actions.size();
        plan.nextSetup.resize(plan.setups.size() * actions.size());
        plan.bodySetup.resize(plan.nextSetup.size(), RaceCarUpdate::NoBody);
        plan.carChangesOfAction.resize(plan.nextSetup.size());
        for (std::size_t action = 0u; action < actions.size(); ++action) {
            plan.nextSetup[row + action] = static_cast<std::uint32_t>(setup);
            if (!actions[action]) continue;
            RaceCarSetup car = plan.setups[setup];
            RaceCarSideEffects effects;
            std::vector<std::uint32_t> carChanges;
            std::optional<RaceCarSetup> body;
            actions[action](car, effects, carChanges, body);
            plan.sideEffects[action] = effects;
            RaceCarChanges &changes = plan.carChangesOfAction[row + action];
            changes.first = static_cast<std::uint32_t>(plan.carChanges.size());
            changes.count = static_cast<std::uint32_t>(carChanges.size());
            changes.freeWheeling = effects.freeWheeling;
            changes.bodyAsOnGround = effects.bodyAsOnGround;
            for (const std::uint32_t model : carChanges) {
                plan.carChanges.push_back(static_cast<std::uint8_t>(model));
            }
            const std::uint32_t next = numberOf(car);
            const std::uint32_t from =
                    !body.has_value()          ? RaceCarUpdate::NoBody
                    : SameBodyInAir(*body, car) ? next
                                                : numberOf(*body);
            if (next == MaximumSetups || from == MaximumSetups) return false;
            plan.nextSetup[row + action] = next;
            plan.bodySetup[row + action] = from;
            isDriven.resize(plan.setups.size());
            isDone.resize(plan.setups.size());
            isDriven[next] = true;
            if (!isDone[next]) first = std::min<std::size_t>(first, next);
        }
        // Back to one that was left out before.
        if (first <= setup) setup = first - 1u;
    }
    // Never read.
    plan.nextSetup.resize(plan.setups.size() * actions.size());
    plan.bodySetup.resize(plan.nextSetup.size(), RaceCarUpdate::NoBody);
    plan.carChangesOfAction.resize(plan.nextSetup.size());
    if (plan.carChanges.empty() && cars.size() != 1u) {
        // Nothing brings the other cars into the race.
        plan.setups.clear();
        plan.sideEffects.clear();
        plan.nextSetup.clear();
        plan.bodySetup.clear();
        plan.carChangesOfAction.clear();
        return FollowActions(actions, {cars.front()}, plan);
    }
    if (std::none_of(plan.carChangesOfAction.begin(),
                     plan.carChangesOfAction.end(),
                     [](const RaceCarChanges &changes) {
                         return changes.count != 0u || changes.bodyAsOnGround ||
                                changes.freeWheeling !=
                                        ERaceCarFreeWheeling::Stays;
                     })) {
        plan.carChangesOfAction.clear();
    }
    return true;
}

RaceCarModel ModelOf(const VehicleSimulationDefinition &vehicle,
                     const std::string &name) {
    RaceCarModel model;
    model.name = name;
    model.original.tuning = vehicle.tuning;
    model.original.linearSpeedCap = vehicle.initialParameters.linearSpeedCap;
    model.tunings = vehicle.tunings;
    return model;
}

// The mod tests a point this far above the car's origin: half the height of
// the box it keeps of the car.
float CarPointHeight(const VehicleCollisionModelDefinition &model) {
    return model.SolidBox().halfExtents.y;
}

// The parameter sets that something of the map can run.
bool ScriptsChangeCar(const TMUnlimiterClips &triggers) {
    return triggers.scripts != nullptr &&
           triggers.scripts->Call(
                   forevervalidator::scripts::HostFunction::PlayerTransform);
}

bool ScriptsScaleCar(const TMUnlimiterClips &triggers) {
    return triggers.scripts != nullptr &&
           triggers.scripts->Call(
                   forevervalidator::scripts::HostFunction::PlayerScaleVehicle);
}

bool ScriptsNameCars(const TMUnlimiterClips &triggers) {
    return ScriptsChangeCar(triggers) ||
           (triggers.scripts != nullptr &&
            triggers.scripts->Call(forevervalidator::scripts::HostFunction::
                                           PlayerGetCurrentVehicleId));
}

std::vector<bool> UsedParameterSets(const TMUnlimiterClips &triggers) {
    using forevervalidator::scripts::HostFunction;
    const bool byScripts =
            triggers.scripts != nullptr &&
            triggers.scripts->Call(HostFunction::RaceExecuteParameterSet);
    std::vector<bool> used(triggers.parameterSets.size(), byScripts);
    for (const TMUnlimiterTriggerBlock &block : triggers.triggerBlocks) {
        for (const std::uint32_t number : block.groups) {
            if (number >= triggers.triggerGroups.size()) continue;
            const TMUnlimiterTriggerGroup &group =
                    triggers.triggerGroups[number];
            for (const std::uint32_t set :
                 {group.enter, group.inside, group.leave}) {
                if (set < used.size()) used[set] = true;
            }
        }
    }
    return used;
}

// Whether a condition of the triggers is about the race's clips.
bool AskForClips(const TMUnlimiterClips &triggers) {
    return std::any_of(triggers.triggerGroups.begin(),
                       triggers.triggerGroups.end(), [](const auto &group) {
                           return group.conditionScript ==
                                          TMUnlimiterTriggerGroup::None &&
                                  AsksForClip(group.condition);
                       });
}

// Whether a map's changes depend on how many frames the game draws, so that
// each frame has to be followed by itself: with scripts, and with a push in
// every frame that the car is in a trigger. Blocks that are switched are part
// of the scripts' state too.
bool NeedsFrames(const TMUnlimiterClips &triggers) {
    if (triggers.scripts != nullptr || AskForClips(triggers) ||
        triggers.triggerGroups.size() > MaximumStartedBits) {
        return true;
    }
    const std::vector<RaceCarModel> cars{{{}, AnyRaceCar(), nullptr}};
    return std::any_of(
            triggers.triggerGroups.begin(), triggers.triggerGroups.end(),
            [&](const TMUnlimiterTriggerGroup &group) {
                if (group.inside >= triggers.parameterSets.size()) return false;
                RaceCarSetup car = cars.front().original;
                RaceCarSideEffects effects;
                std::vector<std::uint32_t> carChanges;
                std::optional<RaceCarSetup> body;
                static_cast<void>(ApplyParameterSet(
                        triggers.parameterSets,
                        triggers.parameterSets[group.inside], 0, cars, car,
                        effects, carChanges, body));
                return effects.addedSpeed.x != 0.0f ||
                       effects.addedSpeed.y != 0.0f ||
                       effects.addedSpeed.z != 0.0f;
            });
}

RaceClipPlan::BoxReach ReachOf(const RaceTriggerBox &box) {
    using race_clips::Dot;
    const GmMat3 &axes = box.location.rotation;
    const GmVec3 &from = box.location.translation;
    const GmVec3 &center = box.center;
    const auto isUnit = [](const GmVec3 &axis) {
        return std::fabs(Dot(axis, axis) - 1.0f) < 0.001f;
    };
    const auto isUpright = [](const GmVec3 &a, const GmVec3 &b) {
        return std::fabs(Dot(a, b)) < 0.001f;
    };
    RaceClipPlan::BoxReach reach;
    reach.center = {
            from.x + axes.basisX.x * center.x + axes.basisY.x * center.y +
                    axes.basisZ.x * center.z,
            from.y + axes.basisX.y * center.x + axes.basisY.y * center.y +
                    axes.basisZ.y * center.z,
            from.z + axes.basisX.z * center.x + axes.basisY.z * center.y +
                    axes.basisZ.z * center.z};
    const float radius =
            std::sqrt(Dot(box.halfSize, box.halfSize)) * 1.01f + 1.0f;
    reach.radiusSquared =
            isUnit(axes.basisX) && isUnit(axes.basisY) &&
                            isUnit(axes.basisZ) &&
                            isUpright(axes.basisX, axes.basisY) &&
                            isUpright(axes.basisX, axes.basisZ) &&
                            isUpright(axes.basisY, axes.basisZ)
                    ? radius * radius
                    : std::numeric_limits<float>::infinity();
    return reach;
}

RaceClipPlan TriggerPlan(const TMUnlimiterClips &triggers,
                         const GmVec3 &cellSize,
                         const VehicleSimulationDefinition &vehicle,
                         const std::string &vehicleName,
                         const std::vector<RaceCarChoice> &otherCars) {
    RaceClipPlan plan;
    if (otherCars.size() >= MaximumRaceCars) return {};
    std::vector<RaceCarModel> cars{ModelOf(vehicle, vehicleName)};
    std::vector<float> heights{CarPointHeight(vehicle.collisionModel)};
    for (const RaceCarChoice &other : otherCars) {
        cars.push_back(ModelOf(other.vehicle, other.name));
        heights.push_back(CarPointHeight(other.vehicle.collisionModel));
    }
    plan.carPointHeight = heights.front();
    std::vector<const VehicleMaterialSetDefinition *> materials{
            &vehicle.materials};
    for (const RaceCarChoice &other : otherCars) {
        materials.push_back(&other.vehicle.materials);
    }

    // One action for each parameter set.
    const std::vector<bool> used = UsedParameterSets(triggers);
    std::vector<RaceAction> actions(triggers.parameterSets.size());
    for (std::size_t index = 0u; index < actions.size(); ++index) {
        if (!used[index]) continue;
        actions[index] = [&triggers, &cars, index](
                                 RaceCarSetup &car,
                                 RaceCarSideEffects &effects,
                                 std::vector<std::uint32_t> &carChanges,
                                 std::optional<RaceCarSetup> &body) {
            static_cast<void>(ApplyParameterSet(
                    triggers.parameterSets, triggers.parameterSets[index], 0,
                    cars, car, effects, carChanges, body));
        };
    }
    const auto action = [&](std::uint32_t set) {
        return set < triggers.parameterSets.size()
                       ? set
                       : RaceTriggerGroup::NoAction;
    };
    // And one for each car that scripts can ask for.
    std::vector<std::string> carNames;
    if (ScriptsNameCars(triggers)) {
        for (const RaceCarModel &car : cars) carNames.push_back(car.name);
    }
    for (const std::string &name : carNames) {
        TMUnlimiterParameterChange change;
        change.parameter = ChangeCarParameter;
        change.text = name;
        actions.push_back([&cars, change](
                                  RaceCarSetup &car,
                                  RaceCarSideEffects &effects,
                                  std::vector<std::uint32_t> &carChanges,
                                  std::optional<RaceCarSetup> &body) {
            static_cast<void>(ApplyParameter(change, cars, car, effects,
                                             carChanges, body));
        });
    }
    for (const TMUnlimiterTriggerGroup &group : triggers.triggerGroups) {
        MediaClipTrigger condition;
        condition.condition = group.condition;
        condition.value = group.value;
        plan.groups.push_back({ConditionOf(condition), action(group.enter),
                               action(group.inside), action(group.leave)});
    }
    const GmNat3 oneCell{1u, 1u, 1u};
    for (const TMUnlimiterTriggerBlock &block : triggers.triggerBlocks) {
        RaceTriggerBox box;
        const auto direction = static_cast<ECardinalDir>(block.direction & 3u);
        CGameCtnBlock::GetMobilLoc(
                box.location,
                {block.coordinate[0], block.coordinate[1], block.coordinate[2]},
                direction, oneCell, cellSize.x, cellSize.y);
        ApplyTMUnlimiterChange(block.change, box.location);
        const GmVec3 half{cellSize.x * 0.5f, cellSize.y * 0.5f,
                          cellSize.x * 0.5f};
        const GmVec3 &scale = block.change.scale;
        box.center = {half.x * scale.x, half.y * scale.y, half.z * scale.z};
        box.halfSize = {half.x * std::fabs(scale.x),
                        half.y * std::fabs(scale.y),
                        half.z * std::fabs(scale.z)};
        box.firstGroup = static_cast<std::uint32_t>(plan.boxGroups.size());
        for (const std::uint32_t group : block.groups) {
            if (group < plan.groups.size()) plan.boxGroups.push_back(group);
        }
        box.groupCount = static_cast<std::uint32_t>(plan.boxGroups.size()) -
                         box.firstGroup;
        box.block = block.block;
        if (box.groupCount != 0u) {
            plan.boxes.push_back(box);
            plan.boxReaches.push_back(ReachOf(box));
        }
    }
    const bool frames = NeedsFrames(triggers);
    if ((plan.boxes.empty() && !frames) ||
        !FollowActions(actions, cars, plan)) {
        return {};
    }
    if (!plan.carChanges.empty()) {
        for (const RaceCarSetup &setup : plan.setups) {
            plan.carPointHeightOfSetup.push_back(heights[setup.car]);
        }
    }
    plan.resetsBeforeRespawn = true;
    if (frames) {
        std::vector<std::vector<TMUnlimiterParameterChange>> switches(
                triggers.parameterSets.size());
        for (std::size_t set = 0u; set < switches.size(); ++set) {
            if (!used[set]) continue;
            AddBlockSwitches(triggers.parameterSets,
                             triggers.parameterSets[set], 0, switches[set]);
        }
        plan.scripts = BuildRaceScriptPlan(
                triggers, plan.setups, carNames, switches, materials,
                [&](std::size_t set, RaceCarSetup &car) {
                    RaceCarSideEffects effects;
                    std::vector<std::uint32_t> carChanges;
                    std::optional<RaceCarSetup> body;
                    if (actions[set]) {
                        actions[set](car, effects, carChanges, body);
                    }
                    return effects;
                });
        if (plan.scripts == nullptr) return {};
        plan.changesScale |= ScriptsScaleCar(triggers);
        if (AskForClips(triggers) ||
            (triggers.scripts != nullptr && triggers.scripts->SeesClips())) {
            plan.cellSize = cellSize;
            for (const MediaClipTrigger &trigger : triggers.triggers) {
                plan.clips.push_back({ConditionOf(trigger), NoRaceClipBit});
            }
            if (!PlaceTriggers(triggers, plan) ||
                !NumberStartedClips(triggers, plan)) {
                plan.clips.clear();
                plan.clipAtCell.clear();
                plan.cellCount = {0, 0, 0};
            }
        }
    }
    return plan;
}

bool TriggersAreSimulated(const TMUnlimiterClips &triggers) {
    std::vector<bool> used(triggers.triggerGroups.size(), false);
    for (const TMUnlimiterTriggerBlock &block : triggers.triggerBlocks) {
        for (const std::uint32_t group : block.groups) {
            if (group < used.size()) used[group] = true;
        }
    }
    const RaceCarSetup original = AnyRaceCar();
    std::vector<RaceCarModel> cars{{{}, original, nullptr}};
    for (const std::string &name : CarsOfRaceClips(triggers)) {
        cars.push_back({name, original, nullptr});
    }
    const auto simulated = [&](std::uint32_t number) {
        if (number >= triggers.parameterSets.size()) return true;
        RaceCarSetup car = original;
        RaceCarSideEffects effects;
        std::vector<std::uint32_t> carChanges;
        std::optional<RaceCarSetup> body;
        return ApplyParameterSet(triggers.parameterSets,
                                 triggers.parameterSets[number], 0, cars, car,
                                 effects, carChanges, body);
    };
    for (std::size_t index = 0u; index < used.size(); ++index) {
        const TMUnlimiterTriggerGroup &group = triggers.triggerGroups[index];
        if (used[index] &&
            (!simulated(group.enter) ||
             !simulated(group.inside) || !simulated(group.leave))) {
            return false;
        }
    }
    return true;
}

// The effects of a clip with those of the clips it starts in their place. False
// when that depends on more than the clip.
bool AddEffects(const TMUnlimiterClips &clips, const TMUnlimiterClip &clip,
                int nesting, std::vector<TMUnlimiterClipEffect> &out) {
    if (nesting == MaximumNesting) return false;
    bool simulated = true;
    for (const TMUnlimiterClipEffect &effect : clip.effects) {
        if (effect.effect != ETMUnlimiterEffect::StartClip) {
            out.push_back(effect);
            continue;
        }
        if (!(effect.value >= 0.0f) ||
            !(effect.value < static_cast<float>(clips.triggers.size()))) {
            continue;
        }
        const auto number = static_cast<std::uint32_t>(effect.value);
        const auto started = std::find_if(
                clips.clips.begin(), clips.clips.end(),
                [&](const auto &other) { return other.clip == number; });
        if (started == clips.clips.end()) continue;
        simulated &= started->script.empty();
        if (clips.triggers[number].condition != EMediaClipCondition::None) {
            simulated = false;
        } else {
            simulated &= AddEffects(clips, *started, nesting + 1, out);
        }
    }
    return simulated;
}

RaceClipPlan PlanForAnyCar(const TMUnlimiterClips &clips,
                           ETMUnlimiterVersion version) {
    const RaceCarSetup any = AnyRaceCar();
    VehicleSimulationDefinition vehicle;
    vehicle.tuning = any.tuning;
    vehicle.initialParameters.linearSpeedCap = any.linearSpeedCap;
    std::vector<RaceCarChoice> otherCars;
    for (const std::string &name : CarsOfRaceClips(clips)) {
        otherCars.push_back({name, vehicle});
    }
    return BuildRaceClipPlan(clips, version, EMapWorld::TMUnlimiter,
                             {1.0f, 1.0f, 1.0f}, vehicle, {}, otherCars);
}

}  // namespace

bool RaceClipsAreSimulated(const TMUnlimiterClips &clips,
                           ETMUnlimiterVersion version) {
    const RaceCarSetup original{};
    if (!TriggersAreSimulated(clips)) return false;
    for (const TMUnlimiterClip &clip : clips.clips) {
        std::vector<TMUnlimiterClipEffect> effects;
        if (!AddEffects(clips, clip, 0, effects)) return false;
        for (const TMUnlimiterClipEffect &effect : effects) {
            RaceCarSetup car = original;
            GmVec3 speed{0.0f, 0.0f, 0.0f};
            if (!Apply(effect, version, EMapWorld::TMUnlimiter, original, car,
                       speed)) {
                return false;
            }
        }
    }
    // And few enough different cars for a plan, whatever the car's own numbers.
    const RaceClipPlan plan = PlanForAnyCar(clips, version);
    // The size that a trigger or a script gave last holds, but a setup does not
    // tell whether a trigger gave its size again.
    const bool triggersScaleCar = std::any_of(
            plan.setups.begin(), plan.setups.end(),
            [](const RaceCarSetup &car) { return car.scale != 1.0f; });
    if (triggersScaleCar && ScriptsScaleCar(clips)) return false;
    return plan.Active();
}

bool RaceClipsUseMagnets(const TMUnlimiterClips &clips,
                         ETMUnlimiterVersion version) {
    return PlanForAnyCar(clips, version).hasMagnets;
}

bool RaceClipsHaveScripts(const TMUnlimiterClips &clips) {
    return std::any_of(clips.clips.begin(), clips.clips.end(),
                       [](const auto &clip) { return !clip.script.empty(); });
}

bool RaceClipScriptsDependOnPlayer(const TMUnlimiterClips &clips) {
    return std::any_of(clips.clips.begin(), clips.clips.end(),
                       [](const auto &clip) {
                           return !clip.script.empty() &&
                                  CheckClipScript(clip.script) ==
                                          ClipScriptSupport::DependsOnPlayer;
                       });
}

bool RaceClipsNeedEveryFrame(const TMUnlimiterClips &clips) {
    return NeedsFrames(clips);
}

bool RaceClipsChangeTuning(const TMUnlimiterClips &clips) {
    return std::any_of(
            clips.parameterSets.begin(), clips.parameterSets.end(),
            [](const TMUnlimiterParameterSet &set) {
                return std::any_of(
                        set.changes.begin(), set.changes.end(),
                        [](const TMUnlimiterParameterChange &change) {
                            return AsksForTuning(change.parameter);
                        });
            });
}

std::vector<std::string> CarsOfRaceClips(const TMUnlimiterClips &clips) {
    std::vector<std::string> names;
    if (ScriptsChangeCar(clips)) {
        for (const std::string &name : clips.cars) {
            if (std::count(names.begin(), names.end(), name) == 0) {
                names.push_back(name);
            }
        }
        return names;
    }
    for (const TMUnlimiterParameterSet &set : clips.parameterSets) {
        for (const TMUnlimiterParameterChange &change : set.changes) {
            if (change.parameter == ChangeCarParameter &&
                std::count(clips.cars.begin(), clips.cars.end(),
                           change.text) != 0 &&
                std::count(names.begin(), names.end(), change.text) == 0) {
                names.push_back(change.text);
            }
        }
    }
    return names;
}

bool TMUnlimiter1302RunsClipsDifferently(const TMUnlimiterClips &clips) {
    for (const TMUnlimiterClip &clip : clips.clips) {
        for (const TMUnlimiterClipEffect &effect : clip.effects) {
            if ((effect.effect == ETMUnlimiterEffect::SetAirGravity &&
                 effect.value < 0.0f) ||
                effect.effect ==
                        ETMUnlimiterEffect::ScaleYellowBoostDuration) {
                return true;
            }
        }
    }
    return false;
}

bool TMUnlimiter20RunsClipsDifferently(const TMUnlimiterClips &clips) {
    for (const TMUnlimiterClip &clip : clips.clips) {
        for (const TMUnlimiterClipEffect &effect : clip.effects) {
            switch (effect.effect) {
            case ETMUnlimiterEffect::SetAirGravity:
            case ETMUnlimiterEffect::SetGravity:
            case ETMUnlimiterEffect::InvertGravity:
            case ETMUnlimiterEffect::ScaleGravity:
            case ETMUnlimiterEffect::MagnetsFollowSpeed:
                return true;
            default:
                break;
            }
        }
    }
    return false;
}

RaceClipPlan BuildRaceClipPlan(const TMUnlimiterClips &clips,
                               ETMUnlimiterVersion version, EMapWorld world,
                               const GmVec3 &cellSize,
                               const VehicleSimulationDefinition &vehicle,
                               const std::string &vehicleName,
                               const std::vector<RaceCarChoice> &otherCars) {
    RaceClipPlan plan;
    if (!clips.Any() || !(cellSize.x > 0.0f) || !(cellSize.y > 0.0f) ||
        !(cellSize.z > 0.0f)) {
        return plan;
    }
    if (!clips.triggerBlocks.empty() || clips.scripts != nullptr) {
        return TriggerPlan(clips, cellSize, vehicle, vehicleName, otherCars);
    }
    plan.cellSize = cellSize;
    plan.clips.resize(clips.triggers.size());
    for (std::size_t index = 0u; index < clips.triggers.size(); ++index) {
        plan.clips[index].condition = ConditionOf(clips.triggers[index]);
    }
    if (!PlaceTriggers(clips, plan) || !NumberStartedClips(clips, plan)) {
        return {};
    }

    // Only triggers change into another car.
    const std::vector<RaceCarModel> cars{ModelOf(vehicle, vehicleName)};
    const RaceCarSetup &original = cars.front().original;
    std::vector<RaceAction> actions(plan.clips.size());
    for (const TMUnlimiterClip &clip : clips.clips) {
        if (clip.clip >= actions.size() || actions[clip.clip]) continue;
        std::vector<TMUnlimiterClipEffect> changes;
        static_cast<void>(AddEffects(clips, clip, 0, changes));
        actions[clip.clip] = [&original, version, world,
                              changes = std::move(changes)](
                                     RaceCarSetup &car,
                                     RaceCarSideEffects &effects,
                                     std::vector<std::uint32_t> &,
                                     std::optional<RaceCarSetup> &) {
            for (const TMUnlimiterClipEffect &effect : changes) {
                static_cast<void>(
                        Apply(effect, version, world, original, car,
                              effects.addedSpeed));
            }
        };
    }
    if (!FollowActions(actions, cars, plan)) return {};
    for (const TMUnlimiterClip &clip : clips.clips) {
        if (clip.script.empty() || clip.clip >= plan.clips.size()) continue;
        plan.clipScripts.resize(plan.clips.size());
        plan.clipScripts[clip.clip] = {
                static_cast<std::uint32_t>(plan.scriptBytes.size()),
                static_cast<std::uint32_t>(clip.script.size())};
        plan.scriptBytes.insert(plan.scriptBytes.end(), clip.script.begin(),
                                clip.script.end());
        plan.countsDistance |= ClipScriptAsksForDistance(clip.script);
    }
    plan.strongMagnetsOf13 = IsTMUnlimiter13World(world);
    plan.resetsBeforeRespawn = world == EMapWorld::TMUnlimiter20;
    return plan;
}

std::uint64_t RaceClipsFingerprint(const TMUnlimiterClips &clips) {
    std::uint64_t hash = 0xcbf29ce484222325u;  // FNV-1a
    const auto number = [&hash](std::uint64_t value) {
        for (int byte = 0; byte < 8; ++byte) {
            hash = (hash ^ ((value >> (8 * byte)) & 0xffu)) * 0x100000001b3u;
        }
    };
    const auto real = [&number](float value) {
        std::uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        number(bits);
    };
    const auto vector = [&real](const GmVec3 &value) {
        real(value.x);
        real(value.y);
        real(value.z);
    };
    const auto text = [&number](const std::string &value) {
        number(value.size());
        for (const char letter : value) {
            number(static_cast<unsigned char>(letter));
        }
    };
    number(clips.storedInTriggers ? 1u : 0u);
    number(clips.triggers.size());
    for (const MediaClipTrigger &trigger : clips.triggers) {
        number(trigger.cells.size());
        for (const GmNat3 &cell : trigger.cells) {
            number(cell.x);
            number(cell.y);
            number(cell.z);
        }
        number(static_cast<std::uint64_t>(trigger.condition));
        real(trigger.value);
    }
    number(clips.clips.size());
    for (const TMUnlimiterClip &clip : clips.clips) {
        number(clip.clip);
        number(clip.effects.size());
        for (const TMUnlimiterClipEffect &effect : clip.effects) {
            number(static_cast<std::uint64_t>(effect.effect));
            real(effect.value);
            text(effect.blocks);
        }
        // Nothing for maps without scripts, whose numbers stay as they were.
        if (!clip.script.empty()) number(clip.script.size());
        for (const std::uint8_t byte : clip.script) number(byte);
    }
    number(clips.parameterSets.size());
    for (const TMUnlimiterParameterSet &set : clips.parameterSets) {
        number(set.changes.size());
        for (const TMUnlimiterParameterChange &change : set.changes) {
            number(change.parameter);
            number(static_cast<std::uint64_t>(change.operation));
            real(change.value);
            number(change.natural);
            text(change.text);
            number(static_cast<std::uint64_t>(change.curve.interpolation));
            number(change.curve.keys.size());
            for (const ReplayTuningCurveKey &key : change.curve.keys) {
                real(key.position);
                real(key.value);
            }
            number(change.list.size());
            for (const float value : change.list) real(value);
        }
    }
    for (const std::string &name : clips.cars) text(name);
    number(clips.triggerGroups.size());
    for (const TMUnlimiterTriggerGroup &group : clips.triggerGroups) {
        number(static_cast<std::uint64_t>(group.condition));
        real(group.value);
        number(group.enter);
        number(group.inside);
        number(group.leave);
    }
    number(clips.triggerBlocks.size());
    for (const TMUnlimiterTriggerBlock &block : clips.triggerBlocks) {
        for (const std::uint32_t coordinate : block.coordinate) {
            number(coordinate);
        }
        number(block.direction);
        vector(block.change.offset);
        vector(block.change.rotation);
        vector(block.change.scale);
        number(block.groups.size());
        for (const std::uint32_t group : block.groups) number(group);
    }
    return hash != 0u ? hash : 1u;
}
