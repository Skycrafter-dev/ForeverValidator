#include "engine/game/race_clip_plan.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <utility>

#include "engine/game/game_ctn_block.h"
#include "engine/scene/tmunlimiter_placement.h"

namespace {

constexpr float MilliPerUnit = 1000.0f;
constexpr std::size_t MaximumSetups = 4096u;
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

std::int32_t BoostMilliseconds(float seconds) {
    const double value = static_cast<double>(std::max(seconds, 0.0f) *
                                             MilliPerUnit);
    // As the low half of a 64-bit conversion.
    if (!(value < 9.2e18)) return 0;
    return static_cast<std::int32_t>(static_cast<std::uint32_t>(
            static_cast<std::uint64_t>(static_cast<std::int64_t>(value))));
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
           const RaceCarSetup &original, RaceCarSetup &car,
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
        const auto duration =
                static_cast<std::uint32_t>(BoostMilliseconds(seconds));
        if (swapped) {
            turbo.impulseScaleB = FloatFromBits(duration);
        } else {
            turbo.durationA = duration;
        }
    };
    const auto resetGravityAxes = [&] {
        car.gravity = original.gravity;
    };

    switch (change.effect) {
    case Effect::SetAirGravity:
        if (value == 0.0f) return true;
        body.groundedSolidFeedback1 =
                std::copysign(fromBody.groundedSolidFeedback1, value);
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
    case Effect::SetMaximumSpeedForward: {
        const float speed = value / MilliPerUnit * original.linearSpeedCap;
        car.linearSpeedCap =
                value > MilliPerUnit ? speed : original.linearSpeedCap;
        tuning.engineSpeedNorm = speed;
        return true;
    }
    case Effect::SetMaximumSpeedBackward:
        drive.transmission.reverseSpeedNorm =
                value / MilliPerUnit *
                from.gearedDrive.transmission.reverseSpeedNorm;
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
        turbo.durationB = static_cast<std::uint32_t>(BoostMilliseconds(value));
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
        const ERaceGravity mode = car.gravityMode;
        car = original;
        car.gravity = gravity;
        car.gravityMode = mode;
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

    case Effect::MagnetsOff:
        resetGravityAxes();
        car.gravityMode = ERaceGravity::Fixed;
        return true;

    case Effect::ScaleGravity:
        body.groundedSolidFeedback1 = fromBody.groundedSolidFeedback1 * value;
        body.airborneSolidFeedback1 = fromBody.airborneSolidFeedback1 * value;
        return true;
    case Effect::ScaleYellowBoost:
        turbo.impulseScaleA = fromTurbo.impulseScaleA * value;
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

    case Effect::SetCarScale:
        return value == 1.0f;
    case Effect::ResetCarScale:
        return true;

    case Effect::StartClip:
    case Effect::StartAndShowClip:
    case Effect::AddScript:
    case Effect::RemoveScript:
    case Effect::MagnetsFollowSpeed:
    case Effect::BlocksWithoutCollision:
    case Effect::BlocksWithCollision:
    case Effect::ScaleMaximumSpeedForward:
    case Effect::ScaleMaximumSpeedBackward:
    case Effect::ScaleRedBoost:
    case Effect::ScaleYellowBoostDuration:
    case Effect::ScaleRedBoostDuration:
    case Effect::ScaleBodyFriction:
    case Effect::ScaleIdling:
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

std::int32_t CellOf(float position, float size) {
    const float cell = position / size;
    // Far outside every map, and not a number.
    if (!(std::fabs(cell) < 1.0e6f)) return -1;
    return static_cast<std::int32_t>(cell);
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
    for (std::size_t index = 0u; index < clips.triggers.size(); ++index) {
        const MediaClipTrigger &trigger = clips.triggers[index];
        if (!AsksForClip(trigger.condition)) continue;
        const float value = trigger.value;
        // A clip that does not exist never started.
        if (!(value > -1.0f) ||
            !(value < static_cast<float>(clips.triggers.size()))) {
            continue;
        }
        RaceClip &asked = plan.clips[static_cast<std::size_t>(value)];
        if (asked.startedBit == NoRaceClipBit) {
            if (used == MaximumStartedBits) return false;
            asked.startedBit = used++;
        }
        plan.clips[index].condition.startedBit = asked.startedBit;
    }
    return true;
}

bool ConditionHolds(const RaceClipCondition &condition, float speedKmh,
                    std::uint32_t raceTimeMs, std::uint64_t started) {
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

}  // namespace

std::int32_t RaceClipPlan::ClipAt(const GmVec3 &position) const {
    const std::int32_t x = CellOf(position.x, cellSize.x) - firstCell.x;
    const std::int32_t y = CellOf(position.y, cellSize.y) - firstCell.y;
    const std::int32_t z = CellOf(position.z, cellSize.z) - firstCell.z;
    if (x < 0 || y < 0 || z < 0 || x >= cellCount.x || y >= cellCount.y ||
        z >= cellCount.z) {
        return RaceClipProgress::None;
    }
    return clipAtCell[(static_cast<std::size_t>(y) *
                               static_cast<std::size_t>(cellCount.z) +
                       static_cast<std::size_t>(z)) *
                              static_cast<std::size_t>(cellCount.x) +
                      static_cast<std::size_t>(x)];
}

void RaceClipPlan::EndCrossing(RaceClipProgress &progress) const {
    progress.waited = 0u;
    if (progress.crossing < startDelays.size()) ++progress.crossing;
}

// Whether what is due for the car has to wait for the next frame.
bool RaceClipPlan::WaitForFrame(RaceClipProgress &progress) const {
    if (progress.crossing < startDelays.size() &&
        progress.waited < startDelays[progress.crossing]) {
        ++progress.waited;
        return true;
    }
    EndCrossing(progress);
    return false;
}

void RaceClipPlan::Run(std::uint32_t action, RaceClipProgress &progress,
                       GmVec3 &speed, RaceCarUpdate &update) const {
    const RaceCarSideEffects &effects = sideEffects[action];
    speed.x += effects.addedSpeed.x;
    speed.y += effects.addedSpeed.y;
    speed.z += effects.addedSpeed.z;
    update.body = update.body || effects.updatesBody;
    const std::uint32_t before = progress.setup;
    progress.setup = nextSetup[before * sideEffects.size() + action];
    update.setup = update.setup || progress.setup != before;
}

RaceCarUpdate RaceClipPlan::AdvanceClips(const GmVec3 &position, float speedKmh,
                                         std::uint32_t raceTimeMs,
                                         RaceClipProgress &progress,
                                         GmVec3 &speed) const {
    RaceCarUpdate update;
    const std::int32_t clip = ClipAt(position);
    if (clip == RaceClipProgress::None || clip == progress.lastClip ||
        !ConditionHolds(clips[static_cast<std::size_t>(clip)].condition,
                        speedKmh, raceTimeMs, progress.started)) {
        // Gone again before a frame was drawn.
        if (progress.waited != 0u) EndCrossing(progress);
        return update;
    }
    if (WaitForFrame(progress)) return update;
    const RaceClip &started = clips[static_cast<std::size_t>(clip)];
    progress.lastClip = clip;
    if (started.startedBit != NoRaceClipBit) {
        progress.started |= std::uint64_t{1} << started.startedBit;
    }
    Run(static_cast<std::uint32_t>(clip), progress, speed, update);
    return update;
}

RaceCarUpdate RaceClipPlan::AdvanceTriggers(const GmIso4 &car, float speedKmh,
                                            std::uint32_t raceTimeMs,
                                            RaceClipProgress &progress,
                                            GmVec3 &speed) const {
    GmVec3 point{0.0f, carPointHeight, 0.0f};
    point.Mult(car);
    const auto holds = [&](const RaceTriggerGroup &group) {
        return ConditionHolds(group.condition, speedKmh, raceTimeMs, 0u);
    };
    RaceClipProgress after = progress;
    GmVec3 afterSpeed = speed;
    RaceCarUpdate update;
    std::uint64_t in = 0u;
    const auto run = [&](std::uint32_t action) {
        if (action != RaceTriggerGroup::NoAction) {
            Run(action, after, afterSpeed, update);
        }
    };
    for (const RaceTriggerBox &box : boxes) {
        GmVec3 local = point;
        local.MultInverse(box.location);
        if (!(std::fabs(local.x - box.center.x) <= box.halfSize.x) ||
            !(std::fabs(local.y - box.center.y) <= box.halfSize.y) ||
            !(std::fabs(local.z - box.center.z) <= box.halfSize.z)) {
            continue;
        }
        for (std::uint32_t index = 0u; index < box.groupCount; ++index) {
            const std::uint32_t number = boxGroups[box.firstGroup + index];
            const RaceTriggerGroup &group = groups[number];
            if (!holds(group)) continue;
            const std::uint64_t bit = std::uint64_t{1} << number;
            in |= bit;
            run((after.started & bit) != 0u ? group.inside : group.enter);
            after.started |= bit;
        }
    }
    for (std::size_t number = 0u; after.started != in; ++number) {
        const std::uint64_t bit = std::uint64_t{1} << number;
        if ((after.started & bit) == 0u || (in & bit) != 0u) continue;
        after.started &= ~bit;
        if (holds(groups[number])) run(groups[number].leave);
    }
    const bool moved = afterSpeed.x != speed.x || afterSpeed.y != speed.y ||
                       afterSpeed.z != speed.z;
    if (!moved && !update.setup && !update.body &&
        after.started == progress.started) {
        if (progress.waited != 0u) EndCrossing(progress);
        return {};
    }
    if (WaitForFrame(progress)) return {};
    after.crossing = progress.crossing;
    after.waited = progress.waited;
    progress = after;
    speed = afterSpeed;
    return update;
}

RaceCarUpdate RaceClipPlan::Advance(const GmIso4 &car, float speedKmh,
                                    std::uint32_t raceTimeMs,
                                    RaceClipProgress &progress,
                                    GmVec3 &speed) const {
    return boxes.empty()
            ? AdvanceClips(car.translation, speedKmh, raceTimeMs, progress,
                           speed)
            : AdvanceTriggers(car, speedKmh, raceTimeMs, progress, speed);
}

namespace {

// The changes of a set with those of the sets it runs by name.
constexpr int MaximumNesting = 8;
constexpr std::uint16_t RunParameterSet = 56u;

bool ApplyParameterSet(const std::vector<TMUnlimiterParameterSet> &sets,
                       const TMUnlimiterParameterSet &set, int nesting,
                       const RaceCarSetup &original, RaceCarSetup &car,
                       RaceCarSideEffects &effects) {
    if (nesting == MaximumNesting) return false;
    bool simulated = true;
    for (const TMUnlimiterParameterChange &change : set.changes) {
        if (change.parameter != RunParameterSet) {
            simulated &= ApplyParameter(change, original, car, effects);
            continue;
        }
        const auto named = std::find_if(
                sets.begin(), sets.end(),
                [&](const auto &other) { return other.name == change.text; });
        if (change.operation == ETMUnlimiterParameterOperation::None &&
            named != sets.end()) {
            simulated &= ApplyParameterSet(sets, *named, nesting + 1, original,
                                           car, effects);
        }
    }
    return simulated;
}

// An action of a plan: what it does to a car.
using RaceAction = 
        std::function<void(RaceCarSetup &car, RaceCarSideEffects &effects)>;

// Follows every action from every setup it can meet. False with too many.
bool FollowActions(const std::vector<RaceAction> &actions,
                   const VehicleSimulationDefinition &vehicle,
                   RaceClipPlan &plan) {
    RaceCarSetup original;
    original.tuning = vehicle.tuning;
    original.linearSpeedCap = vehicle.initialParameters.linearSpeedCap;
    plan.setups.push_back(original);
    plan.sideEffects.resize(actions.size());
    for (std::size_t setup = 0u; setup < plan.setups.size(); ++setup) {
        for (std::size_t action = 0u; action < actions.size(); ++action) {
            if (!actions[action]) {
                plan.nextSetup.push_back(static_cast<std::uint32_t>(setup));
                continue;
            }
            RaceCarSetup car = plan.setups[setup];
            RaceCarSideEffects effects;
            actions[action](car, effects);
            plan.sideEffects[action] = effects;
            const auto known = std::find_if(
                    plan.setups.begin(), plan.setups.end(),
                    [&](const RaceCarSetup &other) {
                        return SameRaceCar(car, other);
                    });
            plan.nextSetup.push_back(static_cast<std::uint32_t>(
                    known - plan.setups.begin()));
            if (known == plan.setups.end()) {
                if (plan.setups.size() == MaximumSetups) return false;
                plan.setups.push_back(std::move(car));
            }
        }
    }
    return true;
}

// Half the height of a box around the car's collision shapes, each with its
// middle at the car's origin: the mod tests this point against the triggers.
float CarPointHeight(const VehicleCollisionModelDefinition &model) {
    float low = 0.0f;
    float high = 0.0f;
    for (const VehicleCollisionShapeEntry &entry : model.ShapesInArchiveOrder()) {
        const GmBoxAligned &bounds = entry.shape.localBounds;
        low = std::min(low, bounds.center.y - bounds.halfExtents.y);
        high = std::max(high, bounds.center.y + bounds.halfExtents.y);
    }
    return (high - low) * 0.5f;
}

RaceClipPlan TriggerPlan(const TMUnlimiterClips &triggers,
                         const GmVec3 &cellSize,
                         const VehicleSimulationDefinition &vehicle) {
    RaceClipPlan plan;
    if (triggers.triggerGroups.size() > MaximumStartedBits) return {};
    plan.carPointHeight = CarPointHeight(vehicle.collisionModel);
    RaceCarSetup original;
    original.tuning = vehicle.tuning;
    original.linearSpeedCap = vehicle.initialParameters.linearSpeedCap;

    // One action for each parameter set.
    std::vector<RaceAction> actions;
    for (const TMUnlimiterParameterSet &set : triggers.parameterSets) {
        actions.push_back([&](RaceCarSetup &car, RaceCarSideEffects &effects) {
            static_cast<void>(ApplyParameterSet(triggers.parameterSets, set, 0,
                                                original, car, effects));
        });
    }
    const auto action = [&](std::uint32_t set) {
        return set < actions.size() ? set : RaceTriggerGroup::NoAction;
    };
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
        ApplyTMUnlimiterChange(block.change, direction, box.location);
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
        if (box.groupCount != 0u) plan.boxes.push_back(box);
    }
    if (plan.boxes.empty() || !FollowActions(actions, vehicle, plan)) return {};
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
    const auto simulated = [&](std::uint32_t number, bool everyFrame) {
        if (number >= triggers.parameterSets.size()) return true;
        RaceCarSetup car = original;
        RaceCarSideEffects effects;
        return ApplyParameterSet(triggers.parameterSets,
                                 triggers.parameterSets[number], 0, original,
                                 car, effects) &&
               // A push in every frame depends on how many are drawn.
               (!everyFrame ||
                (effects.addedSpeed.x == 0.0f &&
                 effects.addedSpeed.y == 0.0f && effects.addedSpeed.z == 0.0f));
    };
    for (std::size_t index = 0u; index < used.size(); ++index) {
        const TMUnlimiterTriggerGroup &group = triggers.triggerGroups[index];
        if (used[index] &&
            (AsksForClip(group.condition) || !simulated(group.enter, false) ||
             !simulated(group.inside, true) || !simulated(group.leave, false))) {
            return false;
        }
    }
    return true;
}

}  // namespace

bool RaceClipsAreSimulated(const TMUnlimiterClips &clips,
                           ETMUnlimiterVersion version) {
    const RaceCarSetup original{};
    if (!TriggersAreSimulated(clips)) return false;
    for (const TMUnlimiterClip &clip : clips.clips) {
        for (const TMUnlimiterClipEffect &effect : clip.effects) {
            RaceCarSetup car = original;
            GmVec3 speed{0.0f, 0.0f, 0.0f};
            if (!Apply(effect, version, original, car, speed)) return false;
        }
    }
    // And few enough different cars for a plan, whatever the car's own numbers.
    const RaceCarSetup any = AnyRaceCar();
    VehicleSimulationDefinition vehicle;
    vehicle.tuning = any.tuning;
    vehicle.initialParameters.linearSpeedCap = any.linearSpeedCap;
    return BuildRaceClipPlan(clips, version, {1.0f, 1.0f, 1.0f}, vehicle)
            .Active();
}

RaceClipPlan BuildRaceClipPlan(const TMUnlimiterClips &clips,
                               ETMUnlimiterVersion version,
                               const GmVec3 &cellSize,
                               const VehicleSimulationDefinition &vehicle) {
    RaceClipPlan plan;
    if (!clips.Any() || !(cellSize.x > 0.0f) || !(cellSize.y > 0.0f) ||
        !(cellSize.z > 0.0f)) {
        return plan;
    }
    if (!clips.triggerBlocks.empty()) {
        return TriggerPlan(clips, cellSize, vehicle);
    }
    plan.cellSize = cellSize;
    plan.clips.resize(clips.triggers.size());
    for (std::size_t index = 0u; index < clips.triggers.size(); ++index) {
        plan.clips[index].condition = ConditionOf(clips.triggers[index]);
    }
    if (!PlaceTriggers(clips, plan) || !NumberStartedClips(clips, plan)) {
        return {};
    }

    RaceCarSetup original;
    original.tuning = vehicle.tuning;
    original.linearSpeedCap = vehicle.initialParameters.linearSpeedCap;
    std::vector<RaceAction> actions(plan.clips.size());
    for (const TMUnlimiterClip &clip : clips.clips) {
        if (clip.clip >= actions.size() || actions[clip.clip]) continue;
        actions[clip.clip] = [&](RaceCarSetup &car, RaceCarSideEffects &effects) {
            for (const TMUnlimiterClipEffect &effect : clip.effects) {
                static_cast<void>(
                        Apply(effect, version, original, car,
                              effects.addedSpeed));
            }
        };
    }
    if (!FollowActions(actions, vehicle, plan)) return {};
    return plan;
}
