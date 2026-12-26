#include "engine/game/race_clip_plan.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

namespace {

constexpr float MilliPerUnit = 1000.0f;
constexpr std::size_t MaximumSetups = 4096u;
constexpr std::uint8_t MaximumStartedBits = 64u;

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

bool Same(const GmVec3 &a, const GmVec3 &b) {
    return BitsFromFloat(a.x) == BitsFromFloat(b.x) &&
           BitsFromFloat(a.y) == BitsFromFloat(b.y) &&
           BitsFromFloat(a.z) == BitsFromFloat(b.z);
}

bool Same(const Curve &a, const Curve &b) {
    if (a.has_value() != b.has_value()) return false;
    return !a || std::equal(a->keys.begin(), a->keys.end(), b->keys.begin(),
                            b->keys.end(),
                            [](const auto &x, const auto &y) {
                                return BitsFromFloat(x.value) ==
                                       BitsFromFloat(y.value);
                            });
}

// Every number that an effect can change.
template <typename Visit>
void VisitChangedNumbers(RaceCarSetup &setup, Visit visit) {
    ReplayVehicleTuningDefinition &tuning = setup.tuning;
    visit(setup.linearSpeedCap);
    visit(tuning.engineSpeedNorm);
    visit(tuning.gearedDrive.transmission.reverseSpeedNorm);
    visit(tuning.bodyAirResponse.groundedSolidFeedback1);
    visit(tuning.bodyAirResponse.airborneSolidFeedback1);
    visit(tuning.bodyAirResponse.airborneSolidFeedback0);
    visit(tuning.bodyAirResponse.airTorqueLinearCoef);
    visit(tuning.bodyAirResponse.airTorqueQuadraticCoef);
    visit(tuning.turbo.impulseScaleA);
    visit(tuning.turbo.impulseScaleB);
    visit(tuning.gearedDrive.forwardAccelCapWhenSlipping);
    visit(tuning.gearedDrive.forwardAccelCap);
    visit(tuning.gearedDrive.forceZScale);
    visit(tuning.contactResponse.bodyContactTangentLimitOther);
    visit(tuning.contactResponse.bodyContactTangentLimitMetal);
    visit(tuning.lowSpeedFrictionMagnitude);
    visit(tuning.lowSpeedLinearDamping);
}

bool Same(const RaceCarSetup &a, const RaceCarSetup &b) {
    std::vector<std::uint32_t> left;
    std::vector<std::uint32_t> right;
    RaceCarSetup first = a;
    RaceCarSetup second = b;
    VisitChangedNumbers(first, [&](float value) {
        left.push_back(BitsFromFloat(value));
    });
    VisitChangedNumbers(second, [&](float value) {
        right.push_back(BitsFromFloat(value));
    });
    const ReplayVehicleTuningCurves &x = a.tuning.curves;
    const ReplayVehicleTuningCurves &y = b.tuning.curves;
    return left == right && a.gravityMode == b.gravityMode &&
           Same(a.gravity, b.gravity) &&
           a.tuning.turbo.durationA == b.tuning.turbo.durationA &&
           a.tuning.turbo.durationB == b.tuning.turbo.durationB &&
           Same(x.slipResponseAccelFromSpeed, y.slipResponseAccelFromSpeed) &&
           Same(x.steeringDriveTorqueFromSpeed,
                y.steeringDriveTorqueFromSpeed) &&
           Same(x.maxSideFrictionFromSpeed, y.maxSideFrictionFromSpeed) &&
           Same(x.splashVerticalImpulse, y.splashVerticalImpulse);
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
    constexpr std::uint32_t MaximumCell = 4096u;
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

bool RaceClipPlan::Advance(const GmVec3 &position, float speedKmh,
                           std::uint32_t raceTimeMs,
                           RaceClipProgress &progress) const {
    const auto endCrossing = [&] {
        progress.waited = 0u;
        if (progress.crossing < startDelays.size()) ++progress.crossing;
    };
    const std::int32_t clip = ClipAt(position);
    if (clip == RaceClipProgress::None || clip == progress.lastClip ||
        !ConditionHolds(clips[static_cast<std::size_t>(clip)].condition,
                        speedKmh, raceTimeMs, progress.started)) {
        // Gone again before a frame was drawn.
        if (progress.waited != 0u) endCrossing();
        return false;
    }
    if (progress.crossing < startDelays.size() &&
        progress.waited < startDelays[progress.crossing]) {
        ++progress.waited;
        return false;
    }
    endCrossing();
    const RaceClip &started = clips[static_cast<std::size_t>(clip)];
    progress.lastClip = clip;
    if (started.startedBit != NoRaceClipBit) {
        progress.started |= std::uint64_t{1} << started.startedBit;
    }
    progress.setup = nextSetup[progress.setup * clips.size() +
                               static_cast<std::size_t>(clip)];
    return true;
}

bool RaceClipsAreSimulated(const TMUnlimiterClips &clips,
                           ETMUnlimiterVersion version) {
    const RaceCarSetup original{};
    for (const TMUnlimiterClip &clip : clips.clips) {
        for (const TMUnlimiterClipEffect &effect : clip.effects) {
            RaceCarSetup car = original;
            GmVec3 speed{0.0f, 0.0f, 0.0f};
            if (!Apply(effect, version, original, car, speed)) return false;
        }
    }
    // And few enough different cars for a plan, whatever the car's own numbers.
    RaceCarSetup any{};
    VisitChangedNumbers(any, [](float &number) { number = 1.0f; });
    ReplayTuningCurveDefinition curve;
    curve.keys.push_back({0.0f, 1.0f});
    any.tuning.curves.slipResponseAccelFromSpeed = curve;
    any.tuning.curves.steeringDriveTorqueFromSpeed = curve;
    any.tuning.curves.maxSideFrictionFromSpeed = curve;
    any.tuning.curves.splashVerticalImpulse = curve;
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
    if (clips.clips.empty() || !(cellSize.x > 0.0f) || !(cellSize.y > 0.0f) ||
        !(cellSize.z > 0.0f)) {
        return plan;
    }
    plan.cellSize = cellSize;
    plan.clips.resize(clips.triggers.size());
    for (std::size_t index = 0u; index < clips.triggers.size(); ++index) {
        plan.clips[index].condition = ConditionOf(clips.triggers[index]);
    }
    if (!PlaceTriggers(clips, plan) || !NumberStartedClips(clips, plan)) {
        return {};
    }

    std::vector<const TMUnlimiterClip *> effects(plan.clips.size(), nullptr);
    for (const TMUnlimiterClip &clip : clips.clips) {
        if (clip.clip < effects.size() && effects[clip.clip] == nullptr) {
            effects[clip.clip] = &clip;
        }
    }

    RaceCarSetup original;
    original.tuning = vehicle.tuning;
    original.linearSpeedCap = vehicle.initialParameters.linearSpeedCap;
    plan.setups.push_back(original);
    for (std::size_t setup = 0u; setup < plan.setups.size(); ++setup) {
        for (std::size_t clip = 0u; clip < plan.clips.size(); ++clip) {
            if (effects[clip] == nullptr) {
                plan.nextSetup.push_back(static_cast<std::uint32_t>(setup));
                continue;
            }
            RaceCarSetup car = plan.setups[setup];
            GmVec3 speed{0.0f, 0.0f, 0.0f};
            for (const TMUnlimiterClipEffect &effect :
                 effects[clip]->effects) {
                static_cast<void>(
                        Apply(effect, version, original, car, speed));
            }
            plan.clips[clip].addedSpeed = speed;
            const auto known = std::find_if(
                    plan.setups.begin(), plan.setups.end(),
                    [&](const RaceCarSetup &other) {
                        return Same(car, other);
                    });
            plan.nextSetup.push_back(static_cast<std::uint32_t>(
                    known - plan.setups.begin()));
            if (known == plan.setups.end()) {
                if (plan.setups.size() == MaximumSetups) return {};
                plan.setups.push_back(std::move(car));
            }
        }
    }
    return plan;
}
