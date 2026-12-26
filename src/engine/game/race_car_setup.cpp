#include "engine/game/race_car_setup.h"

#include <algorithm>
#include <cmath>

namespace {

using Curve = std::optional<ReplayTuningCurveDefinition>;

template <typename Value>
struct TuningValue {
    std::uint16_t number;
    Value &(*of)(ReplayVehicleTuningDefinition &tuning);
};

#define TUNING_VALUE(number, member)                                      \
    {number, [](ReplayVehicleTuningDefinition &tuning) -> auto & {         \
         return tuning.member;                                            \
     }}

// The car's numbers by TMUnlimiter 2.0's list of parameters. The mod writes
// into the game's car tuning; each entry is the number kept at that place.
constexpr TuningValue<float> Reals[] = {
        TUNING_VALUE(0, bodyAirResponse.groundedSolidFeedback1),
        TUNING_VALUE(1, bodyAirResponse.airborneSolidFeedback1),
        TUNING_VALUE(3, engineSpeedNorm),
        TUNING_VALUE(4, gearedDrive.transmission.reverseSpeedNorm),
        TUNING_VALUE(5, turbo.impulseScaleA),
        TUNING_VALUE(6, turbo.impulseScaleB),
        TUNING_VALUE(10, gearedDrive.forwardAccelCapWhenSlipping),
        TUNING_VALUE(11, bodyAirResponse.airborneSolidFeedback0),
        TUNING_VALUE(13, gearedDrive.forceZScale),
        TUNING_VALUE(14, contactResponse.bodyContactTangentLimitOther),
        TUNING_VALUE(15, contactResponse.bodyContactTangentLimitMetal),
        TUNING_VALUE(17, lowSpeedFrictionMagnitude),
        TUNING_VALUE(18, lowSpeedLinearDamping),
        TUNING_VALUE(19, gearedDrive.forwardAccelCap),
        TUNING_VALUE(21, bodyAirResponse.airTorqueLinearCoef),
        TUNING_VALUE(22, bodyAirResponse.airTorqueQuadraticCoef),
        TUNING_VALUE(66, suspension.wheelAbsorbFollowCoef),
        TUNING_VALUE(67, suspension.wheelDamperCoef),
        TUNING_VALUE(68, suspension.wheelSpringCoef),
        TUNING_VALUE(69, suspension.damperModulationMinAbsorb),
        TUNING_VALUE(70, suspension.damperModulationMaxAbsorb),
        TUNING_VALUE(71, suspension.wheelRestDamperAbsorb),
        TUNING_VALUE(75, contactResponse.pointImpulseAngularSpeedMax),
        TUNING_VALUE(76, contactResponse.pointImpulseAngularScale),
        TUNING_VALUE(77, contactResponse.pointImpulseAngularYScale),
        TUNING_VALUE(78, bodyAirResponse.slopeAdherence2Max),
        TUNING_VALUE(79, bodyAirResponse.slopeAdherence2Min),
        TUNING_VALUE(80, contactResponse.bodyContactImpulseOther),
        TUNING_VALUE(81, contactResponse.bodyContactImpulseMetal),
        TUNING_VALUE(82, gearedDrive.forwardAccelBase),
        TUNING_VALUE(83, gearedDrive.forwardAccelSpeedCoef),
        TUNING_VALUE(85, bodyAirResponse.solidCenterZHalfExtentScale),
        TUNING_VALUE(86, bodyAirResponse.solidCenterYOffset),
        TUNING_VALUE(87, suspension.wheelStaticSpringScale),
        TUNING_VALUE(92, contactResponse.bodyImpactFeedbackHighThreshold),
        TUNING_VALUE(93, gearedDrive.dirtSlideSideForceScale),
        TUNING_VALUE(94, gearedDrive.dirtSlideGateScale),
        TUNING_VALUE(95, gearedDrive.dirtSlideForwardForceScale),
        TUNING_VALUE(96, gearedDrive.dirtSlideForwardGateScale),
        TUNING_VALUE(101, feedback.surfaceBaseRate),
        TUNING_VALUE(103, contactResponse.wheelImpactFeedbackHighThreshold),
        TUNING_VALUE(104, contactResponse.wheelImpactFeedbackLowThreshold),
        TUNING_VALUE(105, contactResponse.bodyImpactFeedbackLowThreshold),
        TUNING_VALUE(112, contactResponse.specialSolidFeedbackValue),
        TUNING_VALUE(113, bodyAirResponse.solidInertiaBoxSize.x),
        TUNING_VALUE(114, bodyAirResponse.solidInertiaBoxSize.y),
        TUNING_VALUE(115, bodyAirResponse.solidInertiaBoxSize.z),
        TUNING_VALUE(116, bodyAirResponse.solidInertiaMass),
        TUNING_VALUE(118, contactResponse.specialContactImpulseMagnitude),
        TUNING_VALUE(120, bodyAirResponse.slopeAdherence1Max),
        TUNING_VALUE(121, bodyAirResponse.slopeAdherence1Min),
        TUNING_VALUE(122, gearedDrive.speedLimitForce),
        TUNING_VALUE(123, contactResponse.pointImpulseLinearSpeedGrowthLimitSq),
        TUNING_VALUE(125, radiusSteering.lateralFrictionLinear),
        TUNING_VALUE(126, radiusSteering.lateralFrictionQuadratic),
        TUNING_VALUE(127, radiusSteering.angularDampingQuadratic),
        TUNING_VALUE(128, radiusSteering.angularDampingLinear),
        TUNING_VALUE(129, radiusSteering.captureExitSideSpeedMax),
        TUNING_VALUE(131, radiusSteering.slippingFrictionScale),
        TUNING_VALUE(134, radiusSteering.capturedAngleRate),
        TUNING_VALUE(135, radiusSteering.steerAngleFromInputScale),
        TUNING_VALUE(138, radiusSteering.inputSteerRadiusScale),
        TUNING_VALUE(139, radiusSteering.steerTorqueSpeedScale),
        TUNING_VALUE(140, gearedDrive.slipRatioScale),
        TUNING_VALUE(145, slipResponse.rolloverTorqueCap),
        TUNING_VALUE(147, slipResponse.slippingAccelScale),
        TUNING_VALUE(150, gearedDrive.burnout.exitAccelFadeScale),
        TUNING_VALUE(152, gearedDrive.burnout.exitBonusAccelScale),
        TUNING_VALUE(153, gearedDrive.input.airborneInputRise),
        TUNING_VALUE(154, gearedDrive.input.airborneInputFall),
        TUNING_VALUE(155, gearedDrive.forwardAccelCapReverse),
        TUNING_VALUE(156, gearedDrive.forwardAccelCapWhenSlippingReverse),
        TUNING_VALUE(157, gearedDrive.perSlippingWheelAccelScale),
        TUNING_VALUE(158, gearedDrive.burnout.exitSideFrictionScale),
        TUNING_VALUE(159, gearedDrive.burnout.driveFadeScale),
        TUNING_VALUE(160, gearedDrive.burnout.radiusCorrectionSpeedScale),
        TUNING_VALUE(161, gearedDrive.burnout.radiusCorrectionScale),
        TUNING_VALUE(163, gearedDrive.burnout.sideForceFadeScale),
        TUNING_VALUE(165, gearedDrive.burnout.lateralCorrectionScale),
        TUNING_VALUE(166, gearedDrive.burnout.tangentSpeedMax),
        TUNING_VALUE(168, gearedDrive.burnout.radiusMin),
        TUNING_VALUE(170, gearedDrive.input.burnoutHoldInputRise),
        TUNING_VALUE(171, gearedDrive.burnout.exitMinSpeed),
        TUNING_VALUE(172, gearedDrive.burnout.exitSteerGripScale),
        TUNING_VALUE(173, gearedDrive.burnout.angularDampingLinear),
        TUNING_VALUE(174, gearedDrive.burnout.angleReturnQuadratic),
        TUNING_VALUE(175, gearedDrive.burnout.tangentAngularDamping),
        TUNING_VALUE(176, gearedDrive.burnout.angleTorqueScale),
        TUNING_VALUE(177, gearedDrive.burnout.wheelAngularSpeedOverride),
        TUNING_VALUE(179, gearedDrive.currentForceTorqueMin),
        TUNING_VALUE(180, gearedDrive.lowSpeedBSlippingGripScale),
        TUNING_VALUE(182, feedback.forceDivisor),
        TUNING_VALUE(183, gearedDrive.currentTorqueXScale),
        TUNING_VALUE(184, gearedDrive.currentTorqueZScale),
        TUNING_VALUE(185, gearedDrive.burnout.angleLimit),
        TUNING_VALUE(186, gearedDrive.burnout.reverseForceThreshold),
        TUNING_VALUE(187, gearedDrive.burnout.angleLimitNegative),
        TUNING_VALUE(188, gearedDrive.burnout.angleLimitPositive),
        TUNING_VALUE(190, gearedDrive.input.engineInputMaximum),
        TUNING_VALUE(191, gearedDrive.burnout.donutSpeedHigh),
        TUNING_VALUE(193, gearedDrive.burnout.donutSpeedLow),
        TUNING_VALUE(197, gearedDrive.input.groundInputRise),
        TUNING_VALUE(198, gearedDrive.input.transitionInputRise),
        TUNING_VALUE(199, gearedDrive.input.groundInputBrake),
        TUNING_VALUE(200, gearedDrive.input.groundInputFall),
        TUNING_VALUE(202, gearedDrive.input.forwardTransitionSpeedLow),
        TUNING_VALUE(203, gearedDrive.input.reverseTransitionSpeedLow),
        TUNING_VALUE(204, gearedDrive.input.forwardTransitionSpeedHigh),
        TUNING_VALUE(205, gearedDrive.input.reverseTransitionSpeedHigh),
        TUNING_VALUE(206, bodyAirResponse.solidPhysicalMass),
        TUNING_VALUE(207, bodyAirResponse.airControlYSwitchThreshold),
        TUNING_VALUE(208, bodyAirResponse.solidPhysicalResponseCoefB),
        TUNING_VALUE(209, gearedDrive.sideFrictionSlipBlend),
        TUNING_VALUE(210, gearedDrive.slippingSideFrictionScale),
        TUNING_VALUE(215, slipResponse.longitudinalTorqueScale),
        TUNING_VALUE(220, gearedDrive.lateralForceScale),
        TUNING_VALUE(229, radiusSteering.steerAngleLimit),
        TUNING_VALUE(231, gearedDrive.sideForceToDriveTorqueScale),
        TUNING_VALUE(232, gearedDrive.slippingSteerTorqueScale),
        TUNING_VALUE(233, steering.assistFullSpeed),
        TUNING_VALUE(234, gearedDrive.driveSideFrictionSlipBlend),
        TUNING_VALUE(236, visual.wheelSpeedScale),
        TUNING_VALUE(237, visual.wheelSpeedBase),
        TUNING_VALUE(239, steering.slowDownScale),
        TUNING_VALUE(242, steering.slewRate),
        TUNING_VALUE(247, water.angularLinearDamping),
        TUNING_VALUE(248, water.angularSpeedDamping),
        TUNING_VALUE(249, water.splashTotalSpeedThreshold),
        TUNING_VALUE(252, water.buoyancyForce),
        TUNING_VALUE(253, water.splashHorizontalSpeedThreshold),
        TUNING_VALUE(257, contactResponse.wheelContactImpulseOther),
        TUNING_VALUE(258, contactResponse.wheelContactImpulseMetal),
};

constexpr TuningValue<std::uint32_t> Naturals[] = {
        TUNING_VALUE(7, turbo.durationA),
        TUNING_VALUE(8, turbo.durationB),
        TUNING_VALUE(73, bodyAirResponse.airControlMemoryTickWindow),
        TUNING_VALUE(141, slipResponse.slipSlowdownTicks),
        TUNING_VALUE(143, slipResponse.steeringMemoryTicks),
        TUNING_VALUE(144, slipResponse.lateralSlowDownTickWindow),
        TUNING_VALUE(151, gearedDrive.burnout.exitDurationTicks),
        TUNING_VALUE(162, gearedDrive.burnout.durationTicks),
};

constexpr TuningValue<Curve> Curves[] = {
        TUNING_VALUE(9, curves.slipResponseAccelFromSpeed),
        TUNING_VALUE(12, curves.steeringDriveTorqueFromSpeed),
        TUNING_VALUE(16, curves.maxSideFrictionFromSpeed),
        TUNING_VALUE(20, curves.splashVerticalImpulse),
        TUNING_VALUE(72, curves.reverseGearAccelFromSpeed),
        TUNING_VALUE(74, curves.airControlZScale),
        TUNING_VALUE(84, curves.surfaceFeedback),
        TUNING_VALUE(119, curves.lateralContactSlowDownFromSpeed),
        TUNING_VALUE(130, curves.radiusSteeringMaxFrictionFromSpeed),
        TUNING_VALUE(137, curves.radiusSteeringRadiusFromSpeed),
        TUNING_VALUE(146, curves.slipResponseSlippingAccelFromSpeed),
        TUNING_VALUE(164, curves.burnoutLateralSpeedFromRadius),
        TUNING_VALUE(167, curves.burnoutRadiusFromSpeed),
        TUNING_VALUE(169, curves.burnoutRolloverFromSpeed),
        TUNING_VALUE(178, curves.donutRolloverFromSpeed),
        TUNING_VALUE(194, curves.burnoutRolloverLateralFromSpeedRatio),
        TUNING_VALUE(212, curves.suspensionDamperAbsorbModulation),
        TUNING_VALUE(216, curves.rolloverLateralFromSpeed),
        TUNING_VALUE(217, curves.rolloverLateralCoefficientFromAngle),
        TUNING_VALUE(238, curves.steerSlowDownFromSpeed),
        TUNING_VALUE(246, curves.wheelVisualSteerAngleFromSpeed),
        TUNING_VALUE(250, curves.splashHorizontalImpulse),
        TUNING_VALUE(251, curves.waterFrictionFromSpeed),
};

#undef TUNING_VALUE

// The parameters that are not numbers of the car's tuning.
enum Parameter : std::uint16_t {
    SpeedClamp = 2,
    MaximumSpeedForward = 3,
    MaximumSpeedBackward = 4,
    CarScale = 23,
    EnginePitch = 24,
    EngineVolume = 25,
    AddSpeedX = 26,
    AddSpeedY = 27,
    AddSpeedZ = 28,
    ResetEverything = 29,
    DisplayClip = 58,
    ShowBlocks = 59,
    HideBlocks = 60,
    GravityX = 63,
    GravityY = 64,
    GravityZ = 65,
    FirstSoundVolume = 225,
    LastSoundVolume = 228,
    WaterSplash = 254,
    ResetGravityAxes = 259,
    FirstDayTime = 453,
    LastDayTime = 456,
    SetTuningByNumber = 457,
    SetTuningByName = 458,
    ResetTuningNumbers = 460,
    ResetTuning = 461,
    ResetTransform = 462,
    ResetCar = 463,
    DisableFreeWheeling = 464,
    EnableFreeWheeling = 465,
};

// "Reset" has a number of its own for each parameter: 30 to 55 for the first
// ones and 260 to 452 for those from 66 on.
bool ResetBy(std::uint16_t number, std::uint16_t *parameter) {
    if (number >= 30u && number <= 55u) {
        *parameter = static_cast<std::uint16_t>(number - 30u);
        return true;
    }
    if (number >= 260u && number <= 452u) {
        *parameter = static_cast<std::uint16_t>(number - 194u);
        return true;
    }
    return false;
}

// Those that the game copies from the tuning into the car's body; the mod has
// it do so again right after changing one.
bool UpdatesBody(std::uint16_t number) {
    constexpr std::uint16_t Numbers[] = {85u,  86u,  113u, 114u, 115u, 116u,
                                         190u, 206u, 208u, 239u, 240u, 241u};
    return std::find(std::begin(Numbers), std::end(Numbers), number) !=
           std::end(Numbers);
}

template <typename Value, std::size_t Count>
const TuningValue<Value> *Find(const TuningValue<Value> (&values)[Count],
                               std::uint16_t number) {
    const auto found = std::find_if(
            std::begin(values), std::end(values),
            [&](const auto &value) { return value.number == number; });
    return found == std::end(values) ? nullptr : &*found;
}

std::uint32_t Bits(float value) {
    std::uint32_t bits;
    static_assert(sizeof(bits) == sizeof(value), "binary32");
    std::copy_n(reinterpret_cast<const unsigned char *>(&value), sizeof(bits),
                reinterpret_cast<unsigned char *>(&bits));
    return bits;
}

bool Same(const GmVec3 &a, const GmVec3 &b) {
    return Bits(a.x) == Bits(b.x) && Bits(a.y) == Bits(b.y) &&
           Bits(a.z) == Bits(b.z);
}

bool Same(const Curve &a, const Curve &b) {
    if (a.has_value() != b.has_value()) return false;
    return !a ||
           (a->interpolation == b->interpolation &&
            std::equal(a->keys.begin(), a->keys.end(), b->keys.begin(),
                       b->keys.end(), [](const auto &x, const auto &y) {
                           return Bits(x.position) == Bits(y.position) &&
                                  Bits(x.value) == Bits(y.value);
                       }));
}

void Multiply(const Curve &original, float factor, Curve &curve) {
    curve = original;
    if (!curve) return;
    for (ReplayTuningCurveKey &key : curve->keys) key.value *= factor;
}

std::uint32_t Multiply(std::uint32_t original, float factor) {
    const auto product = static_cast<double>(static_cast<float>(original) *
                                             factor);
    // As the low half of a 64-bit conversion.
    if (!(std::fabs(product) < 9.2e18)) return 0u;
    return static_cast<std::uint32_t>(
            static_cast<std::uint64_t>(static_cast<std::int64_t>(product)));
}

float MetresPerSecond(float kilometresPerHour) {
    return static_cast<float>(static_cast<double>(kilometresPerHour) / 3.6);
}

// What `change` does to a parameter that is one number.
void ApplyNumber(const TMUnlimiterParameterChange &change, bool isSpeed,
                 float original, float &number) {
    using Operation = ETMUnlimiterParameterOperation;
    if (change.operation == Operation::Set) {
        number = isSpeed ? MetresPerSecond(change.value) : change.value;
    } else if (change.operation == Operation::Multiply) {
        number = original * change.value;
    }
}

// Gives a parameter its original value. One that no plan changes needs none.
void Reset(std::uint16_t number, const RaceCarSetup &original,
           RaceCarSetup &car) {
    ReplayVehicleTuningDefinition from = original.tuning;
    if (number == SpeedClamp) {
        car.linearSpeedCap = original.linearSpeedCap;
    } else if (number == CarScale) {
        car.scale = original.scale;
    } else if (const auto *real = Find(Reals, number)) {
        real->of(car.tuning) = real->of(from);
    } else if (const auto *natural = Find(Naturals, number)) {
        natural->of(car.tuning) = natural->of(from);
    } else if (const auto *curve = Find(Curves, number)) {
        curve->of(car.tuning) = curve->of(from);
    }
}

}  // namespace

bool SameRaceCar(const RaceCarSetup &a, const RaceCarSetup &b) {
    RaceCarSetup left = a;
    RaceCarSetup right = b;
    const auto same = [&](const auto &entry) {
        return entry.of(left.tuning) == entry.of(right.tuning);
    };
    return a.car == b.car && a.tuningNumber == b.tuningNumber &&
           a.magnets == b.magnets && a.strongMagnets == b.strongMagnets &&
           Same(a.gravity, b.gravity) &&
           Bits(a.linearSpeedCap) == Bits(b.linearSpeedCap) &&
           Bits(a.scale) == Bits(b.scale) &&
           std::all_of(std::begin(Reals), std::end(Reals),
                       [&](const auto &entry) {
                           return Bits(entry.of(left.tuning)) ==
                                  Bits(entry.of(right.tuning));
                       }) &&
           std::all_of(std::begin(Naturals), std::end(Naturals), same) &&
           std::all_of(std::begin(Curves), std::end(Curves),
                       [&](const auto &entry) {
                           return Same(entry.of(left.tuning),
                                       entry.of(right.tuning));
                       });
}

RaceCarSetup AnyRaceCar() {
    RaceCarSetup car;
    car.linearSpeedCap = 1.0f;
    for (const auto &entry : Reals) entry.of(car.tuning) = 1.0f;
    for (const auto &entry : Naturals) entry.of(car.tuning) = 1u;
    ReplayTuningCurveDefinition curve;
    curve.keys.push_back({0.0f, 1.0f});
    for (const auto &entry : Curves) entry.of(car.tuning) = curve;
    return car;
}

bool ApplyParameter(const TMUnlimiterParameterChange &change,
                    const std::vector<RaceCarModel> &cars, RaceCarSetup &car,
                    RaceCarSideEffects &effects,
                    std::vector<std::uint32_t> &carChanges) {
    using Operation = ETMUnlimiterParameterOperation;
    const std::uint16_t number = change.parameter;
    // The values of the tuning in use are what resets and factors start from.
    RaceCarSetup original = cars[car.car].original;
    if (car.tuningNumber != 0u) {
        original.tuning = cars[car.car].tunings->tunings[car.tuningNumber - 1u]
                                  .tuning;
        original.tuningNumber = car.tuningNumber;
    }
    ReplayVehicleTuningDefinition from = original.tuning;
    const auto useTuning = [&](std::size_t index) {
        const VehicleTuningSet *set = cars[car.car].tunings.get();
        if (set == nullptr || index >= set->tunings.size()) return;
        car.tuning = set->tunings[index].tuning;
        car.tuningNumber = index == set->active
                ? 0u
                : static_cast<std::uint32_t>(index) + 1u;
        effects.updatesBody = true;
    };
    // The new car comes as it is made; only the map's gravity stays.
    const auto changeTo = [&](std::uint32_t model) {
        if (model == car.car) return;
        const GmVec3 gravity = car.gravity;
        car = cars[model].original;
        car.car = model;
        car.gravity = gravity;
        carChanges.push_back(model);
        effects.updatesBody = true;
        effects.freeWheeling = ERaceCarFreeWheeling::Stays;
    };

    std::uint16_t parameter = 0u;
    if (ResetBy(number, &parameter)) {
        if (change.operation == Operation::None) {
            Reset(parameter, original, car);
            effects.updatesBody |= UpdatesBody(parameter);
        }
        return true;
    }
    effects.updatesBody |= UpdatesBody(number) &&
                           change.operation != Operation::None;
    if (const auto *real = Find(Reals, number)) {
        ApplyNumber(change,
                    number == MaximumSpeedForward ||
                            number == MaximumSpeedBackward,
                    real->of(from), real->of(car.tuning));
        return true;
    }
    if (const auto *natural = Find(Naturals, number)) {
        std::uint32_t &value = natural->of(car.tuning);
        if (change.operation == Operation::Set) value = change.natural;
        if (change.operation == Operation::Multiply) {
            value = Multiply(natural->of(from), change.value);
        }
        return true;
    }
    if (const auto *curve = Find(Curves, number)) {
        if (change.operation == Operation::Set) {
            curve->of(car.tuning) = change.curve;
        }
        if (change.operation == Operation::Multiply) {
            Multiply(curve->of(from), change.value, curve->of(car.tuning));
        }
        return true;
    }

    switch (number) {
    case SpeedClamp:
        ApplyNumber(change, true, original.linearSpeedCap, car.linearSpeedCap);
        return true;
    case CarScale:
        if (change.operation != Operation::None) car.scale = change.value;
        return true;
    case AddSpeedX:
    case AddSpeedY:
    case AddSpeedZ:
        if (change.operation == Operation::None) {
            GmVec3 &added = effects.addedSpeed;
            (number == AddSpeedX   ? added.x
             : number == AddSpeedY ? added.y
                                   : added.z) += change.value;
        }
        return true;
    case GravityX:
    case GravityY:
    case GravityZ:
        if (change.operation == Operation::Set) {
            (number == GravityX   ? car.gravity.x
             : number == GravityY ? car.gravity.y
                                  : car.gravity.z) = change.value;
        }
        return true;
    case ResetEverything:
        if (change.operation == Operation::None) {
            changeTo(0u);
            car = cars.front().original;
            effects.updatesBody = true;
        }
        return true;
    case ResetGravityAxes:
        if (change.operation == Operation::None) car.gravity = original.gravity;
        return true;
    case ResetCar:
        if (change.operation == Operation::None) {
            changeTo(0u);
            const RaceCarSetup &first = cars.front().original;
            car.tuning = first.tuning;
            car.tuningNumber = 0u;
            car.linearSpeedCap = first.linearSpeedCap;
            car.scale = first.scale;
            effects.updatesBody = true;
        }
        return true;
    case ResetTuningNumbers:
        if (change.operation == Operation::None) {
            car.tuning = original.tuning;
            effects.updatesBody = true;
        }
        return true;
    case ResetTuning:
        if (change.operation == Operation::None) {
            car.tuning = cars[car.car].original.tuning;
            car.tuningNumber = 0u;
            effects.updatesBody = true;
        }
        return true;
    case SetTuningByNumber:
        if (change.operation == Operation::None) useTuning(change.natural);
        return true;
    case SetTuningByName:
        if (change.operation == Operation::None &&
            cars[car.car].tunings != nullptr) {
            const auto &tunings = cars[car.car].tunings->tunings;
            const auto named = std::find_if(
                    tunings.begin(), tunings.end(), [&](const auto &tuning) {
                        return tuning.name == change.text;
                    });
            useTuning(static_cast<std::size_t>(named - tunings.begin()));
        }
        return true;
    case ResetTransform:
        if (change.operation == Operation::None) changeTo(0u);
        return true;
    case ChangeCarParameter:
        if (change.operation == Operation::None) {
            // A name that is not among the map's cars does nothing.
            for (std::uint32_t model = 0u; model < cars.size(); ++model) {
                if (cars[model].name == change.text) {
                    changeTo(model);
                    break;
                }
            }
        }
        return true;
    case DisableFreeWheeling:
    case EnableFreeWheeling:
        if (change.operation == Operation::None) {
            effects.freeWheeling = number == EnableFreeWheeling
                    ? ERaceCarFreeWheeling::Starts
                    : ERaceCarFreeWheeling::Ends;
        }
        return true;
    // Only seen or heard.
    case EnginePitch:
    case EngineVolume:
    case DisplayClip:
    case ShowBlocks:
    case HideBlocks:
    case WaterSplash:
        return true;
    default:
        return (number >= FirstSoundVolume && number <= LastSoundVolume) ||
               (number >= FirstDayTime && number <= LastDayTime);
    }
}
