#include "engine/game/race_car_setup.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>

#include "engine/physics/geometry/plug_surface.h"

namespace {

using Curve = std::optional<ReplayTuningCurveDefinition>;

template <typename Value>
struct TuningValue {
    std::uint16_t number;
    std::uint16_t offset;  // in the game's tuning
    Value &(*of)(ReplayVehicleTuningDefinition &tuning);
};

#define TUNING_VALUE(number, offset, member)                      \
    {number, offset,                                               \
     [](ReplayVehicleTuningDefinition &tuning) -> auto & {         \
         return tuning.member;                                     \
     }}

// The car's numbers by TMUnlimiter 2.0's list of parameters. The mod writes
// into the game's car tuning; each entry is the number kept at that place.
constexpr TuningValue<float> Reals[] = {
        TUNING_VALUE(0, 0x160, bodyAirResponse.groundedSolidFeedback1),
        TUNING_VALUE(1, 0x164, bodyAirResponse.airborneSolidFeedback1),
        TUNING_VALUE(3, 0x2c, engineSpeedNorm),
        TUNING_VALUE(4, 0x30, gearedDrive.transmission.reverseSpeedNorm),
        TUNING_VALUE(5, 0xf0, turbo.impulseScaleA),
        TUNING_VALUE(6, 0xf4, turbo.impulseScaleB),
        TUNING_VALUE(10, 0x48, gearedDrive.forwardAccelCapWhenSlipping),
        TUNING_VALUE(11, 0x154, bodyAirResponse.airborneSolidFeedback0),
        TUNING_VALUE(13, 0x64, gearedDrive.forceZScale),
        TUNING_VALUE(14, 0x170, contactResponse.bodyContactTangentLimitOther),
        TUNING_VALUE(15, 0x174, contactResponse.bodyContactTangentLimitMetal),
        TUNING_VALUE(17, 0x58, lowSpeedFrictionMagnitude),
        TUNING_VALUE(18, 0x5c, lowSpeedLinearDamping),
        TUNING_VALUE(19, 0x4c, gearedDrive.forwardAccelCap),
        TUNING_VALUE(21, 0x158, bodyAirResponse.airTorqueLinearCoef),
        TUNING_VALUE(22, 0x15c, bodyAirResponse.airTorqueQuadraticCoef),
        TUNING_VALUE(66, 0x194, suspension.wheelAbsorbFollowCoef),
        TUNING_VALUE(67, 0x118, suspension.wheelDamperCoef),
        TUNING_VALUE(68, 0x114, suspension.wheelSpringCoef),
        TUNING_VALUE(69, 0x120, suspension.damperModulationMinAbsorb),
        TUNING_VALUE(70, 0x11c, suspension.damperModulationMaxAbsorb),
        TUNING_VALUE(71, 0x124, suspension.wheelRestDamperAbsorb),
        TUNING_VALUE(75, 0x14c, contactResponse.pointImpulseAngularSpeedMax),
        TUNING_VALUE(76, 0xec, contactResponse.pointImpulseAngularScale),
        TUNING_VALUE(77, 0xe8, contactResponse.pointImpulseAngularYScale),
        TUNING_VALUE(78, 0xe0, bodyAirResponse.slopeAdherence2Max),
        TUNING_VALUE(79, 0xdc, bodyAirResponse.slopeAdherence2Min),
        TUNING_VALUE(80, 0x17c, contactResponse.bodyContactImpulseOther),
        TUNING_VALUE(81, 0x178, contactResponse.bodyContactImpulseMetal),
        TUNING_VALUE(82, 0x40, gearedDrive.forwardAccelBase),
        TUNING_VALUE(83, 0x44, gearedDrive.forwardAccelSpeedCoef),
        TUNING_VALUE(85, 0x144, bodyAirResponse.solidCenterZHalfExtentScale),
        TUNING_VALUE(86, 0x148, bodyAirResponse.solidCenterYOffset),
        TUNING_VALUE(87, 0x128, suspension.wheelStaticSpringScale),
        TUNING_VALUE(90, 0x1d8, radiusSteering.steerAngleLimit),
        TUNING_VALUE(92, 0x28, contactResponse.bodyImpactFeedbackHighThreshold),
        TUNING_VALUE(93, 0x33c, gearedDrive.dirtSlideSideForceScale),
        TUNING_VALUE(94, 0x340, gearedDrive.dirtSlideGateScale),
        TUNING_VALUE(95, 0x344, gearedDrive.dirtSlideForwardForceScale),
        TUNING_VALUE(96, 0x348, gearedDrive.dirtSlideForwardGateScale),
        TUNING_VALUE(101, 0x384, feedback.surfaceBaseRate),
        TUNING_VALUE(103, 0x398, contactResponse.wheelImpactFeedbackHighThreshold),
        TUNING_VALUE(104, 0x39c, contactResponse.wheelImpactFeedbackLowThreshold),
        TUNING_VALUE(105, 0x3a0, contactResponse.bodyImpactFeedbackLowThreshold),
        TUNING_VALUE(112, 0x108, contactResponse.specialSolidFeedbackValue),
        TUNING_VALUE(113, 0x138, bodyAirResponse.solidInertiaBoxSize.x),
        TUNING_VALUE(114, 0x13c, bodyAirResponse.solidInertiaBoxSize.y),
        TUNING_VALUE(115, 0x140, bodyAirResponse.solidInertiaBoxSize.z),
        TUNING_VALUE(116, 0x134, bodyAirResponse.solidInertiaMass),
        TUNING_VALUE(118, 0x104, contactResponse.specialContactImpulseMagnitude),
        TUNING_VALUE(120, 0xd8, bodyAirResponse.slopeAdherence1Max),
        TUNING_VALUE(121, 0xd4, bodyAirResponse.slopeAdherence1Min),
        TUNING_VALUE(122, 0x60, gearedDrive.speedLimitForce),
        TUNING_VALUE(123, 0x150, contactResponse.pointImpulseLinearSpeedGrowthLimitSq),
        TUNING_VALUE(125, 0x1a8, radiusSteering.lateralFrictionLinear),
        TUNING_VALUE(126, 0x1ac, radiusSteering.lateralFrictionQuadratic),
        TUNING_VALUE(127, 0x1a4, radiusSteering.angularDampingQuadratic),
        TUNING_VALUE(128, 0x1a0, radiusSteering.angularDampingLinear),
        TUNING_VALUE(129, 0x1b0, radiusSteering.captureExitSideSpeedMax),
        TUNING_VALUE(131, 0x1c0, radiusSteering.slippingFrictionScale),
        TUNING_VALUE(134, 0x1cc, radiusSteering.capturedAngleRate),
        TUNING_VALUE(135, 0x1dc, radiusSteering.steerAngleFromInputScale),
        TUNING_VALUE(136, 0x1d0, radiusSteering.capturedAngleRadiusScale),
        TUNING_VALUE(138, 0x1b8, radiusSteering.inputSteerRadiusScale),
        TUNING_VALUE(139, 0x19c, radiusSteering.steerTorqueSpeedScale),
        TUNING_VALUE(140, 0x200, gearedDrive.slipRatioScale),
        TUNING_VALUE(145, 0x1f4, slipResponse.rolloverTorqueCap),
        TUNING_VALUE(147, 0x1e4, slipResponse.slippingAccelScale),
        TUNING_VALUE(150, 0x2ac, gearedDrive.burnout.exitAccelFadeScale),
        TUNING_VALUE(152, 0x2b8, gearedDrive.burnout.exitBonusAccelScale),
        TUNING_VALUE(153, 0x2f0, gearedDrive.input.airborneInputRise),
        TUNING_VALUE(154, 0x2f4, gearedDrive.input.airborneInputFall),
        TUNING_VALUE(155, 0x24c, gearedDrive.forwardAccelCapReverse),
        TUNING_VALUE(156, 0x248, gearedDrive.forwardAccelCapWhenSlippingReverse),
        TUNING_VALUE(157, 0x240, gearedDrive.perSlippingWheelAccelScale),
        TUNING_VALUE(158, 0x2c0, gearedDrive.burnout.exitSideFrictionScale),
        TUNING_VALUE(159, 0x29c, gearedDrive.burnout.driveFadeScale),
        TUNING_VALUE(160, 0x27c, gearedDrive.burnout.radiusCorrectionSpeedScale),
        TUNING_VALUE(161, 0x278, gearedDrive.burnout.radiusCorrectionScale),
        TUNING_VALUE(163, 0x2a0, gearedDrive.burnout.sideForceFadeScale),
        TUNING_VALUE(165, 0x264, gearedDrive.burnout.lateralCorrectionScale),
        TUNING_VALUE(166, 0x284, gearedDrive.burnout.tangentSpeedMax),
        TUNING_VALUE(168, 0x280, gearedDrive.burnout.radiusMin),
        TUNING_VALUE(170, 0x2ec, gearedDrive.input.burnoutHoldInputRise),
        TUNING_VALUE(171, 0x2b0, gearedDrive.burnout.exitMinSpeed),
        TUNING_VALUE(172, 0x2b4, gearedDrive.burnout.exitSteerGripScale),
        TUNING_VALUE(173, 0x26c, gearedDrive.burnout.angularDampingLinear),
        TUNING_VALUE(174, 0x270, gearedDrive.burnout.angleReturnQuadratic),
        TUNING_VALUE(175, 0x274, gearedDrive.burnout.tangentAngularDamping),
        TUNING_VALUE(176, 0x268, gearedDrive.burnout.angleTorqueScale),
        TUNING_VALUE(177, 0x2bc, gearedDrive.burnout.wheelAngularSpeedOverride),
        TUNING_VALUE(179, 0x234, gearedDrive.currentForceTorqueMin),
        TUNING_VALUE(180, 0x244, gearedDrive.lowSpeedBSlippingGripScale),
        TUNING_VALUE(182, 0x228, feedback.forceDivisor),
        TUNING_VALUE(183, 0x238, gearedDrive.currentTorqueXScale),
        TUNING_VALUE(184, 0x23c, gearedDrive.currentTorqueZScale),
        TUNING_VALUE(185, 0x28c, gearedDrive.burnout.angleLimit),
        TUNING_VALUE(186, 0x22c, gearedDrive.burnout.reverseForceThreshold),
        TUNING_VALUE(187, 0x294, gearedDrive.burnout.angleLimitNegative),
        TUNING_VALUE(188, 0x290, gearedDrive.burnout.angleLimitPositive),
        TUNING_VALUE(190, 0x2d0, gearedDrive.input.engineInputMaximum),
        TUNING_VALUE(191, 0x254, gearedDrive.burnout.donutSpeedHigh),
        TUNING_VALUE(193, 0x258, gearedDrive.burnout.donutSpeedLow),
        TUNING_VALUE(197, 0x320, gearedDrive.input.groundInputRise),
        TUNING_VALUE(198, 0x324, gearedDrive.input.transitionInputRise),
        TUNING_VALUE(199, 0x31c, gearedDrive.input.groundInputBrake),
        TUNING_VALUE(200, 0x328, gearedDrive.input.groundInputFall),
        TUNING_VALUE(202, 0x330, gearedDrive.input.forwardTransitionSpeedLow),
        TUNING_VALUE(203, 0x338, gearedDrive.input.reverseTransitionSpeedLow),
        TUNING_VALUE(204, 0x32c, gearedDrive.input.forwardTransitionSpeedHigh),
        TUNING_VALUE(205, 0x334, gearedDrive.input.reverseTransitionSpeedHigh),
        TUNING_VALUE(206, 0x130, bodyAirResponse.solidPhysicalMass),
        TUNING_VALUE(207, 0x368, bodyAirResponse.airControlYSwitchThreshold),
        TUNING_VALUE(208, 0x168, bodyAirResponse.solidPhysicalResponseCoefB),
        TUNING_VALUE(209, 0xb4, gearedDrive.sideFrictionSlipBlend),
        TUNING_VALUE(210, 0xb0, gearedDrive.slippingSideFrictionScale),
        TUNING_VALUE(215, 0xc0, slipResponse.longitudinalTorqueScale),
        TUNING_VALUE(220, 0xa4, gearedDrive.lateralForceScale),
        TUNING_VALUE(231, 0x98, gearedDrive.sideForceToDriveTorqueScale),
        TUNING_VALUE(232, 0x9c, gearedDrive.slippingSteerTorqueScale),
        TUNING_VALUE(233, 0x74, steering.assistFullSpeed),
        TUNING_VALUE(234, 0xe4, gearedDrive.driveSideFrictionSlipBlend),
        TUNING_VALUE(236, 0x70, visual.wheelSpeedScale),
        TUNING_VALUE(237, 0x6c, visual.wheelSpeedBase),
        TUNING_VALUE(239, 0x7c, steering.slowDownScale),
        TUNING_VALUE(242, 0x94, steering.slewRate),
        TUNING_VALUE(247, 0x21c, water.angularLinearDamping),
        TUNING_VALUE(248, 0x220, water.angularSpeedDamping),
        TUNING_VALUE(249, 0x20c, water.splashTotalSpeedThreshold),
        TUNING_VALUE(252, 0x204, water.buoyancyForce),
        TUNING_VALUE(253, 0x208, water.splashHorizontalSpeedThreshold),
        TUNING_VALUE(257, 0x184, contactResponse.wheelContactImpulseOther),
        TUNING_VALUE(258, 0x18c, contactResponse.wheelContactImpulseMetal),
};

constexpr TuningValue<std::uint32_t> Naturals[] = {
        TUNING_VALUE(7, 0xf8, turbo.durationA),
        TUNING_VALUE(8, 0xfc, turbo.durationB),
        TUNING_VALUE(73, 0x364, bodyAirResponse.airControlMemoryTickWindow),
        TUNING_VALUE(141, 0x84, slipResponse.slipSlowdownTicks),
        TUNING_VALUE(143, 0x1fc, slipResponse.steeringMemoryTicks),
        TUNING_VALUE(144, 0x1e8, slipResponse.lateralSlowDownTickWindow),
        TUNING_VALUE(151, 0x2a8, gearedDrive.burnout.exitDurationTicks),
        TUNING_VALUE(162, 0x298, gearedDrive.burnout.durationTicks),
};

constexpr TuningValue<ReplayVehicleHandlingModel> Models[] = {
        TUNING_VALUE(235, 0x354, handlingModel),
};

constexpr TuningValue<ReplayVehicleWheelForceMode> WheelModels[] = {
        TUNING_VALUE(219, 0x350, wheelForceMode),
};

constexpr TuningValue<bool> Switches[] = {
        TUNING_VALUE(213, 0x80, slipResponse.slipSlowdownEnabled),
};

constexpr TuningValue<Curve> Curves[] = {
        TUNING_VALUE(9, 0x34, curves.slipResponseAccelFromSpeed),
        TUNING_VALUE(12, 0xa0, curves.steeringDriveTorqueFromSpeed),
        TUNING_VALUE(16, 0xac, curves.maxSideFrictionFromSpeed),
        TUNING_VALUE(20, 0x210, curves.splashVerticalImpulse),
        TUNING_VALUE(72, 0x230, curves.reverseGearAccelFromSpeed),
        TUNING_VALUE(74, 0x36c, curves.airControlZScale),
        TUNING_VALUE(84, 0x380, curves.surfaceFeedback),
        TUNING_VALUE(119, 0x68, curves.lateralContactSlowDownFromSpeed),
        TUNING_VALUE(130, 0x1bc, curves.radiusSteeringMaxFrictionFromSpeed),
        TUNING_VALUE(137, 0x1b4, curves.radiusSteeringRadiusFromSpeed),
        TUNING_VALUE(146, 0x1e0, curves.slipResponseSlippingAccelFromSpeed),
        TUNING_VALUE(164, 0x260, curves.burnoutLateralSpeedFromRadius),
        TUNING_VALUE(167, 0x25c, curves.burnoutRadiusFromSpeed),
        TUNING_VALUE(169, 0x2a4, curves.burnoutRolloverFromSpeed),
        TUNING_VALUE(178, 0x288, curves.donutRolloverFromSpeed),
        TUNING_VALUE(194, 0x250, curves.burnoutRolloverLateralFromSpeedRatio),
        TUNING_VALUE(212, 0x224, curves.suspensionDamperAbsorbModulation),
        TUNING_VALUE(216, 0xb8, curves.rolloverLateralFromSpeed),
        TUNING_VALUE(217, 0xbc, curves.rolloverLateralCoefficientFromAngle),
        TUNING_VALUE(238, 0x78, curves.steerSlowDownFromSpeed),
        TUNING_VALUE(246, 0x378, curves.wheelVisualSteerAngleFromSpeed),
        TUNING_VALUE(250, 0x214, curves.splashHorizontalImpulse),
        TUNING_VALUE(251, 0x218, curves.waterFrictionFromSpeed),
};

// A number for each gear. The numbers the game works out from them when it
// loads a car stay as they are.
constexpr TuningValue<std::vector<float>> Lists[] = {
        TUNING_VALUE(181, 0x2c4, gearedDrive.transmission.gearSpeedRatio),
        TUNING_VALUE(189, 0x2d4, gearedDrive.transmission.upshiftThreshold),
        TUNING_VALUE(192, 0x2e0, gearedDrive.transmission.downshiftThreshold),
        TUNING_VALUE(195, 0x310, gearedDrive.transmission.rpmDelta),
        TUNING_VALUE(196, 0x304, gearedDrive.transmission.targetInputBias),
        TUNING_VALUE(201, 0x2f8, gearedDrive.transmission.rpmWanted),
};

#undef TUNING_VALUE

// Numbers of the tuning that nothing in the game's car reads.
constexpr std::uint16_t Unused[] = {
        88,  89,  91,  97,  98,  99,  100, 102, 106, 107, 108, 109, 110,
        111, 117, 124, 132, 133, 142, 148, 149, 211, 214, 218, 221, 222,
        223, 224, 229, 230, 240, 241, 244, 245, 255, 256};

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
    TireMaterial = 243,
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

bool Same(const std::vector<float> &a, const std::vector<float> &b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(),
                      [](float x, float y) { return Bits(x) == Bits(y); });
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
    } else if (const auto *model = Find(Models, number)) {
        model->of(car.tuning) = model->of(from);
    } else if (const auto *model = Find(WheelModels, number)) {
        model->of(car.tuning) = model->of(from);
    } else if (const auto *isOn = Find(Switches, number)) {
        isOn->of(car.tuning) = isOn->of(from);
    } else if (const auto *curve = Find(Curves, number)) {
        curve->of(car.tuning) = curve->of(from);
    } else if (const auto *list = Find(Lists, number)) {
        list->of(car.tuning) = list->of(from);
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
           std::all_of(std::begin(Models), std::end(Models), same) &&
           std::all_of(std::begin(WheelModels), std::end(WheelModels), same) &&
           std::all_of(std::begin(Switches), std::end(Switches), same) &&
           std::all_of(std::begin(Curves), std::end(Curves),
                       [&](const auto &entry) {
                           return Same(entry.of(left.tuning),
                                       entry.of(right.tuning));
                       }) &&
           std::all_of(std::begin(Lists), std::end(Lists),
                       [&](const auto &entry) {
                           return Same(entry.of(left.tuning),
                                       entry.of(right.tuning));
                       });
}

std::uint64_t RaceCarKey(const RaceCarSetup &setup) {
    ReplayVehicleTuningDefinition tuning = setup.tuning;
    std::uint64_t key = 14695981039346656037u;  // FNV-1a over 32-bit words
    const auto add = [&key](std::uint32_t word) {
        key = (key ^ word) * 1099511628211u;
    };
    add(setup.car);
    add(setup.tuningNumber);
    add((setup.magnets ? 1u : 0u) | (setup.strongMagnets ? 2u : 0u));
    for (const float real : {setup.gravity.x, setup.gravity.y, setup.gravity.z,
                             setup.linearSpeedCap, setup.scale}) {
        add(Bits(real));
    }
    for (const auto &entry : Reals) add(Bits(entry.of(tuning)));
    for (const auto &entry : Naturals) add(entry.of(tuning));
    for (const auto &entry : Models) {
        add(static_cast<std::uint32_t>(entry.of(tuning)));
    }
    for (const auto &entry : WheelModels) {
        add(static_cast<std::uint32_t>(entry.of(tuning)));
    }
    for (const auto &entry : Switches) add(entry.of(tuning) ? 1u : 0u);
    for (const auto &entry : Curves) {
        const Curve &curve = entry.of(tuning);
        add(curve ? static_cast<std::uint32_t>(curve->keys.size()) + 1u : 0u);
        if (!curve) continue;
        for (const ReplayTuningCurveKey &point : curve->keys) {
            add(Bits(point.position));
            add(Bits(point.value));
        }
    }
    for (const auto &entry : Lists) {
        for (const float real : entry.of(tuning)) add(Bits(real));
    }
    return key;
}

RaceCarSetup AnyRaceCar() {
    RaceCarSetup car;
    car.linearSpeedCap = 1.0f;
    for (const auto &entry : Reals) entry.of(car.tuning) = 1.0f;
    for (const auto &entry : Naturals) entry.of(car.tuning) = 1u;
    for (const auto &entry : Switches) entry.of(car.tuning) = true;
    ReplayTuningCurveDefinition curve;
    curve.keys.push_back({0.0f, 1.0f});
    for (const auto &entry : Curves) entry.of(car.tuning) = curve;
    for (const auto &entry : Lists) entry.of(car.tuning).assign(6u, 1.0f);
    return car;
}

namespace {

// Whether the wheels' material `change` asks for is one that a drive cannot
// tell from the rubber of every car: contacts take nothing but these two numbers
// from the wheels' side.
bool IsLikeRubber(const TMUnlimiterParameterChange &change) {
    using Operation = ETMUnlimiterParameterOperation;
    std::uint32_t material = EPlugSurfaceMaterialId_Rubber;
    if (change.operation == Operation::Set) material = change.natural;
    if (change.operation == Operation::Multiply) {
        material = Multiply(material, change.value);
    }
    // The game does not look whether its list of materials has it.
    if (material >= EPlugSurfaceMaterialId_Count) return false;
    const auto data = CPlugSurfaceMaterialData::ForMaterial(
            static_cast<EPlugSurfaceMaterialId>(material));
    const auto rubber = CPlugSurfaceMaterialData::ForMaterial(
            EPlugSurfaceMaterialId_Rubber);
    return data.frictionCoef == rubber.frictionCoef &&
           data.restitutionCoef == rubber.restitutionCoef;
}

bool Apply(const TMUnlimiterParameterChange &change,
           const std::vector<RaceCarModel> &cars, RaceCarSetup &car,
           RaceCarSideEffects &effects, std::vector<std::uint32_t> &carChanges,
           bool &updatesBody) {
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
        updatesBody = true;
    };
    // The new car comes as it is made; only the map's gravity stays.
    const auto changeTo = [&](std::uint32_t model) {
        if (model == car.car) return;
        const GmVec3 gravity = car.gravity;
        car = cars[model].original;
        car.car = model;
        car.gravity = gravity;
        carChanges.push_back(model);
        updatesBody = true;
        effects.freeWheeling = ERaceCarFreeWheeling::Stays;
    };

    std::uint16_t parameter = 0u;
    if (ResetBy(number, &parameter)) {
        if (change.operation == Operation::None) {
            Reset(parameter, original, car);
            updatesBody |= UpdatesBody(parameter);
        }
        return true;
    }
    updatesBody |=
            UpdatesBody(number) && change.operation != Operation::None;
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
    const auto choose = [&](const auto &choices) {
        const auto *choice = Find(choices, number);
        if (choice == nullptr) return false;
        auto &value = choice->of(car.tuning);
        using Choice = std::remove_reference_t<decltype(value)>;
        if (change.operation == Operation::Set) {
            value = static_cast<Choice>(change.natural);
        }
        if (change.operation == Operation::Multiply) {
            value = static_cast<Choice>(
                    Multiply(static_cast<std::uint32_t>(choice->of(from)),
                             change.value));
        }
        return true;
    };
    if (choose(Models) || choose(WheelModels)) return true;
    if (const auto *isOn = Find(Switches, number)) {
        if (change.operation == Operation::Set) {
            isOn->of(car.tuning) = change.natural != 0u;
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

    if (const auto *list = Find(Lists, number)) {
        const std::vector<float> &numbers = list->of(from);
        std::vector<float> &changed = list->of(car.tuning);
        if (change.operation == Operation::Set) {
            // Behind the end of a shorter list the game reads memory that is
            // not known here; of a longer one it never reads the rest.
            if (change.list.size() < numbers.size()) return false;
            std::copy_n(change.list.begin(), numbers.size(), changed.begin());
        } else if (change.operation == Operation::Multiply) {
            changed = numbers;
            for (float &value : changed) value *= change.value;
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
            effects.resetsMaterials = true;
            updatesBody = true;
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
            effects.resetsMaterials = true;
            car.linearSpeedCap = first.linearSpeedCap;
            car.scale = first.scale;
            updatesBody = true;
        }
        return true;
    case ResetTuningNumbers:
        if (change.operation == Operation::None) {
            car.tuning = original.tuning;
            updatesBody = true;
        }
        return true;
    case ResetTuning:
        if (change.operation == Operation::None) {
            car.tuning = cars[car.car].original.tuning;
            car.tuningNumber = 0u;
            updatesBody = true;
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
    case TireMaterial:
        return IsLikeRubber(change);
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
               (number >= FirstDayTime && number <= LastDayTime) ||
               std::find(std::begin(Unused), std::end(Unused), number) !=
                       std::end(Unused);
    }
}

}  // namespace

bool ApplyParameter(const TMUnlimiterParameterChange &change,
                    const std::vector<RaceCarModel> &cars, RaceCarSetup &car,
                    RaceCarSideEffects &effects,
                    std::vector<std::uint32_t> &carChanges,
                    std::optional<RaceCarSetup> &body) {
    bool updatesBody = false;
    const bool simulated =
            Apply(change, cars, car, effects, carChanges, updatesBody);
    if (updatesBody) {
        body = car;
        // Another tuning is the last thing the car's body follows as the game
        // does it. After all others the mod looks for the ground itself.
        effects.bodyAsOnGround = change.parameter == SetTuningByNumber ||
                                 change.parameter == SetTuningByName;
    }
    return simulated;
}

bool SameBodyInAir(const RaceCarSetup &a, const RaceCarSetup &b) {
    const ReplayVehicleTuningBodyAirResponse &left = a.tuning.bodyAirResponse;
    const ReplayVehicleTuningBodyAirResponse &right = b.tuning.bodyAirResponse;
    return Bits(left.groundedSolidFeedback1) ==
                   Bits(right.groundedSolidFeedback1) &&
           Bits(left.airborneSolidFeedback1) ==
                   Bits(right.airborneSolidFeedback1) &&
           Bits(left.airborneSolidFeedback0) ==
                   Bits(right.airborneSolidFeedback0);
}

bool ReadTuningWord(const ReplayVehicleTuningDefinition &tuning,
                    std::uint32_t offset, std::uint32_t *word) {
    ReplayVehicleTuningDefinition from = tuning;
    for (const auto &entry : Reals) {
        if (entry.offset != offset) continue;
        *word = Bits(entry.of(from));
        return true;
    }
    for (const auto &entry : Naturals) {
        if (entry.offset != offset) continue;
        *word = entry.of(from);
        return true;
    }
    const auto read = [&](const auto &choice) {
        if (choice.offset != offset) return false;
        *word = static_cast<std::uint32_t>(choice.of(from));
        return true;
    };
    if (read(Models[0]) || read(WheelModels[0])) return true;
    for (const auto &entry : Switches) {
        if (entry.offset != offset) continue;
        *word = entry.of(from) ? 1u : 0u;
        return true;
    }
    return false;
}

bool WriteTuningWord(std::uint32_t offset, std::uint32_t word,
                     ReplayVehicleTuningDefinition &tuning) {
    for (const auto &entry : Reals) {
        if (entry.offset != offset) continue;
        std::memcpy(&entry.of(tuning), &word, sizeof(word));
        return true;
    }
    for (const auto &entry : Naturals) {
        if (entry.offset != offset) continue;
        entry.of(tuning) = word;
        return true;
    }
    const auto write = [&](const auto &choice) {
        if (choice.offset != offset) return false;
        auto &value = choice.of(tuning);
        value = static_cast<std::remove_reference_t<decltype(value)>>(word);
        return true;
    };
    if (write(Models[0]) || write(WheelModels[0])) return true;
    for (const auto &entry : Switches) {
        if (entry.offset != offset) continue;
        entry.of(tuning) = word != 0u;
        return true;
    }
    return false;
}

std::optional<ReplayTuningCurveDefinition> *TuningCurve(
        std::uint32_t offset, ReplayVehicleTuningDefinition &tuning) {
    for (const auto &entry : Curves) {
        if (entry.offset == offset) return &entry.of(tuning);
    }
    return nullptr;
}
