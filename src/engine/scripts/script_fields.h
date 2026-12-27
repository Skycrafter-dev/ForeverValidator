#ifndef FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_FIELDS_H
#define FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_FIELDS_H

#include <cstdint>

#include "engine/scripts/script_program.h"

// Where the numbers of the game's car are that scripts reach by their offsets
// in the game (FOREVERVALIDATOR_SCRIPT_PROPERTIES). The engines keep the same
// members in different objects, so these take any object that has them.
namespace forevervalidator::scripts {

// Four bytes of an object of the game.
struct ScriptField {
    enum class Kind : std::uint32_t {
        None,
        Word,  // at `place`
        Flag,  // a bool at `place`
        Value,
    };
    Kind kind = Kind::None;
    bool writable = false;
    void *place = nullptr;
    std::uint32_t value = 0u;
};

namespace fields {

inline constexpr std::uint32_t DynaStateBytes = 180u;
inline constexpr std::uint32_t CarStateBytes = 168u;

template <class T>
FV_SCRIPT_HD inline ScriptField Word(const T &member, std::uint32_t offset,
                                     bool writable) {
    static_assert(sizeof(T) % 4u == 0u, "made of words");
    ScriptField field;
    field.kind = ScriptField::Kind::Word;
    field.writable = writable;
    field.place = const_cast<char *>(reinterpret_cast<const char *>(&member)) +
                  offset;
    return field;
}

FV_SCRIPT_HD inline ScriptField Flag(const bool &member, bool writable) {
    ScriptField field;
    field.kind = ScriptField::Kind::Flag;
    field.writable = writable;
    field.place = const_cast<bool *>(&member);
    return field;
}

FV_SCRIPT_HD inline ScriptField Value(std::uint32_t value) {
    ScriptField field;
    field.kind = ScriptField::Kind::Value;
    field.value = value;
    return field;
}

// `offset` in a member that the game has at `begin`.
#define FV_SCRIPT_MEMBER(begin, member, writable)                      \
    if (offset - (begin) < sizeof(member)) {                           \
        return Word(member, offset - (begin), writable);               \
    }
#define FV_SCRIPT_FLAG(begin, member, writable) \
    if (offset == (begin)) return Flag(member, writable);

// HmsStateDyna
template <class State>
FV_SCRIPT_HD inline ScriptField OfDynaState(const State &state,
                                            std::uint32_t offset) {
    FV_SCRIPT_MEMBER(0u, state.rotationQuat, true)
    FV_SCRIPT_MEMBER(52u, state.position, true)
    FV_SCRIPT_MEMBER(64u, state.linearSpeed, true)
    FV_SCRIPT_MEMBER(76u, state.linearCorrectionSpeed, true)
    FV_SCRIPT_MEMBER(88u, state.angularSpeed, true)
    FV_SCRIPT_MEMBER(100u, state.force, true)
    FV_SCRIPT_MEMBER(112u, state.torque, true)
    FV_SCRIPT_MEMBER(124u, state.inverseInertiaWorld, true)
    FV_SCRIPT_MEMBER(164u, state.tweakedLinearSpeed, true)
    return {};
}

// SimulationWheel::RealTimeState
template <class State>
FV_SCRIPT_HD inline ScriptField OfRealTimeState(const State &state,
                                                std::uint32_t offset) {
    FV_SCRIPT_MEMBER(0u, state.damperAbsorb, false)
    FV_SCRIPT_MEMBER(4u, state.damperVelocity, false)
    FV_SCRIPT_MEMBER(8u, state.maxReplacementY, false)
    FV_SCRIPT_MEMBER(84u, state.latestContactPoint, false)
    FV_SCRIPT_MEMBER(108u, state.wheelAngularSpeed, false)
    FV_SCRIPT_FLAG(112u, state.contactPresent, false)
    if (offset == 116u) {
        return Value(static_cast<std::uint32_t>(state.contactMaterial));
    }
    FV_SCRIPT_FLAG(120u, state.slipping, false)
    FV_SCRIPT_MEMBER(124u, state.peerZAxisInCarLocal, false)
    FV_SCRIPT_MEMBER(140u, state.contactNormalSampleCount, false)
    FV_SCRIPT_MEMBER(144u, state.accumulatedContactNormal, false)
    FV_SCRIPT_MEMBER(156u, state.wheelSpinAngle, false)
    FV_SCRIPT_MEMBER(164u, state.targetVisualSteerAngle, false)
    return {};
}

// SimulationWheel::State
template <class State>
FV_SCRIPT_HD inline ScriptField OfWheelState(const State &state,
                                             std::uint32_t offset) {
    FV_SCRIPT_MEMBER(0u, state.damperAbsorb, false)
    FV_SCRIPT_MEMBER(4u, state.wheelSpinAngle, false)
    FV_SCRIPT_MEMBER(8u, state.currentVisualSteerAngle, false)
    if (offset == 12u) {
        return Value(static_cast<std::uint32_t>(state.contactMaterial));
    }
    FV_SCRIPT_FLAG(16u, state.contactPresent, false)
    FV_SCRIPT_FLAG(20u, state.slipping, false)
    FV_SCRIPT_MEMBER(36u, state.localSurfacePoint, false)
    FV_SCRIPT_FLAG(84u, state.rejectedNormalContact, false)
    FV_SCRIPT_MEMBER(88u, state.rejectedNormalContactPoint, false)
    return {};
}

// VehicleCarState
template <class State>
FV_SCRIPT_HD inline ScriptField OfCarState(const State &state,
                                           std::uint32_t offset) {
    FV_SCRIPT_MEMBER(0u, state.forwardSpeed, false)
    FV_SCRIPT_MEMBER(4u, state.sideSpeed, false)
    FV_SCRIPT_MEMBER(8u, state.steeringControl, false)
    FV_SCRIPT_MEMBER(12u, state.lowSpeedGateA, false)
    FV_SCRIPT_MEMBER(16u, state.lowSpeedGateB, false)
    FV_SCRIPT_MEMBER(20u, state.turboActive, false)
    FV_SCRIPT_MEMBER(24u, state.turboProgressRatio, false)
    FV_SCRIPT_MEMBER(28u, state.wheelSpeedOverrideActive, false)
    FV_SCRIPT_MEMBER(32u, state.surfaceFeedbackAccumulator, false)
    FV_SCRIPT_MEMBER(36u, state.feedbackSideSpringValue, false)
    FV_SCRIPT_MEMBER(40u, state.feedbackForwardSpringValue, false)
    FV_SCRIPT_MEMBER(108u, state.localLinearSpeed, false)
    FV_SCRIPT_MEMBER(128u, state.engineInputMemory, false)
    FV_SCRIPT_FLAG(132u, state.airControlRefreshMemory, false)
    if (offset == 136u) {
        return Value(static_cast<std::uint32_t>(state.engineControlState));
    }
    FV_SCRIPT_FLAG(144u, state.hasWheelContact, false)
    FV_SCRIPT_FLAG(148u, state.hasBodyContact, false)
    return {};
}

// Engine
template <class Engine>
FV_SCRIPT_HD inline ScriptField OfEngine(const Engine &engine,
                                         std::uint32_t offset) {
    FV_SCRIPT_MEMBER(0u, engine.engineInputMax, true)
    FV_SCRIPT_MEMBER(12u, engine.lowSpeedFeedbackGateScale, true)
    FV_SCRIPT_MEMBER(16u, engine.lowSpeedFeedbackFrictionScale, true)
    FV_SCRIPT_MEMBER(20u, engine.lowSpeedFeedbackForce, true)
    FV_SCRIPT_MEMBER(28u, engine.engineInputMemory, true)
    FV_SCRIPT_MEMBER(32u, engine.slipRpmScale, true)
    FV_SCRIPT_MEMBER(36u, engine.shiftCooldown, true)
    FV_SCRIPT_FLAG(40u, engine.useLowSpeedGateB, true)
    FV_SCRIPT_MEMBER(44u, engine.gearIndex, true)
    return {};
}

// VehicleCar. The game also has the car as it draws it, between the last two
// steps; here a frame shows the car right after a step. `places` are
// host_memory::CarPlaces.
template <class Car>
FV_SCRIPT_HD inline ScriptField OfCar(const Car &car,
                                      const std::uint32_t *places,
                                      std::uint32_t offset) {
    constexpr std::uint32_t PlaceBytes = 48u;
    constexpr std::uint32_t Before = 760u + 52u;
    constexpr std::uint32_t Now = 928u + 52u;
    constexpr std::uint32_t Shown = 1096u + 52u;
    if (offset - Before < PlaceBytes) {
        return Word(*places, offset - Before, false);
    }
    if (offset - Now < PlaceBytes) {
        return Word(*places, PlaceBytes + offset - Now, false);
    }
    if (offset - Shown < PlaceBytes) {
        return Word(*places, PlaceBytes + offset - Shown, false);
    }
    FV_SCRIPT_MEMBER(80u, car.controls.lowSpeedGateA, true)
    FV_SCRIPT_MEMBER(84u, car.controls.lowSpeedGateB, true)
    FV_SCRIPT_MEMBER(88u, car.controls.steeringControl, true)
    FV_SCRIPT_MEMBER(736u, car.linearSpeedCap, true)
    if (offset >= 760u && offset < 760u + CarStateBytes) {
        return OfCarState(car.frameHistory.physicsPrevious, offset - 760u);
    }
    if (offset >= 928u && offset < 928u + CarStateBytes) {
        return OfCarState(car.frameHistory.physicsCurrent, offset - 928u);
    }
    if (offset >= 1096u && offset < 1096u + CarStateBytes) {
        return OfCarState(car.frameHistory.physicsCurrent, offset - 1096u);
    }
    if (offset >= 1436u && offset < 1436u + 48u) {
        return OfEngine(car.engine, offset - 1436u);
    }
    FV_SCRIPT_FLAG(1492u, car.airControl.refreshMemory, false)
    FV_SCRIPT_FLAG(1496u, car.contacts.bodyContactPresent, false)
    FV_SCRIPT_FLAG(1500u, car.contacts.lateralSlowDownContactActive, false)
    FV_SCRIPT_MEMBER(1504u, car.contacts.lateralSlowDownLastTick, false)
    FV_SCRIPT_FLAG(1508u, car.controls.noGroundFrictionGuard, false)
    FV_SCRIPT_MEMBER(1512u, car.radiusSteering.steerAngle, false)
    FV_SCRIPT_MEMBER(1524u, car.turbo.impulseScale, false)
    FV_SCRIPT_MEMBER(1528u, car.turbo.startTick, false)
    FV_SCRIPT_MEMBER(1532u, car.turbo.endTick, false)
    if (offset == 1536u) {
        return Value(static_cast<std::uint32_t>(car.turbo.type));
    }
    FV_SCRIPT_MEMBER(1544u, car.turbo.type2Phase, false)
    FV_SCRIPT_FLAG(1548u, car.controls.forcedLowSpeedFriction, true)
    FV_SCRIPT_FLAG(1576u, car.slipMemory.active, false)
    if (offset == 1692u) {
        return Value(static_cast<std::uint32_t>(car.gearedDrive.burnoutPhase));
    }
    FV_SCRIPT_MEMBER(1804u, car.gearedDrive.localSpeed, false)
    return {};
}

// HmsDyna
template <class State>
FV_SCRIPT_HD inline ScriptField OfDyna(const State &previous,
                                       const State &current,
                                       const State &temporary,
                                       std::uint32_t offset) {
    if (offset >= 628u && offset < 628u + DynaStateBytes) {
        return OfDynaState(temporary, offset - 628u);
    }
    if (offset >= 448u && offset < 448u + DynaStateBytes) {
        return OfDynaState(current, offset - 448u);
    }
    if (offset >= 268u && offset < 268u + DynaStateBytes) {
        return OfDynaState(previous, offset - 268u);
    }
    return {};
}

// SimulationWheel
template <class RealTimeState, class State>
FV_SCRIPT_HD inline ScriptField OfWheel(const RealTimeState &now,
                                        const State &previous,
                                        const State &current,
                                        std::uint32_t offset) {
    if (offset >= 180u && offset < 348u) {
        return OfRealTimeState(now, offset - 180u);
    }
    if (offset == 348u) return Flag(now.rejectedNormalContact, false);
    if (offset >= 352u && offset < 364u) {
        return Word(now.rejectedNormalContactPoint, offset - 352u, false);
    }
    if (offset >= 364u && offset < 464u) {
        return OfWheelState(previous, offset - 364u);
    }
    if (offset >= 464u && offset < 564u) {
        return OfWheelState(current, offset - 464u);
    }
    // As the game draws it, like the car.
    if (offset >= 664u && offset < 764u) {
        return OfWheelState(current, offset - 664u);
    }
    return {};
}

#undef FV_SCRIPT_FLAG
#undef FV_SCRIPT_MEMBER

}  // namespace fields

}  // namespace forevervalidator::scripts

#endif
