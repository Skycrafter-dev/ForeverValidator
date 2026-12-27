#ifndef TMNF_REPLAY_CONTROL_TIMELINE_H
#define TMNF_REPLAY_CONTROL_TIMELINE_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "engine/core/gm_types.h"
struct ReplayVehicleControlState {
    float lowSpeedGateA = 0.0f;
    float lowSpeedGateB = 0.0f;
    float steering = 0.0f;
};

enum class ReplayStuntInputAction : std::size_t {
    SteerLeft = 0u,
    SteerRight,
    Steer,
    Accelerate,
    Brake,
    Gas,
    Count,
};

struct ReplayStuntInputState {
    std::array<std::uint32_t,
               static_cast<std::size_t>(ReplayStuntInputAction::Count)>
            lastChangeTimeMs{};
};

struct ReplayRaceTransitionActions {
    bool establishRaceSpawn = false;
    bool suppressVehicleForceCallbacks = false;
    bool enableRaceSimulation = false;
    bool resetAtRaceStart = false;
    bool enableStuntsSimulation = false;
    bool finishRace = false;
    std::uint32_t stuntsTimeLimitMs = 0u;
    std::uint32_t respawnAtCheckpointCount = 0u;
};

// What the scripts of a map are told about an input. The first ones have the
// numbers of TMUnlimiter's VehicleInputEvent::InputType.
enum class ReplayScriptInputKind : std::uint8_t {
    Brake = 0u,
    Accelerate,
    SteerLeft,
    SteerRight,
    Steer,
    Gas,
    Horn,
    Respawn,
    TMUnlimiterKey1,
    TMUnlimiterKey2,
};

struct ReplayScriptInput {
    ReplayScriptInputKind kind = ReplayScriptInputKind::Brake;
    // 0 or 1, analog as in ReplayInputActionValue.
    std::int32_t value = 0;
};

// The inputs that changed in a tick, in order. More than fit replace earlier
// ones of the same kind.
struct ReplayScriptInputs {
    static constexpr std::size_t Capacity = 8u;

    std::array<ReplayScriptInput, Capacity> inputs{};
    std::uint32_t count = 0u;

    void Add(const ReplayScriptInput &input) {
        if (count < Capacity) {
            inputs[count++] = input;
            return;
        }
        for (std::size_t index = Capacity; index-- > 0u;) {
            if (inputs[index].kind != input.kind) continue;
            inputs[index] = input;
            return;
        }
    }
};

struct ReplayControlTick {
    std::uint32_t periodMs = 0u;
    std::uint32_t timeMs = 0u;
    bool observe = false;
    ReplayRaceTransitionActions actions{};
    ReplayVehicleControlState controls{};
    ReplayStuntInputState stuntsInput{};
    ReplayScriptInputs scriptInputs{};
    std::optional<GmVec3> comparisonTarget;
};

#endif
