// Gas and brake together in a car that is faster than its cap, mostly
// sideways: the cap slows it down before the car asks for a burnout, so also
// one that comes too fast for a burnout may begin one. On both CPU engines:
// the same state after every tick, bit for bit.
//
//   speed_cap_burnout_tests REPLAY   packs from FOREVERVALIDATOR_TEST_PACKS
//                                    (not set: skipped, exit 77)
//
// Hardly any drive is that fast while it brakes, so this writes the speed into
// states of the replay's drive.
#include <forevervalidator/experimental/physics_sandbox.h>
#include <forevervalidator/native.h>

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "simulation/runtime/replay_simulation_session.h"
#include "validation/api/physics_sandbox_runtime_test_access.h"

namespace {

using namespace forevervalidator;
using namespace forevervalidator::experimental;
using Access = runtime_test::PhysicsSandboxRuntimeTestAccess;

constexpr std::uint32_t MostTicks = 1500u;
constexpr std::uint32_t TicksBetween = 50u;
constexpr std::uint32_t TicksAfter = 4u;
// Metres per second. The Stadium car's cap is 277.8, and its burnouts in a
// circle begin below 20.83.
constexpr float BurnoutSpeed = 20.84f;
constexpr float ForwardSpeeds[] = {18.0f, 21.0f, 22.5f, 24.0f, 27.0f, 32.0f};
constexpr float SideSpeeds[] = {-400.0f, -300.0f, -100.0f, 290.0f, 350.0f};

bool Fail(const std::string &problem) {
    std::cerr << "a burnout at the speed cap: " << problem << '\n';
    return false;
}

std::optional<PhysicsSandbox> Load(const std::string &packs,
                                   const std::string &path,
                                   SimulationBackend backend) {
    const auto bytes = ReadNativeReplayFile(path, ReplayIdentity{path});
    auto source = OpenInstalledPackDirectory(packs);
    if (!bytes || !source) {
        Fail("cannot read the replay or the packs");
        return std::nullopt;
    }
    PhysicsSandboxOptions options;
    options.backend = backend;
    auto created = CreatePhysicsSandbox(std::move(source).Value(), options);
    if (!created) {
        Fail(created.Error().diagnostic);
        return std::nullopt;
    }
    PhysicsSandbox sandbox = std::move(created).Value();
    const auto loaded = sandbox.LoadReplay(
            {bytes.Value().data(), bytes.Value().size()},
            ReplayIdentity{path});
    if (!loaded) {
        Fail(loaded.Error().diagnostic);
        return std::nullopt;
    }
    return sandbox;
}

std::optional<std::uint64_t> Hash(const PhysicsSandbox &sandbox) {
    const auto state = sandbox.CaptureState();
    if (!state) return std::nullopt;
    const auto clone = Access::RuntimeClone(state.Value());
    if (clone == nullptr) return std::nullopt;
    return ReplaySimulationInstanceSemanticHash(*clone);
}

// Goes on from the state with this speed along the car's own axes, with gas
// and brake.
bool GoOn(PhysicsSandbox &sandbox, const PhysicsSandboxState &from,
          std::uint64_t timeMs, float forward, float side) {
    PhysicsSandboxState state = from;
    const auto clone = Access::RuntimeClone(state);
    if (clone == nullptr) return Fail("no state");
    ReplaySimulationInstanceClone changed = *clone;
    for (CHmsDyna::CHmsStateDyna *body : {&changed.runtime.body.currentState,
                                          &changed.runtime.body.writeState}) {
        const GmVec3 &x = body->rotation.basisX;
        const GmVec3 &z = body->rotation.basisZ;
        body->linearSpeed = {x.x * side + z.x * forward,
                             x.y * side + z.y * forward,
                             x.z * side + z.z * forward};
    }
    if (!Access::ReplaceRuntimeClone(state, changed)) {
        return Fail("the state cannot be changed");
    }
    const auto restored = sandbox.RestoreState(state);
    if (!restored) return Fail(restored.Error().diagnostic);
    std::vector<PhysicsSandboxInputEvent> inputs(2u);
    inputs[0].action = PhysicsSandboxInputAction::Accelerate;
    inputs[1].action = PhysicsSandboxInputAction::Brake;
    for (PhysicsSandboxInputEvent &input : inputs) {
        input.timeMs = static_cast<std::int32_t>(timeMs);
        input.value.kind = PhysicsSandboxInputValueKind::Switch;
        input.value.switchState = PhysicsSandboxSwitchState::Pressed;
    }
    const auto replaced = sandbox.ReplaceInputWindow(
            static_cast<std::int64_t>(timeMs),
            static_cast<std::int64_t>(timeMs) + 10 * TicksAfter, inputs);
    return replaced || Fail(replaced.Error().diagnostic);
}

bool SameOnBothEngines(const std::string &packs, const std::string &path) {
    auto reference = Load(packs, path, SimulationBackend::Reference);
    auto optimized = Load(packs, path, SimulationBackend::OptimizedCpu);
    if (!reference || !optimized) return false;
    const auto inputs = reference->ReadInputs();
    if (!inputs) return Fail(inputs.Error().diagnostic);

    std::uint32_t burnouts = 0u;
    std::uint32_t capped = 0u;
    for (std::uint32_t at = 0u; at + TicksBetween <= MostTicks;) {
        const auto view = reference->AdvanceTicks(TicksBetween);
        if (!view || !optimized->AdvanceTicks(TicksBetween)) break;
        at += TicksBetween;
        const std::uint64_t timeMs = view.Value().timeMs;
        const auto expectedState = reference->CaptureState();
        const auto state = optimized->CaptureState();
        if (!expectedState || !state) return Fail("no state");
        for (const float forward : ForwardSpeeds) {
            for (const float side : SideSpeeds) {
                if (!GoOn(*reference, expectedState.Value(), timeMs, forward,
                          side) ||
                    !GoOn(*optimized, state.Value(), timeMs, forward, side)) {
                    return false;
                }
                bool began = false;
                for (std::uint32_t tick = 1u; tick <= TicksAfter; ++tick) {
                    const auto expected = reference->AdvanceTicks(1u);
                    const auto got = optimized->AdvanceTicks(1u);
                    if (!expected || !got) {
                        if (!expected != !got) {
                            return Fail("one engine stops");
                        }
                        break;
                    }
                    began = began || expected.Value().car.burnoutPhase == 2u;
                    if (tick == 1u && began && forward > BurnoutSpeed) {
                        ++capped;
                    }
                    const auto expectedHash = Hash(*reference);
                    const auto hash = Hash(*optimized);
                    if (!expectedHash || !hash) return Fail("no state");
                    if (*expectedHash != *hash) {
                        return Fail("the engines differ " +
                                    std::to_string(tick) + " ticks after " +
                                    std::to_string(timeMs) +
                                    " ms, forwards " +
                                    std::to_string(forward) + ", sideways " +
                                    std::to_string(side));
                    }
                }
                burnouts += began;
            }
        }
        // Back to the replay's own drive.
        const std::int64_t from = static_cast<std::int64_t>(timeMs);
        const std::int64_t to = from + 10 * TicksAfter;
        std::vector<PhysicsSandboxInputEvent> own;
        for (const PhysicsSandboxInputEvent &input : inputs.Value()) {
            if (input.timeMs >= from && input.timeMs <= to) {
                own.push_back(input);
            }
        }
        if (!reference->RestoreState(expectedState.Value()) ||
            !optimized->RestoreState(state.Value()) ||
            !reference->ReplaceInputWindow(from, to, own) ||
            !optimized->ReplaceInputWindow(from, to, own)) {
            return Fail("cannot go back to the drive");
        }
    }
    std::cout << burnouts << " burnouts, " << capped
              << " of them only because of the cap\n";
    return capped != 0u || Fail("no burnout began because of the cap");
}

}  // namespace

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    const char *packs = std::getenv("FOREVERVALIDATOR_TEST_PACKS");
    if (packs == nullptr || *packs == '\0') {
        std::cerr << "FOREVERVALIDATOR_TEST_PACKS is not set\n";
        return 77;
    }
    return SameOnBothEngines(packs, argv[1]) ? 0 : 1;
}
