// Twin on TMUnlimiter 2.0 maps with scripts, against the exact engine.
//
//   twin_script_tests REPLAY...   packs from FOREVERVALIDATOR_TEST_PACKS (not set: skipped, exit 77)
//
// Per replay, every tick from the exact state of the tick before:
//   - the speed is within float noise of the exact engine's on 99% of the ticks;
//   - the car has its race's progress, body, size and tuning on every tick whose speed is;
//   - so has the scripts' memory: the same words, or numbers that are nearly the same.
#include <forevervalidator/experimental/physics_sandbox.h>
#include <forevervalidator/experimental/twin.h>
#include <forevervalidator/native.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "simulation/control/replay_control_timeline.h"
#include "simulation/runtime/replay_simulation_session.h"
#include "twin_api_internal.h"
#include "twin_script_physics.h"
#include "twin_world_build.h"
#include "twin_world_packs.h"
#include "validation/api/physics_sandbox_twin_test_access.h"

namespace fv = forevervalidator;
namespace fvx = fv::experimental;
namespace tx = fvx::twin;
using Access = fvx::twin_test::PhysicsSandboxTwinTestAccess;
using fv::simulation::CudaCandidatePhysicsState;

namespace {

int failures = 0;

void Check(bool ok, const std::string &what) {
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "FAILED: %s\n", what.c_str());
}

double Away(const GmVec3 &a, const GmVec3 &b) {
    return std::max({std::fabs(double(a.x) - b.x), std::fabs(double(a.y) - b.y), std::fabs(double(a.z) - b.z)});
}

// The same word, or a number that is nearly the same.
bool NearlySame(std::uint32_t a, std::uint32_t b) {
    if (a == b) return true;
    float x, y;
    std::memcpy(&x, &a, sizeof x);
    std::memcpy(&y, &b, sizeof y);
    if (!std::isfinite(x) || !std::isfinite(y)) return false;
    return std::fabs(double(x) - y) <= 2.0e-3 * std::max({1.0, std::fabs(double(x)), std::fabs(double(y))});
}

// Whether the last digit of the car's place or speed decides a tick, as a wheel that only just touches does.
bool LastDigitDecides(tw::fv::ScriptPhysics &physics, const tw::fv::ScriptStart &before, const ReplayControlTick &tick,
                      const CudaCandidatePhysicsState &after) {
    for (int which = 0; which < 24; ++which) {
        tw::fv::ScriptStart nudged = before;
        GmVec3 &moved = which < 12 ? nudged.car.body.current.position : nudged.car.body.current.linearSpeed;
        float &value = which % 3 == 0 ? moved.x : which % 3 == 1 ? moved.y : moved.z;
        const float to = which / 3 % 2 == 0 ? 1.0e9f : -1.0e9f;
        for (int step = 0; step <= which / 6 % 2; ++step) value = std::nextafter(value, to);
        if (!physics.Begin(nudged) || !physics.Step(tick)) return false;
        const CudaCandidatePhysicsState &other = physics.Car();
        if (Away(other.body.current.linearSpeed, after.body.current.linearSpeed) > 1.0e-3 ||
            Away(other.body.current.position, after.body.current.position) > 1.0e-3 ||
            Away(other.body.current.angularSpeed, after.body.current.angularSpeed) > 1.0e-2 ||
            other.body.parameters.forceScale != after.body.parameters.forceScale ||
            other.vehicle.engine.gearIndex != after.vehicle.engine.gearIndex || other.vehicle.turbo.type != after.vehicle.turbo.type)
            return true;
    }
    return false;
}

// A script can have the car moved in its next step on top of its speed (CHmsStateDyna::linearCorrectionSpeed).
void TestShift(tw::fv::ScriptPhysics &physics, const tw::fv::ScriptStart &before, const ReplayControlTick &tick, const std::string &name) {
    if (!physics.Begin(before) || !physics.Step(tick)) return Check(false, name + ": Twin stopped in the test of a moved car");
    const float still = physics.Car().body.current.position.y;
    const double expected = 5.0 * 0.01 / physics.Events().substeps;
    tw::fv::ScriptStart moved = before;
    moved.car.body.current.linearCorrectionSpeed = {0.0f, 5.0f, 0.0f};
    if (!physics.Begin(moved) || !physics.Step(tick)) return Check(false, name + ": Twin stopped with a moved car");
    const double shift = double(physics.Car().body.current.position.y) - still;
    const GmVec3 &left = physics.Car().body.current.linearCorrectionSpeed;
    Check(std::fabs(shift - expected) < 0.3 * expected && left.y == 0.0f,
          name + ": a script moves the car by " + std::to_string(shift) + " m instead of " + std::to_string(expected));
}

void TestReplay(const char *packs, const std::string &path) {
    const std::string name = path.substr(path.find_last_of("/\\") + 1);
    auto bytes = fv::ReadNativeReplayFile(path, fv::ReplayIdentity{path});
    auto source = fv::OpenInstalledPackDirectory(packs);
    if (!bytes || !source) return Check(false, name + ": cannot read the replay or the packs");
    fvx::PhysicsSandboxOptions options;
    options.backend = fv::SimulationBackend::OptimizedCpu;
    auto created = fvx::CreatePhysicsSandbox(std::move(source).Value(), options);
    if (!created) return Check(false, name + ": no sandbox");
    fvx::PhysicsSandbox sandbox = std::move(created).Value();
    auto loaded = sandbox.LoadReplay({bytes.Value().data(), bytes.Value().size()}, fv::ReplayIdentity{path});
    if (!loaded) return Check(false, name + ": does not load");
    // (CompileTwinWorld takes Stadium maps only, a search all of them)
    std::string why;
    const auto compiled = tw::fv::BuildTwinWorldFromSandbox(sandbox, fv::TwinPolicy::FvSubsteps, fv::TwinCollision::Noise, {}, &why);
    if (!compiled) return Check(false, name + ": " + why);
    const auto &twinPacks = *compiled->Internal().packs;
    if (twinPacks.scripts == nullptr) return Check(false, name + ": the map has no scripts");
    const auto physics = std::make_unique<tw::fv::ScriptPhysics>(twinPacks);

    tw::fv::ScriptStart before, game;
    const auto take = [&](tw::fv::ScriptStart *to) {
        auto state = sandbox.CaptureState();
        if (!state) return false;
        const auto clone = Access::RuntimeClone(state.Value());
        return clone != nullptr && tw::fv::ImportScriptStart(*clone, to, &why);
    };
    if (!take(&before)) return Check(false, name + ": no state " + why);
    std::vector<double> errors;
    std::uint32_t raceDiffers = 0u, bodyDiffers = 0u, memoryDiffers = 0u, finishes = 0u, memoryWords = 0u, changes = 0u, undecided = 0u;
    bool shifted = false;
    std::string first;
    const std::int64_t end = loaded.Value().durationMs;
    ReplayControlTick tick;
    while (Access::NextTick(sandbox, &tick)) {
        auto advanced = sandbox.AdvanceTicks(1);
        if (!advanced || !take(&game)) return Check(false, name + ": the exact engine stopped");
        if (!physics->Begin(before) || !physics->Step(tick)) return Check(false, name + ": Twin stopped at " + std::to_string(tick.timeMs) + " ms");
        const CudaCandidatePhysicsState &a = game.car, &b = physics->Car();
        // in the air (a car that touches something is held back), and no script puts it anywhere
        const auto &from = before.car.body.current;
        const GmVec3 glide = {from.position.x + 0.01f * from.linearSpeed.x, from.position.y + 0.01f * from.linearSpeed.y,
                              from.position.z + 0.01f * from.linearSpeed.z};
        const bool flies = physics->Events().wheelContacts + physics->Events().bodyContacts == 0u && Away(glide, b.body.current.position) < 0.01;
        // (of a car at 1400 m/s, which takes 90 steps a tick, two last digits a step are more than a millimetre a second)
        const GmVec3 &fast = a.body.current.linearSpeed;
        const float most = std::max({std::fabs(fast.x), std::fabs(fast.y), std::fabs(fast.z)});
        const double digits = 2.0 * physics->Events().substeps * (double(std::nextafter(most, 1.0e9f)) - most);
        const double error = Away(fast, b.body.current.linearSpeed) / std::max(1.0, digits / 1.0e-3);
        changes += std::memcmp(&before.car.body.parameters, &a.body.parameters, sizeof a.body.parameters) != 0;
        const auto &m = a.body.parameters, &n = b.body.parameters;
        const auto &v = a.vehicle, &w = b.vehicle;
        std::string other;   // what of the car is not the exact engine's
        const auto differs = [&](const char *what, double x, double y, double most = 0.0) {
            if (std::fabs(x - y) > most) other += std::string(" ") + what + " " + std::to_string(y) + " for " + std::to_string(x);
        };
        differs("place", Away(a.body.current.position, b.body.current.position), 0.0, 1.0e-3);
        differs("spin", Away(a.body.current.angularSpeed, b.body.current.angularSpeed), 0.0, 1.0e-2);
        differs("mass", m.mass, n.mass);
        differs("force scale", m.forceScale, n.forceScale);
        differs("damping", m.linearDampingScale, n.linearDampingScale);
        differs("centre", Away(m.localCenterOfMass, n.localCenterOfMass), 0.0);
        differs("engine limit", v.engine.engineInputMax, w.engine.engineInputMax);
        differs("gear", v.engine.gearIndex, w.engine.gearIndex);
        differs("engine off", v.controls.forcedLowSpeedFriction, w.controls.forcedLowSpeedFriction);
        differs("wheel", Away(v.wheels.values[0].restPose.translation, w.wheels.values[0].restPose.translation), 0.0);
        differs("turbo", static_cast<double>(v.turbo.type), static_cast<double>(w.turbo.type));
        const CudaCandidatePhysicsState mine = b;
        const std::vector<std::uint32_t> words = physics->ScriptMemory();
        if ((error > 1.0e-3 || !other.empty()) && LastDigitDecides(*physics, before, tick, mine)) {
            ++undecided;
            std::swap(before, game);
            if (before.car.race.progress.raceGivenUp || before.car.race.progress.raceCompleted) {
                ++finishes;
                break;
            }
            continue;
        }
        errors.push_back(error);
        if ((error > 1.0e-3 || !other.empty()) && std::getenv("TWIN_SCRIPT_TRACE")) {
            const auto &l = a.body.current.linearSpeed, &o = b.body.current.linearSpeed, &q = before.car.body.current.linearSpeed;
            std::printf("  %u ms: speed %.2e%s; from %g %g %g to %g %g %g, exact %g %g %g; steer %g, slope %g; wheels %d%d%d%d body %d, turbo %d, water %d, "
                        "free %d; mass %g scale %g damping %g gravity %g; substeps %u, contacts %u %u\n",
                        tick.timeMs, error, other.c_str(), q.x, q.y, q.z, o.x, o.y, o.z, l.x, l.y, l.z, tick.controls.steering,
                        a.body.current.rotation.basisY.y, v.wheels.values[0].realTime.contactPresent,
                        v.wheels.values[1].realTime.contactPresent, v.wheels.values[2].realTime.contactPresent,
                        v.wheels.values[3].realTime.contactPresent, v.contacts.bodyContactPresent, static_cast<int>(v.turbo.type),
                        v.controls.noGroundFrictionGuard, v.controls.forcedLowSpeedFriction, m.mass, m.forceScale, m.linearDampingScale,
                        a.raceClips.gravity.y, physics->Events().substeps, v.contacts.wheelContactCount, v.contacts.bodyContactCount);
        }
        const auto say = [&](const char *what) {
            if (first.empty()) first = std::string(" (first: ") + what + " at " + std::to_string(tick.timeMs) + " ms)";
        };
        const auto &p = a.race.progress, &q = mine.race.progress;
        if (p.checkpointCount != q.checkpointCount || p.completedLapCount != q.completedLapCount || p.finishCount != q.finishCount ||
            p.raceCompleted != q.raceCompleted || p.raceGivenUp != q.raceGivenUp ||
            p.totalCheckpointEventCount != q.totalCheckpointEventCount ||
            a.raceClips.raceStarted != mine.raceClips.raceStarted || a.raceClips.blockClockMs != mine.raceClips.blockClockMs) {
            ++raceDiffers;
            say("race");
        }
        if (!other.empty()) {
            ++bodyDiffers;
            say(other.c_str() + 1);
        }
        constexpr std::size_t kState = fv::simulation::CudaRaceScriptPlaces::Memory;
        bool same = game.words.size() == words.size() + kState;
        for (std::size_t i = 0; same && i < words.size(); ++i) same = NearlySame(game.words[kState + i], words[i]);
        if (!same) {
            ++memoryDiffers;
            say("memory");
        }
        memoryWords = static_cast<std::uint32_t>(words.size());
        if (flies && !shifted && errors.size() > 100u && a.race.progress.checkpointCount == before.car.race.progress.checkpointCount) {
            TestShift(*physics, before, tick, name);
            shifted = true;
        }
        std::swap(before, game);
        if (before.car.race.progress.raceGivenUp || before.car.race.progress.raceCompleted) {
            ++finishes;
            break;
        }
        if (static_cast<std::int64_t>(tick.timeMs) > end + 4000) break;
    }
    if (errors.empty()) return Check(false, name + ": no ticks");
    const std::size_t count = errors.size();
    std::sort(errors.begin(), errors.end());
    const double p99 = errors[(count - 1u) * 99u / 100u];
    std::printf("%s: %zu ticks to %s, %u words of memory, the body changes %u times; speed error: median %.1e, 99%% %.1e, largest %.1e; race, car and "
                "memory differ on %u, %u and %u ticks%s; a last digit decides %u\n",
                name.c_str(), count, finishes != 0u ? "the race's end" : "the recording's end", memoryWords, changes, errors[count / 2u], p99, errors.back(),
                raceDiffers, bodyDiffers, memoryDiffers, first.c_str(), undecided);
    Check(p99 < 1.0e-3, name + ": the speed leaves the exact engine's by more than float noise");
    Check(raceDiffers == 0u, name + ": the race goes on otherwise");
    Check(bodyDiffers * 500u <= count, name + ": the car is another");
    Check(memoryDiffers * 100u <= count, name + ": the scripts did something else");
}

}  // namespace

int main(int argc, char **argv) {
    const char *packs = std::getenv("FOREVERVALIDATOR_TEST_PACKS");
    if (packs == nullptr || argc < 2) {
        std::puts("skipped: FOREVERVALIDATOR_TEST_PACKS not set, or no replays given");
        return 77;
    }
    for (int i = 1; i < argc; ++i) TestReplay(packs, argv[i]);
    if (failures != 0) std::fprintf(stderr, "%d checks failed\n", failures);
    return failures == 0 ? 0 : 1;
}
