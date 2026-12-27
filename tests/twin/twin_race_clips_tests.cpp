// Twin on TMUnlimiter maps whose clips or triggers change the car or whose blocks move, against the exact engine.
//
//   twin_race_clips_tests REPLAY...   packs from FOREVERVALIDATOR_TEST_PACKS (not set: skipped, exit 77)
//
// Per replay, every tick from the exact state of the tick before:
//   - the clips' progress and the car they leave are the exact engine's;
//   - the body's force scale and damping are the exact engine's on 99.9% of the ticks, and the speed within float noise
//     on 99% and on every tick at a clip or trigger and after it (a change that comes a substep late or not at all is
//     far outside it), without the ticks that the last digit of the car's place or speed decides;
//   - the moving blocks' clock is the exact engine's;
//   - the car's magnets pull where the exact engine's do;
//   - at least one clip or trigger does something, or the map's blocks move, or the car has magnets;
// and the batch runner of every instruction set gives the same bits as the ticks one by one, at 8 and 16 lanes, from
// starts all over the replay: lanes with different cars in one pass.
#include <forevervalidator/experimental/physics_sandbox.h>
#include <forevervalidator/experimental/twin.h>
#include <forevervalidator/native.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "race_clip_cars.h"
#include "tw_isa.h"
#include "tw_state.h"
#include "twin_api_internal.h"
#include "twin_world_build.h"
#include "twin_world_packs.h"

namespace fv = forevervalidator;
namespace fvx = fv::experimental;
namespace tx = fvx::twin;
using tw::model::TwinState;

namespace {

int failures = 0;

void Check(bool ok, const std::string &what) {
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "FAILED: %s\n", what.c_str());
}

struct Windows {
    static constexpr std::uint32_t kTicks = 120u, kEvery = 25u;
    std::vector<TwinState> starts;
    std::vector<std::uint32_t> first;
    const std::vector<std::uint32_t> *controls = nullptr;
    std::vector<std::vector<TwinState>> reference;
    std::size_t next = 0u;
    int differ = 0, ticks = 0;

    std::uint32_t Count(std::size_t i) const {
        return std::min<std::uint32_t>(kTicks, static_cast<std::uint32_t>(controls->size()) - first[i]);
    }
    void Step(const tx::TwinWorld &world) {
        for (std::size_t i = 0; i < starts.size(); ++i) {
            tx::TwinState state = tx::internal::FromModel(starts[i]);
            reference.emplace_back();
            for (std::uint32_t t = 0; t < Count(i); ++t) {
                tx::TwinEvents events;
                tx::TwinStep(world, state, (*controls)[first[i] + t], &events);
                reference.back().push_back(tx::internal::ToModel(state));
            }
        }
    }
};

void TestBatch(const std::string &name, const tx::TwinWorld &world, Windows &windows) {
    const auto &impl = world.Internal();
    for (int kind = 0; kind < tw::isa::kKinds; ++kind) {
        const tw::isa::TickTable *table = tw::isa::Table(static_cast<tw::isa::Kind>(kind));
        if (table == nullptr || !tw::isa::Supported(static_cast<tw::isa::Kind>(kind))) continue;
        tw::isa::TickInputs in;
        in.view = &impl.packs->view;
        in.shapes = &impl.packs->shapes;
        in.collisionStage = impl.packs->collisionName.c_str();
        in.car = impl.model.car;
        in.clips = impl.model.clips;
        in.water = impl.model.water;
        in.race = impl.model.race;
        in.policy = impl.model.policy;
        const char *why = nullptr;
        void *instance = table->create(in, &why);
        if (instance == nullptr) {
            Check(false, name + ": no instance of " + table->name);
            continue;
        }
        for (const int lanes : {8, 16}) {
            // wide and narrow paths: the second time all of them are narrow
            for (const bool wide : {true, false}) {
                tw::isa::BatchPolicy policy;
                policy.lanes = lanes;
                policy.fullState = true;
                if (!wide) policy.forcesMinLanes = policy.respondMinLanes = 100;
                void *batch = table->newBatch(instance, policy);
                if (batch == nullptr) continue;
                windows.next = 0u;
                windows.differ = windows.ticks = 0;
                tw::isa::BatchCallbacks calls;
                calls.user = &windows;
                calls.next = [](void *user, tw::isa::BatchJob *job) {
                    Windows &w = *static_cast<Windows *>(user);
                    if (w.next == w.starts.size()) return false;
                    const std::size_t i = w.next++;
                    job->id = i;
                    job->start = &w.starts[i];
                    job->controls = w.controls->data() + w.first[i];
                    job->ticks = w.Count(i);
                    return true;
                };
                calls.evaluate = [](void *user, const tw::isa::BatchTick &tick) {
                    Windows &w = *static_cast<Windows *>(user);
                    ++w.ticks;
                    w.differ += std::memcmp(tick.state, &w.reference[static_cast<std::size_t>(tick.id)][tick.tick],
                                            sizeof(TwinState)) != 0;
                    return true;
                };
                calls.done = [](void *, std::uint64_t, std::uint32_t) {};
                tw::isa::BatchStats stats;
                table->runBatch(batch, calls, &stats);
                table->destroyBatch(batch);
                Check(windows.ticks > 0 && windows.differ == 0,
                      name + ": " + table->name + " with " + std::to_string(lanes) + (wide ? " lanes" : " narrow lanes") +
                              " differs on " + std::to_string(windows.differ) + " of " + std::to_string(windows.ticks) + " ticks");
            }
        }
        table->destroy(instance);
    }
}

double SpeedError(const TwinState &a, const TwinState &b) {
    double sum = 0.0;
    for (int i = 0; i < 3; ++i) sum += static_cast<double>(a.vel[i] - b.vel[i]) * (a.vel[i] - b.vel[i]);
    return std::sqrt(sum);
}

double PlaceError(const TwinState &a, const TwinState &b) {
    double most = 0.0;
    for (int i = 0; i < 3; ++i) {
        most = std::max(most, std::fabs(static_cast<double>(a.pos[i]) - b.pos[i]));
        most = std::max(most, std::fabs(static_cast<double>(a.angVel[i]) - b.angVel[i]));
    }
    return most;
}

// Whether the car is where a clip runs a script.
bool AtScript(const RaceClipTables &tables, const TwinState &s) {
    if (tables.clipScripts == nullptr) return false;
    const std::int32_t clip = race_clips::ClipAt(tables, {s.pos[0], s.pos[1], s.pos[2]});
    return clip != RaceClipProgress::None && tables.clipScripts[clip].size != 0u;
}

// Whether two cars' magnets pull the same way: the axis is stored to 1e-4.
bool SamePull(const TwinState &a, const TwinState &b) {
    const auto up = [](const TwinState &s) {
        return s.magnetPull != 0u ? tw::model::UnpackPull(s.magnetPull) : tw::model::V3{0.0f, 1.0f, 0.0f};
    };
    const tw::model::V3 p = up(a), q = up(b);
    return (a.magnetPull & tw::model::kPullStrong) == (b.magnetPull & tw::model::kPullStrong) &&
           std::fabs(p.x - q.x) < 3.0e-4f && std::fabs(p.y - q.y) < 3.0e-4f && std::fabs(p.z - q.z) < 3.0e-4f;
}

// Whether the last digit of the car's place or speed decides a tick: a wheel that only just touches. A small car at
// 1000 km/h has many such ticks, and no engine but the exact one gets them right.
bool LastDigitDecides(const tx::TwinWorld &world, const TwinState &before, std::uint32_t controls, const TwinState &after) {
    for (int which = 0; which < 24; ++which) {
        TwinState nudged = before;
        float &value = which < 12 ? nudged.pos[which % 3] : nudged.vel[which % 3];
        const float to = which / 3 % 2 == 0 ? 1.0e9f : -1.0e9f;
        for (int step = 0; step <= which / 6 % 2; ++step) value = std::nextafter(value, to);
        tx::TwinState state = tx::internal::FromModel(nudged);
        tx::TwinEvents events;
        tx::TwinStep(world, state, controls, &events);
        const TwinState other = tx::internal::ToModel(state);
        if (SpeedError(other, after) > 1.0e-3 || other.groundedPrev != after.groundedPrev) return true;
    }
    return false;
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
    const tx::TwinWorld &world = *compiled;
    const auto &twinPacks = *world.Internal().packs;
    if (twinPacks.Clips() == nullptr) return Check(false, name + ": no clip or trigger changes the car");
    auto inputs = sandbox.ReadInputs();
    auto state = sandbox.CaptureState();
    if (!inputs || !state) return Check(false, name + ": no inputs");
    auto controls = tx::TwinControlsFromEvents(world, inputs.Value(), 10u,
                                               static_cast<std::uint32_t>(loaded.Value().durationMs / 10) + 301u);
    auto imported = tx::TwinImportState(world, state.Value());
    if (!controls || !imported)
        return Check(false, name + ": no twin state: " + (controls ? imported.Error().diagnostic : controls.Error().diagnostic));
    std::vector<std::uint32_t> ticks(controls.Value().ticks.begin(), controls.Value().ticks.end());
    TwinState before = tx::internal::ToModel(imported.Value());
    Windows windows;
    windows.controls = &ticks;
    std::vector<double> errors;
    double atClips = 0.0;          // on the ticks that end with a clip or trigger, and the ones after them
    std::uint32_t sinceClip = 2u;
    bool acting = false;           // the clips' progress changed on the tick before
    int acted = 0, scripted = 0, progressDiffers = 0, cars = 0, undecided = 0, feedbackDiffers = 0, pulled = 0, pullDiffers = 0;
    double placed = 0.0;
    std::vector<bool> seen(twinPacks.clipCars.size(), false);
    std::string where;
    bool finished = false;
    // the race's end, or the recording's
    const std::size_t end = std::min<std::size_t>(ticks.size(), before.tickMs / 10 + loaded.Value().durationMs / 10);
    for (std::uint32_t tick = before.tickMs / 10; tick < end && !finished; ++tick) {
        auto advanced = sandbox.AdvanceTicks(1);
        if (!advanced) return Check(false, name + ": the exact engine stopped");
        finished = advanced.Value().raceCompleted;
        auto captured = sandbox.CaptureState();
        if (!captured) return Check(false, name + ": no state");
        auto after = tx::TwinImportState(world, captured.Value());
        if (!after) return Check(false, name + ": a state does not import: " + after.Error().diagnostic);
        const TwinState game = tx::internal::ToModel(after.Value());
        if (tick % Windows::kEvery == 0u) {
            windows.starts.push_back(before);
            windows.first.push_back(tick);
        }
        tx::TwinState stepped = tx::internal::FromModel(before);
        tx::TwinEvents events;
        tx::TwinStep(world, stepped, ticks[tick], &events);
        const TwinState twin = tx::internal::ToModel(stepped);
        // (which of two equal cars' numbers the body still has does not matter)
        tw::model::CarTickIn a{}, b{};
        tw::model::SetOldFeedback(twinPacks.clips, twin, a);
        tw::model::SetOldFeedback(twinPacks.clips, game, b);
        const auto t = tw::model::ProgressOf(twinPacks.clips, twin.raceClips), g = tw::model::ProgressOf(twinPacks.clips, game.raceClips);
        const double error = SpeedError(twin, game);
        const bool open = (error > 1.0e-3 || twin.groundedPrev != game.groundedPrev) &&
                          LastDigitDecides(world, before, ticks[tick], twin);
        undecided += open;
        if (t != g || twin.raceClips.raceStarted != game.raceClips.raceStarted || twin.raceClips.blockTicks != game.raceClips.blockTicks) {
            if (progressDiffers++ == 0) where = " (first at " + std::to_string(game.tickMs) + " ms)";
        }
        feedbackDiffers += !open && (a.oldScale != b.oldScale || a.oldDamping != b.oldDamping);
        pulled += game.magnetPull != 0u;
        pullDiffers += !SamePull(twin, game);
        // (a clip that works on every tick leaves nothing to look at around it: all ticks count alike then)
        const bool acts = tw::model::ProgressOf(twinPacks.clips, before.raceClips) != g;
        if (acts) {
            ++acted;
            if (!acting) sinceClip = 0u;
        }
        acting = acts;
        // (a script leaves nothing in the progress, and can move the car)
        if (AtScript(twinPacks.clips.tables, before) || AtScript(twinPacks.clips.tables, game)) {
            ++scripted;
            sinceClip = 0u;
            if (!open) placed = std::max(placed, PlaceError(twin, game));
        }
        if (!seen[g.setup]) {
            seen[g.setup] = true;
            ++cars;
        }
        if (!open) errors.push_back(error);
        if (sinceClip++ < 2u && !open) atClips = std::max(atClips, error);
        before = game;
    }
    Check(pullDiffers == 0, name + ": the magnets pull another way on " + std::to_string(pullDiffers) + " ticks");
    Check(acted != 0 || scripted != 0 || pulled != 0 || twinPacks.clips.blocks != nullptr, name + ": no clip or trigger did anything");
    Check(progressDiffers == 0, name + ": the clips' progress or the blocks' clock differs on " + std::to_string(progressDiffers) + " ticks" + where);
    Check(static_cast<std::size_t>(feedbackDiffers) * 1000u <= errors.size(),
          name + ": the body's force scale or damping differs on " + std::to_string(feedbackDiffers) + " ticks");
    std::sort(errors.begin(), errors.end());
    const double p99 = errors[(errors.size() - 1u) * 99u / 100u], largest = errors.back();
    std::printf("%s: %zu ticks, %d cars of %zu, the clips' progress changed %d times, magnets pull on %d ticks; speed error: median %.1e, 99%% %.1e, largest %.1e, at clips %.1e m/s; a last digit decides %d ticks\n",
                name.c_str(), errors.size(), cars, twinPacks.clipCars.size(), acted, pulled, errors[errors.size() / 2u], p99, largest, atClips, undecided);
    Check(p99 < 1.0e-3 && atClips < 1.0e-3, name + ": the speed leaves the exact engine's by more than float noise");
    if (scripted != 0) std::printf("%s: %d ticks at a script, place and spin within %.1e\n", name.c_str(), scripted, placed);
    Check(placed < 1.0e-3, name + ": a script puts the car elsewhere or turns it otherwise");
    windows.Step(world);
    TestBatch(name, world, windows);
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
