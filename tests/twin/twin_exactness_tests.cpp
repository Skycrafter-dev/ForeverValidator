// Twin against the exact engine on real replays, one tick at a time: every tick starts from the exact state, so an
// error is that tick's own. The replays in tests/data/twin are records of three maps that amplify the smallest
// difference (tmnf.exchange 3794303, 7134649, 5148372); placed-*: a start on two overlapping blocks, a respawn.
//
//   twin_exactness_tests REPLAY...   packs from FOREVERVALIDATOR_TEST_PACKS (not set: skipped, exit 77)
//
// Per replay:
//   - the noise collision stage (the product's) and the exact stage step to the same bits;
//   - the wheels' contacts, materials and blocks are the game's on every tick;
//   - on the ground the angular velocity is within float noise of the game's: 99% of the ticks within 2e-6 rad/s, all
//     within 2e-5 (levers without the game's world rounding: 2e-5 and 1e-4 rad/s, and a systematic drift);
//   - a car that has not turned yet has its spawn's rotation matrix, not its quaternion's, on the game's ticks; a run on
//     its own from the start, and from each respawn, has the game's position bit for bit for 10 ticks (not longer: on
//     placed-13345274 the exact engine itself is 0.3 m away a second after the respawn if it starts 1 ulp aside);
//   - the batch runner of every instruction set gives the same bits as the ticks one by one, at 8 and 16 lanes.
// placed-*: the wheels' checks on the ticks of a car that has not turned yet only (later the car drives on coplanar
// blocks, where the last ulp of the pose picks the block, in the exact engine too).
#include <forevervalidator/experimental/physics_sandbox.h>
#include <forevervalidator/experimental/twin.h>
#include <forevervalidator/native.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <malloc.h>
#endif

#include "tw_isa.h"
#include "tw_state.h"
#include "twin_api_internal.h"
#include "twin_world_packs.h"

namespace fv = forevervalidator;
namespace fvx = fv::experimental;
namespace tx = fvx::twin;

// Every allocation starts as words of 1, a valid spawn rotation id: a pose that reaches the collision with its
// placedRot never written gets a spawn's matrix every time, not only when the heap happens to hold one.
namespace {
void *Filled(std::size_t size, std::size_t align) {
    size = (size + align - 1u) / align * align;
    if (size == 0u) size = align;
#if defined(_WIN32)
    void *p = _aligned_malloc(size, align);
#else
    void *p = std::aligned_alloc(align, size);
#endif
    if (p == nullptr) throw std::bad_alloc();
    std::uint32_t *words = static_cast<std::uint32_t *>(p);
    std::fill(words, words + size / 4u, 1u);
    return p;
}
void Release(void *p) noexcept {
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}
}  // namespace

void *operator new(std::size_t size) { return Filled(size, 16u); }
void *operator new[](std::size_t size) { return Filled(size, 16u); }
void *operator new(std::size_t size, std::align_val_t align) { return Filled(size, std::max<std::size_t>(16u, static_cast<std::size_t>(align))); }
void *operator new[](std::size_t size, std::align_val_t align) { return Filled(size, std::max<std::size_t>(16u, static_cast<std::size_t>(align))); }
void operator delete(void *p) noexcept { Release(p); }
void operator delete[](void *p) noexcept { Release(p); }
void operator delete(void *p, std::size_t) noexcept { Release(p); }
void operator delete[](void *p, std::size_t) noexcept { Release(p); }
void operator delete(void *p, std::align_val_t) noexcept { Release(p); }
void operator delete[](void *p, std::align_val_t) noexcept { Release(p); }
void operator delete(void *p, std::size_t, std::align_val_t) noexcept { Release(p); }
void operator delete[](void *p, std::size_t, std::align_val_t) noexcept { Release(p); }

namespace {

int failures = 0;

void Check(bool ok, const std::string &what) {
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "FAILED: %s\n", what.c_str());
}

// Windows of the replay's own controls, each from an exact state, through one variant's batch runner: every tick's state
// is TwinStep's.
struct Windows {
    static constexpr std::uint32_t kTicks = 100u;
    std::vector<tx::TwinState> starts;
    std::vector<std::uint32_t> first;            // each window's first tick
    std::vector<std::uint32_t> controls;         // per tick of the replay
    std::vector<std::vector<tw::model::TwinState>> reference;
    std::size_t next = 0u;
    int differ = 0, ticks = 0;

    void Reference(const tx::TwinWorld &world) {
        for (std::size_t i = 0; i < starts.size(); ++i) {
            tx::TwinState state = starts[i];
            reference.emplace_back();
            for (std::uint32_t t = 0; t < Count(i); ++t) {
                tx::TwinEvents events;
                tx::TwinStep(world, state, controls[first[i] + t], &events);
                reference.back().push_back(tx::internal::ToModel(state));
            }
        }
    }
    std::uint32_t Count(std::size_t i) const {
        return std::min<std::uint32_t>(kTicks, static_cast<std::uint32_t>(controls.size()) - first[i]);
    }
};

void TestBatch(const std::string &name, const tx::TwinWorld &world, Windows &windows) {
    const auto &impl = world.Internal();
    std::vector<tw::model::TwinState> starts;
    for (const tx::TwinState &s : windows.starts) starts.push_back(tx::internal::ToModel(s));
    struct User {
        Windows *w;
        const std::vector<tw::model::TwinState> *starts;
    } user{&windows, &starts};
    for (int kind = 0; kind < tw::isa::kKinds; ++kind) {
        const tw::isa::TickTable *table = tw::isa::Table(static_cast<tw::isa::Kind>(kind));
        if (table == nullptr || !tw::isa::Supported(static_cast<tw::isa::Kind>(kind))) continue;
        tw::isa::TickInputs in;
        in.view = &impl.packs->view;
        in.shapes = &impl.packs->shapes;
        in.collisionStage = impl.packs->collisionName.c_str();
        in.car = impl.model.car;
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
            tw::isa::BatchPolicy policy;
            policy.lanes = lanes;
            policy.fullState = true;
            void *batch = table->newBatch(instance, policy);
            if (batch == nullptr) continue;
            windows.next = 0u;
            windows.differ = windows.ticks = 0;
            tw::isa::BatchCallbacks calls;
            calls.user = &user;
            calls.next = [](void *u, tw::isa::BatchJob *job) {
                User &x = *static_cast<User *>(u);
                if (x.w->next == x.starts->size()) return false;
                const std::size_t i = x.w->next++;
                job->id = i;
                job->start = &(*x.starts)[i];
                job->controls = x.w->controls.data() + x.w->first[i];
                job->ticks = x.w->Count(i);
                return true;
            };
            calls.evaluate = [](void *u, const tw::isa::BatchTick &tick) {
                Windows &w = *static_cast<User *>(u)->w;
                ++w.ticks;
                w.differ += std::memcmp(tick.state, &w.reference[static_cast<std::size_t>(tick.id)][tick.tick], sizeof(tw::model::TwinState)) != 0;
                return true;
            };
            calls.done = [](void *, std::uint64_t, std::uint32_t) {};
            tw::isa::BatchStats stats;
            table->runBatch(batch, calls, &stats);
            table->destroyBatch(batch);
            Check(windows.ticks > 0 && windows.differ == 0, name + ": " + table->name + " with " + std::to_string(lanes) + " lanes, stage " + impl.packs->collisionName + ", differs on " +
                                                                    std::to_string(windows.differ) + " of " + std::to_string(windows.ticks) + " ticks");
        }
        table->destroy(instance);
    }
}

void TestReplay(const char *packs, const std::string &path) {
    const std::string name = path.substr(path.find_last_of("/\\") + 1);
    const bool placed = name.rfind("placed-", 0) == 0;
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
    auto noise = tx::CompileTwinWorld(sandbox, fv::TwinPolicy::FvSubsteps, fv::TwinCollision::Noise);
    auto exact = tx::CompileTwinWorld(sandbox, fv::TwinPolicy::FvSubsteps, fv::TwinCollision::Exact);
    auto inputs = sandbox.ReadInputs();
    auto state = sandbox.CaptureState();
    if (!noise || !exact || !inputs || !state) return Check(false, name + ": no twin world");
    const tx::TwinWorld &world = *noise.Value();
    auto controls = tx::TwinControlsFromEvents(world, inputs.Value(), 10u, static_cast<std::uint32_t>(loaded.Value().durationMs / 10) + 301u);
    auto imported = tx::TwinImportState(world, state.Value());
    if (!controls || !imported) return Check(false, name + ": no twin state");
    tx::TwinState before = imported.Value();
    std::vector<double> errors;
    int stageDiffers = 0, contactDiffers = 0;
    bool finished = false;
    Windows windows;
    for (const auto control : controls.Value().ticks) windows.controls.push_back(control);
    tx::TwinState own{};          // the run on its own since the last placement
    std::uint32_t ownTicks = 0u;  // its ticks left to compare
    int placements = 0;
    int placedDiffers = 0, ownDiffers = 0;
    std::uint32_t sinceWindow = 50u;
    for (std::uint32_t tick = tx::internal::ToModel(before).tickMs / 10; tick < controls.Value().ticks.size() && !finished; ++tick) {
        auto advanced = sandbox.AdvanceTicks(1);
        if (!advanced) return Check(false, name + ": the exact engine stopped");
        finished = advanced.Value().raceCompleted;
        auto captured = sandbox.CaptureState();
        auto after = tx::TwinImportState(world, captured.Value());
        if (!after) return Check(false, name + ": a state does not import");
        const tw::model::TwinState start = tx::internal::ToModel(before);
        if (sinceWindow++ >= 50u) {
            windows.starts.push_back(before);
            windows.first.push_back(tick);
            sinceWindow = 1u;
        }
        tx::TwinState a = before, b = before;
        tx::TwinEvents events, unused;
        tx::TwinStep(world, a, controls.Value().ticks[tick], &events);
        tx::TwinStep(*exact.Value(), b, controls.Value().ticks[tick], &unused);
        const tw::model::TwinState game = tx::internal::ToModel(after.Value()), twin = tx::internal::ToModel(a), other = tx::internal::ToModel(b);
        stageDiffers += std::memcmp(twin.pos, other.pos, sizeof twin.pos) != 0 || std::memcmp(twin.quat, other.quat, sizeof twin.quat) != 0 ||
                        std::memcmp(twin.vel, other.vel, sizeof twin.vel) != 0 || std::memcmp(twin.angVel, other.angVel, sizeof twin.angVel) != 0;
        bool contacts = true;
        for (int w = 0; w < 4; ++w)
            contacts = contacts && twin.contact[w] == game.contact[w] && twin.surface[w] == game.surface[w] && twin.peerId[w] == game.peerId[w] &&
                       twin.slipping[w] == game.slipping[w];
        contactDiffers += contacts || (placed && start.placedRot == 0u && events.respawns == 0u) ? 0 : 1;
        placedDiffers += twin.placedRot == game.placedRot ? 0 : 1;
        if (placements == 0 || events.respawns != 0u) {   // the start (a car at rest), a respawn
            own = before;
            ownTicks = 10u;
            ++placements;
        }
        if (ownTicks != 0u) {
            --ownTicks;
            tx::TwinEvents ownEvents;
            tx::TwinStep(world, own, controls.Value().ticks[tick], &ownEvents);
            const tw::model::TwinState o = tx::internal::ToModel(own);
            ownDiffers += std::memcmp(o.pos, game.pos, sizeof o.pos) != 0 || o.placedRot != game.placedRot;
        }
        if (events.wheelContacts != 0u || events.bodyContacts != 0u) {
            double sum = 0.0;
            for (int i = 0; i < 3; ++i) sum += static_cast<double>(twin.angVel[i] - game.angVel[i]) * (twin.angVel[i] - game.angVel[i]);
            errors.push_back(std::sqrt(sum));
        }
        before = after.Value();
    }
    Check(finished, name + ": the replay finishes in the exact engine");
    if (errors.empty()) return Check(false, name + ": no tick on the ground");
    std::sort(errors.begin(), errors.end());
    const double p99 = errors[(errors.size() - 1u) * 99u / 100u], largest = errors.back();
    std::printf("%s: %zu ticks on the ground, angular velocity error: median %.1e, 99%% %.1e, largest %.1e rad/s\n", name.c_str(), errors.size(),
                errors[errors.size() / 2u], p99, largest);
    Check(stageDiffers == 0, name + ": the collision stages differ on " + std::to_string(stageDiffers) + " ticks");
    Check(contactDiffers == 0, name + ": the wheels' contacts differ from the game's on " + std::to_string(contactDiffers) + " ticks");
    Check(placedDiffers == 0, name + ": the placed rotation differs from the game's on " + std::to_string(placedDiffers) + " ticks");
    Check(ownDiffers == 0, name + ": " + std::to_string(ownDiffers) + " of the first ticks after the start or a respawn differ from the game's");
    if (name == "placed-13345274.Replay.Gbx") Check(placements == 2, name + ": the start and one respawn, not " + std::to_string(placements));
    if (!placed) Check(p99 < 2.0e-6 && largest < 2.0e-5, name + ": the angular velocity leaves the game's by more than float noise");
    windows.Reference(world);
    TestBatch(name, world, windows);
    TestBatch(name, *exact.Value(), windows);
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
