// Concurrent first map loads (ForeverTAS loads maps on its search threads and in its race view at
// the same time). Many threads create a sandbox, load a replay and run it at once, from a fresh
// process (the shared default materials are first created during these loads); every run must
// equal the same replay run alone afterwards, bit for bit. Also run under ThreadSanitizer, with
// TSAN_OPTIONS=suppressions=tests/concurrent_load_tsan.supp (OpenSSL's own one-time init only).
// Then copies of one loaded map (ClonePhysicsSandbox) run on other threads while the original runs.
// And a map loaded again on a thread that loaded other maps before equals its first load.
//
//   concurrent_load_tests FOLDER   the replays' folder (kReplays of it), packs from
//                                  FOREVERVALIDATOR_TEST_PACKS (not set: skipped, exit 77)
//
// FOREVERVALIDATOR_TEST_REPLAYS=<a.Replay.Gbx>[:<b>...] (on Windows with ; between them) takes other replays. Every one
// is loaded about ten times: a map with large meshes takes over a minute.
#include <forevervalidator/experimental/physics_sandbox.h>
#include <forevervalidator/native.h>

#include "engine/game/game_random_sequence.h"

#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace forevervalidator;
using namespace forevervalidator::experimental;

constexpr std::uint32_t kTicks = 200u;     // 2 s of each race
constexpr std::uint32_t kStep = 50u;       // a fingerprint every 0.5 s
constexpr unsigned kThreads = 4u;
constexpr unsigned kRounds = 1u;
constexpr const char *kReplays[] = {"tmunlimiter-20-other-car", "tmunlimiter-20-script-air", "puzzle"};
#if defined(_WIN32)
constexpr char kListSeparator = ';';   // (a path has a colon after its drive)
#else
constexpr char kListSeparator = ':';
#endif

struct Run {
    bool ok = false;
    std::string problem;
    std::vector<PhysicsSandboxTransform> bodies;
    std::vector<std::uint32_t> checkpoints;
};

bool Same(const Run &a, const Run &b) {
    if (a.ok != b.ok || a.bodies.size() != b.bodies.size() || a.checkpoints != b.checkpoints) return false;
    for (std::size_t i = 0; i < a.bodies.size(); ++i)
        if (std::memcmp(&a.bodies[i], &b.bodies[i], sizeof(PhysicsSandboxTransform)) != 0) return false;
    return true;
}

Run RunReplay(const std::string &packs, const AssetBytes &replay) {
    Run run;
    auto source = OpenInstalledPackDirectory(packs);
    if (!source) { run.problem = "packs: " + source.Error().diagnostic; return run; }
    auto created = CreatePhysicsSandbox(std::move(source).Value(), {});
    if (!created) { run.problem = "sandbox: " + created.Error().diagnostic; return run; }
    PhysicsSandbox sandbox = std::move(created).Value();
    ReplayIdentity identity;
    identity.name = "concurrent-load";
    auto loaded = sandbox.LoadReplay({replay.data(), replay.size()}, identity);
    if (!loaded) { run.problem = "replay: " + loaded.Error().diagnostic; return run; }
    for (std::uint32_t t = 0; t < kTicks; t += kStep) {
        auto state = sandbox.AdvanceTicks(kStep);
        if (!state) { run.problem = "advance: " + state.Error().diagnostic; return run; }
        run.bodies.push_back(state.Value().body);
        run.checkpoints.push_back(state.Value().checkpointsCollected);
        if (state.Value().raceCompleted) break;
    }
    run.ok = true;
    return run;
}

void Advance(PhysicsSandbox &sandbox, Run &run) {
    for (std::uint32_t t = 0; t < kTicks; t += kStep) {
        auto state = sandbox.AdvanceTicks(kStep);
        if (!state) { run.problem = "advance: " + state.Error().diagnostic; return; }
        run.bodies.push_back(state.Value().body);
        run.checkpoints.push_back(state.Value().checkpointsCollected);
        if (state.Value().raceCompleted) break;
    }
    run.ok = true;
}

// ForeverTAS copies the map its race view loaded into a search (ClonePhysicsSandbox): the copies
// share the source's map, and run on other threads while the source runs on its own.
bool CopiesOnOtherThreads(const std::string &packs, const AssetBytes &replay) {
    PhysicsSandboxOptions options;
    options.backend = SimulationBackend::OptimizedCpu;
    auto source = OpenInstalledPackDirectory(packs);
    if (!source) { std::cerr << "packs: " << source.Error().diagnostic << '\n'; return false; }
    auto created = CreatePhysicsSandbox(std::move(source).Value(), options);
    if (!created) { std::cerr << "sandbox: " << created.Error().diagnostic << '\n'; return false; }
    PhysicsSandbox original = std::move(created).Value();
    ReplayIdentity identity;
    identity.name = "concurrent-copy";
    if (!original.LoadReplay({replay.data(), replay.size()}, identity)) { std::cerr << "copy replay\n"; return false; }
    auto start = original.CaptureState();
    if (!start) { std::cerr << "capture\n"; return false; }
    Run alone;
    Advance(original, alone);
    if (!alone.ok || !original.RestoreState(start.Value())) { std::cerr << "original: " << alone.problem << '\n'; return false; }
    std::vector<Run> copies(kThreads);
    std::vector<std::optional<PhysicsSandbox>> made(kThreads);
    for (unsigned i = 0; i < kThreads; ++i) {
        auto copy = ClonePhysicsSandbox(original);
        if (!copy) { std::cerr << "clone: " << copy.Error().diagnostic << '\n'; return false; }
        made[i].emplace(std::move(copy).Value());
    }
    Run again;
    std::vector<std::thread> threads;
    for (unsigned i = 0; i < kThreads; ++i)
        threads.emplace_back([&, i] { Advance(*made[i], copies[i]); made[i].reset(); });
    Advance(original, again);
    for (std::thread &t : threads) t.join();
    bool okay = Same(again, alone);
    for (unsigned i = 0; i < kThreads; ++i)
        if (!Same(copies[i], alone)) { std::cerr << "copy " << i << " differs from the original run alone\n"; okay = false; }
    return okay;
}

// A thread that loaded other maps before (a search thread, the race view's) builds the same map as a fresh one:
// block variants come from the game's random sequence, started where a validation starts it at every load.
// The game's random sequence right after a load: where the map's block variants left it. Equal for equal
// starts (the same blocks were drawn), so a load that started elsewhere shows here even if its car missed them.
std::uint32_t SequenceAfterLoad(const std::string &packs, const AssetBytes &replay) {
    auto source = OpenInstalledPackDirectory(packs);
    if (!source) return 0u;
    auto created = CreatePhysicsSandbox(std::move(source).Value(), {});
    if (!created) return 0u;
    PhysicsSandbox sandbox = std::move(created).Value();
    ReplayIdentity identity;
    identity.name = "variants";
    if (!sandbox.LoadReplay({replay.data(), replay.size()}, identity)) return 0u;
    return tmnf::simulation::CaptureGameRandomState();
}

bool LoadsAfterOtherLoads(const std::string &packs, const std::vector<AssetBytes> &replays) {
    const std::uint32_t drawnFirst = SequenceAfterLoad(packs, replays[0]);
    const Run first = RunReplay(packs, replays[0]);
    if (!first.ok) { std::cerr << "first load: " << first.problem << '\n'; return false; }
    for (int i = 0; i < 3; ++i)
        for (const AssetBytes &other : replays) RunReplay(packs, other);  // draws from the sequence on this thread
    const Run again = RunReplay(packs, replays[0]);
    Run elsewhere;
    std::thread worker([&] {
        for (const AssetBytes &other : replays) RunReplay(packs, other);
        elsewhere = RunReplay(packs, replays[0]);
    });
    worker.join();
    const std::uint32_t drawnAgain = SequenceAfterLoad(packs, replays[0]);
    std::uint32_t drawnElsewhere = 0u;
    std::thread other([&] {
        for (const AssetBytes &map : replays) SequenceAfterLoad(packs, map);
        drawnElsewhere = SequenceAfterLoad(packs, replays[0]);
    });
    other.join();
    bool okay = true;
    if (drawnFirst == 0u || drawnAgain != drawnFirst || drawnElsewhere != drawnFirst) {
        std::cerr << "block variants depend on what the thread loaded before (sequence after the load: first "
                  << drawnFirst << ", again " << drawnAgain << ", on another thread " << drawnElsewhere << ")\n";
        okay = false;
    }
    if (!Same(again, first)) { std::cerr << "the same map loaded again on the same thread differs\n"; okay = false; }
    if (!Same(elsewhere, first)) { std::cerr << "the same map loaded on a thread that loaded others differs\n"; okay = false; }
    return okay;
}

// The scene remains valid when the originating sandbox dies, and edits to a
// public ReadScene result must never affect later reads or another clone.
bool DetachedScene(const std::string &packs, const AssetBytes &replay) {
    std::optional<PhysicsSandbox> copy;
    std::size_t count = 0;
    {
        auto assets = OpenInstalledPackDirectory(packs);
        if (!assets) return false;
        PhysicsSandboxOptions options;
        options.backend = SimulationBackend::OptimizedCpu;
        auto origin = CreatePhysicsSandbox(std::move(assets).Value(), options);
        if (!origin || !origin.Value().LoadReplay({replay.data(), replay.size()}, {"scene-lifetime"})) return false;
        auto visible = origin.Value().ReadScene();
        if (!visible || visible.Value().collisionTriangles.empty()) return false;
        count = visible.Value().collisionTriangles.size();
        auto clone = ClonePhysicsSandbox(origin.Value());
        if (!clone) return false;
        copy.emplace(std::move(clone).Value());
        // This is caller-owned and may be changed after cloning.
        visible.Value().collisionTriangles.clear();
        auto again = origin.Value().ReadScene();
        if (!again || again.Value().collisionTriangles.size() != count) return false;
    }
    auto stillHere = copy->ReadScene();
    if (!stillHere || stillHere.Value().collisionTriangles.size() != count) return false;
    stillHere.Value().collisionTriangles.clear();
    auto reread = copy->ReadScene();
    return reread && reread.Value().collisionTriangles.size() == count;
}

std::vector<std::string> Split(const std::string &list) {
    std::vector<std::string> out;
    std::size_t start = 0;
    while (start <= list.size()) {
        const std::size_t end = list.find(kListSeparator, start);
        const std::string item = list.substr(start, end == std::string::npos ? std::string::npos : end - start);
        if (!item.empty()) out.push_back(item);
        if (end == std::string::npos) break;
        start = end + 1;
    }
    return out;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    const char *packsEnv = std::getenv("FOREVERVALIDATOR_TEST_PACKS");
    const char *replaysEnv = std::getenv("FOREVERVALIDATOR_TEST_REPLAYS");
    if (packsEnv == nullptr || *packsEnv == '\0') {
        std::cout << "skipped: FOREVERVALIDATOR_TEST_PACKS not set\n";
        return 77;
    }
    const std::string packs = packsEnv;
    std::vector<std::string> paths = Split(replaysEnv != nullptr ? replaysEnv : "");
    if (paths.empty())
        for (const char *name : kReplays) paths.push_back(std::string(argv[1]) + "/" + name + ".Replay.Gbx");
    std::vector<AssetBytes> replays;
    for (const std::string &path : paths) {
        auto bytes = ReadNativeReplayFile(path);
        if (!bytes) { std::cerr << "cannot read " << path << '\n'; return 1; }
        replays.push_back(std::move(bytes).Value());
    }

    std::vector<std::vector<Run>> rounds(kRounds, std::vector<Run>(kThreads));
    for (unsigned round = 0; round < kRounds; ++round) {
        std::mutex mutex;
        std::condition_variable go;
        unsigned waiting = 0u;
        std::vector<std::thread> threads;
        for (unsigned i = 0; i < kThreads; ++i) {
            threads.emplace_back([&, i] {
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    if (++waiting == kThreads) go.notify_all();
                    else go.wait(lock, [&] { return waiting == kThreads; });
                }
                rounds[round][i] = RunReplay(packs, replays[i % replays.size()]);
            });
        }
        for (std::thread &t : threads) t.join();
    }

    bool okay = true;
    for (std::size_t r = 0; r < replays.size(); ++r) {
        const Run alone = RunReplay(packs, replays[r]);
        if (!alone.ok) { std::cerr << "replay " << r << " alone: " << alone.problem << '\n'; return 1; }
        for (unsigned round = 0; round < kRounds; ++round)
            for (unsigned i = r; i < kThreads; i += static_cast<unsigned>(replays.size())) {
                const Run &run = rounds[round][i];
                if (!Same(run, alone)) {
                    std::cerr << "round " << round << " thread " << i << " (replay " << r << ") differs from the run alone"
                              << (run.ok ? "" : ": " + run.problem) << '\n';
                    okay = false;
                }
            }
    }
    if (!CopiesOnOtherThreads(packs, replays[0])) okay = false;
    if (!LoadsAfterOtherLoads(packs, replays)) okay = false;
    std::cout << (okay ? "PASS" : "FAIL") << ": " << kRounds << " rounds of " << kThreads << " concurrent loads of "
              << replays.size() << " replays, each equal to its run alone\n";
    if (!DetachedScene(packs, replays.front())) {
        std::cerr << "clone did not retain its own readable scene after source destruction\n";
        return 1;
    }
    return okay ? 0 : 1;
}
