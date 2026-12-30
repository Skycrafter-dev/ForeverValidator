// The exact GPU search on this computer's Radeon card: nine searches of known results, from small batches to large ones (radeon_check.py, which builds and starts it).
//   radeon-check PACKS TESTDATA REPLAYS SECONDS [cuda]
// A line for each search and size: C, search, kernels (new, old), attempts in a batch, attempts/s, longest launch in ms, card memory in MB, scratch bytes a thread, check sum.
// "Known" sums are of two batches. Whatever could begin after SECONDS is left out.
#include <forevervalidator/experimental/physics_sandbox.h>
#include <forevervalidator/native.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

using namespace forevervalidator;
using namespace forevervalidator::experimental;
using Clock = std::chrono::steady_clock;

namespace {
double Since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

std::uint64_t Mix(std::uint64_t h, std::uint64_t v) {
    h = (h ^ v) * 0xff51afd7ed558ccdull;
    return h ^ (h >> 32);
}
std::uint64_t Bits(double v) { std::uint64_t u; std::memcpy(&u, &v, 8); return u; }
std::uint64_t Bits(float v) { std::uint32_t u; std::memcpy(&u, &v, 4); return u; }

enum class Target { Speed, Point, Distance, Checkpoint, Finish };
struct Scenario {
    const char *name, *replay;   // (in TESTDATA, or with a + in REPLAYS)
    int branch;      // the tick before the first one that may change; -1: so that the whole run is searched
    int ticks;       // ticks simulated per attempt; 0: until a little after the finish
    int window;      // ticks in which inputs change
    Target target;
    const char *modifiers;   // r random steering, e existing events, s smooth steering, i insertion, I one to four insertions, d deletion
    std::uint32_t largest;   // attempts in the largest batch
};
const Scenario kScenarios[] = {
    {"short-speed", "twin/5149520.Replay.Gbx", 500, 100, 60, Target::Speed, "r", 61440u},
    {"wide-speed", "+10084269_10088356_speeding-owling-teching.Replay.Gbx", 1000, 800, 500, Target::Speed, "I", 61440u},
    {"mid-checkpoint", "+1006511_11258110_Venom.Replay.Gbx", 1650, 600, 300, Target::Checkpoint, "es", 61440u},
    {"wide-distance", "+1097360_1111120_A-Place-For-My-Tech.Replay.Gbx", 1500, 800, 500, Target::Distance, "I", 61440u},
    {"long-finish", "twin/5148728.Replay.Gbx", -1, 0, 900, Target::Finish, "esi", 61440u},
    {"short-distance", "+tmnf-10655046.Replay.Gbx", 1200, 100, 80, Target::Distance, "ei", 61440u},
    {"clips-speed", "replays/tmunlimiter-20-trigger-mass.Replay.Gbx", 400, 300, 200, Target::Speed, "ei", 61440u},
    {"island-speed", "+u6-tmuf-5633238-6477092.Replay.Gbx", 300, 400, 250, Target::Speed, "rs", 61440u},
    {"script-point", "replays/tmunlimiter-20-scripts.Replay.Gbx", 20, 150, 100, Target::Point, "ed", 15360u},
};

struct Options { std::string packs, data, replays; SimulationBackend backend = SimulationBackend::Hip; double seconds = 55.0; };

template <class R> bool Good(const R &r, const char *what) {
    if (r) return true;
    std::printf("FAIL\t%s: %s\n", what, r.Error().diagnostic.c_str());
    return false;
}

std::vector<PhysicsSandboxInputEvent> AnalogSteering(std::vector<PhysicsSandboxInputEvent> events) {   // as ForeverTAS turns keys into a value
    std::stable_sort(events.begin(), events.end(), [](const auto &a, const auto &b) { return a.timeMs < b.timeMs; });
    std::vector<PhysicsSandboxInputEvent> out;
    bool left = false, right = false;
    for (std::size_t i = 0; i < events.size();) {
        const int time = events[i].timeMs;
        bool keys = false;
        std::optional<int> analog;
        for (; i < events.size() && events[i].timeMs == time; ++i) {
            const auto &e = events[i];
            const bool down = e.value.switchState != PhysicsSandboxSwitchState::Released;
            if (e.action == PhysicsSandboxInputAction::SteerLeft) { left = down; keys = true; }
            else if (e.action == PhysicsSandboxInputAction::SteerRight) { right = down; keys = true; }
            else if (e.action == PhysicsSandboxInputAction::Steer) analog = int(e.value.analog);
            else out.push_back(e);
        }
        if (!keys && !analog) continue;
        PhysicsSandboxInputEvent e;
        e.timeMs = time;
        e.action = PhysicsSandboxInputAction::Steer;
        e.value.kind = PhysicsSandboxInputValueKind::Analog;
        e.value.analog = left ? kAnalogInputMinimum : right ? kAnalogInputMaximum : analog ? *analog : 0;
        out.push_back(e);
    }
    return out;
}

std::vector<char> Read(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(in)), {});
}

std::optional<PhysicsSandbox> Load(const Options &o, const std::string &path, SimulationBackend backend, std::uint32_t *durationMs) {
    const std::vector<char> raw = Read(path);
    if (raw.empty()) { std::printf("FAIL\tcannot read %s\n", path.c_str()); return {}; }
    // the length of the recorded drive, then the scenario as a search has it
    static std::string lastPath; static std::uint32_t lastDuration = 0u;
    static std::vector<PhysicsSandboxInputEvent> driven;   // its keys, which a canonical timeline starts without
    for (int turn = path == lastPath ? 1 : 0; turn < 2; ++turn) {
        auto source = OpenInstalledPackDirectory(o.packs);
        if (!Good(source, "packs")) return {};
        PhysicsSandboxOptions options;
        options.backend = turn == 0 ? SimulationBackend::OptimizedCpu : backend;
        if (turn == 1) { options.timelineMode = PhysicsSandboxTimelineMode::Canonical; options.simulationHorizonMs = lastDuration + 3000u; }
        auto made = CreatePhysicsSandbox(std::move(source).Value(), options);
        if (!Good(made, "sandbox")) return {};
        PhysicsSandbox box = std::move(made).Value();
        const ByteView bytes{reinterpret_cast<const std::byte *>(raw.data()), raw.size()};
        const auto loaded = turn == 0 ? box.LoadReplay(bytes, ReplayIdentity{path}) : box.LoadScenario(bytes, ReplayIdentity{path});
        if (!Good(loaded, "load")) return {};
        if (turn == 0) { lastDuration = std::uint32_t(loaded.Value().durationMs); lastPath = path; }
        auto inputs = box.ReadInputs();
        if (!Good(inputs, "inputs")) return {};
        if (turn == 0) {
            driven.clear();
            for (const auto &e : inputs.Value())
                if (e.timeMs >= 0 && e.action != PhysicsSandboxInputAction::RaceRunning && e.action != PhysicsSandboxInputAction::FinishLine &&
                    e.action != PhysicsSandboxInputAction::Unmapped) driven.push_back(e);
            continue;
        }
        std::vector<PhysicsSandboxInputEvent> all = std::move(inputs).Value();
        all.insert(all.end(), driven.begin(), driven.end());
        if (!Good(box.ReplaceInputs(AnalogSteering(std::move(all))), "base inputs")) return {};
        *durationMs = lastDuration;
        return box;
    }
    return {};
}

std::vector<PhysicsSandboxCudaModifier> Modifiers(const char *kinds, std::int64_t from, std::int64_t to, std::uint32_t seed) {
    std::vector<PhysicsSandboxCudaModifier> all;
    for (const char *k = kinds; *k; ++k) {
        const PhysicsSandboxCudaModifierWindow w{from, to, seed * 7919u + std::uint32_t(k - kinds) * 101u + 1u};
        if (*k == 'r') all.push_back(PhysicsSandboxCudaRandomSteeringModifier{w});
        if (*k == 'e') {
            PhysicsSandboxCudaExistingEventModifier m;
            m.window = w; m.minimumCount = 1u; m.maximumCount = 5u; m.maximumTimeShiftMs = 60;
            m.steeringDeltaMinimum = -12000; m.steeringDeltaMaximum = 12000;
            all.push_back(m);
        }
        if (*k == 's') {
            PhysicsSandboxCudaSmoothSteeringModifier m;
            m.window = w; m.deformationCount = 2u; m.radiusMs = 300; m.amplitudeMinimum = -16000; m.amplitudeMaximum = 16000;
            all.push_back(m);
        }
        if (*k == 'i') {
            PhysicsSandboxCudaInputInsertionModifier m;
            m.window = w; m.steering = {true, 0u, 2u, 300}; m.accelerate = {true, 0u, 1u, 200}; m.brake = {true, 0u, 1u, 100};
            all.push_back(m);
        }
        if (*k == 'I') {   // one to four inserted inputs somewhere in a wide window
            PhysicsSandboxCudaInputInsertionModifier m;
            m.window = w; m.steering = {true, 1u, 2u, 500}; m.accelerate = {true, 0u, 1u, 300}; m.brake = {true, 0u, 1u, 200};
            all.push_back(m);
        }
        if (*k == 'd') {
            PhysicsSandboxCudaInputDeletionModifier m;
            m.window = w; m.steering = {true, 2u}; m.accelerate = {true, 1u}; m.brake = {true, 1u};
            all.push_back(m);
        }
    }
    return all;
}

struct Plan { std::uint32_t branch = 0u, ticks = 0u; PhysicsSandboxCudaSearchConfiguration configuration; };

// The base run on the CPU tells the ticks and the target's numbers.
std::optional<Plan> Prepare(const Options &o, const Scenario &s, const std::string &path) {
    std::uint32_t durationMs = 0u;
    auto cpu = Load(o, path, SimulationBackend::OptimizedCpu, &durationMs);
    if (!cpu) return {};
    Plan p;
    const std::uint32_t total = durationMs / 10u;
    p.branch = s.branch < 0 ? 0u : std::uint32_t(s.branch);
    p.ticks = s.ticks == 0 ? total + 60u - p.branch : std::uint32_t(s.ticks);
    std::uint32_t checkpoint = 0u, checkpointsAtStart = 0u, finishTick = 0u;
    std::optional<PhysicsSandboxAcceptedCheckpointEvent> next;
    Vector3 last{};
    for (std::uint32_t t = 1u; t <= p.branch + p.ticks; ++t) {
        const auto state = cpu->AdvanceTicks(1u);
        if (!Good(state, "base run")) return {};
        const auto &v = state.Value();
        if (t <= p.branch) checkpointsAtStart = v.checkpointsCollected;
        else if (!next && !v.acceptedCheckpointEvents.empty()) next = v.acceptedCheckpointEvents.front();
        if (v.raceCompleted && !finishTick) finishTick = t;
        last = v.car.position;
    }
    checkpoint = next ? next->checkpointIndex : checkpointsAtStart;
    auto &c = p.configuration;
    const std::int64_t first = std::int64_t(p.branch) * 10 + 10, end = std::int64_t(p.branch + p.ticks) * 10;
    c.earliestMutationTimeMs = first;
    c.evaluationEndTimeMs = end;
    c.evaluationStartTimeMs = std::max(first, end - 100);
    c.modifiers = Modifiers(s.modifiers, first, std::min(end, first + std::int64_t(s.window) * 10), 1u);
    c.captureBestState = false;   // as ForeverTAS, whose winners the CPU works out again
    c.launchMilliseconds = 30.0;   // (the longest that the screen has to wait for the card)
    switch (s.target) {
    case Target::Speed: c.evaluator = PhysicsSandboxCudaVelocityEvaluator{}; break;
    case Target::Point: c.evaluator = PhysicsSandboxCudaPointEvaluator{{last.x + 5.0, last.y, last.z + 5.0}}; break;
    case Target::Distance: {
        PhysicsSandboxCudaDistanceEvaluator e;
        e.checkpointIndex = checkpoint;
        c.evaluator = e; c.evaluationStartTimeMs = first; break;
    }
    case Target::Checkpoint: {
        PhysicsSandboxCudaCheckpointEvaluator e;
        e.checkpointIndex = checkpoint;
        c.evaluator = e; c.evaluationStartTimeMs = first; break;
    }
    case Target::Finish: c.evaluator = PhysicsSandboxCudaFinishTimeEvaluator{}; c.evaluationStartTimeMs = first; break;
    }
    return p;
}

std::uint64_t Hash(std::uint64_t h, const PhysicsSandboxCudaSearchBatch &b) {
    h = Mix(h, b.evaluatedCandidateCount); h = Mix(h, b.evaluatorCalls); h = Mix(h, b.totalMutationCount);
    h = Mix(h, b.mutationImprovementCount); h = Mix(h, b.bestChanged); h = Mix(h, b.bestValid);
    if (!b.bestValid) return h;
    h = Mix(h, b.bestCandidateId ? *b.bestCandidateId + 1u : 0u); h = Mix(h, b.bestMutationCount); h = Mix(h, b.bestEvaluationTick);
    h = Mix(h, Bits(b.bestScore)); h = Mix(h, Bits(b.bestTimeMs)); h = Mix(h, Bits(b.bestDetail0)); h = Mix(h, Bits(b.bestDetail1));
    for (const auto &e : b.bestInputs) {
        h = Mix(h, std::uint64_t(std::uint32_t(e.timeMs)) << 8 | std::uint64_t(e.action));
        h = Mix(h, std::uint64_t(e.value.switchState) << 32 | std::uint32_t(e.value.analog));
    }
    return h;
}

bool Search(const Options &o, const Scenario &s, Clock::time_point started) {
    const std::string path = s.replay[0] == '+' ? o.replays + "/" + (s.replay + 1) : o.data + "/" + s.replay;
    auto plan = Prepare(o, s, path);
    if (!plan) return false;
    std::uint32_t durationMs = 0u;
    auto box = Load(o, path, o.backend, &durationMs);
    if (!box || (plan->branch > 0u && !Good(box->AdvanceTicks(plan->branch), "branch"))) return false;
    struct Step { bool old; std::uint32_t batch; };
    double rate[2] = {0.0, 0.0};   // (attempts/s so far, for how long the next size will take)
    for (const Step step : {Step{false, 256u}, Step{true, 256u}, Step{false, 4100u}, Step{true, 4100u}, Step{false, s.largest}}) {
        const double left = o.seconds - Since(started), needed = 1.0 + (rate[step.old] > 0.0 ? 2.0 * step.batch / rate[step.old] : 0.0);
        const char *const who = step.old ? "old" : "new";
        if (left < needed) { std::printf("LATE\t%s\t%s\t%u\n", s.name, who, step.batch); std::fflush(stdout); continue; }
#if defined(_WIN32)
        _putenv_s("FOREVERVALIDATOR_NO_SEARCH_CORE", step.old ? "1" : "");
#else
        if (step.old) setenv("FOREVERVALIDATOR_NO_SEARCH_CORE", "1", 1); else unsetenv("FOREVERVALIDATOR_NO_SEARCH_CORE");
#endif
        std::printf("NEXT\t%s\t%s\t%u\n", s.name, who, step.batch);
        std::fflush(stdout);
        plan->configuration.maximumBatchSize = step.batch;
        auto session = CreatePhysicsSandboxCudaSearchSession(*box, plan->configuration);
        if (!Good(session, "session")) return false;
        const auto base = session.Value().EvaluateBaseline();
        if (!Good(base, "baseline")) return false;
        std::uint64_t check = Hash(1u, base.Value());
        double best = 0.0;
        PhysicsSandboxCudaSearchMetrics m;
        for (std::uint32_t i = 0u; i < 2u; ++i) {
            const auto t = Clock::now();
            const auto r = session.Value().RunBatch(std::uint64_t(i) * step.batch, step.batch);
            const double seconds = Since(t);
            if (!Good(r, "batch")) return false;
            check = Hash(check, r.Value());
            best = std::max(best, step.batch / seconds);
            m = r.Value().metrics;
        }
        rate[step.old] = best;
        std::printf("C\t%s\t%s\t%u\t%.0f\t%.1f\t%.0f\t%llu\t%016llx\n", s.name, who, step.batch, best, m.longestLaunchMilliseconds, double(m.residentDeviceBytes) / 1048576.0,
                    static_cast<unsigned long long>(m.simulationLocalBytesPerThread), static_cast<unsigned long long>(check));
        std::fflush(stdout);
    }
    return true;
}
}  // namespace

int main(int argc, char **argv) {
    if (argc < 5) { std::fprintf(stderr, "usage: radeon-check PACKS TESTDATA REPLAYS SECONDS (radeon_check.py starts it)\n"); return 2; }
    Options o;
    o.packs = argv[1]; o.data = argv[2]; o.replays = argv[3]; o.seconds = std::atof(argv[4]);
    if (argc > 5 && std::string(argv[5]) == "cuda") o.backend = SimulationBackend::Cuda;
    const auto started = Clock::now();
    for (const Scenario &s : kScenarios) {
        if (Since(started) > o.seconds) { std::printf("LATE\t%s\n", s.name); continue; }
        if (!Search(o, s, started)) { std::printf("FAILED\n"); return 1; }
    }
    std::printf("DONE\t%.1f\n", Since(started));
    return 0;
}
