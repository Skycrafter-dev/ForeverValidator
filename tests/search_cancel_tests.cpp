// A search that is stopped in the middle of a batch stops at once, whatever
// the graphics card is at, and the batch run after that has the results it has
// in a new session, bit for bit. (What a stopped batch had found is the
// session's best from then on, and in its result: the new session begins with
// it, and one that begins with nothing has to end at the same best attempt.)
// For the maps and rules that have kernels of
// their own, at small and large batches, stopped after different times.
// <replays folder> [cuda|hip|twin|twin-gpu ...] [part=1/9] [batch=64 ...]
// [patience=25] (no engine: what the build has, but for the last; a part: every
// ninth of the Cases; batch: these sizes only; patience: seconds a step may
// take, for a card's kernels built for the processor)
// FOREVERVALIDATOR_TEST_PACKS=<Packs folder>; without it nothing runs (77).
// A kernel that never ends can't be stopped from here: then the test ends
// itself (3).
#include <forevervalidator/experimental/physics_sandbox.h>
#include <forevervalidator/native.h>
#include <forevervalidator/validation.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace forevervalidator;
using namespace forevervalidator::experimental;
using Clock = std::chrono::steady_clock;

enum class Kind { Speed, Condition, Finish, Distance };

struct Case {
    const char *name;
    const char *replay;
    // Changes from here, judged up to there.
    std::uint32_t fromMs;
    std::uint32_t untilMs;
    Kind kind;
};

constexpr Case Cases[] = {
        {"plain", "recorded-countdown.Replay.Gbx", 0u, 5000u, Kind::Speed},
        {"condition", "recorded-countdown.Replay.Gbx", 0u, 5000u, Kind::Condition},
        {"distance", "tmunlimiter-20-other-car.Replay.Gbx", 28000u, 30520u, Kind::Distance},
        {"other car", "tmunlimiter-20-other-car.Replay.Gbx", 0u, 6000u, Kind::Speed},
        {"clips", "tmunlimiter-11-clip-frames.Replay.Gbx", 0u, 4000u, Kind::Speed},
        {"moving block", "tmunlimiter-20-moving-block.Replay.Gbx", 0u, 4000u, Kind::Speed},
        {"scripts", "tmunlimiter-20-scripts.Replay.Gbx", 0u, 2500u, Kind::Speed},
        {"stunts", "stunts-late-finish.Replay.Gbx", 0u, 6000u, Kind::Condition},
        {"finish", "stunts-late-finish.Replay.Gbx", 63700u, 65700u, Kind::Finish},
};

std::vector<std::uint32_t> batchSizes{256u, 4096u, 65536u};
std::int64_t patienceMs = 25000;
// After how long the search is stopped (longer with more patience); 0: before
// the batch.
constexpr int DelaysMs[] = {0, 1, 3, 8, 20, 45, 0, 90};


struct Engine {
    const char *name;
    SimulationBackend backend;
    bool twin;
    bool twinGpu;
};

constexpr Engine Engines[] = {
        {"cuda", SimulationBackend::Cuda, false, false},
        {"hip", SimulationBackend::Hip, false, false},
        {"twin", SimulationBackend::OptimizedCpu, true, false},
        {"twin-gpu", SimulationBackend::OptimizedCpu, true, true},
};

// Ends the test when a step takes this long.
class Watch {
public:
    Watch() : thread_([this] {
        while (!over_) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            const std::int64_t since = since_;
            if (since != 0 && Now() - since > patienceMs) {
                std::cout << "FAILED: no answer for " << patienceMs / 1000 << " s" << std::endl;
                std::_Exit(3);
            }
        }
    }) {}
    ~Watch() {
        over_ = true;
        thread_.join();
    }
    void Begin() { since_ = Now(); }
    void End() { since_ = 0; }

private:
    static std::int64_t Now() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                       Clock::now().time_since_epoch()).count() + 1;
    }
    std::atomic<std::int64_t> since_{0};
    std::atomic<bool> over_{false};
    std::thread thread_;
};

template <class Result>
auto Require(Result result) {
    if (!result) throw std::runtime_error(result.Error().diagnostic);
    return std::move(result).Value();
}

std::string ReadFile(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file),
            std::istreambuf_iterator<char>()};
}

PhysicsSandbox Load(const std::string &packs, const std::string &bytes,
                    const Case &one, SimulationBackend backend,
                    PhysicsSandboxTimelineMode timeline) {
    PhysicsSandboxOptions options;
    options.backend = backend;
    options.timelineMode = timeline;
    if (timeline == PhysicsSandboxTimelineMode::Canonical) {
        options.simulationHorizonMs = one.untilMs;
    }
    auto box = Require(CreatePhysicsSandbox(
            Require(OpenInstalledPackDirectory(packs)), options));
    ReplayIdentity identity;
    identity.name = one.replay;
    static_cast<void>(Require(box.LoadReplay(
            {reinterpret_cast<const std::byte *>(bytes.data()), bytes.size()},
            identity)));
    return box;
}

// The race's own inputs, then what the replay's driver did.
std::vector<PhysicsSandboxInputEvent> Inputs(const std::string &packs,
                                             const std::string &bytes,
                                             const Case &one,
                                             const PhysicsSandbox &box) {
    auto inputs = Require(box.ReadInputs());
    const auto recorded = Load(packs, bytes, one, SimulationBackend::OptimizedCpu,
                               PhysicsSandboxTimelineMode::RecordedReplay);
    for (auto input : Require(recorded.ReadInputs())) {
        if (input.action == PhysicsSandboxInputAction::RaceRunning ||
            input.timeMs >= static_cast<std::int64_t>(one.untilMs) ||
            (input.timeMs < 0 &&
             (input.action == PhysicsSandboxInputAction::Horn ||
              input.action == PhysicsSandboxInputAction::TMUnlimiterKey1 ||
              input.action == PhysicsSandboxInputAction::TMUnlimiterKey2))) {
            continue;
        }
        input.timeMs = std::max(input.timeMs, 0);
        inputs.push_back(input);
    }
    return inputs;
}

PhysicsSandboxCudaSearchConfiguration Configuration(const Engine &engine,
                                                    const Case &one,
                                                    std::uint32_t batch) {
    PhysicsSandboxCudaSearchConfiguration configuration;
    configuration.maximumBatchSize = batch;
    configuration.launchMilliseconds = 25.0;
    configuration.earliestMutationTimeMs = one.fromMs + 10;
    configuration.evaluationStartTimeMs = one.untilMs - 1000;
    configuration.evaluationEndTimeMs = one.untilMs - 10;
    PhysicsSandboxCudaInputInsertionModifier insertion;
    insertion.window.minimumTimeMs = one.fromMs + 10;
    insertion.window.maximumTimeMs = one.untilMs - 1000;
    insertion.window.seed = 77u;
    insertion.steering = {true, 0u, 3u, 600};
    insertion.brake = {true, 0u, 1u, 300};
    configuration.modifiers.push_back(insertion);
    configuration.evaluator = PhysicsSandboxCudaVelocityEvaluator{};
    if (one.kind == Kind::Finish) {
        configuration.evaluationStartTimeMs = one.fromMs + 10;
        configuration.evaluator = PhysicsSandboxCudaFinishTimeEvaluator{};
    } else if (one.kind == Kind::Distance) {
        PhysicsSandboxCudaDistanceEvaluator distance;
        distance.finish = true;
        configuration.evaluator = distance;
    } else if (one.kind == Kind::Condition) {
        using Op = PhysicsSandboxCudaConditionOpcode;
        using Value = PhysicsSandboxCudaConditionValue;
        PhysicsSandboxCudaConditionProgram fast;
        fast.instructions = {{Op::Scalar, Value::Speed, 0.0, 0.0, 0.0},
                             {Op::Constant, Value::Speed, 1.0, 0.0, 0.0},
                             {Op::Greater, Value::Speed, 0.0, 0.0, 0.0}};
        configuration.condition = fast;
    }
    if (engine.twin) {
        PhysicsSandboxTwinSearchOptions twin;
        twin.threads = 2u;
        twin.gpu = engine.twinGpu;
        configuration.twin = twin;
    }
    return configuration;
}

bool Same(double left, double right) {
    return std::memcmp(&left, &right, sizeof left) == 0;
}

// The first thing in which two batches' results differ; null: nothing.
const char *CountDifference(const PhysicsSandboxCudaSearchBatch &a,
                            const PhysicsSandboxCudaSearchBatch &b) {
    if (a.cancelled != b.cancelled) return "whether it was stopped";
    if (a.evaluatedCandidateCount != b.evaluatedCandidateCount) return "the attempts";
    if (a.totalMutationCount != b.totalMutationCount) return "the changes";
    if (a.mutationImprovementCount != b.mutationImprovementCount) return "the improvements";
    if (a.bestChanged != b.bestChanged) return "whether there is a new best";
    return nullptr;
}
const char *BestDifference(const PhysicsSandboxCudaSearchBatch &a,
                           const PhysicsSandboxCudaSearchBatch &b) {
    if (a.bestValid != b.bestValid ||
        a.bestIsMutation != b.bestIsMutation || a.bestCandidateId != b.bestCandidateId) return "the best attempt";
    if (!Same(a.bestScore, b.bestScore) || !Same(a.bestTimeMs, b.bestTimeMs) ||
        a.bestEvaluationTick != b.bestEvaluationTick) return "the best score";
    if (a.bestInputs.size() != b.bestInputs.size()) return "the best's inputs";
    for (std::size_t i = 0u; i < a.bestInputs.size(); ++i) {
        const auto &x = a.bestInputs[i], &y = b.bestInputs[i];
        if (x.timeMs != y.timeMs || x.action != y.action) return "the best's inputs";
    }
    const auto &p = a.bestState.car, &q = b.bestState.car;
    if (std::memcmp(&p.position, &q.position, sizeof p.position) != 0 ||
        std::memcmp(&p.linearSpeed, &q.linearSpeed, sizeof p.linearSpeed) != 0) return "the best's car";
    return nullptr;
}
const char *Difference(const PhysicsSandboxCudaSearchBatch &a,
                       const PhysicsSandboxCudaSearchBatch &b) {
    const char *const counts = CountDifference(a, b);
    return counts != nullptr ? counts : BestDifference(a, b);
}

// A result as what a new session has to beat.
PhysicsSandboxCudaSearchIncumbent AsIncumbent(const PhysicsSandboxCudaSearchBatch &batch, Kind kind) {
    PhysicsSandboxCudaSearchIncumbent incumbent;
    incumbent.mutation = batch.bestIsMutation;
    incumbent.candidateId = batch.bestCandidateId;
    incumbent.mutationCount = batch.bestMutationCount;
    incumbent.evaluationTick = batch.bestEvaluationTick;
    incumbent.score = batch.bestScore;
    incumbent.timeMs = batch.bestTimeMs;
    incumbent.detail0 = batch.bestDetail0;
    incumbent.detail1 = batch.bestDetail1;
    incumbent.preciseFinish = kind == Kind::Finish;
    incumbent.objectiveScores = batch.bestObjectiveScores;
    incumbent.metricValues = batch.bestMetricValues;
    return incumbent;
}

bool Check(const std::string &packs, const std::string &bytes, const Case &one,
           const Engine &engine, Watch &watch) {
    watch.Begin();
    auto box = Load(packs, bytes, one, engine.backend,
                    PhysicsSandboxTimelineMode::Canonical);
    static_cast<void>(Require(box.ReplaceInputs(Inputs(packs, bytes, one, box))));
    if (one.fromMs != 0u) {
        static_cast<void>(Require(box.AdvanceTicks(one.fromMs / 10u)));
    }
    bool okay = true;
    for (const std::uint32_t batch : batchSizes) {
        // (the processors' engine has none of this to do; a script's launch
        // is long on any card)
        if (engine.backend == SimulationBackend::OptimizedCpu && !engine.twinGpu && batch > 4096u) continue;
        if (std::strcmp(one.name, "scripts") == 0 && batch > 4096u) continue;
        watch.Begin();
        const auto configuration = Configuration(engine, one, batch);
        // The best that a stopped batch gave.
        std::optional<PhysicsSandboxCudaSearchBatch> given;
        const auto start = [&](bool withGiven = false) {
            auto from = configuration;
            if (withGiven) from.incumbent = AsIncumbent(*given, one.kind);
            auto session = Require(CreatePhysicsSandboxCudaSearchSession(box, from));
            if (!withGiven) static_cast<void>(Require(session.EvaluateBaseline()));
            return session;
        };
        std::optional<PhysicsSandboxCudaSearchSession> stopped(start());
        double longestMs = 0.0;
        std::uint32_t stops = 0u;
        for (const int delay : DelaysMs) {
            watch.Begin();
            const auto from = Clock::now();
            std::optional<Clock::time_point> asked;
            const auto ran = Require(stopped->RunBatch(1u, batch, std::function<bool()>([&] {
                if (Clock::now() - from < std::chrono::milliseconds(delay * patienceMs / 25000)) return false;
                if (!asked) asked = Clock::now();
                return true;
            })));
            if (ran.cancelled) {
                ++stops;
                longestMs = std::max(longestMs, std::chrono::duration<double, std::milli>(Clock::now() - *asked).count());
                if (ran.bestChanged) given = ran;
            } else {   // (it was over before: its best is the session's now)
                stopped.reset();
                stopped.emplace(start());
                given.reset();
            }
        }
        watch.Begin();
        const auto after = Require(stopped->RunBatch(1u, batch));
        stopped.reset();
        watch.Begin();
        const char *difference = nullptr;
        {
            auto fresh = start();
            const auto expected = Require(fresh.RunBatch(1u, batch));
            difference = given ? BestDifference(after, expected) : Difference(after, expected);
        }
        if (given && difference == nullptr) {
            watch.Begin();
            // (from the attempt itself where that was over: a best given as
            // numbers does not say how many events it has, which decides
            // between equal scores)
            std::optional<PhysicsSandboxCudaSearchSession> fresh(start());
            const auto whole = Require(fresh->RunBatch(given->bestCandidateId.value_or(1u), 1u));
            if (!Same(whole.bestScore, given->bestScore)) {
                fresh.reset();
                fresh.emplace(start(true));
            }
            const auto expected = Require(fresh->RunBatch(1u, batch));
            difference = CountDifference(after, expected);
            // (without a better one the best stays what it was given)
            if (difference == nullptr) difference = BestDifference(after, expected.bestChanged ? expected : *given);
        }
        const bool good = difference == nullptr && stops >= 2u && longestMs <= 0.08 * static_cast<double>(patienceMs);
        okay &= good;
        std::cout << (good ? "ok     " : "FAILED ") << engine.name << ", " << one.name << ", "
                  << batch << " attempts: stopped " << stops << " times, " << longestMs
                  << " ms at the most" << (given ? ", one gave a best" : "");
        if (difference != nullptr) std::cout << "; the batch after that differs in " << difference;
        std::cout << std::endl;
    }
    watch.End();
    return okay;
}

}  // namespace

int main(int argc, char **argv) {
    const char *const packs = std::getenv("FOREVERVALIDATOR_TEST_PACKS");
    if (argc < 2 || packs == nullptr || *packs == '\0') {
        std::cout << "set FOREVERVALIDATOR_TEST_PACKS to the game's Packs folder\n";
        return 77;
    }
    std::vector<const Engine *> engines;
    std::size_t part = 1u, parts = 1u;
    bool sized = false;
    for (int index = 2; index < argc; ++index) {
        const std::string text = argv[index];
        if (text.rfind("part=", 0u) == 0u) {
            const std::size_t slash = text.find('/');
            part = std::stoul(text.substr(5u));
            parts = slash == std::string::npos ? 1u : std::stoul(text.substr(slash + 1u));
            continue;
        }
        if (text.rfind("patience=", 0u) == 0u) patienceMs = std::stol(text.substr(9u)) * 1000;
        if (text.rfind("batch=", 0u) == 0u) {
            if (!sized) batchSizes.clear();
            sized = true;
            batchSizes.push_back(static_cast<std::uint32_t>(std::stoul(text.substr(6u))));
        }
        for (const Engine &engine : Engines) if (text == engine.name) engines.push_back(&engine);
    }
    const bool named = !engines.empty();
    if (!named) for (const Engine &engine : Engines) if (!engine.twinGpu) engines.push_back(&engine);
    bool okay = true, any = false;
    std::cout << std::unitbuf;
    Watch watch;
    for (const Engine *const engine : engines) {
        for (std::size_t index = 0u; index < std::size(Cases); ++index) {
            if (index % parts != (part - 1u) % parts) continue;
            const Case &one = Cases[index];
            const std::string bytes = ReadFile(std::string(argv[1]) + "/" + one.replay);
            if (bytes.empty()) {
                std::cerr << "no " << one.replay << '\n';
                return 1;
            }
            try {
                okay &= Check(packs, bytes, one, *engine, watch);
                any = true;
            } catch (const std::exception &error) {
                watch.End();
                const std::string what = error.what();
                const bool missing = what.find("not compiled") != std::string::npos ||
                        what.find("without") != std::string::npos ||
                        what.find("could not start") != std::string::npos || what.find("unavailable") != std::string::npos;
                std::cout << (missing ? "not in this build: " : "FAILED ") << engine->name
                          << ", " << one.name << ": " << what << std::endl;
                if (!missing) okay = false;
            }
        }
    }
    if (okay && !any) return 77;
    return okay ? 0 : 1;
}
