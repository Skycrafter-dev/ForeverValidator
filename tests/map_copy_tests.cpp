// A map loaded for one backend and copied to another (ClonePhysicsSandbox with
// a backend) is the map loaded for that one: the same race, tick for tick, the
// same rules, and the same batch of a search.
// <replays folder> [cuda|hip ...] (no engine: what the build has)
// FOREVERVALIDATOR_TEST_PACKS=<Packs folder>; without it nothing runs (77).
#include <forevervalidator/experimental/physics_sandbox.h>
#include <forevervalidator/native.h>
#include <forevervalidator/validation.h>

#include "search_replay.h"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace forevervalidator;
using namespace forevervalidator::experimental;
using namespace search_replay;

constexpr const char *Replays[] = {
        "recorded-countdown.Replay.Gbx",
        "stunts-late-finish.Replay.Gbx",
        "tmunlimiter-11-clip-frames.Replay.Gbx",
        "tmunlimiter-20-moving-block.Replay.Gbx",
        "tmunlimiter-20-other-car.Replay.Gbx",
        "tmunlimiter-20-scripts.Replay.Gbx",
};
constexpr std::uint32_t UntilMs = 3000u;

template <class T>
bool Same(const T &left, const T &right) {
    return std::memcmp(&left, &right, sizeof left) == 0;
}

const char *Difference(const PhysicsSandboxStateView &a, const PhysicsSandboxStateView &b) {
    if (a.timeMs != b.timeMs) return "the time";
    if (!Same(a.car.position, b.car.position) || !Same(a.car.rotationX, b.car.rotationX) ||
        !Same(a.car.rotationY, b.car.rotationY) || !Same(a.car.rotationZ, b.car.rotationZ) ||
        !Same(a.car.rotationW, b.car.rotationW)) return "the car's place";
    if (!Same(a.car.linearSpeed, b.car.linearSpeed) || !Same(a.car.angularSpeed, b.car.angularSpeed)) return "the car's speed";
    if (a.acceptedCheckpointEvents.size() != b.acceptedCheckpointEvents.size() || a.raceCompleted != b.raceCompleted) return "the race";
    return nullptr;
}

const char *Difference(const PhysicsSandboxRaceRules &a, const PhysicsSandboxRaceRules &b) {
    if (a.mapFingerprint != b.mapFingerprint) return "the map";
    if (a.notSimulated != b.notSimulated) return "what is not simulated";
    if (a.carChanges != b.carChanges || a.requiredLaps != b.requiredLaps) return "the rules";
    return nullptr;
}

// The same drive on both, seen every 0.1 s.
const char *Drive(PhysicsSandbox &copy, PhysicsSandbox &loaded, const std::vector<PhysicsSandboxInputEvent> &inputs) {
    if (const char *rules = Difference(Require(copy.ReadScene()).raceRules, Require(loaded.ReadScene()).raceRules)) return rules;
    if (Require(copy.ReadInputs()).size() != Require(loaded.ReadInputs()).size()) return "the inputs";
    static_cast<void>(Require(copy.ReplaceInputs(inputs)));
    static_cast<void>(Require(loaded.ReplaceInputs(inputs)));
    if (const char *start = Difference(Require(copy.ReadState()), Require(loaded.ReadState()))) return start;
    for (std::uint32_t ms = 0u; ms < UntilMs; ms += 100u) {
        if (const char *found = Difference(Require(copy.AdvanceTicks(10u)), Require(loaded.AdvanceTicks(10u)))) return found;
    }
    return nullptr;
}

PhysicsSandboxCudaSearchBatch Batch(PhysicsSandbox &box) {
    PhysicsSandboxCudaSearchConfiguration configuration;
    configuration.maximumBatchSize = 128u;
    configuration.launchMilliseconds = 25.0;
    configuration.earliestMutationTimeMs = 10;
    configuration.evaluationStartTimeMs = UntilMs - 500;
    configuration.evaluationEndTimeMs = UntilMs - 10;
    PhysicsSandboxCudaInputInsertionModifier insertion;
    insertion.window.minimumTimeMs = 10;
    insertion.window.maximumTimeMs = UntilMs - 500;
    insertion.window.seed = 7u;
    insertion.steering = {true, 0u, 3u, 600};
    configuration.modifiers.push_back(insertion);
    configuration.evaluator = PhysicsSandboxCudaVelocityEvaluator{};
    auto session = Require(CreatePhysicsSandboxCudaSearchSession(box, configuration));
    static_cast<void>(Require(session.EvaluateBaseline()));
    return Require(session.RunBatch(1u, 128u));
}

const char *Difference(const PhysicsSandboxCudaSearchBatch &a, const PhysicsSandboxCudaSearchBatch &b) {
    if (a.evaluatedCandidateCount != b.evaluatedCandidateCount || a.mutationImprovementCount != b.mutationImprovementCount ||
        a.bestCandidateId != b.bestCandidateId || !Same(a.bestScore, b.bestScore) || !Same(a.bestTimeMs, b.bestTimeMs))
        return "a search's batch";
    return nullptr;
}

}  // namespace

int main(int argc, char **argv) {
    const char *const packs = std::getenv("FOREVERVALIDATOR_TEST_PACKS");
    if (argc < 2 || packs == nullptr || *packs == '\0') {
        std::cout << "set FOREVERVALIDATOR_TEST_PACKS to the game's Packs folder\n";
        return 77;
    }
    struct Engine { const char *name; SimulationBackend backend; };
    constexpr Engine Engines[] = {{"cuda", SimulationBackend::Cuda}, {"hip", SimulationBackend::Hip}};
    std::vector<Engine> engines;
    for (const Engine &engine : Engines) {
        bool named = argc == 2;
        for (int index = 2; index < argc; ++index) named |= std::strcmp(argv[index], engine.name) == 0;
        if (named) engines.push_back(engine);
    }
    std::cout << std::unitbuf;
    using Clock = std::chrono::steady_clock;
    const auto since = [](Clock::time_point from) { return std::chrono::duration<double, std::milli>(Clock::now() - from).count(); };
    bool okay = true, any = false;
    for (const char *const replay : Replays) {
        for (const Engine &engine : engines) {
            const char *difference = nullptr;
            std::string failed;
            double loadMs = 0.0, copyMs = 0.0, backMs = 0.0;
            try {
                const std::string bytes = ReadFile(std::string(argv[1]) + "/" + replay);
                constexpr auto Canonical = PhysicsSandboxTimelineMode::Canonical;
                auto host = Load(packs, bytes, replay, UntilMs, SimulationBackend::OptimizedCpu, Canonical);
                auto from = Clock::now();
                auto card = Load(packs, bytes, replay, UntilMs, engine.backend, Canonical);
                loadMs = since(from);
                from = Clock::now();
                auto toCard = Require(ClonePhysicsSandbox(host, engine.backend));
                copyMs = since(from);
                from = Clock::now();
                auto toHost = Require(ClonePhysicsSandbox(card, SimulationBackend::OptimizedCpu));
                backMs = since(from);
                const auto inputs = Inputs(packs, bytes, replay, UntilMs, host);
                // (the batches first: they start where the sandbox stands)
                static_cast<void>(Require(card.ReplaceInputs(inputs)));
                static_cast<void>(Require(toCard.ReplaceInputs(inputs)));
                difference = Difference(Batch(toCard), Batch(card));
                if (difference == nullptr) difference = Drive(toCard, card, inputs);
                if (difference == nullptr) difference = Drive(toHost, host, inputs);
            } catch (const std::exception &error) {
                failed = error.what();
            }
            if (failed.find("not compiled") != std::string::npos || failed.find("unavailable") != std::string::npos ||
                failed.find("not support") != std::string::npos || failed.find("invalid sandbox creation") != std::string::npos) {
                std::cout << "not in this build or on this computer: " << engine.name << ": " << failed << std::endl;
                continue;
            }
            any = true;
            const bool good = difference == nullptr && failed.empty();
            okay &= good;
            std::cout << (good ? "ok     " : "FAILED ") << engine.name << ", " << replay << ": loaded in " << loadMs
                      << " ms, copied to the card in " << copyMs << ", from it in " << backMs;
            if (difference != nullptr) std::cout << "; differs in " << difference;
            if (!failed.empty()) std::cout << "; " << failed;
            std::cout << std::endl;
        }
    }
    if (!any) return 77;
    return okay ? 0 : 1;
}
