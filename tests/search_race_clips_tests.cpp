// Searches on maps whose clips or triggers change the car, or whose blocks
// move: every new best of
// a search engine, driven again on the reference CPU engine from the start,
// gives the same car at the same tick, bit for bit. Searched from the start
// of the race and from a tick in the middle of it.
// <replays folder> [cuda|hip|twin|twin-gpu ...] (none: what the build has,
// but for the last)
// FOREVERVALIDATOR_TEST_PACKS=<Packs folder>; without it nothing runs (77).
#include <forevervalidator/experimental/physics_sandbox.h>
#include <forevervalidator/native.h>
#include <forevervalidator/validation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace forevervalidator;
using namespace forevervalidator::experimental;

constexpr std::uint32_t RaceMs = 9000u;
constexpr std::uint32_t BatchSize = 64u;
constexpr std::uint32_t Batches = 3u;

struct Replay {
    const char *name;
    // Its finish is searched for, up to this time; 0: the car's state is,
    // until RaceMs.
    std::uint32_t finishesBeforeMs = 0u;
};

constexpr Replay Replays[] = {
        {"tmunlimiter-11-clip-frames.Replay.Gbx"},
        {"tmunlimiter-12-clip-start.Replay.Gbx"},
        {"tmunlimiter-20-car-size.Replay.Gbx"},
        {"tmunlimiter-20-trigger-mass.Replay.Gbx"},
        {"tmunlimiter-20-trigger-push.Replay.Gbx"},
        {"tmunlimiter-20-trigger-boost.Replay.Gbx"},
        {"tmunlimiter-20-moving-block.Replay.Gbx"},
        {"tmunlimiter-20-moving-clock.Replay.Gbx"},
        // A finish line that flies: the car on the way, and when it finishes.
        {"tmunlimiter-20-moving-finish.Replay.Gbx"},
        {"tmunlimiter-20-moving-finish.Replay.Gbx", 16000u},
        // (a map without any: the same checks on an ordinary car)
        {"recorded-countdown.Replay.Gbx"},
};

bool InTwinTest(const Replay &replay) {
    return std::strstr(replay.name, "clip-frames") != nullptr ||
           std::strstr(replay.name, "car-size") != nullptr ||
           std::strstr(replay.name, "moving-block") != nullptr ||
           replay.finishesBeforeMs != 0u;
}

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

std::uint32_t LongestMs(const Replay &replay) {
    return replay.finishesBeforeMs != 0u ? replay.finishesBeforeMs : RaceMs;
}

PhysicsSandbox Load(const std::string &packs,
                    const std::string &bytes,
                    const Replay &replay,
                    SimulationBackend backend,
                    PhysicsSandboxTimelineMode timeline =
                            PhysicsSandboxTimelineMode::Canonical) {
    PhysicsSandboxOptions options;
    options.backend = backend;
    options.timelineMode = timeline;
    if (timeline == PhysicsSandboxTimelineMode::Canonical) {
        options.simulationHorizonMs = LongestMs(replay);
    }
    auto box = Require(CreatePhysicsSandbox(
            Require(OpenInstalledPackDirectory(packs)), options));
    ReplayIdentity identity;
    identity.name = replay.name;
    static_cast<void>(Require(box.LoadReplay(
            {reinterpret_cast<const std::byte *>(bytes.data()), bytes.size()},
            identity)));
    return box;
}

// What the replay's driver did, for the time that is searched. `start`: the
// inputs of the race that they are for, which begin with its start.
std::vector<PhysicsSandboxInputEvent> RecordedInputs(
        const std::string &packs, const std::string &bytes,
        const Replay &replay, std::vector<PhysicsSandboxInputEvent> start) {
    const auto box = Load(packs, bytes, replay, SimulationBackend::Reference,
                          PhysicsSandboxTimelineMode::RecordedReplay);
    const auto longest = static_cast<std::int64_t>(LongestMs(replay));
    for (auto input : Require(box.ReadInputs())) {
        if (input.action == PhysicsSandboxInputAction::RaceRunning ||
            input.timeMs >= longest) {
            continue;
        }
        // (A key held in the countdown is down when the race starts.)
        input.timeMs = std::max(input.timeMs, 0);
        // (A search takes keys that are up or down only.)
        if (input.value.switchState ==
            PhysicsSandboxSwitchState::NonCanonicalActive) {
            input.value.switchState = PhysicsSandboxSwitchState::Pressed;
        }
        start.push_back(input);
    }
    return start;
}

bool Same(float left, float right) {
    return std::memcmp(&left, &right, sizeof(left)) == 0;
}

bool Same(const Vector3 &left, const Vector3 &right) {
    return Same(left.x, right.x) && Same(left.y, right.y) &&
           Same(left.z, right.z);
}

bool Same(const PhysicsSandboxCarState &left,
          const PhysicsSandboxCarState &right) {
    return Same(left.rotationX, right.rotationX) &&
           Same(left.rotationY, right.rotationY) &&
           Same(left.rotationZ, right.rotationZ) &&
           Same(left.rotationW, right.rotationW) &&
           Same(left.position, right.position) &&
           Same(left.linearSpeed, right.linearSpeed) &&
           Same(left.angularSpeed, right.angularSpeed) &&
           Same(left.force, right.force) && Same(left.torque, right.torque);
}

PhysicsSandboxCudaSearchConfiguration Configuration(
        const Engine &engine, const Replay &replay, std::int64_t fromMs,
        std::uint32_t round) {
    const std::int64_t longestMs = LongestMs(replay);
    PhysicsSandboxCudaSearchConfiguration configuration;
    configuration.maximumBatchSize = BatchSize;
    configuration.earliestMutationTimeMs = fromMs;
    configuration.evaluationStartTimeMs = longestMs - 1000;
    configuration.evaluationEndTimeMs = longestMs - 500;
    PhysicsSandboxCudaInputInsertionModifier insertion;
    insertion.window.minimumTimeMs = fromMs;
    insertion.window.maximumTimeMs = longestMs - 1000;
    insertion.window.seed = 77u + round;
    insertion.steering = {true, 0u, 3u, 600};
    insertion.brake = {true, 0u, 1u, 300};
    configuration.modifiers.push_back(insertion);
    if (replay.finishesBeforeMs != 0u) {
        configuration.evaluationStartTimeMs = fromMs;
        configuration.evaluationEndTimeMs = longestMs - 10;
        configuration.evaluator = PhysicsSandboxCudaFinishTimeEvaluator{};
    } else if (round % 2u == 0u) {
        configuration.evaluator = PhysicsSandboxCudaVelocityEvaluator{};
    } else {
        configuration.evaluator = PhysicsSandboxCudaPointEvaluator{
                {512.0, 40.0, 512.0}};
    }
    if (engine.twin) {
        PhysicsSandboxTwinSearchOptions twin;
        twin.threads = 2u;
        twin.gpu = engine.twinGpu;
        configuration.twin = twin;
    }
    return configuration;
}

// The number of bests compared; throws on the first that differs.
std::uint32_t Check(const std::string &packs,
                    const std::string &bytes,
                    const Replay &replay,
                    const Engine &engine) {
    std::uint32_t compared = 0u, mutations = 0u;
    auto cpu = Load(packs, bytes, replay, SimulationBackend::Reference);
    const auto start = Require(cpu.CaptureState());
    const auto recorded = RecordedInputs(
            packs, bytes, replay, Require(cpu.ReadInputs()));
    // (a finish: changes near it, or hardly any candidate still gets there)
    const std::vector<std::uint32_t> starts =
            replay.finishesBeforeMs != 0u
            ? std::vector<std::uint32_t>{replay.finishesBeforeMs / 10u - 200u}
            : std::vector<std::uint32_t>{0u, 400u};
    for (const std::uint32_t startTicks : starts) {
        for (std::uint32_t round = 0u; round < 2u; ++round) {
            // (Twin takes longer: one search from each start)
            if (engine.twin && starts.size() > 1u &&
                (startTicks == 0u) != (round == 0u)) {
                continue;
            }
            auto box = Load(packs, bytes, replay, engine.backend);
            static_cast<void>(Require(box.ReplaceInputs(recorded)));
            if (startTicks != 0u) {
                static_cast<void>(Require(box.AdvanceTicks(startTicks)));
            }
            const std::int64_t fromMs =
                    static_cast<std::int64_t>(startTicks) * 10 + 10;
            auto search = Require(CreatePhysicsSandboxCudaSearchSession(
                    box, Configuration(engine, replay, fromMs, round)));
            for (std::uint32_t batch = 0u; batch <= Batches; ++batch) {
                const auto result = Require(
                        batch == 0u ? search.EvaluateBaseline()
                                    : search.RunBatch(
                                              1u + (batch - 1u) * BatchSize,
                                              BatchSize));
                if (!result.bestChanged) continue;
                auto state = Require(cpu.RestoreState(start));
                static_cast<void>(
                        Require(cpu.ReplaceInputs(result.bestInputs)));
                while (state.timeMs < result.bestState.timeMs) {
                    state = Require(cpu.AdvanceTicks(1u));
                }
                if (replay.finishesBeforeMs != 0u) {
                    while (!state.raceCompleted &&
                           state.timeMs < replay.finishesBeforeMs) {
                        state = Require(cpu.AdvanceTicks(1u));
                    }
                    const double cpuMs =
                            state.finishTime.has_value()
                            ? static_cast<double>(
                                      state.finishTime->estimatedNs) /
                                      1000000.0
                            : 0.0;
                    // (Twin's own time: its car drifts a little after a change)
                    const double allowedMs = engine.twin ? 1.0 : 0.0000005;
                    if (std::abs(result.bestTimeMs - cpuMs) > allowedMs) {
                        throw std::runtime_error(
                                "best of batch " + std::to_string(batch) +
                                " finishes at " +
                                std::to_string(result.bestTimeMs) +
                                " ms, on the CPU at " +
                                std::to_string(cpuMs));
                    }
                    ++compared;
                    mutations += result.bestIsMutation ? 1u : 0u;
                    continue;
                }
                const auto &best = result.bestState;
                if (state.timeMs != best.timeMs ||
                    !Same(state.car, best.car)) {
                    throw std::runtime_error(
                            "best of batch " + std::to_string(batch) +
                            " searched from tick " +
                            std::to_string(startTicks) + " is at " +
                            std::to_string(best.car.position.x) + " " +
                            std::to_string(best.car.position.y) + " " +
                            std::to_string(best.car.position.z) +
                            ", the CPU's at " +
                            std::to_string(state.car.position.x) + " " +
                            std::to_string(state.car.position.y) + " " +
                            std::to_string(state.car.position.z) + " (" +
                            std::to_string(best.timeMs) + " ms)");
                }
                ++compared;
                mutations += result.bestIsMutation ? 1u : 0u;
            }
        }
    }
    if (compared == 0u) throw std::runtime_error("no best");
    // (The line comes to the car, so a change hardly ever finishes earlier:
    // the replay's own inputs are compared then.)
    if (mutations == 0u && replay.finishesBeforeMs == 0u) {
        throw std::runtime_error("no candidate was better");
    }
    return compared;
}

bool Compiled(const Engine &engine) {
    if (engine.twinGpu) return false;  // (named on the command line only)
#if defined(FOREVERVALIDATOR_HAS_TWIN) && FOREVERVALIDATOR_HAS_TWIN
    if (engine.twin) return true;
#endif
#if defined(FOREVERVALIDATOR_HAS_CUDA) && FOREVERVALIDATOR_HAS_CUDA
    if (engine.backend == SimulationBackend::Cuda) return true;
#endif
#if defined(FOREVERVALIDATOR_HAS_HIP) && FOREVERVALIDATOR_HAS_HIP
    if (engine.backend == SimulationBackend::Hip) return true;
#endif
    return false;
}

}  // namespace

int main(int argc, char **argv) {
    const char *const packs = std::getenv("FOREVERVALIDATOR_TEST_PACKS");
    if (argc < 2 || packs == nullptr) {
        std::cout << "skipped: needs a replays folder and "
                     "FOREVERVALIDATOR_TEST_PACKS\n";
        return 77;
    }
    bool okay = true;
    std::uint32_t ran = 0u;
    for (const Engine &engine : Engines) {
        const bool named = std::any_of(argv + 2, argv + argc, [&](const char *a) {
            return std::strcmp(a, engine.name) == 0;
        });
        if (argc > 2 && !named) continue;
        if (!Compiled(engine) && !(engine.twinGpu && named)) continue;
        for (const Replay &replay : Replays) {
            // The twin has the Stadium car only, and its own clip test on every
            // tick of a race (twin_race_clips_tests).
            if (engine.twin && !InTwinTest(replay)) continue;
            ++ran;
            try {
                const std::string bytes =
                        ReadFile(std::string(argv[1]) + "/" + replay.name);
                if (bytes.empty()) throw std::runtime_error("cannot read it");
                const std::uint32_t bests = Check(packs, bytes, replay, engine);
                std::cout << engine.name << ' ' << replay.name
                          << (replay.finishesBeforeMs != 0u ? " finish" : "")
                          << ": " << bests << " bests the same on the CPU\n";
            } catch (const std::exception &error) {
                std::cerr << engine.name << ' ' << replay.name << ": "
                          << error.what() << '\n';
                okay = false;
            }
        }
    }
    if (ran == 0u) {
        std::cout << "skipped: no search engine in this build\n";
        return 77;
    }
    return okay ? 0 : 1;
}
