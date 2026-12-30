// Searches on maps whose clips or triggers change the car, or whose blocks
// move: every new best of a search engine, driven again on the reference CPU
// engine from the start, gives the same car at the same tick, bit for bit, and
// the same distance to a finish that moves (Twin's: by Twin's own car).
// Searched from the start of the race and from a tick in the middle of it.
// <replays folder> [cuda|hip|twin|twin-gpu ...] [part=1/3] (no engine: what the
// build has, but for the last; a part: every third of the Pieces)
// FOREVERVALIDATOR_TEST_PACKS=<Packs folder>; without it nothing runs (77).
#include <forevervalidator/experimental/car_trigger_distance.h>
#include <forevervalidator/experimental/physics_sandbox.h>
#if defined(FOREVERVALIDATOR_HAS_TWIN) && FOREVERVALIDATOR_HAS_TWIN
#include <forevervalidator/experimental/twin.h>
#endif
#include <forevervalidator/native.h>
#include <forevervalidator/validation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <iostream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <pthread.h>
#endif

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
    // The car closest to its finish is searched for instead, up to this time.
    std::uint32_t nearFinishAtMs = 0u;
    // The car's state, up to this time in place of RaceMs.
    std::uint32_t untilMs = 0u;
    // The driver lets go here, and the map's scripts give up at this time.
    std::uint32_t inputsUntilMs = 0u;
    std::uint32_t givesUpAtMs = 0u;
    // How long before one of the times above the changes begin.
    std::uint32_t changesMs = 2000u;
    // Twin takes several seconds to prepare its map: one search only.
    bool largeMap = false;
};

constexpr Replay Replays[] = {
        {"tmunlimiter-11-clip-frames.Replay.Gbx"},
        {"tmunlimiter-12-clip-start.Replay.Gbx"},
        {"tmunlimiter-20-car-size.Replay.Gbx"},
        {"tmunlimiter-13-magnets.Replay.Gbx"},
        {"tmunlimiter-13-speed-magnets.Replay.Gbx", 0u, 0u, 34500u},
        {"tmunlimiter-20-trigger-mass.Replay.Gbx"},
        {"tmunlimiter-20-other-car.Replay.Gbx"},
        {"tmunlimiter-20-trigger-curve.Replay.Gbx"},
        // Right before a respawn, which gives the car its own setup back.
        {"tmunlimiter-20-older-map.Replay.Gbx", 0u, 0u, 87000u},
        {"tmunlimiter-20-older-respawn.Replay.Gbx", 0u, 0u, 97000u},
        {"tmunlimiter-20-trigger-push.Replay.Gbx"},
        {"tmunlimiter-20-trigger-boost.Replay.Gbx"},
        {"tmunlimiter-20-moving-block.Replay.Gbx"},
        {"tmunlimiter-20-moving-clock.Replay.Gbx"},
        // A finish line that flies: the car on the way, and when it finishes.
        {"tmunlimiter-20-moving-finish.Replay.Gbx"},
        {"tmunlimiter-20-moving-finish.Replay.Gbx", 16000u},
        {"tmunlimiter-20-moving-finish.Replay.Gbx", 0u, 15150u},
        // The other car's own shapes, closest to the finish.
        {"tmunlimiter-20-other-car.Replay.Gbx", 0u, 30520u},
        // Versions 2.0.0 and 2.0.1: a car in the air whose body is worked out
        // again falls as on the ground until its next forces. (It gets the
        // second car at 14.51 s.)
        {"tmunlimiter-20-early-other-car.Replay.Gbx", 0u, 0u, 16500u,
         0u, 0u, 3000u},
        // Clips that run scripts of version 1.3.
        {"tmunlimiter-13-clip-script.Replay.Gbx"},
        {"tmunlimiter-13-clip-script-2.Replay.Gbx"},
        // Maps whose own scripts run each frame; the last ends the race.
        {"tmunlimiter-20-scripts.Replay.Gbx"},
        {"tmunlimiter-20-script-air.Replay.Gbx"},
        {"tmunlimiter-20-script-finish.Replay.Gbx", 92600u},
        // One gives up when the car has stood still for too long.
        {"tmunlimiter-20-script-give-up.Replay.Gbx", 0u, 0u, 32800u, 3000u,
         32590u, 1100u},
        // Scripts with classes, a script that writes curves, and one that puts
        // the start elsewhere. (The first and last do so much in each frame
        // that a thread of a card runs some 25 ticks a second in the exact
        // engine.)
        {"tmunlimiter-20-script-first-format.Replay.Gbx", 0u, 0u, 2500u,
         0u, 0u, 1200u},
        {"tmunlimiter-20-script-curve.Replay.Gbx"},
        {"tmunlimiter-20-script-start.Replay.Gbx", 0u, 0u, 2500u,
         0u, 0u, 1200u},
        // Scaled blocks: their surfaces turn otherwise than their boxes.
        {"tmunlimiter-20-scaled.Replay.Gbx"},
        {"tmunlimiter-13-scaled-turned.Replay.Gbx"},
        // (maps without any: a Coast car, whose own shapes have spheres, and
        // an ordinary car)
        {"tmunlimiter-04-blocks.Replay.Gbx"},
        {"recorded-countdown.Replay.Gbx", 0u, 0u, 5000u, 0u, 0u, 4000u, true},
        // The finish of a Stunts map (another environment's, and its car),
        // whose recording has a finish of its own among the inputs.
        {"stunts-late-finish.Replay.Gbx", 65700u},
};

bool InTwinTest(const Replay &replay) {
    return std::strstr(replay.name, "clip-frames") != nullptr ||
           std::strstr(replay.name, "20-other-car") != nullptr ||
           std::strstr(replay.name, "car-size") != nullptr ||
           std::strstr(replay.name, "moving-block") != nullptr ||
           std::strstr(replay.name, "scaled") != nullptr ||
           std::strstr(replay.name, "clip-script") != nullptr ||
           std::strstr(replay.name, "20-script") != nullptr ||
           std::strstr(replay.name, "04-blocks") != nullptr ||
           std::strstr(replay.name, "recorded-countdown") != nullptr ||
           replay.finishesBeforeMs != 0u || replay.nearFinishAtMs != 0u ||
           replay.untilMs != 0u;
}

// The searches of one test: a replay's, or, where these would take a graphics
// card most of a minute, one of them or one batch of one.
enum class Cut { None, Searches, Batches };

Cut CutOf(const Replay &replay) {
    if (std::strstr(replay.name, "20-script-first-format") != nullptr) {
        return Cut::Batches;
    }
    return std::strstr(replay.name, "11-clip-frames") != nullptr ||
                   std::strstr(replay.name, "20-early-other-car") != nullptr ||
                   std::strstr(replay.name, "20-script-give-up") != nullptr
            ? Cut::Searches
            : Cut::None;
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
    return replay.finishesBeforeMs != 0u ? replay.finishesBeforeMs
           : replay.nearFinishAtMs != 0u ? replay.nearFinishAtMs
           : replay.untilMs != 0u ? replay.untilMs
                                         : RaceMs;
}

struct Search {
    std::uint32_t startTicks;
    std::uint32_t round;
};

std::vector<Search> Searches(const Engine &engine, const Replay &replay) {
    if (LongestMs(replay) == RaceMs) {
        // (Twin takes longer: one search from each start)
        if (engine.twin) return {{0u, 0u}, {400u, 1u}};
        return {{0u, 0u}, {0u, 1u}, {400u, 0u}, {400u, 1u}};
    }
    // (a finish: changes near it, or hardly any candidate still gets there)
    const std::uint32_t start = (LongestMs(replay) - replay.changesMs) / 10u;
    if (engine.twin && replay.largeMap) return {{start, 1u}};
    return {{start, 0u}, {start, 1u}};
}

struct Piece {
    const Replay *replay;
    std::vector<Search> searches;
    // The only batch, from 1, after the replay's own inputs; 0: all of them.
    // (What a candidate changes comes from its number, not from the batches
    // before it.)
    std::uint32_t batch;
    bool first;         // of its replay
    std::string name;   // among its replay's
};

std::vector<Piece> Pieces(const Engine &engine) {
    std::vector<Piece> pieces;
    for (const Replay &replay : Replays) {
        // (Twin has its own clip test on every tick of a race:
        // twin_race_clips_tests)
        if (engine.twin && !InTwinTest(replay)) continue;
        const auto searches = Searches(engine, replay);
        const Cut cut = CutOf(replay);
        if (cut == Cut::None) {
            pieces.push_back({&replay, searches, 0u, true, ""});
            continue;
        }
        bool first = true;
        for (std::size_t search = 0u; search < searches.size(); ++search) {
            const std::string name = " search " + std::to_string(search + 1u);
            const std::uint32_t batches = cut == Cut::Batches ? Batches : 1u;
            for (std::uint32_t batch = 1u; batch <= batches; ++batch) {
                const bool one = cut == Cut::Batches;
                pieces.push_back({&replay, {searches[search]}, one ? batch : 0u,
                                  first,
                                  one ? name + " batch " + std::to_string(batch)
                                      : name});
                first = false;
            }
        }
    }
    return pieces;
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
    options.recordContactChecks = backend == SimulationBackend::Reference;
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

// What the replay's driver did, for the time that is searched.
std::vector<PhysicsSandboxInputEvent> RecordedInputs(
        const std::string &packs, const std::string &bytes,
        const Replay &replay) {
    std::vector<PhysicsSandboxInputEvent> inputs;
    const auto box = Load(packs, bytes, replay, SimulationBackend::Reference,
                          PhysicsSandboxTimelineMode::RecordedReplay);
    const auto longest = static_cast<std::int64_t>(
            replay.inputsUntilMs != 0u ? replay.inputsUntilMs
                                       : LongestMs(replay));
    for (auto input : Require(box.ReadInputs())) {
        if (input.action == PhysicsSandboxInputAction::RaceRunning ||
            input.timeMs >= longest) {
            continue;
        }
        // (Keys for scripts in the countdown: the sandbox has them already.)
        if (input.timeMs < 0 &&
            (input.action == PhysicsSandboxInputAction::Horn ||
             input.action == PhysicsSandboxInputAction::TMUnlimiterKey1 ||
             input.action == PhysicsSandboxInputAction::TMUnlimiterKey2)) {
            continue;
        }
        // (A key held in the countdown is down when the race starts.)
        input.timeMs = std::max(input.timeMs, 0);
        inputs.push_back(input);
    }
    return inputs;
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
    } else if (replay.nearFinishAtMs != 0u) {
        configuration.evaluationStartTimeMs = longestMs - 200;
        configuration.evaluationEndTimeMs = longestMs - 10;
        PhysicsSandboxCudaDistanceEvaluator distance;
        distance.finish = true;
        configuration.evaluator = distance;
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

// From the car to the finish, wherever that is: at the tick's contact checks,
// or as the tick ends (Twin's).
double DistanceToFinish(const PhysicsSandboxSceneView &scene,
                        const PhysicsSandboxStateView &state, bool atTickEnd) {
    namespace metric = car_trigger_distance;
    const auto vec = [](const Vector3 &v) { return metric::Vec{v.x, v.y, v.z}; };
    const auto times = [](const Vector3 &a, const Vector3 &b) {
        return metric::Vec{a.x * b.x, a.y * b.y, a.z * b.z};
    };
    // PhysicsSandboxContactCheck::carScale
    const auto radii = [&](const PhysicsSandboxEllipsoid &shape,
                           const Vector3 &size) {
        const float largest = std::max({size.x, size.y, size.z});
        const metric::Vec grown = times(
                shape.radii, shape.sphere
                                     ? Vector3{largest, largest, largest}
                                     : size);
        return metric::Vec{std::fabs(grown.x), std::fabs(grown.y),
                           std::fabs(grown.z)};
    };
    double nearest = 1.0e300;
    const auto measure = [&](const metric::Pose &pose, std::uint32_t clockMs) {
        for (const auto &trigger : scene.checkpointTriggers) {
            if (trigger.role == PhysicsSandboxCheckpointTriggerRole::Checkpoint) {
                continue;
            }
            metric::Placement placed;
            if (trigger.blockMotion >= 0) {
                const PhysicsSandboxTransform now = BlockMotionTransform(
                        scene.blockMotions[static_cast<std::size_t>(
                                trigger.blockMotion)],
                        clockMs);
                placed = {vec(now.basisX), vec(now.basisY), vec(now.basisZ),
                          vec(now.translation), true};
            }
            for (const auto &t : trigger.triangles) {
                nearest = std::min(
                        nearest, metric::Measure(pose, placed.Moved(vec(t.a)),
                                                 placed.Moved(vec(t.b)),
                                                 placed.Moved(vec(t.c))));
            }
        }
    };
    if (atTickEnd) {
        const PhysicsSandboxCarState &car = state.car;
        const std::uint32_t carNumber = state.contactChecks.back().carNumber;
        const auto &ellipsoids =
                carNumber == 0u ? scene.carEllipsoids
                                : scene.otherCars[carNumber - 1u].carEllipsoids;
        for (const PhysicsSandboxEllipsoid &shape : ellipsoids) {
            measure(metric::BodyPose(
                            vec(car.position),
                            {car.rotationX, car.rotationY, car.rotationZ,
                             car.rotationW},
                            times(shape.position, state.carScale),
                            {shape.rotationX, shape.rotationY, shape.rotationZ,
                             shape.rotationW},
                            radii(shape, state.carScale)),
                    state.blockClockMs);
        }
        return nearest;
    }
    for (const PhysicsSandboxContactCheck &check : state.contactChecks) {
        const auto &car = check.carNumber == 0u
                ? scene.carEllipsoids
                : scene.otherCars[check.carNumber - 1u].carEllipsoids;
        for (std::size_t shape = 0u; shape < check.shapes.size(); ++shape) {
            const PhysicsSandboxTransform &at = check.shapes[shape];
            metric::Pose pose{};
            pose.center = vec(at.translation);
            pose.radii = radii(car[shape], check.carScale);
            pose.axisX = vec(at.basisX);
            pose.axisY = vec(at.basisY);
            pose.axisZ = vec(at.basisZ);
            pose.movingWheel = true;
            measure(pose, check.blockClockMs);
        }
    }
    return nearest;
}

// The same for Twin's own car, which leaves the exact one a little after a
// change: Twin alone, tick by tick from where the search began.
double TwinDistanceToFinish(
        [[maybe_unused]] const PhysicsSandboxSceneView &scene,
        [[maybe_unused]] PhysicsSandboxStateView at,
        [[maybe_unused]] const PhysicsSandbox &searched,
        [[maybe_unused]] const PhysicsSandboxState &from,
        [[maybe_unused]] std::uint32_t fromMs,
        [[maybe_unused]] const std::vector<PhysicsSandboxInputEvent> &inputs) {
#if defined(FOREVERVALIDATOR_HAS_TWIN) && FOREVERVALIDATOR_HAS_TWIN
    const auto world = Require(twin::CompileTwinWorld(searched));
    twin::TwinState car = Require(twin::TwinImportState(*world, from));
    const auto word = [&](const char *field, std::uint32_t *words,
                          std::uint32_t count) {
        if (twin::TwinReadField(car, field, words, count) != count) {
            throw std::runtime_error(std::string("no ") + field);
        }
    };
    std::uint32_t tickMs = 0u;
    word("world.tick_ms", &tickMs, 1u);
    const std::uint32_t count = (at.timeMs - fromMs) / 10u;
    const auto controls = Require(twin::TwinControlsFromEvents(
            *world, inputs, 10u, tickMs / 10u + count + 1u));
    if (twin::TwinStepStream(*world, car, controls, tickMs / 10u, count) !=
        count) {
        throw std::runtime_error("Twin alone does not get that far");
    }
    float position[3], rotation[4];
    std::uint32_t words[4];
    word("body.pos", words, 3u);
    std::memcpy(position, words, sizeof position);
    word("body.quat", words, 4u);
    std::memcpy(rotation, words, sizeof rotation);
    at.car.position = {position[0], position[1], position[2]};
    at.car.rotationX = rotation[0];
    at.car.rotationY = rotation[1];
    at.car.rotationZ = rotation[2];
    at.car.rotationW = rotation[3];
    return DistanceToFinish(scene, at, true);
#else
    throw std::runtime_error("no Twin in this build");
#endif
}

// That a race on its own gives up when it should, and stays that way.
void CheckGivingUp(PhysicsSandbox box, const Replay &replay,
                   const std::vector<PhysicsSandboxInputEvent> &inputs) {
    static_cast<void>(Require(box.ReplaceInputs(inputs)));
    for (const std::uint32_t timeMs :
         {replay.givesUpAtMs - 10u, replay.givesUpAtMs, replay.untilMs}) {
        auto state = Require(box.ReadState());
        state = Require(box.AdvanceTicks((timeMs - state.timeMs) / 10u));
        if (state.timeMs != timeMs ||
            state.raceGivenUp != (timeMs >= replay.givesUpAtMs) ||
            state.raceCompleted) {
            throw std::runtime_error(
                    std::string(state.raceGivenUp ? "has given up"
                                                  : "has not given up") +
                    " at " + std::to_string(state.timeMs) + " ms");
        }
    }
}

// A best of Twin's made again on the exact engine, as an app does with it. `best`
// is where its own inputs bring the exact car: Twin's is as far from there as
// from the new run, by what the two are said to be apart.
void CheckExactRebuild(PhysicsSandbox &cpu, const PhysicsSandboxState &raceStart,
                       PhysicsSandbox &branch, const PhysicsSandboxState &from,
                       std::uint32_t fromMs,
                       const std::vector<PhysicsSandboxInputEvent> &inputs,
                       const PhysicsSandboxStateView &best) {
#if defined(FOREVERVALIDATOR_HAS_TWIN) && FOREVERVALIDATOR_HAS_TWIN
    static_cast<void>(Require(branch.RestoreState(from)));
    if (best.timeMs <= fromMs) return;
    const auto bridge = Require(twin::CreateTwinBridge(branch));
    twin::TwinBridgeOptions options;
    options.threads = 2u;
    options.lookTicks = 10u;   // (the default takes ten times as long)
    const std::uint32_t ticks = (best.timeMs - fromMs) / 10u;
    const auto made = Require(bridge->Run(inputs, ticks, options));
    auto state = Require(cpu.RestoreState(raceStart));
    static_cast<void>(Require(cpu.ReplaceInputs(made.inputs)));
    while (state.timeMs < best.timeMs) state = Require(cpu.AdvanceTicks(1u));
    const double apart = std::hypot(
            double(state.car.position.x) - double(best.car.position.x),
            double(state.car.position.y) - double(best.car.position.y),
            double(state.car.position.z) - double(best.car.position.z));
    std::cout << "  rebuilt over " << made.ticks << " ticks: "
              << made.finalDriftMeters * 1000.0 << " mm apart at the end, "
              << made.maxDriftMeters * 1000.0 << " mm at most ("
              << made.passOneMaxDriftMeters * 1000.0 << " mm as it was"
              << (made.solved ? ")" : ", kept)") << std::endl;
    if (made.ticks != ticks || made.maxDriftMeters > made.passOneMaxDriftMeters ||
        apart > (made.solved ? made.finalDriftMeters + made.passOneMaxDriftMeters
                             : 0.0) + 1.0e-6) {
        throw std::runtime_error(
                "the best's exact run of " + std::to_string(made.ticks) + " of " +
                std::to_string(ticks) + " ticks ends " + std::to_string(apart) +
                " m from that of its own inputs");
    }
#else
    static_cast<void>(cpu), static_cast<void>(raceStart), static_cast<void>(branch);
    static_cast<void>(from), static_cast<void>(fromMs), static_cast<void>(inputs);
    static_cast<void>(best);
#endif
}

// The number of bests compared; throws on the first that differs.
std::uint32_t Check(const std::string &packs,
                    const std::string &bytes,
                    const Piece &piece,
                    const Engine &engine) {
    const Replay &replay = *piece.replay;
    std::uint32_t compared = 0u, mutations = 0u;
    // (Side by side: a load drives the whole recording, some several times.)
    auto driven = std::async(std::launch::async, [&] {
        return RecordedInputs(packs, bytes, replay);
    });
    auto cpu = Load(packs, bytes, replay, SimulationBackend::Reference);
    const auto start = Require(cpu.CaptureState());
    const auto scene = Require(cpu.ReadScene());
    // The race's own inputs, which begin with its start, then the driver's.
    auto recorded = Require(cpu.ReadInputs());
    for (const auto &input : driven.get()) recorded.push_back(input);
    if (replay.givesUpAtMs != 0u && piece.first) {
        CheckGivingUp(Load(packs, bytes, replay, SimulationBackend::Reference),
                      replay, recorded);
        // (the race alone, on one thread of a card, takes over a minute)
        if (engine.backend == SimulationBackend::OptimizedCpu) {
            CheckGivingUp(Load(packs, bytes, replay, engine.backend), replay,
                          recorded);
        }
    }
    for (const auto &[startTicks, round] : piece.searches) {
        auto box = Load(packs, bytes, replay, engine.backend);
        static_cast<void>(Require(box.ReplaceInputs(recorded)));
        if (startTicks != 0u) {
            static_cast<void>(Require(box.AdvanceTicks(startTicks)));
        }
        const auto from = Require(box.CaptureState());
        const std::int64_t fromMs =
                static_cast<std::int64_t>(startTicks) * 10 + 10;
        auto search = Require(CreatePhysicsSandboxCudaSearchSession(
                box, Configuration(engine, replay, fromMs, round)));
        std::optional<std::pair<std::vector<PhysicsSandboxInputEvent>,
                                PhysicsSandboxStateView>> last;
        for (std::uint32_t batch = 0u; batch <= Batches; ++batch) {
            if (piece.batch != 0u && batch != 0u && batch != piece.batch) {
                continue;
            }
            const auto result = Require(
                    batch == 0u ? search.EvaluateBaseline()
                                : search.RunBatch(
                                          1u + (batch - 1u) * BatchSize,
                                          BatchSize));
            if (!result.bestChanged) continue;
            if (result.bestIsMutation) {
                last.emplace(result.bestInputs, result.bestState);
            }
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
            if (replay.nearFinishAtMs != 0u) {
                const double distance =
                        engine.twin
                        ? TwinDistanceToFinish(scene, state, box, from,
                                               startTicks * 10u,
                                               result.bestInputs)
                        : DistanceToFinish(scene, state, false);
                if (!(distance < 4.0) ||
                    std::abs(result.bestDetail0 - distance) > 1.0e-6) {
                    throw std::runtime_error(
                            "best of batch " + std::to_string(batch) +
                            " is " + std::to_string(result.bestDetail0) +
                            " m from the finish, driven alone " +
                            std::to_string(distance) + " m (" +
                            std::to_string(state.timeMs) + " ms)");
                }
            }
            const auto &best = result.bestState;
            if (state.raceGivenUp || best.raceGivenUp) {
                throw std::runtime_error(
                        "best of batch " + std::to_string(batch) +
                        " is after its race was given up (" +
                        std::to_string(best.timeMs) + " ms)");
            }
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
        if (engine.twin && last) {
            CheckExactRebuild(cpu, start, box, from, startTicks * 10u,
                              last->first, last->second);
        }
    }
    if (compared == 0u) throw std::runtime_error("no best");
    // (The line comes to the car, so a change hardly ever finishes earlier:
    // the replay's own inputs are compared then.)
    if (mutations == 0u &&
        (LongestMs(replay) == RaceMs || replay.untilMs != 0u)) {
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

int RunTests(int argc, char **argv) {
    const char *const packs = std::getenv("FOREVERVALIDATOR_TEST_PACKS");
    if (argc < 2 || packs == nullptr) {
        std::cout << "skipped: needs a replays folder and "
                     "FOREVERVALIDATOR_TEST_PACKS\n";
        return 77;
    }
    bool okay = true;
    std::uint32_t ran = 0u;
    unsigned part = 1u, parts = 1u;
    if (argc > 2 && std::sscanf(argv[argc - 1], "part=%u/%u", &part, &parts) == 2) {
        --argc;
    }
    if (part == 0u || part > parts) {
        std::cerr << "part=1/3 to part=3/3\n";
        return 1;
    }
    for (const Engine &engine : Engines) {
        const bool named = std::any_of(argv + 2, argv + argc, [&](const char *a) {
            return std::strcmp(a, engine.name) == 0;
        });
        if (argc > 2 && !named) continue;
        if (!Compiled(engine) && !(engine.twinGpu && named)) continue;
        unsigned index = 0u;
        for (const Piece &piece : Pieces(engine)) {
            const Replay &replay = *piece.replay;
            if (index++ % parts != part - 1u) continue;
            ++ran;
            try {
                const std::string bytes =
                        ReadFile(std::string(argv[1]) + "/" + replay.name);
                if (bytes.empty()) throw std::runtime_error("cannot read it");
                const std::uint32_t bests = Check(packs, bytes, piece, engine);
                std::cout << engine.name << ' ' << replay.name
                          << (replay.finishesBeforeMs != 0u ? " finish"
                              : replay.nearFinishAtMs != 0u ? " near the finish"
                                                            : "")
                          << piece.name << ": " << bests << " bests the same on the CPU"
                          << std::endl;
            } catch (const std::exception &error) {
                std::cerr << engine.name << ' ' << replay.name << piece.name
                          << ": "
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

#if defined(_WIN32)
int main(int argc, char **argv) { return RunTests(argc, argv); }
#else
// A search has to be set up and run in the 1 MB of stack that a thread gets on
// Windows. Its compilers use far more of it than GCC, so this is less, but for
// a graphics card, whose driver alone takes more than that on Linux.
std::size_t TestStackBytes(const std::string &backend) {
    const bool usesDriver =
            backend == "cuda" || backend == "hip" || backend == "twin-gpu";
    return (usesDriver ? 1024u : 384u) * 1024u;
}

int main(int argc, char **argv) {
    struct Arguments {
        int argc;
        char **argv;
        int result;
    } arguments{argc, argv, 1};
    pthread_attr_t attributes;
    pthread_t thread;
    if (pthread_attr_init(&attributes) != 0 ||
        pthread_attr_setstacksize(
                &attributes, TestStackBytes(argc > 2 ? argv[2] : "")) != 0 ||
        pthread_create(&thread, &attributes, [](void *raw) -> void * {
            auto &given = *static_cast<Arguments *>(raw);
            given.result = RunTests(given.argc, given.argv);
            return nullptr;
        }, &arguments) != 0) {
        std::cerr << "cannot start the test's thread\n";
        return 1;
    }
    pthread_join(thread, nullptr);
    return arguments.result;
}
#endif
