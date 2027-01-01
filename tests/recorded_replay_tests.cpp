// Recorded races whose whole recording repeats, every position bit for bit, on
// both CPU engines and in a sandbox. Each file in tests/data/replays stands
// for one thing the game or a mod of it does while a race is driven, or for map
// content of the mod that has to be named because it is not simulated.
// FOREVERVALIDATOR_TEST_PACKS=<Packs folder>; without it only the naming is
// tested (77).
#include <forevervalidator/experimental/physics_sandbox.h>
#include <forevervalidator/json.h>
#include <forevervalidator/native.h>
#include <forevervalidator/validation.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

#include "engine/game/game_random_sequence.h"
#include "format/replay/replay_file.h"
#include "simulation/control/replay_control_plan.h"
#include "simulation/runtime/replay_deterministic_execution.h"
#include "simulation/runtime/replay_simulation_session.h"
#include "validation/api/physics_sandbox_runtime_test_access.h"
#include "validation/evaluation/replay_recorded_countdown.h"
#include "validation/evaluation/replay_recorded_run.h"
#include "validation/planning/replay_asset_route.h"

namespace {

using namespace forevervalidator;
using namespace forevervalidator::experimental;

struct RecordedReplay {
    const char *file;
    const char *shows;
    MapWorld world;
    // Only the map's own file (in the folder Tracks) has all of the map.
    bool playerMapFile = false;
    // The reference engine needs a minute for it.
    bool slow = false;
    // One thread of a graphics card needs minutes for it: its scripts do much
    // in every frame. It can not be cut into pieces either, as from a tick in
    // the middle of the race the processor drives a car alone on a map with
    // scripts. So no card drives this recording; the cards search on these maps
    // instead (search_race_clips_tests).
    bool slowOnCards = false;
    // One car alone takes a card about a minute or more for it: the card drives
    // this many pieces of the recorded race, each in a test of its own
    // (FollowsInPieces).
    std::uint32_t cardPieces = 1u;
};

constexpr RecordedReplay Replays[] = {
        // Maps that say they are larger than their decoration. The game gives
        // them the decoration's size.
        {"map-size-accepted.Replay.Gbx",
         "a map with a size of its own and all blocks in the game's",
         MapWorld::TMUnlimiter13},
        {"map-size-blocks-removed.Replay.Gbx",
         "a road that goes on where the game removes the blocks",
         MapWorld::TMUnlimiter13},
        {"map-size-first-block-outside.Replay.Gbx",
         "a map that the game ends on, as it can not place the first block",
         MapWorld::TMUnlimiter},
        {"map-size-only.Replay.Gbx",
         "the game's own rules in a size that the game does not give a map",
         MapWorld::GameInMapSize, false, false, false, 4u},
        {"puzzle.Replay.Gbx", "a race on a Puzzle map", MapWorld::Game},
        {"recorded-countdown.Replay.Gbx",
         "a countdown some ticks longer than the validation's, on a slope",
         MapWorld::Game, false, false, false, 4u},
        {"stunts-late-finish.Replay.Gbx",
         "a stunt race over its time limit, with a respawn after the limit "
         "and more inputs after the finish",
         MapWorld::TMUnlimiter13},
        {"tmunlimiter-04-blocks.Replay.Gbx",
         "the blocks of a TMUnlimiter 0.4 map as its version 2.0 stores them",
         MapWorld::TMUnlimiter},
        {"tmunlimiter-20-blocks.Replay.Gbx",
         "the blocks of a TMUnlimiter 2.0 map", MapWorld::Game},
        {"tmunlimiter-11-clip-frames.Replay.Gbx",
         "MediaTracker clips that change the car, each from the frame drawn "
         "after the car reached it",
         MapWorld::TMUnlimiter},
        {"tmunlimiter-12-clip-start.Replay.Gbx",
         "a MediaTracker clip that changes the car in the countdown",
         MapWorld::TMUnlimiter},
        {"tmunlimiter-20-trigger-mass.Replay.Gbx",
         "a trigger that halves the car's mass at the start", MapWorld::Game},
        {"tmunlimiter-20-trigger-push.Replay.Gbx",
         "a trigger that pushes the car as the race starts", MapWorld::Game},
        {"tmunlimiter-20-trigger-boost.Replay.Gbx",
         "trigger blocks that make the boosts stronger", MapWorld::Game},
        {"tmunlimiter-20-car-size.Replay.Gbx",
         "a trigger that makes the car half as large at the start",
         MapWorld::Game},
        {"tmunlimiter-13-car-size.Replay.Gbx",
         "a clip that makes the car half as large", MapWorld::TMUnlimiter13},
        {"tmunlimiter-07-inverted-clip.Replay.Gbx",
         "an inverted clip, which stays inverted when the race rebuilds it",
         MapWorld::TMUnlimiter, false, false, false, 2u},
        {"tmunlimiter-11-moved.Replay.Gbx",
         "blocks moved and turned with TMUnlimiter 1.1", MapWorld::TMUnlimiter},
        {"tmunlimiter-11-rings.Replay.Gbx",
         "checkpoint rings that 1.1 moves once, not twice like the others",
         MapWorld::TMUnlimiter},
        {"tmunlimiter-12-moved.Replay.Gbx",
         "blocks moved and turned with 1.2, and no land around the map",
         MapWorld::TMUnlimiter},
        {"tmunlimiter-12-inverted.Replay.Gbx",
         "inverted blocks of 1.2 in a map with terrain, which it does not number",
         MapWorld::TMUnlimiter, false, false, false, 3u},
        {"tmunlimiter-11-inverted-checkpoint.Replay.Gbx",
         "a checkpoint that is upside down with its block",
         MapWorld::TMUnlimiter},
        {"tmunlimiter-13-clip-actions.Replay.Gbx",
         "actions that 1.3 stores in the clips", MapWorld::TMUnlimiter13},
        {"tmunlimiter-13-clip-script.Replay.Gbx",
         "a clip that runs a script of 1.3", MapWorld::TMUnlimiter13},
        {"tmunlimiter-13-clip-script-2.Replay.Gbx",
         "another script of 1.3", MapWorld::TMUnlimiter13},
        {"tmunlimiter-13-moved.Replay.Gbx",
         "blocks moved and turned with 1.3", MapWorld::TMUnlimiter13},
        {"tmunlimiter-13-scaled.Replay.Gbx",
         "blocks moved and scaled with 1.3", MapWorld::TMUnlimiter13},
        {"tmunlimiter-13-terrain.Replay.Gbx",
         "terrain placed as blocks with 1.3", MapWorld::TMUnlimiter13},
        {"tmunlimiter-13-empty-base.Replay.Gbx",
         "blocks of other environments over an empty track base",
         MapWorld::TMUnlimiter13},
        {"tmunlimiter-1302-turned.Replay.Gbx",
         "blocks turned as TMUnlimiter 1.3.0.2 rounds the angles",
         MapWorld::TMUnlimiter1302},
        {"tmunlimiter-1302-respawn.Replay.Gbx",
         "a respawn at a checkpoint whose clip changes the car",
         MapWorld::TMUnlimiter1302},
        {"tmunlimiter-11-race-clock.Replay.Gbx",
         "respawns that give the original car back, in a race whose clock had "
         "long been running",
         MapWorld::TMUnlimiter, false, false, false, 4u},
        {"tmunlimiter-20-scaled.Replay.Gbx",
         "blocks moved, turned and scaled with 2.0", MapWorld::Game},
        {"tmunlimiter-13-scaled-turned.Replay.Gbx",
         "blocks scaled and turned with 1.3 whose parts are turned too",
         MapWorld::TMUnlimiter13},
        {"tmunlimiter-13-scaled-parts.Replay.Gbx",
         "scaled blocks of 1.3 of which only some parts change size",
         MapWorld::TMUnlimiter13},
        {"tmunlimiter-20-older-map.Replay.Gbx",
         "a map of an older version driven with 2.0: a respawn gives the "
         "original car back before the car is placed",
         MapWorld::TMUnlimiter20},
        {"tmunlimiter-20-older-respawn.Replay.Gbx",
         "the same with the Stadium car, on scaled blocks whose shapes get "
         "their boxes again",
         MapWorld::TMUnlimiter20},
        {"tmunlimiter-20-moving-finish.Replay.Gbx",
         "a finish line that flies ahead of the car, its trigger with it",
         MapWorld::Game},
        {"tmunlimiter-20-moving-block.Replay.Gbx",
         "a block that moves and turns, seen from frame to frame",
         MapWorld::Game},
        {"tmunlimiter-20-moving-clock.Replay.Gbx",
         "moving blocks whose clock ran for an unknown time before the race",
         MapWorld::Game},
        {"tmunlimiter-20-other-car.Replay.Gbx",
         "a trigger that turns the Stadium car into the snow car",
         MapWorld::Game},
        // Driven with version 2.0.0 or 2.0.1. The race's clock and how long the
        // triggers waited for a frame only show together.
        {"tmunlimiter-20-early-other-car.Replay.Gbx",
         "triggers that turn the Bay car into the Island and Coast cars",
         MapWorld::Game, false, true},
        {"tmunlimiter-20-other-tuning.Replay.Gbx",
         "a trigger that gives a car in the air another tuning",
         MapWorld::Game},
        {"tmunlimiter-20-block-groups.Replay.Gbx",
         "triggers that switch the collision of blocks", MapWorld::Game},
        {"tmunlimiter-20-own-blocks-shared-materials.Replay.Gbx",
         "blocks of the map's own with materials that environments share",
         MapWorld::Game},
        {"tmunlimiter-20-trigger-curve.Replay.Gbx",
         "a trigger that gives the car a whole new curve", MapWorld::Game},
        {"tmunlimiter-20-scripts.Replay.Gbx",
         "a map with scripts", MapWorld::Game},
        {"tmunlimiter-20-script-air.Replay.Gbx",
         "a car in the air that is let go after a script saw the start",
         MapWorld::Game},
        {"tmunlimiter-20-script-finish.Replay.Gbx",
         "a script that ends the race between two ticks", MapWorld::Game},
        {"tmunlimiter-20-script-curve.Replay.Gbx",
         "a script that writes a curve whose keys are joined by lines",
         MapWorld::Game, false, false, true},
        {"tmunlimiter-20-script-start.Replay.Gbx",
         "a restart from where scripts put the start in the try before",
         MapWorld::Game, false, false, true},
        {"tmunlimiter-20-script-first-format.Replay.Gbx",
         "scripts with a class, stored by the first TMUnlimiter 2.0",
         MapWorld::Game, false, false, true},
        {"tmunlimiter-20-script-give-up.Replay.Gbx",
         "scripts that would give up if the car stood still for too long",
         MapWorld::Game, false, false, true},
        {"tmunlimiter-20-script-car-size.Replay.Gbx",
         "scripts that give the car a size, a factor for each axis",
         MapWorld::Game},
        {"tmunlimiter-20-script-respawn.Replay.Gbx",
         "scripts beside an empty main module, whose trigger groups the car "
         "enters again after a respawn",
         MapWorld::Game, false, false, true},
        {"tmunlimiter-20-script-countdown-keys.Replay.Gbx",
         "keys for scripts that the player used before the race started",
         MapWorld::Game},
        {"tmunlimiter-20-script-clock.Replay.Gbx",
         "moving blocks that several clocks put in the same places for a while",
         MapWorld::Game},
        {"tmunlimiter-07-other-terrain.Replay.Gbx",
         "terrain of another environment, in the air", MapWorld::Game},
        {"tmunlimiter-13-checkpoint-no-collision.Replay.Gbx",
         "checkpoints that count without a collision", MapWorld::TMUnlimiter13},
        {"tmunlimiter-04-other-environments.Replay.Gbx",
         "blocks of another environment far from the car: both worlds fit the "
         "recording, but only the mod places them",
         MapWorld::TMUnlimiter},
        {"tmunlimiter-environments.Replay.Gbx",
         "blocks of another environment", MapWorld::TMUnlimiter},
        {"tmunlimiter-06-high.Replay.Gbx",
         "blocks above the 256 cells a map file has room for",
         MapWorld::TMUnlimiter, true, false, false, 2u},
        {"tmunlimiter-07-inverted.Replay.Gbx",
         "blocks that only the map's own file has upside down",
         MapWorld::TMUnlimiter, true},
        {"tmunlimiter-06-wide.Replay.Gbx",
         "a map 512 cells wide that shows nothing but the sky",
         MapWorld::TMUnlimiter, true, false, false, 2u},
        {"tmunlimiter-07-inverted-marked-clip.Replay.Gbx",
         "a joint between blocks that only the map's own file has upside down",
         MapWorld::TMUnlimiter, true},
};

// Replays that cannot be valid, because they do not hold all that the race
// used, but whose first positions show how the game does something.
struct FollowedStart {
    RecordedReplay replay;
    std::size_t samples;
};

constexpr FollowedStart FollowedStarts[] = {
        // Its car then stands on a block that is not in the map's file.
        {{"tmunlimiter-20-script-start-line.Replay.Gbx",
          "the first start line in the map's own list of blocks",
          MapWorld::Game},
         21u},
};

// The replays that TmForever 2.11.26 validates by itself (/validatepath). It
// finds all others invalid, so what they need has to be said.
constexpr const char *AcceptedByGame[] = {
        // All blocks lie in the size that the game gives the map.
        "map-size-accepted.Replay.Gbx",
        "tmunlimiter-04-other-environments.Replay.Gbx",
        "tmunlimiter-13-terrain.Replay.Gbx",
};

struct ExpectedVerdict {
    const char *file;
    const char *json;
};

constexpr ExpectedVerdict Caveats[] = {
        {"map-size-blocks-removed.Replay.Gbx",
         R"([{"kind":"map_world","world":"tmunlimiter","version":"1.3"}])"},
        {"map-size-first-block-outside.Replay.Gbx",
         R"([{"kind":"map_world","world":"tmunlimiter"}])"},
        {"map-size-only.Replay.Gbx",
         R"([{"kind":"map_world","world":"tmunlimiter"}])"},
        {"puzzle.Replay.Gbx", R"([{"kind":"puzzle_map"}])"},
        {"recorded-countdown.Replay.Gbx",
         R"([{"kind":"countdown_length","recorded_ms":2510,"stock_ms":2600}])"},
        // The car drives as in the game, but 2.0 saved the map.
        {"tmunlimiter-04-blocks.Replay.Gbx",
         R"([{"kind":"map_world","world":"tmunlimiter","version":"0.4"}])"},
        {"tmunlimiter-07-inverted.Replay.Gbx",
         R"([{"kind":"map_world","world":"tmunlimiter","version":"0.7"},)"
         R"({"kind":"map_file"}])"},
        {"tmunlimiter-13-moved.Replay.Gbx",
         R"([{"kind":"map_world","world":"tmunlimiter","version":"1.3"}])"},
        {"tmunlimiter-20-moving-block.Replay.Gbx",
         R"([{"kind":"map_world","world":"tmunlimiter","version":"2.0"},)"
         R"({"kind":"race_clock","recorded_ms":340,"stock_ms":0}])"},
        {"tmunlimiter-20-script-start.Replay.Gbx",
         R"([{"kind":"map_world","world":"tmunlimiter","version":"2.0"},)"
         R"({"kind":"script_state"}])"},
};

// Replays that no engine repeats, and the reason that the file shows.
constexpr ExpectedVerdict Invalid[] = {
        {"reloaded-state.Replay.Gbx",
         R"({"kind":"state_reloaded","at_ms":11800})"},
        {"unreleased-game.Replay.Gbx",
         R"({"kind":"other_game_version","version":"2.11.4"})"},
};

struct NamedContent {
    const char *file;
    std::vector<TMUnlimiterFeature> features;
};

const NamedContent NamedContents[] = {
        {"tmunlimiter-20-blocks.Replay.Gbx", {}},
        {"tmunlimiter-11-clips.Replay.Gbx", {}},
        {"tmunlimiter-20-trigger-mass.Replay.Gbx", {}},
        {"tmunlimiter-13-map.Replay.Gbx",
         {}},
        {"tmunlimiter-20-car-size.Replay.Gbx", {}},
        // Its map brings the model of one of its blocks along.
        {"tmunlimiter-20-own-blocks.Replay.Gbx", {}},
        {"tmunlimiter-20-moving-finish.Replay.Gbx", {}},
        {"tmunlimiter-20-other-car.Replay.Gbx", {}},
        {"tmunlimiter-20-early-other-car.Replay.Gbx",
         {TMUnlimiterFeature::CarCollisions}},
        {"tmunlimiter-20-scripts.Replay.Gbx", {}},
        {"tmunlimiter-20-script-start.Replay.Gbx", {}},
};

AssetBytes ReadBytes(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    const std::string content{std::istreambuf_iterator<char>(file),
                              std::istreambuf_iterator<char>()};
    AssetBytes bytes(content.size());
    std::memcpy(bytes.data(), content.data(), content.size());
    return bytes;
}

bool Fail(const RecordedReplay &replay, const std::string &problem) {
    std::cerr << replay.file << " (" << replay.shows << "): " << problem
              << '\n';
    return false;
}

bool IsInvalid(const std::string &packs, const std::string &folder,
               const ExpectedVerdict &replay) {
    const AssetBytes bytes = ReadBytes(folder + "/" + replay.file);
    auto source = OpenInstalledPackDirectory(packs);
    if (!source) return false;
    auto context = CreateValidationContext(std::move(source).Value());
    if (!context) return false;
    ReplayIdentity identity;
    identity.name = replay.file;
    ValidationOptions options;
    options.backend = SimulationBackend::OptimizedCpu;
    const auto report = ValidateReplay(
            context.Value(), {bytes.data(), bytes.size()}, identity, options);
    if (!report) return false;
    const auto json = SerializeValidationReport(report.Value());
    const bool right =
            json && json.Value().find("\"status\":\"invalid\",\"caveats\":[],"
                                      "\"reason\":" +
                                      std::string(replay.json)) !=
                            std::string::npos;
    if (!right) {
        std::cerr << replay.file << ": another reason: "
                  << (json ? json.Value().substr(0, 200) : std::string())
                  << '\n';
    }
    return right;
}

bool Validates(const std::string &packs,
               const std::string &tracks,
               const RecordedReplay &replay,
               const AssetBytes &bytes,
               SimulationBackend backend) {
    auto source = OpenInstalledPackDirectory(packs, {}, tracks);
    if (!source) return Fail(replay, source.Error().diagnostic);
    auto context = CreateValidationContext(std::move(source).Value());
    if (!context) return Fail(replay, context.Error().diagnostic);
    ValidationOptions options;
    options.backend = backend;
    ReplayIdentity identity;
    identity.name = replay.file;
    const auto report = ValidateReplay(
            context.Value(), {bytes.data(), bytes.size()}, identity, options);
    if (!report) return Fail(replay, report.Error().diagnostic);
    if (!report.Value().valid) return Fail(replay, "not valid");
    if (report.Value().firstExactDeviation.has_value()) {
        return Fail(replay, "leaves the recording at " +
                                    std::to_string(report.Value()
                                                           .firstExactDeviation
                                                           ->ghostTimeMs) +
                                    " ms");
    }
    if (report.Value().mapWorld != replay.world) {
        return Fail(replay, "wrong world");
    }
    const std::string file = replay.file;
    const bool accepted =
            std::find(std::begin(AcceptedByGame), std::end(AcceptedByGame),
                      file) != std::end(AcceptedByGame);
    if (report.Value().caveats.empty() != accepted) {
        return Fail(replay, accepted ? "has caveats, but the game accepts it"
                                     : "valid without what it needs");
    }
    const auto json = SerializeValidationReport(report.Value());
    if (!json) return Fail(replay, json.Error().diagnostic);
    for (const ExpectedVerdict &expected : Caveats) {
        if (file == expected.file &&
            json.Value().find("\"status\":\"valid\",\"caveats\":" +
                              std::string(expected.json)) ==
                    std::string::npos) {
            return Fail(replay, "other caveats: " + json.Value().substr(0, 300));
        }
    }
    if (report.Value().usesPlayerMapFile != replay.playerMapFile) {
        return Fail(replay, replay.playerMapFile
                                    ? "does not use the map's own file"
                                    : "uses a map file for no reason");
    }
    return true;
}

// A sandbox starts the race as the recording does. The game records the
// position the last tick started from.
bool SandboxFollows(const std::string &packs,
                    const std::string &tracks,
                    const RecordedReplay &replay,
                    const AssetBytes &bytes,
                    std::size_t mostSamples = 100u) {
    ReplayFile recorded;
    if (ReadReplayBytes(
                reinterpret_cast<const std::uint8_t *>(bytes.data()),
                bytes.size(), &recorded) !=
        ReplayFileReadError::Success) {
        return Fail(replay, "not readable");
    }
    const ReplayGhostTrajectory &trajectory = recorded.GhostTrajectory();
    auto source = OpenInstalledPackDirectory(packs, {}, tracks);
    if (!source) return Fail(replay, source.Error().diagnostic);
    PhysicsSandboxOptions options;
    options.backend = SimulationBackend::OptimizedCpu;
    auto created = CreatePhysicsSandbox(std::move(source).Value(), options);
    if (!created) return Fail(replay, created.Error().diagnostic);
    PhysicsSandbox sandbox = std::move(created).Value();
    ReplayIdentity identity;
    identity.name = replay.file;
    const auto loaded = sandbox.LoadReplay({bytes.data(), bytes.size()},
                                           identity);
    if (!loaded) return Fail(replay, loaded.Error().diagnostic);
    const auto scene = sandbox.ReadScene();
    if (!scene) return Fail(replay, scene.Error().diagnostic);
    const PhysicsSandboxRaceRules &rules = scene.Value().raceRules;
    if (rules.usesPlayerMapFile != replay.playerMapFile ||
        (rules.playerMapFile.rfind(tracks, 0u) == 0u) !=
                replay.playerMapFile) {
        return Fail(replay, "the player's map file it was completed from");
    }
    // A key that only the scripts of a map read is an unknown one elsewhere.
    const auto inputs = sandbox.ReadInputs();
    if (!inputs) return Fail(replay, inputs.Error().diagnostic);
    const bool hasScripts = (recorded.MapInput().TMUnlimiter().contents &
                             TMUnlimiterScripts) != 0u;
    for (const PhysicsSandboxInputEvent &event : inputs.Value()) {
        if (event.action >= PhysicsSandboxInputAction::Horn && !hasScripts) {
            return Fail(replay, "a key for scripts on a map without them");
        }
    }
    // The recording goes on for a moment after the finish.
    const std::size_t samples = std::min<std::size_t>(
            {trajectory.SampleCount(), mostSamples,
             loaded.Value().durationMs / trajectory.FixedStepMs()});
    std::uint64_t tick = loaded.Value().tick;
    // Driven once, and once more from a state saved on the way.
    const std::size_t savedSample = std::min<std::size_t>(samples - 1u, 50u);
    std::optional<PhysicsSandboxState> saved;
    for (std::size_t step = 1u; step + savedSample + 1u < 2u * samples;
         ++step) {
        const bool again = step >= samples;
        const std::size_t sample =
                again ? step - samples + savedSample + 1u : step;
        if (step == samples) {
            const auto restored = sandbox.RestoreState(*saved);
            if (!restored) return Fail(replay, restored.Error().diagnostic);
            tick = restored.Value().tick;
        }
        const std::uint64_t sampleTick =
                sample * trajectory.FixedStepMs() / options.tickDurationMs -
                1u;
        const auto state = sandbox.AdvanceTicks(
                static_cast<std::uint32_t>(sampleTick - tick));
        if (!state) return Fail(replay, state.Error().diagnostic);
        tick = sampleTick;
        const Vector3 &position = state.Value().body.translation;
        const GmVec3 &expected = trajectory.PositionAt(sample);
        if (position.x != expected.x || position.y != expected.y ||
            position.z != expected.z) {
            return Fail(replay, "the sandbox leaves the recording at " +
                                        std::to_string(
                                                sample *
                                                trajectory.FixedStepMs()) +
                                        (again ? " ms the second time"
                                               : " ms"));
        }
        if (step == savedSample) {
            auto state = sandbox.CaptureState();
            if (!state) return Fail(replay, state.Error().diagnostic);
            saved = std::move(state).Value();
        }
    }
    return true;
}

// A piece of a recorded race on a card, 1 to replay.cardPieces. The processor
// drives up to its first tick; from that state the card drives the piece's
// ticks, comes by every recorded position, and ends in the processor's state,
// which is the one that the next piece starts from. So the pieces together
// drive each tick of the race, the countdown's too. (Which world, countdown and
// clock a recording has is found by the processor here. The cards do that
// themselves for the replays that are validated whole.)
bool FollowsInPieces(const std::string &packs, const std::string &tracks,
                     const RecordedReplay &replay, const AssetBytes &bytes,
                     SimulationBackend backend, std::uint32_t piece) {
    ReplayFile recorded;
    if (ReadReplayBytes(reinterpret_cast<const std::uint8_t *>(bytes.data()),
                        bytes.size(), &recorded) !=
        ReplayFileReadError::Success) {
        return Fail(replay, "not readable");
    }
    ReplayAssetRoute route;
    if (BuildReplayAssetRoute(recorded, &route) !=
        ReplayAssetRouteResult::Success) {
        return Fail(replay, "no route");
    }
    auto source = OpenInstalledPackDirectory(packs, {}, tracks);
    if (!source) return Fail(replay, source.Error().diagnostic);
    PhysicsSandboxOptions options;
    options.backend = SimulationBackend::OptimizedCpu;
    auto created = CreatePhysicsSandbox(std::move(source).Value(), options);
    if (!created) return Fail(replay, created.Error().diagnostic);
    PhysicsSandbox sandbox = std::move(created).Value();
    ReplayIdentity identity;
    identity.name = replay.file;
    const auto loaded = sandbox.LoadReplay({bytes.data(), bytes.size()},
                                           identity);
    if (!loaded) return Fail(replay, loaded.Error().diagnostic);
    const auto scene = sandbox.ReadScene();
    if (!scene) return Fail(replay, scene.Error().diagnostic);

    using Access = runtime_test::PhysicsSandboxRuntimeTestAccess;
    const ReplaySimulationSession &map = *Access::Session(sandbox);
    const ReplaySimulationDefinition &race = *Access::Definition(sandbox);
    ReplayValidationConfiguration configuration;
    configuration.requestedSamples = 0xffffffffu;
    configuration.controlTickMs = options.tickDurationMs;
    configuration.validationPrestartMs =
            scene.Value().recordedFrames.countdownMs != 0u
                    ? scene.Value().recordedFrames.countdownMs
                    : options.prestartDurationMs;
    configuration.inputTimeBaseMs = 100000u;
    configuration.ghostClockMs = RecordedClockMs(
            recorded, route.validationMode, map, race, configuration);
    ReplayControlPlan plan;
    if (!BuildRecordedControlPlan(recorded, route.validationMode, configuration,
                                  &plan)) {
        return Fail(replay, "no ticks");
    }
    const std::size_t begin =
            plan.ticks.size() * (piece - 1u) / replay.cardPieces;
    const std::size_t end = plan.ticks.size() * piece / replay.cardPieces;

    tmnf::simulation::DeterministicExecutionScope scope;
    const std::uint32_t seed = RecordedValidationSeed(recorded);
    const std::uint32_t random = tmnf::simulation::CaptureGameRandomState();
    const auto start = [&](SimulationBackend engine) {
        auto session = map.ClonePrepared(engine);
        if (session == nullptr) return session;
        ConfigureRecordedRace(recorded, *session);
        tmnf::simulation::RestoreGameRandomState(random);
        if (session->StartIncremental(race, plan.ticks.front(), seed) !=
            ReplaySimulationRunResult::Success) {
            session.reset();
        }
        return session;
    };
    const auto processor = start(SimulationBackend::OptimizedCpu);
    if (processor == nullptr ||
        processor->AdvanceTicks(plan.ticks.data(), begin, 0u) !=
                ReplaySimulationRunResult::Success) {
        return Fail(replay, "the processor does not get to the piece");
    }
    const auto first = processor->CaptureRuntimeClone();
    if (processor->AdvanceTicks(plan.ticks.data() + begin, end - begin,
                                begin) != ReplaySimulationRunResult::Success) {
        return Fail(replay, "the processor does not drive the piece");
    }
    const auto last = processor->CaptureRuntimeClone();
    const auto card = start(backend);
    if (first == nullptr || last == nullptr || card == nullptr ||
        !card->PrepareRuntimeCloneRestore(*first)) {
        return Fail(replay, "the card does not start at the piece");
    }
    card->RestoreRuntimeClone(*first);
    const auto driven = card->AdvanceIncremental(plan.ticks, begin,
                                                 end - begin);
    if (driven.result != ReplaySimulationRunResult::Success) {
        return Fail(replay, "the card does not drive the piece: " +
                                    card->CudaInitializationDiagnostic());
    }
    // The recording goes on for a moment after the finish, where the game
    // drives on otherwise: there only the processor's state counts.
    const std::size_t finish =
            (configuration.validationPrestartMs + loaded.Value().durationMs) /
            options.tickDurationMs;
    std::size_t positions = 0u, compared = 0u;
    for (std::size_t tick = begin; tick < std::min(end, finish); ++tick) {
        positions += plan.ticks[tick].comparisonTarget.has_value() ? 1u : 0u;
    }
    for (const ReplayTrajectoryObservation &at : driven.observations) {
        if (!at.comparison.has_value()) continue;
        if (compared == positions) break;
        const GmVec3 &off = at.comparison->delta;
        if (off.x != 0.0f || off.y != 0.0f || off.z != 0.0f) {
            return Fail(replay, "leaves recorded position " +
                                        std::to_string(compared + 1u) +
                                        " of the piece");
        }
        ++compared;
    }
    if (positions == 0u || compared != positions) {
        return Fail(replay, std::to_string(compared) + " of " +
                                    std::to_string(positions) +
                                    " recorded positions compared");
    }
    const auto left = card->CaptureRuntimeClone();
    if (left == nullptr || ReplaySimulationInstanceSemanticHash(*left) !=
                                   ReplaySimulationInstanceSemanticHash(*last)) {
        return Fail(replay, "the card's state after tick " +
                                    std::to_string(end) +
                                    " is not the processor's");
    }
    std::cout << replay.file << " ticks " << begin << " to " << end << " of "
              << plan.ticks.size() << ", " << compared
              << " recorded positions, and the processor's state" << std::endl;
    return scope.Established();
}

// A replay opened before the player has the map's file and again after: the
// file counts at once, and the number of the map says that it is another one.
bool TakesPlayerFileLater(const std::string &packs, const std::string &tracks,
                          const std::string &path) {
    const auto fail = [](const std::string &problem) {
        std::cerr << "a map file that comes later: " << problem << '\n';
        return false;
    };
    const AssetBytes bytes = ReadBytes(path);
    std::uint64_t fingerprints[3] = {};
    for (std::size_t load = 0u; load < 3u; ++load) {
        const bool hasFile = load > 0u;
        auto source = OpenInstalledPackDirectory(
                packs, {}, hasFile ? tracks : tracks + "/none");
        if (!source) return fail(source.Error().diagnostic);
        PhysicsSandboxOptions options;
        options.backend = SimulationBackend::OptimizedCpu;
        auto created =
                CreatePhysicsSandbox(std::move(source).Value(), options);
        if (!created) return fail(created.Error().diagnostic);
        PhysicsSandbox sandbox = std::move(created).Value();
        const auto loaded = sandbox.LoadReplay({bytes.data(), bytes.size()},
                                               ReplayIdentity{path});
        if (!loaded) return fail(loaded.Error().diagnostic);
        const auto scene = sandbox.ReadScene();
        if (!scene) return fail(scene.Error().diagnostic);
        const PhysicsSandboxRaceRules &rules = scene.Value().raceRules;
        if (rules.usesPlayerMapFile != hasFile) {
            return fail(hasFile ? "not used" : "used without being there");
        }
        fingerprints[load] = rules.mapFingerprint;
    }
    if (fingerprints[1] == 0u || fingerprints[1] != fingerprints[2]) {
        return fail("the same map has two fingerprints");
    }
    if (fingerprints[0] == fingerprints[1]) {
        return fail("two maps have the same fingerprint");
    }
    return true;
}

// The finish line comes to the car: as the race ends, the car is at the
// finish where the scene's block motions have it, and not where the map places
// it.
bool MeetsMovingFinish(const std::string &packs, const std::string &path) {
    const auto fail = [](const std::string &problem) {
        std::cerr << "a finish that moves: " << problem << '\n';
        return false;
    };
    const AssetBytes bytes = ReadBytes(path);
    auto source = OpenInstalledPackDirectory(packs);
    if (!source) return fail(source.Error().diagnostic);
    PhysicsSandboxOptions options;
    options.backend = SimulationBackend::OptimizedCpu;
    auto created = CreatePhysicsSandbox(std::move(source).Value(), options);
    if (!created) return fail(created.Error().diagnostic);
    PhysicsSandbox sandbox = std::move(created).Value();
    ReplayIdentity identity;
    identity.name = "moving finish";
    const auto loaded =
            sandbox.LoadReplay({bytes.data(), bytes.size()}, identity);
    if (!loaded) return fail(loaded.Error().diagnostic);
    const auto read = sandbox.ReadScene();
    if (!read) return fail(read.Error().diagnostic);
    const PhysicsSandboxSceneView &scene = read.Value();
    PhysicsSandboxStateView state = loaded.Value();
    while (!state.raceCompleted) {
        const auto next = sandbox.AdvanceTicks(1u);
        if (!next) return fail("the race does not end");
        state = next.Value();
    }
    const auto at = [&](std::int32_t blockMotion, bool moved) {
        const PhysicsSandboxTransform by = moved
                ? BlockMotionTransform(scene.blockMotions[blockMotion],
                                       state.blockClockMs)
                : PhysicsSandboxTransform{};
        Vector3 low{1.0e9f, 1.0e9f, 1.0e9f}, high{-1.0e9f, -1.0e9f, -1.0e9f};
        for (const auto &trigger : scene.checkpointTriggers) {
            if (trigger.blockMotion != blockMotion) continue;
            for (const auto &triangle : trigger.triangles) {
                for (const Vector3 &v : {triangle.a, triangle.b, triangle.c}) {
                    const float x = by.basisX.x * v.x + by.basisY.x * v.y +
                                    by.basisZ.x * v.z + by.translation.x;
                    const float y = by.basisX.y * v.x + by.basisY.y * v.y +
                                    by.basisZ.y * v.z + by.translation.y;
                    const float z = by.basisX.z * v.x + by.basisY.z * v.y +
                                    by.basisZ.z * v.z + by.translation.z;
                    low = {std::min(low.x, x), std::min(low.y, y),
                           std::min(low.z, z)};
                    high = {std::max(high.x, x), std::max(high.y, y),
                            std::max(high.z, z)};
                }
            }
        }
        const float reach = 2.5f;  // (half a car)
        const Vector3 &car = state.car.position;
        return car.x > low.x - reach && car.x < high.x + reach &&
               car.y > low.y - reach && car.y < high.y + reach &&
               car.z > low.z - reach && car.z < high.z + reach;
    };
    for (const auto &trigger : scene.checkpointTriggers) {
        if (trigger.role == PhysicsSandboxCheckpointTriggerRole::Checkpoint ||
            trigger.blockMotion < 0) {
            continue;
        }
        if (at(trigger.blockMotion, true) && !at(trigger.blockMotion, false)) {
            return true;
        }
    }
    return fail("not at the car as the race ends");
}

// The size a script gives the car, as a sandbox tells it: with the car's shapes
// at rest it gives the ones the physics looked for contacts with.
bool TellsSizeOfAxes(const std::string &packs, const std::string &path) {
    const auto fail = [](const std::string &problem) {
        std::cerr << "the size of each axis: " << problem << '\n';
        return false;
    };
    const auto near = [](float a, float b) { return std::fabs(a - b) < 1e-4f; };
    const AssetBytes bytes = ReadBytes(path);
    for (const SimulationBackend backend :
         {SimulationBackend::Reference, SimulationBackend::OptimizedCpu}) {
        auto source = OpenInstalledPackDirectory(packs);
        if (!source) return fail(source.Error().diagnostic);
        PhysicsSandboxOptions options;
        options.backend = backend;
        options.recordContactChecks = true;
        auto created =
                CreatePhysicsSandbox(std::move(source).Value(), options);
        if (!created) return fail(created.Error().diagnostic);
        PhysicsSandbox sandbox = std::move(created).Value();
        ReplayIdentity identity;
        identity.name = path;
        const auto loaded =
                sandbox.LoadReplay({bytes.data(), bytes.size()}, identity);
        if (!loaded) return fail(loaded.Error().diagnostic);
        const auto scene = sandbox.ReadScene();
        if (!scene) return fail(scene.Error().diagnostic);
        const auto &shapes = scene.Value().carEllipsoids;
        const auto &wheels = scene.Value().carWheelShapes;
        std::size_t changed = 0u;
        for (std::uint64_t tick = loaded.Value().tick;
             tick < loaded.Value().durationMs / options.tickDurationMs;
             ++tick) {
            const auto state = sandbox.AdvanceTicks(1u);
            if (!state) return fail(state.Error().diagnostic);
            const Vector3 &size = state.Value().carScale;
            if (size.x == 1.0f && size.y == 1.0f && size.z == 1.0f) continue;
            ++changed;
            const float largest = std::max({size.x, size.y, size.z});
            for (std::size_t wheel = 0u; wheel < wheels.size(); ++wheel) {
                const auto &shape = shapes[wheels[wheel]];
                const Vector3 &radii = state.Value().wheelShapes[wheel].radii;
                const Vector3 grown =
                        shape.sphere ? Vector3{largest, largest, largest}
                                     : size;
                if (!near(radii.x, shape.radii.x * grown.x) ||
                    !near(radii.y, shape.radii.y * grown.y) ||
                    !near(radii.z, shape.radii.z * grown.z)) {
                    return fail("a wheel's radii at " +
                                std::to_string(state.Value().timeMs) + " ms");
                }
            }
            for (const auto &check : state.Value().contactChecks) {
                // How far a part of the body is from the car's middle.
                const Vector3 &part = check.carScale;
                for (std::size_t index = 0u; index < shapes.size(); ++index) {
                    if (std::find(wheels.begin(), wheels.end(),
                                  static_cast<std::int32_t>(index)) !=
                        wheels.end()) {
                        continue;
                    }
                    const Vector3 &rest = shapes[index].position;
                    const Vector3 &there = check.shapes[index].translation;
                    const float away = std::hypot(rest.x * part.x,
                                                  rest.y * part.y,
                                                  rest.z * part.z);
                    const float is = std::hypot(there.x - check.position.x,
                                                there.y - check.position.y,
                                                there.z - check.position.z);
                    if (std::fabs(away - is) > 1e-3f) {
                        return fail("a part of the body at " +
                                    std::to_string(state.Value().timeMs) +
                                    " ms");
                    }
                }
            }
        }
        if (changed == 0u) return fail("never changes");
    }
    return true;
}

// How the recorded race started, for a race driven from the map alone: a
// countdown that was not as long as usual, a clock that had run before.
bool TellsStartOfRace(const std::string &packs, const std::string &path,
                      std::uint32_t countdownMs, bool clockRan) {
    const auto fail = [&](const std::string &problem) {
        std::cerr << path << ": the start of the race: " << problem << '\n';
        return false;
    };
    const AssetBytes bytes = ReadBytes(path);
    auto source = OpenInstalledPackDirectory(packs);
    if (!source) return fail(source.Error().diagnostic);
    PhysicsSandboxOptions options;
    options.backend = SimulationBackend::OptimizedCpu;
    auto created = CreatePhysicsSandbox(std::move(source).Value(), options);
    if (!created) return fail(created.Error().diagnostic);
    PhysicsSandbox sandbox = std::move(created).Value();
    ReplayIdentity identity;
    identity.name = path;
    if (!sandbox.LoadReplay({bytes.data(), bytes.size()}, identity)) {
        return fail("not loaded");
    }
    const auto scene = sandbox.ReadScene();
    if (!scene) return fail(scene.Error().diagnostic);
    const PhysicsSandboxRecordedFrames &frames = scene.Value().recordedFrames;
    if (frames.countdownMs != countdownMs) {
        return fail("a countdown of " + std::to_string(frames.countdownMs) +
                    " ms");
    }
    return frames.clockAtStartMs.has_value() == clockRan ||
           fail(clockRan ? "no clock" : "a clock");
}

// Keys for the scripts that the player used before the start: a race driven from
// other inputs has them too, and they are not among the inputs to change.
bool KeepsCountdownKeys(const std::string &packs, const std::string &path) {
    const auto fail = [](const std::string &problem) {
        std::cerr << "keys for scripts in the countdown: " << problem << '\n';
        return false;
    };
    const AssetBytes bytes = ReadBytes(path);
    auto source = OpenInstalledPackDirectory(packs);
    if (!source) return fail(source.Error().diagnostic);
    PhysicsSandboxOptions options;
    options.backend = SimulationBackend::OptimizedCpu;
    options.timelineMode = PhysicsSandboxTimelineMode::Canonical;
    options.simulationHorizonMs = 20000u;
    auto created = CreatePhysicsSandbox(std::move(source).Value(), options);
    if (!created) return fail(created.Error().diagnostic);
    PhysicsSandbox sandbox = std::move(created).Value();
    ReplayIdentity identity;
    identity.name = path;
    if (!sandbox.LoadReplay({bytes.data(), bytes.size()}, identity)) {
        return fail("not loaded");
    }
    const auto scene = sandbox.ReadScene();
    if (!scene) return fail(scene.Error().diagnostic);
    const auto &keys = scene.Value().recordedFrames.countdownInputs;
    if (keys.size() != 2u || keys[0].timeMs != -2457 ||
        keys[1].timeMs != -2387 ||
        keys[0].action != PhysicsSandboxInputAction::TMUnlimiterKey1 ||
        keys[1].action != PhysicsSandboxInputAction::TMUnlimiterKey1) {
        return fail("not the two of the recording");
    }
    const auto inputs = sandbox.ReadInputs();
    if (!inputs) return fail(inputs.Error().diagnostic);
    for (const PhysicsSandboxInputEvent &event : inputs.Value()) {
        if (event.timeMs < 0) return fail("among the inputs of the race");
    }
    return true;
}

// A script that gives up when the car stands still for too long, which it does
// with nothing but the first keys: the attempt has no finish then, in the same
// tick on both engines, and again from a state saved before it.
bool GivesUp(const std::string &packs, const std::string &path) {
    constexpr std::uint32_t GivesUpMs = 15640u;
    constexpr std::uint32_t TickMs = 10u;
    const auto fail = [](const std::string &problem) {
        std::cerr << "a script that gives up: " << problem << '\n';
        return false;
    };
    const AssetBytes bytes = ReadBytes(path);
    for (const SimulationBackend backend :
         {SimulationBackend::Reference, SimulationBackend::OptimizedCpu}) {
        auto source = OpenInstalledPackDirectory(packs);
        if (!source) return fail(source.Error().diagnostic);
        PhysicsSandboxOptions options;
        options.backend = backend;
        options.tickDurationMs = TickMs;
        auto created =
                CreatePhysicsSandbox(std::move(source).Value(), options);
        if (!created) return fail(created.Error().diagnostic);
        PhysicsSandbox sandbox = std::move(created).Value();
        ReplayIdentity identity;
        identity.name = path;
        if (!sandbox.LoadReplay({bytes.data(), bytes.size()}, identity)) {
            return fail("not loaded");
        }
        const auto recorded = sandbox.ReadInputs();
        if (!recorded) return fail(recorded.Error().diagnostic);
        std::vector<PhysicsSandboxInputEvent> first;
        for (const PhysicsSandboxInputEvent &event : recorded.Value()) {
            if (event.timeMs < 1500) first.push_back(event);
        }
        if (!sandbox.ReplaceInputs(first)) return fail("inputs refused");
        if (!sandbox.AdvanceTicks(GivesUpMs / TickMs - 10u)) {
            return fail("not driven");
        }
        const auto saved = sandbox.CaptureState();
        if (!saved) return fail(saved.Error().diagnostic);
        for (int time = 0; time < 2; ++time) {
            const auto restored = sandbox.RestoreState(saved.Value());
            if (!restored || restored.Value().raceGivenUp) {
                return fail("given up in a state from before it");
            }
            for (std::uint32_t tick = 0u; tick < 200u; ++tick) {
                const auto state = sandbox.AdvanceTicks(1u);
                if (!state) return fail(state.Error().diagnostic);
                if (state.Value().raceGivenUp !=
                            (state.Value().timeMs >= GivesUpMs) ||
                    state.Value().raceCompleted) {
                    return fail("another outcome at " +
                                std::to_string(state.Value().timeMs) + " ms");
                }
            }
        }
    }
    return true;
}

// A server's replay of a player on it: its samples have times of their own, on
// a clock that started before the race. It repeats bit for bit for 224 s, until
// a wheel meets grass where the map has fabric (the player's game had another
// material there; the game itself rejects the replay too).
bool FollowsServerReplay(const std::string &packs, const std::string &path) {
    const auto fail = [](const std::string &problem) {
        std::cerr << "a server's replay: " << problem << '\n';
        return false;
    };
    const AssetBytes bytes = ReadBytes(path);
    if (bytes.empty()) return fail("file missing");
    auto source = OpenInstalledPackDirectory(packs);
    if (!source) return fail(source.Error().diagnostic);
    auto context = CreateValidationContext(std::move(source).Value());
    if (!context) return fail(context.Error().diagnostic);
    ValidationOptions options;
    options.backend = SimulationBackend::OptimizedCpu;
    ReplayIdentity identity;
    identity.name = "server replay";
    const auto report = ValidateReplay(
            context.Value(), {bytes.data(), bytes.size()}, identity, options);
    if (!report) return fail(report.Error().diagnostic);
    const auto &leaves = report.Value().firstExactDeviation;
    if (report.Value().valid || !leaves) return fail("repeats to the end");
    return leaves->ghostTimeMs == 224020 ||
           fail("leaves the recording at " +
                std::to_string(leaves->ghostTimeMs) + " ms");
}

struct MapAlone {
    const char *file;
    MapWorld world;
};

// Maps without any recording.
const MapAlone MapsAlone[] = {
        // The game ends while it builds this one.
        {"map-size-first-block-outside.Challenge.Gbx", MapWorld::TMUnlimiter},
        {"plain.Challenge.Gbx", MapWorld::Game},
        {"tmunlimiter-04-other-environments.Challenge.Gbx",
         MapWorld::TMUnlimiter},
        {"tmunlimiter-12-moved.Challenge.Gbx", MapWorld::TMUnlimiter},
        {"tmunlimiter-13-moved.Challenge.Gbx", MapWorld::TMUnlimiter13},
        {"tmunlimiter-20-scaled.Challenge.Gbx", MapWorld::Game},
};

bool Recognizes(const std::string &packs, const std::string &maps,
                const MapAlone &map) {
    const auto fail = [&map](const std::string &problem) {
        std::cerr << map.file << ": " << problem << '\n';
        return false;
    };
    const AssetBytes bytes = ReadBytes(maps + "/" + map.file);
    if (bytes.empty()) return fail("file missing");
    auto source = OpenInstalledPackDirectory(packs);
    if (!source) return fail(source.Error().diagnostic);
    PhysicsSandboxOptions options;
    options.backend = SimulationBackend::OptimizedCpu;
    options.timelineMode = PhysicsSandboxTimelineMode::Canonical;
    options.simulationHorizonMs = 1000u;
    auto created = CreatePhysicsSandbox(std::move(source).Value(), options);
    if (!created) return fail(created.Error().diagnostic);
    PhysicsSandbox sandbox = std::move(created).Value();
    ReplayIdentity identity;
    identity.name = map.file;
    const auto loaded =
            sandbox.LoadScenario({bytes.data(), bytes.size()}, identity);
    if (!loaded) return fail(loaded.Error().diagnostic);
    const auto scene = sandbox.ReadScene();
    if (!scene) return fail(scene.Error().diagnostic);
    return scene.Value().raceRules.mapWorld == map.world ||
           fail("recognised for another world");
}

// TMX 6950978: scripts that keep lists of lists hold the car in the air. The
// place is the one that a recording of the map has for its first seconds; the
// recording itself takes minutes to load, for its random numbers.
bool HoldsCarWithNestedLists(const std::string &packs,
                             const std::string &path) {
    const auto fail = [](const std::string &problem) {
        std::cerr << "scripts with lists of lists: " << problem << '\n';
        return false;
    };
    const AssetBytes bytes = ReadBytes(path);
    if (bytes.empty()) return fail("file missing");
    for (const SimulationBackend backend :
         {SimulationBackend::Reference, SimulationBackend::OptimizedCpu}) {
        auto source = OpenInstalledPackDirectory(packs);
        if (!source) return fail(source.Error().diagnostic);
        PhysicsSandboxOptions options;
        options.backend = backend;
        options.timelineMode = PhysicsSandboxTimelineMode::Canonical;
        options.simulationHorizonMs = 10000u;
        auto created = CreatePhysicsSandbox(std::move(source).Value(), options);
        if (!created) return fail(created.Error().diagnostic);
        PhysicsSandbox sandbox = std::move(created).Value();
        ReplayIdentity identity;
        identity.name = "nested lists";
        const auto loaded =
                sandbox.LoadScenario({bytes.data(), bytes.size()}, identity);
        if (!loaded) return fail(loaded.Error().diagnostic);
        for (std::uint32_t second = 1u; second <= 5u; ++second) {
            const auto state = sandbox.AdvanceTicks(100u);
            if (!state) return fail(state.Error().diagnostic);
            const Vector3 &place = state.Value().body.translation;
            if (place.x != 415.0f || place.y != 10.209999f ||
                place.z != 478.799988f) {
                return fail("the car is not held after " +
                            std::to_string(second) + " s");
            }
        }
    }
    return true;
}

// On a card's backend the processor drives a sandbox with scripts. It says when
// the race ended as the optimized CPU backend does.
bool TellsFinishOnCard(const std::string &packs, const std::string &path,
                       SimulationBackend card) {
    const auto fail = [&path](const std::string &problem) {
        std::cerr << path << ": finish on a card: " << problem << '\n';
        return false;
    };
    const AssetBytes bytes = ReadBytes(path);
    if (bytes.empty()) return fail("file missing");
    std::optional<std::uint64_t> finish;
    for (const SimulationBackend backend :
         {SimulationBackend::OptimizedCpu, card}) {
        auto source = OpenInstalledPackDirectory(packs);
        if (!source) return fail(source.Error().diagnostic);
        PhysicsSandboxOptions options;
        options.backend = backend;
        auto created = CreatePhysicsSandbox(std::move(source).Value(), options);
        if (!created) return fail(created.Error().diagnostic);
        PhysicsSandbox sandbox = std::move(created).Value();
        ReplayIdentity identity;
        identity.name = path;
        const auto loaded =
                sandbox.LoadReplay({bytes.data(), bytes.size()}, identity);
        if (!loaded) return fail(loaded.Error().diagnostic);
        const auto state = sandbox.AdvanceTicks(static_cast<std::uint32_t>(
                loaded.Value().durationMs / 10u - loaded.Value().tick));
        if (!state) return fail(state.Error().diagnostic);
        if (!state.Value().raceCompleted || !state.Value().finishTime ||
            state.Value().finishTimeMs !=
                    state.Value().finishTime->estimatedNs / 1000000u) {
            return fail("no exact finish time");
        }
        const std::uint64_t time = state.Value().finishTime->estimatedNs;
        if (time != finish.value_or(time)) {
            return fail(std::to_string(time) + " ns instead of " +
                        std::to_string(*finish));
        }
        finish = time;
    }
    return true;
}

}  // namespace

int main(int argc, char **argv) {
    // <replays folder> [maps, or cuda-finish|hip-finish, or
    // reference|optimized-cpu|sandbox, and -1 to -12: a twelfth of the replays,
    // so that no test takes long; the sandbox in 24 parts, maps in 3; or
    // cuda-1/79 to cuda-79/79 and the same for hip: one replay on a graphics
    // card, or a piece of one (RecordedReplay::cardPieces)].
    if (argc < 2) return 1;
    const std::string only = argc > 2 ? argv[2] : "";
    bool passed = true;
    for (const NamedContent &content : NamedContents) {
        const AssetBytes bytes =
                ReadBytes(std::string(argv[1]) + "/" + content.file);
        const auto features =
                TMUnlimiterFeaturesNotSimulated({bytes.data(), bytes.size()});
        if (bytes.empty() || features != content.features) {
            std::cerr << content.file << ": names";
            for (const TMUnlimiterFeature feature : features) {
                std::cerr << ' ' << TMUnlimiterFeatureName(feature);
            }
            std::cerr << '\n';
            passed = false;
        }
    }
    const char *packs = std::getenv("FOREVERVALIDATOR_TEST_PACKS");
    if (packs == nullptr) return passed ? 77 : 1;
    const std::string tracks = std::string(argv[1]) + "/Tracks";
    // The checks of single maps, one after the other. maps-1 to maps-3: a third
    // of them each.
    const std::string replays = std::string(argv[1]) + "/";
    std::vector<std::function<bool()>> maps;
    for (const MapAlone &map : MapsAlone) {
        maps.push_back([&] {
            return Recognizes(packs, replays + "../maps", map);
        });
    }
    maps.push_back([&] {
        return MeetsMovingFinish(
                packs, replays + "tmunlimiter-20-moving-finish.Replay.Gbx");
    });
    maps.push_back([&] {
        return TellsSizeOfAxes(
                packs, replays + "tmunlimiter-20-script-car-size.Replay.Gbx");
    });
    maps.push_back([&] {
        return TellsStartOfRace(packs,
                                replays + "recorded-countdown.Replay.Gbx",
                                2510u, false);
    });
    maps.push_back([&] {
        return TellsStartOfRace(
                packs, replays + "tmunlimiter-11-race-clock.Replay.Gbx", 0u,
                true);
    });
    maps.push_back([&] {
        return KeepsCountdownKeys(
                packs,
                replays + "tmunlimiter-20-script-countdown-keys.Replay.Gbx");
    });
    maps.push_back([&] {
        return GivesUp(packs,
                       replays + "tmunlimiter-20-script-give-up.Replay.Gbx");
    });
    maps.push_back([&] {
        return FollowsServerReplay(packs,
                                   replays + "server-sample-times.Replay.Gbx");
    });
    maps.push_back([&] {
        return TakesPlayerFileLater(
                packs, tracks,
                replays + "tmunlimiter-07-inverted.Replay.Gbx");
    });
    maps.push_back([&] {
        return HoldsCarWithNestedLists(
                packs, replays + "../maps/tmunlimiter-20-script-nested-lists"
                                 ".Challenge.Gbx");
    });
    for (const FollowedStart &start : FollowedStarts) {
        maps.push_back([&] {
            const AssetBytes bytes = ReadBytes(replays + start.replay.file);
            return (!bytes.empty() || Fail(start.replay, "file missing")) &&
                   SandboxFollows(packs, tracks, start.replay, bytes,
                                  start.samples);
        });
    }
    for (std::size_t index = 0u; index < maps.size(); ++index) {
        if (only.empty() || only == "maps" ||
            only == "maps-" + std::to_string(index % 3u + 1u)) {
            passed = maps[index]() && passed;
        }
    }
    // (cuda-3/79: the third; the second number says that all of them have a part.)
    std::string card;
    std::size_t cardPart = 0u, cardParts = 0u;
    for (const RecordedReplay &replay : Replays) cardParts += replay.cardPieces;
    if ((only.rfind("cuda-", 0u) == 0u || only.rfind("hip-", 0u) == 0u) &&
        only != "cuda-finish" && only != "hip-finish") {
        const std::size_t dash = only.find('-');
        std::size_t of = 0u;
        if (std::sscanf(only.c_str() + dash, "-%zu/%zu", &cardPart, &of) != 2 ||
            of != cardParts || cardPart == 0u || cardPart > of) {
            std::cerr << only << ": a card's parts go from 1/" << cardParts
                      << " to " << cardParts << '/' << cardParts << '\n';
            return 1;
        }
        card = only.substr(0u, dash);
    }
    std::size_t next = 0u;
    std::size_t before = 0u;   // the card's parts of the replays before
    for (const RecordedReplay &replay : Replays) {
        const std::string share = "-" + std::to_string(next % 12u + 1u);
        const std::string sandboxShare =
                "-" + std::to_string(next % 24u + 1u);
        ++next;
        const std::size_t piece = cardPart - before;
        const bool onCard = cardPart > before && piece <= replay.cardPieces;
        before += replay.cardPieces;
        const AssetBytes bytes =
                ReadBytes(std::string(argv[1]) + "/" + replay.file);
        if (bytes.empty()) {
            passed = Fail(replay, "file missing");
            continue;
        }
        const auto runs = [&](const char *part) {
            return only.empty() || only == part + share;
        };
        if (runs("reference") && !replay.slow) {
            passed = Validates(packs, tracks, replay, bytes,
                               SimulationBackend::Reference) && passed;
        }
        if (runs("optimized-cpu")) {
            passed = Validates(packs, tracks, replay, bytes,
                               SimulationBackend::OptimizedCpu) && passed;
        }
        for (const auto &[part, backend] :
             {std::pair{"cuda", SimulationBackend::Cuda},
              std::pair{"hip", SimulationBackend::Hip}}) {
            if (card != part || !onCard) continue;
            if (replay.slowOnCards) {
                std::cout << "skipped: " << replay.file
                          << " takes one thread of a card minutes; not driven "
                             "there, only searched on\n";
                return passed ? 77 : 1;
            }
            const auto start = std::chrono::steady_clock::now();
            passed = (replay.cardPieces == 1u
                              ? Validates(packs, tracks, replay, bytes, backend)
                              : FollowsInPieces(
                                        packs, tracks, replay, bytes, backend,
                                        static_cast<std::uint32_t>(piece))) &&
                     passed;
            std::cout << part << ' ' << replay.file << ": "
                      << std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - start)
                                 .count()
                      << " s" << std::endl;
        }
        if (only.empty() || only == "sandbox" + sandboxShare) {
            passed = SandboxFollows(packs, tracks, replay, bytes) && passed;
        }
    }
    for (const auto &[part, backend] :
         {std::pair{"cuda-finish", SimulationBackend::Cuda},
          std::pair{"hip-finish", SimulationBackend::Hip}}) {
        for (const char *file : {"tmunlimiter-20-scripts.Replay.Gbx",
                                 "tmunlimiter-20-script-finish.Replay.Gbx"}) {
            if (only == part) {
                passed = TellsFinishOnCard(packs, replays + file, backend) &&
                         passed;
            }
        }
    }
    if (only.empty() || only == "invalid") {
        for (const ExpectedVerdict &replay : Invalid) {
            passed = IsInvalid(packs, argv[1], replay) && passed;
        }
    }
    if (passed) std::cout << "recorded replays repeat exactly\n";
    return passed ? 0 : 1;
}
