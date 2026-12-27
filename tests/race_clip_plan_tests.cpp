// What a TMUnlimiter map's MediaTracker clips and triggers do to a car: which
// ones act where and when, and the cars they lead to.
#include "engine/game/race_clip_plan.h"
#include "engine/game/race_clip_steps.h"
#include "format/replay/tmunlimiter_map_reader.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

using Effect = ETMUnlimiterEffect;
using Condition = EMediaClipCondition;

int failures = 0;

void Check(bool holds, const char *what) {
    if (holds) return;
    std::cerr << "FAILED: " << what << '\n';
    ++failures;
}

VehicleSimulationDefinition Car() {
    VehicleSimulationDefinition vehicle;
    vehicle.initialParameters.linearSpeedCap = 277.0f;
    vehicle.tuning.bodyAirResponse.groundedSolidFeedback1 = 1.0f;
    vehicle.tuning.bodyAirResponse.airborneSolidFeedback1 = 1.0f;
    vehicle.tuning.turbo.impulseScaleA = 5.0f;
    vehicle.tuning.turbo.impulseScaleB = 20.0f;
    vehicle.tuning.turbo.durationA = 250u;
    vehicle.tuning.turbo.durationB = 250u;
    return vehicle;
}

// A clip in one cell, with its effects.
void Add(TMUnlimiterClips &clips, GmNat3 cell,
         std::vector<TMUnlimiterClipEffect> effects,
         Condition condition = Condition::None, float value = 0.0f) {
    if (!effects.empty()) {
        clips.clips.push_back(
                {static_cast<std::uint32_t>(clips.triggers.size()),
                 std::move(effects), {}});
    }
    clips.triggers.push_back({{cell}, condition, value});
}

RaceClipPlan Plan(const TMUnlimiterClips &clips,
                  ETMUnlimiterVersion version = ETMUnlimiterVersion::V12,
                  EMapWorld world = EMapWorld::TMUnlimiter) {
    return BuildRaceClipPlan(clips, version, world, {32.0f, 8.0f, 32.0f},
                             Car());
}

GmVec3 speedOfCar;
GmVec3 positionOfCar;
RaceCarUpdate updateOfCar;

bool Advance(const RaceClipPlan &plan, const GmVec3 &position, float speedKmh,
             std::uint32_t raceTimeMs, RaceClipProgress &progress) {
    GmIso4 car;
    car.SetIdentity();
    car.translation = position;
    const GmVec3 before{1.0f, 2.0f, 3.0f};
    RaceClipBody body;
    body.position = position;
    body.speed = before;
    updateOfCar = plan.Advance(car, speedKmh, raceTimeMs, progress, body);
    speedOfCar = body.speed;
    positionOfCar = body.position;
    return updateOfCar.setup ||
           updateOfCar.body != RaceCarUpdate::NoBody || speedOfCar.x != before.x ||
           speedOfCar.y != before.y || speedOfCar.z != before.z;
}

const GmVec3 InCell1{33.0f, 9.0f, 33.0f};
const GmVec3 InCell2{65.0f, 9.0f, 33.0f};
const GmVec3 Nowhere{500.0f, 9.0f, 33.0f};

void Cells() {
    TMUnlimiterClips clips;
    Add(clips, {0u, 1u, 1u}, {{Effect::SetGravity, 2.0f, {}}});
    Add(clips, {1u, 1u, 1u}, {{Effect::SetGravity, 3.0f, {}}});
    Add(clips, {1u, 1u, 1u}, {{Effect::SetGravity, 4.0f, {}}});
    const RaceClipPlan plan = Plan(clips);
    Check(plan.Active(), "a map with effects has a plan");
    Check(plan.ClipAt({31.99f, 9.0f, 33.0f}) == 0 &&
                  plan.ClipAt({32.0f, 9.0f, 33.0f}) == 1,
          "a cell starts at a multiple of its size");
    Check(plan.ClipAt({-31.0f, 9.0f, 33.0f}) == 0,
          "cell 0 goes one cell below the map, as the game rounds");
    Check(plan.ClipAt({33.0f, 9.0f, 33.0f}) == 1,
          "the first clip of a shared cell wins");
    Check(plan.ClipAt(Nowhere) == RaceClipProgress::None, "no clip elsewhere");
}

void Starts() {
    TMUnlimiterClips clips;
    Add(clips, {1u, 1u, 1u}, {{Effect::SetAirGravity, -2.0f, {}}});
    Add(clips, {2u, 1u, 1u}, {{Effect::ResetEverything, 0.0f, {}}});
    const RaceClipPlan plan = Plan(clips);
    RaceClipProgress car;
    Check(!Advance(plan, Nowhere, 0.0f, 0u, car) &&
                  car == RaceClipProgress{},
          "nothing starts outside the cells");
    Check(Advance(plan, InCell1, 0.0f, 10u, car) && car.lastClip == 0,
          "a clip starts in its cell");
    const auto &body = plan.setups[car.setup].tuning.bodyAirResponse;
    Check(body.airborneSolidFeedback1 == -2.0f &&
                  body.groundedSolidFeedback1 == -1.0f,
          "air gravity: the ground's keeps its size and takes the sign");
    Check(!Advance(plan, InCell1, 0.0f, 20u, car),
          "the last clip does not start again");
    Check(Advance(plan, InCell2, 0.0f, 30u, car) && car.setup == 0u,
          "a reset gives the original car back");
    Check(Advance(plan, InCell1, 0.0f, 40u, car),
          "a clip starts again after another one");
}

void ClipsThatStartClips() {
    TMUnlimiterClips clips;
    Add(clips, {1u, 1u, 1u},
        {{Effect::SetGravity, 3.0f, {}}, {Effect::StartClip, 1.0f, {}},
         {Effect::StartClip, 9.0f, {}}});
    Add(clips, {2u, 1u, 1u}, {{Effect::SetAirGravity, 4.0f, {}}});
    Check(RaceClipsAreSimulated(clips, ETMUnlimiterVersion::V13),
          "a clip that starts another one is followed");
    const RaceClipPlan plan = Plan(clips, ETMUnlimiterVersion::V13);
    RaceClipProgress car;
    Check(Advance(plan, InCell1, 0.0f, 0u, car) && car.lastClip == 0,
          "the clip that starts another one stays the last clip");
    const auto &body = plan.setups[car.setup].tuning.bodyAirResponse;
    Check(body.airborneSolidFeedback1 == 4.0f,
          "the other clip acts in its place");

    TMUnlimiterClips conditional = clips;
    conditional.triggers[1].condition = Condition::SpeedAbove;
    Check(!RaceClipsAreSimulated(conditional, ETMUnlimiterVersion::V13),
          "not when the other clip has a condition of its own");
    TMUnlimiterClips endless;
    Add(endless, {1u, 1u, 1u}, {{Effect::StartClip, 0.0f, {}}});
    Check(!RaceClipsAreSimulated(endless, ETMUnlimiterVersion::V13),
          "nor when it starts itself");
}

void Conditions() {
    const auto starts = [](Condition condition, float value, float speed,
                           std::uint32_t timeMs) {
        TMUnlimiterClips clips;
        Add(clips, {1u, 1u, 1u}, {{Effect::SetGravity, 2.0f, {}}}, condition,
            value);
        RaceClipProgress car;
        return Advance(Plan(clips), InCell1, speed, timeMs, car);
    };
    Check(starts(Condition::SpeedAbove, 100.0f, 101.0f, 0u) &&
                  !starts(Condition::SpeedAbove, 100.0f, 100.0f, 0u),
          "speed above");
    Check(starts(Condition::SpeedBelow, 100.0f, 99.0f, 0u) &&
                  !starts(Condition::SpeedBelow, 100.0f, 100.0f, 0u),
          "speed below");
    Check(starts(Condition::TimeBelow, 5.0f, 0.0f, 4990u) &&
                  !starts(Condition::TimeBelow, 5.0f, 0.0f, 5010u),
          "time below");
    Check(!starts(Condition::TimeAbove, 5.0f, 0.0f, 4990u) &&
                  starts(Condition::TimeAbove, 5.0f, 0.0f, 5010u),
          "time above");

    TMUnlimiterClips clips;
    Add(clips, {1u, 1u, 1u}, {{Effect::SetGravity, 2.0f, {}}});
    Add(clips, {2u, 1u, 1u}, {{Effect::SetGravity, 3.0f, {}}},
        Condition::AlreadyStarted, 0.0f);
    const RaceClipPlan plan = Plan(clips);
    RaceClipProgress car;
    Check(!Advance(plan, InCell2, 0.0f, 0u, car), "the other has not started");
    Advance(plan, InCell1, 0.0f, 0u, car);
    Check(Advance(plan, InCell2, 0.0f, 0u, car), "the other has started");
}

void Frames() {
    TMUnlimiterClips clips;
    Add(clips, {1u, 1u, 1u}, {{Effect::SetGravity, 2.0f, {}}});
    Add(clips, {2u, 1u, 1u}, {{Effect::SetGravity, 3.0f, {}}});
    RaceClipPlan plan = Plan(clips);
    plan.startDelays = {2u, 3u, 0u};
    RaceClipProgress car;
    Check(!Advance(plan, InCell1, 0.0f, 0u, car) &&
                  !Advance(plan, InCell1, 0.0f, 10u, car) &&
                  Advance(plan, InCell1, 0.0f, 20u, car),
          "a clip starts with the frame, two ticks later");
    Check(!Advance(plan, InCell2, 0.0f, 30u, car) &&
                  !Advance(plan, Nowhere, 0.0f, 40u, car) &&
                  car.lastClip == 0 && car.crossing == 2u,
          "a cell left before the next frame starts nothing");
    Check(Advance(plan, InCell2, 0.0f, 50u, car), "the next one has its own");
    Check(Advance(plan, InCell1, 0.0f, 60u, car) &&
                  Advance(plan, InCell2, 0.0f, 70u, car) && car.crossing == 3u,
          "later clips start at once");
}

void Versions() {
    TMUnlimiterClips clips;
    Add(clips, {1u, 1u, 1u}, {{Effect::SetRedBoost, 40.0f, {}}});
    RaceClipProgress car;
    RaceClipPlan plan = Plan(clips, ETMUnlimiterVersion::V12);
    Advance(plan, InCell1, 0.0f, 0u, car);
    Check(plan.setups[car.setup].tuning.turbo.impulseScaleB == 40.0f,
          "1.2 sets the red boost");
    car = {};
    plan = Plan(clips, ETMUnlimiterVersion::V13);
    Advance(plan, InCell1, 0.0f, 0u, car);
    Check(plan.setups[car.setup].tuning.turbo.impulseScaleB == 20.0f &&
                  plan.setups[car.setup].tuning.turbo.durationA == 0x42200000u,
          "1.3 writes it over the yellow boost's duration");
}

// What the first clip turns the car into in version 1.3.
RaceCarSetup After(Effect effect, float value,
                   EMapWorld world = EMapWorld::TMUnlimiter) {
    TMUnlimiterClips clips;
    Add(clips, {1u, 1u, 1u}, {{effect, value, {}}});
    const RaceClipPlan plan = Plan(clips, ETMUnlimiterVersion::V13, world);
    Check(plan.Active() && RaceClipsAreSimulated(clips,
                                                 ETMUnlimiterVersion::V13),
          "an effect of 1.3 is followed");
    if (!plan.Active()) return {};
    return plan.setups[plan.nextSetup[0]];
}

void Version1302() {
    const auto ground = [](const RaceCarSetup &car) {
        return car.tuning.bodyAirResponse.groundedSolidFeedback1;
    };
    const auto air = [](const RaceCarSetup &car) {
        return car.tuning.bodyAirResponse.airborneSolidFeedback1;
    };
    const RaceCarSetup flipped = After(Effect::SetAirGravity, -7.0f);
    Check(air(flipped) == -7.0f && ground(flipped) == -1.0f,
          "a negative gravity in the air turns the ground's around");
    const RaceCarSetup kept = After(Effect::SetAirGravity, -7.0f,
                                    EMapWorld::TMUnlimiter1302);
    Check(air(kept) == -7.0f && ground(kept) == 1.0f,
          "but not in 1.3.0.2");
    TMUnlimiterClips clips;
    Add(clips, {1u, 1u, 1u}, {{Effect::SetAirGravity, 7.0f, {}}});
    Check(!TMUnlimiter1302RunsClipsDifferently(clips),
          "both 1.3 do the same with a positive gravity");
    clips.clips[0].effects[0].value = -7.0f;
    Check(TMUnlimiter1302RunsClipsDifferently(clips),
          "a negative one tells them apart");
}

void Multiplied() {
    Check(After(Effect::ScaleGravity, 3.0f)
                          .tuning.bodyAirResponse.airborneSolidFeedback1 ==
                  3.0f,
          "a multiplied gravity");
    Check(After(Effect::ScaleGravity, 0.0f)
                          .tuning.bodyAirResponse.airborneSolidFeedback1 ==
                  1.0f,
          "no gravity is ignored");
    const float cap = Car().initialParameters.linearSpeedCap;
    const RaceCarSetup fast = After(Effect::ScaleMaximumSpeedForward, 2.0f);
    Check(fast.linearSpeedCap == 2.0f * cap &&
                  fast.tuning.engineSpeedNorm == 2.0f * cap,
          "a higher maximum speed moves the car's limit");
    const RaceCarSetup slow = After(Effect::ScaleMaximumSpeedForward, 0.5f);
    Check(slow.linearSpeedCap == cap &&
                  slow.tuning.engineSpeedNorm == 0.5f * cap,
          "a lower one does not");
    Check(After(Effect::ScaleRedBoostDuration, 2.0f).tuning.turbo.durationB ==
                  500000u,
          "milliseconds taken for seconds");
}

void Followed() {
    TMUnlimiterClips clips;
    Add(clips, {1u, 1u, 1u}, {{Effect::InvertGravity, 0.0f, {}}});
    Check(RaceClipsAreSimulated(clips, ETMUnlimiterVersion::V13),
          "gravity is followed");
    Check(!RaceClipsUseMagnets(clips, ETMUnlimiterVersion::V13),
          "gravity is no magnet");
    Add(clips, {2u, 1u, 1u}, {{Effect::MagnetsOn, 0.0f, {}}});
    Check(RaceClipsAreSimulated(clips, ETMUnlimiterVersion::V13) &&
                  RaceClipsUseMagnets(clips, ETMUnlimiterVersion::V13),
          "magnets are followed, and told apart");

    // However many clips there are, only different cars count.
    TMUnlimiterClips many;
    for (std::uint32_t clip = 0u; clip < 13u; ++clip) {
        Add(many, {clip, 0u, 0u},
            {{Effect::AddSpeedX, 1.0f, {}},
             {Effect::InvertGravity, 0.0f, {}}});
    }
    Check(RaceClipsAreSimulated(many, ETMUnlimiterVersion::V13),
          "the same change in many clips stays two cars");
}

// The scripts of version 1.3, one of them from a map.
void ClipScripts() {
    const auto run = [](std::vector<std::uint8_t> script, float speedKmh,
                        RaceClipProgress progress = {}) {
        TMUnlimiterClips clips;
        Add(clips, {1u, 1u, 1u}, {});
        Add(clips, {2u, 1u, 1u},
            {{Effect::AddSpeedX, 10.0f, {}}});
        clips.clips.push_back({0u, {}, std::move(script)});
        const RaceClipPlan plan = Plan(clips, ETMUnlimiterVersion::V13);
        Check(plan.Active() && RaceClipsHaveScripts(clips),
          "a clip with a script makes a plan");
        static_cast<void>(Advance(plan, InCell1, speedKmh, 0u, progress));
        Check(progress.lastClip == RaceClipProgress::None,
          "a clip with a script can start again");
        return progress;
    };
    const auto isSpeed = [](float x, float y, float z) {
        return speedOfCar.x == x && speedOfCar.y == y && speedOfCar.z == z;
    };

    // The car goes to x = 900.
    const std::vector<std::uint8_t> teleport{0x12, 68, 1, 0, 0, 3, 0x84};
    Check(CheckClipScript(teleport) == ClipScriptSupport::Simulated,
          "the script of 9204678 is simulated");
    run(teleport, 100.0f);
    Check(positionOfCar.x == 900.0f && positionOfCar.y == InCell1.y &&
            positionOfCar.z == InCell1.z && isSpeed(1.0f, 2.0f, 3.0f),
          "a script moves the car");

    // Four variables, two of them for a mouse it never looks at. The upward
    // speed becomes a tenth of the distance the game shows.
    const std::vector<std::uint8_t> distance{
            0x11, 1, 21, 0x11, 1, 22, 0x11, 1, 13, 0x11, 1, 59,
            0x14, 4, 4, 0, 2, 0, 10, 0x14, 1, 4, 0, 3, 4, 0, 2,
            0x12, 57, 4, 0, 2};
    Check(CheckClipScript(distance) == ClipScriptSupport::DependsOnPlayer,
          "a script that shows a distance is a guess");
    RaceClipProgress driven;
    driven.distance = 3600000.0f;
    Check(run(distance, 100.9f, driven).distance == 3601000.0f,
          "the distance is counted: 100 km/h for 10 ms");
    Check(isSpeed(1.0f, 100.0f, 3.0f),
          "a script sets the speed from the distance");

    // int a = 7; a /= 2; if (a > 3) setSpeedX(5); setSpeedZ(a + 0.5f)
    const std::vector<std::uint8_t> branch{
            0x10, 0, 0, 7, 0x14, 4, 4, 0, 0, 0, 2,
            0x13, 2, 4, 0, 0, 0, 3, 0x12, 56, 0, 5, 0x15, 0,
            0x10, 1, 2, 0x3f, 0, 0, 0, 0x14, 1, 4, 0, 1, 4, 0, 0,
            0x12, 58, 4, 0, 1};
    Check(CheckClipScript(branch) == ClipScriptSupport::Simulated,
          "a script with a condition is simulated");
    run(branch, 100.0f);
    Check(isSpeed(1.0f, 2.0f, 3.5f),
          "integers divide as integers, and a block is left out");

    // if (getSpeedY() == 2) { round(-1.5f) ...; runs the effects of clip 1 }
    const std::vector<std::uint8_t> calls{
            0x18, 0, 1, 60, 0, 0, 2, 0x11, 0, 45, 2, 0xbf, 0xc0, 0, 0,
            0x12, 57, 4, 0, 0, 0x12, 11, 0, 1, 0x15, 1};
    Check(CheckClipScript(calls) == ClipScriptSupport::Simulated,
          "a script with calls in a condition is simulated");
    run(calls, 100.0f);
    Check(isSpeed(11.0f, -1.0f, 3.0f),
          "calls, rounding and the effects of another clip");

    // Not simulated: a function of a block, a text, a variable that is not
    // there, a script that ends in the middle.
    for (const std::vector<std::uint8_t> &script :
         {std::vector<std::uint8_t>{0x12, 104, 0, 1},
          std::vector<std::uint8_t>{0x10, 2, 3, 0, 1, 65},
          std::vector<std::uint8_t>{0x12, 57, 4, 0, 0},
          std::vector<std::uint8_t>{0x12, 68, 1, 0, 0},
          std::vector<std::uint8_t>{}}) {
        Check(CheckClipScript(script) == ClipScriptSupport::NotSimulated,
          "a script that asks for something else is not simulated");
    }
}

void Magnets() {
    const auto after = [](std::vector<Effect> effects, EMapWorld world) {
        TMUnlimiterClips clips;
        std::vector<TMUnlimiterClipEffect> changes;
        for (const Effect effect : effects) changes.push_back({effect, 0.0f, {}});
        Add(clips, {1u, 1u, 1u}, changes);
        const RaceClipPlan plan = Plan(clips, ETMUnlimiterVersion::V13, world);
        return plan.setups[plan.Active() ? plan.nextSetup[0] : 0u];
    };
    constexpr EMapWorld World13 = EMapWorld::TMUnlimiter13;
    constexpr EMapWorld World20 = EMapWorld::TMUnlimiter;
    const RaceCarSetup on =
            after({Effect::InvertGravity, Effect::MagnetsOn}, World13);
    Check(on.magnets && !on.strongMagnets && on.gravity.y == -10.0f,
          "magnets start with the usual gravity");
    Check(after({Effect::MagnetsFollowSpeed}, World13).strongMagnets &&
                  !after({Effect::MagnetsFollowSpeed,
                          Effect::MagnetsFollowSpeed}, World13).strongMagnets,
          "their strength is a switch");
    Check(!after({Effect::MagnetsFollowSpeed, Effect::MagnetsOn}, World13)
                           .strongMagnets &&
                  after({Effect::MagnetsFollowSpeed, Effect::MagnetsOn},
                        World20).strongMagnets,
          "2.0 keeps it for the next time, 1.3 does not");
    Check(!after({Effect::MagnetsOn, Effect::MagnetsOff}, World13).magnets &&
                  after({Effect::MagnetsOn, Effect::ResetEverything}, World13)
                          .magnets,
          "only turning them off ends them");

    GmMat3 car;
    car.SetIdentity();
    car.basisY = {0.6f, 0.8f, 0.0f};
    const GmVec3 pull = race_clips::MagnetGravity(car, false, 50.0f, 100.0f,
                                                  true);
    const GmVec3 strong = race_clips::MagnetGravity(car, true, 50.0f, 100.0f,
                                                    true);
    Check(pull.x == 0.6f * -10.0f && pull.y == -8.0f &&
                  std::fabs(strong.y + 8.0f * 11.685f) < 0.0001f,
          "they pull towards the car's floor, stronger with its speed");
}

// Where the game with version 1.3.0.1 drew a car between two ticks.
void DrawnCars() {
    struct Drawn {
        std::uint32_t from[9];  // by rows
        std::uint32_t to[9];
        std::uint32_t delayMs;
        std::uint32_t up[3];
    };
    constexpr Drawn Cars[] = {
            {{0xbc9232c5u, 0x3e17de4eu, 0xbf7d20b2u, 0x3a5f0880u, 0x3f7d2b23u,
              0x3e17e08du, 0x3f7ff58cu, 0x3aecac00u, 0xbc919d60u},
             {0xbc92abf5u, 0x3e2825cdu, 0xbf7c7bc2u, 0x39bd4c00u, 0x3f7c8630u,
              0x3e282b08u, 0x3f7ff57cu, 0x3b295ce0u, 0xbc912a80u},
             4u, {0x3e1e6293u, 0x3f7ceb2du, 0x3b0ac0a0u}},
            {{0x3b3891c0u, 0x3f4f7822u, 0xbf15f927u, 0xbbcd7cc0u, 0x3f15f97du,
              0x3f4f76a0u, 0x3f7ffe73u, 0x3ab66100u, 0x3bdc9880u},
             {0x3bd5bba0u, 0x3f50d72fu, 0xbf140cd2u, 0xbc2c6b80u, 0x3f140f33u,
              0x3f50d2c2u, 0x3f7ffafau, 0x3a48aa00u, 0x3c4a7700u},
             1u, {0x3f4f9b74u, 0x3f15c898u, 0x3aae7a00u}},
            {{0x3d3a8e88u, 0x3f6036b6u, 0xbef5fe78u, 0xbd9724ecu, 0x3ef7164du,
              0x3f5f6b43u, 0x3f7f0916u, 0xbb8c9e00u, 0x3db16490u},
             {0x3d3e7060u, 0x3f615d7au, 0xbef1b38au, 0xbd9ec728u, 0x3ef2dc82u,
              0x3f607df6u, 0x3f7ef3a9u, 0xbb88b940u, 0x3db8f198u},
             9u, {0x3f614038u, 0x3ef348f2u, 0xbb890fc0u}},
            {{0x3d4804c8u, 0x3f6df7f3u, 0xbebb1721u, 0xbde25948u, 0x3ebcbd01u,
              0x3f6c489au, 0x3f7e1fd8u, 0xbb998c80u, 0x3df745a0u},
             {0x3d43e250u, 0x3f6ecbcfu, 0xbeb6e4d7u, 0xbde63c38u, 0x3eb88374u,
              0x3f6d0ed4u, 0x3f7e151au, 0xbb873b40u, 0x3dfa0f08u},
             7u, {0x3f6e8c82u, 0x3eb9c8a6u, 0xbb8cadc0u}},
    };
    const auto number = [](std::uint32_t bits) {
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    };
    const auto matrix = [&](const std::uint32_t (&rows)[9]) {
        GmMat3 result;
        result.basisX = {number(rows[0]), number(rows[3]), number(rows[6])};
        result.basisY = {number(rows[1]), number(rows[4]), number(rows[7])};
        result.basisZ = {number(rows[2]), number(rows[5]), number(rows[8])};
        return result;
    };
    for (const Drawn &car : Cars) {
        GmMat3 drawn;
        drawn.SetBlend(matrix(car.from), matrix(car.to),
                       static_cast<float>(car.delayMs) / 10.0f);
        Check(drawn.basisY.x == number(car.up[0]) &&
                      drawn.basisY.y == number(car.up[1]) &&
                      drawn.basisY.z == number(car.up[2]),
              "a car between two ticks is turned as the game draws it");
    }
}

void Sizes() {
    const auto scale = [](float value, ETMUnlimiterVersion version) {
        TMUnlimiterClips clips;
        Add(clips, {1u, 1u, 1u}, {{Effect::SetCarScale, value, {}}});
        const RaceClipPlan plan = Plan(clips, version);
        RaceClipProgress car;
        Advance(plan, InCell1, 0.0f, 0u, car);
        Check(plan.changesScale == (plan.setups[car.setup].scale != 1.0f),
              "a plan tells whether it changes the car's size");
        return plan.setups[car.setup].scale;
    };
    Check(scale(0.75f, ETMUnlimiterVersion::V13) == 0.75f &&
                  scale(0.1f, ETMUnlimiterVersion::V13) == 0.5f &&
                  scale(9.0f, ETMUnlimiterVersion::V13) == 2.0f,
          "1.3 makes a car half to twice as large");
    Check(scale(0.75f, ETMUnlimiterVersion::V12) == 1.0f,
          "older versions do not change its size");
}

using Operation = ETMUnlimiterParameterOperation;

constexpr std::uint16_t YellowBoost = 5u;
constexpr std::uint16_t ScaleOfCar = 23u;
constexpr std::uint16_t AddSpeedY = 27u;
constexpr std::uint16_t ResetYellowBoost = 35u;
constexpr std::uint16_t GravityY = 64u;
constexpr std::uint16_t ResetCar = 463u;
constexpr std::uint16_t RunSet = 56u;
constexpr std::uint16_t Mass = 206u;
constexpr std::uint16_t ResetMass = 400u;

// A trigger block at cell 1 with one group.
TMUnlimiterClips Trigger(std::vector<TMUnlimiterParameterSet> sets,
                         TMUnlimiterTriggerGroup group) {
    TMUnlimiterClips triggers;
    triggers.parameterSets = std::move(sets);
    triggers.triggerGroups.push_back(group);
    TMUnlimiterTriggerBlock block;
    for (std::uint32_t &axis : block.coordinate) axis = 1u;
    block.groups = {0u};
    triggers.triggerBlocks.push_back(block);
    return triggers;
}

void Triggers() {
    TMUnlimiterTriggerGroup group;
    group.enter = 0u;
    group.leave = 1u;
    TMUnlimiterClips triggers = Trigger(
            {{"in", {{YellowBoost, Operation::Multiply, 100.0f, 0u, {}},
                     {AddSpeedY, Operation::None, 40.0f, 0u, {}}}},
             {"out", {{ResetYellowBoost, Operation::None, 0.0f, 0u, {}}}}},
            group);
    RaceClipPlan plan = Plan(triggers, ETMUnlimiterVersion::V20);
    RaceClipProgress car;
    Check(!Advance(plan, Nowhere, 0.0f, 0u, car), "outside the block");
    Check(Advance(plan, InCell1, 0.0f, 10u, car) && speedOfCar.y == 42.0f &&
                  plan.setups[car.setup].tuning.turbo.impulseScaleA == 500.0f,
          "entering multiplies the original boost and pushes the car once");
    Check(!Advance(plan, InCell1, 0.0f, 20u, car) && speedOfCar.y == 2.0f,
          "staying inside does nothing more");
    Check(Advance(plan, InCell2, 0.0f, 30u, car) && car.setup == 0u,
          "leaving resets the boost");
    Check(updateOfCar.body == RaceCarUpdate::NoBody, "a boost leaves the car's body alone");

    triggers.triggerBlocks[0].change.version = ETMUnlimiterVersion::V20;
    triggers.triggerBlocks[0].change.offset = {0.0f, 100.0f, 0.0f};
    plan = Plan(triggers, ETMUnlimiterVersion::V20);
    car = {};
    Check(!Advance(plan, InCell1, 0.0f, 0u, car) &&
                  Advance(plan, {33.0f, 109.0f, 33.0f}, 0.0f, 0u, car),
          "a moved block acts where it is");

    plan = Plan(triggers, ETMUnlimiterVersion::V20);
    plan.startDelays = {2u, 0u};
    car = {};
    const GmVec3 in{33.0f, 109.0f, 33.0f};
    Check(!Advance(plan, in, 0.0f, 0u, car) &&
                  !Advance(plan, in, 0.0f, 10u, car) &&
                  Advance(plan, in, 0.0f, 20u, car),
          "a trigger waits for the next frame too");

    triggers.triggerGroups[0].condition = Condition::SpeedAbove;
    triggers.triggerGroups[0].value = 100.0f;
    plan = Plan(triggers, ETMUnlimiterVersion::V20);
    car = {};
    Check(!Advance(plan, in, 99.0f, 0u, car) &&
                  Advance(plan, in, 101.0f, 10u, car) &&
                  !Advance(plan, in, 99.0f, 20u, car) && car.setup != 0u,
          "nothing runs on leaving while the condition does not hold");
}

// Triggers for which every frame is followed by itself (RaceClipPlan::scripts).
void TriggersInEveryFrame() {
    TMUnlimiterTriggerGroup group;
    group.enter = 0u;
    TMUnlimiterClips triggers =
            Trigger({{"in", {{AddSpeedY, Operation::None, 40.0f, 0u, {}}}}},
                    group);
    Check(!RaceClipsNeedEveryFrame(triggers) &&
                  Plan(triggers, ETMUnlimiterVersion::V20).scripts == nullptr,
          "ordinary triggers do not need every frame");

    triggers.triggers.push_back({{{2u, 1u, 1u}}, Condition::None, 0.0f});
    triggers.triggerGroups[0].condition = Condition::NotYetStarted;
    RaceClipPlan plan = Plan(triggers, ETMUnlimiterVersion::V20);
    Check(RaceClipsAreSimulated(triggers, ETMUnlimiterVersion::V20) &&
                  RaceClipsNeedEveryFrame(triggers) && plan.scripts != nullptr,
          "a trigger that asks for a started clip does");
    Check(plan.clips.size() == 1u && plan.ClipAt(InCell2) == 0 &&
                  plan.clips[0].startedBit != NoRaceClipBit &&
                  plan.groups[0].condition.startedBit ==
                          plan.clips[0].startedBit,
          "and has the bit of the clip it asks for");

    triggers.triggerGroups[0].value = 7.0f;
    plan = Plan(triggers, ETMUnlimiterVersion::V20);
    Check(plan.groups[0].condition.startedBit == NoRaceClipBit,
          "a clip that the race does not have has no bit");
}

void ParameterSets() {
    TMUnlimiterTriggerGroup group;
    group.enter = 0u;
    TMUnlimiterClips triggers = Trigger(
            {{"first", {{RunSet, Operation::None, 0.0f, 0u, "second"}}},
             {"second", {{Mass, Operation::Set, 0.5f, 0u, {}}}}},
            group);
    RaceClipProgress car;
    const RaceClipPlan plan = Plan(triggers, ETMUnlimiterVersion::V20);
    Advance(plan, InCell1, 0.0f, 0u, car);
    Check(plan.setups[car.setup].tuning.bodyAirResponse.solidPhysicalMass ==
                  0.5f,
          "a set runs another one by its name");
    Check(updateOfCar.body == car.setup, "another mass changes the car's body");
    Check(RaceClipsAreSimulated(triggers, ETMUnlimiterVersion::V20),
          "the car's numbers are followed");

    RaceCarSetup changed = AnyRaceCar();
    changed.tuning.bodyAirResponse.solidPhysicalMass = 7.0f;
    RaceCarSideEffects effects;
    std::vector<std::uint32_t> carChanges;
    std::optional<RaceCarSetup> body;
    Check(ApplyParameter({ResetMass, Operation::None, 0.0f, 0u, {}, {}, {}},
                         {{{}, AnyRaceCar(), nullptr}}, changed, effects,
                         carChanges, body) &&
                  carChanges.empty() && body.has_value() &&
                  SameRaceCar(changed, AnyRaceCar()),
          "every reset finds its parameter");
    constexpr std::uint16_t SpeedClamp = 2u;
    Check(ApplyParameter({SpeedClamp, Operation::Set, 80.0f, 0u, {}, {}, {}},
                         {{{}, AnyRaceCar(), nullptr}}, changed, effects,
                         carChanges, body) &&
                  changed.linearSpeedCap == 0x1.638e3ap+4f,
          "80 km/h as the mod's own division gives it");

    constexpr std::uint16_t MaterialOfTyres = 243u;
    const auto followsTyres = [&](std::uint32_t material) {
        triggers.parameterSets[1].changes[0] = {MaterialOfTyres, Operation::Set,
                                                0.0f, material, {}};
        return RaceClipsAreSimulated(triggers, ETMUnlimiterVersion::V20);
    };
    Check(followsTyres(EPlugSurfaceMaterialId_Rubber) &&
                  followsTyres(EPlugSurfaceMaterialId_Ice),
          "tyres of ice touch the road like those of rubber");
    Check(!followsTyres(EPlugSurfaceMaterialId_Concrete) && !followsTyres(800u),
          "other tyres are not followed");

    triggers.parameterSets[1].changes[0] = {ScaleOfCar, Operation::Set, 0.5f,
                                            0u, {}};
    Check(RaceClipsAreSimulated(triggers, ETMUnlimiterVersion::V20),
          "a car of another size is followed");
    triggers.parameterSets[1].changes[0] = {AddSpeedY, Operation::None, 1.0f,
                                            0u, {}};
    triggers.triggerGroups[0] = {};
    triggers.triggerGroups[0].inside = 0u;
    Check(RaceClipsAreSimulated(triggers, ETMUnlimiterVersion::V20),
          "a push in every drawn frame is followed");
}

// Triggers that put another car in place of the race's own.
void CarChanges() {
    TMUnlimiterTriggerGroup group;
    group.enter = 0u;
    group.leave = 1u;
    TMUnlimiterClips triggers = Trigger(
            {{"snow",
              {{Mass, Operation::Multiply, 3.0f, 0u, {}},
               {GravityY, Operation::Set, -5.0f, 0u, {}},
               {ChangeCarParameter, Operation::None, 0.0f, 0u, "SnowCar"},
               {ChangeCarParameter, Operation::None, 0.0f, 0u, "NoCar"},
               {Mass, Operation::Multiply, 2.0f, 0u, {}}}},
             {"back", {{ResetCar, Operation::None, 0.0f, 0u, {}}}}},
            group);
    Check(CarsOfRaceClips(triggers).empty(),
          "a car that the map does not list is not used");
    triggers.cars = {"BayCar", "SnowCar"};
    Check(CarsOfRaceClips(triggers) == std::vector<std::string>{"SnowCar"} &&
                  RaceClipsAreSimulated(triggers, ETMUnlimiterVersion::V20),
          "the cars a map can ask for");

    VehicleSimulationDefinition snow = Car();
    snow.tuning.bodyAirResponse.solidPhysicalMass = 4.0f;
    snow.initialParameters.linearSpeedCap = 100.0f;
    const auto build = [&] {
        return BuildRaceClipPlan(triggers, ETMUnlimiterVersion::V20,
                                 EMapWorld::Game, {32.0f, 8.0f, 32.0f}, Car(),
                                 "StadiumCar", {{"SnowCar", snow}});
    };
    RaceClipPlan plan = build();
    RaceClipProgress car;
    Advance(plan, InCell1, 0.0f, 0u, car);
    const RaceCarSetup &changed = plan.setups[car.setup];
    Check(updateOfCar.carChangeCount == 1u && updateOfCar.carChanges[0] == 1u &&
                  updateOfCar.setup &&
                  updateOfCar.body != RaceCarUpdate::NoBody && changed.car == 1u,
          "the other car takes the place of the first");
    Check(changed.tuning.bodyAirResponse.solidPhysicalMass == 8.0f &&
                  changed.linearSpeedCap == 100.0f,
          "it comes as it is made, and later changes start from there");
    Check(changed.gravity.y == -5.0f, "the map's gravity stays");
    Advance(plan, Nowhere, 0.0f, 0u, car);
    Check(updateOfCar.carChangeCount == 1u && updateOfCar.carChanges[0] == 0u &&
                  plan.setups[car.setup].car == 0u &&
                  plan.setups[car.setup].gravity.y == -5.0f,
          "resetting the car brings the first one back");

    triggers.parameterSets[0].changes = {
            {ResetCar, Operation::None, 0.0f, 0u, {}},
            {ChangeCarParameter, Operation::None, 0.0f, 0u, "SnowCar"}};
    triggers.triggerGroups[0].leave = 0u;
    plan = build();
    car = {};
    Advance(plan, InCell1, 0.0f, 0u, car);
    Advance(plan, Nowhere, 0.0f, 0u, car);
    Check(updateOfCar.carChangeCount == 2u && updateOfCar.carChanges[0] == 0u &&
                  updateOfCar.carChanges[1] == 1u && !updateOfCar.setup,
          "there and back in one frame are two changes");
}

void OtherTunings() {
    constexpr std::uint16_t TuningByNumber = 457u;
    constexpr std::uint16_t TuningByName = 458u;
    constexpr std::uint16_t ResetTuning = 461u;
    TMUnlimiterTriggerGroup group;
    group.enter = 0u;
    group.leave = 1u;
    TMUnlimiterClips triggers = Trigger(
            {{"old",
              {{Mass, Operation::Set, 9.0f, 0u, {}},
               {TuningByName, Operation::None, 0.0f, 0u, "2003"},
               {TuningByName, Operation::None, 0.0f, 0u, "none"},
               {TuningByNumber, Operation::None, 0.0f, 7u, {}},
               {Mass, Operation::Multiply, 2.0f, 0u, {}}}},
             {"back", {{ResetTuning, Operation::None, 0.0f, 0u, {}}}}},
            group);
    VehicleSimulationDefinition vehicle = Car();
    const auto tunings = std::make_shared<VehicleTuningSet>();
    tunings->tunings = {{"2003", vehicle.tuning}, {"2006", vehicle.tuning}};
    tunings->tunings[0].tuning.bodyAirResponse.solidPhysicalMass = 5.0f;
    tunings->active = 1u;
    vehicle.tunings = tunings;
    const auto mass = [&](const RaceClipPlan &plan, const auto &progress) {
        return plan.setups[progress.setup]
                .tuning.bodyAirResponse.solidPhysicalMass;
    };
    const auto build = [&] {
        return BuildRaceClipPlan(triggers, ETMUnlimiterVersion::V20,
                                 EMapWorld::Game, {32.0f, 8.0f, 32.0f},
                                 vehicle);
    };
    Check(RaceClipsChangeTuning(triggers) &&
                  !RaceClipsChangeTuning(Trigger({}, {})) &&
                  RaceClipsAreSimulated(triggers, ETMUnlimiterVersion::V20),
          "a map can ask for another tuning");
    RaceClipPlan plan = build();
    RaceClipProgress car;
    Advance(plan, InCell1, 0.0f, 0u, car);
    Check(mass(plan, car) == 10.0f && updateOfCar.body == car.setup,
          "the tuning of that name; factors start from its own values");
    Check(!updateOfCar.bodyAsOnGround,
          "a change after the tuning looks whether the car is in the air");
    car = {};
    plan.bodyAsOnGround = true;
    Advance(plan, InCell1, 0.0f, 0u, car);
    Check(updateOfCar.bodyAsOnGround, "but not in the first versions 2.0");
    plan.bodyAsOnGround = false;
    Advance(plan, Nowhere, 0.0f, 0u, car);
    Check(car.setup == 0u && updateOfCar.body == 0u,
          "resetting the tuning brings the usual one back");

    triggers.parameterSets[0].changes = {
            {TuningByNumber, Operation::None, 0.0f, 1u, {}}};
    plan = build();
    Check(plan.setups.size() == 1u, "the tuning in use by its number");
    car = {};
    Advance(plan, InCell1, 0.0f, 0u, car);
    Check(updateOfCar.body == 0u && updateOfCar.bodyAsOnGround,
          "a tuning alone gives the car its weight on the ground");
}

void CurvesAndFreeWheeling() {
    constexpr std::uint16_t SideFriction = 16u;
    constexpr std::uint16_t Disable = 464u;
    constexpr std::uint16_t Enable = 465u;
    TMUnlimiterParameterChange curve;
    curve.parameter = SideFriction;
    curve.operation = Operation::Set;
    curve.curve.keys = {{0.0f, 80.0f}, {100.0f, 40.0f}};
    TMUnlimiterTriggerGroup group;
    group.enter = 0u;
    group.leave = 1u;
    TMUnlimiterClips triggers = Trigger(
            {{"on", {curve, {Enable, Operation::None, 0.0f, 0u, {}}}},
             {"off", {{Disable, Operation::None, 0.0f, 0u, {}}}}},
            group);
    Check(RaceClipsAreSimulated(triggers, ETMUnlimiterVersion::V20),
          "whole curves and free wheeling are followed");
    const RaceClipPlan plan = Plan(triggers, ETMUnlimiterVersion::V20);
    RaceClipProgress car;
    Advance(plan, InCell1, 0.0f, 0u, car);
    const auto &set = plan.setups[car.setup].tuning.curves.maxSideFrictionFromSpeed;
    Check(set && set->keys.size() == 2u && set->keys[1].value == 40.0f,
          "a whole curve takes the place of the car's");
    Check(updateOfCar.freeWheeling == ERaceCarFreeWheeling::Starts,
          "the engine stops driving the car");
    Advance(plan, Nowhere, 0.0f, 0u, car);
    Check(updateOfCar.freeWheeling == ERaceCarFreeWheeling::Ends,
          "the engine drives it again");
}

}  // namespace

// Maps whose clips or triggers do something else never share a number.
void Fingerprints() {
    TMUnlimiterClips clips;
    Check(RaceClipsFingerprint(clips) != 0u, "a number without clips");
    Add(clips, {1u, 2u, 3u}, {{Effect::SetGravity, 2.0f, {}}});
    const std::uint64_t first = RaceClipsFingerprint(clips);
    TMUnlimiterClips same = clips;
    Check(RaceClipsFingerprint(same) == first, "the same clips");
    TMUnlimiterClips other = clips;
    other.clips[0].effects[0].value = 3.0f;
    Check(RaceClipsFingerprint(other) != first, "another value");
    other = clips;
    other.triggers[0].cells[0].x = 4u;
    Check(RaceClipsFingerprint(other) != first, "another cell");
    other = clips;
    other.triggers[0].condition = Condition::SpeedAbove;
    Check(RaceClipsFingerprint(other) != first, "another condition");
    other = clips;
    other.triggerBlocks.push_back({});
    Check(RaceClipsFingerprint(other) != first, "one more trigger block");
}

// A race clip whose action is in the chunk that 1.3 puts into the clip.
void ActionsInsideAClip(std::uint32_t chunk) {
    std::vector<std::uint8_t> body;
    const auto put = [&](std::initializer_list<std::uint32_t> words) {
        for (const std::uint32_t word : words) {
            for (int shift = 0; shift < 32; shift += 8) {
                body.push_back(static_cast<std::uint8_t>(word >> shift));
            }
        }
    };
    constexpr std::uint32_t None = 0xffffffffu;
    constexpr std::uint32_t End = 0xfacade01u;
    // One clip, its first chunk, then the scrambled "yellow boost 9000".
    put({0x0307a000u, 0x0307a003u, 10u, 1u});
    put({0x03079000u, 0x03079004u, None, chunk, 0x534b4950u, 10u});
    for (const int byte :
         {0x7a, 0x10, 0xf2, 0xdd, 0xe0, 0x32, 0x51, 0x19, 0x10, 0x41}) {
        body.push_back(static_cast<std::uint8_t>(byte));
    }
    put({End});
    // One trigger in one cell, and behind it no clips for the race's end.
    put({1u, None, 0u, None, 0u, 0u, 0u, 1u, 3u, 4u, 5u, End, None});

    TMUnlimiterMapData map;
    Check(ReadRaceClips(body.data(), body.size(), 0u, &map),
          "clips with their actions inside");
    Check(map.clips.clips.size() == 1u &&
                  map.clips.clips[0].effects.size() == 1u &&
                  map.clips.clips[0].effects[0].effect ==
                          Effect::SetYellowBoost &&
                  map.clips.clips[0].effects[0].value == 9000.0f,
          "the action inside a clip");
}

int main() {
    ActionsInsideAClip(0x3f00300fu);
    ActionsInsideAClip(0x3f003000u);  // as the first 1.3 wrote it
    Fingerprints();
    Cells();
    Starts();
    ClipsThatStartClips();
    Conditions();
    Frames();
    Versions();
    Version1302();
    Multiplied();
    Followed();
    ClipScripts();
    Magnets();
    DrawnCars();
    Sizes();
    Triggers();
    TriggersInEveryFrame();
    ParameterSets();
    CarChanges();
    OtherTunings();
    CurvesAndFreeWheeling();
    if (failures == 0) std::cout << "race clip plan: ok\n";
    return failures == 0 ? 0 : 1;
}
