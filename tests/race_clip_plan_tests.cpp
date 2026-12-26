// What a TMUnlimiter map's MediaTracker clips do to a car: which clip starts
// where and when, and the cars its effects lead to.
#include "engine/game/race_clip_plan.h"

#include <iostream>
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
                 std::move(effects)});
    }
    clips.triggers.push_back({{cell}, condition, value});
}

RaceClipPlan Plan(const TMUnlimiterClips &clips,
                  ETMUnlimiterVersion version = ETMUnlimiterVersion::V12) {
    return BuildRaceClipPlan(clips, version, {32.0f, 8.0f, 32.0f}, Car());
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
    Check(!plan.Advance(Nowhere, 0.0f, 0u, car) &&
                  car == RaceClipProgress{},
          "nothing starts outside the cells");
    Check(plan.Advance(InCell1, 0.0f, 10u, car) && car.lastClip == 0,
          "a clip starts in its cell");
    const auto &body = plan.setups[car.setup].tuning.bodyAirResponse;
    Check(body.airborneSolidFeedback1 == -2.0f &&
                  body.groundedSolidFeedback1 == -1.0f,
          "air gravity: the ground's keeps its size and takes the sign");
    Check(!plan.Advance(InCell1, 0.0f, 20u, car),
          "the last clip does not start again");
    Check(plan.Advance(InCell2, 0.0f, 30u, car) && car.setup == 0u,
          "a reset gives the original car back");
    Check(plan.Advance(InCell1, 0.0f, 40u, car),
          "a clip starts again after another one");
}

void Conditions() {
    const auto starts = [](Condition condition, float value, float speed,
                           std::uint32_t timeMs) {
        TMUnlimiterClips clips;
        Add(clips, {1u, 1u, 1u}, {{Effect::SetGravity, 2.0f, {}}}, condition,
            value);
        RaceClipProgress car;
        return Plan(clips).Advance(InCell1, speed, timeMs, car);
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
    Check(!plan.Advance(InCell2, 0.0f, 0u, car), "the other has not started");
    plan.Advance(InCell1, 0.0f, 0u, car);
    Check(plan.Advance(InCell2, 0.0f, 0u, car), "the other has started");
}

void Frames() {
    TMUnlimiterClips clips;
    Add(clips, {1u, 1u, 1u}, {{Effect::SetGravity, 2.0f, {}}});
    Add(clips, {2u, 1u, 1u}, {{Effect::SetGravity, 3.0f, {}}});
    RaceClipPlan plan = Plan(clips);
    plan.startDelays = {2u, 3u, 0u};
    RaceClipProgress car;
    Check(!plan.Advance(InCell1, 0.0f, 0u, car) &&
                  !plan.Advance(InCell1, 0.0f, 10u, car) &&
                  plan.Advance(InCell1, 0.0f, 20u, car),
          "a clip starts with the frame, two ticks later");
    Check(!plan.Advance(InCell2, 0.0f, 30u, car) &&
                  !plan.Advance(Nowhere, 0.0f, 40u, car) &&
                  car.lastClip == 0 && car.crossing == 2u,
          "a cell left before the next frame starts nothing");
    Check(plan.Advance(InCell2, 0.0f, 50u, car), "the next one has its own");
    Check(plan.Advance(InCell1, 0.0f, 60u, car) &&
                  plan.Advance(InCell2, 0.0f, 70u, car) && car.crossing == 3u,
          "later clips start at once");
}

void Versions() {
    TMUnlimiterClips clips;
    Add(clips, {1u, 1u, 1u}, {{Effect::SetRedBoost, 40.0f, {}}});
    RaceClipProgress car;
    RaceClipPlan plan = Plan(clips, ETMUnlimiterVersion::V12);
    plan.Advance(InCell1, 0.0f, 0u, car);
    Check(plan.setups[car.setup].tuning.turbo.impulseScaleB == 40.0f,
          "1.2 sets the red boost");
    car = {};
    plan = Plan(clips, ETMUnlimiterVersion::V13);
    plan.Advance(InCell1, 0.0f, 0u, car);
    Check(plan.setups[car.setup].tuning.turbo.impulseScaleB == 20.0f &&
                  plan.setups[car.setup].tuning.turbo.durationA == 0x42200000u,
          "1.3 writes it over the yellow boost's duration");
}

void Followed() {
    TMUnlimiterClips clips;
    Add(clips, {1u, 1u, 1u}, {{Effect::InvertGravity, 0.0f, {}}});
    Check(RaceClipsAreSimulated(clips, ETMUnlimiterVersion::V13),
          "gravity is followed");
    Add(clips, {2u, 1u, 1u}, {{Effect::MagnetsOn, 0.0f, {}}});
    Check(!RaceClipsAreSimulated(clips, ETMUnlimiterVersion::V13),
          "magnets are named");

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

}  // namespace

int main() {
    Cells();
    Starts();
    Conditions();
    Frames();
    Versions();
    Followed();
    if (failures == 0) std::cout << "race clip plan: ok\n";
    return failures == 0 ? 0 : 1;
}
