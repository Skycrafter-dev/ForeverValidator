// Where a TMUnlimiter 2.0 block is while it goes through its keys.
#include "engine/scene/tmunlimiter_motion.h"

#include <iostream>

namespace {

using Wave = TMUnlimiterMotion::Wave;

int failures = 0;

void Check(bool holds, const char *what) {
    if (holds) return;
    std::cerr << "FAILED: " << what << '\n';
    ++failures;
}

// 100 m along z after a second.
TMUnlimiterMotion Slide(Wave wave) {
    TMUnlimiterMotion motion;
    motion.wave = wave;
    motion.keys = {{0u, {}, {}}, {1000u, {0.0f, 0.0f, 100.0f}, {}}};
    return motion;
}

GmIso4 Placed() {
    GmIso4 location;
    location.SetIdentity();
    location.translation = {320.0f, 64.0f, 480.0f};
    return location;
}

float SlidAt(Wave wave, std::uint32_t clockMs) {
    const GmIso4 location =
            TMUnlimiterMovedLocation(Slide(wave), Placed(), clockMs);
    return location.translation.z - Placed().translation.z;
}

void Waves() {
    Check(SlidAt(Wave::SawUp, 0u) == 0.0f, "saw up begins at the first key");
    Check(SlidAt(Wave::SawUp, 250u) == 25.0f, "saw up after a quarter");
    Check(SlidAt(Wave::SawUp, 1250u) == 25.0f, "it repeats");
    Check(SlidAt(Wave::SawDown, 250u) == 75.0f, "saw down after a quarter");
    Check(SlidAt(Wave::Square, 499u) == 0.0f, "square, first half");
    Check(SlidAt(Wave::Square, 500u) == 100.0f, "square, second half");
    Check(SlidAt(Wave::Triangle, 250u) == 50.0f, "triangle there");
    Check(SlidAt(Wave::Triangle, 750u) == 50.0f, "triangle back");
    Check(SlidAt(Wave::Sine, 0u) == 50.0f, "sine begins in the middle");
    Check(SlidAt(Wave::Sine, 250u) == 100.0f, "sine after a quarter");
}

void Keys() {
    TMUnlimiterMotion motion = Slide(Wave::SawUp);
    // The way to a first key that is not at 0 starts where the block is.
    motion.keys.front() = {500u, {0.0f, 8.0f, 0.0f}, {}};
    GmIso4 location = TMUnlimiterMovedLocation(motion, Placed(), 250u);
    Check(location.translation.y == 68.0f && location.translation.z == 480.0f,
          "on the way to the first key");
    location = TMUnlimiterMovedLocation(motion, Placed(), 750u);
    Check(location.translation.y == 68.0f && location.translation.z == 530.0f,
          "between two keys");

    motion.keys = {{0u, {0.0f, 0.0f, 100.0f}, {}}};
    location = TMUnlimiterMovedLocation(motion, Placed(), 10u);
    Check(location.translation.z == 480.0f, "one key at 0 moves nothing");
    motion.keys.clear();
    location = TMUnlimiterMovedLocation(motion, Placed(), 10u);
    Check(location.translation.z == 480.0f, "no keys move nothing");
}

// A block turns around its own corner and moves along its own axes.
void Turns() {
    TMUnlimiterMotion motion = Slide(Wave::Square);
    motion.keys.back() = {1000u, {0.0f, 0.0f, 10.0f}, {0.0f, 90.0f, 0.0f}};
    GmIso4 placed = Placed();
    placed.RotateY(1.57079637f);
    const GmIso4 location = TMUnlimiterMovedLocation(motion, placed, 500u);
    GmIso4 step;
    step.SetIdentity();
    step.SetTranslation({0.0f, 0.0f, 10.0f});
    GmIso4 expected = placed;
    expected.LeftMult(step);
    Check(location.translation.x == expected.translation.x &&
                  location.translation.y == expected.translation.y &&
                  location.translation.z == expected.translation.z,
          "along the block's own axes");
    Check(location.rotation.basisZ.z < -0.99999f,
          "turned on top of the placed turn");
}

}  // namespace

int main() {
    Waves();
    Keys();
    Turns();
    if (failures == 0) std::cout << "tmunlimiter motion: ok\n";
    return failures == 0 ? 0 : 1;
}
