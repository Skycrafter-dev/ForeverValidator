#ifndef TMNF_MAP_WORLD_H
#define TMNF_MAP_WORLD_H

#include "engine/game/tmunlimiter_map.h"

#include <cstdint>

// Which program builds the world from a map's blocks. TMUnlimiter is a mod
// that changes the running game: the same map file becomes another world with
// it, and a recording made with it only repeats in that world.
enum class EMapWorld : std::uint8_t {
    Game,
    TMUnlimiter,
    // Its version 1.3.0.2 rounds the angle of a turned block once, all others
    // twice: some turned blocks stand differently in the last digits. And a
    // clip that turns the gravity in the air around leaves the ground's alone.
    TMUnlimiter1302,
    // Version 1.3 (as 1.3.0.2 does too) creates the blocks of a map from the
    // last to the first. The order decides which one a wheel stands on where
    // two blocks have a surface in the same place, such as a boost on a road.
    TMUnlimiter13,
    // Version 2.0 running a map of an older one: it builds the world as that
    // version, but gives a respawning car its own parameters back before the
    // game resets it, the others after that. Its magnets keep the strength that
    // a clip gave them, and it makes the surfaces of scaled blocks itself.
    TMUnlimiter20,
    // The game's own rules, but in the size that the map says, which the game
    // ignores: a version of the mod that changes no more than that.
    GameInMapSize,
};

constexpr bool IsTMUnlimiterWorld(EMapWorld world) {
    return world != EMapWorld::Game && world != EMapWorld::GameInMapSize;
}

constexpr bool IsTMUnlimiter13World(EMapWorld world) {
    return world == EMapWorld::TMUnlimiter13 ||
           world == EMapWorld::TMUnlimiter1302;
}

constexpr bool CreatesLastBlockFirst(EMapWorld world,
                                     ETMUnlimiterVersion version) {
    return IsTMUnlimiter13World(world) ||
           (world == EMapWorld::TMUnlimiter20 &&
            version == ETMUnlimiterVersion::V13);
}

#endif
