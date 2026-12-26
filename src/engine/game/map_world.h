#ifndef TMNF_MAP_WORLD_H
#define TMNF_MAP_WORLD_H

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
};

constexpr bool IsTMUnlimiterWorld(EMapWorld world) {
    return world != EMapWorld::Game;
}

constexpr bool IsTMUnlimiter13World(EMapWorld world) {
    return world == EMapWorld::TMUnlimiter13 ||
           world == EMapWorld::TMUnlimiter1302;
}

constexpr bool CreatesLastBlockFirst(EMapWorld world) {
    return IsTMUnlimiter13World(world);
}

#endif
