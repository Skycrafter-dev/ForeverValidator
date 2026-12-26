#ifndef TMNF_MAP_WORLD_H
#define TMNF_MAP_WORLD_H

#include <cstdint>

// Which program builds the world from a map's blocks. TMUnlimiter is a mod
// that changes the running game: the same map file becomes another world with
// it, and a recording made with it only repeats in that world.
enum class EMapWorld : std::uint8_t {
    Game,
    TMUnlimiter,
};

#endif
