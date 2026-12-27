#ifndef TMNF_TMUNLIMITER_MAP_H
#define TMNF_TMUNLIMITER_MAP_H

#include <cstdint>
#include <memory>
#include <vector>

#include "engine/core/gm_types.h"

// What the TMUnlimiter mod stores in a map beside the game's own data.

// The mod's versions as its map data numbers them.
enum class ETMUnlimiterVersion : std::uint8_t {
    None = 0,
    V04 = 1,
    V06 = 2,
    V07 = 3,
    V11 = 4,
    V12 = 5,
    V13 = 6,
    V20 = 7,
};

// One bit for each kind of thing a map can hold.
enum ETMUnlimiterContent : std::uint32_t {
    TMUnlimiterChangedBlocks = 1u << 0,
    TMUnlimiterChangedDecoration = 1u << 1,
    TMUnlimiterMovingBlocks = 1u << 2,
    TMUnlimiterCustomBlocks = 1u << 3,
    TMUnlimiterTriggers = 1u << 4,
    TMUnlimiterScripts = 1u << 5,
    TMUnlimiterRandomStart = 1u << 6,
    // Mod data this reader does not know.
    TMUnlimiterUnknown = 1u << 7,
    // Triggers that move like blocks.
    TMUnlimiterMovingTriggers = 1u << 8,
};

// Block types that players made count as this environment's in every map.
inline constexpr char TMUnlimiterCustomBlockCollection[] = "Stadium";

// The contents that the world build and the race follow.
inline constexpr std::uint32_t SimulatedTMUnlimiterContents =
        TMUnlimiterChangedBlocks | TMUnlimiterChangedDecoration |
        TMUnlimiterCustomBlocks;

// Where a car starts from a start or checkpoint block.
enum class ETMUnlimiterSpawn : std::uint8_t {
    Game,       // where the game puts it, whatever the block's change
    OwnPoint,   // spawnPosition and spawnRotation in the block's grid cell
    WithBlock,  // moved, turned and scaled with the block
};

// Whether a car can respawn at a checkpoint block.
enum class ETMUnlimiterRespawn : std::uint8_t {
    Game,
    Always,
    Never,
};

// How a block of version 2.0 moves, in its own axes, over and over.
struct TMUnlimiterMotion {
    enum class Wave : std::uint8_t {
        Sine,
        Triangle,
        Square,
        SawUp,
        SawDown,
    };
    struct Key {
        std::uint32_t timeMs = 0u;
        GmVec3 position{0.0f, 0.0f, 0.0f};  // metres
        GmVec3 rotation{0.0f, 0.0f, 0.0f};  // degrees
    };
    // How the time runs through the keys.
    Wave wave = Wave::Sine;
    std::vector<Key> keys;  // in the order of their times
    // Only a script moves the block, there are no keys.
    bool byScript = false;
};

// How a block differs from the one the game would place.
struct TMUnlimiterBlockChange {
    // The version whose rules place the block; the versions differ.
    ETMUnlimiterVersion version = ETMUnlimiterVersion::V13;
    // As version 1.3.0.2 does (EMapWorld::TMUnlimiter1302).
    bool roundsAnglesOnce = false;
    // Version 2.0 places a block of an older one (EMapWorld::TMUnlimiter20): as
    // that version did, but for the last digits of a scaled block's shapes.
    bool placedByV20 = false;
    GmVec3 offset{0.0f, 0.0f, 0.0f};    // metres
    GmVec3 rotation{0.0f, 0.0f, 0.0f};  // degrees
    GmVec3 scale{1.0f, 1.0f, 1.0f};
    GmVec3 origin{0.0f, 0.0f, 0.0f};    // what it turns and scales around
    bool inverted = false;
    bool classicTerrain = false;
    bool vanillaTerrain = false;
    bool classicMode = false;
    ETMUnlimiterSpawn spawn = ETMUnlimiterSpawn::Game;
    GmVec3 spawnPosition{0.0f, 0.0f, 0.0f};
    GmVec3 spawnRotation{0.0f, 0.0f, 0.0f};  // degrees
    ETMUnlimiterRespawn respawn = ETMUnlimiterRespawn::Game;
    // Touching the block does nothing.
    bool noTrigger = false;
    // The block does not count as a checkpoint to pass.
    bool noCheckpoint = false;
    bool noCollision = false;
    // Only the picture is gone.
    bool invisible = false;
    // Null for a block that stays where it is.
    std::shared_ptr<const TMUnlimiterMotion> motion;

    bool HasScale() const {
        return scale.x != 1.0f || scale.y != 1.0f || scale.z != 1.0f;
    }
    bool Any() const {
        return offset.x != 0.0f || offset.y != 0.0f || offset.z != 0.0f ||
               rotation.x != 0.0f || rotation.y != 0.0f ||
               rotation.z != 0.0f || HasScale() || inverted || classicTerrain ||
               vanillaTerrain || classicMode ||
               spawn != ETMUnlimiterSpawn::Game ||
               respawn != ETMUnlimiterRespawn::Game || noTrigger ||
               noCheckpoint || noCollision || invisible || motion != nullptr;
    }
};

enum class ETMUnlimiterDecoration : std::uint8_t {
    Everything,
    SkyOnly,
    Background,  // without the mobil that holds the ground around the map
    Nothing,
};

struct TMUnlimiterMapSettings {
    ETMUnlimiterVersion version = ETMUnlimiterVersion::None;
    // Version 2.0 saved the map and stored the version it is for: None for a
    // plain map.
    bool savedByVersion20 = false;
    ETMUnlimiterDecoration decoration = ETMUnlimiterDecoration::Everything;
    GmVec3 decorationOffset{0.0f, 0.0f, 0.0f};
    GmVec3 decorationScale{1.0f, 1.0f, 1.0f};
    bool vanillaMode = false;
    bool noPylons = false;
    bool emptyTrackBase = false;
    // Blocks move by the time of the race, not by the clock that runs since the
    // map was opened.
    bool motionFromRaceStart = false;
    // Terrain placed as blocks is stored where it goes. Otherwise its zone's
    // height has to be taken off first.
    bool terrainStoredInPlace = false;
    // ETMUnlimiterContent bits.
    std::uint32_t contents = 0u;
    // The blocks come behind something that cannot be read (compiled scripts,
    // block models): the map's own list is a placeholder.
    bool blocksMissing = false;
    // Players on the same server can push each other.
    bool carsCollide = false;
};

#endif
