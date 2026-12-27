#ifndef TMNF_TMUNLIMITER_MAP_VERSION_H
#define TMNF_TMUNLIMITER_MAP_VERSION_H

#include <optional>
#include <string>

#include "engine/game/map_world.h"
#include "engine/game/tmunlimiter_map.h"

class BlockInfoCatalog;
struct CGameCtnReplayMapInput;

// Which version of TMUnlimiter a map is for, None for a plain map. The mod
// decides it once, when it loads a map, and never looks at a recording. This
// repeats what version 2.0.7 does (0x1009ad50).
struct TMUnlimiterMapEvidence {
    // The map's own identifier.
    std::string id;
    std::string environment;
    std::string author;
    // The block types of the map's environment, and those of every environment
    // that the game has and this map uses.
    const BlockInfoCatalog *ownBlocks = nullptr;
    const BlockInfoCatalog *allBlocks = nullptr;
    // How large maps with this decoration are in the game.
    std::optional<GmNat3> decorationSize;
    // A part of a block lies outside the map.
    bool blockOutsideMap = false;
};

ETMUnlimiterVersion RecognizeTMUnlimiterVersion(
        const CGameCtnReplayMapInput &map,
        const TMUnlimiterMapEvidence &evidence);

// The world that a version builds. 2.0 keeps the game's rules for blocks.
EMapWorld WorldOfTMUnlimiterVersion(ETMUnlimiterVersion version);

#endif
