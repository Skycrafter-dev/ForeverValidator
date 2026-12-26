#ifndef TMNF_TMUNLIMITER_MAP_READER_H
#define TMNF_TMUNLIMITER_MAP_READER_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "engine/game/tmunlimiter_clips.h"
#include "engine/game/tmunlimiter_map.h"
#include "format/custom_blocks/embedded_blocks.h"

// Reads the chunks TMUnlimiter adds to a map. Every version has its own; the
// mod's version 2.0 also writes the maps of the older ones, in one chunk that
// holds the map's real blocks (the game's own list is then a placeholder).

inline constexpr std::uint32_t TMUnlimiterOldChunk = 0x03043055u;
inline constexpr std::uint32_t TMUnlimiter13Chunk = 0x3f001000u;
inline constexpr std::uint32_t TMUnlimiter20FirstChunk = 0x3f001001u;
inline constexpr std::uint32_t TMUnlimiter20LastChunk = 0x3f001003u;

struct TMUnlimiterMapBlock {
    std::string name;
    std::string collection;
    std::uint8_t direction = 0u;
    // Can lie outside the map: negative ones wrap.
    std::uint32_t coordinate[3] = {};
    std::uint32_t flags = 0u;
    // A block type of a file beside the game, from this author.
    bool custom = false;
    std::string author;
    // Where its skin is in the map's body, 0 without one, and whose it is.
    std::size_t skin = 0u;
    std::string skinAuthor;
    TMUnlimiterBlockChange change;
};

struct TMUnlimiterMapData {
    TMUnlimiterMapSettings settings;
    // The map's blocks instead of the game's list.
    bool replacesBlocks = false;
    std::vector<TMUnlimiterMapBlock> blocks;
    // Else the changes by index in the game's list. The coordinate of such a
    // block has 256 added per step of `farther`.
    struct Change {
        std::uint32_t block = 0u;
        std::uint8_t farther[3] = {};
        TMUnlimiterBlockChange change;
    };
    std::vector<Change> changes;
    // The indices of 1.1 and 1.2 count only the blocks of CountsForOldIndex.
    bool oldIndices = false;
    // Null when the map brings none along.
    std::shared_ptr<const TMUnlimiterEmbeddedBlocks> embeddedBlocks;
    // Without the clips' own triggers, which the game stores (ReadRaceClips).
    TMUnlimiterClips clips;
};

// The names and nodes the chunk shares with the rest of the map. Both take and
// move an offset in the map's body.
struct TMUnlimiterArchive {
    std::function<bool(std::size_t *offset, std::string *name)> readName;
    std::function<bool(std::size_t *offset)> skipNode;
    // All names so far, and more of them from a part read elsewhere.
    std::function<std::vector<std::string>()> names;
    std::function<bool(const std::vector<std::string> &all)> setNames;
};

// The payload is `size` bytes at `offset` of the map's body.
bool ReadTMUnlimiterChunk(const std::uint8_t *body, std::size_t offset,
                          std::size_t size, std::uint32_t chunkId,
                          bool stadium, const TMUnlimiterArchive &archive,
                          TMUnlimiterMapData *out);

// The chunk of 1.1 and 1.2 has no length: moves `offset` behind it.
bool ReadTMUnlimiterOldChunk(const std::uint8_t *body, std::size_t bodySize,
                             std::size_t *offset, TMUnlimiterMapData *out);

// Whether 1.1 and 1.2 number a block: they leave out the terrain of the map's
// own environment and the types that the game places by itself.
bool CountsForOldIndex(const std::string &name, const std::string &collection,
                       const std::string &mapCollection);

// The clips a race starts, from the game's own chunk behind `offset`, with the
// actions that version 1.3 stores in them, or 0.7 in their triggers when `map`
// has none. A map without race clips gives none; false if they cannot be read.
bool ReadRaceClips(const std::uint8_t *body, std::size_t bodySize,
                   std::size_t offset, TMUnlimiterMapData *map);

#endif
