#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "engine/resources/catalog_asset_handle.h"
#include "engine/core/gm_types.h"
#include "engine/game/replay_challenge_map_input.h"
struct BlockInfoCatalogEntry {
    std::string identifier;
    std::string collection;
    std::string selectedDescriptorPath;
    EBlockType blockType = EBlockType::Classic;
    BlockInfoAssetHandle asset;
    std::optional<u32> collectionLandZoneHeight;
    // Of a block type that a player made; empty for the game's own.
    std::string author;
};

struct BlockInfoCatalogLandZoneHeightAssignment {
    std::string identifier;
    std::string alternateIdentifier;
    std::string collection;
    EBlockType blockType = EBlockType::Flat;
    u32 height = 0u;
};

enum class BlockInfoCatalogLandZoneHeightResult {
    Success,
    Missing,
    Ambiguous,
    TypeMismatch,
    Conflict,
    Duplicate,
};

// The terrain a block "<terrain>_Custom" is made from, empty for other names.
std::string TerrainOfCustomBlock(const std::string &blockName);

class BlockInfoCatalog {
public:
    void Clear();
    // TMUnlimiter: a block type the map's own environment does not have is
    // looked for in all the others, by its name.
    void SetFindsBlocksOfAllEnvironments(bool value);
    bool Add(BlockInfoCatalogEntry entry);
    BlockInfoCatalogLandZoneHeightResult ApplyCollectionLandZoneHeights(
            const std::vector<BlockInfoCatalogLandZoneHeightAssignment> &
                    assignments);

    std::size_t Size() const;
    const std::vector<BlockInfoCatalogEntry> &Entries() const;
    std::size_t CollectionLandZoneHeightCount(
            std::string_view collection) const;
    const BlockInfoCatalogEntry *FindForBlock(
            const CGameCtnReplayMapInputBlock &block,
            bool *ambiguous = nullptr) const;
    // TMUnlimiter adds a "<terrain>_Custom" to the game for every terrain type:
    // an ordinary block with the terrain's models. No file describes them.
    const BlockInfoCatalogEntry *FindTerrainOfCustomBlock(
            const CGameCtnReplayMapInputBlock &block) const;
    const BlockInfoCatalogEntry *FindForIdentifierAndCollection(
            std::string_view identifier,
            std::string_view collection) const;
    std::optional<std::string> CollectionNameForMapInput(
            const CGameCtnReplayMapInput &mapInput) const;

private:
    const BlockInfoCatalogEntry *FindInOwnCollection(
            const CGameCtnReplayMapInputBlock &block,
            bool *ambiguous) const;

    std::vector<BlockInfoCatalogEntry> entries_;
    bool findsBlocksOfAllEnvironments_ = false;
};
