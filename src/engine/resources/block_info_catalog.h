#pragma once

#include <cstdint>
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

// A block that TMUnlimiter makes from a terrain block of the game:
// "<terrain>_Custom", or, until 1.2, "<terrain>_<n>" for one variant of a
// terrain that lies between two others.
struct TerrainBlockName {
    // Empty for other names.
    std::string terrain;
    std::optional<std::uint32_t> variant;
};
TerrainBlockName ReadTerrainBlockName(const std::string &blockName);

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
    // The terrain that a TerrainBlockName stands for: TMUnlimiter adds an
    // ordinary block with its models. No file describes them.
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
