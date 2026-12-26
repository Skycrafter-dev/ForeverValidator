#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "engine/core/cmw_nod.h"
#include "engine/game/game_ctn_block_info.h"
#include "engine/resources/block_info_catalog.h"
#include "engine/resources/static_solid_asset.h"
#include "format/custom_blocks/custom_block_file.h"
#include "format/custom_blocks/embedded_blocks.h"

// The block types that players made for TMUnlimiter, as the mod puts them into
// the game.
class CustomBlockAssets : private BlockInfoAssetRegistry,
                          private StaticSolidAssetSourceRegistry {
public:
    // The mark of these types in an asset handle, where the game's own have the
    // number of their pack.
    static constexpr u32 PackNumber = 255u;

    // `embedded` can be null; else `embeddedSolids` holds its solids.
    explicit CustomBlockAssets(
            std::vector<CustomBlockModel> models,
            std::shared_ptr<const TMUnlimiterEmbeddedBlocks> embedded = nullptr,
            std::vector<StaticSolidAssetHandle> embeddedSolids = {});
    CustomBlockAssets(const CustomBlockAssets &) = delete;
    CustomBlockAssets &operator=(const CustomBlockAssets &) = delete;

    const std::vector<BlockInfoCatalogEntry> &Entries() const {
        return entries_;
    }
    CGameCtnBlockInfo *BlockInfo(BlockInfoAssetHandle asset);

private:
    CMwNodRef<CGameCtnBlockInfo> Build(std::size_t index) const;
    CMwNodRef<CGameCtnBlockInfo> BuildEmbedded(
            const TMUnlimiterEmbeddedBlocks::Type &type) const;
    CMwNodRef<CSceneMobil> EmbeddedMobil(std::uint32_t solid) const;
    void AddEntry(const std::string &name, const std::string &author,
                  EBlockType type);

    std::vector<CustomBlockModel> models_;
    std::shared_ptr<const TMUnlimiterEmbeddedBlocks> embedded_;
    std::vector<StaticSolidAssetHandle> embeddedSolids_;
    std::vector<BlockInfoCatalogEntry> entries_;
    std::vector<CMwNodRef<CGameCtnBlockInfo>> built_;
};
