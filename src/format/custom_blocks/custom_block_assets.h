#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "engine/core/cmw_nod.h"
#include "engine/game/game_ctn_block_info.h"
#include "engine/resources/block_info_catalog.h"
#include "engine/resources/static_solid_asset.h"
#include "format/custom_blocks/custom_block_file.h"

// The block types that players made for TMUnlimiter, as the mod puts them into
// the game.
class CustomBlockAssets : private BlockInfoAssetRegistry,
                          private StaticSolidAssetSourceRegistry {
public:
    // The mark of these types in an asset handle, where the game's own have the
    // number of their pack.
    static constexpr u32 PackNumber = 255u;

    explicit CustomBlockAssets(std::vector<CustomBlockModel> models);
    CustomBlockAssets(const CustomBlockAssets &) = delete;
    CustomBlockAssets &operator=(const CustomBlockAssets &) = delete;

    const std::vector<BlockInfoCatalogEntry> &Entries() const {
        return entries_;
    }
    CGameCtnBlockInfo *BlockInfo(BlockInfoAssetHandle asset);

private:
    CMwNodRef<CGameCtnBlockInfo> Build(std::size_t index) const;

    std::vector<CustomBlockModel> models_;
    std::vector<BlockInfoCatalogEntry> entries_;
    std::vector<CMwNodRef<CGameCtnBlockInfo>> built_;
};
