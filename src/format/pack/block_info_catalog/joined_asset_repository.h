#pragma once

#include <memory>
#include <vector>

#include "engine/resources/block_info_catalog.h"
#include "format/assets/replay_asset_repository.h"
class InstalledPackAssetRepository;

// The assets of a map that holds blocks of several environments, which only
// TMUnlimiter can build: the map's own pack, and the others for the blocks it
// does not have. Everything but blocks comes from the map's own pack.
class JoinedAssetRepository final : public ReplayAssetRepository {
public:
    // Nothing unless they are repositories of installed packs.
    static std::unique_ptr<JoinedAssetRepository> Open(
            ReplayAssetRepository &own,
            const std::vector<ReplayAssetRepository *> &others);

    const BlockInfoCatalog *Catalog() override;
    CGameCtnBlockInfo *BlockInfo(BlockInfoAssetHandle asset) override;
    CSceneMobil *Mobil(BlockInfoAssetHandle asset,
                       bool ground,
                       u32 variant) override;
    std::optional<std::string> FirstGroundSurface(
            BlockInfoAssetHandle asset) override;
    std::optional<CatalogCollectionDefinition> Collection(
            std::string_view name) override;
    std::optional<CatalogDecorationSizeDefinition> DecorationSize(
            const CGameCtnReplayMapInput &mapInput) override;
    bool HasSurfaceReplacement(std::string_view collection,
                               std::string_view sourceId,
                               std::string_view targetId) override;
    std::optional<ResolvedMaterialDefinition> ResolveMaterial(
            std::string_view identifier) override;
    std::optional<ResolvedMaterialDefinition> ResolveMaterialPath(
            std::string_view plainPath) override;
    bool BuildStaticScene(
            const CGameCtnReplayMapInput &mapInput,
            const ReplaySceneBlockPlacements &placements,
            StaticSceneModelCollection *out) override;
    bool BuildStaticSceneWithDecorationAssets(
            ReplayAssetRepository &decorationAssets,
            const CGameCtnReplayMapInput &mapInput,
            const ReplaySceneBlockPlacements &placements,
            StaticSceneModelCollection *out) override;

private:
    JoinedAssetRepository() = default;

    InstalledPackAssetRepository &Owner(BlockInfoAssetHandle asset) const;
    bool LinkOthers(const CGameCtnReplayMapInput &mapInput,
                    const ReplaySceneBlockPlacements &placements) const;

    InstalledPackAssetRepository *own_ = nullptr;
    std::vector<InstalledPackAssetRepository *> others_;
    BlockInfoCatalog catalog_;
};
