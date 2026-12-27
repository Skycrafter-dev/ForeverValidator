#include "format/pack/block_info_catalog/joined_asset_repository.h"

#include <algorithm>
#include <utility>

#include "engine/game/game_ctn_block.h"
#include "engine/scene/replay_scene_placements.h"
#include "format/custom_blocks/custom_block_assets.h"
#include "format/pack/block_info_catalog/installed_pack_asset_repository.h"

JoinedAssetRepository::JoinedAssetRepository() = default;
JoinedAssetRepository::~JoinedAssetRepository() = default;

std::unique_ptr<JoinedAssetRepository> JoinedAssetRepository::Open(
        ReplayAssetRepository &own,
        const std::vector<ReplayAssetRepository *> &others,
        std::unique_ptr<CustomBlockAssets> customBlocks) {
    std::unique_ptr<JoinedAssetRepository> joined(new JoinedAssetRepository());
    joined->own_ = dynamic_cast<InstalledPackAssetRepository *>(&own);
    if (joined->own_ == nullptr || joined->own_->Catalog() == nullptr) {
        return nullptr;
    }
    joined->catalog_ = *joined->own_->Catalog();
    joined->catalog_.SetFindsBlocksOfAllEnvironments(true);
    for (ReplayAssetRepository *other : others) {
        auto *installed = dynamic_cast<InstalledPackAssetRepository *>(other);
        if (installed == nullptr || installed->Catalog() == nullptr) {
            return nullptr;
        }
        joined->others_.push_back(installed);
        for (const BlockInfoCatalogEntry &entry :
             installed->Catalog()->Entries()) {
            if (!joined->catalog_.Add(entry)) return nullptr;
        }
    }
    if (customBlocks != nullptr) {
        for (const BlockInfoCatalogEntry &entry : customBlocks->Entries()) {
            if (!joined->catalog_.Add(entry)) return nullptr;
        }
        joined->customBlocks_ = std::move(customBlocks);
    }
    return joined;
}

InstalledPackAssetRepository &JoinedAssetRepository::Owner(
        BlockInfoAssetHandle asset) const {
    for (InstalledPackAssetRepository *other : others_) {
        if (other->PackNumber() == asset.PackNumber()) return *other;
    }
    return *own_;
}

const BlockInfoCatalog *JoinedAssetRepository::Catalog() {
    return &catalog_;
}

CGameCtnBlockInfo *JoinedAssetRepository::BlockInfo(
        BlockInfoAssetHandle asset) {
    if (asset.PackNumber() == CustomBlockAssets::PackNumber) {
        return customBlocks_ != nullptr ? customBlocks_->BlockInfo(asset)
                                        : nullptr;
    }
    return Owner(asset).BlockInfo(asset);
}

CSceneMobil *JoinedAssetRepository::Mobil(BlockInfoAssetHandle asset,
                                          bool ground,
                                          u32 variant) {
    if (asset.PackNumber() == CustomBlockAssets::PackNumber) {
        CGameCtnBlockInfo *info = BlockInfo(asset);
        return info != nullptr ? info->GetMobil(ground ? 1 : 0, variant, 0u)
                               : nullptr;
    }
    return Owner(asset).Mobil(asset, ground, variant);
}

std::optional<std::string> JoinedAssetRepository::FirstGroundSurface(
        BlockInfoAssetHandle asset) {
    if (asset.PackNumber() == CustomBlockAssets::PackNumber) {
        return std::nullopt;
    }
    return Owner(asset).FirstGroundSurface(asset);
}

std::optional<CatalogCollectionDefinition> JoinedAssetRepository::Collection(
        std::string_view name) {
    std::optional<CatalogCollectionDefinition> collection =
            own_->Collection(name);
    for (InstalledPackAssetRepository *other : others_) {
        if (collection.has_value()) break;
        collection = other->Collection(name);
    }
    return collection;
}

std::optional<CatalogDecorationSizeDefinition>
JoinedAssetRepository::DecorationSize(const CGameCtnReplayMapInput &mapInput) {
    return own_->DecorationSize(mapInput);
}

bool JoinedAssetRepository::HasSurfaceReplacement(
        std::string_view collection,
        std::string_view sourceId,
        std::string_view targetId) {
    return own_->HasSurfaceReplacement(collection, sourceId, targetId);
}

std::optional<ResolvedMaterialDefinition>
JoinedAssetRepository::ResolveMaterial(std::string_view identifier) {
    std::optional<ResolvedMaterialDefinition> material =
            own_->ResolveMaterial(identifier);
    for (InstalledPackAssetRepository *other : others_) {
        if (material.has_value()) break;
        material = other->ResolveMaterial(identifier);
    }
    return material;
}

std::optional<ResolvedMaterialDefinition>
JoinedAssetRepository::ResolveMaterialPath(std::string_view plainPath) {
    std::optional<ResolvedMaterialDefinition> material =
            own_->ResolveMaterialPath(plainPath);
    for (InstalledPackAssetRepository *other : others_) {
        if (material.has_value()) break;
        material = other->ResolveMaterialPath(plainPath);
    }
    return material;
}

bool JoinedAssetRepository::LinkOthers(
        const CGameCtnReplayMapInput &mapInput,
        const ReplaySceneBlockPlacements &placements) const {
    return std::all_of(
            others_.begin(), others_.end(),
            [&](InstalledPackAssetRepository *other) {
                const auto &blocks = placements.CollisionPlacements();
                const bool used = std::any_of(
                        blocks.begin(), blocks.end(),
                        [&](const ReplaySceneBlockPlacement &placement) {
                            return placement.Block()
                                           .SourceAsset()
                                           .PackNumber() ==
                                   other->PackNumber();
                        });
                return !used || other->LinkPlacements(mapInput, placements);
            });
}

bool JoinedAssetRepository::BuildStaticScene(
        const CGameCtnReplayMapInput &mapInput,
        const ReplaySceneBlockPlacements &placements,
        StaticSceneModelCollection *out) {
    return LinkOthers(mapInput, placements) &&
           own_->BuildStaticScene(mapInput, placements, out);
}

bool JoinedAssetRepository::BuildStaticSceneWithDecorationAssets(
        ReplayAssetRepository &decorationAssets,
        const CGameCtnReplayMapInput &mapInput,
        const ReplaySceneBlockPlacements &placements,
        StaticSceneModelCollection *out) {
    return LinkOthers(mapInput, placements) &&
           own_->BuildStaticSceneWithDecorationAssets(
                   decorationAssets, mapInput, placements, out);
}
