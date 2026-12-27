#include "engine/scene/replay_static_scene_corpuses.h"
#include <algorithm>
#include <utility>

#include "engine/scene/replay_scene_composite_asset.h"
#include "engine/scene/replay_scene_placements.h"
#include "engine/game/game_ctn_block.h"
#include "engine/game/game_ctn_block_info.h"
#include "engine/scene/tmunlimiter_placement.h"
namespace {

std::string IdName(const CMwId &id) {
    const char *name = id.GetString();
    return name != nullptr ? name : "";
}

StaticSceneProvenance BlockProvenance(
        const ReplaySceneBlockPlacement &placement,
        u32 componentIndex = 0u) {
    const CGameCtnBlock &block = placement.Block();
    StaticSceneProvenance provenance;
    provenance.blockName = IdName(block.Identifier().id);
    provenance.collection = IdName(block.Identifier().collection);
    provenance.placementIdentity = placement.InstallationOrdinal();
    if (block.BlockInstanceId().has_value()) {
        provenance.blockInstanceId = block.BlockInstanceId()->Value();
    }
    provenance.variant = block.VariantIndex();
    provenance.componentIndex = componentIndex;
    provenance.authored =
            block.Origin() == CGameCtnBlock::PlacementOrigin::Authored;
    return provenance;
}

StaticScenePurpose BlockPurpose(
        const ReplaySceneBlockPlacement &placement,
        StaticScenePurpose defaultPurpose) {
    const CGameCtnBlock::PlacementOrigin origin = placement.Block().Origin();
    return origin == CGameCtnBlock::PlacementOrigin::TerrainModifier ||
                   origin == CGameCtnBlock::PlacementOrigin::
                                     AutomaticBaseTerrainModifier
            ? StaticScenePurpose::Terrain
            : defaultPurpose;
}

TMUnlimiterBlockShape BlockShape(const CGameCtnBlock &block) {
    TMUnlimiterBlockShape shape;
    if (const CGameCtnBlockInfo *info = block.BlockInfoRef()) {
        GmNat3 size = info->SizeForMobilFamily(block.UsesGroundMobilSize());
        // Version 2.0 takes the larger of the block's two sizes.
        if (block.Change() &&
            block.Change()->version == ETMUnlimiterVersion::V20) {
            const GmNat3 &other =
                    info->SizeForMobilFamily(!block.UsesGroundMobilSize());
            size.x = std::max(size.x, other.x);
            size.y = std::max(size.y, other.y);
        }
        shape.width =
                static_cast<float>(size.x) * block.CollectionSquareSize();
        shape.height =
                static_cast<float>(size.y) * block.CollectionSquareHeight();
    }
    const std::string collection = IdName(block.Identifier().collection);
    shape.invertsChildren = collection == "Alpine" || collection == "Speed" ||
                            collection == "Rally";
    const std::string name = IdName(block.Identifier().id);
    shape.turboCurve = name == "StadiumCircuitTurboRight" ||
                       name == "StadiumCircuitTurboLeft";
    return shape;
}

// The solid of one of the block's parts, as TMUnlimiter changes it.
StaticSolidPrototype PlacedSolid(const ReplaySceneBlockPlacement &placement,
                                 TMUnlimiterBlockPart part,
                                 StaticSolidPrototype prototype) {
    const CGameCtnBlock &block = placement.Block();
    return block.Change()
            ? ChangedTMUnlimiterSolid(*block.Change(), BlockShape(block), part,
                                      prototype)
            : prototype;
}

// What the block's change gives each of its models, beside the solid.
void SetChange(const ReplaySceneBlockPlacement &placement,
               StaticSceneModel &model) {
    model.SetScaledLocation(placement.ScaledLocation());
    if (const std::optional<TMUnlimiterBlockChange> &change =
                placement.Block().Change()) {
        model.SetForwardLength(TMUnlimiterForwardLength(*change));
        model.SetCollisionCanReturn(change->noCollision &&
                                    change->version ==
                                            ETMUnlimiterVersion::V20);
        if (change->motion != nullptr) {
            model.SetMover({change->motion, placement.WorldIso()});
        }
    }
}

bool AddCompositeModel(
        const ReplaySceneBlockPlacement &placement,
        ReplaySceneCompositeAsset &composite,
        const GmIso4 &worldIso,
        StaticScenePurpose purpose,
        StaticSceneProvenance provenance,
        StaticSceneModelCollection &models) {
    if (composite.Empty()) {
        return true;
    }
    StaticSolidPrototype prototype =
            PlacedSolid(placement,
                        purpose == StaticScenePurpose::Helper
                                ? TMUnlimiterBlockPart::Helper
                                : TMUnlimiterBlockPart::Model,
                        composite.TakePrototype());
    if (!prototype.IsValid()) {
        return false;
    }
    StaticSceneModel model(std::move(prototype), worldIso, purpose);
    model.SetProvenance(std::move(provenance));
    SetChange(placement, model);
    // Version 2.0 leaves the size of the helper alone.
    if (purpose == StaticScenePurpose::Helper && placement.Block().Change() &&
        placement.Block().Change()->version == ETMUnlimiterVersion::V20) {
        model.SetScaledLocation(std::nullopt);
    }
    return models.Add(std::move(model));
}

bool AddHelperModel(
        const ReplaySceneBlockPlacement &placement,
        StaticSceneModelCollection &models,
        bool &complete) {
    const std::vector<ReplaySceneAssetPlacement> helperAssets =
            placement.HelperAssetPlacements();
    if (helperAssets.empty()) {
        return true;
    }

    ReplaySceneCompositeAsset composite =
            ReplaySceneCompositeAsset::ForHelpers(helperAssets);
    if (!composite.IsComplete()) {
        complete = false;
    }
    return AddCompositeModel(placement,
                             composite,
                             placement.HelperWorldIso(),
                             StaticScenePurpose::Helper,
                             BlockProvenance(placement),
                             models);
}

bool AddClipModel(
        const ReplaySceneBlockPlacement &placement,
        StaticSceneModelCollection &models,
        bool &complete) {
    ReplaySceneCompositeAsset composite = ReplaySceneCompositeAsset::ForClip(
            placement.ClipAssetPlacements());
    if (!composite.IsComplete()) {
        complete = false;
    }
    return AddCompositeModel(placement,
                             composite,
                             placement.WorldIso(),
                             StaticScenePurpose::Clip,
                             BlockProvenance(placement),
                             models);
}

bool AddCheckpointTriggerModel(
        const ReplaySceneBlockPlacement &placement,
        StaticSceneModelCollection &models,
        bool &complete) {
    const std::optional<ReplaySceneAssetPlacement> triggerAsset =
            placement.CheckpointTriggerAssetPlacement();
    if (!triggerAsset.has_value()) {
        return true;
    }

    const StaticSolidPrototype prototype =
            PlacedSolid(placement, TMUnlimiterBlockPart::Trigger,
                        triggerAsset->Prototype());
    const std::optional<GmIso4> worldIso =
            placement.CheckpointTriggerWorldIso();
    if (!prototype.IsValid() || !worldIso.has_value()) {
        complete = false;
        return true;
    }

    StaticSceneModel model(prototype,
                           *worldIso,
                           StaticScenePurpose::CheckpointTrigger);
    model.SetProvenance(BlockProvenance(placement));
    model.SetItemProperties(placement.CheckpointTriggerProperties());
    model.SetCheckpoint(placement.CheckpointIdentity(),
                        placement.BlockSpawnIso());
    model.SetScaledLocation(placement.CheckpointTriggerScaledLocation());
    const std::optional<TMUnlimiterBlockChange> &change =
            placement.Block().Change();
    if (change.has_value() && change->motion != nullptr) {
        model.SetMover({change->motion, placement.WorldIso()});
    }
    return models.Add(std::move(model));
}

bool AddSubMobilModels(
        const ReplaySceneBlockPlacement &placement,
        StaticSceneModelCollection &models,
        bool &complete) {
    u32 componentIndex = 0u;
    for (const ReplaySceneAssetPlacement &asset :
         placement.SubMobilAssetPlacements()) {
        const StaticSolidPrototype prototype =
                PlacedSolid(placement, TMUnlimiterBlockPart::Model,
                            asset.Prototype());
        if (!prototype.IsValid()) {
            complete = false;
            continue;
        }
        StaticSceneModel model(
                prototype,
                placement.WorldIso(),
                BlockPurpose(placement, StaticScenePurpose::SubMobil));
        model.SetProvenance(
                BlockProvenance(placement, componentIndex++));
        SetChange(placement, model);
        if (!models.Add(std::move(model))) {
            return false;
        }
    }
    return true;
}

bool AddBlockPlacement(
        const ReplaySceneBlockPlacement &placement,
        StaticSceneModelCollection &models,
        bool &complete) {
    if (placement.IsSuppressed()) {
        return true;
    }
    if (placement.IsClip()) {
        return AddClipModel(placement, models, complete);
    }

    const std::optional<ReplaySceneAssetPlacement> mainAsset =
            placement.MainAssetPlacement();
    const std::optional<ReplaySceneAssetPlacement> dedicatedCollisionAsset =
            placement.DedicatedCollisionAssetPlacement();
    if (mainAsset.has_value() || dedicatedCollisionAsset.has_value()) {
        const bool isDedicatedCollision =
                dedicatedCollisionAsset.has_value();
        const ReplaySceneAssetPlacement &selectedAsset =
                isDedicatedCollision ? *dedicatedCollisionAsset : *mainAsset;
        const StaticSolidPrototype prototype =
                PlacedSolid(placement, TMUnlimiterBlockPart::Model,
                            selectedAsset.Prototype());
        if (!prototype.IsValid()) {
            complete = false;
        } else {
            StaticSceneModel model(
                    prototype,
                    placement.WorldIso(),
                    isDedicatedCollision
                            ? StaticScenePurpose::DedicatedInitialCollision
                            : BlockPurpose(
                                      placement,
                                      StaticScenePurpose::PlacedBlock));
            model.SetProvenance(BlockProvenance(placement));
            SetChange(placement, model);
            if (isDedicatedCollision) {
                const std::optional<CHmsItem::Properties> properties =
                        placement.DedicatedCollisionProperties();
                if (!properties.has_value()) {
                    complete = false;
                } else {
                    model.SetItemProperties(*properties);
                }
            }
            if ((!isDedicatedCollision || model.ItemProperties().has_value()) &&
                !models.Add(std::move(model))) {
                return false;
            }
        }
    }
    return AddCheckpointTriggerModel(placement, models, complete) &&
           AddSubMobilModels(placement, models, complete) &&
           AddHelperModel(placement, models, complete);
}

bool AddPylonPlacement(
        const ReplayScenePylonPlacement &placement,
        StaticSceneModelCollection &models,
        bool &complete) {
    const std::optional<ReplaySceneAssetPlacement> asset =
            placement.AssetPlacement();
    if (!asset.has_value() || !asset->Prototype().IsValid()) {
        complete = false;
        return true;
    }
    StaticSceneModel model(asset->Prototype(),
                           placement.WorldIso(),
                           StaticScenePurpose::Pylon);
    StaticSceneProvenance provenance;
    provenance.placementIdentity = placement.InstallationOrdinal();
    provenance.authored = false;
    model.SetProvenance(std::move(provenance));
    model.SetItemProperties(placement.ItemProperties());
    return models.Add(std::move(model));
}

}  // namespace

bool AppendBlockPlacementModels(
        const ReplaySceneBlockPlacements &placements,
        StaticSceneModelCollection &models) {
    bool complete = models.IsComplete();
    const ReplaySceneModelCounts counts = placements.ModelCounts();
    if (!models.Reserve(models.Models().size() +
                        counts.placedBlocks +
                        counts.blockSubMobils +
                        counts.clipAssemblies +
                        counts.helperAssemblies +
                        counts.checkpointTriggers +
                        counts.pylons +
                        placements.DedicatedCollisionPlacements().size())) {
        return false;
    }

    for (const ReplaySceneInstallation &installation :
         placements.InstallationStream()) {
        if (const ReplaySceneBlockPlacement *block =
                    installation.BlockPlacement()) {
            if (!AddBlockPlacement(*block, models, complete)) {
                return false;
            }
        } else if (const ReplayScenePylonPlacement *pylon =
                           installation.PylonPlacement()) {
            if (!AddPylonPlacement(*pylon, models, complete)) {
                return false;
            }
        }
    }
    if (!complete) {
        models.MarkIncomplete();
    }
    return true;
}
