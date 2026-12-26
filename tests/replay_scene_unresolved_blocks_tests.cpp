#include "engine/game/game_ctn_block.h"
#include "engine/game/game_ctn_block_info.h"
#include "engine/game/game_ctn_challenge.h"
#include "engine/resources/block_info_catalog.h"
#include "simulation/replay/replay_challenge_factory.h"
#include "simulation/replay/replay_scene_definition_factory.h"

#include <algorithm>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

bool Check(bool condition, const char *message) {
    if (!condition) {
        std::cerr << message << '\n';
    }
    return condition;
}

class TestBlockInfoAssetRegistry : public BlockInfoAssetRegistry {
public:
    static BlockInfoAssetHandle Handle(u32 index) {
        return TestBlockInfoAssetRegistry().HandleForStorageIndex(index);
    }
};

class TestCatalogRepository final : public CatalogAssetRepository {
public:
    explicit TestCatalogRepository(bool knownStandsOnGround = false,
                                   bool knownIsTwoDeep = false)
            : base_(MakeMwNod<CGameCtnBlockInfo>()),
              clip_(MakeMwNod<CGameCtnBlockInfoClip>()),
              known_(MakeMwNod<CGameCtnBlockInfo>()),
              foreign_(MakeMwNod<CGameCtnBlockInfo>()) {
        base_->AddBlock({0u, 0u, 0u}, 0, 0u, 1);
        if (knownStandsOnGround) known_->AddBlock({0u, 0u, 0u}, 0, 0u, 1);
        if (knownIsTwoDeep) known_->AddBlock({0u, 1u, 1u}, 0, 0u, 1);
        clip_->SetSourceAsset(ClipAsset());
        AddEntry("Base", "Test", EBlockType::Flat, BaseAsset());
        AddEntry("Clip",
                 "Test",
                 EBlockType::Clip,
                 ClipAsset(),
                 "Test\\ConstructionZone\\Clip.BlockInfo.Gbx");
        AddEntry("Known", "Test", EBlockType::Classic, KnownAsset());
        AddEntry("Foreign", "Other", EBlockType::Classic, ForeignAsset());
    }

    const BlockInfoCatalog *Catalog() override {
        return &catalog_;
    }

    CGameCtnBlockInfo *BlockInfo(BlockInfoAssetHandle asset) override {
        if (asset == BaseAsset()) {
            return base_.Get();
        }
        if (asset == ClipAsset()) {
            return clip_.Get();
        }
        if (asset == KnownAsset()) {
            return known_.Get();
        }
        if (asset == ForeignAsset()) {
            ++foreignAssetRequests_;
            return foreign_.Get();
        }
        return nullptr;
    }

    CSceneMobil *Mobil(BlockInfoAssetHandle, bool, u32) override {
        return nullptr;
    }

    std::optional<std::string> FirstGroundSurface(
            BlockInfoAssetHandle) override {
        return std::nullopt;
    }

    std::optional<CatalogCollectionDefinition> Collection(
            std::string_view name) override {
        if (name != "Test") {
            return std::nullopt;
        }
        CatalogCollectionDefinition collection;
        collection.name = "Test";
        collection.defaultBaseIdentifier = "Base";
        collection.defaultZoneKind = CatalogConstructionZoneKind::Flat;
        CatalogCollectionWaterDefinition water;
        CatalogWaterZoneDefinition zone;
        zone.identifier = "Default";
        zone.blockInfoIdentifier = "Base";
        zone.clipIdentifier = "Clip";
        zone.selectedClipDescriptorPath =
                "Test\\ConstructionZone\\Clip.BlockInfo.Gbx";
        zone.kind = CatalogConstructionZoneKind::Flat;
        water.zones.push_back(std::move(zone));
        collection.water = std::move(water);
        return collection;
    }

    std::optional<CatalogDecorationSizeDefinition> DecorationSize(
            const CGameCtnReplayMapInput &mapInput) override {
        CatalogDecorationSizeDefinition decoration;
        decoration.mapSize = mapInput.Size();
        return decoration;
    }

    bool HasSurfaceReplacement(
            std::string_view,
            std::string_view,
            std::string_view) override {
        return false;
    }

    u32 ForeignAssetRequests() const {
        return foreignAssetRequests_;
    }

private:
    static BlockInfoAssetHandle BaseAsset() {
        return TestBlockInfoAssetRegistry::Handle(0u);
    }

    static BlockInfoAssetHandle ClipAsset() {
        return TestBlockInfoAssetRegistry::Handle(1u);
    }

    static BlockInfoAssetHandle KnownAsset() {
        return TestBlockInfoAssetRegistry::Handle(2u);
    }

    static BlockInfoAssetHandle ForeignAsset() {
        return TestBlockInfoAssetRegistry::Handle(3u);
    }

    void AddEntry(
            const char *identifier,
            const char *collection,
            EBlockType type,
            BlockInfoAssetHandle asset,
            const char *selectedPath = "") {
        BlockInfoCatalogEntry entry;
        entry.identifier = identifier;
        entry.collection = collection;
        entry.selectedDescriptorPath = selectedPath;
        entry.blockType = type;
        entry.asset = asset;
        catalog_.Add(std::move(entry));
    }

    BlockInfoCatalog catalog_;
    CMwNodRef<CGameCtnBlockInfo> base_;
    CMwNodRef<CGameCtnBlockInfoClip> clip_;
    CMwNodRef<CGameCtnBlockInfo> known_;
    CMwNodRef<CGameCtnBlockInfo> foreign_;
    u32 foreignAssetRequests_ = 0u;
};

CGameCtnReplayMapInputBlock Placement(
        u32 ordinal,
        const char *identifier,
        const char *collection,
        GmNat3 coordinate) {
    return CGameCtnReplayMapInputBlock(
            CGameCtnReplayBlockPlacementId(ordinal),
            CGameCtnReplayMapIdentifier(identifier),
            CGameCtnReplayMapIdentifier(collection),
            ECardinalDir::North,
            coordinate,
            BlockPlacementState());
}

// The game takes a missing block out of its list by moving the last block to
// its place.
bool TestLastBlockTakesThePlaceOfAMissingOne() {
    const char *const names[] = {"Known", "Missing", "Known", "Missing",
                                 "Known", "Known",   "Missing"};
    std::vector<CGameCtnReplayMapInputBlock> blocks;
    for (u32 index = 0u; index < 7u; ++index) {
        blocks.push_back(
                Placement(index, names[index], "Test", {index, 0u, 0u}));
    }
    CGameCtnReplayMapInput mapInput;
    TestCatalogRepository assets;
    ReplaySceneDefinition scene;
    if (!CGameCtnReplayMapInput::Create(
                {7u, 1u, 7u},
                CGameCtnReplayMapIdentifier("Test"),
                CGameCtnReplayMapIdentifier(),
                CGameCtnReplayMapIdentifier("Test"),
                CGameCtnReplayMapIdentifier(),
                std::move(blocks),
                &mapInput) ||
        !BuildReplaySceneDefinition(mapInput, assets, scene)) {
        return Check(false, "could not build a map with missing blocks");
    }
    std::vector<u32> order;
    for (const ReplaySceneBlockDefinition &block : scene.Blocks()) {
        if (block.PlacementId()) order.push_back(block.PlacementId()->Ordinal());
    }
    return Check(order == std::vector<u32>{0u, 5u, 2u, 4u},
                 "blocks are not in the game's order");
}

bool TestUnresolvedAuthoredBlocksAreSkipped() {
    std::vector<CGameCtnReplayMapInputBlock> blocks;
    blocks.push_back(Placement(0u, "Known", "Test", {0u, 0u, 0u}));
    blocks.push_back(Placement(1u, "Foreign", "Test", {1u, 0u, 1u}));
    blocks.push_back(Placement(2u, "Unknown", "Test", {2u, 0u, 2u}));

    CGameCtnReplayMapInput mapInput;
    if (!CGameCtnReplayMapInput::Create(
                {3u, 1u, 3u},
                CGameCtnReplayMapIdentifier("Test"),
                CGameCtnReplayMapIdentifier(),
                CGameCtnReplayMapIdentifier("Test"),
                CGameCtnReplayMapIdentifier(),
                std::move(blocks),
                &mapInput)) {
        return Check(false, "could not create test map input");
    }

    TestCatalogRepository assets;
    ReplaySceneDefinition scene;
    const bool built = BuildReplaySceneDefinition(mapInput, assets, scene);
    bool okay = Check(
            built, "collection-scoped miss aborted scene construction");
    if (!built) {
        return false;
    }
    okay &= Check(scene.BlockCount() == 1u,
                  "unresolved authored placements were not omitted");
    okay &= Check(scene.FindAuthoredBlock(
                          CGameCtnReplayBlockPlacementId(0u)) != nullptr,
                  "known authored placement was not constructed");
    okay &= Check(scene.FindAuthoredBlock(
                          CGameCtnReplayBlockPlacementId(1u)) == nullptr,
                  "foreign authored placement leaked into the scene");
    okay &= Check(scene.FindAuthoredBlock(
                          CGameCtnReplayBlockPlacementId(2u)) == nullptr,
                  "unknown authored placement leaked into the scene");
    okay &= Check(scene.IsAuthoredBlockSkipped(
                          CGameCtnReplayBlockPlacementId(1u)) &&
                          scene.IsAuthoredBlockSkipped(
                                  CGameCtnReplayBlockPlacementId(2u)) &&
                          scene.SkippedAuthoredBlockCount() == 2u,
                  "skipped placement identities were not retained");
    okay &= Check(assets.ForeignAssetRequests() == 0u,
                  "foreign block asset was loaded after collection mismatch");

    const bool baseAppended = scene.AppendAutomaticBase(mapInput, assets);
    okay &= Check(baseAppended,
                  "automatic base could not be appended to the test scene");
    if (!baseAppended) {
        return false;
    }

    CGameCtnChallengeConstruction construction;
    ReplayChallengeBuildReport report;
    const bool challengeBuilt = BuildReplayChallenge(
            mapInput, scene, construction, report);
    okay &= Check(challengeBuilt,
                  "skipped placement made challenge construction incomplete");
    okay &= Check(report.complete && report.missingBlockCount == 2u,
                  "challenge report did not retain the skipped block count");
    okay &= Check(construction.MissingBlockCount() == 2u,
                  "construction did not store the skipped block count");
    okay &= Check(report.resolvedBlockCount == scene.BlockCount() &&
                          construction.AuthoredBlockCount() == 1u,
                  "challenge did not contain exactly the resolved block");
    return okay;
}

// A placed block removes the ground tile under it. A skipped block earlier in
// the map's list must not move that to another block's tile, or drop it.
bool TestSkippedBlockKeepsGroundRemoval() {
    std::vector<CGameCtnReplayMapInputBlock> blocks;
    blocks.push_back(Placement(0u, "Unknown", "Test", {0u, 0u, 0u}));
    blocks.push_back(Placement(1u, "Base", "Test", {1u, 0u, 1u}));
    blocks.push_back(Placement(2u, "Known", "Test", {1u, 1u, 1u}));
    blocks.push_back(Placement(3u, "Known", "Test", {2u, 1u, 2u}));

    CGameCtnReplayMapInput mapInput;
    if (!CGameCtnReplayMapInput::Create(
                {3u, 4u, 3u},
                CGameCtnReplayMapIdentifier("Test"),
                CGameCtnReplayMapIdentifier(),
                CGameCtnReplayMapIdentifier("Test"),
                CGameCtnReplayMapIdentifier(),
                std::move(blocks),
                &mapInput)) {
        return Check(false, "could not create ground removal map input");
    }
    TestCatalogRepository assets(true);
    ReplaySceneDefinition scene;
    CGameCtnChallengeConstruction construction;
    ReplayChallengeBuildReport report;
    if (!Check(BuildReplaySceneDefinition(mapInput, assets, scene) &&
                       scene.AppendAutomaticBase(mapInput, assets) &&
                       BuildReplayChallenge(
                               mapInput, scene, construction, report) &&
                       construction.Challenge() != nullptr,
               "could not construct the ground removal map")) {
        return false;
    }
    bool okay = Check(construction.AuthoredBlockCount() == 3u &&
                              construction.MissingBlockCount() == 1u,
                      "ground removal map has the wrong block counts");
    u32 groundTiles = 0u;
    u32 placedBlocks = 0u;
    for (const auto &block : construction.Challenge()->Blocks()) {
        if (block == nullptr) continue;
        const GmNat3 &coordinate = block->BaseCoord();
        if (block->GetType() != EBlockType::Flat) {
            ++placedBlocks;
            okay &= Check(!block->IsSuppressed(),
                          "a placed block was removed as if it were ground");
            continue;
        }
        ++groundTiles;
        const bool covered = coordinate.x == coordinate.z &&
                coordinate.x != 0u;
        okay &= Check(block->IsSuppressed() == covered,
                      covered ? "the ground stayed under a placed block"
                              : "ground without a block on it was removed");
    }
    okay &= Check(groundTiles == 9u && placedBlocks == 2u,
                  "ground removal map lost blocks");
    return okay;
}

// The placed blocks and ground tiles of a map built as `world`. "Known" only
// has units for the ground.
struct BuiltWorld {
    bool built = false;
    bool worldsDiffer = false;
    CGameCtnChallengeConstruction construction;

    const CGameCtnBlock *BlockAt(GmNat3 coordinate, bool ground) const {
        for (const auto &block : construction.Challenge()->Blocks()) {
            if (block == nullptr) continue;
            const GmNat3 &at = block->BaseCoord();
            if (at.x == coordinate.x && at.y == coordinate.y &&
                at.z == coordinate.z &&
                (block->GetType() == EBlockType::Flat) == ground) {
                return block.get();
            }
        }
        return nullptr;
    }
};

void BuildWorld(EMapWorld world,
                std::vector<CGameCtnReplayMapInputBlock> blocks,
                bool knownIsTwoDeep,
                BuiltWorld *out) {
    CGameCtnReplayMapInput mapInput;
    if (!CGameCtnReplayMapInput::Create(
                {3u, 4u, 3u},
                CGameCtnReplayMapIdentifier("Test"),
                CGameCtnReplayMapIdentifier(),
                CGameCtnReplayMapIdentifier("Test"),
                CGameCtnReplayMapIdentifier(),
                std::move(blocks),
                &mapInput)) {
        return;
    }
    mapInput.SetWorld(world);
    TestCatalogRepository assets(true, knownIsTwoDeep);
    ReplaySceneDefinition scene;
    ReplayChallengeBuildReport report;
    out->built = BuildReplaySceneDefinition(mapInput, assets, scene) &&
            scene.AppendAutomaticBase(mapInput, assets) &&
            BuildReplayChallenge(mapInput, scene, out->construction, report) &&
            out->construction.Challenge() != nullptr;
    if (out->built) {
        out->worldsDiffer = out->construction.Challenge()->WorldsDiffer();
    }
}

// With TMUnlimiter running, a block that only has units for the ground is on
// the ground wherever it is placed; the game alone gives it no unit in the air.
bool TestGroundOnlyBlockInTheAir() {
    bool okay = true;
    for (const EMapWorld world : {EMapWorld::Game, EMapWorld::TMUnlimiter}) {
        const bool modded = world == EMapWorld::TMUnlimiter;
        BuiltWorld map;
        BuildWorld(world, {Placement(0u, "Known", "Test", {1u, 2u, 1u})},
                   false, &map);
        if (!Check(map.built, "could not build a map with a block in the air")) {
            return false;
        }
        const CGameCtnBlock *block = map.BlockAt({1u, 2u, 1u}, false);
        okay &= Check(block != nullptr && block->HasBlockUnits() == modded,
                      modded ? "TMUnlimiter's block in the air has no unit"
                             : "the game's block in the air has a unit");
        okay &= Check(map.worldsDiffer, "the worlds were taken for the same");

        BuiltWorld onGround;
        BuildWorld(world, {Placement(0u, "Known", "Test", {1u, 1u, 1u})},
                   false, &onGround);
        const CGameCtnBlock *tile = onGround.built
                ? onGround.BlockAt({1u, 0u, 1u}, true) : nullptr;
        okay &= Check(tile != nullptr && tile->IsSuppressed() &&
                              !onGround.worldsDiffer,
                      "a block on the ground depends on the world");
    }
    return okay;
}

// The cells of a map's blocks in the order the scene gets them.
std::vector<GmNat3> CreationOrder(EMapWorld world) {
    BuiltWorld map;
    BuildWorld(world,
               {Placement(0u, "Known", "Test", {0u, 1u, 0u}),
                Placement(1u, "Known", "Test", {1u, 1u, 1u}),
                Placement(2u, "Known", "Test", {2u, 1u, 2u})},
               false, &map);
    std::vector<GmNat3> cells;
    if (!map.built) return cells;
    CGameCtnChallenge &challenge = *map.construction.Challenge();
    while (const CGameCtnBlock *block = challenge.GetBlockFromAddList()) {
        cells.push_back(block->BaseCoord());
        challenge.RemoveBlockFromAddList();
    }
    return cells;
}

// Version 1.3 of TMUnlimiter creates the last block of a map first; the older
// ones keep the game's order. It decides which of two surfaces in the same
// place a wheel stands on.
bool TestCreationOrder() {
    const std::vector<GmNat3> game = CreationOrder(EMapWorld::Game);
    std::vector<GmNat3> reversed = game;
    std::reverse(reversed.begin(), reversed.end());
    const auto same = [](const std::vector<GmNat3> &a,
                         const std::vector<GmNat3> &b) {
        return std::equal(a.begin(), a.end(), b.begin(), b.end(),
                          [](const GmNat3 &left, const GmNat3 &right) {
                              return left.x == right.x && left.y == right.y &&
                                     left.z == right.z;
                          });
    };
    bool okay = Check(game.size() >= 3u && !same(game, reversed),
                      "the map has too few blocks to have an order");
    okay &= Check(same(CreationOrder(EMapWorld::TMUnlimiter), game),
                  "an old TMUnlimiter changed the order of the blocks");
    okay &= Check(same(CreationOrder(EMapWorld::TMUnlimiter13), reversed) &&
                          same(CreationOrder(EMapWorld::TMUnlimiter1302),
                               reversed),
                  "TMUnlimiter 1.3 does not create the last block first");
    return okay;
}

// With TMUnlimiter a block with a unit outside the map stays without units;
// the game alone removes one on the ground.
bool TestBlockAcrossTheMapEdge() {
    BuiltWorld map;
    BuildWorld(EMapWorld::TMUnlimiter,
               {Placement(0u, "Known", "Test", {1u, 2u, 2u}),
                Placement(1u, "Known", "Test", {1u, 2u, 0u})},
               true, &map);
    if (!Check(map.built, "could not build a map with a block at its edge")) {
        return false;
    }
    const CGameCtnBlock *across = map.BlockAt({1u, 2u, 2u}, false);
    const CGameCtnBlock *inside = map.BlockAt({1u, 2u, 0u}, false);
    for (const EMapWorld world : {EMapWorld::Game, EMapWorld::TMUnlimiter}) {
        BuiltWorld onGround;
        BuildWorld(world, {Placement(0u, "Known", "Test", {1u, 1u, 2u})},
                   true, &onGround);
        const bool modded = world == EMapWorld::TMUnlimiter;
        const CGameCtnBlock *block = onGround.built
                ? onGround.BlockAt({1u, 1u, 2u}, false) : nullptr;
        const CGameCtnBlock *tile = onGround.built
                ? onGround.BlockAt({1u, 0u, 2u}, true) : nullptr;
        if (!Check((block != nullptr) == modded &&
                           (block == nullptr || !block->HasBlockUnits()),
                   modded ? "TMUnlimiter's block across the edge is wrong"
                          : "the game kept a block across the map's edge") ||
            !Check(tile != nullptr && !tile->IsSuppressed() &&
                           onGround.worldsDiffer,
                   "a block across the map's edge removed the ground")) {
            return false;
        }
    }
    return Check(across != nullptr && !across->HasBlockUnits(),
                 "a block across the map's edge was removed or has units") &&
           Check(inside != nullptr && inside->HasBlockUnits(),
                 "a block inside the map has no units");
}

// A block on the ground removes what was attached last at the bottom of its
// column: a block placed there goes, and the ground stays.
bool TestGroundRemovalTakesTheBottomBlock() {
    BuiltWorld map;
    BuildWorld(EMapWorld::TMUnlimiter,
               {Placement(0u, "Known", "Test", {1u, 0u, 1u}),
                Placement(1u, "Known", "Test", {1u, 1u, 1u})},
               false, &map);
    if (!Check(map.built, "could not build a map with a block at its bottom")) {
        return false;
    }
    const CGameCtnBlock *bottom = map.BlockAt({1u, 0u, 1u}, false);
    const CGameCtnBlock *tile = map.BlockAt({1u, 0u, 1u}, true);
    const CGameCtnBlock *top = map.BlockAt({1u, 1u, 1u}, false);
    return Check(bottom != nullptr && bottom->IsSuppressed(),
                 "the block at the column's bottom was kept") &&
           Check(tile != nullptr && !tile->IsSuppressed(),
                 "the ground went with a block at the column's bottom") &&
           Check(top != nullptr && !top->IsSuppressed(),
                 "the block on the ground was removed");
}

// "<terrain>_Custom" is any terrain as a block, "<terrain>_<n>" one variant of
// a terrain between two others.
bool TestTerrainBlockNames() {
    const auto add = [](BlockInfoCatalog *catalog, const char *name,
                        EBlockType type, u32 asset) {
        BlockInfoCatalogEntry entry;
        entry.identifier = name;
        entry.collection = "Test";
        entry.blockType = type;
        entry.asset = TestBlockInfoAssetRegistry::Handle(asset);
        return catalog->Add(std::move(entry));
    };
    BlockInfoCatalog catalog;
    if (!add(&catalog, "River", EBlockType::Flat, 1u) ||
        !add(&catalog, "DesertToRiver", EBlockType::Frontier, 2u) ||
        !add(&catalog, "Road", EBlockType::Classic, 3u)) {
        return Check(false, "could not fill the catalog");
    }
    const auto terrain = [&](const char *name) {
        const BlockInfoCatalogEntry *entry = catalog.FindTerrainOfCustomBlock(
                Placement(0u, name, "Test", {0u, 0u, 0u}));
        return entry != nullptr ? entry->identifier : std::string();
    };
    return Check(terrain("River_Custom") == "River" &&
                         terrain("DesertToRiver_Custom") == "DesertToRiver" &&
                         terrain("DesertToRiver_13") == "DesertToRiver",
                 "a terrain block was not found by its name") &&
           Check(ReadTerrainBlockName("DesertToRiver_13").variant == 13u &&
                         !ReadTerrainBlockName("River_Custom").variant,
                 "a terrain block has the wrong variant") &&
           Check(terrain("River_3").empty() && terrain("Road_Custom").empty() &&
                         terrain("DesertToRiver_14").empty() &&
                         terrain("DesertToRiver_03").empty() &&
                         terrain("DesertToRiver_").empty(),
                 "another block was taken for a terrain block");
}

}  // namespace

int main() {
    const bool names = TestTerrainBlockNames();
    const bool skipped = TestUnresolvedAuthoredBlocksAreSkipped();
    const bool order = TestLastBlockTakesThePlaceOfAMissingOne();
    const bool ground = TestSkippedBlockKeepsGroundRemoval();
    const bool air = TestGroundOnlyBlockInTheAir();
    const bool edge = TestBlockAcrossTheMapEdge();
    const bool creation = TestCreationOrder();
    const bool bottom = TestGroundRemovalTakesTheBottomBlock();
    return names && skipped && order && ground && air && edge && creation && bottom ? 0 : 1;
}
