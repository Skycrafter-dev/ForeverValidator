#include "format/custom_blocks/custom_block_assets.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <utility>

#include "engine/core/binary32_math.h"
#include "engine/game/tmunlimiter_map.h"
#include "engine/physics/geometry/geometry_helpers.h"
#include "engine/physics/geometry/gm_surface.h"
#include "engine/physics/geometry/plug_surface.h"
#include "engine/rendering/plug_material.h"
#include "engine/rendering/plug_tree.h"
#include "engine/scene/plug_solid.h"
#include "engine/scene/scene_mobil.h"
#include "engine/scene/tmunlimiter_placement.h"

namespace {

// The box around the corners of the triangles first to last - 1.
GmBoxAligned BoxAround(const CustomBlockSurface &surface,
                       std::size_t first,
                       std::size_t last) {
    GmVec3 low = surface.vertices[surface.triangles[first][0]];
    GmVec3 high = low;
    for (std::size_t i = first; i < last; ++i) {
        for (const std::uint16_t index : surface.triangles[i]) {
            const GmVec3 &corner = surface.vertices[index];
            low = {std::min(low.x, corner.x), std::min(low.y, corner.y),
                   std::min(low.z, corner.z)};
            high = {std::max(high.x, corner.x), std::max(high.y, corner.y),
                    std::max(high.z, corner.z)};
        }
    }
    return {{(low.x + high.x) * 0.5f, (low.y + high.y) * 0.5f,
             (low.z + high.z) * 0.5f},
            {(high.x - low.x) * 0.5f, (high.y - low.y) * 0.5f,
             (high.z - low.z) * 0.5f}};
}

// The mod halves the list of triangles again and again, where the game sorts
// them by place: a car meets them in the order of the file.
void AppendCells(const CustomBlockSurface &surface,
                 std::size_t first,
                 std::size_t last,
                 std::vector<GmMeshOctreeCell> &cells) {
    const GmBoxAligned box = BoxAround(surface, first, last);
    if (last - first == 1u) {
        cells.push_back(GmMeshOctreeCell::Triangle(
                box, static_cast<u32>(first)));
        return;
    }
    const std::size_t at = cells.size();
    cells.push_back(GmMeshOctreeCell::Branch(box));
    const std::size_t middle = last - (last - first) / 2u;
    AppendCells(surface, first, middle, cells);
    AppendCells(surface, middle, last, cells);
    cells[at].SetSubtreeEntryCount(static_cast<u32>(cells.size() - at));
}

GmSurfMeshTriangle Triangle(const CustomBlockSurface &surface,
                            const std::array<std::uint16_t, 3> &corners) {
    GmSurfMeshTriangle triangle;
    triangle.vertexIndex = {corners[0], corners[1], corners[2]};
    triangle.material = GmLocalMaterialIndex::FromIndex(0u);
    const GmVec3 &corner = surface.vertices[corners[0]];
    const GmVec3 a = GmMath::Subtract(surface.vertices[corners[1]], corner);
    const GmVec3 b = GmMath::Subtract(surface.vertices[corners[2]], corner);
    const float x = a.y * b.z - a.z * b.y;
    const float y = a.z * b.x - a.x * b.z;
    const float z = a.x * b.y - a.y * b.x;
    // The distance of the plane stays 0, as the mod leaves it.
    const float length = CIsqrt(x * x + y * y + z * z);
    triangle.normal = {x / length, y / length, z / length};
    return triangle;
}

std::unique_ptr<CPlugTree> BuildTree(const CustomBlockSurface &source) {
    std::vector<GmSurfMeshTriangle> triangles;
    triangles.reserve(source.triangles.size());
    for (const auto &corners : source.triangles) {
        triangles.push_back(Triangle(source, corners));
    }
    std::vector<GmMeshOctreeCell> cells;
    cells.reserve(source.triangles.size() * 2u);
    AppendCells(source, 0u, source.triangles.size(), cells);

    auto mesh = std::make_unique<GmSurfMesh>();
    mesh->material = GmLocalMaterialIndex::FromIndex(0u);
    if (!mesh->SetGeometry(source.vertices, std::move(triangles),
                           std::move(cells),
                           GmSurfMesh::PlaneSource::Archived)) {
        return nullptr;
    }
    CMwNodRef<CPlugSurfaceGeom> geometry = MakeMwNod<CPlugSurfaceGeom>();
    geometry->SetGmSurf(std::move(mesh));
    CMwNodRef<CPlugMaterial> material = MakeMwNod<CPlugMaterial>();
    material->SetSurfaceMaterialId(source.material);
    CMwNodRef<CPlugSurface> surface = MakeMwNod<CPlugSurface>();
    surface->AttachSingleMaterial(*material);
    surface->SetGeometry(geometry.Get());

    auto tree = std::make_unique<CPlugTree>();
    tree->SetIsRooted(1);
    tree->SetSurface(surface.Get());
    return tree;
}

// Map cells along an axis: the nearest number to the size in whole metres, and
// 1 for anything the game has no block of.
u32 CellCount(float low, float high, float cellSize) {
    const float half = (high - low) * 0.5f;
    const float cells = std::ceil(half + half) / cellSize;
    const float below = std::floor(cells);
    const float count = cells - below < 0.5f ? below : std::ceil(cells);
    return count >= 1.0f && count <= 8.0f ? static_cast<u32>(count) : 1u;
}

GmNat3 SizeInCells(const CustomBlockModel &model) {
    constexpr float squareSize = 32.0f;
    constexpr float squareHeight = 8.0f;
    const GmVec3 &low = model.boundsMinimum;
    const GmVec3 &high = model.boundsMaximum;
    return {CellCount(low.x, high.x, squareSize),
            CellCount(low.y, high.y, squareHeight),
            CellCount(low.z, high.z, squareSize)};
}

CMwNodRef<CPlugSolid> BuildSolid(const CPlugTree &root, bool modelInstance) {
    std::unique_ptr<CPlugTree> tree(root.InternalCreateSolidModelInstance());
    if (tree == nullptr) return {};
    if (modelInstance) tree->SetModelInstance(true);
    CMwNodRef<CPlugSolid> solid = MakeMwNod<CPlugSolid>();
    solid->SetOwnedTree(std::move(tree), 0);
    return solid;
}

std::shared_ptr<const StaticSolidAsset> BuildSolidAsset(
        const CustomBlockModel &model) {
    auto root = std::make_unique<CPlugTree>();
    root->SetIsRooted(1);
    for (const CustomBlockSurface &surface : model.surfaces) {
        std::unique_ptr<CPlugTree> piece = BuildTree(surface);
        if (piece == nullptr) return nullptr;
        CPlugTree *added = piece.get();
        root->AddOwnedChild(std::move(piece));
        added->SetCollisionEnabled(true);
    }
    root->UpdateBoundingBox(1);

    auto asset = std::make_shared<StaticSolidAsset>();
    const CMwNodRef<CPlugSolid> base = BuildSolid(*root, false);
    const CMwNodRef<CPlugSolid> block = BuildSolid(*root, true);
    if (base.Get() == nullptr || block.Get() == nullptr) return nullptr;
    asset->SetPrototype(StaticSolidMaterialVariant::Base, base.Get());
    asset->SetPrototype(StaticSolidMaterialVariant::BlockMobil, block.Get());
    asset->SetPrototype(StaticSolidMaterialVariant::Replacement, block.Get());
    asset->SetPrototype(StaticSolidMaterialVariant::DecorationSkin,
                        block.Get());
    asset->SetPrototype(StaticSolidMaterialVariant::Warp, base.Get());
    return asset;
}

// The mod fills in everything itself. What the game does after it loads a block
// type of its own (the size from the cells, the race role from the name) does
// not happen.
class CustomBlockInfo final : public CGameCtnBlockInfo {
public:
    void OnNodLoaded(void) override {}
};

}  // namespace

CustomBlockAssets::CustomBlockAssets(
        std::vector<CustomBlockModel> models,
        std::shared_ptr<const TMUnlimiterEmbeddedBlocks> embedded,
        std::vector<StaticSolidAssetHandle> embeddedSolids)
        : models_(std::move(models)),
          embedded_(std::move(embedded)),
          embeddedSolids_(std::move(embeddedSolids)) {
    BlockInfoAssetRegistry::SetPackNumber(PackNumber);
    StaticSolidAssetSourceRegistry::SetPackNumber(PackNumber);
    for (const CustomBlockModel &model : models_) {
        AddEntry(model.identifier, model.author, EBlockType::Classic);
    }
    if (embedded_ != nullptr) {
        for (const TMUnlimiterEmbeddedBlocks::Type &type : embedded_->types) {
            AddEntry(type.name, type.author,
                     type.road ? EBlockType::Road : EBlockType::Classic);
        }
    }
    built_.resize(entries_.size());
}

void CustomBlockAssets::AddEntry(const std::string &name,
                                 const std::string &author,
                                 EBlockType type) {
    BlockInfoCatalogEntry entry;
    entry.identifier = name;
    entry.collection = TMUnlimiterCustomBlockCollection;
    entry.author = author;
    entry.blockType = type;
    entry.asset = BlockInfoAssetRegistry::HandleForStorageIndex(
            static_cast<u32>(entries_.size()));
    entries_.push_back(std::move(entry));
}

CGameCtnBlockInfo *CustomBlockAssets::BlockInfo(BlockInfoAssetHandle asset) {
    if (!BlockInfoAssetRegistry::IsOwn(asset)) return nullptr;
    const std::size_t index = BlockInfoAssetRegistry::StorageIndex(asset);
    if (index >= built_.size()) return nullptr;
    if (built_[index].Get() == nullptr) built_[index] = Build(index);
    return built_[index].Get();
}

CMwNodRef<CGameCtnBlockInfo> CustomBlockAssets::Build(
        std::size_t index) const {
    if (index >= models_.size()) {
        return BuildEmbedded(embedded_->types[index - models_.size()]);
    }
    const CustomBlockModel &model = models_[index];
    std::shared_ptr<const StaticSolidAsset> solid = BuildSolidAsset(model);
    if (solid == nullptr) return {};

    CMwNodRef<CSceneMobil> mobil = MakeMwNod<CSceneMobil>();
    mobil->SetSolid(nullptr);
    StaticSolidAssetReference reference = StaticSolidAssetReference::Request(
            StaticSolidAssetSourceRegistry::HandleForStorageIndex(
                    static_cast<u32>(index)));
    reference.Resolve(std::move(solid));
    mobil->SetStaticSolidAsset(std::move(reference));
    CHmsItem::Properties properties;
    properties.collisionStatic = true;
    properties.visionStatic = true;
    properties.collisionGroup = static_cast<CHmsItem::ECollisionGroup>(
            CGameCtnBlockInfo::DefaultMobilCollisionGroup);
    mobil->SetInitialItemProperties(properties);

    CMwNodRef<CGameCtnBlockInfo> info(new CustomBlockInfo());
    const GmNat3 size = SizeInCells(model);
    GmIso4 spawn;
    spawn.SetIdentity();
    spawn.translation = model.spawnPosition;
    for (const bool ground : {true, false}) {
        info->SetMobilFamilySize(ground, size);
        info->SetSpawnLocationForMobilFamily(ground, spawn);
    }
    // Only the ground has a model and the cells it takes; the game uses that
    // model in the air too, but one cell there.
    const auto addUnit = [&info](bool ground, const GmNat3 &cell) {
        auto unit = std::make_unique<CGameCtnBlockUnitInfo>();
        unit->InitializeUnitFields(cell, 0u, 0u, info.Get());
        info->AddBlockUnitInfo(ground, std::move(unit));
    };
    for (u32 x = 0u; x < size.x; ++x) {
        for (u32 y = 0u; y < size.y; ++y) {
            for (u32 z = 0u; z < size.z; ++z) addUnit(true, {x, y, z});
        }
    }
    addUnit(false, {0u, 0u, 0u});
    info->ResetMobilVariants(CGameCtnBlockInfo::GroundMobilFamily, 1u);
    info->ResetMobilVariants(CGameCtnBlockInfo::AirMobilFamily, 1u);
    info->AddMobil(CGameCtnBlockInfo::GroundMobilFamily, 0u, mobil.Get());
    info->AddSourceMobil(mobil.Get());
    return info;
}

CMwNodRef<CSceneMobil> CustomBlockAssets::EmbeddedMobil(
        std::uint32_t solid) const {
    CMwNodRef<CSceneMobil> mobil = MakeMwNod<CSceneMobil>();
    mobil->SetSolid(nullptr);
    if (solid < embeddedSolids_.size()) {
        StaticSolidAssetReference reference =
                StaticSolidAssetReference::Request(
                        StaticSolidAssetSourceRegistry::HandleForStorageIndex(
                                static_cast<u32>(models_.size() + solid)));
        reference.Resolve(embeddedSolids_[solid]);
        mobil->SetStaticSolidAsset(std::move(reference));
    }
    return mobil;
}

CMwNodRef<CGameCtnBlockInfo> CustomBlockAssets::BuildEmbedded(
        const TMUnlimiterEmbeddedBlocks::Type &type) const {
    CMwNodRef<CGameCtnBlockInfo> info(new CustomBlockInfo());
    info->SetRaceRole(type.role);
    for (const bool ground : {true, false}) {
        const TMUnlimiterEmbeddedBlocks::Placed &placed =
                ground ? type.ground : type.air;
        GmIso4 spawn;
        spawn.rotation = TMUnlimiterTypeSpawnRotation(placed.spawnRotation);
        spawn.translation = placed.spawnPosition;
        info->SetSpawnLocationForMobilFamily(ground, spawn);

        GmNat3 size{1u, 1u, 1u};
        for (const GmNat3 &cell : placed.cells) {
            size = {std::max(size.x, cell.x + 1u),
                    std::max(size.y, cell.y + 1u),
                    std::max(size.z, cell.z + 1u)};
            auto unit = std::make_unique<CGameCtnBlockUnitInfo>();
            unit->InitializeUnitFields(cell, 0u, 0u, info.Get());
            info->AddBlockUnitInfo(ground, std::move(unit));
        }
        info->SetMobilFamilySize(ground, size);

        const int family = ground ? CGameCtnBlockInfo::GroundMobilFamily
                                  : CGameCtnBlockInfo::AirMobilFamily;
        info->ResetMobilVariants(
                family, static_cast<unsigned long>(placed.variants.size()));
        for (std::size_t variant = 0u; variant < placed.variants.size();
             ++variant) {
            for (const TMUnlimiterEmbeddedBlocks::Model &model :
                 placed.variants[variant]) {
                const CMwNodRef<CSceneMobil> mobil =
                        EmbeddedMobil(model.solid);
                CHmsItem::Properties properties;
                properties.collisionStatic = true;
                properties.visionStatic = true;
                properties.collisionGroup =
                        static_cast<CHmsItem::ECollisionGroup>(
                                CGameCtnBlockInfo::DefaultMobilCollisionGroup);
                mobil->SetInitialItemProperties(properties);
                if (model.trigger != TMUnlimiterEmbeddedBlocks::NoSolid) {
                    const CMwNodRef<CSceneMobil> trigger =
                            EmbeddedMobil(model.trigger);
                    trigger->id.SetLocalName(
                            type.role == BlockRaceRole::Checkpoint
                                    ? "TriggerCheckpoint"
                                    : "TriggerFinishLine");
                    CHmsItem::Properties passed;
                    passed.collisionGroup =
                            static_cast<CHmsItem::ECollisionGroup>(1u);
                    trigger->SetInitialItemProperties(passed);
                    CSceneObjectLink *link = nullptr;
                    mobil->AddObject(trigger.Get(), link);
                    if (link == nullptr) return {};
                    GmIso4 inPlace;
                    inPlace.SetIdentity();
                    link->SetRelativeLocation(inPlace);
                    link->SetIsActive(0);
                }
                info->AddMobil(family, static_cast<unsigned long>(variant),
                               mobil.Get());
                info->AddSourceMobil(mobil.Get());
            }
        }
    }
    return info;
}
