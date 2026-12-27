#include "format/static_solid/default_vehicle_solid_archive.h"
#include <array>
#include <cstdint>
#include <new>
#include <string_view>
#include <utility>
#include <vector>

#include "engine/rendering/plug_tree.h"
#include "format/pack/installed/plug_file_pack.h"
#include "format/pack/installed_vehicle_asset_graph.h"
#include "format/static_solid/static_solid_archive_assembler.h"
#include "format/static_solid/static_scene_archive_loader.h"

namespace {

struct DefaultVehicleWheelSurface {
    std::size_t wheelIndex;
    VehicleWheelSurfaceId surfaceId;
    VehicleCollisionRole collisionRole;
};

std::optional<DefaultVehicleWheelSurface> WheelSurfaceForTreeName(
        const char *name) {
    if (name == nullptr) {
        return std::nullopt;
    }

    struct NamedWheelRole {
        std::string_view name;
        VehicleCollisionRole role;
    };
    static constexpr std::array<NamedWheelRole,
                                OfficialVehicleWheelCount> SurfaceRoles{
            NamedWheelRole{"FLSurf", VehicleCollisionRole::FrontLeftWheel},
            NamedWheelRole{"FRSurf", VehicleCollisionRole::FrontRightWheel},
            NamedWheelRole{"RRSurf", VehicleCollisionRole::RearRightWheel},
            NamedWheelRole{"RLSurf", VehicleCollisionRole::RearLeftWheel},
    };
    for (std::size_t wheelIndex = 0u;
         wheelIndex < SurfaceRoles.size();
         ++wheelIndex) {
        if (name == SurfaceRoles[wheelIndex].name) {
            return DefaultVehicleWheelSurface{
                    wheelIndex,
                    VehicleWheelSurfaceIdForIndex(wheelIndex),
                    SurfaceRoles[wheelIndex].role,
            };
        }
    }
    return std::nullopt;
}

std::optional<VehicleCollisionRole> CollisionRoleForTreeName(
        const char *name) {
    if (name == nullptr) {
        return std::nullopt;
    }
    const std::optional<DefaultVehicleWheelSurface> wheel =
            WheelSurfaceForTreeName(name);
    return wheel.has_value()
            ? std::optional<VehicleCollisionRole>(wheel->collisionRole)
            : std::nullopt;
}

bool IsBodyCollisionTreeName(const char *name) {
    if (name == nullptr) {
        return false;
    }
    const std::string_view value(name);
    return value.rfind("BodySurf", 0u) == 0u ||
           value.rfind("Sphere", 0u) == 0u;
}

bool IsVehicleCollisionTreeName(const char *name) {
    return CollisionRoleForTreeName(name).has_value() ||
           IsBodyCollisionTreeName(name);
}

std::optional<std::size_t> SelectedParentIndex(
        const CPlugTree &tree,
        const std::vector<CPlugTree *> &selectedTrees) {
    for (CPlugTree *parent = tree.ParentTree();
         parent != nullptr;
         parent = parent->ParentTree()) {
        for (std::size_t index = 0u; index < selectedTrees.size(); index++) {
            if (selectedTrees[index] == parent) {
                return index;
            }
        }
    }
    return std::nullopt;
}

bool AddTreeDefinition(
        const CGameCtnReplayStaticSolidArchiveNamedTree &namedTree,
        CPlugTree *collisionRoot,
        const std::vector<CPlugTree *> &selectedTrees,
        ReplayVehicleSolidDefinition &definitions) {
    const std::optional<DefaultVehicleWheelSurface> wheelSurface =
            WheelSurfaceForTreeName(namedTree.Name());
    const std::optional<VehicleCollisionRole> collisionRole =
            CollisionRoleForTreeName(namedTree.Name());
    const bool isBody = IsBodyCollisionTreeName(namedTree.Name());
    if (!collisionRole.has_value() && !isBody) {
        return true;
    }
    if (!namedTree.HasSurfaceGeometry()) {
        return false;
    }

    const CGameCtnReplayStaticSolidArchiveSurfaceGeometryDefinition *geom =
            namedTree.SurfaceGeom();
    if (collisionRoot == nullptr || namedTree.Name() == nullptr ||
        geom == nullptr) {
        return false;
    }

    const std::uint16_t materialId = geom->MaterialId();
    if (materialId >= EPlugSurfaceMaterialId_Count) {
        return false;
    }

    const CMwId id = CMwId::CreateFromLocalName(namedTree.Name());
    CPlugTree *assembled = collisionRoot->GetPlugFromId(id);
    if (assembled == nullptr) {
        return false;
    }
    const std::optional<std::size_t> parentShapeIndex =
            SelectedParentIndex(*assembled, selectedTrees);
    CPlugTree *shapeParent = parentShapeIndex.has_value()
            ? selectedTrees[*parentShapeIndex]
            : nullptr;
    GmIso4 collisionPose;
    assembled->GetThisToRootTransfo(collisionPose, 1, shapeParent);
    GmIso4 rootPose;
    assembled->GetThisToRootTransfo(rootPose, 1, nullptr);

    if (assembled->Surface() != nullptr &&
        assembled->Surface()->GeometryNode() != nullptr) {
        assembled->Surface()->GeometryNode()->SetBounds(geom->BoundingBox());
    }

    VehicleCollisionShapeDefinition shape{
            geom->SurfType(),
            collisionPose,
            geom->BoundingBox(),
            GmLocalMaterialIndex::FromIndex(materialId),
            static_cast<EPlugSurfaceMaterialId>(materialId),
    };
    if ((isBody && !definitions.collisionModel.AddBodyShape(
                           shape, parentShapeIndex)) ||
        (collisionRole.has_value() &&
         !definitions.collisionModel.SetWheelShape(
                 *collisionRole,
                 std::move(shape),
                 parentShapeIndex))) {
        return false;
    }

    if (!wheelSurface.has_value()) {
        return true;
    }
    if (wheelSurface->wheelIndex >= definitions.wheels.size() ||
        definitions.wheels[wheelSurface->wheelIndex].has_value()) {
        return false;
    }

    VehicleWheelDefinition wheel;
    wheel.surfaceId = wheelSurface->surfaceId;
    wheel.rollingRadius = geom->BoundingBox().halfExtents.y;
    wheel.restSurfacePose = rootPose;
    wheel.forceApplicationPoint = wheel.restSurfacePose.Translation();
    wheel.initialSurfacePoint = wheel.forceApplicationPoint;
    wheel.collisionRole = wheelSurface->collisionRole;
    definitions.wheels[wheelSurface->wheelIndex] = std::move(wheel);
    return true;
}

// The box that TMUnlimiter keeps of a car: around the boxes of its parts that
// can be touched, each one as it is stored, without the places of the parts it
// belongs to. The part they all belong to holds what is drawn as well.
void AddPartBoxes(const CPlugTree &tree, GmBoxAligned &box) {
    if (!tree.State().collisionEnabled) return;
    if ((tree.UsesLocation() || tree.Surface() != nullptr) &&
        tree.Box().halfExtents.x >= 0.0f) {
        box.AddValidPlugTreeBox(tree.Box());
    }
    for (unsigned long index = 0u; index < tree.GetChildCount(); ++index) {
        AddPartBoxes(*tree.GetChild(index), box);
    }
}

bool ExtractWheelDefinitions(
        const StaticSolidArchiveLoadSession &archive,
        CPlugTree *collisionRoot,
        ReplayVehicleSolidDefinition &definitions) {
    const StaticSolidArchiveId payload =
            StaticSolidArchiveId::FromIndex(0u);
    const CGameCtnReplayStaticSolidArchiveGraph &graph =
            archive.ArchiveGraph();
    std::vector<CPlugTree *> selectedTrees;
    try {
        if (!graph.ForEachNamedTree(
                    payload,
                    [&](const CGameCtnReplayStaticSolidArchiveNamedTree
                                &namedTree) {
                        if (!IsVehicleCollisionTreeName(namedTree.Name())) {
                            return true;
                        }
                        const CMwId id =
                                CMwId::CreateFromLocalName(namedTree.Name());
                        CPlugTree *tree = collisionRoot != nullptr
                                ? collisionRoot->GetPlugFromId(id)
                                : nullptr;
                        if (tree == nullptr) {
                            return false;
                        }
                        selectedTrees.push_back(tree);
                        return true;
                    })) {
            return false;
        }
    } catch (const std::bad_alloc &) {
        return false;
    }
    if (!graph.ForEachNamedTree(
                payload,
                [&](const CGameCtnReplayStaticSolidArchiveNamedTree
                            &namedTree) {
                    return AddTreeDefinition(
                            namedTree,
                            collisionRoot,
                            selectedTrees,
                            definitions);
                })) {
        return false;
    }
    // The shapes have their boxes now, so those of the parts are right.
    collisionRoot->UpdateBoundingBox(0);
    GmBoxAligned box;
    box.halfExtents.x = -1.0f;
    AddPartBoxes(*collisionRoot, box);
    definitions.collisionModel.SetSolidBox(box);
    return definitions.IsComplete();
}

}  // namespace

std::optional<ReplayVehicleSolidDefinition>
DefaultVehicleSolidArchive::LoadFromPack(
        CPlugFilePack &pack) {
    std::optional<InstalledVehicleAssetGraph> assets =
            InstalledVehicleAssetGraph::ResolveFromPack(pack);
    return assets.has_value()
            ? LoadFromPack(pack, *assets)
            : std::nullopt;
}

std::optional<ReplayVehicleSolidDefinition>
DefaultVehicleSolidArchive::LoadFromPack(
        CPlugFilePack &pack,
        const InstalledVehicleAssetGraph &assets) {
    if (!assets.IsComplete()) {
        return std::nullopt;
    }
    const CPlugFileFidContainer_SFileDesc *file =
            pack.FindFileDescByPath(assets.solid.selectedPath.c_str());
    if (file == nullptr) {
        return std::nullopt;
    }

    StaticSolidArchiveLoadSession archive;
    if (!archive.InstallPackSource(pack)) {
        return std::nullopt;
    }

    CGameCtnReplayStaticSolidDecodedPayload decodedPayload;
    CGameCtnReplayStaticSolidArchiveDecodeStats stats;
    if (!archive.DecodePackFilePayloadWithStreamFeedback(
            pack,
            *file,
            0u,
            1u,
            assets.solid.logicalPath.c_str(),
            assets.solid.selectedPath.c_str(),
            &decodedPayload,
            &stats) ||
        !decodedPayload.IsReady() ||
        decodedPayload.ByteCount() != file->uncompressedSize) {
        return std::nullopt;
    }

    StaticSolidArchiveAssembler assembler;
    if (!assembler.Assemble(archive.ArchiveGraph(), archive)) {
        return std::nullopt;
    }
    CPlugTree *collisionRoot =
            assembler.CollisionRoot(StaticSolidArchiveId::FromIndex(0u));
    if (collisionRoot == nullptr) {
        return std::nullopt;
    }

    ReplayVehicleSolidDefinition definitions;
    if (!ExtractWheelDefinitions(archive, collisionRoot, definitions)) {
        return std::nullopt;
    }
    return std::optional<ReplayVehicleSolidDefinition>(
            std::move(definitions));
}
