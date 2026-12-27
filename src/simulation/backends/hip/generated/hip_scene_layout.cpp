// Generated from src/simulation/backends/cuda/cuda_scene_layout.cpp by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
#include "simulation/backends/hip/generated/hip_scene_layout.h"
#include "simulation/backends/hip/generated/hip_clear_padding.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <unordered_set>
#include <utility>

#include "engine/physics/collision/static_surface_placement.h"
#include "engine/game/race_script_plan.h"
#include "engine/scene/plug_solid.h"
#include "engine/scene/replay_static_scene_corpuses.h"

namespace forevervalidator::simulation {
namespace {

class Hash {
public:
    template<typename T>
    void Add(const T &value) {
        const auto *bytes =
                reinterpret_cast<const unsigned char *>(&value);
        for (std::size_t index = 0u; index < sizeof(value); ++index) {
            value_ ^= bytes[index];
            value_ *= 1099511628211ull;
        }
    }

    template<typename T>
    void Add(const std::vector<T> &values) {
        Add(values.size());
        for (const T &value : values) {
            Add(value);
        }
    }

    std::uint64_t Value() const noexcept { return value_; }

private:
    std::uint64_t value_ = 1469598103934665603ull;
};

CHmsItem::Properties DefaultStaticProperties() {
    CHmsItem item;
    item.ApplyBlockMobilDefaults();
    return item.GetProperties();
}

bool WouldOverflow(std::size_t current,
                   std::size_t additional,
                   std::uint32_t maximum) {
    return current > maximum || additional > maximum - current;
}

enum class AccelerationPartition {
    Overlapping,
    Below,
    Above,
};

GmBoxAligned AccelerationSpanBounds(
        const HipHostScene &scene,
        const std::vector<std::uint32_t> &surfaces) {
    GmBoxAligned bounds =
            scene.surfaces[surfaces.front()].worldBounds;
    for (std::size_t index = 1u; index < surfaces.size(); ++index) {
        bounds.Union(
                scene.surfaces[surfaces[index]].worldBounds);
    }
    return bounds;
}

AccelerationPartition PartitionAccelerationSurface(
        const HipSceneSurface &surface,
        GmAxis axis,
        float splitPlane) {
    const float center = surface.worldBounds.center.Component(axis);
    const float halfExtent =
            surface.worldBounds.halfExtents.Component(axis);
    if (center + halfExtent <= splitPlane) {
        return AccelerationPartition::Below;
    }
    if (center - halfExtent >= splitPlane) {
        return AccelerationPartition::Above;
    }
    return AccelerationPartition::Overlapping;
}

void ExtractAccelerationPartition(
        std::vector<std::uint32_t> &remaining,
        std::vector<AccelerationPartition> &partitions,
        AccelerationPartition selectedPartition,
        std::vector<std::uint32_t> &selected) {
    selected.clear();
    std::size_t index = 0u;
    while (index < remaining.size()) {
        if (partitions[index] != selectedPartition) {
            ++index;
            continue;
        }
        selected.push_back(remaining[index]);
        remaining[index] = remaining.back();
        partitions[index] = partitions.back();
        remaining.pop_back();
        partitions.pop_back();
    }
}

bool AccelerationShouldSplit(
        const GmBoxAligned &bounds,
        std::uint32_t count) {
    if (count <= 1u) return false;
    const float extentSquared =
            bounds.halfExtents.x * bounds.halfExtents.x +
            bounds.halfExtents.y * bounds.halfExtents.y +
            bounds.halfExtents.z * bounds.halfExtents.z;
    return extentSquared != 0.0f;
}

bool AppendAccelerationLeaf(
        HipHostScene &scene,
        std::uint32_t surface,
        const HipSceneBuildLimits &limits) {
    if (scene.accelerationCells.size() >=
        limits.maximumAccelerationCells) {
        return false;
    }
    HipSceneAccelerationCell cell;
    cell.bounds = scene.surfaces[surface].worldBounds;
    cell.surfaceIndex = surface;
    ClearPadding(cell);
    scene.accelerationCells.push_back(cell);
    return true;
}

bool AppendAccelerationBranch(
        HipHostScene &scene,
        const GmBoxAligned &bounds,
        const HipSceneBuildLimits &limits,
        std::uint32_t *index) {
    if (index == nullptr ||
        scene.accelerationCells.size() >=
                limits.maximumAccelerationCells) {
        return false;
    }
    *index = static_cast<std::uint32_t>(
            scene.accelerationCells.size());
    HipSceneAccelerationCell cell;
    cell.bounds = bounds;
    ClearPadding(cell);
    scene.accelerationCells.push_back(cell);
    return true;
}

bool BuildAccelerationRecurse(
        HipHostScene &scene,
        const std::vector<std::uint32_t> &source,
        const HipSceneBuildLimits &limits,
        std::uint32_t branchIndex,
        std::uint32_t *emittedCount) {
    if (emittedCount == nullptr) return false;
    if (source.empty()) {
        *emittedCount = 0u;
        return true;
    }
    const GmBoxAligned span =
            AccelerationSpanBounds(scene, source);
    scene.accelerationCells[branchIndex].bounds = span;
    if (!AccelerationShouldSplit(
                span, static_cast<std::uint32_t>(source.size()))) {
        for (std::uint32_t surface : source) {
            if (!AppendAccelerationLeaf(scene, surface, limits)) {
                return false;
            }
        }
        *emittedCount =
                static_cast<std::uint32_t>(source.size()) + 1u;
        return true;
    }

    const GmAxis axis = span.LongestAxis();
    const float splitPlane = span.center.Component(axis);
    std::vector<std::uint32_t> remaining = source;
    std::vector<AccelerationPartition> partitions;
    partitions.reserve(source.size());
    for (std::uint32_t surface : source) {
        partitions.push_back(PartitionAccelerationSurface(
                scene.surfaces[surface], axis, splitPlane));
    }

    const std::size_t originalCount = remaining.size();
    std::vector<std::uint32_t> selected;
    std::uint32_t total = 1u;
    for (AccelerationPartition partition :
         {AccelerationPartition::Below,
          AccelerationPartition::Above}) {
        ExtractAccelerationPartition(
                remaining, partitions, partition, selected);
        if (selected.size() == 1u) {
            if (!AppendAccelerationLeaf(
                        scene, selected.front(), limits)) {
                return false;
            }
            ++total;
        } else if (selected.size() > 1u) {
            std::uint32_t childIndex = 0u;
            if (!AppendAccelerationBranch(
                        scene,
                        AccelerationSpanBounds(scene, selected),
                        limits, &childIndex)) {
                return false;
            }
            std::uint32_t childCount = 0u;
            if (!BuildAccelerationRecurse(
                        scene, selected, limits, childIndex,
                        &childCount)) {
                return false;
            }
            scene.accelerationCells[childIndex].
                    subtreeEntryCount = childCount;
            total += childCount;
        }
    }

    if (remaining.size() != originalCount &&
        remaining.size() > 1u) {
        std::uint32_t childIndex = 0u;
        if (!AppendAccelerationBranch(
                    scene,
                    AccelerationSpanBounds(scene, remaining),
                    limits, &childIndex)) {
            return false;
        }
        std::uint32_t childCount = 0u;
        if (!BuildAccelerationRecurse(
                    scene, remaining, limits, childIndex,
                    &childCount)) {
            return false;
        }
        scene.accelerationCells[childIndex].
                subtreeEntryCount = childCount;
        total += childCount;
    } else {
        for (std::uint32_t surface : remaining) {
            if (!AppendAccelerationLeaf(scene, surface, limits)) {
                return false;
            }
        }
        total += static_cast<std::uint32_t>(remaining.size());
    }
    *emittedCount = total;
    return true;
}

// A box around every place a mover carries a surface through. `rest` is the
// surface's box from where the mover is, so `reach` is how far it gets from
// the corner of the block that the block turns around.
GmBoxAligned SweptBounds(const HipSceneMover &mover,
                         const std::vector<tmunlimiter_motion::Key> &keys,
                         const GmBoxAligned &rest) {
    GmBoxAligned swept;
    swept.SetMult(rest, mover.blockLocation);
    const auto component = [](float center, float extent) {
        return std::fabs(center) + extent;
    };
    const float x = component(rest.center.x, rest.halfExtents.x);
    const float y = component(rest.center.y, rest.halfExtents.y);
    const float z = component(rest.center.z, rest.halfExtents.z);
    const float reach = std::sqrt(x * x + y * y + z * z);
    tmunlimiter_motion::Key previous;
    for (const tmunlimiter_motion::Key &key : keys) {
        const bool turns = key.angles.x != previous.angles.x ||
                key.angles.y != previous.angles.y ||
                key.angles.z != previous.angles.z;
        for (const tmunlimiter_motion::Key &end : {previous, key}) {
            // Where the block is when it stands at this key.
            const std::vector<tmunlimiter_motion::Key> standing{
                    {0u, end.position, end.angles},
                    {1u, end.position, end.angles}};
            const GmIso4 location = TMUnlimiterMovedLocation(
                    standing, TMUnlimiterMotion::Wave::SawUp,
                    mover.blockLocation, 0u);
            GmBoxAligned bounds;
            if (turns) {
                bounds.center = location.translation;
                bounds.halfExtents = {reach, reach, reach};
            } else {
                bounds.SetMult(rest, location);
            }
            swept.Union(bounds);
        }
        previous = key;
    }
    const auto outwards = [](float center, float extent) {
        return extent + 1.0e-5f * (1.0f + std::fabs(center) + extent);
    };
    swept.halfExtents = {
            outwards(swept.center.x, swept.halfExtents.x),
            outwards(swept.center.y, swept.halfExtents.y),
            outwards(swept.center.z, swept.halfExtents.z),
    };
    return swept;
}

// The group's fixed corpora whose item is not static (the Stadium's flags and
// blocks that move).
// The CPU keeps them out of the group's static tree and tests them as pairs,
// before that tree: here each is a branch over its surfaces, in the order
// they were flattened, ahead of the static root.
bool AppendPairCorpora(
        HipHostScene &scene,
        const HipSceneBuildLimits &limits,
        std::uint32_t group) {
    for (std::uint32_t index = 0u; index < scene.surfaces.size();) {
        const std::uint32_t actorIndex =
                scene.surfaces[index].actorIndex;
        const CHmsItem::Properties &item =
                scene.actors[actorIndex].itemProperties;
        const bool pair = !item.collisionStatic &&
                static_cast<std::uint32_t>(item.collisionGroup) ==
                        group;
        std::vector<std::uint32_t> surfaces;
        for (; index < scene.surfaces.size() &&
               scene.surfaces[index].actorIndex == actorIndex;
             ++index) {
            if (pair && scene.surfaces[index].
                                allowsStaticCollisionRecordAppend) {
                surfaces.push_back(index);
            }
        }
        if (surfaces.empty()) continue;
        GmBoxAligned bounds =
                AccelerationSpanBounds(scene, surfaces);
        // Rounded outwards: only the surfaces' own boxes decide.
        const auto outwards = [](float center, float extent) {
            return extent + 1.0e-6f * (std::fabs(center) + extent);
        };
        bounds.halfExtents = {
                outwards(bounds.center.x, bounds.halfExtents.x),
                outwards(bounds.center.y, bounds.halfExtents.y),
                outwards(bounds.center.z, bounds.halfExtents.z),
        };
        std::uint32_t branch = 0u;
        if (!AppendAccelerationBranch(
                    scene, bounds, limits, &branch)) {
            return false;
        }
        for (std::uint32_t surface : surfaces) {
            if (!AppendAccelerationLeaf(scene, surface, limits)) {
                return false;
            }
        }
        scene.accelerationCells[branch].subtreeEntryCount =
                static_cast<std::uint32_t>(surfaces.size()) + 1u;
    }
    return true;
}

bool BuildAcceleration(
        HipHostScene &scene,
        const HipSceneBuildLimits &limits) {
    for (std::uint32_t group = 1u; group <= 5u; ++group) {
        std::vector<std::uint32_t> surfaces;
        for (std::uint32_t index = 0u;
             index < scene.surfaces.size(); ++index) {
            const HipSceneSurface &surface =
                    scene.surfaces[index];
            const HipSceneActor &actor =
                    scene.actors[surface.actorIndex];
            if (actor.itemProperties.collisionStatic &&
                surface.allowsStaticCollisionRecordAppend &&
                static_cast<std::uint32_t>(
                        actor.itemProperties.collisionGroup) ==
                        group) {
                surfaces.push_back(index);
            }
        }
        HipSceneAccelerationRange &range =
                scene.accelerationGroups[group - 1u];
        range.firstCell = static_cast<std::uint32_t>(
                scene.accelerationCells.size());
        if (!AppendPairCorpora(scene, limits, group)) return false;
        std::uint32_t root = 0u;
        if (!AppendAccelerationBranch(
                    scene, {}, limits, &root)) {
            return false;
        }
        if (!surfaces.empty()) {
            std::uint32_t count = 0u;
            if (!BuildAccelerationRecurse(
                        scene, surfaces, limits, root, &count)) {
                return false;
            }
            scene.accelerationCells[root].subtreeEntryCount =
                    count;
        }
        range.cellCount = static_cast<std::uint32_t>(
                scene.accelerationCells.size()) -
                range.firstCell;
    }
    return true;
}

struct Builder {
    HipHostScene &output;
    const HipSceneBuildLimits &limits;
    const CHmsItem::Properties defaultProperties =
            DefaultStaticProperties();
    std::uint32_t checkpointSlot = 0u;
    // The model that is being added, when it moves.
    std::uint32_t mover = HipSceneSurfaceMotion::Still;
    std::vector<tmunlimiter_motion::Key> keys;
    std::vector<GmIso4> links;
    // The map's, or null.
    const RaceScriptPlan *scripts = nullptr;
    bool scriptsMoveIt = false;
    std::unordered_set<std::uint32_t> mainBodies;

    // What scripts may do to the model that is being added.
    HipSceneBuildResult AddBlock(const StaticSceneModel &model,
                                  CPlugTree *tree) {
        scriptsMoveIt = false;
        if (scripts == nullptr) return HipSceneBuildResult::Success;
        const std::optional<std::uint32_t> placement =
                model.Provenance().blockInstanceId;
        HipSceneActorBlock block;
        if (placement.has_value()) {
            block.placement = *placement;
            // The first one, as in ReplayStaticCorpusCollection::MainBody.
            block.isMainBody =
                    model.Provenance().componentIndex == 0u &&
                                    (model.Purpose() ==
                                             StaticScenePurpose::PlacedBlock ||
                                     model.Purpose() ==
                                             StaticScenePurpose::Clip) &&
                                    mainBodies.insert(*placement).second
                            ? 1u
                            : 0u;
        } else if (model.Purpose() != StaticScenePurpose::Decoration &&
                   model.Purpose() != StaticScenePurpose::Environment) {
            block.placement = HipSceneActorBlock::Unlisted;
        }
        output.actorBlocks.push_back(block);
        if (block.isMainBody == 0u || tree == nullptr ||
            !RaceScriptsChangeBlock(*scripts, block.placement)) {
            return HipSceneBuildResult::Success;
        }
        scriptsMoveIt = model.Mover().has_value();
        // Only what the zone takes in on the CPU can collide later
        // (ReplayStaticCorpusCollection::LetCollide).
        if (model.CollisionCanReturn()) {
            SetSurfaceCollision(*tree, true);
        } else if (scriptsMoveIt) {
            // The zone looks at the tree of a moving body itself: off and on
            // again would turn on more than there was.
            const CollidingSurfaces colliding = CountCollidingSurfaces(*tree);
            if (colliding.count != 0u && colliding.count != colliding.all) {
                return HipSceneBuildResult::UnsupportedGeometry;
            }
        }
        return HipSceneBuildResult::Success;
    }

    void AddMover(const StaticSceneModel &model) {
        mover = HipSceneSurfaceMotion::Still;
        links.clear();
        if (!model.Mover().has_value()) {
            return;
        }
        if (output.movers.empty()) {
            output.surfaceMotions.resize(output.surfaces.size());
        }
        const TMUnlimiterMotion &motion = *model.Mover()->motion;
        keys = TMUnlimiterMotionKeys(motion);
        mover = static_cast<std::uint32_t>(output.movers.size());
        HipSceneMover record;
        record.blockLocation = model.Mover()->blockLocation;
        record.forwardLength = model.ForwardLength();
        record.wave = static_cast<std::uint32_t>(motion.wave);
        record.firstKey =
                static_cast<std::uint32_t>(output.motionKeys.size());
        record.keyCount = static_cast<std::uint32_t>(keys.size());
        output.movers.push_back(record);
        output.motionKeys.insert(
                output.motionKeys.end(), keys.begin(), keys.end());
    }

    void AddSurfaceMotion(HipSceneSurface &surface) {
        if (output.movers.empty()) {
            return;
        }
        HipSceneSurfaceMotion motion;
        if (mover != HipSceneSurfaceMotion::Still) {
            motion.mover = mover;
            motion.firstLink =
                    static_cast<std::uint32_t>(output.motionLinks.size());
            motion.linkCount = static_cast<std::uint32_t>(links.size());
            output.motionLinks.insert(
                    output.motionLinks.end(), links.begin(), links.end());
            GmIso4 rest = tmunlimiter_motion::Identity();
            for (const GmIso4 &link : links) {
                rest.SetMult(link, rest);
            }
            GmBoxAligned bounds;
            bounds.SetMult(surface.localBounds, rest);
            surface.worldBounds =
                    SweptBounds(output.movers[mover], keys, bounds);
            if (scriptsMoveIt) {
                // Anywhere.
                surface.worldBounds.halfExtents = {1.0e9f, 1.0e9f, 1.0e9f};
            }
        }
        output.surfaceMotions.push_back(motion);
    }

    HipSceneBuildResult AddMaterials(
            const CPlugSurface &surface,
            HipSceneSurface &record) {
        const std::uint32_t count = surface.MaterialCount();
        if (WouldOverflow(output.materials.size(), count,
                          limits.maximumMaterials)) {
            return HipSceneBuildResult::MaterialOverflow;
        }
        record.firstMaterial =
                static_cast<std::uint32_t>(output.materials.size());
        record.materialCount = count;
        for (std::uint32_t index = 0u; index < count; ++index) {
            output.materials.push_back(static_cast<std::uint32_t>(
                    surface.SurfaceMaterialIdFromLocalIndex(
                            GmLocalMaterialIndex::FromIndex(
                                    static_cast<std::uint16_t>(index)))));
        }
        return HipSceneBuildResult::Success;
    }

    HipSceneBuildResult AddMesh(
            const GmSurfMesh &mesh,
            HipSceneSurface &record) {
        if (WouldOverflow(output.vertices.size(), mesh.VertexCount(),
                          limits.maximumVertices)) {
            return HipSceneBuildResult::VertexOverflow;
        }
        if (WouldOverflow(output.triangles.size(), mesh.TriangleCount(),
                          limits.maximumTriangles)) {
            return HipSceneBuildResult::TriangleOverflow;
        }
        if (WouldOverflow(output.octreeCells.size(),
                          mesh.OctreeCellCount(),
                          limits.maximumOctreeCells)) {
            return HipSceneBuildResult::OctreeOverflow;
        }
        record.firstVertex =
                static_cast<std::uint32_t>(output.vertices.size());
        record.vertexCount = mesh.VertexCount();
        for (std::uint32_t index = 0u;
             index < mesh.VertexCount();
             ++index) {
            output.vertices.push_back(mesh.Vertex(index));
        }
        record.firstTriangle =
                static_cast<std::uint32_t>(output.triangles.size());
        record.triangleCount = mesh.TriangleCount();
        for (std::uint32_t index = 0u;
             index < mesh.TriangleCount();
             ++index) {
            const GmSurfMeshTriangle &source = mesh.Triangle(index);
            HipSceneTriangle triangle;
            triangle.normal = source.normal;
            triangle.planeDistance = source.planeDistance;
            std::copy(source.vertexIndex.begin(),
                      source.vertexIndex.end(),
                      triangle.vertexIndices);
            triangle.material = source.material;
            ClearPadding(triangle);
            output.triangles.push_back(triangle);
        }
        record.firstOctreeCell =
                static_cast<std::uint32_t>(output.octreeCells.size());
        record.octreeCellCount = mesh.OctreeCellCount();
        for (std::uint32_t index = 0u;
             index < mesh.OctreeCellCount();
             ++index) {
            const GmMeshOctreeCell &source = mesh.OctreeCell(index);
            HipSceneOctreeCell cell;
            cell.bounds = source.Bounds();
            cell.subtreeEntryCount = source.SubtreeEntryCount();
            cell.containsTriangle = source.ContainsTriangle();
            if (cell.containsTriangle) {
                cell.triangleIndex = source.TriangleIndex();
            }
            ClearPadding(cell);
            output.octreeCells.push_back(cell);
        }
        return HipSceneBuildResult::Success;
    }

    HipSceneBuildResult AddSurface(
            std::uint32_t actorIndex,
            const CPlugTree &tree,
            GmIso4 pose,
            const StaticTreePath &path,
            const std::optional<ScaledCorpusLocation> &scaled,
            bool collisionPathEnabled) {
        if (output.surfaces.size() >= limits.maximumSurfaces) {
            return HipSceneBuildResult::SurfaceOverflow;
        }
        const CPlugSurface *surface = tree.Surface();
        const GmSurf *geometry =
                surface != nullptr ? surface->Geometry() : nullptr;
        if (surface == nullptr || geometry == nullptr) {
            return HipSceneBuildResult::InvalidSource;
        }
        HipSceneSurface record;
        record.actorIndex = actorIndex;
        geometry->GetBoundingBox(record.localBounds);
        // The game tests the box the surface keeps, which TMUnlimiter leaves as
        // it was on some scaled shapes.
        if (surface->AllowsStaticCollisionRecordAppend()) {
            record.localBounds = surface->GeomBox();
        }
        record.worldBounds.SetMult(record.localBounds, pose);
        if (scaled.has_value()) {
            PlaceScaledSurface(*scaled, path, record.localBounds, pose,
                               record.worldBounds);
        }
        record.localToWorld = pose;
        record.worldToLocal.SetInverse(pose);
        record.primitiveMaterial = geometry->material;
        record.usesSphereContactBuffer =
                geometry->UsesSphereContactBuffer() != 0;
        record.allowsStaticCollisionRecordAppend =
                collisionPathEnabled &&
                surface->AllowsStaticCollisionRecordAppend() != 0;
        HipSceneBuildResult result = AddMaterials(*surface, record);
        if (result != HipSceneBuildResult::Success) {
            return result;
        }
        if (const auto *sphere =
                    dynamic_cast<const GmSurfSphere *>(geometry)) {
            record.type = static_cast<std::uint32_t>(
                    GmSurf::EGmSurfType::Sphere);
            record.sphereRadius = sphere->radius;
        } else if (const auto *ellipsoid =
                           dynamic_cast<const GmSurfEllipsoid *>(
                                   geometry)) {
            record.type = static_cast<std::uint32_t>(
                    GmSurf::EGmSurfType::Ellipsoid);
            record.ellipsoidRadii = ellipsoid->radii;
        } else if (const auto *box =
                           dynamic_cast<const GmSurfBox *>(geometry)) {
            record.type = static_cast<std::uint32_t>(
                    GmSurf::EGmSurfType::Box);
            record.boxCenter = box->center;
            record.boxHalfExtents = box->halfExtents;
        } else if (const auto *polygon =
                           dynamic_cast<const GmSurfPolygon *>(
                                   geometry)) {
            record.type = static_cast<std::uint32_t>(
                    GmSurf::EGmSurfType::Polygon);
            std::copy(polygon->vertices.begin(),
                      polygon->vertices.end(),
                      record.polygonVertices);
            record.polygonVertexCount = polygon->vertexCount;
            record.polygonNormal = polygon->normal;
            record.polygonBackSide = polygon->backSide;
        } else if (const auto *mesh =
                           dynamic_cast<const GmSurfMesh *>(geometry)) {
            record.type = static_cast<std::uint32_t>(
                    GmSurf::EGmSurfType::Mesh);
            result = AddMesh(*mesh, record);
            if (result != HipSceneBuildResult::Success) {
                return result;
            }
        } else {
            return HipSceneBuildResult::UnsupportedGeometry;
        }
        AddSurfaceMotion(record);
        if (scripts != nullptr) {
            const CMwId *id = tree.MwGetId();
            const char *name = id != nullptr ? id->GetString() : nullptr;
            if (output.names.empty()) output.names.push_back(0u);
            output.surfaceNames.push_back(
                    name == nullptr || *name == 0
                            ? 0u
                            : static_cast<std::uint32_t>(output.names.size()));
            if (output.surfaceNames.back() != 0u) {
                output.names.insert(output.names.end(), name,
                                    name + std::strlen(name) + 1u);
            }
        }
        ClearPadding(record);
        output.surfaces.push_back(record);
        return HipSceneBuildResult::Success;
    }

    HipSceneBuildResult AddTree(
            std::uint32_t actorIndex,
            const CPlugTree &tree,
            const GmIso4 &parentPose,
            const StaticTreePath *parents,
            const std::optional<ScaledCorpusLocation> &scaled,
            bool parentCollisionPathEnabled) {
        const StaticTreePath path{&tree, parents};
        GmIso4 pose;
        tree.ComposeCollisionIso(parentPose, pose);
        const bool collisionPathEnabled =
                parentCollisionPathEnabled &&
                tree.HasWorldBox() != 0;
        const bool linked = mover != HipSceneSurfaceMotion::Still &&
                tree.HasLocalTransform() != 0;
        if (linked) {
            links.push_back(tree.LocalIso());
        }
        const auto addSurface = [&] {
            const CPlugSurface *surface = tree.Surface();
            return !tree.AllowsSurfaceCollision() || surface == nullptr ||
                                   surface->Geometry() == nullptr
                    ? HipSceneBuildResult::Success
                    : AddSurface(actorIndex, tree, pose, path, scaled,
                                 collisionPathEnabled);
        };
        // The zone tests a static body's surfaces from the leaves on, and a
        // pair of bodies from the root on.
        const bool leavesFirst =
                output.actors[actorIndex].itemProperties.collisionStatic;
        if (!leavesFirst) {
            const HipSceneBuildResult result = addSurface();
            if (result != HipSceneBuildResult::Success) {
                return result;
            }
        }
        for (std::uint32_t index = 0u;
             index < tree.GetChildCount();
             ++index) {
            const CPlugTree *child = tree.GetChild(index);
            if (child == nullptr) {
                continue;
            }
            const HipSceneBuildResult result =
                    AddTree(actorIndex, *child, pose, &path, scaled,
                            collisionPathEnabled);
            if (result != HipSceneBuildResult::Success) {
                return result;
            }
        }
        if (leavesFirst) {
            const HipSceneBuildResult result = addSurface();
            if (result != HipSceneBuildResult::Success) {
                return result;
            }
        }
        if (linked) {
            links.pop_back();
        }
        return HipSceneBuildResult::Success;
    }

    HipSceneBuildResult AddModel(
            const StaticSceneModel &model,
            std::uint32_t installationOrder) {
        if (output.actors.size() >= limits.maximumActors) {
            return HipSceneBuildResult::ActorOverflow;
        }
        HipSceneActor actor;
        actor.worldPose = model.WorldIso();
        actor.boostAxis = model.BoostAxis();
        actor.itemProperties =
                model.ItemProperties().value_or(defaultProperties);
        if (model.Purpose() == StaticScenePurpose::CheckpointTrigger) {
            actor.itemProperties.collisionStatic = true;
        }
        if (model.Mover().has_value()) {
            actor.itemProperties.collisionStatic = false;
        }
        actor.installationOrder = installationOrder;
        actor.purpose = static_cast<std::uint32_t>(model.Purpose());
        if (model.CheckpointIdentity().has_value()) {
            const auto &identity = *model.CheckpointIdentity();
            actor.hasCheckpoint = true;
            actor.checkpointRole =
                    static_cast<std::uint32_t>(identity.raceRole);
            actor.raceBlockId = identity.raceBlockId;
            actor.respawnUsesCurrentTransform =
                    identity.respawnUsesCurrentTransform;
            if (identity.raceRole == BlockRaceRole::Checkpoint) {
                if (checkpointSlot >= limits.maximumCheckpoints) {
                    return HipSceneBuildResult::CheckpointOverflow;
                }
                actor.checkpointSlot = checkpointSlot++;
            }
        }
        if (model.CheckpointSpawnIso().has_value()) {
            actor.hasCheckpointSpawn = true;
            actor.checkpointSpawn = *model.CheckpointSpawnIso();
        }
        const std::uint32_t actorIndex =
                static_cast<std::uint32_t>(output.actors.size());
        ClearPadding(actor);
        output.actors.push_back(actor);
        CMwNodRef<CPlugSolid> solid = model.Prototype().CreateInstance();
        if (!solid) {
            return HipSceneBuildResult::PrototypeConstructionFailed;
        }
        CPlugTree *tree = solid->CollisionTree();
        const HipSceneBuildResult block = AddBlock(model, tree);
        if (block != HipSceneBuildResult::Success) {
            return block;
        }
        if (tree == nullptr) {
            return HipSceneBuildResult::Success;
        }
        if (model.Purpose() == StaticScenePurpose::CheckpointTrigger &&
            model.CheckpointIdentity().has_value()) {
            // The race turns its triggers' collision on
            // (ReplayStaticCorpusBody::MarkCollisionTreeAsTrigger); the model
            // of a checkpoint may come with it off.
            tree->SetCollisionEnabled(true);
        }
        AddMover(model);
        // Only a static body's surfaces go elsewhere than its location.
        const std::optional<ScaledCorpusLocation> scaled =
                actor.itemProperties.collisionStatic
                        ? model.ScaledLocation()
                        : std::nullopt;
        return AddTree(actorIndex, *tree,
                       scaled.has_value() ? scaled->location
                                          : model.WorldIso(),
                       nullptr, scaled, true);
    }
};

std::uint64_t ComputeHash(const HipHostScene &scene) {
    Hash hash;
    hash.Add(scene.schemaVersion);
    hash.Add(scene.actors);
    hash.Add(scene.surfaces);
    hash.Add(scene.materials);
    hash.Add(scene.vertices);
    hash.Add(scene.triangles);
    hash.Add(scene.octreeCells);
    hash.Add(scene.accelerationGroups);
    hash.Add(scene.accelerationCells);
    if (!scene.movers.empty()) {
        hash.Add(scene.movers);
        hash.Add(scene.motionKeys);
        hash.Add(scene.surfaceMotions);
        hash.Add(scene.motionLinks);
    }
    if (!scene.actorBlocks.empty()) {
        hash.Add(scene.actorBlocks);
        hash.Add(scene.surfaceNames);
        hash.Add(scene.names);
    }
    return hash.Value();
}

}  // namespace

void HipHostScene::Clear() noexcept {
    schemaVersion = SchemaVersion;
    deterministicHash = 0u;
    actors.clear();
    surfaces.clear();
    materials.clear();
    vertices.clear();
    triangles.clear();
    octreeCells.clear();
    accelerationGroups = {};
    accelerationCells.clear();
    movers.clear();
    motionKeys.clear();
    surfaceMotions.clear();
    motionLinks.clear();
    actorBlocks.clear();
    surfaceNames.clear();
    names.clear();
}

bool HipHostScene::Valid(
        const HipSceneBuildLimits &limits) const noexcept {
    if (schemaVersion != SchemaVersion ||
        actors.size() > limits.maximumActors ||
        surfaces.size() > limits.maximumSurfaces ||
        materials.size() > limits.maximumMaterials ||
        vertices.size() > limits.maximumVertices ||
        triangles.size() > limits.maximumTriangles ||
        octreeCells.size() > limits.maximumOctreeCells ||
        accelerationCells.size() >
                limits.maximumAccelerationCells) {
        return false;
    }
    for (const HipSceneAccelerationRange &range :
         accelerationGroups) {
        if (range.firstCell > accelerationCells.size() ||
            range.cellCount >
                    accelerationCells.size() - range.firstCell ||
            range.cellCount == 0u) {
            return false;
        }
    }
    for (const HipSceneAccelerationCell &cell :
         accelerationCells) {
        if (cell.surfaceIndex != UINT32_MAX &&
            cell.surfaceIndex >= surfaces.size()) {
            return false;
        }
    }
    for (const HipSceneSurface &surface : surfaces) {
        if (surface.actorIndex >= actors.size() ||
            surface.firstMaterial > materials.size() ||
            surface.materialCount >
                    materials.size() - surface.firstMaterial ||
            surface.firstVertex > vertices.size() ||
            surface.vertexCount >
                    vertices.size() - surface.firstVertex ||
            surface.firstTriangle > triangles.size() ||
            surface.triangleCount >
                    triangles.size() - surface.firstTriangle ||
            surface.firstOctreeCell > octreeCells.size() ||
            surface.octreeCellCount >
                    octreeCells.size() - surface.firstOctreeCell) {
            return false;
        }
    }
    if (surfaceMotions.size() != (movers.empty() ? 0u : surfaces.size())) {
        return false;
    }
    for (const HipSceneMover &mover : movers) {
        if (mover.firstKey > motionKeys.size() ||
            mover.keyCount > motionKeys.size() - mover.firstKey) {
            return false;
        }
    }
    for (const HipSceneSurfaceMotion &motion : surfaceMotions) {
        if (motion.mover != HipSceneSurfaceMotion::Still &&
            (motion.mover >= movers.size() ||
             motion.firstLink > motionLinks.size() ||
             motion.linkCount > motionLinks.size() - motion.firstLink)) {
            return false;
        }
    }
    if (!actorBlocks.empty() && (actorBlocks.size() != actors.size() ||
                                 surfaceNames.size() != surfaces.size())) {
        return false;
    }
    return deterministicHash == ComputeHash(*this);
}

HipSceneBuildResult BuildHipHostScene(
        const StaticSceneModelCollection &source,
        HipHostScene *destination,
        const HipSceneBuildLimits &limits,
        const RaceScriptPlan *scripts) noexcept {
    if (destination == nullptr || !source.IsComplete() ||
        source.Empty()) {
        return HipSceneBuildResult::InvalidSource;
    }
    try {
        HipHostScene result;
        result.actors.reserve(std::min<std::size_t>(
                source.Models().size(), limits.maximumActors));
        Builder builder{result, limits};
        builder.scripts = scripts;
        for (std::uint32_t index = 0u;
             index < source.Models().size();
             ++index) {
            const HipSceneBuildResult status =
                    builder.AddModel(source.Models()[index], index);
            if (status != HipSceneBuildResult::Success) {
                return status;
            }
        }
        if (!BuildAcceleration(result, limits)) {
            return HipSceneBuildResult::AccelerationOverflow;
        }
        result.deterministicHash = ComputeHash(result);
        if (!result.Valid(limits)) {
            return HipSceneBuildResult::InvalidSource;
        }
        *destination = std::move(result);
        return HipSceneBuildResult::Success;
    } catch (const std::bad_alloc &) {
        return HipSceneBuildResult::AllocationFailed;
    }
}

const char *HipSceneBuildResultName(
        HipSceneBuildResult result) noexcept {
    switch (result) {
    case HipSceneBuildResult::Success: return "success";
    case HipSceneBuildResult::InvalidSource: return "invalid_source";
    case HipSceneBuildResult::PrototypeConstructionFailed:
        return "prototype_construction_failed";
    case HipSceneBuildResult::UnsupportedGeometry:
        return "unsupported_geometry";
    case HipSceneBuildResult::ActorOverflow: return "actor_overflow";
    case HipSceneBuildResult::SurfaceOverflow: return "surface_overflow";
    case HipSceneBuildResult::MaterialOverflow:
        return "material_overflow";
    case HipSceneBuildResult::VertexOverflow: return "vertex_overflow";
    case HipSceneBuildResult::TriangleOverflow:
        return "triangle_overflow";
    case HipSceneBuildResult::OctreeOverflow: return "octree_overflow";
    case HipSceneBuildResult::AccelerationOverflow:
        return "acceleration_overflow";
    case HipSceneBuildResult::CheckpointOverflow:
        return "checkpoint_overflow";
    case HipSceneBuildResult::AllocationFailed:
        return "allocation_failed";
    }
    return "unknown";
}

}  // namespace forevervalidator::simulation
