// Generated from src/simulation/backends/cuda/cuda_scene_layout.h by tools/hipify_backend.py. Do not edit.
#ifndef FOREVERVALIDATOR_HIP_SCENE_LAYOUT_H
#define FOREVERVALIDATOR_HIP_SCENE_LAYOUT_H

#include <cstddef>
#include <cstdint>
#include <array>
#include <vector>

#include "engine/physics/geometry/gm_surface.h"
#include "engine/scene/static_scene_model.h"

struct RaceScriptPlan;

namespace forevervalidator::simulation {

enum class HipSceneBuildResult : std::uint8_t {
    Success,
    InvalidSource,
    PrototypeConstructionFailed,
    UnsupportedGeometry,
    ActorOverflow,
    SurfaceOverflow,
    MaterialOverflow,
    VertexOverflow,
    TriangleOverflow,
    OctreeOverflow,
    AccelerationOverflow,
    CheckpointOverflow,
    AllocationFailed,
};

struct HipSceneBuildLimits {
    std::uint32_t maximumActors = 1048576u;
    std::uint32_t maximumSurfaces = 2097152u;
    std::uint32_t maximumMaterials = 1048576u;
    std::uint32_t maximumVertices = 4194304u;
    std::uint32_t maximumTriangles = 4194304u;
    std::uint32_t maximumOctreeCells = 8388608u;
    std::uint32_t maximumAccelerationCells = 4194304u;
    std::uint32_t maximumCheckpoints = 1024u;
};

struct HipSceneActor {
    GmIso4 worldPose{};
    GmVec3 boostAxis{};
    CHmsItem::Properties itemProperties{};
    std::uint32_t installationOrder = 0u;
    std::uint32_t purpose = 0u;
    bool hasCheckpoint = false;
    std::uint32_t checkpointRole = 0u;
    std::uint32_t raceBlockId = 0u;
    std::uint32_t checkpointSlot = UINT32_MAX;
    bool respawnUsesCurrentTransform = false;
    bool hasCheckpointSpawn = false;
    GmIso4 checkpointSpawn{};
};

struct HipSceneSurface {
    std::uint32_t actorIndex = 0u;
    std::uint32_t type = 0u;
    GmIso4 localToWorld{};
    GmIso4 worldToLocal{};
    GmBoxAligned localBounds{};
    GmBoxAligned worldBounds{};
    std::uint32_t firstMaterial = 0u;
    std::uint32_t materialCount = 0u;
    std::uint32_t firstVertex = 0u;
    std::uint32_t vertexCount = 0u;
    std::uint32_t firstTriangle = 0u;
    std::uint32_t triangleCount = 0u;
    std::uint32_t firstOctreeCell = 0u;
    std::uint32_t octreeCellCount = 0u;
    GmLocalMaterialIndex primitiveMaterial{};
    float sphereRadius = 0.0f;
    GmVec3 ellipsoidRadii{};
    GmVec3 boxCenter{};
    GmVec3 boxHalfExtents{};
    GmVec3 polygonVertices[4]{};
    std::uint32_t polygonVertexCount = 0u;
    GmVec3 polygonNormal{};
    bool polygonBackSide = false;
    bool usesSphereContactBuffer = false;
    bool allowsStaticCollisionRecordAppend = false;
};

struct HipSceneTriangle {
    GmVec3 normal{};
    float planeDistance = 0.0f;
    std::uint32_t vertexIndices[3]{};
    GmLocalMaterialIndex material{};
};

struct HipSceneOctreeCell {
    GmBoxAligned bounds{};
    std::uint32_t subtreeEntryCount = 1u;
    std::uint32_t containsTriangle = 0u;
    std::uint32_t triangleIndex = 0u;
};

// What the collision with a cell's triangle takes, in one read: made from the
// other tables when a scene is packed, for each cell (nothing in those without a
// triangle).
struct alignas(16) HipSceneMeshLeaf {
    GmVec3 vertices[3]{};
    std::uint32_t material = 0u;  // of the surface's
    GmBoxAligned bounds{};
};
static_assert(sizeof(HipSceneMeshLeaf) == 64u);

// A cell in aligned reads, for the way down the mesh to the cells near the car.
struct alignas(16) HipSceneMeshCell {
    GmBoxAligned bounds{};
    std::uint32_t subtreeEntryCount = 1u;
    std::uint32_t hasTriangle = 0u;  // one that the surface has
};
static_assert(sizeof(HipSceneMeshCell) == 32u);

// The rest of it for a sphere.
struct alignas(16) HipSceneMeshLeafNormal {
    GmVec3 normal{};
    std::uint32_t unused = 0u;
};

// What the collision takes of a surface, in aligned reads; the place in the mesh's
// space first. By surface, made when a scene is packed.
struct alignas(16) HipSceneSurfacePlace {
    GmIso4 worldToLocal{};
    GmIso4 localToWorld{};
    GmBoxAligned worldBounds{};
    std::uint32_t actorIndex = 0u;
    // Contacts with surfaces of lower ranks come first (HipContactRank).
    std::uint32_t contactRank = 0u;
};
static_assert(sizeof(HipSceneSurfacePlace) == 128u);

// By collision group (1, 3, then 4); in a group bodies that are not static one
// after the other, then all static ones at once.
#if defined(__HIPCC__) || defined(__HIPCC__)
__host__ __device__
#endif
inline std::uint32_t HipContactRank(
        std::uint32_t group, bool isStatic, std::uint32_t actorIndex) {
    constexpr std::uint32_t StaticBodies = 1u << 28u;
    return ((group == 1u ? 0u : group == 3u ? 1u : 2u) << 29u) +
            (isStatic ? StaticBodies : actorIndex);
}

struct HipSceneAccelerationCell {
    GmBoxAligned bounds{};
    std::uint32_t subtreeEntryCount = 1u;
    std::uint32_t surfaceIndex = UINT32_MAX;
};

struct HipSceneAccelerationRange {
    std::uint32_t firstCell = 0u;
    std::uint32_t cellCount = 0u;
};

// A block that moves, or one of its parts (TMUnlimiterMover).
struct HipSceneMover {
    GmIso4 blockLocation{};
    float forwardLength = 1.0f;  // StaticSceneModel::BoostAxis
    std::uint32_t wave = 0u;
    std::uint32_t firstKey = 0u;
    std::uint32_t keyCount = 0u;
};

// How a surface hangs on the mover that carries it: its place is each of the
// links in turn, applied to the place of the mover.
struct HipSceneSurfaceMotion {
    static constexpr std::uint32_t Still = 0xffffffffu;

    std::uint32_t mover = Still;
    std::uint32_t firstLink = 0u;
    std::uint32_t linkCount = 0u;
};

// Which block of the map a body belongs to, for a map with scripts.
struct HipSceneActorBlock {
    static constexpr std::uint32_t None = 0xffffffffu;
    // Something else that is not the ground or the decoration.
    static constexpr std::uint32_t Unlisted = 0xfffffffeu;

    std::uint32_t placement = None;
    // The body that scripts change (ReplayStaticCorpus::IsMainBody).
    std::uint32_t isMainBody = 0u;
};

struct HipHostScene {
    static constexpr std::uint32_t SchemaVersion = 2u;

    std::uint32_t schemaVersion = SchemaVersion;
    std::uint64_t deterministicHash = 0u;
    std::vector<HipSceneActor> actors;
    std::vector<HipSceneSurface> surfaces;
    std::vector<std::uint32_t> materials;
    std::vector<GmVec3> vertices;
    std::vector<HipSceneTriangle> triangles;
    std::vector<HipSceneOctreeCell> octreeCells;
    // Per collision group: a branch for each corpus that is not static (the
    // CPU tests those as pairs, first), then the root of the static tree.
    std::array<HipSceneAccelerationRange, 5u> accelerationGroups{};
    std::vector<HipSceneAccelerationCell> accelerationCells;
    // Blocks that move. The surfaces of such a block hold the place it was put
    // at; their `worldBounds` hold every place it goes through. All four are
    // empty for a map without them, otherwise `surfaceMotions` has an entry
    // for each surface.
    std::vector<HipSceneMover> movers;
    std::vector<tmunlimiter_motion::Key> motionKeys;
    std::vector<HipSceneSurfaceMotion> surfaceMotions;
    std::vector<GmIso4> motionLinks;
    // Only for a map with scripts: for each actor and surface; the name of
    // the surface's part is at its place in `names`, up to a 0.
    std::vector<HipSceneActorBlock> actorBlocks;
    std::vector<std::uint32_t> surfaceNames;
    std::vector<std::uint8_t> names;

    void Clear() noexcept;
    bool Valid(const HipSceneBuildLimits &limits = {}) const noexcept;
};

HipSceneBuildResult BuildHipHostScene(
        const StaticSceneModelCollection &source,
        HipHostScene *destination,
        const HipSceneBuildLimits &limits = {},
        // Of the map: what they may change has to be there.
        const RaceScriptPlan *scripts = nullptr) noexcept;
const char *HipSceneBuildResultName(
        HipSceneBuildResult result) noexcept;

}  // namespace forevervalidator::simulation

#endif
